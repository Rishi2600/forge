// Forge live console.
// Subscribes to /ws/events and renders the engine's internals:
//   - a 3D field of KV-cache blocks (three.js + bloom)
//   - request lanes with streaming text
//   - a batch timeline (one column per engine step)
//   - speculative-decoding accept/reject chips, metrics, prefix-cache stats

import * as THREE from "three";
import { EffectComposer } from "three/addons/postprocessing/EffectComposer.js";
import { RenderPass } from "three/addons/postprocessing/RenderPass.js";
import { UnrealBloomPass } from "three/addons/postprocessing/UnrealBloomPass.js";
import { OutputPass } from "three/addons/postprocessing/OutputPass.js";

const $ = (id) => document.getElementById(id);

// ----------------------------------------------------------------- state
const S = {
  state: null,
  reqs: new Map(), // seq id -> request view model
  blocks: [], // latest snapshot [[state, owner, ref], ...]
  timeline: [], // [{batch:[{id,phase,n,la}], tokens}]
  gen: [], // generated tok/s history
  spec: [], // recent spec events
  specQueue: [], // spec events not yet drawn
  lastStep: null,
  dirtyLanes: true,
};
const MAX_TIMELINE = 160;

// golden-angle hues so neighbouring request ids get very different colours
function hue(id) { return (id * 137.508 + 20) % 360; }
function reqColor(id) { return `hsl(${hue(id)}, 85%, 64%)`; }
function reqColor3(id) { return new THREE.Color().setHSL(hue(id) / 360, 0.95, 0.52); }

// ------------------------------------------------------------- websocket
let ws;
function connect() {
  const proto = location.protocol === "https:" ? "wss" : "ws";
  ws = new WebSocket(`${proto}://${location.host}/ws/events`);
  ws.onopen = () => { $("conn").textContent = "live"; $("conn").classList.add("live"); };
  ws.onclose = () => {
    $("conn").textContent = "reconnecting"; $("conn").classList.remove("live");
    setTimeout(connect, 1200);
  };
  ws.onmessage = (m) => {
    const msg = JSON.parse(m.data);
    if (msg.type === "hello") return onHello(msg.state);
    if (msg.type === "batch") msg.events.forEach(onEvent);
  };
}

function onHello(st) {
  S.state = st;
  const mc = st.model_config, eng = st.engine;
  const chips = [
    ["model", st.model],
    ["params", (st.params / 1e6).toFixed(1) + "M"],
    ["layers", mc.n_layers],
    ["heads", `${mc.n_heads}q / ${mc.n_kv_heads}kv`],
    ["kv cache", `${eng.kv_cache_mb} MB`],
    ["draft", st.draft ? `${st.draft.n_layers}L x ${st.draft.dim}` : "none"],
    ...(st.adapters && st.adapters.length ? [["adapters", st.adapters.join(", ")]] : []),
    ...(st.replica && st.replica.id ? [["replica", `${st.replica.id} (${st.replica.version})`]] : []),
  ];
  $("chips").innerHTML = chips.map(([k, v]) => `<span class="chip">${k} <b>${v}</b></span>`).join("");
  $("kv-desc").textContent = `${eng.num_blocks} blocks x ${eng.block_size} tokens`;
  $("spec-k").value = String(eng.spec_k);
  if (![...$("spec-k").options].some((o) => o.value === String(eng.spec_k))) {
    $("spec-k").insertAdjacentHTML("beforeend", `<option value="${eng.spec_k}">k=${eng.spec_k}</option>`);
    $("spec-k").value = String(eng.spec_k);
  }
  $("spec-k").disabled = !st.draft;
  $("slowmo").value = st.runner.step_delay_ms; $("slowmo-v").textContent = `${Math.round(st.runner.step_delay_ms)}ms`;
  setPaused(st.runner.paused);
  field.build(eng.num_blocks);
  updateSpecNote();
}

function getReq(id) {
  let r = S.reqs.get(id);
  if (!r) {
    r = { id, prompt: "", out: "", nOut: 0, max: 0, status: "waiting", phase: "waiting", cached: 0, preempt: 0, spec: [0, 0] };
    S.reqs.set(id, r);
  }
  return r;
}

function onEvent(e) {
  switch (e.type) {
    case "request": {
      const r = getReq(e.id);
      r.prompt = e.prompt; r.max = e.max_tokens; r.rid = e.rid; r.born = performance.now(); r.adapter = e.adapter;
      break;
    }
    case "admitted": { const r = getReq(e.id); r.status = "running"; r.cached = e.cached_tokens || r.cached; break; }
    case "preempted": {
      const r = getReq(e.id); r.status = "waiting"; r.phase = "preempted"; r.preempt++; r.flash = performance.now();
      field.flashOwner(e.id);
      break;
    }
    case "tokens": {
      const r = getReq(e.id);
      r.out += e.pieces.filter((p) => p !== "<|eos|>").join("");
      r.nOut = e.n_output;
      break;
    }
    case "spec": {
      const r = getReq(e.id);
      r.spec[0] += e.proposed.length; r.spec[1] += e.accepted;
      S.spec.unshift(e); if (S.spec.length > 7) S.spec.pop();
      S.specQueue.push(e);
      break;
    }
    case "finished": {
      const r = getReq(e.id); r.status = "done"; r.phase = e.reason; r.doneAt = performance.now(); r.reason = e.reason;
      r.ttft = e.ttft_ms;
      break;
    }
    case "step": onStep(e); break;
    case "error": toast(e.message); break;
  }
  S.dirtyLanes = true;
}

function onStep(e) {
  S.lastStep = e;
  for (const b of e.batch) {
    const r = getReq(b.id);
    if (r.status !== "done") { r.status = "running"; r.phase = b.phase; }
  }
  S.timeline.push({ batch: e.batch, tokens: e.batch_tokens, t: performance.now() });
  if (S.timeline.length > MAX_TIMELINE) S.timeline.shift();
  S.gen.push(e.gen_tps); if (S.gen.length > 120) S.gen.shift();
  if (e.blocks) { S.blocks = e.blocks; field.update(e.blocks); }
  S.metricsDirty = true;
}

// ------------------------------------------------------------ 3D field
const field = (() => {
  const canvas = $("field");
  const renderer = new THREE.WebGLRenderer({ canvas, antialias: true, powerPreference: "high-performance" });
  renderer.setPixelRatio(Math.min(devicePixelRatio, 2));
  renderer.toneMapping = THREE.NeutralToneMapping; // keeps request colours saturated
  renderer.toneMappingExposure = 1.05;
  const scene = new THREE.Scene();
  scene.background = new THREE.Color(0x07080d);
  scene.fog = new THREE.FogExp2(0x07080d, 0.028);
  const camera = new THREE.PerspectiveCamera(38, 1, 0.1, 200);
  const composer = new EffectComposer(renderer);
  composer.addPass(new RenderPass(scene, camera));
  const bloom = new UnrealBloomPass(new THREE.Vector2(1, 1), 0.7, 0.5, 0.78);
  composer.addPass(bloom);
  composer.addPass(new OutputPass());

  // floor: faint grid that fades out with fog
  const grid = new THREE.GridHelper(80, 80, 0x2a1a10, 0x12141c);
  grid.position.y = -0.62;
  scene.add(grid);
  // soft molten glow under the field (radial gradient texture)
  const gcv = document.createElement("canvas"); gcv.width = gcv.height = 256;
  const gctx = gcv.getContext("2d");
  const grad = gctx.createRadialGradient(128, 128, 0, 128, 128, 128);
  grad.addColorStop(0, "rgba(255,110,40,0.55)"); grad.addColorStop(0.45, "rgba(255,80,20,0.12)"); grad.addColorStop(1, "rgba(255,60,10,0)");
  gctx.fillStyle = grad; gctx.fillRect(0, 0, 256, 256);
  const glow = new THREE.Mesh(
    new THREE.PlaneGeometry(34, 34),
    new THREE.MeshBasicMaterial({ map: new THREE.CanvasTexture(gcv), transparent: true, opacity: 0.35, depthWrite: false })
  );
  glow.rotation.x = -Math.PI / 2; glow.position.y = -0.6; scene.add(glow);

  // instanced blocks with a tiny custom shader: fake top light + emissive glow
  const geo = new THREE.BoxGeometry(0.84, 0.5, 0.84);
  const mat = new THREE.ShaderMaterial({
    uniforms: { uTime: { value: 0 } },
    vertexShader: `
      attribute vec3 aColor; attribute float aGlow;
      varying vec3 vColor; varying float vGlow; varying vec3 vN; varying float vY;
      void main() {
        vColor = aColor; vGlow = aGlow; vN = normalize(mat3(instanceMatrix) * normal); vY = position.y;
        gl_Position = projectionMatrix * modelViewMatrix * instanceMatrix * vec4(position, 1.0);
      }`,
    fragmentShader: `
      varying vec3 vColor; varying float vGlow; varying vec3 vN; varying float vY;
      void main() {
        float top = max(dot(vN, normalize(vec3(0.3, 1.0, 0.45))), 0.0);
        float shade = 0.38 + 0.62 * top;
        float rim = smoothstep(0.18, 0.25, vY) * 0.35;
        vec3 c = vColor * shade + vColor * (vGlow * (0.9 + rim));
        gl_FragColor = vec4(c, 1.0);
      }`,
  });
  let mesh = null, n = 0, cols = 1;
  let cur = [], tgt = []; // per block: {lift, scale, r,g,b, glow}
  let aColor, aGlow;
  const dummy = new THREE.Object3D();
  const FREE = new THREE.Color(0x141722), CACHED = new THREE.Color(0x1d5866), SHARED = new THREE.Color(0xd9c49a);

  function build(numBlocks) {
    if (mesh) { scene.remove(mesh); mesh.dispose(); }
    n = numBlocks;
    cols = Math.ceil(Math.sqrt(n * 1.7));
    mesh = new THREE.InstancedMesh(geo, mat, n);
    aColor = new THREE.InstancedBufferAttribute(new Float32Array(n * 3), 3);
    aGlow = new THREE.InstancedBufferAttribute(new Float32Array(n), 1);
    geo.setAttribute("aColor", aColor);
    geo.setAttribute("aGlow", aGlow);
    cur = []; tgt = [];
    for (let i = 0; i < n; i++) {
      const s = { lift: 0, scale: 1, c: FREE.clone(), glow: 0, owner: -1, state: 0, ref: 0, flash: 0 };
      cur.push({ ...s, c: FREE.clone() }); tgt.push(s);
    }
    scene.add(mesh);
    if (!running) { running = true; frame(); }
  }

  function pos(i) {
    const rows = Math.ceil(n / cols);
    const x = (i % cols) - (cols - 1) / 2;
    const z = Math.floor(i / cols) - (rows - 1) / 2;
    return [x * 1.0, z * 1.0];
  }

  function update(blocks) {
    if (!mesh || blocks.length !== n) return;
    for (let i = 0; i < n; i++) {
      const [state, owner, ref] = blocks[i];
      const t = tgt[i];
      if (state === 1 || state === 2) {
        if (t.state === 0 || t.state === 3) cur[i].scale = 0.55; // pop in
      }
      t.state = state; t.owner = owner; t.ref = ref;
      if (state === 0) { t.c.copy(FREE); t.lift = 0; t.glow = 0; }
      else if (state === 3) { t.c.copy(CACHED); t.lift = 0.05; t.glow = 0.25; }
      else if (state === 1) { t.c.copy(reqColor3(owner)); t.lift = 0.32; t.glow = 0.55; }
      else { t.c.copy(SHARED); t.lift = 0.5 + Math.min(ref, 6) * 0.08; t.glow = 0.45; }
    }
  }

  function flashOwner(id) {
    for (let i = 0; i < n; i++) if (tgt[i].owner === id) cur[i].flash = 1;
  }

  // camera + interaction
  let mx = 0, my = 0, hovered = -1;
  canvas.addEventListener("pointermove", (ev) => {
    const r = canvas.getBoundingClientRect();
    mx = ((ev.clientX - r.left) / r.width) * 2 - 1;
    my = ((ev.clientY - r.top) / r.height) * 2 - 1;
    pointer.set(mx, -my);
    tipPos = [ev.clientX - r.left, ev.clientY - r.top];
  });
  canvas.addEventListener("pointerleave", () => { hovered = -1; $("tooltip").style.display = "none"; mx = my = 0; });
  const ray = new THREE.Raycaster(), pointer = new THREE.Vector2(9, 9);
  let tipPos = [0, 0];

  function resize() {
    const w = canvas.clientWidth, h = canvas.clientHeight;
    if (!w || !h) return;
    renderer.setSize(w, h, false); composer.setSize(w, h); bloom.setSize(w, h);
    camera.aspect = w / h; camera.updateProjectionMatrix();
  }
  new ResizeObserver(resize).observe(canvas);

  let last = performance.now(), t = 0, running = false;
  function frame() {
    requestAnimationFrame(frame);
    const now = performance.now();
    const dt = Math.min((now - last) / 1000, 0.05);
    last = now; t += dt;
    mat.uniforms.uTime.value = t;
    // camera: slow orbit + mouse parallax, distance fitted to grid size
    const rows = Math.ceil(n / cols) || 1;
    const span = Math.max(cols, rows * 1.6);
    const dist = 6 + span * 0.95;
    const ang = Math.sin(t * 0.07) * 0.22 + mx * 0.18;
    camera.position.set(Math.sin(ang) * dist * 0.55, dist * (0.78 - my * 0.06), Math.cos(ang) * dist * 0.72);
    camera.lookAt(0, -0.4, 0.3);

    if (mesh) {
      const k = 1 - Math.pow(0.0015, dt);
      for (let i = 0; i < n; i++) {
        const c = cur[i], g = tgt[i];
        c.lift += (g.lift - c.lift) * k;
        c.scale += (1 - c.scale) * Math.min(1, dt * 7);
        c.c.lerp(g.c, k);
        c.glow += (g.glow - c.glow) * k;
        c.flash = Math.max(0, c.flash - dt * 1.6);
        const [x, z] = pos(i);
        let lift = c.lift, glowv = c.glow;
        if (g.state === 2) { lift += Math.sin(t * 2.2 + i * 0.6) * 0.04; glowv += 0.18 * (0.5 + 0.5 * Math.sin(t * 3 + i)); }
        if (i === hovered) { lift += 0.25; glowv += 0.6; }
        dummy.position.set(x, lift, z);
        const sy = 1 + (g.state === 2 ? Math.min(g.ref, 6) * 0.15 : 0);
        dummy.scale.set(c.scale, c.scale * sy, c.scale);
        dummy.updateMatrix();
        mesh.setMatrixAt(i, dummy.matrix);
        const col = c.c;
        const fr = c.flash;
        aColor.setXYZ(i, col.r + fr * (1.4 - col.r), col.g * (1 - fr * 0.8), col.b * (1 - fr * 0.8));
        aGlow.setX(i, glowv + fr * 1.5);
      }
      mesh.instanceMatrix.needsUpdate = true; aColor.needsUpdate = true; aGlow.needsUpdate = true;

      // hover tooltip
      ray.setFromCamera(pointer, camera);
      const hit = ray.intersectObject(mesh, false)[0];
      hovered = hit ? hit.instanceId : -1;
      const tip = $("tooltip");
      if (hovered >= 0) {
        const g = tgt[hovered];
        const names = ["free", "in use", "shared", "cached (reusable)"];
        let s = `block ${hovered}  ${names[g.state]}`;
        if (g.state === 1 || g.state === 2) s += `  owner #${g.owner}  refs ${g.ref}`;
        tip.textContent = s; tip.style.display = "block";
        tip.style.left = tipPos[0] + 14 + "px"; tip.style.top = tipPos[1] + 14 + "px";
      } else tip.style.display = "none";
    }
    composer.render();
  }
  return { build, update, flashOwner };
})();

// ------------------------------------------------------------- lanes
function renderLanes() {
  const now = performance.now();
  for (const [id, r] of S.reqs) if (r.status === "done" && now - r.doneAt > 12000) S.reqs.delete(id);
  const order = { running: 0, waiting: 1, done: 2 };
  const list = [...S.reqs.values()].sort((a, b) => order[a.status] - order[b.status] || a.id - b.id).slice(0, 40);
  const running = [...S.reqs.values()].filter((r) => r.status !== "done").length;
  $("req-count").textContent = running ? `${running} active` : "";
  const el = $("lanes");
  if (!list.length) {
    el.innerHTML = `<div class="empty">No requests yet.<br>Press <b>Send traffic</b>, stream from the box below,<br>or call the OpenAI-compatible API at <span class="mono">/v1</span>.</div>`;
    return;
  }
  el.innerHTML = list.map((r) => {
    const phase = r.status === "done" ? (r.reason || "done") : r.status === "waiting" && r.phase !== "preempted" ? "waiting" : r.phase;
    const pct = r.max ? Math.min(100, (r.nOut / r.max) * 100) : 0;
    const flash = r.flash && now - r.flash < 500 ? " flash" : "";
    const prompt = esc(r.prompt.replace(/<\|eos\|>/g, " / ").slice(-60));
    const out = esc(r.out.slice(-160));
    const badges = [
      r.adapter ? `<span class="badge" style="color:#b28dff">lora:${esc(r.adapter)}</span>` : "",
      r.cached ? `<span class="badge">cached ${r.cached}</span>` : "",
      r.preempt ? `<span class="badge red">preempted x${r.preempt}</span>` : "",
      r.spec[0] ? `<span class="badge">spec ${Math.round((100 * r.spec[1]) / r.spec[0])}%</span>` : "",
    ].join(" ");
    return `<div class="lane ${r.status === "done" ? "done" : ""}${flash}" style="--c:${reqColor(r.id)}">
      <div class="lane-h"><span class="lane-id">#${r.id}</span><span class="phase ${phase}">${phase}</span>${badges}<span class="lane-n">${r.nOut}/${r.max}</span></div>
      <div class="prog"><i style="width:${pct}%"></i></div>
      <div class="lane-t"><div><span class="p">${prompt}</span>${out}</div></div>
    </div>`;
  }).join("");
}
function esc(s) { return s.replace(/[&<>]/g, (c) => ({ "&": "&amp;", "<": "&lt;", ">": "&gt;" })[c]); }

// ------------------------------------------------------------- metrics
function renderMetrics() {
  const e = S.lastStep;
  if (!e) return;
  $("m-gen").textContent = e.gen_tps.toFixed(0);
  $("m-run").textContent = e.running;
  $("m-wait").textContent = e.waiting;
  $("m-step").innerHTML = `${e.dt_ms.toFixed(0)}<small>ms</small>`;
  $("m-pre").textContent = e.preemptions;
  const kv = e.kv_used / e.kv_total;
  $("kv-bar").style.width = `${kv * 100}%`;
  $("kv-pct").textContent = `${(kv * 100).toFixed(0)}%  ${e.kv_used}/${e.kv_total}`;
  const acc = e.spec_accept_rate;
  $("m-accept").textContent = acc ? `${Math.round(acc * 100)}%` : "-";
  $("g-fg").style.strokeDashoffset = String(157 * (1 - acc));
  $("m-prefix").textContent = `${Math.round(e.prefix_hit_rate * 100)}%`;
  $("m-prefix-bar").style.width = `${e.prefix_hit_rate * 100}%`;
  if (S.blocks.length) {
    $("m-shared").textContent = S.blocks.filter((b) => b[0] === 2).length;
    $("m-cached").textContent = S.blocks.filter((b) => b[0] === 3).length;
  }
  spark($("spark-gen"), S.gen, "#ffb347");
}

function spark(cv, data, color) {
  const dpr = devicePixelRatio || 1, w = cv.clientWidth, h = cv.clientHeight;
  if (cv.width !== w * dpr) { cv.width = w * dpr; cv.height = h * dpr; }
  const c = cv.getContext("2d");
  c.setTransform(dpr, 0, 0, dpr, 0, 0);
  c.clearRect(0, 0, w, h);
  if (data.length < 2) return;
  const max = Math.max(...data, 1);
  c.beginPath();
  data.forEach((v, i) => {
    const x = (i / (data.length - 1)) * w, y = h - (v / max) * (h - 4) - 2;
    i ? c.lineTo(x, y) : c.moveTo(x, y);
  });
  c.strokeStyle = color; c.lineWidth = 1.5; c.shadowColor = color; c.shadowBlur = 8; c.stroke();
  c.lineTo(w, h); c.lineTo(0, h); c.closePath();
  const g = c.createLinearGradient(0, 0, 0, h); g.addColorStop(0, color + "44"); g.addColorStop(1, color + "00");
  c.fillStyle = g; c.shadowBlur = 0; c.fill();
}

let lastSpecDraw = 0;
function renderSpec() {
  // throttled to ~2.5 updates/s: spec events arrive far faster than anyone can read
  const log = $("spec-log");
  if (!S.spec.length) {
    if (!log.dataset.init) { log.dataset.init = "1"; log.innerHTML = `<div class="empty">Turn on speculative decoding and send traffic to see draft guesses being checked.</div>`; }
    return;
  }
  const now = performance.now();
  if (!S.specQueue.length || now - lastSpecDraw < 400) return;
  lastSpecDraw = now;
  S.specQueue.length = 0;
  log.innerHTML = S.spec.map((e) => {
    const chips = e.proposed.map((t, i) => `<span class="tk ${i < e.accepted ? "ok" : "no"}">${esc(vis(t))}</span>`).join("");
    return `<div class="spec-row" style="--c:${reqColor(e.id)}"><span class="who">#${e.id}</span>${chips}<span class="tk fin">${esc(vis(e.final))}</span></div>`;
  }).join("");
}
function vis(t) { return t === "<|eos|>" ? "END" : t.replace(/\n/g, "\\n"); }
function updateSpecNote() {
  const k = Number($("spec-k").value);
  $("spec-note").textContent = !S.state?.draft
    ? "No draft model loaded (start the server with --draft)."
    : k ? `A ${S.state.draft.n_layers}-layer draft model guesses ${k} tokens ahead; the main model checks every guess in one pass. Green = accepted, red = rejected, dashed = the main model's own token.`
        : "Off. Each step generates exactly one token per request.";
}

// ------------------------------------------------------------ timeline
function renderTimeline() {
  const cv = $("timeline");
  const dpr = devicePixelRatio || 1, w = cv.clientWidth, h = cv.clientHeight;
  if (!w || !h) return;
  if (cv.width !== Math.round(w * dpr) || cv.height !== Math.round(h * dpr)) { cv.width = Math.round(w * dpr); cv.height = Math.round(h * dpr); }
  const c = cv.getContext("2d");
  c.setTransform(dpr, 0, 0, dpr, 0, 0);
  c.clearRect(0, 0, w, h);
  const pad = { l: 40, r: 10, t: 6, b: 16 };
  const cap = S.state?.engine.max_batched_tokens || 256;
  const H = h - pad.t - pad.b, W = w - pad.l - pad.r;
  // sqrt scale so 1-token decode slices stay visible next to 200-token prefills
  const ys = (v) => (Math.sqrt(v) / Math.sqrt(cap)) * H;
  c.font = "10px ui-monospace, monospace"; c.fillStyle = "#55555f"; c.textAlign = "right";
  for (const v of [1, 16, 64, cap]) {
    const y = pad.t + H - ys(v);
    c.fillText(String(v), pad.l - 6, y + 3);
    c.strokeStyle = v === cap ? "rgba(255,122,47,.35)" : "rgba(255,255,255,.05)";
    c.setLineDash(v === cap ? [4, 4] : []);
    c.beginPath(); c.moveTo(pad.l, y); c.lineTo(w - pad.r, y); c.stroke();
  }
  c.setLineDash([]);
  c.save(); c.translate(10, pad.t + H / 2); c.rotate(-Math.PI / 2); c.textAlign = "center"; c.fillText("tokens / step", 0, 0); c.restore();
  const colW = W / MAX_TIMELINE;
  const startX = pad.l + W - S.timeline.length * colW;
  S.timeline.forEach((st, i) => {
    const x = startX + i * colW;
    let acc = 0;
    for (const b of st.batch) {
      const n = b.n + b.la;
      const y0 = pad.t + H - ys(acc), y1 = pad.t + H - ys(acc + n);
      const col = reqColor(b.id);
      if (b.phase === "prefill") {
        c.fillStyle = col; c.globalAlpha = 0.35; c.fillRect(x, y1, colW - 1, y0 - y1);
        c.globalAlpha = 0.9; c.strokeStyle = col; c.lineWidth = 1;
        c.save(); c.beginPath(); c.rect(x, y1, colW - 1, y0 - y1); c.clip();
        for (let k = -20; k < y0 - y1 + 20; k += 4) { c.beginPath(); c.moveTo(x, y1 + k); c.lineTo(x + colW, y1 + k - colW); c.stroke(); }
        c.restore();
      } else {
        c.globalAlpha = 0.95; c.fillStyle = col;
        const yr = pad.t + H - ys(acc + b.n);
        c.fillRect(x, yr, colW - 1, y0 - yr);
        if (b.la) { c.globalAlpha = 0.45; c.fillRect(x, y1, colW - 1, yr - y1); }
      }
      acc += n;
    }
    c.globalAlpha = 1;
  });
  c.fillStyle = "#55555f"; c.textAlign = "left";
  c.fillText(`step ${S.lastStep ? S.lastStep.step : 0}`, pad.l, h - 3);
}

// ------------------------------------------------------------- controls
async function post(url, body) {
  const r = await fetch(url, { method: "POST", headers: { "Content-Type": "application/json" }, body: JSON.stringify(body) });
  if (!r.ok) { toast((await r.json()).detail || r.statusText); return null; }
  return r.json();
}
$("btn-traffic").onclick = () => post("/api/load", { n: Number($("traffic-n").value), shared_prefix: $("traffic-shared").checked });
$("spec-k").onchange = async () => {
  const st = await post("/api/config", { spec_k: Number($("spec-k").value) });
  if (st) S.state = st;
  updateSpecNote();
};
$("slowmo").oninput = () => { $("slowmo-v").textContent = `${$("slowmo").value}ms`; };
$("slowmo").onchange = () => post("/api/config", { step_delay_ms: Number($("slowmo").value) });
function setPaused(p) { const b = $("btn-pause"); b.classList.toggle("on", p); b.textContent = p ? "Resume" : "Pause"; b.dataset.p = p ? "1" : ""; }
$("btn-pause").onclick = async () => { const p = !$("btn-pause").dataset.p; await post("/api/config", { paused: p }); setPaused(p); };
$("pg-temp").oninput = () => { $("pg-temp-v").textContent = Number($("pg-temp").value).toFixed(2); };

// playground: stream from the real OpenAI-compatible endpoint
$("pg-send").onclick = async () => {
  const out = $("pg-out");
  out.textContent = "";
  const res = await fetch("/v1/completions", {
    method: "POST", headers: { "Content-Type": "application/json" },
    body: JSON.stringify({ prompt: $("pg-prompt").value, max_tokens: 120, temperature: Number($("pg-temp").value), top_p: 0.95, stream: true }),
  });
  const reader = res.body.getReader(), dec = new TextDecoder();
  let buf = "";
  for (;;) {
    const { value, done } = await reader.read();
    if (done) break;
    buf += dec.decode(value, { stream: true });
    let i;
    while ((i = buf.indexOf("\n\n")) >= 0) {
      const line = buf.slice(0, i); buf = buf.slice(i + 2);
      if (!line.startsWith("data: ")) continue;
      const data = line.slice(6);
      if (data === "[DONE]") return;
      const ch = JSON.parse(data).choices[0];
      out.textContent += ch.text;
      if (ch.finish_reason) out.textContent += `\n[${ch.finish_reason}]`;
      out.scrollTop = out.scrollHeight;
    }
  }
};

// ------------------------------------------------------------- help
const HELP = {
  requests: `<h3>Requests</h3>Each card is one request (one person asking the model something). <b>prefill</b> = the engine is reading the prompt. <b>decode</b> = it is writing the answer one token at a time. <b>spec</b> = it is writing several tokens per step with speculative decoding. <b>preempted</b> = memory ran out, so this request gave its cache back and will be recomputed shortly. <b>cached N</b> = N prompt tokens were reused from other requests instead of recomputed.`,
  kv: `<h3>KV cache (paged)</h3>While reading text, the model saves notes for every token (its <b>keys and values</b>) so it never has to re-read them. Those notes live here, in fixed-size <b>blocks</b> of ${"${bs}"} tokens, like pages in a notebook. A request takes blocks only as it grows, and its blocks don't have to sit next to each other. That is <b>paged attention</b> (the idea behind vLLM). <b>White/gold</b> blocks are shared: several requests start with the same text, so they point at the same notes. <b>Teal</b> blocks belong to finished requests but are kept around in case someone asks something with the same beginning.`,
  metrics: `<h3>Live numbers</h3><b>Generated tokens/s</b> is the throughput across all requests. <b>Running</b> requests are in the current batch, <b>waiting</b> ones are queued for memory or budget. <b>Step time</b> is how long one forward pass took. <b>Preemptions</b> count how often the scheduler had to pause a request to free memory.`,
  spec: `<h3>Speculative decoding</h3>A tiny, fast <b>draft model</b> guesses the next few tokens. The big model then checks all those guesses <b>in a single pass</b>, which costs about the same as producing one token. Every correct guess is a free token. A wrong guess is thrown away and replaced by the big model's own pick, so the output is exactly what the big model alone would produce, just faster when the draft guesses well.`,
  prefix: `<h3>Prefix caching</h3>Many requests start with the same text (a system prompt, a shared document). The engine fingerprints every full block of notes; when a new request begins with the same tokens, it reuses those blocks instead of computing them again. Try <b>Send traffic</b> with <b>shared prefix</b> on.`,
  timeline: `<h3>Batch timeline</h3>Each thin column is one engine step (one pass through the model). The coloured slices show which requests were in that step and how many tokens each fed in. Hatched slices are prompts being read (prefill), solid slices are answers being written (decode). Notice that new requests join and finished ones leave <b>between any two steps</b>: that is <b>continuous batching</b>. The dashed line is the token budget per step.`,
};
let helpOpen = null;
document.querySelectorAll(".help").forEach((b) => {
  b.addEventListener("click", (ev) => {
    ev.stopPropagation();
    const key = b.dataset.help, pop = $("help-pop");
    document.querySelectorAll(".help").forEach((x) => x.classList.remove("on"));
    if (helpOpen === key) { pop.style.display = "none"; helpOpen = null; return; }
    helpOpen = key; b.classList.add("on");
    pop.innerHTML = HELP[key].replace("${bs}", S.state?.engine.block_size ?? 16);
    pop.style.display = "block";
    const r = b.getBoundingClientRect();
    const left = Math.min(window.innerWidth - 380, Math.max(10, r.left - 170));
    const top = r.bottom + 8 + 260 > window.innerHeight ? r.top - pop.offsetHeight - 8 : r.bottom + 8;
    pop.style.left = left + "px"; pop.style.top = top + "px";
  });
});
document.addEventListener("click", () => { $("help-pop").style.display = "none"; helpOpen = null; document.querySelectorAll(".help").forEach((x) => x.classList.remove("on")); });

function toast(msg) {
  const t = $("toast"); t.textContent = msg; t.style.display = "block";
  clearTimeout(toast._t); toast._t = setTimeout(() => (t.style.display = "none"), 4000);
}

// ------------------------------------------------------------- loop
setInterval(() => {
  if (S.dirtyLanes) { S.dirtyLanes = false; renderLanes(); }
  if (S.metricsDirty) { S.metricsDirty = false; renderMetrics(); }
  renderSpec();
}, 100);
(function tl() { renderTimeline(); requestAnimationFrame(tl); })();
renderLanes();
renderSpec();
connect();
