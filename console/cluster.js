// Forge Cluster console.
// Subscribes to /cluster/events and renders: a 3D topology (gateway core,
// replica towers, live request particles), replica cards, the canary rollout
// with its gate checks, autoscaler decisions, traffic, and the Lab leaderboard.

import * as THREE from "three";
import { EffectComposer } from "three/addons/postprocessing/EffectComposer.js";
import { RenderPass } from "three/addons/postprocessing/RenderPass.js";
import { UnrealBloomPass } from "three/addons/postprocessing/UnrealBloomPass.js";
import { OutputPass } from "three/addons/postprocessing/OutputPass.js";

const $ = (id) => document.getElementById(id);
const esc = (s) => String(s).replace(/[&<>]/g, (c) => ({ "&": "&amp;", "<": "&lt;", ">": "&gt;" })[c]);

// ---------------------------------------------------------------- colours
const VCOL = { v1: "#5fd3e6", v2: "#ff8a3d", "v3-rhymer": "#b28dff", "v3-slow": "#ffd27a", "v3-broken": "#ff4d6d" };
const PALETTE = ["#66e3a0", "#ff6fb5", "#7aa2ff", "#e6e35f", "#ff9f6b"];
function vcol(v) {
  if (VCOL[v]) return VCOL[v];
  let h = 0; for (const ch of v) h = (h * 31 + ch.charCodeAt(0)) >>> 0;
  return (VCOL[v] = PALETTE[h % PALETTE.length]);
}

// ------------------------------------------------------------------ state
const S = { snap: null, scaleHist: [], traffic: [], bucket: new Map(), reqs: new Map(), lab: [] };

// -------------------------------------------------------------- websocket
function connect() {
  const ws = new WebSocket(`${location.protocol === "https:" ? "wss" : "ws"}://${location.host}/cluster/events`);
  ws.onopen = () => { $("conn").textContent = "live"; $("conn").classList.add("live"); };
  ws.onclose = () => { $("conn").textContent = "reconnecting"; $("conn").classList.remove("live"); setTimeout(connect, 1200); };
  ws.onmessage = (m) => {
    const msg = JSON.parse(m.data);
    if (msg.type === "hello") { onSnap(msg.state); return; }
    for (const e of msg.events) onEvent(e);
  };
}

function onEvent(e) {
  switch (e.type) {
    case "tick": onSnap(e.state); break;
    case "req":
      if (e.event === "start") { S.reqs.set(e.id, e.replica); topo.shoot(e.replica, e.version, false); }
      else {
        const rep = e.replica || S.reqs.get(e.id); S.reqs.delete(e.id);
        if (rep) topo.shoot(rep, e.version, true, e.ok);
        const sec = Math.floor(Date.now() / 1000), b = S.bucket.get(sec) || {};
        b[e.version] = (b[e.version] || 0) + 1; S.bucket.set(sec, b);
      }
      break;
    case "failover": topo.failover(e.from); break;
    case "replica":
      if (e.event === "killed") banner("bad", `Replica ${e.replica.id} killed`, "in-flight answers continue on other replicas");
      if (e.event === "dead") topo.flash(e.replica.id);
      if (e.event === "ready") topo.flash(e.replica.id, true);
      break;
    case "rollout": onRollout(e); break;
    case "scale": break;
    case "error": toast(e.message); break;
  }
}

function onRollout(e) {
  if (e.event === "start") banner("info", `Canary: deploying ${e.version}`, e.forced ? "offline gate overridden (forced)" : "offline eval gate passed");
  if (e.event === "stage") banner("info", `${e.weights ? Object.keys(e.weights).slice(-1)[0] : ""} now gets ${Math.round(e.weight * 100)}% of traffic`, "gates are measuring latency, errors and quality");
  if (e.event === "rollback") banner("bad", `Rolled back ${e.version}`, e.reason);
  if (e.event === "promote") banner("good", `${e.version} passed every gate`, "promoting: starting replicas, draining the old version");
  if (e.event === "done") banner("good", `${e.stable} is now stable`, `${e.previous} drained without dropping requests`);
}

function onSnap(s) {
  const first = !S.snap;
  S.snap = s;
  const now = s.t;
  const alive = s.replicas.filter((r) => r.state === "ready" || r.state === "starting").length;
  const ready = s.replicas.filter((r) => r.state === "ready").length;
  S.scaleHist.push({ t: now, alive, ready, load: s.autoscaler.signal.load || 0 });
  if (S.scaleHist.length > 360) S.scaleHist.shift();
  if (first) { fillDeploy(); $("routing").value = s.routing.policy; }
  $("autoscale").checked = s.autoscaler.enabled;
  for (const b of document.querySelectorAll("#traffic button")) b.classList.toggle("on", b.dataset.p === s.load.name);
  topo.sync(s.replicas);
  dirty = true;
}

// ------------------------------------------------------------- 3D topology
const topo = (() => {
  const canvas = $("topo");
  const renderer = new THREE.WebGLRenderer({ canvas, antialias: true });
  renderer.setPixelRatio(Math.min(devicePixelRatio, 2));
  renderer.toneMapping = THREE.NeutralToneMapping;
  const scene = new THREE.Scene();
  scene.background = new THREE.Color(0x07080d);
  scene.fog = new THREE.FogExp2(0x07080d, 0.022);
  const camera = new THREE.PerspectiveCamera(40, 1, 0.1, 200);
  const composer = new EffectComposer(renderer);
  composer.addPass(new RenderPass(scene, camera));
  const bloom = new UnrealBloomPass(new THREE.Vector2(1, 1), 0.6, 0.55, 0.72);
  composer.addPass(bloom);
  composer.addPass(new OutputPass());

  const grid = new THREE.GridHelper(90, 90, 0x2a1a10, 0x10121a); grid.position.y = -0.01; scene.add(grid);
  // radial floor glow
  const gcv = document.createElement("canvas"); gcv.width = gcv.height = 256;
  const g2 = gcv.getContext("2d"), grad = g2.createRadialGradient(128, 128, 0, 128, 128, 128);
  grad.addColorStop(0, "rgba(255,120,40,0.6)"); grad.addColorStop(0.4, "rgba(255,80,20,0.12)"); grad.addColorStop(1, "rgba(0,0,0,0)");
  g2.fillStyle = grad; g2.fillRect(0, 0, 256, 256);
  const floor = new THREE.Mesh(new THREE.PlaneGeometry(30, 30), new THREE.MeshBasicMaterial({ map: new THREE.CanvasTexture(gcv), transparent: true, opacity: 0.12, depthWrite: false }));
  floor.rotation.x = -Math.PI / 2; floor.position.y = 0.01; scene.add(floor);

  // gateway core: molten icosahedron with a fresnel rim + rotating wire shell
  const coreMat = new THREE.ShaderMaterial({
    uniforms: { uTime: { value: 0 }, uHeat: { value: 0.3 } },
    vertexShader: `varying vec3 vN; varying vec3 vV; varying vec3 vP; uniform float uTime;
      void main(){ vec3 p = position * (1.0 + 0.04*sin(uTime*2.0 + position.y*4.0));
        vec4 mv = modelViewMatrix * vec4(p,1.0); vN = normalize(normalMatrix*normal); vV = normalize(-mv.xyz); vP = p;
        gl_Position = projectionMatrix * mv; }`,
    fragmentShader: `varying vec3 vN; varying vec3 vV; varying vec3 vP; uniform float uTime; uniform float uHeat;
      void main(){ float f = pow(1.0 - max(dot(vN, vV), 0.0), 2.2);
        float n = 0.5 + 0.5*sin(vP.x*6.0 + uTime*1.7) * sin(vP.y*7.0 - uTime*1.3) * sin(vP.z*5.0 + uTime);
        vec3 deep = vec3(0.55, 0.12, 0.02), hot = vec3(1.4, 0.62, 0.16);
        vec3 c = mix(deep, hot, n*0.7 + f) * (0.55 + 0.6*uHeat);
        gl_FragColor = vec4(c + f*vec3(1.2,0.7,0.3), 1.0); }`,
  });
  const core = new THREE.Mesh(new THREE.IcosahedronGeometry(0.75, 2), coreMat);
  core.position.y = 1.2; scene.add(core);
  const shell = new THREE.Mesh(new THREE.IcosahedronGeometry(1.15, 1), new THREE.MeshBasicMaterial({ color: 0xff8a3d, wireframe: true, transparent: true, opacity: 0.22 }));
  shell.position.copy(core.position); scene.add(shell);

  // replica towers
  const towerGeo = new THREE.BoxGeometry(1, 1, 1); towerGeo.translate(0, 0.5, 0);
  const ringGeo = new THREE.TorusGeometry(0.95, 0.05, 8, 48); ringGeo.rotateX(Math.PI / 2);
  const nodes = new Map(); // id -> {group, tower, ring, line, target, pos, state, flash}
  const towerShader = {
    vertexShader: `varying vec3 vN; varying float vY; void main(){ vN = normalize(normalMatrix*normal); vY = position.y;
      gl_Position = projectionMatrix * modelViewMatrix * vec4(position,1.0); }`,
    fragmentShader: `uniform vec3 uColor; uniform float uGlow; uniform float uAlpha; uniform float uTime; uniform float uWire;
      varying vec3 vN; varying float vY;
      void main(){ float top = max(dot(vN, normalize(vec3(0.3,1.0,0.4))), 0.0);
        float bands = uWire > 0.5 ? step(0.8, fract(vY*6.0 - uTime*1.5)) : 0.0;
        vec3 c = uColor*(0.35 + 0.65*top) + uColor*uGlow*(0.4 + 0.6*vY) + uColor*bands*1.5;
        gl_FragColor = vec4(c, uAlpha); }`,
  };

  function makeNode(r) {
    const color = new THREE.Color(vcol(r.version));
    const group = new THREE.Group();
    const mat = new THREE.ShaderMaterial({ ...towerShader, transparent: true,
      uniforms: { uColor: { value: color.clone() }, uGlow: { value: 0.5 }, uAlpha: { value: 1 }, uTime: { value: 0 }, uWire: { value: 0 } } });
    const tower = new THREE.Mesh(towerGeo, mat); tower.scale.set(0.9, 0.4, 0.9);
    const ring = new THREE.Mesh(ringGeo, new THREE.MeshBasicMaterial({ color: color.clone().multiplyScalar(1.6) }));
    ring.position.y = 0.04;
    group.add(tower, ring); scene.add(group);
    const lineGeo = new THREE.BufferGeometry().setFromPoints([new THREE.Vector3(), new THREE.Vector3()]);
    const line = new THREE.Line(lineGeo, new THREE.LineBasicMaterial({ color, transparent: true, opacity: 0.18 }));
    scene.add(line);
    const label = document.createElement("div"); label.className = "tl"; $("labels").appendChild(label);
    return { group, tower, ring, line, label, mat, pos: new THREE.Vector3(), target: new THREE.Vector3(), r, flash: 0, heal: 0, h: 0.4 };
  }

  function sync(replicas) {
    const shown = replicas.filter((r) => r.state !== "stopped");
    const ids = new Set(shown.map((r) => r.id));
    for (const [id, n] of nodes) if (!ids.has(id)) {
      n.leaving = (n.leaving || 0) + 1;
      if (n.leaving > 3) { scene.remove(n.group); scene.remove(n.line); n.label.remove(); nodes.delete(id); }
    }
    const sorted = [...shown].sort((a, b) => a.id.localeCompare(b.id, undefined, { numeric: true }));
    const R = 5.2 + Math.max(0, sorted.length - 4) * 0.7;
    const offset = sorted.length === 1 ? Math.PI / 2 : sorted.length === 2 ? 0 : Math.PI / 2;
    sorted.forEach((r, i) => {
      let n = nodes.get(r.id);
      if (!n) { n = makeNode(r); nodes.set(r.id, n); const a0 = (i / Math.max(1, sorted.length)) * Math.PI * 2; n.pos.set(Math.cos(a0) * R * 1.6, 0, Math.sin(a0) * R * 1.6); }
      n.leaving = 0; n.r = r;
      const a = (i / sorted.length) * Math.PI * 2 + offset;
      n.target.set(Math.cos(a) * R, 0, Math.sin(a) * R);
    });
  }

  // particles: requests flying gateway <-> replica
  const MAXP = 600;
  const pGeo = new THREE.BufferGeometry();
  const pPos = new Float32Array(MAXP * 3), pCol = new Float32Array(MAXP * 3), pSize = new Float32Array(MAXP);
  pGeo.setAttribute("position", new THREE.BufferAttribute(pPos, 3));
  pGeo.setAttribute("color", new THREE.BufferAttribute(pCol, 3));
  pGeo.setAttribute("size", new THREE.BufferAttribute(pSize, 1));
  const pMat = new THREE.ShaderMaterial({
    transparent: true, depthWrite: false, blending: THREE.AdditiveBlending,
    vertexShader: `attribute float size; attribute vec3 color; varying vec3 vC;
      void main(){ vC = color; vec4 mv = modelViewMatrix*vec4(position,1.0); gl_PointSize = size * (220.0 / -mv.z); gl_Position = projectionMatrix*mv; }`,
    fragmentShader: `varying vec3 vC; void main(){ float d = length(gl_PointCoord - 0.5); if (d > 0.5) discard;
      float a = smoothstep(0.5, 0.0, d); gl_FragColor = vec4(vC * (1.0 + 2.0*a), a); }`,
  });
  scene.add(new THREE.Points(pGeo, pMat));
  const parts = [];
  function shoot(replicaId, version, back, ok = true, colorOverride) {
    const n = nodes.get(replicaId);
    if (!n || parts.length >= MAXP) return;
    const c = new THREE.Color(colorOverride || (back && !ok ? "#ff4d5e" : vcol(version)));
    parts.push({ n, back, t: 0, dur: 0.55 + Math.random() * 0.25, c, lift: 1.2 + Math.random() * 1.6, jitter: (Math.random() - 0.5) * 0.6 });
  }
  function failover(fromId) { shoot(fromId, "x", true, false, "#ff4d5e"); flash(fromId); }
  function flash(id, good = false) { const n = nodes.get(id); if (n) { if (good) n.heal = 1; else n.flash = 1; } }

  let mx = 0, my = 0;
  canvas.addEventListener("pointermove", (e) => { const r = canvas.getBoundingClientRect(); mx = ((e.clientX - r.left) / r.width) * 2 - 1; my = ((e.clientY - r.top) / r.height) * 2 - 1; });
  function resize() { const w = canvas.clientWidth, h = canvas.clientHeight; if (!w || !h) return; renderer.setSize(w, h, false); composer.setSize(w, h); bloom.setSize(w, h); camera.aspect = w / h; camera.updateProjectionMatrix(); }
  new ResizeObserver(resize).observe(canvas);

  const tmp = new THREE.Vector3(), a = new THREE.Vector3(), b = new THREE.Vector3(), ctl = new THREE.Vector3();
  let last = performance.now(), t = 0;
  function frame() {
    requestAnimationFrame(frame);
    const now = performance.now(), dt = Math.min((now - last) / 1000, 0.05); last = now; t += dt;
    const inflight = S.snap ? S.snap.replicas.reduce((s, r) => s + r.inflight, 0) : 0;
    coreMat.uniforms.uTime.value = t;
    coreMat.uniforms.uHeat.value += (Math.min(1.2, 0.25 + inflight * 0.04) - coreMat.uniforms.uHeat.value) * dt * 2;
    core.rotation.y += dt * 0.35; shell.rotation.y -= dt * 0.2; shell.rotation.x += dt * 0.07;
    const ang = Math.sin(t * 0.06) * 0.35 + mx * 0.25;
    camera.position.set(Math.sin(ang) * 13, 12.5 - my * 1.2, Math.cos(ang) * 13);
    camera.lookAt(0, 0.4, 0);

    const W = canvas.clientWidth, H = canvas.clientHeight;
    for (const n of nodes.values()) {
      const r = n.r;
      n.pos.lerp(n.target, Math.min(1, dt * 2.5));
      n.group.position.copy(n.pos);
      const kv = r.kv_total ? r.kv_used / r.kv_total : 0;
      const targetH = r.state === "dead" ? 0.05 : 0.35 + kv * 3.0 + Math.min(r.inflight, 20) * 0.08;
      n.h += (targetH - n.h) * Math.min(1, dt * 4);
      n.tower.scale.y = n.h;
      n.flash = Math.max(0, n.flash - dt * 1.2); n.heal = Math.max(0, n.heal - dt * 1.2);
      const u = n.mat.uniforms; u.uTime.value = t;
      const base = new THREE.Color(r.state === "dead" ? "#ff4d5e" : vcol(r.version));
      if (n.flash > 0) base.lerp(new THREE.Color("#ff2238"), n.flash);
      u.uColor.value.copy(base);
      u.uWire.value = r.state === "starting" ? 1 : 0;
      u.uAlpha.value = r.state === "starting" ? 0.55 + 0.25 * Math.sin(t * 5) : r.state === "draining" ? 0.4 : 1;
      u.uGlow.value = (r.state === "ready" ? 0.5 + Math.min(r.inflight, 10) * 0.08 : 0.15) + n.heal * 1.5 + n.flash * 1.5;
      n.ring.scale.setScalar(r.state === "draining" ? 0.6 + 0.1 * Math.sin(t * 4) : 1 + n.heal * 0.6);
      const lp = n.line.geometry.attributes.position;
      lp.setXYZ(0, core.position.x, 0.25, core.position.z); lp.setXYZ(1, n.pos.x, 0.25, n.pos.z); lp.needsUpdate = true;
      n.line.material.opacity = r.state === "ready" ? 0.12 + Math.min(r.inflight, 10) * 0.04 : 0.05;
      // label above the tower
      tmp.set(n.pos.x, n.h + 0.9, n.pos.z).project(camera);
      n.label.style.left = `${(tmp.x * 0.5 + 0.5) * W}px`; n.label.style.top = `${(-tmp.y * 0.5 + 0.5) * H}px`;
      n.label.style.color = vcol(r.version);
      n.label.innerHTML = `<b>${esc(r.id)}</b>${esc(r.version)}<br><span>${r.state === "ready" ? `${r.inflight} in flight` : r.state}</span>`;
      n.label.style.display = tmp.z < 1 ? "block" : "none";
    }

    // particles along quadratic arcs
    let k = 0;
    for (let i = parts.length - 1; i >= 0; i--) {
      const p = parts[i]; p.t += dt / p.dur;
      if (p.t >= 1 || !nodes.has(p.n.r.id)) { parts.splice(i, 1); continue; }
    }
    for (const p of parts) {
      const s = p.back ? 1 - p.t : p.t;
      a.set(core.position.x, core.position.y, core.position.z);
      b.set(p.n.pos.x, Math.max(0.4, p.n.h), p.n.pos.z);
      ctl.addVectors(a, b).multiplyScalar(0.5); ctl.y += p.lift; ctl.x += p.jitter; ctl.z += p.jitter;
      const u1 = 1 - s;
      pPos[k * 3] = u1 * u1 * a.x + 2 * u1 * s * ctl.x + s * s * b.x;
      pPos[k * 3 + 1] = u1 * u1 * a.y + 2 * u1 * s * ctl.y + s * s * b.y;
      pPos[k * 3 + 2] = u1 * u1 * a.z + 2 * u1 * s * ctl.z + s * s * b.z;
      pCol[k * 3] = p.c.r; pCol[k * 3 + 1] = p.c.g; pCol[k * 3 + 2] = p.c.b;
      pSize[k] = 0.55 * Math.sin(Math.PI * Math.min(1, p.t * 1.15)) + 0.15;
      k++;
    }
    pGeo.setDrawRange(0, k);
    pGeo.attributes.position.needsUpdate = true; pGeo.attributes.color.needsUpdate = true; pGeo.attributes.size.needsUpdate = true;
    composer.render();
  }
  frame();
  // core label
  const coreLabel = document.createElement("div"); coreLabel.className = "tl core"; coreLabel.textContent = "GATEWAY"; $("labels").appendChild(coreLabel);
  setInterval(() => {
    tmp.set(0, 2.7, 0).project(camera);
    coreLabel.style.left = `${(tmp.x * 0.5 + 0.5) * canvas.clientWidth}px`; coreLabel.style.top = `${(-tmp.y * 0.5 + 0.5) * canvas.clientHeight}px`;
  }, 100);
  return { sync, shoot, failover, flash };
})();

// --------------------------------------------------------------- panels
let dirty = true;
function render() {
  const s = S.snap; if (!s) return;
  const live = s.replicas.filter((r) => r.state !== "stopped");
  const ready = live.filter((r) => r.state === "ready");
  // chips
  $("chips").innerHTML = [
    ["stable", s.stable], ["replicas", `${ready.length} ready / ${live.length}`], ["rps", s.all.rps],
    ["p95 TTFT", s.all.p95_ttft_ms != null ? `${Math.round(s.all.p95_ttft_ms)} ms` : "-"],
    ["failovers (20s)", s.all.failovers],
  ].map(([k, v]) => `<span class="chip">${k} <b>${esc(v)}</b></span>`).join("");

  // replica cards
  $("rep-count").textContent = `${ready.length} ready`;
  $("replicas").innerHTML = live.sort((a, b) => a.id.localeCompare(b.id, undefined, { numeric: true })).map((r) => {
    const kv = r.kv_total ? Math.round((100 * r.kv_used) / r.kv_total) : 0;
    return `<div class="rep ${r.state}" style="--c:${vcol(r.version)}">
      <div class="rep-h"><span class="rep-id">${esc(r.id)}</span><span class="vchip">${esc(r.version)}</span><span class="st ${r.state}">${r.state}</span></div>
      <div class="rep-m"><div>in flight<b>${r.inflight}</b></div><div>queued<b>${r.waiting}</b></div><div>tok/s<b>${Math.round(r.gen_tps)}</b></div><div>served<b>${r.served}</b></div></div>
      <div class="rep-bar" title="KV cache ${kv}%"><i style="width:${kv}%"></i></div>
      <div class="rep-h" style="margin-top:6px"><span class="mono dim" style="font-size:10px">kv ${kv}% &middot; prefix hits ${Math.round(r.prefix_hit_rate * 100)}%</span>
      ${r.state === "ready" ? `<a href="http://${location.hostname}:${r.port}/" target="_blank" style="margin-left:auto">engine console &rarr;</a>` : ""}</div>
    </div>`;
  }).join("") || `<div class="empty">Starting replicas...</div>`;

  // version legend
  $("versions").innerHTML = Object.entries(s.versions).map(([v, st]) =>
    `<span class="vl" style="--c:${vcol(v)}"><i></i>${esc(v)} <em>${Math.round(st.weight * 100)}% &middot; ${st.rps} rps${st.quality != null ? ` &middot; q ${st.quality.toFixed(2)}` : ""}</em></span>`).join("");

  renderRollout(s.rollout);
  renderAutoscaler(s.autoscaler);
  dirty = false;
}

function renderRollout(ro) {
  $("ro-state").textContent = ro.state === "idle" ? `stable: ${ro.stable}` : `${ro.state}: ${ro.canary}`;
  $("ro-stages").innerHTML = ro.stages.map((w, i) => {
    let cls = "", fill = 0;
    if (ro.state === "canary" || ro.state === "promoting") {
      if (i < ro.stage || ro.state === "promoting") cls = "done";
      else if (i === ro.stage) { cls = "active"; fill = Math.min(100, (100 * (ro.stage_elapsed || 0)) / ro.rules.stage_s); }
    }
    return `<div class="stg ${cls}"><i style="width:${fill}%"></i><span>${Math.round(w * 100)}%</span></div>`;
  }).join("");
  const ws = Object.entries(ro.weights);
  $("ro-weights").innerHTML = ws.map(([v, w]) => `<i style="--c:${vcol(v)};width:${w * 100}%" title="${esc(v)} ${Math.round(w * 100)}%"></i>`).join("");
  const fmt = (x) => x == null ? "-" : typeof x === "number" ? (Math.abs(x) < 1 && x !== 0 ? x.toFixed(3) : Math.round(x * 10) / 10) : esc(x);
  $("ro-checks").innerHTML = (ro.checks || []).map((c) =>
    `<div class="chk-row ${c.pass ? "pass" : "fail"}"><span class="ic">${c.pass ? "&#10003;" : "&#10007;"}</span><span>${esc(c.name)}</span>
      <span class="vals">canary <b>${fmt(c.canary)}</b> &middot; stable ${fmt(c.stable)} &middot; limit ${fmt(c.limit)}</span></div>`).join("")
    || `<div class="empty" style="padding:8px">Pick a version and press <b>Canary</b>. Try <span class="mono">v3-rhymer</span> (should pass), <span class="mono">v3-slow</span> or <span class="mono">v3-broken</span> (should roll back).</div>`;
  $("ro-history").innerHTML = (ro.history || []).slice().reverse().slice(0, 5).map((h) =>
    `<div class="hist"><b class="${h.outcome}">${h.outcome.replace("_", " ")}</b><span><span class="mono">${esc(h.version)}</span> ${esc(h.reason)}</span></div>`).join("");
}

function renderAutoscaler(as) {
  const sg = as.signal || {};
  $("as-signal").textContent = `${as.enabled ? "on" : "off"} · load ${sg.load ?? "-"} / target ${as.policy.target_load}`;
  $("as-log").innerHTML = (as.decisions || []).slice().reverse().slice(0, 6).map((d) =>
    `<div class="as-row"><time>${new Date(d.t * 1000).toLocaleTimeString()}</time><b class="${d.action}">${d.action}</b><span>${esc(d.why)}</span></div>`).join("")
    || `<div class="empty" style="padding:6px">No decisions yet. Send <b>spike</b> traffic and watch replicas get added, then removed when it calms down.</div>`;
  chart($("as-chart"), (c, w, h) => {
    const hist = S.scaleHist; if (hist.length < 2) return;
    const maxN = Math.max(as.policy.max_replicas, ...hist.map((x) => x.alive)) + 0.5;
    const X = (i) => (i / (hist.length - 1)) * w, Y = (v) => h - 4 - (v / maxN) * (h - 10);
    const maxL = Math.max(as.policy.target_load * 2, ...hist.map((x) => x.load));
    c.strokeStyle = "rgba(255,179,71,.35)"; c.setLineDash([3, 3]);
    const ty = h - 4 - (as.policy.target_load / maxL) * (h - 10); c.beginPath(); c.moveTo(0, ty); c.lineTo(w, ty); c.stroke(); c.setLineDash([]);
    c.beginPath(); hist.forEach((x, i) => { const y = h - 4 - (x.load / maxL) * (h - 10); i ? c.lineTo(X(i), y) : c.moveTo(X(i), y); });
    c.strokeStyle = "rgba(255,179,71,.6)"; c.lineWidth = 1; c.stroke();
    c.beginPath(); hist.forEach((x, i) => { i ? (c.lineTo(X(i), Y(hist[i - 1].alive)), c.lineTo(X(i), Y(x.alive))) : c.moveTo(X(i), Y(x.alive)); });
    c.strokeStyle = "#66e3a0"; c.lineWidth = 2; c.shadowColor = "#66e3a0"; c.shadowBlur = 8; c.stroke(); c.shadowBlur = 0;
    c.fillStyle = "#55555f"; c.font = "9.5px ui-monospace, monospace"; c.fillText(`replicas (green) · load vs target (amber)`, 4, 10);
  });
}

function chart(cv, draw) {
  const dpr = devicePixelRatio || 1, w = cv.clientWidth, h = cv.clientHeight;
  if (!w || !h) return;
  if (cv.width !== Math.round(w * dpr) || cv.height !== Math.round(h * dpr)) { cv.width = Math.round(w * dpr); cv.height = Math.round(h * dpr); }
  const c = cv.getContext("2d"); c.setTransform(dpr, 0, 0, dpr, 0, 0); c.clearRect(0, 0, w, h); draw(c, w, h);
}

// ------------------------------------------------------------ controls
async function post(url, body) {
  const r = await fetch(url, { method: "POST", headers: { "Content-Type": "application/json" }, body: JSON.stringify(body || {}) });
  const j = await r.json().catch(() => ({}));
  if (!r.ok) { const msg = j.reason || j.detail || r.statusText; banner("bad", "Request refused", msg); return null; }
  return j;
}
function fillDeploy() {
  const reg = S.snap.registry;
  $("deploy-v").innerHTML = Object.entries(reg).map(([v, info]) =>
    `<option value="${esc(v)}" ${info.available ? "" : "disabled"} title="${esc(info.description)}">${esc(v)}${info.available ? "" : " (missing)"}</option>`).join("");
  const pick = Object.keys(reg).find((v) => v !== S.snap.stable && reg[v].available);
  if (pick) $("deploy-v").value = pick;
}
document.querySelectorAll("#traffic button").forEach((b) => b.onclick = () => post("/cluster/load", { pattern: b.dataset.p }));
$("btn-deploy").onclick = async () => {
  const v = $("deploy-v").value;
  const r = await fetch("/cluster/rollout", { method: "POST", headers: { "Content-Type": "application/json" }, body: JSON.stringify({ version: v }) });
  const j = await r.json();
  if (!r.ok) {
    banner("bad", `${v} blocked`, j.reason || j.detail);
    if (j.checks && confirm(`${v} was blocked by the offline eval gate:\n${j.reason}\n\nForce it to the canary anyway (to watch the live gates catch it)?`)) post("/cluster/rollout", { version: v, force: true });
  }
};
$("btn-rollback").onclick = () => post("/cluster/rollback");
$("btn-kill").onclick = () => post("/cluster/kill", {});
$("routing").onchange = () => post("/cluster/config", { routing: $("routing").value });
$("autoscale").onchange = () => post("/cluster/config", { autoscale: $("autoscale").checked });

let bannerT;
function banner(kind, title, sub = "") {
  const el = $("banner"); el.className = `banner show ${kind}`; el.innerHTML = `${esc(title)}${sub ? `<small>${esc(sub)}</small>` : ""}`;
  clearTimeout(bannerT); bannerT = setTimeout(() => el.classList.remove("show"), 5000);
}
function toast(msg) { const t = $("toast"); t.textContent = msg; t.style.display = "block"; clearTimeout(toast._t); toast._t = setTimeout(() => (t.style.display = "none"), 4000); }

setInterval(() => { if (dirty) render(); }, 250);
connect();
