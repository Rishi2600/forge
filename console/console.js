// Forge live console.
// Subscribes to /ws/events and renders the engine's internals:
//   - a 3D field of KV-cache blocks (three.js + bloom)
//   - request lanes with streaming text
//   - a batch timeline (one column per engine step)
//   - speculative-decoding accept/reject chips, metrics, prefix-cache stats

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
  field.build(eng.num_blocks);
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
// placeholder until the three.js view of the KV cache lands
const field = { build() {}, update() {}, flashOwner() {} };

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

// ------------------------------------------------------------- loop
setInterval(() => {
  if (S.dirtyLanes) { S.dirtyLanes = false; renderLanes(); }
  if (S.metricsDirty) { S.metricsDirty = false; renderMetrics(); }
}, 100);
renderLanes();
connect();
