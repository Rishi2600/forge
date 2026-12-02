// Forge Cluster console.
// Subscribes to /cluster/events and renders: a 3D topology (gateway core,
// replica towers, live request particles), replica cards, the canary rollout
// with its gate checks, autoscaler decisions, traffic, and the Lab leaderboard.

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
// placeholder until the three.js gateway/replica view lands
const topo = { sync() {}, shoot() {}, failover() {}, flash() {} };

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
