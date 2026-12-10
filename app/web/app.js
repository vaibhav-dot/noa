// Noa phone app: live cues (brain / muscle / cardiac), desk mode, session summary, daily readiness.
"use strict";

const COL = { brain: "#e2542b", muscle: "#141414", cardiac: "#4a78a8" };   // noawearable.com palette
const ICON = {
  brain: '<svg viewBox="0 0 24 24" fill="none" stroke="{c}" stroke-width="2" stroke-linecap="round" stroke-linejoin="round"><path d="M9 4a3 3 0 0 0-3 3 3 3 0 0 0-2 5 3 3 0 0 0 2 5 3 3 0 0 0 6 1V5a2 2 0 0 0-3-1zM15 4a3 3 0 0 1 3 3 3 3 0 0 1 2 5 3 3 0 0 1-2 5 3 3 0 0 1-6 1"/></svg>',
  muscle: '<svg viewBox="0 0 24 24" fill="none" stroke="{c}" stroke-width="2" stroke-linecap="round" stroke-linejoin="round"><circle cx="13" cy="4" r="2"/><path d="M9 20l2-6 3 3v4M7 11l3-3 4 1 3 3M5 20h4"/></svg>',
  cardiac: '<svg viewBox="0 0 24 24" fill="none" stroke="{c}" stroke-width="2" stroke-linecap="round" stroke-linejoin="round"><path d="M20.8 5.6a5 5 0 0 0-7.8.6L12 7.4l-1-1.2a5 5 0 0 0-7.8 6.4L12 21l8.8-8.4a5 5 0 0 0 0-7"/><path d="M3 12h5l2-3 3 6 2-3h6"/></svg>',
  ok: '<svg viewBox="0 0 24 24" fill="none" stroke="#e2542b" stroke-width="2" stroke-linecap="round" stroke-linejoin="round"><circle cx="12" cy="12" r="9"/><path d="M8 12l3 3 5-6"/></svg>',
};
const icon = (k, c) => ICON[k].replace("{c}", c || COL[k] || "#9b978f");
const SIG = {  // what each card shows from the history rows
  brain: { key: "hbo", unit: "µM", fmt: v => (v >= 0 ? "+" : "") + v.toFixed(2), live: "hbo", name: "Brain", sub: "dHbO" },
  muscle: { key: "fatigue", unit: "", fmt: v => v.toFixed(0), live: "fatigue", name: "Muscle", sub: "Fatigue Index" },
  cardiac: { key: "hr", unit: "bpm", fmt: v => v.toFixed(0), live: "hr", name: "Cardiac", sub: "heart rate" },
};
const STATUS_TEXT = { waiting: "waiting", calibrating: "calibrating", ok: "ok", watch: "watch", cue: "fatigue", "no signal": "no signal" };
const KSS_EVERY_S = 300;

let S = { history: [], cues: [], states: {}, live: {}, mode: null, t: null, session: null, marks: [] };
let soundOn = false, audio = null, lastCueSeen = 0, activeCue = null, activeUntil = 0;

const $ = id => document.getElementById(id);
const mmss = s => s == null || !isFinite(s) ? "--:--" :
  `${String(Math.floor(Math.max(0, s) / 60)).padStart(2, "0")}:${String(Math.floor(Math.max(0, s) % 60)).padStart(2, "0")}`;

// ---------------------------------------------------------------- navigation
document.querySelectorAll("nav button").forEach(b => b.onclick = () => show(b.dataset.view));
function show(v) {
  document.querySelectorAll("nav button").forEach(b => b.classList.toggle("active", b.dataset.view === v));
  document.querySelectorAll(".view").forEach(s => s.classList.toggle("active", s.id === "view-" + v));
  if (v === "summary") loadSessions();
  if (v === "ready") loadReadiness();
  drawAll();
}

// ---------------------------------------------------------------- connection
let ws, backoff = 1000;
function connect() {
  ws = new WebSocket(`${location.protocol === "https:" ? "wss" : "ws"}://${location.host}/ws`);
  ws.onopen = () => { $("conn").classList.add("on"); backoff = 1000; };
  ws.onclose = () => { $("conn").classList.remove("on"); setTimeout(connect, backoff); backoff = Math.min(backoff * 2, 10000); };
  ws.onmessage = e => {
    const m = JSON.parse(e.data);
    if (m.type === "hello") {
      Object.assign(S, m); S.history = m.history || [];
      lastCueSeen = (m.cues || []).length;
      $("session").textContent = `${m.session.subject || ""} · ${m.session.mode}${m.session.replay ? ` · replay ${m.session.speed}×` : ""}`;
      if (m.session.mode === "desk" && !location.hash) show("desk");
    } else if (m.type === "state") {
      for (const row of m.history_tail || []) if (!S.history.length || row.t > S.history[S.history.length - 1].t) S.history.push(row);
      Object.assign(S, m);
    } else if (m.type === "cue") {
      cue(m);
      return;
    }
    render();
  };
}
const send = msg => ws && ws.readyState === 1 && ws.send(JSON.stringify(msg));

// ---------------------------------------------------------------- cues: colour + icon + text, tone/voice, vibration
const TONES = { brain: [[880, .18], [660, .3]], muscle: [[440, .1], [0, .07], [440, .1], [0, .07], [440, .1]], cardiac: [[220, .09], [0, .06], [260, .16]] };
const BUZZ = { brain: [400, 150, 400], muscle: [150, 80, 150, 80, 150], cardiac: [100, 60, 250] };
const SAY = { brain: "Brain fatigue. Oxygenation is falling.", muscle: "Muscle fatigue. Movement is breaking down.", cardiac: "Cardiac drift. Heart rate rising for the same work." };

function beep(kind) {
  if (!audio) return;
  let t = audio.currentTime + .02;
  for (const [f, d] of TONES[kind]) {
    if (f) {
      const o = audio.createOscillator(), g = audio.createGain();
      o.frequency.value = f; o.type = "sine";
      g.gain.setValueAtTime(0, t); g.gain.linearRampToValueAtTime(.4, t + .02); g.gain.linearRampToValueAtTime(0, t + d);
      o.connect(g).connect(audio.destination); o.start(t); o.stop(t + d + .02);
    }
    t += d;
  }
}
function cue(c) {
  S.cues.push(c);
  activeCue = c; activeUntil = Date.now() + 20000;
  if (soundOn) {
    beep(c.type);
    if (navigator.vibrate) navigator.vibrate(BUZZ[c.type]);
    if ("speechSynthesis" in window) setTimeout(() => speechSynthesis.speak(new SpeechSynthesisUtterance(
      S.mode === "desk" && c.type === "brain" ? "Brain fatigue. Time for a short break." : SAY[c.type])), 900);
  }
  const f = $("flash"); f.style.background = COL[c.type]; f.classList.add("show"); setTimeout(() => f.classList.remove("show"), 600);
  render();
}
$("sound").onclick = () => {
  soundOn = !soundOn;
  if (soundOn && !audio) audio = new (window.AudioContext || window.webkitAudioContext)();
  if (soundOn) { audio.resume(); beep("brain"); if ("speechSynthesis" in window) speechSynthesis.speak(new SpeechSynthesisUtterance("Cues on")); }
  $("sound").textContent = soundOn ? "Sound, voice and vibration on (tap to mute)" : "Enable sound, voice and vibration";
};

// ---------------------------------------------------------------- live view
function render() {
  $("elapsed").textContent = mmss(S.t);
  $("phase").textContent = S.ended ? "session ended" : S.phase === "task" ? (S.mode === "desk" ? "working" : "riding") : "setup / baseline";
  const b = $("banner");
  const held = ["brain", "muscle", "cardiac"].find(k => ((S.states || {})[k] || {}).status === "cue");
  const current = activeCue && Date.now() < activeUntil ? activeCue
    : held ? { type: held, message: (S.cues.filter(c => c.type === held).pop() || {}).message || "" } : null;
  b.className = "banner " + (current ? current.type : "ok");
  $("banner-icon").innerHTML = current ? icon(current.type, "#fff") : icon("ok");
  if (current) {
    $("banner-title").textContent = `${SIG[current.type].name} fatigue`;
    $("banner-text").textContent = S.mode === "desk" && current.type === "brain" ? "Brain oxygenation is falling: take a short break." : current.message;
  } else if (S.phase !== "task") {
    $("banner-title").textContent = S.session ? "Getting ready" : "Waiting for the session";
    $("banner-text").textContent = S.session ? "Fit check and baseline on the laptop; cues start after the task begins." : "Start the recorder and python3 -m app on the laptop.";
  } else {
    const cal = Object.values(S.states || {}).some(s => s.status === "calibrating");
    $("banner-title").textContent = cal ? "Learning your reference" : "No fatigue detected";
    $("banner-text").textContent = cal ? "The first minutes set your personal baseline."
      : S.mode === "desk" ? "Brain oxygenation is within your usual range." : "Brain, muscle and heart are within your usual range.";
  }
  const cards = $("cards");
  if (!cards.children.length) for (const k of ["brain", "muscle", "cardiac"]) {
    const d = document.createElement("div");
    d.className = "card"; d.id = "card-" + k; d.style.borderLeftColor = COL[k];
    d.innerHTML = `<div class="top">${icon(k)}<span class="name">${SIG[k].name} <span class="muted small">${SIG[k].sub}</span></span>
      <span class="val"></span><span class="pill"></span></div><div class="detail"></div><canvas></canvas>`;
    cards.appendChild(d);
  }
  for (const k of ["brain", "muscle", "cardiac"]) {
    const st = (S.states || {})[k] || { status: "waiting", detail: "" };
    const el = $("card-" + k), v = (S.live || {})[SIG[k].live];
    el.classList.toggle("cue", st.status === "cue");
    el.querySelector(".val").textContent = v == null ? "–" : SIG[k].fmt(v) + (SIG[k].unit ? " " + SIG[k].unit : "");
    const p = el.querySelector(".pill");
    p.className = "pill " + (st.status === "cue" ? "cue " + k : st.status === "watch" ? "watch" : st.status === "ok" ? "ok" : "");
    p.textContent = STATUS_TEXT[st.status] || st.status;
    el.querySelector(".detail").textContent = st.detail || "";
  }
  const log = $("cue-log");
  log.innerHTML = S.cues.length ? S.cues.slice().reverse().map(c =>
    `<li>${icon(c.type)}<span class="t">${mmss(c.t)}</span><span>${c.message}</span></li>`).join("") : '<li class="muted">none yet</li>';
  renderDesk();
  drawAll();
}

function spark(canvas, rows, key, colour, cues, span = 600) {
  const r = canvas.getBoundingClientRect(); if (!r.width) return;
  const dpr = devicePixelRatio || 1; canvas.width = r.width * dpr; canvas.height = r.height * dpr;
  const g = canvas.getContext("2d"); g.scale(dpr, dpr);
  const tEnd = rows.length ? rows[rows.length - 1].t : 0, t0 = Math.max(0, tEnd - span);
  const pts = rows.filter(x => x.t >= t0 && x[key] != null);
  if (pts.length < 2) return;
  const ys = pts.map(p => p[key]); let lo = Math.min(...ys), hi = Math.max(...ys); if (hi - lo < 1e-6) { hi += 1; lo -= 1; }
  const X = t => (t - t0) / Math.max(span, tEnd - t0) * r.width, Y = y => r.height - 3 - (y - lo) / (hi - lo) * (r.height - 6);
  for (const c of cues) if (c.t >= t0) { g.fillStyle = colour + "33"; g.fillRect(X(c.t) - 1, 0, 3, r.height); }
  g.strokeStyle = colour; g.lineWidth = 1.6; g.beginPath();
  pts.forEach((p, i) => i ? g.lineTo(X(p.t), Y(p[key])) : g.moveTo(X(p.t), Y(p[key]))); g.stroke();
}
function drawAll() {
  for (const k of ["brain", "muscle", "cardiac"]) {
    const el = $("card-" + k); if (el) spark(el.querySelector("canvas"), S.history, SIG[k].key, COL[k], S.cues.filter(c => c.type === k));
  }
  const db = $("desk-brain").querySelector("canvas");
  if (db) spark(db, S.history, "hbo", COL.brain, S.cues.filter(c => c.type === "brain"), 1800);
}

// ---------------------------------------------------------------- desk mode
$("kss").innerHTML = [1, 2, 3, 4, 5, 6, 7, 8, 9].map(n => `<button data-k="${n}">${n}</button>`).join("");
$("kss").onclick = e => {
  const k = e.target.dataset.k; if (!k) return;
  send({ type: "mark", label: `kss ${k}` });
  lastKss = S.t; e.target.style.background = "#f2c3ad"; setTimeout(() => e.target.style.background = "", 800);
  $("desk-note").textContent = `Rated ${k} at ${mmss(S.t)}.`;
};
let lastKss = 0, kssPrompted = 0, paused = false;
$("pause").onclick = () => {
  paused = !paused;
  send({ type: "mark", label: paused ? "pause start" : "pause end" });
  $("pause").textContent = paused ? "Resume work" : "Pause (break)";
  $("desk-note").textContent = paused ? "Paused. Keep the headband on and still; brain cues wait 60 s after you resume." : "";
};
function renderDesk() {
  const bc = $("desk-brain");
  if (!bc.children.length) bc.innerHTML = `<div class="card" style="border-left-color:${COL.brain}"><div class="top">${icon("brain")}
    <span class="name">Prefrontal oxygenation <span class="muted small">dHbO, last 30 min</span></span><span class="val"></span><span class="pill"></span></div>
    <div class="detail"></div><canvas style="height:90px"></canvas></div>`;
  const st = (S.states || {}).brain || { status: "waiting", detail: "" }, v = (S.live || {}).hbo;
  bc.querySelector(".val").textContent = v == null ? "–" : SIG.brain.fmt(v) + " µM";
  const p = bc.querySelector(".pill"); p.className = "pill " + (st.status === "cue" ? "cue brain" : st.status === "ok" ? "ok" : st.status === "watch" ? "watch" : "");
  p.textContent = STATUS_TEXT[st.status] || st.status;
  bc.querySelector(".detail").textContent = (S.hb_source ? S.hb_source + " · " : "") + (st.detail || "");
  $("desk-time").textContent = S.phase === "task" ? mmss(S.t) : "--:--";
  const kssMarks = (S.marks || []).filter(m => /^kss|kss:/i.test(m.label)).map(m => m.t);
  const last = Math.max(lastKss || 0, ...kssMarks, 0);
  const due = S.phase === "task" && S.mode === "desk" ? last + KSS_EVERY_S - S.t : null;
  $("desk-next").textContent = due == null ? "--:--" : due <= 0 ? "now" : mmss(due);
  $("kss").classList.toggle("due", due != null && due <= 0);
  if (due != null && due <= 0 && kssPrompted < last + KSS_EVERY_S && !paused) {
    kssPrompted = last + KSS_EVERY_S;
    if (soundOn) { beep("muscle"); navigator.vibrate && navigator.vibrate(200); }
  }
}

// ---------------------------------------------------------------- summary
async function loadSessions() {
  const r = await fetch("/api/sessions").then(r => r.json());
  const pick = $("pick"), keep = pick.value;
  const items = r.sessions.filter(s => s.has_data);
  pick.innerHTML = items.map(s => `<option value="${s.id}">${s.id.slice(0, 8)} · ${s.subject} · ${s.activity}${r.live && r.live.id === s.id ? " (live)" : ""}</option>`).join("");
  if (keep) pick.value = keep;
  pick.onchange = () => loadSummary(pick.value);
  if (pick.value) loadSummary(pick.value);
}
async function loadSummary(id) {
  const box = $("summary"); box.innerHTML = '<p class="muted">analysing…</p>';
  const s = await fetch("/api/summary?id=" + encodeURIComponent(id)).then(r => r.json());
  if (s.error) { box.innerHTML = `<p class="muted">${s.error}</p>`; return; }
  const order = s.order.length ? s.order.map(o => `<span class="chip ${o.type}">${SIG[o.type].name} ${mmss(o.t)}</span>`).join('<span class="muted">→</span>')
    : '<span class="muted">no fatigue cues</span>';
  box.innerHTML = `
    <p class="muted small">${s.subject} · ${s.mode} · ${mmss(s.duration_s)} on task · brain signal: ${s.hb_source}${s.notes.length ? " · " + s.notes.join("; ") : ""}</p>
    <h3>Order of first cues</h3><div class="chips">${order}</div>
    <canvas id="chart" class="chart"></canvas>
    <h3>All cues</h3>
    <table><tr><th>time</th><th>type</th><th>value</th></tr>${s.cues.map(c =>
      `<tr><td>${mmss(c.t)}</td><td style="color:${COL[c.type]}">${SIG[c.type].name}</td><td>${c.value == null ? "–" : SIG[c.type].fmt(c.value)} ${SIG[c.type].unit}</td></tr>`).join("") || '<tr><td colspan="3" class="muted">none</td></tr>'}</table>
    ${s.marks.length ? `<h3>Marks</h3><table>${s.marks.map(m => `<tr><td>${mmss(m.t)}</td><td>${m.label}</td></tr>`).join("")}</table>` : ""}
    <p class="muted small">Cues are rule-based: a pattern must hold for 30 s against your own reference from the first minutes of the task.</p>`;
  drawSummary($("chart"), s);
}
function drawSummary(canvas, s) {
  const r = canvas.getBoundingClientRect(), dpr = devicePixelRatio || 1;
  canvas.width = r.width * dpr; canvas.height = r.height * dpr;
  const g = canvas.getContext("2d"); g.scale(dpr, dpr);
  const panels = ["brain", "muscle", "cardiac"].filter(k => s.history.some(h => h[SIG[k].key] != null));
  const T = Math.max(s.duration_s, 1), L = 8, R = r.width - 8, ph = (r.height - 22) / Math.max(panels.length, 1);
  g.font = '11px "Helvetica Neue", Helvetica, Arial, sans-serif';
  panels.forEach((k, i) => {
    const top = 4 + i * ph, h = ph - 10, key = SIG[k].key, pts = s.history.filter(x => x[key] != null);
    const ys = pts.map(p => p[key]); let lo = Math.min(...ys), hi = Math.max(...ys); if (hi - lo < 1e-6) { hi++; lo--; }
    const X = t => L + t / T * (R - L), Y = y => top + h - (y - lo) / (hi - lo) * h;
    for (const c of s.cues.filter(c => c.type === k)) { g.fillStyle = COL[k] + "55"; g.fillRect(X(c.t) - 1.5, top, 3, h); }
    g.strokeStyle = COL[k]; g.lineWidth = 1.5; g.beginPath();
    pts.forEach((p, j) => j ? g.lineTo(X(p.t), Y(p[key])) : g.moveTo(X(p.t), Y(p[key]))); g.stroke();
    g.fillStyle = "#5f5c57"; g.fillText(`${SIG[k].name} · ${SIG[k].sub}${SIG[k].unit ? " (" + SIG[k].unit + ")" : ""}`, L + 2, top + 10);
  });
  g.fillStyle = "#9b978f";
  for (let m = 0; m <= T / 60; m += T > 900 ? 5 : 2) {
    const x = L + m * 60 / T * (R - L);
    if (x < R - 16) g.fillText(`${m}m`, Math.max(L, x - 6), r.height - 4);
  }
}

// ---------------------------------------------------------------- readiness
async function loadReadiness() {
  const r = await fetch("/api/readiness").then(r => r.json()), box = $("ready");
  if (!r.today) { box.innerHTML = `<p class="muted">${r.message}</p>`; return; }
  const t = r.today.pre;
  box.innerHTML = `
    <div class="card"><div class="muted">today · ${r.subject} · ${(r.today.started || "").slice(0, 10)}</div>
      <div class="status-big ${r.status.replace(" ", "-")}">${r.status}</div><div>${r.message}</div>
      <p class="muted small">Reaction time ${t.median_rt_ms.toFixed(0)} ms · lapses ${t.lapse_pct.toFixed(0)} %${r.usual ? ` · usual ${r.usual.median_rt_ms.toFixed(0)} ms, ${r.usual.lapse_pct.toFixed(0)} % (${r.slower_pct > 0 ? "+" : ""}${r.slower_pct} %)` : ""}</p>
      ${r.today.notes ? `<p class="muted small">${r.today.notes}</p>` : ""}</div>
    <h3>Reaction time before → after each session</h3>
    <table><tr><th>date</th><th>RT (ms)</th><th>lapses (%)</th></tr>${r.history.slice().reverse().map(h =>
      `<tr><td>${(h.started || "").slice(5, 10)}</td><td>${h.pre.median_rt_ms.toFixed(0)}${h.post ? " → " + h.post.median_rt_ms.toFixed(0) : ""}</td>
       <td>${h.pre.lapse_pct.toFixed(0)}${h.post ? " → " + h.post.lapse_pct.toFixed(0) : ""}</td></tr>`).join("")}</table>
    <p class="muted small">From the 3-min PVT-B before each desk session, compared with your own earlier tests.</p>`;
}

// ---------------------------------------------------------------- start
addEventListener("resize", drawAll);
render();
connect();
if (["live", "desk", "summary", "ready"].includes(location.hash.slice(1))) show(location.hash.slice(1));   // deep link, e.g. /#summary
if ("serviceWorker" in navigator && isSecureContext) navigator.serviceWorker.register("sw.js");
