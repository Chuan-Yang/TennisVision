"use strict";

const MODES = [
  { id: "bounce", key: "b", label: "Bounce", hint: "Click where the ball touches the ground." },
  { id: "hit", key: "h", label: "Hit", hint: "Click the ball at racket contact." },
  { id: "net", key: "n", label: "Net", hint: "Click the ball where it hits the net." },
  { id: "track", key: "t", label: "Ball track", hint: "Click the ball; advances one frame. X = not visible." },
  { id: "court", key: "c", label: "Court", hint: "Click each keypoint in order. Tab skips." },
];
const STROKES = [
  { id: "forehand", key: "f" },
  { id: "backhand", key: "d" },
  { id: "volley", key: "v" },
  { id: "serve", key: "s" },
  { id: "overhead", key: "o" },
  { id: "feed", key: "e" },
];
const COLORS = { hit: "#4cc38a", bounce: "#f5a524", net: "#f05d5e", ball: "#57a6ff", court: "#c9a0ff" };
const PRELOAD = 20;
const UNDO_LIMIT = 200;

const $ = (sel) => document.querySelector(sel);
const canvas = $("#frame");
const ctx = canvas.getContext("2d");
const loupe = $("#loupe");
const lctx = loupe.getContext("2d");
const track = $("#track");
const tctx = track.getContext("2d");
const scrub = $("#scrub");

const state = {
  meta: null,
  labels: null,
  frame: 0,
  mode: "bounce",
  player: "near",
  stroke: null,
  selected: null,
  courtCursor: 0,
  playing: false,
  mouse: null,
  undo: [],
  saveTimer: null,
  saveSeq: 0,
};
const images = new Map();

function frameUrl(i) {
  return `/api/frames/${i}.jpg`;
}

function loadImage(i) {
  if (images.has(i)) return images.get(i);
  const img = new Image();
  const entry = { img, ready: new Promise((res, rej) => { img.onload = res; img.onerror = rej; }) };
  img.src = frameUrl(i);
  images.set(i, entry);
  if (images.size > 400) {
    for (const k of images.keys()) {
      if (Math.abs(k - state.frame) > PRELOAD * 4) images.delete(k);
      if (images.size <= 300) break;
    }
  }
  return entry;
}

function preload(center) {
  const n = state.meta.timestamps.length;
  for (let d = 1; d <= PRELOAD; d++) {
    if (center + d < n) loadImage(center + d);
    if (center - d >= 0 && d <= PRELOAD / 2) loadImage(center - d);
  }
}

function frameCount() {
  return state.meta.timestamps.length;
}

function shortId() {
  return crypto.randomUUID().slice(0, 8);
}

function snapshot() {
  state.undo.push(JSON.stringify(state.labels));
  if (state.undo.length > UNDO_LIMIT) state.undo.shift();
}

function mutate(fn) {
  snapshot();
  fn(state.labels);
  scheduleSave();
  render();
}

function scheduleSave() {
  setSaveLabel("unsaved…");
  clearTimeout(state.saveTimer);
  state.saveTimer = setTimeout(save, 400);
}

async function save() {
  const seq = ++state.saveSeq;
  try {
    const res = await fetch("/api/labels", {
      method: "PUT",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify(state.labels),
    });
    if (!res.ok) throw new Error(`${res.status} ${await res.text()}`);
    if (seq === state.saveSeq) setSaveLabel("saved");
  } catch (err) {
    console.error(err);
    setSaveLabel(`save failed: ${err.message}`, true);
  }
}

function setSaveLabel(text, isErr = false) {
  const el = $("#save-label");
  el.textContent = text;
  el.classList.toggle("err", isErr);
}

function seek(i) {
  state.frame = Math.max(0, Math.min(frameCount() - 1, i));
  render();
}

function eventsSorted() {
  return [...state.labels.events].sort((a, b) => a.frame - b.frame);
}

function currentRally() {
  return state.labels.rallies.find((r) => r.start_frame <= state.frame && state.frame <= r.end_frame);
}

function imageCoords(ev) {
  const rect = canvas.getBoundingClientRect();
  return {
    x: ((ev.clientX - rect.left) / rect.width) * canvas.width,
    y: ((ev.clientY - rect.top) / rect.height) * canvas.height,
  };
}

function onCanvasClick(ev) {
  const { x, y } = imageCoords(ev);
  const rx = Math.round(x * 10) / 10;
  const ry = Math.round(y * 10) / 10;
  const f = state.frame;
  if (state.mode === "track") {
    mutate((L) => {
      L.ball = L.ball.filter((b) => b.frame !== f);
      L.ball.push({ frame: f, visible: true, x: rx, y: ry });
    });
    seek(f + 1);
    return;
  }
  if (state.mode === "court") {
    const names = state.meta.court_keypoints;
    const name = names[state.courtCursor];
    if (!name) return;
    mutate((L) => { L.court[name] = { x: rx, y: ry, frame: f }; });
    advanceCourtCursor();
    render();
    return;
  }
  const event = { id: shortId(), kind: state.mode, frame: f, x: rx, y: ry };
  if (state.mode === "hit") {
    event.player = state.player;
    if (state.stroke) event.stroke = state.stroke;
  }
  mutate((L) => L.events.push(event));
  state.selected = event.id;
  render();
}

function advanceCourtCursor() {
  const names = state.meta.court_keypoints;
  for (let step = 1; step <= names.length; step++) {
    const idx = (state.courtCursor + step) % names.length;
    if (!state.labels.court[names[idx]]) {
      state.courtCursor = idx;
      return;
    }
  }
  state.courtCursor = (state.courtCursor + 1) % names.length;
}

function setStroke(stroke) {
  state.stroke = state.stroke === stroke ? null : stroke;
  const sel = state.labels.events.find((e) => e.id === state.selected && e.kind === "hit");
  if (sel) {
    mutate(() => {
      if (state.stroke) sel.stroke = state.stroke;
      else delete sel.stroke;
    });
  }
  render();
}

function setPlayer(player) {
  state.player = player;
  const sel = state.labels.events.find((e) => e.id === state.selected && e.kind === "hit");
  if (sel) mutate(() => { sel.player = player; });
  render();
}

function deleteSelected() {
  if (state.mode === "track") {
    const f = state.frame;
    if (state.labels.ball.some((b) => b.frame === f)) {
      mutate((L) => { L.ball = L.ball.filter((b) => b.frame !== f); });
    }
    return;
  }
  if (!state.selected) return;
  const id = state.selected;
  state.selected = null;
  mutate((L) => { L.events = L.events.filter((e) => e.id !== id); });
}

function markRally(edge) {
  const f = state.frame;
  if (edge === "start") {
    mutate((L) => {
      L.rallies.push({ id: shortId(), start_frame: f, end_frame: f, open: true });
    });
    return;
  }
  const open = [...state.labels.rallies].reverse().find((r) => r.open && r.start_frame <= f);
  if (!open) {
    setSaveLabel("no open rally before this frame — press [ first", true);
    return;
  }
  mutate(() => {
    open.end_frame = f;
    delete open.open;
  });
}

function jumpEvent(dir) {
  const evs = eventsSorted();
  const target = dir > 0
    ? evs.find((e) => e.frame > state.frame)
    : [...evs].reverse().find((e) => e.frame < state.frame);
  if (target) {
    state.selected = target.id;
    seek(target.frame);
  }
}

function togglePlay() {
  state.playing = !state.playing;
  if (state.playing) playLoop();
}

async function playLoop() {
  const interval = 1000 / (state.meta.fps || 30);
  while (state.playing && state.frame < frameCount() - 1) {
    const started = performance.now();
    const next = loadImage(state.frame + 1);
    try { await next.ready; } catch { /* skip */ }
    state.frame += 1;
    render();
    const wait = interval - (performance.now() - started);
    if (wait > 0) await new Promise((r) => setTimeout(r, wait));
  }
  state.playing = false;
}

function onKey(ev) {
  if (ev.target.tagName === "INPUT" && ev.target.type !== "range") return;
  if ($("#help").open) return;
  const k = ev.key.toLowerCase();
  const step = ev.shiftKey ? 10 : 1;
  const handled = () => ev.preventDefault();

  if (ev.key === "ArrowRight") { handled(); seek(state.frame + step); return; }
  if (ev.key === "ArrowLeft") { handled(); seek(state.frame - step); return; }
  if (ev.key === " ") { handled(); togglePlay(); return; }
  if (ev.key === "Delete" || ev.key === "Backspace") { handled(); deleteSelected(); return; }
  if (ev.key === "Tab" && state.mode === "court") { handled(); advanceCourtCursor(); render(); return; }
  if (ev.key === "?") { $("#help").showModal(); return; }
  if (ev.metaKey || ev.ctrlKey || ev.altKey) return;

  const mode = MODES.find((m) => m.key === k);
  if (mode) { state.mode = mode.id; render(); return; }
  const stroke = STROKES.find((s) => s.key === k);
  if (stroke) { setStroke(stroke.id); return; }
  if (k === "1") { setPlayer("near"); return; }
  if (k === "2") { setPlayer("far"); return; }
  if (k === "[") { markRally("start"); return; }
  if (k === "]") { markRally("end"); return; }
  if (k === ",") { jumpEvent(-1); return; }
  if (k === ".") { jumpEvent(1); return; }
  if (k === "x" && state.mode === "track") {
    const f = state.frame;
    mutate((L) => {
      L.ball = L.ball.filter((b) => b.frame !== f);
      L.ball.push({ frame: f, visible: false });
    });
    seek(f + 1);
    return;
  }
  if (k === "z") {
    const prev = state.undo.pop();
    if (prev) {
      state.labels = JSON.parse(prev);
      scheduleSave();
      render();
    }
  }
}

function drawMarker(c, x, y, color, { r = 7, filled = false, alpha = 1, label = null } = {}) {
  c.save();
  c.globalAlpha = alpha;
  c.strokeStyle = color;
  c.fillStyle = color;
  c.lineWidth = 2;
  c.beginPath();
  c.arc(x, y, r, 0, Math.PI * 2);
  filled ? c.fill() : c.stroke();
  c.beginPath();
  c.moveTo(x - r - 4, y); c.lineTo(x - r + 2, y);
  c.moveTo(x + r - 2, y); c.lineTo(x + r + 4, y);
  c.moveTo(x, y - r - 4); c.lineTo(x, y - r + 2);
  c.moveTo(x, y + r - 2); c.lineTo(x, y + r + 4);
  c.stroke();
  if (label) {
    c.font = "12px system-ui";
    c.lineWidth = 3;
    c.strokeStyle = "rgba(0,0,0,.8)";
    c.strokeText(label, x + r + 6, y - r);
    c.fillText(label, x + r + 6, y - r);
  }
  c.restore();
}

function drawOverlays(c) {
  const f = state.frame;
  const L = state.labels;

  for (const [name, p] of Object.entries(L.court)) {
    const short = name.replace(/_/g, " ");
    drawMarker(c, p.x, p.y, COLORS.court, { r: 4, label: state.mode === "court" ? short : null, alpha: 0.9 });
  }

  const trail = L.ball.filter((b) => b.visible && b.frame <= f && b.frame > f - 15);
  c.save();
  for (const b of trail) {
    c.globalAlpha = 0.25 + 0.75 * (1 - (f - b.frame) / 15);
    c.fillStyle = COLORS.ball;
    c.beginPath();
    c.arc(b.x, b.y, b.frame === f ? 5 : 3, 0, Math.PI * 2);
    c.fill();
  }
  c.restore();
  const hidden = L.ball.find((b) => b.frame === f && !b.visible);
  if (hidden) {
    c.save();
    c.fillStyle = COLORS.ball;
    c.font = "bold 14px system-ui";
    c.fillText("ball not visible", 12, canvas.height - 14);
    c.restore();
  }

  for (const e of L.events) {
    const d = Math.abs(e.frame - f);
    if (d > 3) continue;
    const label = e.kind === "hit"
      ? `${e.player ?? "?"} ${e.stroke ?? ""}`.trim()
      : e.kind;
    drawMarker(c, e.x, e.y, COLORS[e.kind], {
      r: e.id === state.selected ? 10 : 8,
      alpha: d === 0 ? 1 : 0.35,
      label: d === 0 ? label : null,
    });
  }

  if (state.mode === "court") {
    const name = state.meta.court_keypoints[state.courtCursor];
    c.save();
    c.fillStyle = COLORS.court;
    c.font = "bold 14px system-ui";
    c.fillText(`next: ${name.replace(/_/g, " ")}`, 12, 22);
    c.restore();
  }
}

function drawLoupe() {
  lctx.fillStyle = "#000";
  lctx.fillRect(0, 0, loupe.width, loupe.height);
  if (!state.mouse) { loupe.hidden = true; return; }
  loupe.hidden = false;
  const zoom = 4;
  const sw = loupe.width / zoom;
  const sh = loupe.height / zoom;
  lctx.imageSmoothingEnabled = false;
  lctx.drawImage(canvas, state.mouse.x - sw / 2, state.mouse.y - sh / 2, sw, sh, 0, 0, loupe.width, loupe.height);
  lctx.strokeStyle = "rgba(255,255,255,.8)";
  lctx.lineWidth = 1;
  lctx.beginPath();
  lctx.moveTo(loupe.width / 2, 0); lctx.lineTo(loupe.width / 2, loupe.height);
  lctx.moveTo(0, loupe.height / 2); lctx.lineTo(loupe.width, loupe.height / 2);
  lctx.stroke();
}

function drawTrack() {
  const w = track.clientWidth;
  if (track.width !== w) track.width = w;
  const n = frameCount();
  tctx.clearRect(0, 0, w, track.height);
  const x = (frame) => (frame / Math.max(1, n - 1)) * w;
  tctx.fillStyle = "rgba(76,195,138,.25)";
  for (const r of state.labels.rallies) {
    tctx.fillRect(x(r.start_frame), 0, Math.max(2, x(r.end_frame) - x(r.start_frame)), track.height);
  }
  tctx.fillStyle = "rgba(87,166,255,.5)";
  for (const b of state.labels.ball) tctx.fillRect(x(b.frame), 14, 1, 4);
  for (const e of state.labels.events) {
    tctx.fillStyle = COLORS[e.kind];
    tctx.fillRect(x(e.frame) - 1, 2, 2, 10);
  }
  tctx.fillStyle = "#fff";
  tctx.fillRect(x(state.frame) - 1, 0, 2, track.height);
}

let drawToken = 0;
async function drawFrame() {
  const token = ++drawToken;
  const entry = loadImage(state.frame);
  try { await entry.ready; } catch { return; }
  if (token !== drawToken) return;
  ctx.drawImage(entry.img, 0, 0, canvas.width, canvas.height);
  drawOverlays(ctx);
  drawLoupe();
  preload(state.frame);
}

function chip(label, pressed, onClick, key) {
  const b = document.createElement("button");
  b.type = "button";
  b.className = "chip";
  b.setAttribute("aria-pressed", String(pressed));
  b.textContent = label;
  if (key) {
    const k = document.createElement("kbd");
    k.textContent = key.toUpperCase();
    b.append(k);
  }
  b.addEventListener("click", onClick);
  return b;
}

function renderPanel() {
  const L = state.labels;
  $("#modes").replaceChildren(
    ...MODES.map((m) => chip(m.label, state.mode === m.id, () => { state.mode = m.id; render(); }, m.key)),
  );
  $("#mode-hint").textContent = MODES.find((m) => m.id === state.mode).hint;
  $("#players").replaceChildren(
    chip("near", state.player === "near", () => setPlayer("near"), "1"),
    chip("far", state.player === "far", () => setPlayer("far"), "2"),
  );
  $("#strokes").replaceChildren(
    ...STROKES.map((s) => chip(s.id, state.stroke === s.id, () => setStroke(s.id), s.key)),
  );
  $("#hit-opts").hidden = state.mode !== "hit";
  $("#court-opts").hidden = state.mode !== "court";

  if (state.mode === "court") {
    $("#court-list").replaceChildren(
      ...state.meta.court_keypoints.map((name, i) => {
        const li = document.createElement("li");
        li.textContent = name.replace(/_/g, " ");
        li.classList.toggle("done", Boolean(L.court[name]));
        li.classList.toggle("cur", i === state.courtCursor);
        li.addEventListener("click", () => { state.courtCursor = i; render(); });
        return li;
      }),
    );
  }

  const count = (kind) => L.events.filter((e) => e.kind === kind).length;
  const counts = [
    ["hits", count("hit")],
    ["bounces", count("bounce")],
    ["net", count("net")],
    ["ball pts", L.ball.length],
    ["rallies", L.rallies.length],
    ["court", `${Object.keys(L.court).length}/${state.meta.court_keypoints.length}`],
  ];
  $("#counts").replaceChildren(
    ...counts.map(([name, n]) => {
      const d = document.createElement("div");
      d.innerHTML = `<b>${n}</b><span>${name}</span>`;
      return d;
    }),
  );

  const ts = state.meta.timestamps;
  $("#event-list").replaceChildren(
    ...eventsSorted().map((e) => {
      const li = document.createElement("li");
      li.classList.toggle("sel", e.id === state.selected);
      li.classList.toggle("here", e.frame === state.frame);
      const dot = document.createElement("span");
      dot.className = `dot ${e.kind}`;
      const text = document.createElement("span");
      const extra = e.kind === "hit" ? ` · ${e.player ?? "?"}${e.stroke ? " " + e.stroke : ""}` : "";
      text.textContent = `${e.kind}${extra}`;
      const when = document.createElement("span");
      when.className = "muted";
      when.textContent = `#${e.frame} · ${ts[e.frame].toFixed(2)}s`;
      li.append(dot, text, when);
      li.addEventListener("click", () => { state.selected = e.id; seek(e.frame); });
      return li;
    }),
  );
  const sel = $("#event-list li.sel");
  if (sel) sel.scrollIntoView({ block: "nearest" });

  $("#rally-list").replaceChildren(
    ...[...L.rallies].sort((a, b) => a.start_frame - b.start_frame).map((r, i) => {
      const li = document.createElement("li");
      const end = r.open ? "open" : `#${r.end_frame}`;
      li.innerHTML = `<span>${i + 1}.</span><span>#${r.start_frame} → ${end}</span>`;
      li.addEventListener("click", () => seek(r.start_frame));
      return li;
    }),
  );
}

function renderStatus() {
  const f = state.frame;
  const t = state.meta.timestamps[f];
  $("#frame-label").textContent = `frame ${f} / ${frameCount() - 1} · ${t.toFixed(3)}s`;
  const rally = currentRally();
  const open = state.labels.rallies.find((r) => r.open && r.start_frame <= f);
  const rl = $("#rally-label");
  rl.textContent = open ? `rally open since #${open.start_frame}` : rally ? "in rally" : "";
  rl.classList.toggle("in", Boolean(rally || open));
  scrub.value = String(f);
}

function render() {
  drawFrame();
  drawTrack();
  renderPanel();
  renderStatus();
}

async function init() {
  const [meta, labels] = await Promise.all([
    fetch("/api/meta").then((r) => r.json()),
    fetch("/api/labels").then((r) => r.json()),
  ]);
  state.meta = meta;
  state.labels = labels;
  canvas.width = meta.width;
  canvas.height = meta.height;
  scrub.max = String(meta.timestamps.length - 1);
  setSaveLabel(`labels → ${meta.labels_path}`);

  canvas.addEventListener("click", onCanvasClick);
  canvas.addEventListener("mousemove", (ev) => { state.mouse = imageCoords(ev); drawFrame(); });
  canvas.addEventListener("mouseleave", () => { state.mouse = null; drawFrame(); });
  scrub.addEventListener("input", () => seek(Number(scrub.value)));
  track.addEventListener("click", (ev) => {
    const rect = track.getBoundingClientRect();
    seek(Math.round(((ev.clientX - rect.left) / rect.width) * (frameCount() - 1)));
  });
  window.addEventListener("keydown", onKey);
  window.addEventListener("resize", drawTrack);
  $("#help-btn").addEventListener("click", () => $("#help").showModal());
  render();
}

init().catch((err) => {
  document.body.textContent = `Failed to load labeler: ${err}`;
});
