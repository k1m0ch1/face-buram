import "./style.css";
import type { Detector, FromWorker, Mode, Opts, Progress, ReviewTrack, Speed, ToWorker } from "./types";
import { INSECURE_MODES, SECURE_MODES } from "./types";

const $ = <T extends HTMLElement = HTMLElement>(id: string) => document.getElementById(id) as T;

// ───────────────────────── worker ─────────────────────────
let worker!: Worker;
const send = (m: ToWorker) => worker.postMessage(m);
/** (Re)start the engine worker. wasm memory never shrinks, so after a huge photo we start fresh. */
function spawnWorker() {
  worker?.terminate();
  worker = new Worker(new URL("./worker.ts", import.meta.url), { type: "module" });
  worker.onerror = (e) => {
    setStatus(`The worker crashed: ${e.message || "unknown error"}. Reload the page and try again.`, "err");
    showProgress(false);
  };
  worker.onmessage = onWorkerMessage;
}
const BIG_IMAGE_PIXELS = 12_000_000;
let reqId = 0;
let wasmReady = false;


// ───────────────────────── state ─────────────────────────
type Kind = "image" | "video";
let file: File | null = null;
let kind: Kind = "image";
let imgSize = { w: 0, h: 0 };
let boxes: number[] = []; // detection boxes, flat [x,y,w,h,score]…
let manual = new Set<number>(); // indexes (into boxes/5) added by user
let beforeUrl = "";
let srcVideoUrl = "";
let pickedAt = 0;
let afterUrl = "";
let videoUrl = "";
let activeId = 0;
let editing = false;
let recensorTimer: number | undefined;
let bigImageDone = false;

const MODE_INFO: Record<Mode, { label: string; desc: string }> = {
  solid: { label: "Solid", desc: "A flat fill. Nothing of the face remains. Strongest option." },
  noise: { label: "Noise", desc: "Random static from a secure generator, fresh on every frame." },
  "synthetic-blur": { label: "Safe blur", desc: "Looks like a blur but is made-up colour and noise — never your real pixels." },
  emoji: { label: "Emoji", desc: "A smiley sticker over the face." },
  pixelate: { label: "Pixelate ⚠", desc: "Insecure: keeps averages of the real face. Can be reversed." },
  blur: { label: "Blur ⚠", desc: "Insecure: AI can undo or see through Gaussian blur." },
};
const SENS = [
  { label: "Normal", score: 12 },
  { label: "Safe", score: 8 },
  { label: "Very safe", score: 4 },
];

// ───────────────────────── options UI ─────────────────────────
const modesEl = $("modes");
for (const m of [...SECURE_MODES, ...INSECURE_MODES]) {
  const insecure = INSECURE_MODES.includes(m);
  const lab = document.createElement("label");
  lab.className = "mode" + (insecure ? " insecure" : "");
  lab.innerHTML = `<input type="radio" name="mode" value="${m}" ${m === "solid" ? "checked" : ""} ${insecure ? "disabled" : ""}><span>${MODE_INFO[m].label}</span>`;
  modesEl.appendChild(lab);
}

function readOpts(): Opts {
  const mode = (document.querySelector<HTMLInputElement>('input[name="mode"]:checked')?.value ?? "solid") as Mode;
  const hex = $<HTMLInputElement>("color").value;
  return {
    mode,
    color: [parseInt(hex.slice(1, 3), 16), parseInt(hex.slice(3, 5), 16), parseInt(hex.slice(5, 7), 16)],
    ellipse: $<HTMLSelectElement>("shape").value === "ellipse",
    padding: Number($<HTMLInputElement>("padding").value) / 100,
    strength: Number($<HTMLInputElement>("strength").value) / 100,
    allowInsecure: $<HTMLInputElement>("allowInsecure").checked,
    minScore: SENS[Number($<HTMLInputElement>("sens").value)].score,
    minFace: 24,
    speed: $<HTMLSelectElement>("speed").value as Speed,
    detector: $<HTMLSelectElement>("detector").value as Detector,
  };
}

function refreshOptionUi() {
  const o = readOpts();
  $("modeDesc").textContent = MODE_INFO[o.mode].desc;
  $("colorRow").hidden = o.mode !== "solid";
  $("strengthRow").hidden = !(o.mode === "synthetic-blur" || o.mode === "pixelate" || o.mode === "blur");
  $("paddingOut").textContent = `+${Math.round(o.padding * 100)}%`;
  $("strengthOut").textContent = `${Math.round(o.strength * 100)}%`;
  $("sensOut").textContent = SENS[Number($<HTMLInputElement>("sens").value)].label;
}

// Clicking a locked insecure mode explains why and opens the switch that unlocks it.
modesEl.addEventListener("click", (e) => {
  const lab = (e.target as HTMLElement).closest<HTMLElement>(".mode.insecure");
  if (!lab || $<HTMLInputElement>("allowInsecure").checked) return;
  e.preventDefault();
  const box = $<HTMLDetailsElement>("insecureBox");
  box.open = true;
  box.classList.add("flash");
  setTimeout(() => box.classList.remove("flash"), 1500);
  $<HTMLInputElement>("allowInsecure").focus();
  $("modeDesc").textContent = "Locked: these modes can be reversed. Tick the box under “Advanced” below if you really want them.";
});

$("allowInsecure").addEventListener("change", () => {
  const on = $<HTMLInputElement>("allowInsecure").checked;
  document.querySelectorAll<HTMLInputElement>('input[name="mode"]').forEach((r) => {
    if (INSECURE_MODES.includes(r.value as Mode)) r.disabled = !on;
  });
  if (!on && INSECURE_MODES.includes(readOpts().mode)) {
    document.querySelector<HTMLInputElement>('input[name="mode"][value="solid"]')!.checked = true;
  }
  refreshOptionUi();
  optionsChanged();
});

let lastDetectScore = -1;
document.querySelector(".panel")!.addEventListener("input", (e) => {
  refreshOptionUi();
  const t = e.target as HTMLElement;
  if (t.id === "detector") return; // handled by its own change listener
  if (t.id === "speed") updateEstimate();
  if (t.id === "sens" || t.id === "speed") {
    // sensitivity changes the detector → re-detect for images
    if (kind === "image" && file && readOpts().minScore !== lastDetectScore) startImage();
    return;
  }
  optionsChanged();
});

function optionsChanged() {
  if (kind !== "image" || !file || imgSize.w === 0) return;
  clearTimeout(recensorTimer);
  recensorTimer = window.setTimeout(censorImage, 250);
}

// ───────────────────────── face finder ─────────────────────────
// The accurate finder (multi-scale YuNet) is compiled into the wasm: nothing extra to download.
const detSel = $<HTMLSelectElement>("detector");
const detNote = $("detectorNote");
detSel.addEventListener("change", () => {
  detNote.textContent =
    detSel.value === "pico"
      ? "Fast, but only finds faces looking straight at the camera. Not recommended for videos."
      : "Finds faces turned sideways, small or blurry. Runs on your device.";
  if (kind === "image" && file) startImage();
});

// ───────────────────────── helpers ─────────────────────────
function setStatus(text: string, cls: "" | "err" | "ok" = "") {
  const s = $("status");
  s.textContent = text;
  s.className = "status " + cls;
}
function fmtTime(sec: number) {
  if (!isFinite(sec) || sec < 0) return "–";
  sec = Math.round(sec);
  const m = Math.floor(sec / 60);
  return m > 0 ? `${m}m ${String(sec % 60).padStart(2, "0")}s` : `${sec}s`;
}
function fmtBytes(n: number) {
  return n > 1e9 ? `${(n / 1e9).toFixed(2)} GB` : n > 1e6 ? `${(n / 1e6).toFixed(1)} MB` : `${Math.round(n / 1e3)} KB`;
}
function revoke(u: string) {
  if (u) URL.revokeObjectURL(u);
}

// ───────────────────────── progress ─────────────────────────
let t0 = 0;
let curPhase = "";
let smooth = 0;
let lastSample = { t: 0, d: 0 };

function showProgress(on: boolean) {
  $("progress").hidden = !on;
}

function resetProgress() {
  t0 = performance.now();
  curPhase = "";
  smooth = 0;
  lastSample = { t: t0, d: 0 };
  setBar(0, false);
  $("frameText").textContent = "";
  $("rateText").textContent = "";
  $("etaText").textContent = "";
  $("pctText").textContent = "0%";
  document.querySelectorAll<HTMLElement>("#steps span").forEach((s) => (s.className = ""));
}

function setBar(frac: number, indeterminate: boolean) {
  const bar = $("bar");
  bar.classList.toggle("indeterminate", indeterminate);
  const pct = Math.max(0, Math.min(100, frac * 100));
  $("barFill").style.width = `${pct}%`;
  bar.setAttribute("aria-valuenow", String(Math.round(pct)));
}

// Measured on real clips: finding faces is ~90 % of the wall time, encoding ~10 %.
const W_SCAN = 0.88;
const SCAN_FRAMES_KEY = "buram.scanFps"; // measured video-frames/s of the last scan, per speed setting
// Typical frames/s of the face search on a mid-range laptop, per speed (until we measure this device).
const PRIOR_FPS: Record<Speed, number> = { fast: 6, balanced: 3, thorough: 1.5 };
let probedInfo: { duration: number; w: number; h: number } | null = null;

function scanFpsFor(speed: Speed): number {
  try {
    const m = JSON.parse(localStorage.getItem(SCAN_FRAMES_KEY) ?? "{}") as Partial<Record<Speed, number>>;
    if (m[speed] && m[speed]! > 0) return m[speed]!;
  } catch {
    /* ignore */
  }
  // scale the prior by frame size: the 886x1920 test clip is the reference
  const px = probedInfo ? probedInfo.w * probedInfo.h : 886 * 1920;
  return PRIOR_FPS[speed] * Math.max(0.5, Math.min(3, (886 * 1920) / px));
}

/** Up-front time estimate on the "Censor video" screen. */
function updateEstimate() {
  const el = document.getElementById("estimate");
  if (!el || !probedInfo || kind !== "video") return;
  const speed = readOpts().speed;
  const frames = probedInfo.duration * 30;
  const secs = (frames / scanFpsFor(speed)) * 1.12;
  let msg = `Estimated time: about ${secs >= 90 ? Math.round(secs / 60) + " min" : Math.max(10, Math.round(secs / 10) * 10) + " s"} on this device at “${speed === "fast" ? "Fast" : speed === "balanced" ? "Balanced" : "Thorough"}”.`;
  if (secs > 240 && speed !== "fast") msg += " Long clip: choose “Fast” to finish sooner (it may miss more, so use the review step).";
  el.textContent = msg;
}
function onProgress(p: Progress) {
  const now = performance.now();
  if (p.phase !== curPhase) {
    curPhase = p.phase;
    lastSample = { t: now, d: p.done };
    smooth = 0;
    const order = ["prepare", "scan", "review", "encode"];
    document.querySelectorAll<HTMLElement>("#steps span").forEach((s) => {
      const i = order.indexOf(s.dataset.step!);
      const c = order.indexOf(p.phase === "finish" ? "encode" : p.phase);
      s.className = i < c ? "done" : i === c ? "active" : "";
    });
  }
  if (p.phase === "prepare") {
    setBar(0, true);
    setStatus("Opening video…");
    return;
  }
  if (p.phase === "finish") {
    setBar(1, true);
    $("etaText").textContent = "";
    $("rateText").textContent = "";
    setStatus("Finishing the file…");
    return;
  }
  if (p.phase === "review") {
    setBar(W_SCAN, false);
    setStatus("Preparing the review…");
    return;
  }
  const frac = p.total > 0 ? Math.min(1, p.done / p.total) : 0;
  const overall = p.phase === "scan" ? W_SCAN * frac : W_SCAN + (1 - W_SCAN) * frac;
  setBar(overall, false);
  $("pctText").textContent = `${Math.floor(overall * 100)}%`;
  $("frameText").textContent = `${p.done.toLocaleString()} / ${p.total.toLocaleString()} frames`;

  const dt = (now - lastSample.t) / 1000;
  if (dt >= 1.5) {
    // long window + heavy smoothing: the ETA must not jump around
    const inst = (p.done - lastSample.d) / dt;
    smooth = smooth === 0 ? inst : smooth * 0.85 + inst * 0.15;
    lastSample = { t: now, d: p.done };
    if (p.phase === "scan" && p.done > 30) {
      try {
        const m = JSON.parse(localStorage.getItem(SCAN_FRAMES_KEY) ?? "{}") as Record<string, number>;
        m[readOpts().speed] = Number(smooth.toFixed(2));
        localStorage.setItem(SCAN_FRAMES_KEY, JSON.stringify(m));
      } catch {
        /* private mode */
      }
    }
  }
  if (smooth > 0) {
    $("rateText").textContent = `${smooth.toFixed(1)} fps`;
    const left = Math.max(0, p.total - p.done) / smooth;
    // Whole-job ETA: encoding is ~1/9 of the scan time (see W_SCAN).
    const eta = p.phase === "scan" ? left + (p.total / smooth) * 0.12 : left;
    $("etaText").textContent = `~${fmtTime(eta)} left`;
  }
  setStatus(
    p.phase === "scan"
      ? `Finding faces…${p.faces ? ` (${p.faces} so far)` : ""}`
      : "Covering faces and re-encoding…",
  );
}

// ───────────────────────── file intake ─────────────────────────
const drop = $("drop");
const fileInput = $<HTMLInputElement>("file");
drop.addEventListener("click", () => fileInput.click());
drop.addEventListener("keydown", (e) => {
  if (e.key === "Enter" || e.key === " ") {
    e.preventDefault();
    fileInput.click();
  }
});
fileInput.addEventListener("change", () => fileInput.files?.[0] && loadFile(fileInput.files[0]));
for (const ev of ["dragenter", "dragover"] as const)
  window.addEventListener(ev, (e) => {
    e.preventDefault();
    drop.classList.add("over");
  });
for (const ev of ["dragleave", "drop"] as const)
  window.addEventListener(ev, (e) => {
    e.preventDefault();
    if (ev === "drop" || (e as DragEvent).relatedTarget === null) drop.classList.remove("over");
  });
window.addEventListener("drop", (e) => {
  const f = e.dataTransfer?.files?.[0];
  if (f) loadFile(f);
});
window.addEventListener("paste", (e) => {
  const f = [...(e.clipboardData?.files ?? [])][0];
  if (f) loadFile(f);
});

/** After an error / cancel: always give the user a way to pick another file. */
function showRecover() {
  if (kind === "video" && file && srcVideoUrl) $("srcView").hidden = false;
  $("actions").hidden = false;
  $("download").hidden = true;
  $("saveNote").textContent = "";
}

function resetView() {
  $("download").hidden = false;
  clearTimeout(recensorTimer);
  $("imageView").hidden = true;
  $("videoView").hidden = true;
  $("actions").hidden = true;
  $("run").hidden = true;
  $("srcView").hidden = true;
  $("reviewView").hidden = true;
  showProgress(false);
  setStatus("");
  $("saveNote").textContent = "";
  $<HTMLVideoElement>("videoOut").removeAttribute("src");
  $<HTMLVideoElement>("videoOut").load();
  revoke(afterUrl);
  revoke(videoUrl);
  afterUrl = videoUrl = "";
  boxes = [];
  manual = new Set();
  imgSize = { w: 0, h: 0 };
  setEditing(false);
}

function loadFile(f: File) {
  if (activeId) send({ type: "cancel", id: activeId });
  if (bigImageDone) {
    bigImageDone = false;
    spawnWorker();
    wasmReady = false;
  }
  resetView();
  const isVideo = f.type.startsWith("video/") || /\.(mp4|mov|m4v|webm|mkv)$/i.test(f.name);
  const isImage = f.type.startsWith("image/") || /\.(jpe?g|png|webp|bmp|gif|avif)$/i.test(f.name);
  if (!isVideo && !isImage) {
    $("work").hidden = false;
    drop.hidden = false;
    setStatus(`“${f.name}” isn't a photo or video this tool understands.`, "err");
    showRecover();
    return;
  }
  file = f;
  pickedAt = performance.now();
  kind = isVideo ? "video" : "image";
  drop.hidden = true;
  $("work").hidden = false;
  $("speedRow").hidden = kind !== "video";
  if (kind === "image") {
    revoke(beforeUrl);
    beforeUrl = URL.createObjectURL(f);
    startImage();
  } else {
    revoke(srcVideoUrl);
    srcVideoUrl = URL.createObjectURL(f);
    $<HTMLVideoElement>("videoSrc").src = srcVideoUrl;
    $("srcView").hidden = false;
    $("srcNote").textContent = `${f.name} · ${fmtBytes(f.size)}`;
    $("run").hidden = true;
    $("run").textContent = "Censor video";
    setStatus("Checking that your browser can open this video…");
    const id = ++reqId;
    activeId = id;
    send({ type: "probe", id, file: f });
  }
}

// ───────────────────────── image flow ─────────────────────────
function startImage() {
  if (!file) return;
  const id = ++reqId;
  activeId = id;
  const o = readOpts();
  lastDetectScore = o.minScore;
  $("imageView").hidden = true;
  $("actions").hidden = true;
  showProgress(true);
  resetProgress();
  setBar(0, true);
  $("steps").hidden = true;
  $("cancel").hidden = false;
  setStatus(wasmReady ? "Finding faces…" : "Loading the face detector (one-time, ~300 KB)…");
  send({ type: "detect-image", id, file, opts: o });
}

function censorImage() {
  if (!file) return;
  const id = ++reqId;
  activeId = id;
  const o = readOpts();
  if (!o.allowInsecure && INSECURE_MODES.includes(o.mode)) return;
  send({ type: "censor-image", id, file, opts: o, boxes, outType: outputType() });
}

function outputType() {
  const t = file?.type ?? "";
  return t === "image/jpeg" || t === "image/webp" ? t : "image/png";
}

// ── box editing (photos): click = remove, drag = move, corner handle = resize, keys = nudge, Ctrl+Z = undo
const undoStack: { boxes: number[]; manual: number[] }[] = [];
function setUndoEnabled() {
  ($("undo") as HTMLButtonElement).disabled = undoStack.length === 0;
}
function pushUndo() {
  undoStack.push({ boxes: boxes.slice(), manual: [...manual] });
  if (undoStack.length > 50) undoStack.shift();
  setUndoEnabled();
}
function undo() {
  const u = undoStack.pop();
  if (!u) return;
  boxes = u.boxes;
  manual = new Set(u.manual);
  setUndoEnabled();
  drawOverlay();
  optionsChanged();
}
$("undo").addEventListener("click", undo);
window.addEventListener("keydown", (e) => {
  if ((e.ctrlKey || e.metaKey) && e.key.toLowerCase() === "z" && editing) {
    e.preventDefault();
    undo();
  }
});

const SVGNS = "http://www.w3.org/2000/svg";
let selected = -1;

function drawOverlay() {
  const svg = $("overlay") as unknown as SVGSVGElement;
  svg.setAttribute("viewBox", `0 0 ${imgSize.w} ${imgSize.h}`);
  svg.innerHTML = "";
  const hr = Math.max(8, imgSize.w / 90); // handle radius in image px
  for (let i = 0; i < boxes.length / 5; i++) {
    const [x, y, w, h] = boxes.slice(i * 5, i * 5 + 4);
    const r = document.createElementNS(SVGNS, "rect");
    r.setAttribute("x", String(x));
    r.setAttribute("y", String(y));
    r.setAttribute("width", String(w));
    r.setAttribute("height", String(h));
    r.setAttribute("rx", String(w * 0.5));
    r.setAttribute("tabindex", "0");
    r.setAttribute("role", "button");
    r.setAttribute("aria-label", `Cover area ${i + 1}. Arrow keys move, plus and minus resize, Delete removes.`);
    if (manual.has(i)) r.classList.add("manual");
    if (i === selected) r.classList.add("selected");
    r.dataset.i = String(i);
    r.dataset.kind = "box";
    const title = document.createElementNS(SVGNS, "title");
    title.textContent = "Click to remove · drag to move · corner handle to resize";
    r.appendChild(title);
    svg.appendChild(r);
    const hd = document.createElementNS(SVGNS, "circle");
    hd.setAttribute("cx", String(x + w));
    hd.setAttribute("cy", String(y + h));
    hd.setAttribute("r", String(hr));
    hd.classList.add("handle-dot");
    hd.dataset.i = String(i);
    hd.dataset.kind = "handle";
    svg.appendChild(hd);
  }
  if (selected >= 0) svg.querySelector<SVGElement>(`rect[data-i="${selected}"]`)?.focus();
}

function removeBox(i: number) {
  pushUndo();
  boxes.splice(i * 5, 5);
  manual = new Set([...manual].filter((m) => m !== i).map((m) => (m > i ? m - 1 : m)));
  selected = -1;
  drawOverlay();
  optionsChanged();
}

function setEditing(on: boolean) {
  editing = on;
  $("compare").classList.toggle("editing", on);
  ($("overlay") as unknown as SVGElement).toggleAttribute("hidden", !on);
  $("editHint").hidden = !on;
  $("undo").hidden = !on;
  $("tabEdit").setAttribute("aria-selected", String(on));
  $("tabCompare").setAttribute("aria-selected", String(!on));
  if (on) drawOverlay();
}
$("tabEdit").addEventListener("click", () => setEditing(true));
$("tabCompare").addEventListener("click", () => setEditing(false));

{
  const svg = $("overlay") as unknown as SVGSVGElement;
  type Drag =
    | { t: "add"; sx: number; sy: number; ghost: SVGRectElement }
    | { t: "move"; i: number; px: number; py: number; ox: number; oy: number; moved: boolean }
    | { t: "resize"; i: number; ox: number; oy: number };
  let drag: Drag | null = null;
  const pt = (e: PointerEvent) => {
    const r = svg.getBoundingClientRect();
    return { x: ((e.clientX - r.left) / r.width) * imgSize.w, y: ((e.clientY - r.top) / r.height) * imgSize.h };
  };
  const sq = (a: { x: number; y: number }, b: { x: number; y: number }) => {
    const size = Math.max(Math.abs(b.x - a.x), Math.abs(b.y - a.y));
    return { x: b.x < a.x ? a.x - size : a.x, y: b.y < a.y ? a.y - size : a.y, size };
  };
  svg.addEventListener("pointerdown", (e) => {
    const target = e.target as SVGElement;
    const p = pt(e);
    const i = target.dataset.i !== undefined ? Number(target.dataset.i) : -1;
    svg.setPointerCapture(e.pointerId);
    if (target.dataset.kind === "handle" && i >= 0) {
      pushUndo();
      drag = { t: "resize", i, ox: boxes[i * 5], oy: boxes[i * 5 + 1] };
    } else if (target.dataset.kind === "box" && i >= 0) {
      drag = { t: "move", i, px: p.x, py: p.y, ox: boxes[i * 5], oy: boxes[i * 5 + 1], moved: false };
    } else {
      const ghost = document.createElementNS(SVGNS, "rect");
      ghost.dataset.ghost = "1";
      ghost.setAttribute("rx", "8");
      svg.appendChild(ghost);
      drag = { t: "add", sx: p.x, sy: p.y, ghost };
    }
  });
  svg.addEventListener("pointermove", (e) => {
    if (!drag) return;
    const p = pt(e);
    if (drag.t === "add") {
      const q = sq({ x: drag.sx, y: drag.sy }, p);
      const g = drag.ghost;
      g.setAttribute("x", String(q.x));
      g.setAttribute("y", String(q.y));
      g.setAttribute("width", String(q.size));
      g.setAttribute("height", String(q.size));
      g.setAttribute("rx", String(q.size / 2));
    } else if (drag.t === "move") {
      const dx = p.x - drag.px;
      const dy = p.y - drag.py;
      if (!drag.moved && Math.hypot(dx, dy) < imgSize.w / 200) return;
      if (!drag.moved) pushUndo();
      drag.moved = true;
      boxes[drag.i * 5] = drag.ox + dx;
      boxes[drag.i * 5 + 1] = drag.oy + dy;
      drawOverlay();
    } else {
      const size = Math.max(12, Math.max(p.x - drag.ox, p.y - drag.oy));
      boxes[drag.i * 5 + 2] = size;
      boxes[drag.i * 5 + 3] = size;
      drawOverlay();
    }
  });
  svg.addEventListener("pointerup", (e) => {
    const d = drag;
    drag = null;
    if (!d) return;
    if (d.t === "add") {
      const q = sq({ x: d.sx, y: d.sy }, pt(e));
      d.ghost.remove();
      if (q.size >= 12) {
        pushUndo();
        manual.add(boxes.length / 5);
        boxes.push(q.x, q.y, q.size, q.size, 99);
        drawOverlay();
        optionsChanged();
      }
    } else if (d.t === "move" && !d.moved) {
      removeBox(d.i); // a plain click removes the box; Undo brings it back
    } else {
      selected = d.i;
      drawOverlay();
      optionsChanged();
    }
  });
  svg.addEventListener("pointercancel", () => {
    if (drag?.t === "add") drag.ghost.remove();
    drag = null;
  });
  svg.addEventListener("keydown", (e) => {
    const t = e.target as SVGElement;
    if (t.dataset.kind !== "box") return;
    const i = Number(t.dataset.i);
    const step = Math.max(2, imgSize.w / 200) * (e.shiftKey ? 5 : 1);
    if (e.key === "Delete" || e.key === "Backspace") {
      e.preventDefault();
      removeBox(i);
      return;
    }
    const before = boxes.slice();
    if (e.key === "ArrowLeft") boxes[i * 5] -= step;
    else if (e.key === "ArrowRight") boxes[i * 5] += step;
    else if (e.key === "ArrowUp") boxes[i * 5 + 1] -= step;
    else if (e.key === "ArrowDown") boxes[i * 5 + 1] += step;
    else if (e.key === "+" || e.key === "=") {
      boxes[i * 5 + 2] += step;
      boxes[i * 5 + 3] += step;
    } else if (e.key === "-") {
      boxes[i * 5 + 2] = Math.max(12, boxes[i * 5 + 2] - step);
      boxes[i * 5 + 3] = Math.max(12, boxes[i * 5 + 3] - step);
    } else return;
    e.preventDefault();
    if (!e.repeat) {
      undoStack.push({ boxes: before, manual: [...manual] });
      setUndoEnabled();
    }
    selected = i;
    drawOverlay();
    clearTimeout(recensorTimer);
    recensorTimer = window.setTimeout(censorImage, 250);
  });
}

// before/after slider
const slider = $<HTMLInputElement>("slider");
function setPos(v: number) {
  $("compare").style.setProperty("--pos", `${v}%`);
  slider.value = String(v);
}
slider.addEventListener("input", () => setPos(Number(slider.value)));
{
  const cmp = $("compare");
  let drag = false;
  const move = (e: PointerEvent) => {
    const r = cmp.getBoundingClientRect();
    setPos(Math.max(0, Math.min(100, ((e.clientX - r.left) / r.width) * 100)));
  };
  cmp.addEventListener("pointerdown", (e) => {
    if (editing) return;
    drag = true;
    cmp.setPointerCapture(e.pointerId);
    move(e);
  });
  cmp.addEventListener("pointermove", (e) => drag && move(e));
  cmp.addEventListener("pointerup", () => (drag = false));
}

function downloadName(ext: string) {
  const base = (file?.name ?? "output").replace(/\.[^.]+$/, "");
  return `${base}.buram.${ext}`;
}

// ───────────────────────── video flow ─────────────────────────
$("run").addEventListener("click", () => {
  if (!file || kind !== "video") return;
  const o = readOpts();
  const id = ++reqId;
  activeId = id;
  $("run").hidden = true;
  $("srcView").hidden = true;
  $<HTMLVideoElement>("videoSrc").pause();
  $("videoView").hidden = true;
  $("actions").hidden = true;
  $("steps").hidden = false;
  showProgress(true);
  resetProgress();
  setBar(0, true);
  $("cancel").hidden = false;
  setStatus(wasmReady ? "Opening video…" : "Loading the face detector…");
  send({ type: "video", id, file, opts: o });
});

$("cancel").addEventListener("click", () => {
  if (!activeId) return;
  send({ type: "cancel", id: activeId });
  $<HTMLButtonElement>("cancel").disabled = true;
  setStatus("Cancelling…");
});

/** Moments where a face area ended mid-video: the likeliest places for a face to slip out of its cover. */
function showChecks(times: number[]) {
  const box = $("checkRow");
  box.innerHTML = "";
  box.hidden = times.length === 0;
  if (!times.length) return;
  box.append("Worth a closer look: ");
  const v = $<HTMLVideoElement>("videoOut");
  for (const t of times) {
    const b = document.createElement("button");
    b.type = "button";
    b.className = "linkish";
    b.textContent = fmtClock(t);
    b.addEventListener("click", () => {
      v.currentTime = Math.max(0, t - 1);
      void v.play();
    });
    box.append(b, " ");
  }
}

// ───────────────────────── video review ─────────────────────────
let reviewOff = new Set<number>();
let reviewRegions: { t0: number; t1: number; x: number; y: number; w: number; h: number }[] = [];
let reviewDim = { w: 0, h: 0, duration: 0 };
let reviewUrls: string[] = [];
let drawingRegion = false;

function fmtClock(t: number, tenths = false) {
  const m = Math.floor(t / 60);
  const sec = t % 60;
  return tenths ? `${m}:${sec.toFixed(1).padStart(4, "0")}` : `${m}:${String(Math.floor(sec)).padStart(2, "0")}`;
}

let reviewTracks: ReviewTrack[] = [];
let reviewStamps: Float64Array = new Float64Array(0);
let highlight = -1;

/** Index of the frame shown at time `t` (stamps are ascending). */
function frameAt(t: number): number {
  const ts = reviewStamps;
  let lo = 0;
  let hi = ts.length - 1;
  while (lo < hi) {
    const mid = (lo + hi) >> 1;
    if (ts[mid] < t) lo = mid + 1;
    else hi = mid;
  }
  if (lo > 0 && Math.abs(ts[lo - 1] - t) <= Math.abs(ts[lo] - t)) lo--;
  return lo;
}

/** Box of a track on frame `f` (items are `[frame,x,y,w,h]…`, sorted by frame), or null. */
function trackBoxAt(items: Float32Array, f: number): [number, number, number, number] | null {
  let lo = 0;
  let hi = items.length / 5 - 1;
  while (lo <= hi) {
    const mid = (lo + hi) >> 1;
    const fm = items[mid * 5];
    if (fm === f) return [items[mid * 5 + 1], items[mid * 5 + 2], items[mid * 5 + 3], items[mid * 5 + 4]];
    if (fm < f) lo = mid + 1;
    else hi = mid - 1;
  }
  return null;
}

function isDoubtful(t: ReviewTrack) {
  return t.best < 45 || t.wide > 0.28 * Math.min(reviewDim.w, reviewDim.h);
}

/** Draw the covers that will be painted on the frame currently shown (and the greyed-out unticked ones). */
function drawPlanned() {
  const v = $<HTMLVideoElement>("reviewVideo");
  const layer = document.getElementById("coverLayer");
  if (!layer || $("reviewView").hidden) return;
  const f = frameAt(v.currentTime);
  const pad = readOpts().padding;
  layer.innerHTML = "";
  const add = (b: number[], cls: string) => {
    const e = document.createElementNS(SVGNS, "ellipse");
    const w = b[2] * (1 + pad);
    const h = b[3] * (1 + pad);
    e.setAttribute("cx", String(b[0] + b[2] / 2));
    e.setAttribute("cy", String(b[1] + b[3] / 2));
    e.setAttribute("rx", String(w / 2));
    e.setAttribute("ry", String(h / 2));
    e.setAttribute("class", cls);
    layer.appendChild(e);
  };
  for (const t of reviewTracks) {
    const b = trackBoxAt(t.items, f);
    if (!b) continue;
    const off = reviewOff.has(t.id);
    add(b, `${off ? "off" : "on"}${t.id === highlight ? " hl" : ""}${!off && isDoubtful(t) ? " doubt" : ""}`);
  }
  for (const r of reviewRegions) if (v.currentTime >= r.t0 && v.currentTime <= r.t1) add([r.x, r.y, r.w, r.h], "on manual");
}

/** Small thumbnail of the current video frame around a box (for cards of covers the user added). */
function cropThumb(v: HTMLVideoElement, x: number, y: number, w: number, h: number): string | null {
  try {
    const sc = v.videoWidth / reviewDim.w;
    const c = document.createElement("canvas");
    c.width = c.height = 88;
    const pad = Math.max(w, h) * 0.35;
    c.getContext("2d")!.drawImage(v, (x - pad) * sc, (y - pad) * sc, (w + 2 * pad) * sc, (h + 2 * pad) * sc, 0, 0, 88, 88);
    return c.toDataURL("image/jpeg", 0.7);
  } catch {
    return null;
  }
}

function showReview(tracks: ReviewTrack[], w: number, h: number, duration: number, stamps: Float64Array) {
  reviewOff = new Set();
  reviewRegions = [];
  reviewDim = { w, h, duration };
  reviewTracks = tracks;
  reviewStamps = stamps;
  highlight = -1;
  reviewUrls.forEach(revoke);
  reviewUrls = [];
  showProgress(false);
  const v = $<HTMLVideoElement>("reviewVideo");
  v.src = srcVideoUrl;
  const svg = $("reviewOverlay") as unknown as SVGSVGElement;
  svg.setAttribute("viewBox", `0 0 ${w} ${h}`);
  svg.removeAttribute("hidden");
  svg.classList.remove("drawing");
  svg.innerHTML = '<g id="coverLayer"></g>';
  const list = $("trackList");
  list.innerHTML = "";
  let doubtful = 0;
  const order = [...tracks].sort((a, b) => Number(isDoubtful(b)) - Number(isDoubtful(a)) || a.best - b.best);
  for (const t of order) {
    const doubt = isDoubtful(t);
    if (doubt) doubtful++;
    const li = document.createElement("li");
    li.className = doubt ? "doubt" : "";
    let img = '<span class="ph"></span>';
    if (t.thumb) {
      const u = URL.createObjectURL(t.thumb);
      reviewUrls.push(u);
      img = `<img src="${u}" alt="" />`;
    }
    li.innerHTML = `${img}<span><b>${fmtClock(t.t0, true)}–${fmtClock(t.t1, true)}</b>${doubt ? " · unsure" : ""}<br><label><input type="checkbox" checked> cover</label> · <button type="button">go to</button></span>`;
    li.title = `${(t.t1 - t.t0).toFixed(1)} s`;
    li.querySelector("input")!.addEventListener("change", (e) => {
      const on = (e.target as HTMLInputElement).checked;
      li.classList.toggle("off", !on);
      if (on) reviewOff.delete(t.id);
      else reviewOff.add(t.id);
      drawPlanned();
    });
    li.querySelector("button")!.addEventListener("click", () => {
      const mid = Math.floor(t.items.length / 10) * 5;
      v.currentTime = stamps[Math.min(stamps.length - 1, t.items[mid])] ?? t.t0;
      v.pause();
      highlight = t.id;
      drawPlanned();
      v.scrollIntoView({ block: "nearest" });
    });
    list.appendChild(li);
  }
  $("reviewSummary").textContent =
    `${tracks.length} face area${tracks.length === 1 ? "" : "s"} found` +
    (doubtful ? `, ${doubtful} look doubtful (listed first — untick any that aren’t faces)` : "") +
    ". The yellow circles on the video are what will be covered. Scrub the video: if a face has no circle, add one.";
  $("regionLenRow").hidden = true;
  $("regionHint").hidden = true;
  drawingRegion = false;
  $("reviewView").hidden = false;
  setStatus("Review step — nothing is saved until you press the button.");
  drawPlanned();
}

{
  const v = $<HTMLVideoElement>("reviewVideo");
  const tick = () => {
    drawPlanned();
    if (!$("reviewView").hidden && !v.paused) requestAnimationFrame(tick);
  };
  v.addEventListener("play", () => requestAnimationFrame(tick));
  for (const ev of ["seeked", "timeupdate", "loadeddata", "pause"]) v.addEventListener(ev, drawPlanned);
}

{
  const svg = $("reviewOverlay") as unknown as SVGSVGElement;
  const v = $<HTMLVideoElement>("reviewVideo");
  let start: { x: number; y: number } | null = null;
  let ghost: SVGRectElement | null = null;
  const pt = (e: PointerEvent) => {
    const r = svg.getBoundingClientRect();
    return { x: ((e.clientX - r.left) / r.width) * reviewDim.w, y: ((e.clientY - r.top) / r.height) * reviewDim.h };
  };
  const commit = (x: number, y: number, w: number, h: number) => {
    const len = $<HTMLSelectElement>("regionLen").value;
    const t0 = len === "whole" ? 0 : Math.max(0, v.currentTime - 0.3);
    const t1 = len === "whole" ? reviewDim.duration : Math.min(reviewDim.duration, v.currentTime + Number(len));
    const me = { t0, t1, x, y, w, h };
    reviewRegions.push(me);
    const th = cropThumb(v, x, y, w, h);
    const li = document.createElement("li");
    li.innerHTML = `${th ? `<img src="${th}" alt="" />` : '<span class="ph"></span>'}<span><b>${fmtClock(t0, true)}–${fmtClock(t1, true)}</b> · added by you<br><button type="button">remove</button></span>`;
    li.querySelector("button")!.addEventListener("click", () => {
      reviewRegions = reviewRegions.filter((r) => r !== me);
      li.remove();
      drawPlanned();
    });
    $("trackList").prepend(li);
    drawPlanned();
  };
  const setMode = (on: boolean) => {
    drawingRegion = on;
    v.pause();
    svg.classList.toggle("drawing", on);
    $("regionLenRow").hidden = !on;
    $("regionHint").hidden = !on;
    svg.querySelector("#kbBox")?.remove();
    if (!on) return;
    // keyboard placement: a circle in the middle that Arrow keys move, +/- resize, Enter confirms
    const s0 = Math.round(Math.min(reviewDim.w, reviewDim.h) * 0.18);
    const r = document.createElementNS(SVGNS, "rect");
    r.id = "kbBox";
    r.setAttribute("tabindex", "0");
    r.setAttribute("role", "application");
    r.setAttribute("aria-label", "New cover. Arrow keys move it, plus and minus resize it, Enter adds it, Escape cancels.");
    r.setAttribute("x", String((reviewDim.w - s0) / 2));
    r.setAttribute("y", String((reviewDim.h - s0) / 2));
    r.setAttribute("width", String(s0));
    r.setAttribute("height", String(s0));
    r.setAttribute("rx", String(s0 / 2));
    svg.appendChild(r);
    r.addEventListener("keydown", (e) => {
      const step = Math.max(4, reviewDim.w / 100) * (e.shiftKey ? 5 : 1);
      let x = Number(r.getAttribute("x"));
      let y = Number(r.getAttribute("y"));
      let sz = Number(r.getAttribute("width"));
      if (e.key === "ArrowLeft") x -= step;
      else if (e.key === "ArrowRight") x += step;
      else if (e.key === "ArrowUp") y -= step;
      else if (e.key === "ArrowDown") y += step;
      else if (e.key === "+" || e.key === "=") sz += step;
      else if (e.key === "-") sz = Math.max(16, sz - step);
      else if (e.key === "Enter") {
        e.preventDefault();
        commit(x, y, sz, sz);
        setMode(false);
        $("addRegion").focus();
        return;
      } else if (e.key === "Escape") {
        e.preventDefault();
        setMode(false);
        $("addRegion").focus();
        return;
      } else return;
      e.preventDefault();
      r.setAttribute("x", String(x));
      r.setAttribute("y", String(y));
      r.setAttribute("width", String(sz));
      r.setAttribute("height", String(sz));
      r.setAttribute("rx", String(sz / 2));
    });
    r.focus();
  };
  $("addRegion").addEventListener("click", () => setMode(!drawingRegion));
  svg.addEventListener("pointerdown", (e) => {
    if (!drawingRegion) return;
    svg.setPointerCapture(e.pointerId);
    start = pt(e);
    ghost = document.createElementNS(SVGNS, "rect");
    ghost.setAttribute("rx", "10");
    svg.appendChild(ghost);
  });
  svg.addEventListener("pointermove", (e) => {
    if (!start || !ghost) return;
    const p = pt(e);
    ghost.setAttribute("x", String(Math.min(start.x, p.x)));
    ghost.setAttribute("y", String(Math.min(start.y, p.y)));
    ghost.setAttribute("width", String(Math.abs(p.x - start.x)));
    ghost.setAttribute("height", String(Math.abs(p.y - start.y)));
  });
  svg.addEventListener("pointerup", (e) => {
    if (!start || !ghost) return;
    const p = pt(e);
    const x = Math.min(start.x, p.x);
    const y = Math.min(start.y, p.y);
    const w = Math.abs(p.x - start.x);
    const h = Math.abs(p.y - start.y);
    ghost.remove();
    start = ghost = null;
    if (w < 16 || h < 16) return;
    commit(x, y, w, h);
  });
}

$("reviewGo").addEventListener("click", () => {
  $("reviewView").hidden = true;
  $<HTMLVideoElement>("reviewVideo").pause();
  showProgress(true);
  setBar(W_SCAN, false);
  setStatus("Covering faces and re-encoding…");
  const extra: number[] = [];
  for (const r of reviewRegions) extra.push(r.t0, r.t1, r.x, r.y, r.w, r.h);
  send({ type: "review-done", id: activeId, off: [...reviewOff], extra });
});

$("again").addEventListener("click", () => {
  if (activeId) send({ type: "cancel", id: activeId });
  if (bigImageDone) {
    bigImageDone = false;
    spawnWorker();
    wasmReady = false;
  }
  resetView();
  send({ type: "cleanup" });
  revoke(beforeUrl);
  beforeUrl = "";
  file = null;
  fileInput.value = "";
  $("work").hidden = true;
  drop.hidden = false;
});

// ───────────────────────── worker messages ─────────────────────────
function onWorkerMessage(ev: MessageEvent<FromWorker>) {
  const m = ev.data;
  if (m.type === "ready") {
    wasmReady = true;
    $("ver").textContent = `· engine v${m.version}`;
    return;
  }
  if (m.id !== activeId) return; // stale
  switch (m.type) {
    case "progress":
      onProgress(m.p);
      break;
    case "review":
      showReview(m.tracks, m.w, m.h, m.duration, m.stamps);
      break;
    case "probed": {
      activeId = 0;
      if (!m.ok) {
        $("run").hidden = true;
        setStatus(m.message ?? "This video can't be opened here.", "err");
        showRecover();
        break;
      }
      $("run").hidden = false;
      probedInfo = { duration: m.duration, w: m.w, h: m.h };
      updateEstimate();
      $("srcNote").textContent = `${file?.name ?? ""} · ${fmtBytes(file?.size ?? 0)} · ${m.w}×${m.h} · ${fmtTime(m.duration)}`;
      setStatus("Pick how to cover faces, then press “Censor video”.");
      break;
    }
    case "detect-done": {
      boxes = m.boxes;
      manual = new Set();
      undoStack.length = 0;
      selected = -1;
      setUndoEnabled();
      imgSize = { w: m.w, h: m.h };
      $<HTMLImageElement>("imgBefore").src = beforeUrl;
      showProgress(false);
      $("imageView").hidden = false;
      setPos(50);
      setEditing(false);
      const n = boxes.length / 5;
      setStatus(
        n === 0
          ? "No faces found. Use “Edit faces” to mark any by hand."
          : `${n} face${n > 1 ? "s" : ""} found — covering…`,
      );
      censorImage();
      break;
    }
    case "image-done": {
      if (m.w * m.h > BIG_IMAGE_PIXELS) bigImageDone = true;
      revoke(afterUrl);
      afterUrl = URL.createObjectURL(m.blob);
      const after = $<HTMLImageElement>("imgAfter");
      after.src = afterUrl;
      const n = boxes.length / 5;
      const dl = $<HTMLAnchorElement>("download");
      dl.hidden = false;
      dl.href = afterUrl;
      dl.download = downloadName(m.blob.type === "image/jpeg" ? "jpg" : m.blob.type === "image/webp" ? "webp" : "png");
      $("actions").hidden = false;
      $("saveNote").textContent = `${fmtBytes(m.blob.size)} · metadata removed · processed locally in ${((performance.now() - pickedAt) / 1000).toFixed(1)}s`;
      setStatus(
        n === 0
          ? "No faces were found. Check the photo carefully, then add boxes by hand under “Edit faces”."
          : `${n} area${n > 1 ? "s" : ""} covered — check for missed faces (use “Edit faces” to add any).`,
        "",
      );
      break;
    }
    case "video-done": {
      setBar(1, false);
      showProgress(false);
      revoke(videoUrl);
      videoUrl = URL.createObjectURL(m.file);
      const v = $<HTMLVideoElement>("videoOut");
      v.src = videoUrl;
      $("videoView").hidden = false;
      const dl = $<HTMLAnchorElement>("download");
      dl.hidden = false;
      dl.href = videoUrl;
      dl.download = downloadName(m.ext);
      $("actions").hidden = false;
      $("run").hidden = false;
      $("run").textContent = "Censor again with these options";
      const secs = (performance.now() - t0) / 1000;
      $("saveNote").textContent = `${fmtBytes(m.file.size)} · ${m.w}×${m.h} · ${m.frames} frames in ${fmtTime(secs)}`;
      $("videoNote").textContent =
        `${m.boxCount} cover boxes across ${m.frames} frames. ` +
        (m.hasAudio ? "Audio kept. " : "") +
        "No face finder is perfect: watch the result from start to end before sharing — faces turned away, tiny or blurred can slip through.";
      showChecks(m.checks);
      setStatus("Finished — now check the whole video before you share it.", "");
      break;
    }
    case "canceled":
      showProgress(false);
      showRecover();
      $<HTMLButtonElement>("cancel").disabled = false;
      setStatus("Cancelled. Nothing was saved.");
      if (kind === "video") $("run").hidden = false;
      break;
    case "error":
      showProgress(false);
      showRecover();
      $<HTMLButtonElement>("cancel").disabled = false;
      setStatus(m.message, "err");
      if (kind === "video") $("run").hidden = false;
      break;
  }
}
spawnWorker();

window.addEventListener("pagehide", () => send({ type: "cleanup" }));
refreshOptionUi();
