import "./style.css";
import type { Detector, FromWorker, Mode, Opts, Progress, Speed, ToWorker } from "./types";
import { INSECURE_MODES, SECURE_MODES } from "./types";

const $ = <T extends HTMLElement = HTMLElement>(id: string) => document.getElementById(id) as T;

// ───────────────────────── worker ─────────────────────────
const worker = new Worker(new URL("./worker.ts", import.meta.url), { type: "module" });
const send = (m: ToWorker) => worker.postMessage(m);
let reqId = 0;
let wasmReady = false;
let modelReady = false; // YuNet bytes are loaded in the worker

worker.onerror = (e) => {
  setStatus(`The worker crashed: ${e.message || "unknown error"}. Reload the page and try again.`, "err");
  showProgress(false);
};

// ───────────────────────── state ─────────────────────────
type Kind = "image" | "video";
let file: File | null = null;
let kind: Kind = "image";
let imgSize = { w: 0, h: 0 };
let boxes: number[] = []; // detection boxes, flat [x,y,w,h,score]…
let manual = new Set<number>(); // indexes (into boxes/5) added by user
let beforeUrl = "";
let afterUrl = "";
let videoUrl = "";
let activeId = 0;
let editing = false;
let recensorTimer: number | undefined;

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
    detector: (modelReady ? $<HTMLSelectElement>("detector").value : "pico") as Detector,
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
  if (t.id === "detector") return; // handled by its own change listener (asks before downloading)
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

// ───────────────────────── optional accurate detector ─────────────────────────
const MODEL_URL = "./models/yunet.onnx";
const MODEL_CACHE = "buram-models-v1";
const detSel = $<HTMLSelectElement>("detector");
const detNote = $("detectorNote");

async function cachedModel(): Promise<ArrayBuffer | null> {
  try {
    const c = await caches.open(MODEL_CACHE);
    const r = await c.match(MODEL_URL);
    return r ? await r.arrayBuffer() : null;
  } catch {
    return null;
  }
}

function pushModel(bytes: ArrayBuffer): Promise<boolean> {
  return new Promise((resolve) => {
    const id = ++reqId;
    const h = (ev: MessageEvent<FromWorker>) => {
      if (ev.data.type === "model-loaded" && ev.data.id === id) {
        worker.removeEventListener("message", h);
        if (!ev.data.ok) detNote.textContent = `Could not load the model: ${ev.data.message}`;
        resolve(ev.data.ok);
      }
    };
    worker.addEventListener("message", h);
    send({ type: "load-model", id, bytes: bytes.slice(0) }); // copy: we keep the original for the cache
  });
}

async function downloadModel(): Promise<ArrayBuffer> {
  const res = await fetch(MODEL_URL);
  if (!res.ok) throw new Error(`download failed (${res.status})`);
  const total = Number(res.headers.get("content-length")) || 232589;
  const reader = res.body!.getReader();
  const chunks: Uint8Array[] = [];
  let got = 0;
  for (;;) {
    const { done, value } = await reader.read();
    if (done) break;
    chunks.push(value);
    got += value.length;
    detNote.innerHTML = `Downloading… ${Math.round((got / total) * 100)}%<div class="dl-bar"><i style="width:${Math.min(100, (got / total) * 100)}%"></i></div>`;
  }
  const out = new Uint8Array(got);
  let o = 0;
  for (const c of chunks) {
    out.set(c, o);
    o += c.length;
  }
  try {
    await (await caches.open(MODEL_CACHE)).put(MODEL_URL, new Response(out.slice(), { headers: { "content-type": "application/octet-stream" } }));
  } catch {
    /* cache is optional */
  }
  return out.buffer;
}

async function chooseAccurate() {
  if (modelReady) {
    detNote.textContent = "Accurate finder active (runs on your device).";
    return afterDetectorChange();
  }
  const cached = await cachedModel();
  let bytes = cached;
  if (!bytes) {
    // ask first — never download silently
    const dlg = $<HTMLDialogElement>("modelDlg");
    const answer: string = await new Promise((resolve) => {
      dlg.addEventListener("close", () => resolve(dlg.returnValue), { once: true });
      dlg.returnValue = "cancel";
      dlg.showModal();
    });
    if (answer !== "ok") {
      detSel.value = "pico";
      detNote.textContent = "Staying with the standard finder.";
      return;
    }
    detSel.disabled = true;
    try {
      bytes = await downloadModel();
    } catch (e) {
      detSel.disabled = false;
      detSel.value = "pico";
      detNote.textContent = `Couldn't download the model (${e instanceof Error ? e.message : e}). Using the standard finder.`;
      return;
    }
    detSel.disabled = false;
  }
  modelReady = await pushModel(bytes);
  if (!modelReady) {
    detSel.value = "pico";
    return;
  }
  detNote.textContent = "Accurate finder active (runs on your device).";
  afterDetectorChange();
}

function afterDetectorChange() {
  if (kind === "image" && file) startImage();
}

detSel.addEventListener("change", () => {
  if (detSel.value === "yunet") void chooseAccurate();
  else {
    detNote.textContent = "Standard works best on faces looking at the camera.";
    afterDetectorChange();
  }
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

// scan is a cheap pass, encode is the expensive one: weight them so the bar doesn't stall at 50%.
const W_SCAN = 0.3;
function onProgress(p: Progress) {
  const now = performance.now();
  if (p.phase !== curPhase) {
    curPhase = p.phase;
    lastSample = { t: now, d: p.done };
    smooth = 0;
    const order = ["prepare", "scan", "encode"];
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
  const frac = p.total > 0 ? Math.min(1, p.done / p.total) : 0;
  const overall = p.phase === "scan" ? W_SCAN * frac : W_SCAN + (1 - W_SCAN) * frac;
  setBar(overall, false);
  $("pctText").textContent = `${Math.floor(overall * 100)}%`;
  $("frameText").textContent = `${p.done.toLocaleString()} / ${p.total.toLocaleString()} frames`;

  const dt = (now - lastSample.t) / 1000;
  if (dt >= 0.4) {
    const inst = (p.done - lastSample.d) / dt;
    smooth = smooth === 0 ? inst : smooth * 0.7 + inst * 0.3;
    lastSample = { t: now, d: p.done };
  }
  if (smooth > 0) {
    $("rateText").textContent = `${smooth.toFixed(1)} fps`;
    const left = Math.max(0, p.total - p.done) / smooth;
    // Rough whole-job ETA: during scan, assume the encode phase takes ~2× scan time per frame.
    const eta = p.phase === "scan" ? left + (p.total / smooth) * 2 : left;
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
  kind = isVideo ? "video" : "image";
  drop.hidden = true;
  $("work").hidden = false;
  $("speedRow").hidden = kind !== "video";
  if (kind === "image") {
    revoke(beforeUrl);
    beforeUrl = URL.createObjectURL(f);
    startImage();
  } else {
    $("run").hidden = false;
    $("run").textContent = "Censor video";
    setStatus(`${f.name} · ${fmtBytes(f.size)} — pick options, then press “Censor video”.`);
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

function drawOverlay() {
  const svg = $("overlay") as unknown as SVGSVGElement;
  svg.setAttribute("viewBox", `0 0 ${imgSize.w} ${imgSize.h}`);
  svg.innerHTML = "";
  for (let i = 0; i < boxes.length / 5; i++) {
    const [x, y, w, h] = boxes.slice(i * 5, i * 5 + 4);
    const r = document.createElementNS("http://www.w3.org/2000/svg", "rect");
    r.setAttribute("x", String(x));
    r.setAttribute("y", String(y));
    r.setAttribute("width", String(w));
    r.setAttribute("height", String(h));
    r.setAttribute("rx", String(w * 0.5));
    if (manual.has(i)) r.classList.add("manual");
    r.dataset.i = String(i);
    const title = document.createElementNS("http://www.w3.org/2000/svg", "title");
    title.textContent = "Click to remove this box";
    r.appendChild(title);
    svg.appendChild(r);
  }
}

function setEditing(on: boolean) {
  editing = on;
  $("compare").classList.toggle("editing", on);
  ($("overlay") as unknown as SVGElement).toggleAttribute("hidden", !on);
  $("editHint").hidden = !on;
  $("tabEdit").setAttribute("aria-selected", String(on));
  $("tabCompare").setAttribute("aria-selected", String(!on));
  if (on) drawOverlay();
}
$("tabEdit").addEventListener("click", () => setEditing(true));
$("tabCompare").addEventListener("click", () => setEditing(false));

// click a box to remove, drag to add
{
  const svg = $("overlay") as unknown as SVGSVGElement;
  let start: { x: number; y: number } | null = null;
  let ghost: SVGRectElement | null = null;
  const pt = (e: PointerEvent) => {
    const r = svg.getBoundingClientRect();
    return { x: ((e.clientX - r.left) / r.width) * imgSize.w, y: ((e.clientY - r.top) / r.height) * imgSize.h };
  };
  svg.addEventListener("pointerdown", (e) => {
    const target = e.target as SVGElement;
    if (target.tagName === "rect" && (target as SVGRectElement).dataset.i !== undefined && !(target as SVGRectElement).dataset.ghost) {
      const i = Number((target as SVGRectElement).dataset.i);
      boxes.splice(i * 5, 5);
      manual = new Set([...manual].filter((m) => m !== i).map((m) => (m > i ? m - 1 : m)));
      drawOverlay();
      optionsChanged();
      return;
    }
    svg.setPointerCapture(e.pointerId);
    start = pt(e);
    ghost = document.createElementNS("http://www.w3.org/2000/svg", "rect");
    ghost.dataset.ghost = "1";
    ghost.setAttribute("rx", "8");
    svg.appendChild(ghost);
  });
  svg.addEventListener("pointermove", (e) => {
    if (!start || !ghost) return;
    const p = pt(e);
    const size = Math.max(Math.abs(p.x - start.x), Math.abs(p.y - start.y));
    ghost.setAttribute("x", String(p.x < start.x ? start.x - size : start.x));
    ghost.setAttribute("y", String(p.y < start.y ? start.y - size : start.y));
    ghost.setAttribute("width", String(size));
    ghost.setAttribute("height", String(size));
    ghost.setAttribute("rx", String(size / 2));
  });
  const end = (e: PointerEvent) => {
    if (!start || !ghost) return;
    const p = pt(e);
    const size = Math.max(Math.abs(p.x - start.x), Math.abs(p.y - start.y));
    const x = p.x < start.x ? start.x - size : start.x;
    const y = p.y < start.y ? start.y - size : start.y;
    ghost.remove();
    ghost = null;
    start = null;
    if (size >= 12) {
      manual.add(boxes.length / 5);
      boxes.push(x, y, size, size, 99);
      drawOverlay();
      optionsChanged();
    }
  };
  svg.addEventListener("pointerup", end);
  svg.addEventListener("pointercancel", () => {
    ghost?.remove();
    start = ghost = null;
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

$("again").addEventListener("click", () => {
  if (activeId) send({ type: "cancel", id: activeId });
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
worker.onmessage = (ev: MessageEvent<FromWorker>) => {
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
    case "detect-done": {
      boxes = m.boxes;
      manual = new Set();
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
      $("saveNote").textContent = `${fmtBytes(m.blob.size)} · metadata removed · processed locally in ${(m.ms / 1000).toFixed(1)}s`;
      setStatus(
        n === 0 ? "No faces covered. Check the photo, then add boxes by hand if needed." : `Done — ${n} face${n > 1 ? "s" : ""} covered. Always give the result a quick look.`,
        n === 0 ? "" : "ok",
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
        "Scrub through it before sharing — faces turned away from the camera can be missed.";
      setStatus("Done — preview below.", "ok");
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
};

window.addEventListener("pagehide", () => send({ type: "cleanup" }));
refreshOptionUi();
