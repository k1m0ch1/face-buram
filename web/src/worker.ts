/// <reference lib="webworker" />
// All heavy work (decode, detect, censor, encode) runs here, off the UI thread.
// Detection + censoring logic is the Rust `buram-core` compiled to wasm; this file is glue.
import init, { Engine, VideoTracker, version } from "./wasm/buram.js";
import type { InitOutput } from "./wasm/buram.js";
import {
  ALL_FORMATS,
  BlobSource,
  BufferTarget,
  CanvasSink,
  Conversion,
  ConversionCanceledError,
  Input,
  Mp4OutputFormat,
  Output,
  QUALITY_HIGH,
  StreamTarget,
  WebMOutputFormat,
  canEncodeVideo,
} from "mediabunny";
import type { FromWorker, Opts, Progress, ToWorker } from "./types";

const post = (m: FromWorker, transfer: Transferable[] = []) =>
  (self as unknown as DedicatedWorkerGlobalScope).postMessage(m, transfer);

let wasm: InitOutput;
const canceled = new Set<number>();
// Optional accurate model bytes (kept so a fresh Engine can be built per job).
let yunetBytes: Uint8Array | null = null;

class Canceled extends Error {}

const ready = (async () => {
  wasm = await init();
  post({ type: "ready", version: version(), wasmKB: Math.round(wasm.memory.buffer.byteLength / 1024) });
})();

function newEngine(o: Opts, maxSide: number): Engine {
  // Seed comes from the OS CSPRNG via WebCrypto, never from image data.
  const eng = new Engine(crypto.getRandomValues(new Uint8Array(32)));
  if (o.detector === "yunet" && yunetBytes) {
    eng.load_yunet(yunetBytes);
    eng.use_accurate(true);
  }
  eng.set_detect(o.minFace, o.minScore, maxSide);
  eng.set_options(o.mode, o.color[0], o.color[1], o.color[2], o.ellipse, o.padding, o.strength, o.allowInsecure);
  return eng;
}

function writeFrame(eng: Engine, data: Uint8ClampedArray, w: number, h: number) {
  const ptr = eng.frame_ptr(w, h);
  new Uint8Array(wasm.memory.buffer, ptr, w * h * 4).set(data); // fresh view: memory may have grown
}

function readFrame(eng: Engine, into: Uint8ClampedArray, w: number, h: number) {
  const ptr = eng.frame_ptr(w, h);
  into.set(new Uint8Array(wasm.memory.buffer, ptr, w * h * 4));
}

// ───────────────────────────── images ─────────────────────────────

const MAX_PIXELS = 100_000_000;

async function decodeImage(file: File) {
  // `from-image` bakes EXIF orientation into pixels; output never carries EXIF.
  const bmp = await createImageBitmap(file, { imageOrientation: "from-image" });
  try {
    const { width: w, height: h } = bmp;
    if (w * h > MAX_PIXELS) throw new Error(`Image is too large (${w}×${h}). Max ~100 megapixels.`);
    const canvas = new OffscreenCanvas(w, h);
    const ctx = canvas.getContext("2d", { willReadFrequently: true })!;
    ctx.drawImage(bmp, 0, 0);
    return { canvas, ctx, w, h };
  } finally {
    bmp.close();
  }
}

async function detectImage(id: number, file: File, o: Opts) {
  const t0 = performance.now();
  const { ctx, w, h } = await decodeImage(file);
  const img = ctx.getImageData(0, 0, w, h);
  // Stills: scan at up to 1600 px on the long side (accuracy over speed; video uses far less).
  const eng = newEngine(o, o.detector === "yunet" ? 960 : 1600);
  try {
    const boxes = Array.from(eng.detect(new Uint8Array(img.data.buffer, img.data.byteOffset, img.data.byteLength), w, h));
    post({ type: "detect-done", id, boxes, w, h, ms: performance.now() - t0 });
  } finally {
    eng.free();
  }
}

async function censorImage(id: number, file: File, o: Opts, boxes: number[], outType: string) {
  const t0 = performance.now();
  const { canvas, ctx, w, h } = await decodeImage(file);
  const img = ctx.getImageData(0, 0, w, h);
  const eng = newEngine(o, 960);
  try {
    eng.censor(new Uint8Array(img.data.buffer, img.data.byteOffset, img.data.byteLength), w, h, new Float32Array(boxes));
  } finally {
    eng.free();
  }
  ctx.putImageData(img, 0, 0);
  const type = ["image/png", "image/jpeg", "image/webp"].includes(outType) ? outType : "image/png";
  // Re-encoding from raw pixels drops EXIF/XMP/ICC/thumbnails.
  const blob = await canvas.convertToBlob({ type, quality: 0.93 });
  post({ type: "image-done", id, blob, w, h, ms: performance.now() - t0 });
}

// ───────────────────────────── video ─────────────────────────────

const SPEED = {
  fast: { stride: 3, side: 384 },
  balanced: { stride: 2, side: 512 },
  thorough: { stride: 1, side: 640 },
} as const;

async function opfsDir(): Promise<FileSystemDirectoryHandle | null> {
  try {
    return await navigator.storage.getDirectory();
  } catch {
    return null;
  }
}

async function cleanupOpfs() {
  const dir = await opfsDir();
  if (!dir) return;
  // @ts-expect-error async iterator on directory handles is not in lib.dom yet
  for await (const [name] of dir.entries()) {
    if (String(name).startsWith("buram-")) await dir.removeEntry(name).catch(() => {});
  }
}

function nearestIndex(ts: Float64Array | number[], n: number, t: number): number {
  let lo = 0;
  let hi = n - 1;
  while (lo < hi) {
    const mid = (lo + hi) >> 1;
    if (ts[mid] < t) lo = mid + 1;
    else hi = mid;
  }
  if (lo > 0 && Math.abs(ts[lo - 1] - t) <= Math.abs(ts[lo] - t)) lo--;
  return lo;
}

async function processVideo(id: number, file: File, o: Opts) {
  const check = () => {
    if (canceled.has(id)) throw new Canceled();
  };
  const prog = (p: Progress) => post({ type: "progress", id, p });
  prog({ phase: "prepare", done: 0, total: 0 });

  using input = new Input({ source: new BlobSource(file), formats: ALL_FORMATS });
  const track = await input.getPrimaryVideoTrack();
  if (!track) throw new Error("No video track found in this file.");
  if (!(await track.canDecode())) {
    throw new Error(
      `Your browser cannot decode this video (${track.codec ?? "unknown codec"}). Try Chrome/Edge, or use the CLI which uses ffmpeg.`,
    );
  }
  const W = track.displayWidth;
  const H = track.displayHeight;
  const hasAudio = (await input.getPrimaryAudioTrack()) !== null;
  const duration = (await input.getDurationFromMetadata()) ?? (await input.computeDuration());
  const stats = await track.computePacketStats(120);
  const fps = Math.max(1, Math.min(120, stats.averagePacketRate || 30));
  const total = Math.max(1, Math.round(duration * fps));
  const sp = SPEED[o.speed];

  // ── pass 1: scan (small frames, one at a time, decoder back-pressure via the async iterator)
  const eng = newEngine(o, o.detector === "yunet" ? Math.min(sp.side, 480) : sp.side);
  let plan: import("./wasm/buram.js").FramePlan | null = null;
  const stamps: number[] = [];
  try {
    const [dw, dh] = eng.detect_size(W, H);
    const tracker = new VideoTracker(fps, Math.round(fps * 0.4), sp.stride);
    const sink = new CanvasSink(track, { width: dw, height: dh, fit: "fill", poolSize: 2 });
    let idx = 0;
    let faces = 0;
    let lastPost = 0;
    const empty: Float32Array = new Float32Array(0);
    for await (const wc of sink.canvases()) {
      check();
      stamps.push(wc.timestamp);
      let boxes: Float32Array = empty;
      if (idx % sp.stride === 0) {
        const c = wc.canvas as OffscreenCanvas;
        const ctx = c.getContext("2d", { willReadFrequently: true })!;
        const img = ctx.getImageData(0, 0, dw, dh);
        writeFrame(eng, img.data, dw, dh);
        boxes = eng.detect_scaled(W, H);
      }
      const causal = tracker.push(boxes);
      faces = Math.max(faces, causal.length / 5);
      idx++;
      const now = performance.now();
      if (now - lastPost > 100) {
        lastPost = now;
        prog({ phase: "scan", done: idx, total: Math.max(total, idx), faces });
      }
    }
    prog({ phase: "scan", done: idx, total: idx, faces });
    plan = tracker.finish();
    tracker.free();
    if (stamps.length === 0) throw new Error("The video has no decodable frames.");
  } catch (e) {
    eng.free();
    throw e;
  }

  // ── pass 2: decode → censor in wasm → encode (audio copied when the container allows)
  const frames = stamps.length;
  const boxCount = plan.total_boxes();
  const useMp4 = await canEncodeVideo("avc", { width: W & ~1, height: H & ~1 });
  const codec = useMp4 ? "avc" : "vp9";
  const ext = useMp4 ? "mp4" : "webm";
  const mime = useMp4 ? "video/mp4" : "video/webm";

  const dir = await opfsDir();
  let access: FileSystemSyncAccessHandle | null = null;
  let fileHandle: FileSystemFileHandle | null = null;
  let target: StreamTarget | BufferTarget;
  const fname = `buram-${id}-${Date.now()}.${ext}`;
  if (dir && "createSyncAccessHandle" in FileSystemFileHandle.prototype) {
    fileHandle = await dir.getFileHandle(fname, { create: true });
    access = await fileHandle.createSyncAccessHandle();
    const handle = access;
    target = new StreamTarget(
      new WritableStream({
        write(chunk) {
          handle.write(chunk.data, { at: chunk.position });
        },
      }),
      { chunked: true, chunkSize: 8 * 1024 * 1024 },
    );
  } else {
    target = new BufferTarget();
  }
  const output = new Output({
    format: useMp4 ? new Mp4OutputFormat({ fastStart: false }) : new WebMOutputFormat(),
    target,
  });

  const canvas = new OffscreenCanvas(W, H);
  const ctx = canvas.getContext("2d", { willReadFrequently: true })!;
  let encoded = 0;
  let lastPost = 0;
  const last = plan.frames() - 1;

  const conversion = await Conversion.init({
    input,
    output,
    video: {
      codec,
      width: W & ~1,
      height: H & ~1,
      fit: "fill",
      quality: QUALITY_HIGH,
      forceTranscode: true,
      processedWidth: W & ~1,
      processedHeight: H & ~1,
      process: (sample) => {
        if (canceled.has(id)) throw new Canceled();
        const w = sample.displayWidth;
        const h = sample.displayHeight;
        if (canvas.width !== w || canvas.height !== h) {
          canvas.width = w;
          canvas.height = h;
        }
        sample.draw(ctx, 0, 0, w, h);
        const img = ctx.getImageData(0, 0, w, h);
        writeFrame(eng, img.data, w, h);
        const i = Math.min(last, nearestIndex(stamps, frames, sample.timestamp));
        const boxes = plan!.boxes_at(i);
        // sample dims can differ from the scan dims after rounding; scale boxes if so
        if (w !== W || h !== H) {
          const sx = w / W;
          const sy = h / H;
          for (let k = 0; k + 4 < boxes.length; k += 5) {
            boxes[k] *= sx;
            boxes[k + 1] *= sy;
            boxes[k + 2] *= sx;
            boxes[k + 3] *= sy;
          }
        }
        eng.censor_frame(boxes);
        readFrame(eng, img.data, w, h);
        ctx.putImageData(img, 0, 0);
        encoded++;
        const now = performance.now();
        if (now - lastPost > 100) {
          lastPost = now;
          prog({ phase: "encode", done: encoded, total: frames });
        }
        return canvas;
      },
    },
    // Metadata: do NOT copy the input's tags (title, GPS, device, creation time…).
    tags: { creationTime: null },
    audio: {},
    showWarnings: false,
  });
  if (!conversion.isValid) {
    eng.free();
    access?.close();
    throw new Error("This video cannot be converted in the browser (no usable track/codec combination).");
  }

  const onCancel = setInterval(() => {
    if (canceled.has(id) && conversion.state === "executing") void conversion.cancel();
  }, 100);
  try {
    prog({ phase: "encode", done: 0, total: frames });
    await conversion.execute();
  } catch (e) {
    clearInterval(onCancel);
    eng.free();
    plan.free();
    access?.close();
    if (dir && fileHandle) await dir.removeEntry(fname).catch(() => {});
    if (e instanceof ConversionCanceledError || e instanceof Canceled || canceled.has(id)) throw new Canceled();
    throw e;
  }
  clearInterval(onCancel);
  eng.free();
  plan.free();
  prog({ phase: "finish", done: frames, total: frames });

  let blob: Blob;
  if (access && fileHandle) {
    access.flush();
    access.close();
    blob = await fileHandle.getFile(); // disk-backed File, not RAM
  } else {
    const buf = (target as BufferTarget).buffer;
    if (!buf) throw new Error("encoder produced no data");
    blob = new Blob([buf], { type: mime });
  }
  if (blob.size === 0) throw new Error("encoder produced an empty file");
  post({
    type: "video-done",
    id,
    file: blob.type ? blob : blob.slice(0, blob.size, mime),
    mime,
    ext,
    frames,
    boxCount,
    fps,
    w: W,
    h: H,
    hasAudio,
    onDisk: access !== null,
    codec,
  });
}

// ───────────────────────────── dispatch ─────────────────────────────

self.onmessage = async (ev: MessageEvent<ToWorker>) => {
  const m = ev.data;
  if (m.type === "cancel") {
    canceled.add(m.id);
    return;
  }
  await ready;
  if (m.type === "cleanup") {
    await cleanupOpfs();
    return;
  }
  try {
    if (m.type === "load-model") {
      try {
        const probe = new Engine(crypto.getRandomValues(new Uint8Array(32)));
        probe.load_yunet(new Uint8Array(m.bytes)); // validates it really is YuNet
        probe.free();
        yunetBytes = new Uint8Array(m.bytes);
        post({ type: "model-loaded", id: m.id, ok: true });
      } catch (e) {
        yunetBytes = null;
        post({ type: "model-loaded", id: m.id, ok: false, message: e instanceof Error ? e.message : String(e) });
      }
      return;
    }
    if (m.type === "detect-image") await detectImage(m.id, m.file, m.opts);
    else if (m.type === "censor-image") await censorImage(m.id, m.file, m.opts, m.boxes, m.outType);
    else if (m.type === "video") {
      await cleanupOpfs();
      await processVideo(m.id, m.file, m.opts);
    }
  } catch (e) {
    if (e instanceof Canceled || canceled.has(m.id)) post({ type: "canceled", id: m.id });
    else post({ type: "error", id: m.id, message: e instanceof Error ? e.message : String(e) });
  } finally {
    canceled.delete(m.id);
  }
};
