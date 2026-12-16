/// <reference lib="webworker" />
// All heavy work (decode, detect, censor, encode) runs here, off the UI thread.
// Detection + censoring logic is the Rust `buram-core` compiled to wasm; this file is glue.
import init, { CutDetector, Engine, VideoTracker, version } from "./wasm/buram.js";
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
import type { FromWorker, Opts, Progress, ReviewTrack, ToWorker } from "./types";
import type { DetIn, DetOut } from "./detect-worker";

const post = (m: FromWorker, transfer: Transferable[] = []) =>
  (self as unknown as DedicatedWorkerGlobalScope).postMessage(m, transfer);

let wasm: InitOutput;
const canceled = new Set<number>();
const reviewWaiters = new Map<number, (r: { off: number[]; extra: number[] }) => void>();

class Canceled extends Error {}

const ready = (async () => {
  wasm = await init();
  post({ type: "ready", version: version(), wasmKB: Math.round(wasm.memory.buffer.byteLength / 1024) });
})();

// Sensitivity → how strict the accurate detector is on still images (0 normal, 1 safe, 2 very safe).
function stillLevel(minScore: number): number {
  return minScore >= 12 ? 0 : minScore >= 8 ? 1 : 2;
}

function newEngine(o: Opts, maxSide: number, scales?: number[]): Engine {
  // Seed comes from the OS CSPRNG via WebCrypto, never from image data.
  const eng = new Engine(crypto.getRandomValues(new Uint8Array(32)));
  eng.use_accurate(o.detector === "accurate");
  if (scales) eng.set_scales(new Uint32Array(scales));
  eng.set_still_level(stillLevel(o.minScore));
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
  const eng = newEngine(o, 1600);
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

// Accurate detector: how often it runs (the tracker bridges the frames in between) and at which
// scales (longest side, px). Thorough runs every frame at all three scales, like the CLI default.
// `hiEvery`: the largest scale runs on every N-th detection only.
const SPEED = {
  fast: { stride: 3, side: 384, scales: [480, 960, 1920], hiEvery: 2 },
  balanced: { stride: 2, side: 512, scales: [480, 960, 1920], hiEvery: 2 },
  thorough: { stride: 1, side: 640, scales: [480, 960, 1920], hiEvery: 2 },
} as const;

/** Pool of detection workers (accurate detector); the main worker keeps decoding while they run. */
class DetPool {
  private workers: Worker[] = [];
  private idle: Worker[] = [];
  private waiters: ((w: Worker) => void)[] = [];
  private pending = new Map<number, (b: Float32Array) => void>();
  private seq = 0;
  size = 0;

  static async create(n: number, scales: number[]): Promise<DetPool> {
    const p = new DetPool();
    p.size = n;
    await Promise.all(
      Array.from({ length: n }, () => {
        const w = new Worker(new URL("./detect-worker.ts", import.meta.url), { type: "module" });
        p.workers.push(w);
        return new Promise<void>((resolve, reject) => {
          w.onerror = (e) => reject(new Error(`detector worker failed: ${e.message}`));
          w.onmessage = (ev: MessageEvent<DetOut>) => {
            if (ev.data.type === "ready") {
              w.onmessage = (e2: MessageEvent<DetOut>) => p.onMsg(w, e2.data);
              p.idle.push(w);
              resolve();
            }
          };
          w.postMessage({ type: "init", scales } satisfies DetIn);
        });
      }),
    );
    return p;
  }

  private onMsg(w: Worker, m: DetOut) {
    if (m.type !== "boxes") return;
    this.pending.get(m.seq)?.(m.boxes);
    this.pending.delete(m.seq);
    const next = this.waiters.shift();
    if (next) next(w);
    else this.idle.push(w);
  }

  acquire(): Promise<Worker> {
    const w = this.idle.pop();
    return w ? Promise.resolve(w) : new Promise((r) => this.waiters.push(r));
  }

  run(w: Worker, buf: ArrayBuffer, dw: number, dh: number, srcW: number, srcH: number, full: boolean): Promise<Float32Array> {
    const seq = ++this.seq;
    return new Promise((resolve) => {
      this.pending.set(seq, resolve);
      w.postMessage({ type: "detect", seq, buf, w: dw, h: dh, srcW, srcH, full } satisfies DetIn, [buf]);
    });
  }

  close() {
    for (const w of this.workers) w.terminate();
    this.workers = [];
  }
}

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

const FRIENDLY_CODEC: Record<string, string> = {
  hevc: "HEVC / H.265 (iPhone and Android “High Efficiency” video)",
  prores: "Apple ProRes",
  av1: "AV1",
};

/** Check right after the file is picked whether this browser can decode it. */
async function probeVideo(id: number, file: File) {
  try {
    using input = new Input({ source: new BlobSource(file), formats: ALL_FORMATS });
    const track = await input.getPrimaryVideoTrack();
    if (!track) {
      post({ type: "probed", id, ok: false, codec: null, w: 0, h: 0, duration: 0, message: "This file has no video in it." });
      return;
    }
    const ok = await track.canDecode();
    const duration = (await input.getDurationFromMetadata()) ?? 0;
    const name = track.codec ? (FRIENDLY_CODEC[track.codec] ?? track.codec.toUpperCase()) : "an unknown format";
    post({
      type: "probed",
      id,
      ok,
      codec: track.codec ?? null,
      w: track.displayWidth,
      h: track.displayHeight,
      duration,
      message: ok
        ? undefined
        : `This video is in a format your browser can't open (${name}). Try Chrome or Edge on a computer, or set your phone camera to “Most compatible” and film again.`,
    });
  } catch {
    post({ type: "probed", id, ok: false, codec: null, w: 0, h: 0, duration: 0, message: "This file doesn't look like a video this browser can read." });
  }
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
      `This video is in a format your browser can't open (${track.codec ?? "unknown"}). Try Chrome or Edge on a computer, or set your phone camera to “Most compatible”.`,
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

  // ── pass 1: scan (frames decoded one at a time; accurate detection runs in a worker pool)
  const accurate = o.detector === "accurate";
  const eng = newEngine(o, sp.side, [...sp.scales]);
  const checks: number[] = [];
  let plan: import("./wasm/buram.js").FramePlan | null = null;
  let trackSet: import("./wasm/buram.js").TrackSet | null = null;
  const stamps: number[] = [];
  let pool: DetPool | null = null;
  try {
    const [dw, dh] = eng.detect_size(W, H);
    const stride = sp.stride;
    const tracker = accurate ? VideoTracker.accurate(fps, stride, Math.min(W, H)) : new VideoTracker(fps, Math.round(fps * 0.4), stride);
    const cuts = new CutDetector();
    if (accurate) {
      // Each detector worker owns a wasm instance + frame buffers: keep the pool small, and smaller
      // still on low-memory devices (phones / 4 GB laptops).
      const mem = (navigator as Navigator & { deviceMemory?: number }).deviceMemory ?? 8;
      const cap = mem <= 4 ? 2 : 3;
      const n = Math.max(1, Math.min(cap, (navigator.hardwareConcurrency || 4) - 1));
      pool = await DetPool.create(n, [...sp.scales]);
    }
    const sink = new CanvasSink(track, { width: dw, height: dh, fit: "fill", poolSize: 2 });
    let idx = 0;
    let done = 0;
    let faces = 0;
    let lastPost = 0;
    const empty = new Float32Array(0);
    const inflight: { cut: boolean; p: Promise<Float32Array> | null }[] = [];
    const drain = async (limit: number) => {
      while (inflight.length > limit) {
        const it = inflight.shift()!;
        const boxes = it.p ? await it.p : empty;
        if (it.cut) tracker.mark_cut();
        faces = Math.max(faces, tracker.push(boxes).length / 5);
        done++;
        const now = performance.now();
        if (now - lastPost > 100) {
          lastPost = now;
          prog({ phase: "scan", done, total: Math.max(total, idx), faces });
        }
      }
    };
    for await (const wc of sink.canvases()) {
      check();
      stamps.push(wc.timestamp);
      const c = wc.canvas as OffscreenCanvas;
      const ctx = c.getContext("2d", { willReadFrequently: true })!;
      const img = ctx.getImageData(0, 0, dw, dh);
      writeFrame(eng, img.data, dw, dh);
      const cut = cuts.push_engine_frame(eng);
      let p: Promise<Float32Array> | null = null;
      if (idx % stride === 0) {
        if (pool) {
          const w = await pool.acquire();
          check();
          // the largest scale runs on every other detection only (as in the CLI): ~1.6x faster
          p = pool.run(w, img.data.buffer as ArrayBuffer, dw, dh, W, H, (sp.hiEvery as number) === 1 || (idx / stride) % sp.hiEvery === 0);
        } else {
          p = Promise.resolve(eng.detect_scaled(W, H, true));
        }
      }
      inflight.push({ cut, p });
      idx++;
      await drain(pool ? pool.size + 1 : 0);
    }
    await drain(0);
    prog({ phase: "scan", done: idx, total: idx, faces });
    trackSet = tracker.finish_tracks();
    tracker.free();
    cuts.free();
    if (stamps.length === 0) throw new Error("The video has no decodable frames.");
  } catch (e) {
    eng.free();
    throw e;
  } finally {
    pool?.close();
  }

  // ── review: let the user drop false tracks / add missed regions before the slow encode pass
  {
    const ts = trackSet!;
    const infos: ReviewTrack[] = [];
    const sink = new CanvasSink(track, { width: Math.min(W, 720), height: Math.round((Math.min(W, 720) * H) / W), fit: "fill", poolSize: 1 });
    const THUMBS = 160;
    for (let i = 0; i < ts.count(); i++) {
      check();
      const inf = ts.info(i);
      const [f0, f1, , best, wide] = inf;
      const items = ts.items(i);
      // thumbnail from the track's middle observation
      const mid = Math.floor(items.length / 10) * 5;
      const [mf, bx, by, bw, bh] = [items[mid], items[mid + 1], items[mid + 2], items[mid + 3], items[mid + 4]];
      let thumb: Blob | null = null;
      if (infos.length < THUMBS) {
        try {
          const wc = await sink.getCanvas(stamps[Math.min(stamps.length - 1, mf)]);
          if (wc) {
            const sc = (wc.canvas as OffscreenCanvas).width / W;
            const pad = Math.max(bw, bh) * 0.35;
            const sx = Math.max(0, (bx - pad) * sc);
            const sy = Math.max(0, (by - pad) * sc);
            const sw = Math.max(8, (bw + 2 * pad) * sc);
            const sh = Math.max(8, (bh + 2 * pad) * sc);
            const oc = new OffscreenCanvas(96, 96);
            oc.getContext("2d")!.drawImage(wc.canvas as OffscreenCanvas, sx, sy, sw, sh, 0, 0, 96, 96);
            thumb = await oc.convertToBlob({ type: "image/jpeg", quality: 0.7 });
          }
        } catch {
          thumb = null;
        }
      }
      infos.push({ id: i, t0: stamps[Math.min(stamps.length - 1, f0)] ?? 0, t1: stamps[Math.min(stamps.length - 1, f1)] ?? 0, best, wide, thumb, items });
      // a face area that ends mid-video is where a face may slip out of its cover: suggest a look
      if (f1 < stamps.length - 8 && f1 - f0 >= fps) checks.push(stamps[Math.min(stamps.length - 1, f1)] ?? 0);
      if (i % 4 === 0) prog({ phase: "review", done: i, total: ts.count() });
    }
    checks.sort((a, b) => a - b);
    const merged: number[] = [];
    for (const c of checks) if (!merged.length || c - merged[merged.length - 1] > 1.5) merged.push(c);
    checks.length = 0;
    checks.push(...merged.slice(0, 12));
    post({ type: "review", id, tracks: infos, fps, w: W, h: H, duration, stamps: Float64Array.from(stamps) });
    const decision = await new Promise<{ off: number[]; extra: number[] }>((resolve, reject) => {
      reviewWaiters.set(id, resolve);
      const t = setInterval(() => {
        if (canceled.has(id)) {
          clearInterval(t);
          reviewWaiters.delete(id);
          reject(new Canceled());
        }
      }, 150);
      const orig = resolve;
      reviewWaiters.set(id, (r) => {
        clearInterval(t);
        orig(r);
      });
    }).catch((e) => {
      eng.free();
      ts.free();
      throw e;
    });
    // manual regions are given in seconds; convert to frame indexes
    const extra: number[] = [];
    for (let k = 0; k + 5 < decision.extra.length; k += 6) {
      const a = nearestIndex(stamps, stamps.length, decision.extra[k]);
      const b = nearestIndex(stamps, stamps.length, decision.extra[k + 1]);
      extra.push(a, Math.max(a, b), decision.extra[k + 2], decision.extra[k + 3], decision.extra[k + 4], decision.extra[k + 5]);
    }
    plan = ts.build_plan(stamps.length, new Uint32Array(decision.off), new Float32Array(extra));
    ts.free();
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
    checks,
  });
}

// ───────────────────────────── dispatch ─────────────────────────────

self.onmessage = async (ev: MessageEvent<ToWorker>) => {
  const m = ev.data;
  if (m.type === "cancel") {
    canceled.add(m.id);
    return;
  }
  if (m.type === "review-done") {
    reviewWaiters.get(m.id)?.({ off: m.off, extra: m.extra });
    reviewWaiters.delete(m.id);
    return;
  }
  await ready;
  if (m.type === "cleanup") {
    await cleanupOpfs();
    return;
  }
  try {
    if (m.type === "probe") await probeVideo(m.id, m.file);
    else if (m.type === "detect-image") await detectImage(m.id, m.file, m.opts);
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
