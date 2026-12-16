/// <reference lib="webworker" />
// One detection thread of the video scan pool: owns a wasm Engine (multi-scale YuNet embedded in
// the wasm, nothing to download) and turns scaled RGBA frames into boxes.
import init, { Engine } from "./wasm/buram.js";
import type { InitOutput } from "./wasm/buram.js";

export type DetIn =
  | { type: "init"; scales: number[] }
  | { type: "detect"; seq: number; buf: ArrayBuffer; w: number; h: number; srcW: number; srcH: number; full: boolean };
export type DetOut = { type: "ready" } | { type: "boxes"; seq: number; boxes: Float32Array };

const post = (m: DetOut, transfer: Transferable[] = []) =>
  (self as unknown as DedicatedWorkerGlobalScope).postMessage(m, transfer);

let wasm: InitOutput;
let eng: Engine | null = null;

self.onmessage = async (ev: MessageEvent<DetIn>) => {
  const m = ev.data;
  if (m.type === "init") {
    wasm ??= await init();
    eng?.free();
    eng = new Engine(crypto.getRandomValues(new Uint8Array(32)));
    eng.use_accurate(true);
    eng.set_scales(new Uint32Array(m.scales));
    post({ type: "ready" });
    return;
  }
  if (!eng) return;
  const ptr = eng.frame_ptr(m.w, m.h);
  new Uint8Array(wasm.memory.buffer, ptr, m.w * m.h * 4).set(new Uint8Array(m.buf));
  const boxes = eng.detect_scaled(m.srcW, m.srcH, m.full);
  post({ type: "boxes", seq: m.seq, boxes }, [boxes.buffer]);
};
