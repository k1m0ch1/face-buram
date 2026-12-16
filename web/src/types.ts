export type Mode = "solid" | "noise" | "synthetic-blur" | "emoji" | "pixelate" | "blur";
export type Speed = "fast" | "balanced" | "thorough";
export type Detector = "accurate" | "pico";

export interface Opts {
  mode: Mode;
  color: [number, number, number];
  ellipse: boolean;
  /** extra size around each box, 0..1 */
  padding: number;
  /** 0..1 */
  strength: number;
  allowInsecure: boolean;
  /** detector cluster-score threshold (lower = more sensitive, more false positives) */
  minScore: number;
  minFace: number;
  speed: Speed;
  detector: Detector;
}

export const SECURE_MODES: Mode[] = ["solid", "noise", "synthetic-blur", "emoji"];
export const INSECURE_MODES: Mode[] = ["pixelate", "blur"];

export type ToWorker =
  | { type: "detect-image"; id: number; file: File; opts: Opts }
  | { type: "censor-image"; id: number; file: File; opts: Opts; boxes: number[]; outType: string }
  | { type: "video"; id: number; file: File; opts: Opts }
  | { type: "probe"; id: number; file: File }
  | { type: "review-done"; id: number; off: number[]; extra: number[] }
  | { type: "cancel"; id: number }
  | { type: "cleanup" };

export interface Progress {
  phase: "prepare" | "scan" | "review" | "encode" | "finish";
  done: number;
  total: number;
  /** boxes found so far (scan phase) */
  faces?: number;
}

export type FromWorker =
  | { type: "ready"; version: string; wasmKB: number }
  | { type: "progress"; id: number; p: Progress }
  | { type: "detect-done"; id: number; boxes: number[]; w: number; h: number; ms: number }
  | { type: "image-done"; id: number; blob: Blob; w: number; h: number; ms: number }
  | {
      type: "video-done";
      id: number;
      file: Blob;
      mime: string;
      ext: string;
      frames: number;
      boxCount: number;
      fps: number;
      w: number;
      h: number;
      hasAudio: boolean;
      onDisk: boolean;
      codec: string;
      /** seconds where a face area ended without a scene cut: worth a manual look */
      checks: number[];
    }
  | { type: "review"; id: number; tracks: ReviewTrack[]; fps: number; w: number; h: number; duration: number; stamps: Float64Array }
  | { type: "probed"; id: number; ok: boolean; codec: string | null; w: number; h: number; duration: number; message?: string }
  | { type: "canceled"; id: number }
  | { type: "error"; id: number; message: string };

/** A face track found by the scan, shown to the user for review before encoding. */
export interface ReviewTrack {
  id: number;
  t0: number;
  t1: number;
  /** best detector score 0..100 */
  best: number;
  /** widest box in source px */
  wide: number;
  thumb: Blob | null;
  /** covered boxes, flat `[frame, x, y, w, h]…` in source px (drawn live on the review video) */
  items: Float32Array;
}
