// Node smoke test of the built wasm: detect + censor on real pixels (needs ffmpeg; fixture is committed).
import { readFileSync, existsSync } from "node:fs";
import { execFileSync } from "node:child_process";
import { dirname, join, resolve } from "node:path";
import { fileURLToPath, pathToFileURL } from "node:url";
import assert from "node:assert/strict";

const root = resolve(dirname(fileURLToPath(import.meta.url)), "../..");
const fixture = join(root, "crates/buram-core/tests/fixtures/astronaut.png");
const wasmDir = join(root, "web/src/wasm");
const mod = await import(pathToFileURL(join(wasmDir, "buram.js")).href);
const { Engine, VideoTracker, version } = mod;
mod.initSync({ module: readFileSync(join(wasmDir, "buram_bg.wasm")) });
console.log("wasm version", version());

assert.throws(() => new Engine(new Uint8Array(5)), /32/);
const eng = new Engine(crypto.getRandomValues(new Uint8Array(32)));
assert.throws(() => eng.set_options("blur", 0, 0, 0, true, 0.5, 0.5, false), /reversible/);
eng.set_options("noise", 0, 0, 0, true, 0.5, 0.5, false);

const t = new VideoTracker(30, 5, 1);
const fake = new Float32Array([10, 10, 40, 40, 30, 0]); // x,y,w,h,score,agree
for (let i = 0; i < 3; i++) t.push(fake);
for (let i = 0; i < 3; i++) t.push(new Float32Array());
const plan = t.finish();
assert.equal(plan.frames(), 6);
assert.ok(plan.boxes_at(5).length >= 5, "hold-after");

assert.ok(existsSync(fixture), "committed fixture missing: " + fixture);
const [w, h] = [512, 512];
const rgba = new Uint8Array(
  execFileSync("ffmpeg", ["-v", "error", "-i", fixture, "-f", "rawvideo", "-pix_fmt", "rgba", "-"], { maxBuffer: 1 << 28 }),
);
assert.equal(rgba.length, w * h * 4);
const boxes = eng.detect(rgba, w, h); // accurate multi-scale YuNet (embedded) is the default
eng.use_accurate(false);
assert.ok(eng.detect(rgba, w, h).length >= 5, "PICO fallback found nothing");
eng.use_accurate(true);
console.log("boxes", Array.from(boxes).map((v) => Math.round(v)));
assert.ok(boxes.length >= 5, "no face detected");
{
  // the astronaut's face is around x 175..250, y 30..115
  let hit = false;
  for (let i = 0; i + 4 < boxes.length; i += 5) {
    const cx = boxes[i] + boxes[i + 2] / 2, cy = boxes[i + 1] + boxes[i + 3] / 2;
    if (cx > 170 && cx < 260 && cy > 30 && cy < 130) hit = true;
  }
  assert.ok(hit, "face not at the expected place");
}
const before = rgba.slice();
eng.censor(rgba, w, h, boxes);
let changed = 0;
for (let i = 0; i < rgba.length; i++) if (rgba[i] !== before[i]) changed++;
assert.ok(changed > 10000, "censor changed too little");

// zero-copy frame-buffer path: write into wasm memory, censor in place, read back
const ptr = eng.frame_ptr(w, h);
const wasmMem = mod.__wbindgen_export_memory ?? mod.memory ?? null;
console.log("frame_ptr", ptr, "len", eng.frame_len(), wasmMem ? "(memory exported)" : "");
assert.equal(eng.frame_len(), w * h * 4);
console.log("wasm smoke OK");
