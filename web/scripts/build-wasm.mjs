// cargo (wasm profile) -> wasm-bindgen (web target) -> wasm-opt -Oz  =>  web/src/wasm/
import { execFileSync } from "node:child_process";
import { existsSync, mkdirSync, statSync, readFileSync, writeFileSync, rmSync } from "node:fs";
import { gzipSync } from "node:zlib";
import { dirname, join, resolve } from "node:path";
import { fileURLToPath } from "node:url";

const root = resolve(dirname(fileURLToPath(import.meta.url)), "../..");
const outDir = join(root, "web/src/wasm");
const targetDir = process.env.CARGO_TARGET_DIR
  ? resolve(process.env.CARGO_TARGET_DIR)
  : join(root, "target");
const raw = join(targetDir, "wasm32-unknown-unknown/wasm/buram_wasm.wasm");
const env = { ...process.env, RUSTFLAGS: `${process.env.RUSTFLAGS ?? ""} -C target-feature=+simd128`.trim(), PATH: `${process.env.USERPROFILE ?? ""}/.cargo/bin${process.platform === "win32" ? ";" : ":"}${process.env.PATH}` };
const run = (cmd, args, opts = {}) => execFileSync(cmd, args, { stdio: "inherit", cwd: root, env, ...opts });

run("cargo", ["build", "-p", "buram-wasm", "--target", "wasm32-unknown-unknown", "--profile", "wasm"]);
rmSync(outDir, { recursive: true, force: true });
mkdirSync(outDir, { recursive: true });
run("wasm-bindgen", ["--target", "web", "--out-dir", outDir, "--out-name", "buram", raw]);

const wasm = join(outDir, "buram_bg.wasm");
const wasmOpt = join(root, "web/node_modules/binaryen/bin/wasm-opt"); // node script
const before = statSync(wasm).size;
if (existsSync(wasmOpt)) {
  run(process.execPath, [wasmOpt, "-Oz", "--enable-bulk-memory", "--enable-simd", "--enable-nontrapping-float-to-int", "--enable-sign-ext", "--enable-mutable-globals", "--strip-debug", "--strip-producers", wasm, "-o", wasm]);
} else {
  console.warn("wasm-opt not found, skipping");
}
const after = statSync(wasm).size;
const gz = gzipSync(readFileSync(wasm)).length;
const line = `wasm: ${(before / 1024).toFixed(0)} KB -> ${(after / 1024).toFixed(0)} KB, gzip ${(gz / 1024).toFixed(0)} KB (budget 1024 KB)`;
console.log(line);
if (gz > 1024 * 1024) { console.error("wasm exceeds 1 MB gzip budget"); process.exit(1); }
writeFileSync(join(outDir, "SIZE.txt"), line + "\n");
