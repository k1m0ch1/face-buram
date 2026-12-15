You are EVALUATOR 1 (technical) for face-buram. Repo root = current directory. Read docs/RESEARCH.md + docs/PLAN.md (the spec).
You do NOT fix code. You only test and write findings into findings-1.md.

Test thoroughly, actually run things:
1. `cargo fmt --check`, `cargo clippy --all-targets -- -D warnings`, `cargo test`, wasm build, `cd web && npm ci && npm run build`.
2. CLI on images (make test images; pico-detect test image at
   C:/tmp/pi-github-repos/runtime-mvKQkD/d5082d30326d3dd9802bb17b95df1ac81a415eb104845489aa5727f8658bab4b/assets/test.png)
   and on the real video C:/Users/k1m0c/Videos/lv_0_20261215195858.mp4 (write outputs to a temp dir, never into the repo).
   Check: faces actually covered (extract frames with ffmpeg and LOOK at them), no 1-frame face flashes, audio kept,
   metadata stripped (ffprobe / exiftool-like checks), each mode works, insecure modes gated.
3. Irreversibility: verify secure modes output does not depend on original pixels (e.g. censor two different images
   with identical boxes → censored regions must be statistically independent of the input; noise not seeded from image).
4. Memory: measure CLI peak RSS on the video (e.g. powershell Get-Process peak working set, or /usr/bin/time if available).
   Measure WASM size (raw + gzip). In the browser (Playwright, headless chromium is installed; use `npx playwright`),
   run the deployed site https://buram.yggdrasil.id AND local `npm run preview`, process an image and a short video,
   record performance.memory / heap usage, check for leaks across repeated runs, check console errors.
5. Check web makes NO network requests with user data (all client side) and does not download a model without asking.

Write findings to findings-1.md as a checklist, one per line, most severe first:
`- [ ] F1-NN [critical|high|medium|low] <what is wrong> | repro: <exact steps/command> | expected: <...>`
Only real, verified problems. Do not pad. If everything passes, leave findings-1.md EMPTY (zero bytes).
Overwrite the file each round (fresh evaluation). Then commit + push only findings-1.md ("chore(eval-tech): round findings").
Print a summary at the end.
