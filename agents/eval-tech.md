You are EVALUATOR 1 (technical) for face-buram. Repo root = current directory. Read docs/RESEARCH.md + docs/PLAN.md (the spec).
You do NOT fix code. You only test and write findings into findings-1.md.

Test thoroughly, actually run things:
1. `cargo fmt --check`, `cargo clippy --all-targets -- -D warnings`, `cargo test`, wasm build, `cd web && npm ci && npm run build`.
2. CLI on images (make test images; pico-detect test image at
   C:/tmp/pi-github-repos/runtime-mvKQkD/d5082d30326d3dd9802bb17b95df1ac81a415eb104845489aa5727f8658bab4b/assets/test.png)
   and on the real video C:/Users/k1m0c/Videos/lv_0_20261215195858.mp4 (write outputs to a temp dir, never into the repo).
   Check: faces actually covered (extract frames with ffmpeg and LOOK at them), no 1-frame face flashes, audio kept,
   metadata stripped (ffprobe / exiftool-like checks), each mode works, insecure modes gated.
2b. DETECTION RECALL BENCHMARK (mandatory, the orchestrator verified PICO-only misses many faces on the real video):
   Ground truth: faces are visible at roughly 0:01-0:05 (pull-up bar, small face), 0:06-0:10 (close-up boy push-up),
   0:12-0:14, 0:19-0:28 (push-ups by the TV timer, side/tilted faces), 0:30-0:31, 0:34-0:41 (kids at gaming PC, side view),
   0:55-0:57 (two kids eating on the mat). Food/street/masjid scenes (0:41-0:55) contain NO faces.
   Extract 1 frame every 0.5 s from the CLI output (default settings) and inspect them. Report as a critical finding if
   any clearly visible face is uncovered in >10% of sampled face frames, or if there are recurring false boxes on food,
   whiteboard, floor. The fix may require a stronger detector: e.g. embedding the ~230 KB YuNet ONNX (libfacedetection,
   BSD-3/MIT-compatible) and running it with a pure-Rust runtime (tract) in BOTH CLI and WASM, keeping PICO as the
   ultra-light option; also skin-tone/temporal checks to reject false positives. Measure WASM size impact.
2c. Score with the benchmark (authoritative): ground truth C:/Users/k1m0c/Videos/lv_0_20261215195858.gt.json, derived from the
   user-approved reference C:/Users/k1m0c/Videos/lv_0_20261215195858_censored.mp4. Run the CLI with DEFAULT settings plus
   `-m solid --color ff00ff`, then `python bench/score.py <out.mp4> <gt.json>`. Gate: recall >= 0.95, longest_leak_s <= 0.3,
   fp_frames <= 30. Anything worse is a critical finding with the numbers. Also compare visually against the reference.
2d. Secrets: scan `git log -p --all` for tokens/keys (gho_, ghp_, github_pat_, AKIA, PRIVATE KEY, oauth_token, apiKey, sk-...),
   and ensure no media of the user's video / gt.json is tracked. Any hit = critical finding.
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
