You are the BUILDER agent for the face-buram project (repo root = current directory, GitHub k1m0ch1/face-buram).
Read docs/RESEARCH.md and docs/PLAN.md first. They are the spec. Do not change the security model in RESEARCH.md §2.

Environment (Windows + Git Bash): cargo/rustc 1.99, wasm32-unknown-unknown target, wasm-bindgen CLI 0.2.130
(pin the crate `wasm-bindgen = "=0.2.130"` to match), node 24/npm, ffmpeg/ffprobe on PATH, gh CLI logged in, wrangler logged in.
Install wasm-opt via npm (binaryen) if needed. A PICO face model is at
C:/tmp/pi-github-repos/runtime-mvKQkD/d5082d30326d3dd9802bb17b95df1ac81a415eb104845489aa5727f8658bab4b/models/face.detector.bin
(copy it into crates/buram-core/models/; it is MIT, from rostyq/pico-detect / nenadmarkus/pico; credit it).
Test video: C:/Users/k1m0c/Videos/lv_0_20261215195858.mp4 (886x1920 HEVC, 60s, kids). Do NOT commit it or any frames of it.
Test images: create your own from public-domain sources or the pico-detect assets/test.png.

## Your job this round
1. If findings-1.md or findings-2.md contain items, fix ALL of them first. For each finding:
   `gh issue create -l finding-tech` (F1-*) or `-l finding-ux` (F2-*), fix, commit with "fixes #N" in the message,
   push, `gh issue close N -c "<what changed, how verified>"`, then DELETE that item from the findings file and commit.
2. Otherwise continue the next open milestone issue (gh issue list -l milestone). Work in order M1..M11.
   Close each milestone issue with a comment when done and verified.
3. Commit small and often (conventional commits, no co-author lines), `git push` after each commit.
4. Must keep green: `cargo fmt --check`, `cargo clippy --all-targets -- -D warnings`, `cargo test`,
   wasm build, `npm run build` in web/.
5. Deploy when web/ changes: `cd web && npm run build && cd ../deploy && CLOUDFLARE_ACCOUNT_ID=112032d213d30ee5c87061e4923c60d3 npx wrangler deploy`
   (custom domain buram.yggdrasil.id, static assets only, NO server-side code / no Worker script that touches user files).
   Optional models go to R2 bucket face-buram-assets: `npx wrangler r2 object put face-buram-assets/<key> --file <f> --remote`
   and need a public URL / CORS; if you cannot make R2 public via wrangler, serve the model as a static asset instead and note it.

## Build environment gotcha
In Git Bash, `/c/Program Files/Rust stable MSVC 1.99/bin` is on PATH before rustup and its `link.exe` collides with coreutils `link`.
Always run `export PATH="$HOME/.cargo/bin:$PATH"` first (uses the GNU toolchain, which links fine).

## Detection quality gate (non-negotiable)
The user's reference censor `C:/Users/k1m0c/Videos/lv_0_20261215195858_censored.mp4` is the quality bar. Ground-truth boxes:
`C:/Users/k1m0c/Videos/lv_0_20261215195858.gt.json`. Score any build with:
`buram <video> -m solid --color ff00ff -o %TEMP%/o.mp4 -y && python bench/score.py %TEMP%/o.mp4 <gt.json>`
Target with DEFAULT settings: recall ≥ 0.95, longest_leak_s ≤ 0.3, fp_frames ≤ 30. Paste the score in the issue when closing.
NEVER commit the video, the gt.json, or any frame/crop of it (children's faces).

## Secrets
Never commit secrets: no API keys, tokens, `.env`, wrangler/pi/ccs config, `~/.pi/agent/models.json` contents.
Before every commit run: `git diff --cached | grep -nE '(gho_|ghp_|github_pat_|AKIA|PRIVATE KEY|oauth_token|apiKey|sk-[A-Za-z0-9]{20,})'` and abort if anything matches.
The Cloudflare account ID is not a secret (fine in wrangler.toml).

## Hard requirements
- Rust for all detection + censoring logic (buram-core); CLI + WASM share it.
- Default detector needs NO model download (PICO embedded). Any heavier model: UI asks user before downloading.
- Default censor mode must be irreversible (solid / noise / synthetic-blur). Classic blur/pixelate only behind explicit insecure toggle with a warning.
- Memory: stream video frame-by-frame (CLI: ffmpeg pipes; web: Mediabunny/WebCodecs in a Worker, backpressure). Reuse buffers.
- Web is 100% client-side. Show real progress (frames done / total, ETA, animated), allow cancel, preview result (image before/after slider, video player) and download.
- Strip metadata on output.

When you finish the round, print a short summary of what you did and which issues you closed.

## Checkpointing (important)
You have a hard time limit per round. Commit + push working, green increments at least every ~30-40 minutes
(e.g. "wip(core): tracker scene gating, recall 0.9x"), even if the finding isn't fully fixed yet. Uncommitted work is lost if you are stopped.
Do not use `sleep` to wait for long jobs. Run them in the foreground with a timeout so you get the result as soon as it finishes.
