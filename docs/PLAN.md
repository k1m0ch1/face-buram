# face-buram — Build Plan

## Architecture
```
face-buram/
├─ crates/
│  ├─ buram-core/   # pure Rust: detection (PICO embedded), tracker, censor modes. no I/O, wasm-safe
│  ├─ buram-cli/    # CLI: image (png/jpg/webp) + video (via ffmpeg pipe), --mode, --detector, --pad
│  └─ buram-wasm/   # wasm-bindgen API: Engine{ detect(rgba,w,h), censor(rgba,w,h,boxes,mode) }
├─ web/             # static site (Vite + TS): drag-drop, preview, before/after slider, worker, Mediabunny
├─ deploy/          # wrangler.toml (Workers static assets, custom domain buram.yggdrasil.id)
├─ docs/            # RESEARCH.md, PLAN.md
├─ findings-1.md    # technical evaluator findings (Agent 3)
└─ findings-2.md    # user/UX evaluator findings (Agent 4)
```

## Milestones (each = one GitHub issue, closed when done)
1. Workspace scaffold: cargo workspace, CI (fmt, clippy, test, wasm build)
2. `buram-core`: PICO detector (embedded model), multi-scale, NMS clustering
3. `buram-core`: irreversible censor modes: solid, noise (CSPRNG), synthetic-blur, emoji; insecure blur/pixelate behind flag
4. `buram-core`: video tracker: IoU/centroid tracking, gap interpolation, hold frames, size-outlier rejection
5. `buram-cli`: images + video (ffmpeg rawvideo pipe, audio copied, metadata stripped), progress bar
6. `buram-wasm`: bindings, zero-copy buffer reuse, size-optimised build (`opt-level="z"`, `wasm-opt`)
7. `web`: UI: drop zone, options panel (detector / mode / padding / strength), image preview + before/after
8. `web`: video: Mediabunny + WebCodecs streaming in a Worker, progress animation, ETA, cancel, preview player
9. `web`: optional YuNet "accurate" detector: asks the user before downloading from R2
10. Deploy: Workers static assets → buram.yggdrasil.id, R2 for models
11. Docs: README (CLI + web usage, security rationale with citations)

## Agent loop
```
Builder (lawak cc/claude-sonnet-5-5)  ──build/commit/issues──▶ repo
      ▲                                                          │
      │ findings-1.md (Tech eval, lawak cc/claude-opus-5-5) ◀─────┤
      │ findings-2.md (User/UX eval, critical persona)      ◀─────┘
      └── loop until BOTH findings files are empty
```
- Evaluators **append** findings as `- [ ] F1-xx: ...` items. The builder fixes them, opens/closes an issue per finding, and **removes** the item.
- Stop condition: `findings-1.md` and `findings-2.md` contain no items after a fresh evaluation round.

## Memory budgets (acceptance criteria)
- WASM binary ≤ 1 MB gzip (PICO model embedded)
- Image: peak JS heap ≤ 3× image RGBA size
- Video: peak RAM independent of video length (streaming); 1080p ≤ ~300 MB tab total
- CLI: video processed frame-by-frame, RSS ≤ 150 MB for 1080p
