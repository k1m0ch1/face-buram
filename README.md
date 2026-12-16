# buram

> *buram* (Indonesian) = blurry / masked.

Detect faces in photos and videos and cover them in a way that **cannot be reversed**.
Rust core (`buram-core`) shared by a CLI and a WebAssembly build; the web app runs **100 % in your browser**.

**Try it: <https://buram.yggdrasil.id>** — files never leave your device (static site, no server code).

## Why not just blur?

Blur and pixelation are deterministic functions of the real face, so models can undo them or recognise people straight through them:

| Attack | Beats | Reference |
|---|---|---|
| Recognition without reconstruction | pixelation, Gaussian blur, P3 | McPherson et al., [arXiv:1609.00408](https://arxiv.org/abs/1609.00408) |
| Diffusion deblurring + identity retrieval, **95.9 %** re-identification | Gaussian blur, any strength | Zhai et al. (Revelio), [arXiv:2506.12344](https://arxiv.org/abs/2506.12344) |
| Adaptive attack on "blur + JPEG/noise" (0 % → **88.7 %**) | blur + post-processing | same, §VI |
| Aligning many pixelated video frames | pixelation in video | [arXiv:2009.13856](https://arxiv.org/abs/2009.13856), Cavedon et al. WOOT 2011 |
| Generative up-sampling | low-res / pixelated | [arXiv:2003.03808](https://arxiv.org/abs/2003.03808) |
| Systematic evaluation of 8 obscuration methods | blur, pixelation, masks … | Hao et al., [arXiv:1905.05243](https://arxiv.org/abs/1905.05243) |

Full write-up: [docs/RESEARCH.md](docs/RESEARCH.md).

### What buram does instead

The covered region carries **zero information about the original pixels**:

| Mode | Reads face pixels? | Reversible? |
|---|---|---|
| `solid` (default) | no | **no** |
| `noise` (ChaCha20 CSPRNG, fresh each frame) | no | **no** |
| `synthetic-blur` ("safe blur": random smooth noise tinted by the colour *around* the face) | no | **no** |
| `emoji` | no | **no** |
| `pixelate`, `blur` | yes | **yes — insecure**, need `--allow-insecure` / the explicit toggle |

Extra hardening, always on:

* **Generous cover area** (+50 % by default, ellipse): hair, ears and jaw identify people too.
* **Temporal safety in video**: detections are tracked, gaps interpolated, boxes held before/after (the #1 real-world leak is a face missed for a few frames).
* **Metadata stripped**: output is re-encoded from raw pixels — no EXIF/GPS/embedded thumbnail (a JPEG's EXIF thumbnail often still shows the uncensored face), no container tags, no creation time.
* **CSPRNG from the OS** (`getrandom` / `crypto.getRandomValues`), never seeded from image data.
* Secure modes are covered by a test: identical output for completely different faces under the same seed.

## Honest limits

* The default detector is **multi-scale YuNet** (a ~230 KB CNN, embedded in both the CLI and the wasm — no download); PICO (`--detector pico`, "Fast" in the web app) is a much weaker fallback. Even so, no detector is perfect: heads turned away, tiny, motion-blurred or **rotated/lying-down faces (more than ~45° tilt)** can be missed — still images are not scanned in rotated copies. **Always review the output.** The web app has an *Edit faces* tool (click a box to remove, drag to move, corner dot to resize, drag empty space to add, Ctrl+Z); the CLI has `--list`, `--export-tracks` / `--tracks` (edit face tracks as JSON and re-render) and `--min-score` / `--pad`.
* A censored person can still be recognised by clothes, voice, body, context. buram covers faces, not identity.
* Audio is copied untouched.

## CLI

Needs `ffmpeg`/`ffprobe` on `PATH` for video.

```sh
cargo install --path crates/buram-cli      # installs `buram`

buram photo.jpg                              # -> photo.buram.jpg, solid black ellipses
buram photo.jpg -m synthetic-blur -o out.png
buram clip.mp4 -m noise --pad 0.6            # -> clip.buram.mp4, audio kept, metadata stripped
buram clip.mp4 --list                        # print per-frame boxes as JSON lines, write nothing
buram photo.jpg -m blur --allow-insecure     # reversible! prints a warning
```

| Option | Meaning |
|---|---|
| `-m, --mode` | `solid` (default), `noise`, `synthetic-blur`, `emoji`, `pixelate`*, `blur`* (*insecure) |
| `--color RRGGBB` | fill for `solid` |
| `--shape` | `ellipse` (default) or `rect` |
| `--pad F` | extra size around each face, default `0.5` |
| `--strength F` | 0..1: safe-blur coarseness, pixelate block, blur radius |
| `--min-score F` | detector threshold, default `8` (lower = more faces, safer) |
| `--min-face PX` | smallest face to look for, default `24` |
| `--stride N`, `--hold N` | video: detect every N frames (default 2); frames held around a face (default 12) |
| `--encoder`, `--crf` | video encoder (default `libx264`, or `libvpx-vp9` + Opus audio for `.webm`; crf 20) |
| `-j N` | detection threads |
| `-y`, `-q` | overwrite, quiet |

Video is processed as **two streaming ffmpeg pipes** (scan → tracker plan, then decode → censor → encode), so RAM does not depend on length. The default `accurate` detector runs YuNet at three scales (the 1920-px scale in 256-row bands to bound scratch memory) on up to 4 threads (the largest scale runs on every other detection, `--hi-every 2`): on the 886×1920, 60 s HEVC test clip `buram` peaks at ~120 MB RSS and takes ≈3 min 10 s on a 12-core desktop (`--hi-every 1` is ≈20 % slower and ~1.5 % higher recall). `--detector pico` needs ~15 MB and is ~5× faster but misses most non-frontal faces.

## Web app

`web/` — Vite + TypeScript. Detection and censoring are the Rust code compiled to WebAssembly with SIMD (**≈510 KB gzip** including the YuNet model); video detection runs on a pool of up to 3 detector workers (2 on ≤4 GB devices), running in a Web Worker. Video uses [Mediabunny](https://mediabunny.dev) on WebCodecs, one frame at a time with back-pressure, and streams the result into a disk-backed OPFS file, so memory is independent of video length.

* Drag-drop / choose / paste a photo or video.
* Photos: before/after slider, *Edit faces*, instant re-censor when you change options.
* Videos: step chips, animated bar, frames done/total, fps, ETA, **Cancel**, preview player, download.
* Speed (measured, Playwright Chromium 1208 on a 12-core Windows desktop, software H.264 decode, default *Balanced*): the face search runs at ≈3.3 video-frames/s on 886×1920 footage, so a 60 s / 1792-frame clip takes roughly 9 minutes; *Fast* ≈2× quicker, *Thorough* ≈2× slower. The page shows an estimate before you start and learns your device's real speed after the first run. Peak browser memory for that run was ≈820 MB in total (3 detector workers; renderer + GPU + workers) — over the ≤300 MB design goal, tracked in the issues.
* After a video finishes, the page lists moments where a face area ended mid-clip (“worth a closer look”) and the review step draws the planned covers live on the video.
* Needs a browser with WebCodecs (Chrome/Edge; recent Safari/Firefox for the codecs they support).

```sh
cd web
npm install
npm run dev        # builds wasm (cargo + wasm-bindgen + wasm-opt) then starts Vite
npm run build      # -> web/dist
```

Requires Rust with the `wasm32-unknown-unknown` target, `wasm-bindgen-cli 0.2.130` (matching the pinned crate) and Node 20+. `wasm-opt` comes from the `binaryen` npm package.

Deploy (Cloudflare Workers *static assets* only — no Worker code, nothing touches user files):

```sh
cd web && npm run build && cd ../deploy && npx wrangler deploy
```

## Layout

```
crates/buram-core   detection (embedded PICO), tracker, censor modes — no I/O, wasm-safe
crates/buram-cli    `buram` binary (images + ffmpeg-piped video)
crates/buram-wasm   wasm-bindgen API: Engine, VideoTracker, FramePlan
web/                static site
deploy/             wrangler config (buram.yggdrasil.id)
docs/               RESEARCH.md, PLAN.md
```

## Develop

```sh
cargo fmt --check && cargo clippy --all-targets -- -D warnings && cargo test
cargo build -p buram-wasm --target wasm32-unknown-unknown --profile wasm
cd web && npm run build && node scripts/wasm-smoke.mjs
```

## Credits & license

MIT. The face cascade `crates/buram-core/models/face.detector.bin` is from
[nenadmarkus/pico](https://github.com/nenadmarkus/pico) as packaged by
[rostyq/pico-detect](https://github.com/rostyq/pico-detect) (MIT) — see [NOTICE.md](NOTICE.md).
PICO: N. Markuš, M. Frljak, I. S. Pandžić, J. Ahlberg, R. Forchheimer,
*Object Detection with Pixel Intensity Comparisons Organized in Decision Trees*, [arXiv:1305.4537](https://arxiv.org/abs/1305.4537).
