# face-buram — Research (Agent 1: Planner)

> *buram* (Indonesian) = blurry / masked.
> Goal: detect faces in photos & videos and censor them in a way that **cannot be reversed**.

## 1. How people reverse blur / pixelation / masks

| Attack | Defeats | Reference |
|---|---|---|
| **Recognition without reconstruction**: train a classifier on obfuscated faces; identity is recognised directly from the blurred/pixelated region | Mosaic (pixelation), Gaussian blur (YouTube-style), P3 | McPherson, Shokri, Shmatikov — *Defeating Image Obfuscation with Deep Learning*, arXiv:1609.00408 |
| **Diffusion deblurring + identity retrieval**: conditional diffusion model approximates the inverse of Gaussian blur; **95.9 % re-identification accuracy** even under heavy blur. Robust to unknown kernel size (MAE < 1) | Gaussian blur (any strength) | Zhai et al. — *Revelio: Restoring Gaussian Blurred Face Images for Deanonymization Attacks*, arXiv:2506.12344 |
| **Adaptive attack**: when defenders add JPEG compression or noise *after* blur, attacker fine-tunes on that pipeline; identity retrieval goes from 0 % back to **88.7 %** | "Blur + post-processing" defences | Same paper, §VI |
| **Video de-pixelation**: aligning many pixelated frames of the same moving face gives sub-pixel information → reconstruct a recognisable face | Pixelation in video | Shuvi et al. — *Neural Alignment for Face De-pixelization*, arXiv:2009.13856; Cavedon et al. — *Getting the face behind the squares*, WOOT 2011 |
| **Generative upsampling** (PULSE etc.) hallucinates a plausible face. Not the real identity, but people *believe* it is | Low-res / pixelated | arXiv:2003.03808 |
| **Brute-force matching**: render candidate content, pixelate it the same way, compare block averages (Depix, Unredacter) | Pixelation of text / small known sets | github.com/spipm/Depix, Bishop Fox Unredacter |
| **Systematic evaluation** of 8 obscuration methods (blur, pixelation, masks, k-same…) under identification, verification and reconstruction | — | Hao et al. — *Robustness Analysis of Face Obscuration*, arXiv:1905.05243 |

### Root cause
Blur and pixelation are **deterministic functions of the original pixels**. Every output pixel is a weighted
average of real face pixels, so information leaks. A learned model only needs to approximate the inverse
(or skip inversion and recognise directly). Adding noise or JPEG afterwards only raises the cost; adaptive attacks recover.

**Conclusion: any censor whose output depends on the original face pixels is reversible in principle.**

## 2. Design principle for face-buram: zero-information censoring

The output region must carry **no information about the original pixels**: mutual information = 0.

| Mode | Original pixels used? | Reversible? | Notes |
|---|---|---|---|
| `solid` (fill colour) | ❌ | **No** | Strongest. Default. |
| `noise` (CSPRNG random pixels) | ❌ | **No** | Looks "censored", fresh noise every frame |
| `synthetic-blur` ("safe blur") | ❌ | **No** | Looks like blur, but the blurred content is **random noise + the region's surrounding border colour**, not the face. Same aesthetics, zero leakage |
| `emoji` / sticker | ❌ | **No** | Fun option |
| `pixelate` (classic) | ✅ | Yes | Shown as **⚠ insecure** in UI/CLI, opt-in only (`--allow-insecure`) |
| `blur` (classic Gaussian) | ✅ | Yes (Revelio) | Same: **⚠ insecure**, opt-in only |

Extra hardening, all modes:
1. **Generous padding** (default +40 %) and **ellipse ≥ head size**. Hair, ears and jawline are identity cues too.
2. **Temporal safety in video**: boxes are tracked, gap-interpolated and held N frames before/after detections,
   so a face never "flashes" for one frame. Missed frames are the #1 real-world leak (seen in our own manual test).
3. **Metadata stripping**: output is re-encoded from raw pixels; no EXIF/GPS/original thumbnail is carried over
   (a JPEG's embedded EXIF thumbnail often still holds the *uncensored* face).
4. **No original-pixel-derived seeds**: noise uses a CSPRNG (`getrandom`), never a hash of the image.

## 3. Face detection: model-free first, RAM-light

| Detector | Type | Size | Accuracy | Choice |
|---|---|---|---|---|
| **PICO**: Markuš et al., *Object Detection with Pixel Intensity Comparisons Organized in Decision Trees*, arXiv:1305.4537 | Cascade of pixel-comparison trees | **~240 KB** cascade, can be **embedded in the binary** (no download) | Good frontal, weaker on profile/small | **Default.** No model download, ~0 extra RAM, pure Rust (`pico-detect` crate, MIT) |
| SeetaFace FuSt (`rustface`) | LAB cascade + SURF-MLP | ~1.2 MB | Better multi-view | Candidate secondary |
| YuNet (libfacedetection) | Tiny CNN, ONNX | ~230 KB | AP 0.83/0.82/0.71 (WIDER easy/med/hard) | **Optional "accurate" mode**: user downloads the model on demand (UI asks first) |

## 4. Client-side video pipeline (no server)
- Demux + decode + encode via **WebCodecs** (hardware-accelerated) with **Mediabunny** (pure TS, zero deps, streaming,
  tree-shakable). Frames are streamed one at a time with backpressure, so RAM stays O(1 frame), not O(video).
- Rust/WASM does detection + censoring on an `RGBA` buffer reused across frames (no per-frame allocs).
- Runs in a **Web Worker** so the UI stays responsive; progress is posted per frame.

## 5. Hosting
- `buram.yggdrasil.id` → Cloudflare **Workers static assets** (custom domain), account `yahyafalfatih@gmail.com`.
- R2 bucket `face-buram-assets` hosts optional downloadable models (YuNet ONNX) so the static bundle stays small.
- **No backend**: user files never leave the browser.
