//! Video pipeline: two streaming passes through ffmpeg rawvideo pipes.
//!
//! Pass 1 (scan):   ffmpeg decode → small gray frames → detector (parallel batches) → tracker
//! Pass 2 (censor): ffmpeg decode → RGBA frame → censor → ffmpeg encode (audio copied)
//!
//! Only boxes are kept between passes, so RSS does not grow with video length, and
//! the tracker gets full hindsight (interpolation + hold-before) for free.

use crate::det::Det;
use crate::{Args, Setup};
use anyhow::{bail, Context, Result};
use buram_core::{Plan, PlanTrack, SceneCutDetector, Tracker, TrackerConfig};
use indicatif::{ProgressBar, ProgressStyle};
use std::io::{Read, Write};
use std::path::{Path, PathBuf};
use std::process::{Child, ChildStdout, Command, Stdio};

struct Info {
    w: u32,
    h: u32,
    fps: String,
    fps_f: f64,
    frames: u64,
}

fn ffmpeg() -> Command {
    let mut c = Command::new("ffmpeg");
    c.args(["-hide_banner", "-loglevel", "error", "-nostdin"]);
    c
}

fn probe(input: &Path) -> Result<Info> {
    let out = Command::new("ffprobe")
        .args([
            "-v",
            "error",
            "-select_streams",
            "v:0",
            "-show_entries",
            "stream=width,height,avg_frame_rate,r_frame_rate,nb_frames,duration:stream_side_data=rotation:stream_tags=rotate",
            "-of",
            "default=nw=1",
        ])
        .arg(input)
        .output()
        .context("failed to run ffprobe (is ffmpeg installed and on PATH?)")?;
    if !out.status.success() {
        bail!(
            "ffprobe failed: {}",
            String::from_utf8_lossy(&out.stderr).trim()
        );
    }
    let text = String::from_utf8_lossy(&out.stdout);
    let get = |k: &str| -> Option<String> {
        text.lines()
            .find_map(|l| l.strip_prefix(&format!("{k}=")))
            .map(|v| v.trim().to_string())
            .filter(|v| v != "N/A")
    };
    let mut w: u32 = get("width")
        .and_then(|v| v.parse().ok())
        .context("no width")?;
    let mut h: u32 = get("height")
        .and_then(|v| v.parse().ok())
        .context("no height")?;
    let rot = get("rotation")
        .or_else(|| get("TAG:rotate"))
        .and_then(|v| v.parse::<f64>().ok())
        .unwrap_or(0.0);
    if (rot.abs() as i64 / 90) % 2 == 1 {
        std::mem::swap(&mut w, &mut h); // ffmpeg autorotates when decoding
    }
    let parse_rate = |s: &str| -> Option<f64> {
        let (n, d) = s.split_once('/')?;
        let (n, d): (f64, f64) = (n.parse().ok()?, d.parse().ok()?);
        (d > 0.0 && n > 0.0).then_some(n / d)
    };
    let fps = get("avg_frame_rate")
        .filter(|r| parse_rate(r).is_some())
        .or_else(|| get("r_frame_rate").filter(|r| parse_rate(r).is_some()))
        .unwrap_or_else(|| "30/1".into());
    let fps_f = parse_rate(&fps).unwrap_or(30.0);
    let frames = get("nb_frames")
        .and_then(|v| v.parse().ok())
        .or_else(|| {
            get("duration")
                .and_then(|d| d.parse::<f64>().ok())
                .map(|d| (d * fps_f).round() as u64)
        })
        .unwrap_or(0);
    Ok(Info {
        w,
        h,
        fps,
        fps_f,
        frames,
    })
}

/// Fill `buf` completely; `Ok(false)` on clean EOF at a frame boundary.
fn read_frame(r: &mut ChildStdout, buf: &mut [u8]) -> Result<bool> {
    let mut n = 0;
    while n < buf.len() {
        let k = r.read(&mut buf[n..])?;
        if k == 0 {
            if n == 0 {
                return Ok(false);
            }
            bail!("truncated frame from ffmpeg ({n}/{} bytes)", buf.len());
        }
        n += k;
    }
    Ok(true)
}

fn bar(len: u64, label: &str, quiet: bool) -> ProgressBar {
    if quiet {
        return ProgressBar::hidden();
    }
    let pb = ProgressBar::new(len);
    pb.set_style(
        ProgressStyle::with_template(
            "{prefix:>7} [{bar:36.cyan/blue}] {pos}/{len} frames  {percent}%  {per_sec}  ETA {eta}",
        )
        .unwrap()
        .progress_chars("█▓░"),
    );
    pb.set_prefix(label.to_string());
    pb
}

fn spawn_scan_decoder(input: &Path, dw: u32, dh: u32, pix: &str) -> Result<Child> {
    ffmpeg()
        .arg("-i")
        .arg(input)
        .args(["-an", "-sn", "-dn", "-fps_mode", "passthrough", "-vf"])
        .arg(format!("scale={dw}:{dh}:flags=area,format={pix}"))
        .args(["-f", "rawvideo", "-"])
        .stdout(Stdio::piped())
        .spawn()
        .context("failed to start ffmpeg")
}

fn scan(args: &Args, setup: &Setup, info: &Info) -> Result<(usize, Vec<PlanTrack>)> {
    let probe_det = setup.detect.build()?;
    let (dw, dh) = probe_det.detect_size(info.w, info.h);
    let (pix, bpp) = probe_det.scan_format();
    let fsize = (dw * dh) as usize * bpp;
    let threads = args.threads();
    let stride = args.stride(setup.detect.kind) as u64;
    // accurate mode: the costliest scale runs on every `hi_every`-th detection only
    let hi_every = args.hi_every(setup.detect.kind) as u64;

    let mut child = spawn_scan_decoder(args.input(), dw, dh, pix)?;
    let mut stdout = child.stdout.take().unwrap();
    let mut detectors: Vec<Det> = (0..threads)
        .map(|_| setup.detect.build())
        .collect::<Result<_>>()?;
    let mut tracker = Tracker::new(tracker_config(args, setup, info, stride as u32));
    let mut cuts = SceneCutDetector::default();
    // Batch buffers are reused for the whole video.
    let batch_len = threads * 2;
    let mut bufs: Vec<Vec<u8>> = (0..batch_len).map(|_| vec![0u8; fsize]).collect();
    let mut skip = vec![0u8; fsize]; // frames between detection strides are decoded and dropped
    let pb = bar(info.frames, "scan", args.quiet());
    let mut idx: u64 = 0;
    let mut eof = false;
    while !eof {
        // fill a batch: `kinds[i]` = (kept for detection, starts a new scene)
        let mut kinds: Vec<(bool, bool)> = Vec::new();
        let mut fulls: Vec<bool> = Vec::new();
        let mut kept = 0usize;
        while kept < batch_len {
            let detect_this = idx % stride == 0;
            let buf = if detect_this {
                &mut bufs[kept]
            } else {
                &mut skip
            };
            if !read_frame(&mut stdout, buf)? {
                eof = true;
                break;
            }
            let cut = if bpp == 1 {
                cuts.push_gray(buf, dw, dh)
            } else {
                cuts.push_rgba(buf, dw, dh)
            };
            if detect_this {
                kept += 1;
                fulls.push(idx % (stride * hi_every) == 0);
            }
            kinds.push((detect_this, cut));
            idx += 1;
        }
        let slots: Vec<usize> = (0..kept).collect();
        // detect in parallel
        let mut results: Vec<Vec<buram_core::FaceBox>> = vec![Vec::new(); slots.len()];
        {
            let per = slots.len().div_ceil(threads).max(1);
            let bufs_ref = &bufs;
            let (sw, sh) = (info.w, info.h);
            std::thread::scope(|s| {
                for (((res_chunk, slot_chunk), full_chunk), det) in results
                    .chunks_mut(per)
                    .zip(slots.chunks(per))
                    .zip(fulls.chunks(per))
                    .zip(detectors.iter_mut())
                {
                    s.spawn(move || {
                        for ((r, &slot), &full) in
                            res_chunk.iter_mut().zip(slot_chunk).zip(full_chunk)
                        {
                            *r = det.detect_scaled(&bufs_ref[slot], (dw, dh), (sw, sh), full);
                        }
                    });
                }
            });
        }
        // push to the tracker in order; skipped frames get an empty detection list
        let mut ri = 0;
        for &(detected, cut) in &kinds {
            if cut {
                tracker.mark_cut();
            }
            if detected {
                tracker.push(&results[ri]);
                ri += 1;
            } else {
                tracker.push(&[]);
            }
            pb.inc(1);
        }
    }
    pb.finish_and_clear();
    drop(stdout);
    let st = child.wait()?;
    if !st.success() {
        bail!("ffmpeg (scan pass) failed: {st}");
    }
    let n = tracker.frames() as usize;
    Ok((n, tracker.finish_tracks()))
}

fn tracker_config(args: &Args, setup: &Setup, info: &Info, stride: u32) -> TrackerConfig {
    if setup.detect.kind == crate::det::Kind::Accurate {
        let mut c = TrackerConfig::accurate(info.fps_f as f32, stride, info.w.min(info.h));
        if let Some(h) = args.hold() {
            c.hold_before = h;
            c.hold_after = h;
        }
        return c;
    }
    let hold = args.hold().unwrap_or(12);
    TrackerConfig {
        hold_before: hold,
        hold_after: hold,
        max_gap: (info.fps_f * 1.5).ceil() as u32 + stride,
        ..Default::default()
    }
}

fn partial_path(out: &Path) -> PathBuf {
    let stem = out.file_stem().and_then(|s| s.to_str()).unwrap_or("out");
    let ext = out.extension().and_then(|s| s.to_str()).unwrap_or("mp4");
    out.with_file_name(format!("{stem}.partial.{ext}"))
}

pub fn run(args: &Args, setup: &Setup, out: &Path) -> Result<()> {
    let info = probe(args.input())?;
    if !args.quiet() {
        eprintln!(
            "{}x{} @ {:.2} fps, ~{} frames",
            info.w, info.h, info.fps_f, info.frames
        );
    }
    let (n, tracks) = match args.tracks() {
        Some(p) => {
            let (t, n) = crate::tracks_io::read(p, info.w, info.h)?;
            if !args.quiet() {
                eprintln!("using {} tracks from {}", t.len(), p.display());
            }
            (n as usize, t)
        }
        None => scan(args, setup, &info)?,
    };
    if let Some(p) = args.export_tracks() {
        crate::tracks_io::write(p, info.w, info.h, info.fps_f, n, &tracks)?;
        if !args.quiet() {
            eprintln!("{} tracks written to {}", tracks.len(), p.display());
        }
    }
    let plan = Plan::from_tracks(n, &tracks);
    if args.list() {
        for i in 0..plan.frames() {
            for b in plan.frame(i) {
                println!(
                    "{{\"frame\":{i},\"x\":{:.0},\"y\":{:.0},\"w\":{:.0},\"h\":{:.0}}}",
                    b.x, b.y, b.w, b.h
                );
            }
        }
        return Ok(());
    }

    let tmp = partial_path(out);
    let result = censor_pass(args, setup, &info, &plan, &tmp);
    match result {
        Ok(()) => {
            if out.exists() {
                std::fs::remove_file(out)?;
            }
            std::fs::rename(&tmp, out)?;
            if !args.quiet() {
                eprintln!(
                    "{} frames, {} censor boxes ({}) → {}",
                    plan.frames(),
                    plan.total_boxes(),
                    setup.censor.mode.name(),
                    out.display()
                );
            }
            Ok(())
        }
        Err(e) => {
            let _ = std::fs::remove_file(&tmp);
            Err(e)
        }
    }
}

fn censor_pass(args: &Args, setup: &Setup, info: &Info, plan: &Plan, tmp: &Path) -> Result<()> {
    let (w, h) = (info.w, info.h);
    let mut dec = ffmpeg()
        .arg("-i")
        .arg(args.input())
        .args(["-an", "-sn", "-dn", "-fps_mode", "passthrough"])
        .args(["-pix_fmt", "rgba", "-f", "rawvideo", "-"])
        .stdout(Stdio::piped())
        .spawn()
        .context("failed to start ffmpeg decoder")?;
    let mut dec_out = dec.stdout.take().unwrap();

    let ext = tmp
        .extension()
        .and_then(|e| e.to_str())
        .unwrap_or("mp4")
        .to_ascii_lowercase();
    let mut enc_cmd = ffmpeg();
    enc_cmd
        .args(["-y", "-f", "rawvideo", "-pix_fmt", "rgba", "-s"])
        .arg(format!("{w}x{h}"))
        .arg("-r")
        .arg(&info.fps)
        .args(["-i", "-"])
        .arg("-i")
        .arg(args.input())
        // video from the raw pipe, audio (if any) copied bit-exact from the original
        .args(["-map", "0:v:0", "-map", "1:a?"])
        // WebM only holds Opus/Vorbis audio; everything else keeps the original audio bit-exact
        .args(["-c:a", if ext == "webm" { "libopus" } else { "copy" }])
        // strip metadata: global, per-stream, chapters; drop data/subtitle streams (GPS telemetry...)
        .args([
            "-map_metadata",
            "-1",
            "-map_metadata:s:v",
            "-1",
            "-map_metadata:s:a",
            "-1",
            "-map_chapters",
            "-1",
            "-sn",
            "-dn",
            "-fflags",
            "+bitexact",
            "-flags:v",
            "+bitexact",
            "-flags:a",
            "+bitexact",
        ])
        .args(["-vf", "crop=trunc(iw/2)*2:trunc(ih/2)*2,format=yuv420p"])
        .args(["-c:v", args.encoder(&ext), "-crf"])
        .arg(args.crf().to_string());
    if args.encoder(&ext) == "libvpx-vp9" {
        enc_cmd.args(["-b:v", "0", "-row-mt", "1"]); // constant-quality VP9
    }
    if ext == "mp4" || ext == "mov" || ext == "m4v" {
        enc_cmd.args(["-movflags", "+faststart"]);
    }
    let mut enc = enc_cmd
        .arg(tmp)
        .stdin(Stdio::piped())
        .spawn()
        .context("failed to start ffmpeg encoder")?;
    let mut enc_in = enc.stdin.take().unwrap();

    let mut censor = setup.censor();
    let mut frame = vec![0u8; (w as usize) * (h as usize) * 4];
    let pb = bar(plan.frames() as u64, "censor", args.quiet());
    let mut i = 0usize;
    let last = plan.frames().saturating_sub(1);
    while read_frame(&mut dec_out, &mut frame)? {
        // Never leave a frame uncovered if the two passes disagree on frame count.
        let boxes = plan.frame(i.min(last));
        censor.censor(&mut frame, w, h, boxes, &setup.censor)?;
        enc_in
            .write_all(&frame)
            .context("ffmpeg encoder closed its input (see its error above)")?;
        i += 1;
        pb.inc(1);
    }
    pb.finish_and_clear();
    drop(enc_in);
    drop(dec_out);
    if !dec.wait()?.success() {
        bail!("ffmpeg decoder failed");
    }
    if !enc.wait()?.success() {
        bail!("ffmpeg encoder failed");
    }
    if i != plan.frames() {
        eprintln!(
            "warning: scan pass saw {} frames but censor pass {}; trailing frames reused the last boxes",
            plan.frames(),
            i
        );
    }
    Ok(())
}
