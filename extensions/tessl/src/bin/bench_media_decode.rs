//! Time `tessl::media`: native image, audio and video decoding for EmbeddingGemma
//! 2 on the CPU (ImageIO, AudioToolbox, AVFoundation). No device, no checkpoint.
//!
//! ```text
//! ~/.venvs/ml-2026-10/bin/python bench/make_media_bench_inputs.py     # once
//! cargo run --release --bin bench_media_decode
//! BENCH_MEDIA_DIR=/path/to/files BENCH_ITERS=20 cargo run --release --bin bench_media_decode
//! ```
//!
//! `BENCH_MEDIA_DIR` (default `target/media_bench`) holds the files that
//! `bench/make_media_bench_inputs.py` writes. Every file in it is timed by
//! extension: images (`png`, `jpg`, `tiff`) with `decode_image_file`; audio
//! (`wav`, `flac`, `m4a`, `mp3`) with `decode_audio_file` to 16 kHz mono; video
//! (`mp4`) as `video_open` (`VideoSource::open`: the first pass, which reads the
//! compressed samples to count frames and read their times), then twice under
//! each colour path (`:exact`, the default: VideoToolbox planes converted by
//! libswscale's arithmetic in Rust on as many threads as the frame warrants;
//! `:exact1`, the same on one thread; `:bgra`: AVFoundation's own conversion) as
//! `video_sampled_N` (decoding the N frames the processor's 1 fps sampling
//! picks, N being 9 for a 10 s clip) and `video_first_K` (decoding the first K
//! = 30 frames, so the row divides into a cost per frame), each from a freshly
//! opened source. A run in which a path ran the other's conversion is refused.
//! `bench/make_video_bench_inputs.py` writes the clips for these rows
//! (`BENCH_MEDIA_DIR=target/media_bench_video`), plotted by
//! `plot_results video-color`. With `BENCH_YUV=1` the converter alone is timed too,
//! on random 720p and 1080p planes of four layouts, single-threaded and threaded
//! (`yuv:LAYOUT_WxH:single|threads`, one frame each; the threaded output is
//! checked equal to the single-threaded one first); `video-color` does not draw those.
//!
//! `BENCH_ITERS` (default 10) and `BENCH_WARMUP` (default 2) are per workload.
//! Prints a table, then one JSON array on the last stdout line: `{workload,
//! ms_min, ms_median, iters, units, unit}` where `units` is how many of `unit`
//! (`megapixel`, `audio_s`, `frame`) the call produces. The numbers are
//! minimum-of-N wall times on whatever else the machine is doing; they are
//! indicative, not a paired comparison.

#[cfg(not(target_os = "macos"))]
fn main() {}

#[cfg(target_os = "macos")]
use std::hint::black_box;
#[cfg(target_os = "macos")]
use std::path::{Path, PathBuf};
#[cfg(target_os = "macos")]
use std::time::Instant;

#[cfg(target_os = "macos")]
use tessl::embedgemma2_pre::PreConfig;
#[cfg(target_os = "macos")]
use tessl::media::audio::{decode_audio_file, AudioOptions};
#[cfg(target_os = "macos")]
use tessl::media::image::{decode_image_file, ImageOptions};
#[cfg(target_os = "macos")]
use tessl::media::video::{ColorPath, Conversion, VideoOptions, VideoSource};
#[cfg(target_os = "macos")]
use tessl::media::yuv::{to_rgb24, Chroma, Layout, Matrix, Params, Picture, Range, Sample, Threads};

#[cfg(target_os = "macos")]
struct Row {
    workload: String,
    ms_min: f64,
    ms_median: f64,
    iters: usize,
    units: f64,
    unit: &'static str,
}

#[cfg(target_os = "macos")]
fn env_count(name: &str, default: usize, min: usize) -> Result<usize, String> {
    match std::env::var(name) {
        Err(std::env::VarError::NotPresent) => Ok(default),
        Err(e) => Err(format!("{name}: {e}")),
        Ok(v) => {
            let n: usize = v.trim().parse().map_err(|_| format!("{name}={v:?}: not a count"))?;
            if n < min {
                return Err(format!("{name}={n}: at least {min} expected"));
            }
            Ok(n)
        }
    }
}

#[cfg(target_os = "macos")]
fn time(warmup: usize, iters: usize, mut f: impl FnMut() -> Result<(), String>) -> Result<(f64, f64), String> {
    for _ in 0..warmup {
        f()?;
    }
    let mut ms = Vec::with_capacity(iters);
    for _ in 0..iters {
        let t = Instant::now();
        f()?;
        ms.push(t.elapsed().as_secs_f64() * 1e3);
    }
    ms.sort_by(f64::total_cmp);
    Ok((ms[0], ms[ms.len() / 2]))
}

/// How many leading frames the `video_first_N` rows decode.
#[cfg(target_os = "macos")]
const FIRST_FRAMES: usize = 30;

/// A timing is only a timing of the path it names: refuse a run in which the
/// exact path ran AVFoundation's conversion or the other way round (the exact path
/// refuses streams it cannot convert exactly, so this guards the `bgra` rows).
#[cfg(target_os = "macos")]
fn check_path(got: &Conversion, exact: bool) -> Result<(), String> {
    match (got, exact) {
        (Conversion::Swscale { .. }, true) | (Conversion::AvFoundation, false) => Ok(()),
        _ => Err(format!("the {} path ran {got:?}", if exact { "exact" } else { "bgra" })),
    }
}

/// The converter alone (no decode) on random planes of one layout and size: the
/// single-threaded converter and the threaded one, rows `yuv:LAYOUT_WxH:single` and
/// `yuv:LAYOUT_WxH:threads`, one frame each. The two must give the same bytes.
#[cfg(target_os = "macos")]
fn convert_rows(warmup: usize, iters: usize, rows: &mut Vec<Row>) -> Result<(), String> {
    let mut state = 0x9E37_79B9_7F4A_7C15u64;
    let mut next = move |max: u32| {
        state ^= state << 13;
        state ^= state >> 7;
        state ^= state << 17;
        (state >> 33) as u32 % max
    };
    for (w, h) in [(1280usize, 720usize), (1920, 1080)] {
        for (label, chroma, depth) in [
            ("420_8bit", Chroma::C420, 8u8),
            ("420_10bit", Chroma::C420, 10),
            ("422_10bit", Chroma::C422, 10),
            ("444_8bit", Chroma::C444, 8),
        ] {
            let (cw, ch) = match chroma {
                Chroma::C420 => (w / 2, h / 2),
                Chroma::C422 => (w / 2, h),
                Chroma::C444 => (w, h),
            };
            let (luma, pairs) = (w * h, 2 * cw * ch);
            let max = 1u32 << depth;
            let name = format!("yuv:{label}_{w}x{h}");
            if depth == 8 {
                let y: Vec<u8> = (0..luma).map(|_| next(max) as u8).collect();
                let uv: Vec<u8> = (0..pairs).map(|_| next(max) as u8).collect();
                time_converter(&name, (w, h, chroma, depth), (&y, &uv), (warmup, iters), rows)?;
            } else {
                let y: Vec<u16> = (0..luma).map(|_| next(max) as u16).collect();
                let uv: Vec<u16> = (0..pairs).map(|_| next(max) as u16).collect();
                time_converter(&name, (w, h, chroma, depth), (&y, &uv), (warmup, iters), rows)?;
            }
        }
    }
    Ok(())
}

/// One picture under both thread settings: the rows `NAME:single` and `NAME:threads`.
#[cfg(target_os = "macos")]
fn time_converter<T: Sample>(
    name: &str,
    (w, h, chroma, depth): (usize, usize, Chroma, u8),
    (y, uv): (&[T], &[T]),
    (warmup, iters): (usize, usize),
    rows: &mut Vec<Row>,
) -> Result<(), String> {
    let picture = Picture {
        width: w,
        height: h,
        layout: Layout { chroma, depth },
        y,
        y_stride: w,
        uv,
        uv_stride: if chroma == Chroma::C444 { 2 * w } else { w },
    };
    let run = |threads| {
        to_rgb24(
            &picture,
            &Params {
                threads,
                ..Params::new(Matrix::Bt709, Range::Limited)
            },
        )
    };
    let reference = run(Threads::Single).map_err(|e| e.to_string())?;
    if run(Threads::Auto).map_err(|e| e.to_string())? != reference {
        return Err(format!("{name}: the threaded converter changed a byte"));
    }
    for (path, threads) in [("single", Threads::Single), ("threads", Threads::Auto)] {
        let (min, med) = time(warmup, iters, || {
            black_box(run(threads).map_err(|e| e.to_string())?);
            Ok(())
        })?;
        rows.push(Row {
            workload: format!("{name}:{path}"),
            ms_min: min,
            ms_median: med,
            iters,
            units: 1.0,
            unit: "frame",
        });
    }
    Ok(())
}

#[cfg(target_os = "macos")]
fn run() -> Result<(), String> {
    let iters = env_count("BENCH_ITERS", 10, 1)?;
    let warmup = env_count("BENCH_WARMUP", 2, 0)?;
    let dir = std::env::var("BENCH_MEDIA_DIR")
        .map(PathBuf::from)
        .unwrap_or_else(|_| Path::new(env!("CARGO_MANIFEST_DIR")).join("target/media_bench"));
    let mut files: Vec<PathBuf> = std::fs::read_dir(&dir)
        .map_err(|e| format!("{}: {e} (run bench/make_media_bench_inputs.py)", dir.display()))?
        .filter_map(Result::ok)
        .map(|e| e.path())
        .filter(|p| p.is_file())
        .collect();
    files.sort();
    if files.is_empty() {
        return Err(format!(
            "{}: no files (run bench/make_media_bench_inputs.py)",
            dir.display()
        ));
    }
    let cfg = PreConfig::from_file(
        &Path::new(env!("CARGO_MANIFEST_DIR")).join("tests/fixtures/embedgemma2/eg2p_processor_config.json"),
    )?;
    let mut rows = Vec::new();
    for path in &files {
        let name = path.file_name().and_then(|n| n.to_str()).unwrap_or("?").to_string();
        let ext = path
            .extension()
            .and_then(|e| e.to_str())
            .unwrap_or("")
            .to_ascii_lowercase();
        match ext.as_str() {
            "png" | "jpg" | "tiff" => {
                let d = decode_image_file(path, &ImageOptions::default()).map_err(|e| format!("{name}: {e}"))?;
                let mp = (d.width * d.height) as f64 / 1e6;
                let (min, med) = time(warmup, iters, || {
                    black_box(decode_image_file(path, &ImageOptions::default()).map_err(|e| e.to_string())?);
                    Ok(())
                })?;
                rows.push(Row {
                    workload: name,
                    ms_min: min,
                    ms_median: med,
                    iters,
                    units: mp,
                    unit: "megapixel",
                });
            }
            "wav" | "flac" | "m4a" | "mp3" => {
                let d = decode_audio_file(path, &AudioOptions::default()).map_err(|e| format!("{name}: {e}"))?;
                let secs = d.samples.len() as f64 / f64::from(d.sample_rate);
                let (min, med) = time(warmup, iters, || {
                    black_box(decode_audio_file(path, &AudioOptions::default()).map_err(|e| e.to_string())?);
                    Ok(())
                })?;
                rows.push(Row {
                    workload: name,
                    ms_min: min,
                    ms_median: med,
                    iters,
                    units: secs,
                    unit: "audio_s",
                });
            }
            "mp4" => {
                let opts = VideoOptions::default();
                let src = VideoSource::open(path, &opts).map_err(|e| format!("{name}: {e}"))?;
                let total = src.info().total_frames;
                let (min, med) = time(warmup, iters, || {
                    black_box(VideoSource::open(path, &opts).map_err(|e| e.to_string())?);
                    Ok(())
                })?;
                rows.push(Row {
                    workload: format!("{name}:video_open"),
                    ms_min: min,
                    ms_median: med,
                    iters,
                    units: total as f64,
                    unit: "frame",
                });
                // The same two calls under each colour path: `exact` is the
                // default (VideoToolbox planes, libswscale's arithmetic in Rust),
                // `bgra` AVFoundation's own conversion. `sampled` decodes the
                // frames the processor's sampling picks; `first` the first
                // FIRST_FRAMES, so the rows divide into a cost per frame.
                let first: Vec<usize> = (0..total.min(FIRST_FRAMES)).collect();
                for (label, color, threads, conversion_is_exact) in [
                    ("exact1", ColorPath::default(), Threads::Single, true),
                    ("exact", ColorPath::default(), Threads::Auto, true),
                    ("bgra", ColorPath::AvFoundation, Threads::Auto, false),
                ] {
                    let opts = VideoOptions { color, threads, ..opts };
                    let mut sampled = 0usize;
                    let (min, med) = time(warmup, iters, || {
                        let v = VideoSource::open(path, &opts).map_err(|e| e.to_string())?;
                        let d = v.decode_sampled(&cfg.video).map_err(|e| e.to_string())?;
                        check_path(&d.conversion, conversion_is_exact)?;
                        sampled = d.frames.len();
                        black_box(d);
                        Ok(())
                    })?;
                    rows.push(Row {
                        workload: format!("{name}:video_sampled_{sampled}:{label}"),
                        ms_min: min,
                        ms_median: med,
                        iters,
                        units: sampled as f64,
                        unit: "frame",
                    });
                    let (min, med) = time(warmup, iters, || {
                        let v = VideoSource::open(path, &opts).map_err(|e| e.to_string())?;
                        let d = v.decode_frames(&first).map_err(|e| e.to_string())?;
                        check_path(&d.conversion, conversion_is_exact)?;
                        black_box(d);
                        Ok(())
                    })?;
                    rows.push(Row {
                        workload: format!("{name}:video_first_{}:{label}", first.len()),
                        ms_min: min,
                        ms_median: med,
                        iters,
                        units: first.len() as f64,
                        unit: "frame",
                    });
                }
            }
            _ => eprintln!("skipping {name}: not a media extension this bench knows"),
        }
    }
    if std::env::var_os("BENCH_YUV").is_some() {
        convert_rows(warmup, iters, &mut rows)?;
    }
    println!(
        "{:44} {:>10} {:>10} {:>8} {:>12}",
        "workload", "ms min", "ms median", "units", "ms/unit(min)"
    );
    for r in &rows {
        println!(
            "{:44} {:>10.3} {:>10.3} {:>8.2} {:>12.3}  {}",
            r.workload,
            r.ms_min,
            r.ms_median,
            r.units,
            r.ms_min / r.units,
            r.unit
        );
    }
    let json: Vec<String> = rows
        .iter()
        .map(|r| {
            format!(
                "{{\"workload\":\"{}\",\"ms_min\":{:.4},\"ms_median\":{:.4},\"iters\":{},\"units\":{:.4},\"unit\":\"{}\"}}",
                r.workload, r.ms_min, r.ms_median, r.iters, r.units, r.unit
            )
        })
        .collect();
    println!("[{}]", json.join(","));
    Ok(())
}

#[cfg(target_os = "macos")]
fn main() {
    if let Err(e) = run() {
        eprintln!("bench_media_decode: {e}");
        std::process::exit(1);
    }
}
