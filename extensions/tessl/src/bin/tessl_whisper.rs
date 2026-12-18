//! Native Metal 4 GPU Whisper CLI for audio/video transcription, word-level
//! timestamps, and HyperFrames / SRT / VTT / JSON caption export.
//!
//! ```text
//! tessl_whisper --model <hf-dir> --audio <file>
//!     [--precision f32|bf16|f16|i8]
//!     [--language <lang>]
//!     [--task transcribe|translate]
//!     [--word-timestamps]
//!     [--format json|srt|vtt|hyperframes-json|hyperframes-html]
//!     [--caption-skin <path>]
//!     [--width 1920] [--height 1080]
//!     [-o <output>]
//! ```

#[cfg(not(target_os = "macos"))]
fn main() {}

#[cfg(target_os = "macos")]
use std::io::Write;
#[cfg(target_os = "macos")]
use std::path::PathBuf;
#[cfg(target_os = "macos")]
use std::time::Instant;

#[cfg(target_os = "macos")]
use tessl::whisper::{TranscribeOptions, WhisperModel, WhisperPrecision, WhisperTask};
#[cfg(target_os = "macos")]
use tessl::whisper_align::{
    format_hyperframes_json, format_srt, format_srt_from_groups, format_vtt, format_vtt_from_groups,
    format_whisper_json, group_words_for_captions, render_hyperframes_html, CaptionGroupOptions,
};
#[cfg(target_os = "macos")]
use tessl::GpuRuntime;

#[cfg(target_os = "macos")]
const USAGE: &str = "\
usage: tessl_whisper --model <hf-dir> --audio <file> [options]

Required:
  --model <dir>              HuggingFace Whisper snapshot directory (config.json, model.safetensors, tokenizer.json)
  --audio <file>             Input audio or video file (WAV, MP3, M4A, MP4, MOV)

Options:
  --precision <mode>         f32 | bf16 | f16 | i8 (default: f16)
  --language <code>          Language code (e.g. en, es, fr; default: auto-detect)
  --task <task>              transcribe | translate (default: transcribe)
  --word-timestamps          Extract GPU cross-attention + DTW word-level timestamps
  --format <fmt>             json | srt | vtt | hyperframes-json | hyperframes-html (default: json)
  --caption-skin <path>      HyperFrames HTML template path (required for --format hyperframes-html)
  --width <px>               Canvas width for hyperframes-html (default: 1920)
  --height <px>              Canvas height for hyperframes-html (default: 1080)
  -o, --output <path>        Write output to file (default: stdout)
  -h, --help                 Show this help message";

#[cfg(target_os = "macos")]
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum OutputFormat {
    Json,
    Srt,
    Vtt,
    HyperframesJson,
    HyperframesHtml,
}

#[cfg(target_os = "macos")]
impl OutputFormat {
    fn parse(s: &str) -> Result<Self, String> {
        match s.trim().to_ascii_lowercase().as_str() {
            "json" => Ok(Self::Json),
            "srt" => Ok(Self::Srt),
            "vtt" => Ok(Self::Vtt),
            "hyperframes-json" => Ok(Self::HyperframesJson),
            "hyperframes-html" => Ok(Self::HyperframesHtml),
            other => Err(format!(
                "unknown --format {other:?}; expected json, srt, vtt, hyperframes-json, or hyperframes-html"
            )),
        }
    }
}

#[cfg(target_os = "macos")]
struct CliArgs {
    model: PathBuf,
    audio: PathBuf,
    precision: WhisperPrecision,
    language: Option<String>,
    task: WhisperTask,
    word_timestamps: bool,
    format: OutputFormat,
    caption_skin: Option<PathBuf>,
    width: u32,
    height: u32,
    output: Option<PathBuf>,
}

#[cfg(target_os = "macos")]
enum ParseOutcome {
    Help,
    Run(CliArgs),
}

#[cfg(target_os = "macos")]
fn parse_positive_u32(flag: &str, raw: &str) -> Result<u32, String> {
    let v: u32 = raw
        .parse()
        .map_err(|_| format!("{flag}: expected a positive integer, got {raw:?}"))?;
    if v == 0 {
        return Err(format!("{flag}: must be >= 1"));
    }
    Ok(v)
}

#[cfg(target_os = "macos")]
fn parse_args(args: &[String]) -> Result<ParseOutcome, String> {
    let mut model: Option<String> = None;
    let mut audio: Option<String> = None;
    let mut precision = WhisperPrecision::F16;
    let mut language: Option<String> = None;
    let mut task = WhisperTask::Transcribe;
    let mut word_timestamps = false;
    let mut format = OutputFormat::Json;
    let mut caption_skin: Option<String> = None;
    let mut width = 1920u32;
    let mut height = 1080u32;
    let mut output: Option<String> = None;

    let mut it = args.iter();
    while let Some(arg) = it.next() {
        let mut next_val = |flag: &str| -> Result<String, String> {
            it.next()
                .cloned()
                .ok_or_else(|| format!("{flag} requires a value\n\n{USAGE}"))
        };
        let once = |slot: &Option<String>, flag: &str| -> Result<(), String> {
            if slot.is_some() {
                Err(format!("{flag} specified more than once"))
            } else {
                Ok(())
            }
        };
        match arg.as_str() {
            "-h" | "--help" => return Ok(ParseOutcome::Help),
            "--model" => {
                once(&model, arg)?;
                model = Some(next_val(arg)?);
            }
            "--audio" => {
                once(&audio, arg)?;
                audio = Some(next_val(arg)?);
            }
            "--precision" => {
                precision = WhisperPrecision::parse(&next_val(arg)?)?;
            }
            "--language" => {
                once(&language, arg)?;
                language = Some(next_val(arg)?);
            }
            "--task" => {
                let raw = next_val(arg)?;
                task = match raw.trim().to_ascii_lowercase().as_str() {
                    "transcribe" => WhisperTask::Transcribe,
                    "translate" => WhisperTask::Translate,
                    other => return Err(format!("--task: expected transcribe or translate, got {other:?}")),
                };
            }
            "--word-timestamps" => word_timestamps = true,
            "--format" => {
                format = OutputFormat::parse(&next_val(arg)?)?;
            }
            "--caption-skin" => {
                once(&caption_skin, arg)?;
                caption_skin = Some(next_val(arg)?);
            }
            "--width" => {
                width = parse_positive_u32(arg, &next_val(arg)?)?;
            }
            "--height" => {
                height = parse_positive_u32(arg, &next_val(arg)?)?;
            }
            "-o" | "--output" => {
                once(&output, arg)?;
                output = Some(next_val(arg)?);
            }
            other => return Err(format!("unknown argument {other:?}\n\n{USAGE}")),
        }
    }

    let model = PathBuf::from(model.ok_or_else(|| format!("--model is required\n\n{USAGE}"))?);
    let audio = PathBuf::from(audio.ok_or_else(|| format!("--audio is required\n\n{USAGE}"))?);
    if matches!(format, OutputFormat::HyperframesJson | OutputFormat::HyperframesHtml) {
        // HyperFrames captions require word-level timestamps.
        word_timestamps = true;
    }
    if format == OutputFormat::HyperframesHtml && caption_skin.is_none() {
        return Err("--caption-skin <path> is required when --format hyperframes-html is used".into());
    }

    Ok(ParseOutcome::Run(CliArgs {
        model,
        audio,
        precision,
        language,
        task,
        word_timestamps,
        format,
        caption_skin: caption_skin.map(PathBuf::from),
        width,
        height,
        output: output.map(PathBuf::from),
    }))
}

#[cfg(target_os = "macos")]
fn run(args: &CliArgs) -> Result<(), String> {
    let rt = GpuRuntime::new_inference()?;
    let load_t0 = Instant::now();
    let model = WhisperModel::load(&rt, &args.model, args.precision)?;
    let load_ms = load_t0.elapsed().as_secs_f64() * 1e3;

    let opts = TranscribeOptions {
        language: args.language.clone(),
        task: args.task,
        word_timestamps: args.word_timestamps,
        ..TranscribeOptions::default()
    };
    let result = model.transcribe_file(&args.audio, &opts)?;

    let rendered = match args.format {
        OutputFormat::Json => format_whisper_json(result.language.as_deref(), result.duration, &result.segments),
        OutputFormat::Srt => {
            if args.word_timestamps {
                let groups = group_words_for_captions(&result.all_words(), &CaptionGroupOptions::default());
                if !groups.is_empty() {
                    format_srt_from_groups(&groups)
                } else {
                    format_srt(&result.segments)
                }
            } else {
                format_srt(&result.segments)
            }
        }
        OutputFormat::Vtt => {
            if args.word_timestamps {
                let groups = group_words_for_captions(&result.all_words(), &CaptionGroupOptions::default());
                if !groups.is_empty() {
                    format_vtt_from_groups(&groups)
                } else {
                    format_vtt(&result.segments)
                }
            } else {
                format_vtt(&result.segments)
            }
        }
        OutputFormat::HyperframesJson => {
            let groups = group_words_for_captions(&result.all_words(), &CaptionGroupOptions::default());
            format_hyperframes_json(&groups, result.duration)
        }
        OutputFormat::HyperframesHtml => {
            let skin_path = args
                .caption_skin
                .as_ref()
                .ok_or("--caption-skin is required for hyperframes-html")?;
            let template = std::fs::read_to_string(skin_path)
                .map_err(|e| format!("reading caption skin {}: {e}", skin_path.display()))?;
            let groups = group_words_for_captions(&result.all_words(), &CaptionGroupOptions::default());
            render_hyperframes_html(&template, &groups, result.duration, args.width, args.height)?
        }
    };

    let t = result.timing;
    let rtfx = if t.total_ms > 0.0 {
        (result.duration * 1e3) / t.total_ms
    } else {
        0.0
    };
    eprintln!(
        "tessl_whisper: device={} precision={} weights={:.1} MiB load={:.1}ms audio={:.2}s \
         chunks={} tokens={} mel={:.1}ms enc={:.1}ms dec={:.1}ms align={:.1}ms total={:.1}ms ({:.1}x realtime)",
        rt.device_name(),
        args.precision.as_str(),
        model.weight_bytes() as f64 / (1024.0 * 1024.0),
        load_ms,
        result.duration,
        t.chunks,
        t.tokens_generated,
        t.mel_ms,
        t.encode_ms,
        t.decode_ms,
        t.align_ms,
        t.total_ms,
        rtfx,
    );

    match &args.output {
        Some(path) => std::fs::write(path, rendered).map_err(|e| format!("{}: {e}", path.display())),
        None => std::io::stdout()
            .write_all(rendered.as_bytes())
            .map_err(|e| format!("stdout: {e}")),
    }
}

#[cfg(target_os = "macos")]
fn main() {
    let argv: Vec<String> = std::env::args().skip(1).collect();
    match parse_args(&argv) {
        Ok(ParseOutcome::Help) => {
            println!("{USAGE}");
        }
        Ok(ParseOutcome::Run(args)) => {
            if let Err(e) = run(&args) {
                eprintln!("tessl_whisper: {e}");
                std::process::exit(1);
            }
        }
        Err(e) => {
            eprintln!("tessl_whisper: {e}");
            std::process::exit(2);
        }
    }
}
