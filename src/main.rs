use serde::Serialize;
use std::collections::BTreeSet;
use std::env;
use std::fs::File;
use std::io::{self, BufWriter, ErrorKind, Write};
use std::path::PathBuf;
use std::process::ExitCode;
use weightgate::{ChangeKind, Manifest, Review, Scan, scan};

const HELP: &str = "\
WeightGate checks which tensors changed during a fine-tune.

  weightgate pin BASE.safetensors NEW.lock.json [--max-bytes N] [--json]
  weightgate check BASE.lock.json MODEL.safetensors [--allow NAME]... [--max-bytes N] [--json]

Pin only a trusted base. Existing locks are never overwritten.
By default every tensor is frozen. Repeat --allow for each exact tensor name
whose values may change. Names, shapes, dtypes and metadata must still match.
The default tensor payload limit is 17179869184 bytes (16 GiB).

Exit codes: 0 pass, 1 rejected model, 2 usage, lock or I/O error.";

enum Action {
    Pin,
    Check,
}

struct Options {
    action: Action,
    model: PathBuf,
    lock: PathBuf,
    allow: BTreeSet<String>,
    max_bytes: u64,
    json: bool,
}

fn options() -> Result<Option<Options>, String> {
    let mut args = env::args_os().skip(1);
    let action = match args.next().as_deref().and_then(|s| s.to_str()) {
        Some("-h" | "--help") => return Ok(None),
        Some("pin") => Action::Pin,
        Some("check") => Action::Check,
        _ => return Err(HELP.into()),
    };
    let (Some(first), Some(second)) = (args.next(), args.next()) else {
        return Err(HELP.into());
    };
    if [&first, &second]
        .iter()
        .any(|s| s.to_string_lossy().starts_with("--"))
    {
        return Err("provide both file paths before options".into());
    }
    let (model, lock) = match action {
        Action::Pin => (first.into(), second.into()),
        Action::Check => (second.into(), first.into()),
    };
    let mut allow = BTreeSet::new();
    let mut max_bytes = None;
    let mut json = false;
    while let Some(arg) = args.next() {
        match arg.to_str() {
            Some("--json") if !json => json = true,
            Some("--max-bytes") if max_bytes.is_none() => {
                let value = args
                    .next()
                    .and_then(|v| v.into_string().ok())
                    .and_then(|s| s.parse::<u64>().ok())
                    .ok_or("--max-bytes requires an unsigned byte count")?;
                max_bytes = Some(value);
            }
            Some("--allow") if matches!(action, Action::Check) => {
                let name = args
                    .next()
                    .and_then(|v| v.into_string().ok())
                    .filter(|s| !s.starts_with("--"))
                    .ok_or("--allow requires an exact UTF-8 tensor name")?;
                allow.insert(name);
            }
            _ => return Err(format!("unexpected option {arg:?}. See weightgate --help")),
        }
    }
    Ok(Some(Options {
        action,
        model,
        lock,
        allow,
        max_bytes: max_bytes.unwrap_or(16 << 30),
        json,
    }))
}

#[derive(Serialize)]
struct Report<'a> {
    status: &'static str,
    action: &'static str,
    file_sha256: &'a str,
    tensors: usize,
    payload_bytes: u64,
    #[serde(skip_serializing_if = "Option::is_none")]
    review: Option<Review<'a>>,
}

impl Report<'_> {
    fn print(&self, json: bool) -> io::Result<()> {
        let mut out = io::stdout().lock();
        if json {
            serde_json::to_writer(&mut out, self)?;
            return writeln!(out);
        }
        writeln!(
            out,
            "{}  {}  {} tensors, {} payload bytes",
            self.status.to_uppercase(),
            self.action,
            self.tensors,
            self.payload_bytes
        )?;
        if let Some(review) = &self.review {
            if review.metadata_changed {
                writeln!(out, "  REJECT  file metadata changed")?;
            }
            for change in &review.changes {
                let label = match change.kind {
                    ChangeKind::Added => "REJECT  unexpected tensor",
                    ChangeKind::Removed => "REJECT  missing tensor",
                    ChangeKind::SchemaChanged => "REJECT  shape or dtype changed",
                    ChangeKind::FrozenChanged => "REJECT  frozen weights changed",
                    ChangeKind::Allowed => "ALLOW   values changed",
                };
                writeln!(out, "  {label}  {:?}", change.name)?;
            }
        }
        writeln!(out, "File SHA-256  {}", self.file_sha256)
    }
}

fn load_model(opts: &Options) -> io::Result<Scan> {
    let file = File::open(&opts.model)?;
    let info = file.metadata()?;
    if !info.is_file() {
        return Err(io::Error::new(
            ErrorKind::InvalidInput,
            "expected a regular model file",
        ));
    }
    scan(file, info.len(), opts.max_bytes)
}

fn run(opts: &Options) -> io::Result<ExitCode> {
    let baseline = match opts.action {
        Action::Pin => None,
        Action::Check => {
            let lock = Manifest::read(File::open(&opts.lock)?)?;
            lock.validate_allowlist(&opts.allow)?;
            Some(lock)
        }
    };
    let result = match load_model(opts) {
        Ok(s) => s,
        Err(e) if matches!(e.kind(), ErrorKind::InvalidData | ErrorKind::UnexpectedEof) => {
            if opts.json {
                let error = serde_json::json!({"status": "reject", "reason": e.to_string()});
                writeln!(io::stdout().lock(), "{error}")?;
            } else {
                writeln!(io::stdout().lock(), "REJECT  {e}")?;
            }
            return Ok(ExitCode::FAILURE);
        }
        Err(e) => return Err(e),
    };
    let (action, review) = if let Some(lock) = &baseline {
        ("check", Some(lock.review(&result.manifest, &opts.allow)?))
    } else {
        let mut out = BufWriter::new(File::create_new(&opts.lock)?);
        result.manifest.write(&mut out)?;
        out.flush()?;
        ("pin", None)
    };
    let passed = review.as_ref().is_none_or(Review::passed);
    Report {
        status: if passed { "pass" } else { "reject" },
        action,
        file_sha256: &result.file_sha256,
        tensors: result.manifest.tensor_count(),
        payload_bytes: result.payload_bytes,
        review,
    }
    .print(opts.json)?;
    Ok(if passed {
        ExitCode::SUCCESS
    } else {
        ExitCode::FAILURE
    })
}

fn main() -> ExitCode {
    let result = match options() {
        Ok(Some(opts)) => run(&opts).map_err(|e| e.to_string()),
        Ok(None) => {
            println!("{HELP}");
            return ExitCode::SUCCESS;
        }
        Err(e) => Err(e),
    };
    result.unwrap_or_else(|message| {
        eprintln!("weightgate: {message}");
        ExitCode::from(2)
    })
}
