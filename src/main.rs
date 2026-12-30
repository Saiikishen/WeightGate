use serde::Serialize;
use std::collections::BTreeSet;
use std::env;
use std::fs::File;
use std::io::{self, BufWriter, ErrorKind, Write};
use std::path::PathBuf;
use std::process::ExitCode;
use weightgate::signed::{self, Provenance};
use weightgate::{ChangeKind, Manifest, Review, Scan, scan};

const HELP: &str = "\
WeightGate checks which tensors changed during a fine-tune.

  weightgate sign BASE.safetensors NEW.signed.json --signing-key PRIVATE.pem --source NAME@REV [--allow NAME]...
  weightgate verify POLICY.signed.json MODEL.safetensors --public-key PUBLIC.pem --source NAME@REV [--expect-policy SHA256]
  weightgate pin BASE.safetensors NEW.lock.json
  weightgate check BASE.lock.json MODEL.safetensors [--allow NAME]...

All commands accept --max-bytes N (default 16 GiB of tensor data) and --json.
Sign a trusted base using a dedicated Ed25519 PKCS#8 PEM key. Verify with
an independently trusted public key and source. Use --expect-policy to
require a specific policy_sha256 from a trusted sign report.
Pin and check are unsigned. Existing locks and policies are never overwritten.
Repeat --allow for each exact name whose values may change. All others are frozen.

Exit codes: 0 pass, 1 rejected model or signed policy, 2 usage, key, lock or I/O error.";

enum Action {
    Pin,
    Check,
    Sign {
        key: PathBuf,
        source: String,
    },
    Verify {
        key: PathBuf,
        source: String,
        expected: Option<String>,
    },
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
    let command = args.next();
    let verb = match command.as_deref().and_then(|s| s.to_str()) {
        Some("-h" | "--help") => return Ok(None),
        Some(v @ ("pin" | "check" | "sign" | "verify")) => v,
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
    let (model, lock) = if matches!(verb, "pin" | "sign") {
        (first.into(), second.into())
    } else {
        (second.into(), first.into())
    };
    let mut key = None;
    let mut source = None;
    let mut expected = None;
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
            Some("--signing-key") if verb == "sign" && key.is_none() => {
                key = Some(key_path(args.next())?);
            }
            Some("--public-key") if verb == "verify" && key.is_none() => {
                key = Some(key_path(args.next())?);
            }
            Some("--source") if matches!(verb, "sign" | "verify") && source.is_none() => {
                let value = args
                    .next()
                    .and_then(|v| v.into_string().ok())
                    .filter(|s| !s.starts_with("--"))
                    .ok_or("missing --source value")?;
                signed::validate_source(&value).map_err(|e| e.to_string())?;
                source = Some(value);
            }
            Some("--expect-policy") if verb == "verify" && expected.is_none() => {
                let hash = args
                    .next()
                    .and_then(|v| v.into_string().ok())
                    .filter(|s| s.len() == 64 && s.bytes().all(|b| b.is_ascii_hexdigit()))
                    .ok_or("--expect-policy requires a SHA-256 hex digest")?;
                expected = Some(hash.to_ascii_lowercase());
            }
            Some("--allow") if matches!(verb, "check" | "sign") => {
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
    let action = match verb {
        "pin" => Action::Pin,
        "check" => Action::Check,
        "sign" => Action::Sign {
            key: key.ok_or("sign requires --signing-key")?,
            source: source.ok_or("sign requires --source")?,
        },
        "verify" => Action::Verify {
            key: key.ok_or("verify requires --public-key")?,
            source: source.ok_or("verify requires --source")?,
            expected,
        },
        _ => return Err(HELP.into()),
    };
    Ok(Some(Options {
        action,
        model,
        lock,
        allow,
        max_bytes: max_bytes.unwrap_or(16 << 30),
        json,
    }))
}

fn key_path(value: Option<std::ffi::OsString>) -> Result<PathBuf, String> {
    value
        .filter(|s| !s.is_empty() && !s.to_string_lossy().starts_with("--"))
        .map(PathBuf::from)
        .ok_or_else(|| "expected a PEM key path".into())
}

#[derive(Serialize)]
struct Report<'a> {
    status: &'static str,
    action: &'static str,
    file_sha256: &'a str,
    tensors: usize,
    payload_bytes: u64,
    #[serde(skip_serializing_if = "Option::is_none")]
    provenance: Option<Provenance>,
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
        if let Some(p) = &self.provenance {
            writeln!(out, "  Source       {}", p.source)?;
            writeln!(out, "  Baseline     {}", p.base_sha256)?;
            writeln!(out, "  Signer       {}", p.signer_sha256)?;
            writeln!(out, "  Policy       {}", p.policy_sha256)?;
        }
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

fn reject(json: bool, reason: &str) -> io::Result<ExitCode> {
    if json {
        let error = serde_json::json!({"status": "reject", "reason": reason});
        writeln!(io::stdout().lock(), "{error}")?;
    } else {
        writeln!(io::stdout().lock(), "REJECT  {reason}")?;
    }
    Ok(ExitCode::FAILURE)
}

fn run(opts: &Options) -> io::Result<ExitCode> {
    // Authenticate the policy before even opening an untrusted checkpoint.
    enum Plan<'a> {
        Pin,
        Sign {
            key: &'a std::path::Path,
            source: &'a str,
        },
        Check(Manifest),
        Verify(signed::VerifiedPolicy),
    }
    let plan = match &opts.action {
        Action::Verify {
            key,
            source,
            expected,
        } => {
            let verified = match signed::verify(File::open(&opts.lock)?, File::open(key)?, source) {
                Ok(policy) => policy,
                Err(e) if e.kind() == ErrorKind::InvalidData => {
                    return reject(opts.json, &e.to_string());
                }
                Err(e) => return Err(e),
            };
            if expected
                .as_ref()
                .is_some_and(|hash| hash != &verified.provenance().policy_sha256)
            {
                return reject(
                    opts.json,
                    "signed policy differs from expected policy digest",
                );
            }
            Plan::Verify(verified)
        }
        Action::Check => {
            let baseline = Manifest::read(File::open(&opts.lock)?)?;
            baseline.validate_allowlist(&opts.allow)?;
            Plan::Check(baseline)
        }
        Action::Pin => Plan::Pin,
        Action::Sign { key, source } => Plan::Sign { key, source },
    };
    let result = match load_model(opts) {
        Ok(s) => s,
        Err(e) if matches!(e.kind(), ErrorKind::InvalidData | ErrorKind::UnexpectedEof) => {
            return reject(opts.json, &e.to_string());
        }
        Err(e) => return Err(e),
    };
    let (action, review, provenance) = match &plan {
        Plan::Pin => {
            let mut out = BufWriter::new(File::create_new(&opts.lock)?);
            result.manifest.write(&mut out)?;
            out.flush()?;
            ("pin", None, None)
        }
        Plan::Sign { key, source } => {
            let policy = signed::sign(&result, source, &opts.allow, File::open(key)?)?;
            policy.write(File::create_new(&opts.lock)?)?;
            ("sign", None, Some(policy.provenance))
        }
        Plan::Verify(verified) => (
            "verify",
            Some(verified.review(&result.manifest)?),
            Some(verified.provenance().clone()),
        ),
        Plan::Check(lock) => (
            "check",
            Some(lock.review(&result.manifest, &opts.allow)?),
            None,
        ),
    };
    let passed = review.as_ref().is_none_or(Review::passed);
    Report {
        status: if passed { "pass" } else { "reject" },
        action,
        file_sha256: &result.file_sha256,
        tensors: result.manifest.tensor_count(),
        payload_bytes: result.payload_bytes,
        provenance,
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
