//! Run with `cargo run --example fixtures -- target/demo`.

use serde_json::json;
use std::env;
use std::fs::{self, File};
use std::io::{self, Write};
use std::path::PathBuf;

// Two bias-free linear layers with four inputs, three hidden units and two outputs.
const ENCODER: [f32; 12] = [
    1.0, 0.5, 0.0, -0.5, 0.25, 1.0, -0.25, 0.0, 0.0, -0.5, 1.0, 0.5,
];
const CLASSIFIER: [f32; 6] = [0.5, -0.25, 1.0, -0.5, 0.25, 0.0];

fn checkpoint(encoder: &[f32; 12], classifier: &[f32; 6], reverse: bool) -> io::Result<Vec<u8>> {
    let mut tensors = [
        ("encoder.weight", [3, 4], encoder.as_slice()),
        ("classifier.weight", [2, 3], classifier.as_slice()),
    ];
    if reverse {
        tensors.reverse();
    }

    // SafeTensors offsets are relative to the start of the binary payload.
    let mut header = json!({"__metadata__": {"format": "pt", "model": "tiny-classifier"}});
    let mut data = Vec::new();
    for (name, shape, values) in tensors {
        let start = data.len();
        for value in values {
            data.extend_from_slice(&value.to_le_bytes());
        }
        header[name] = json!({
            "dtype": "F32",
            "shape": shape,
            "data_offsets": [start, data.len()],
        });
    }

    // The little-endian length includes padding but excludes its own eight bytes.
    let mut header = serde_json::to_vec(&header)?;
    header.resize(header.len().next_multiple_of(8), b' ');
    let mut bytes = (header.len() as u64).to_le_bytes().to_vec();
    bytes.extend(header);
    bytes.extend(data);
    Ok(bytes)
}

fn main() -> io::Result<()> {
    let mut args = env::args_os().skip(1);
    let (Some(dir), None) = (args.next(), args.next()) else {
        return Err(io::Error::new(
            io::ErrorKind::InvalidInput,
            "usage: cargo run --example fixtures -- <directory>",
        ));
    };
    let dir = PathBuf::from(dir);
    let mut tuned = CLASSIFIER;
    tuned[0] = 0.75;
    let mut drift = ENCODER;
    drift[0] = f32::from_bits(drift[0].to_bits() ^ 1); // One low mantissa bit.
    let mut nonfinite = tuned;
    nonfinite[1] = f32::from_bits(0x7fc0_0000); // Fixed quiet NaN payload.

    // The tuned file stores the classifier first to exercise layout independence.
    let fixtures = [
        (
            "base.safetensors",
            checkpoint(&ENCODER, &CLASSIFIER, false)?,
        ),
        ("tuned.safetensors", checkpoint(&ENCODER, &tuned, true)?),
        ("drift.safetensors", checkpoint(&drift, &tuned, false)?),
        (
            "nonfinite.safetensors",
            checkpoint(&ENCODER, &nonfinite, false)?,
        ),
    ];
    fs::create_dir_all(&dir)?;
    // Check the entire set first, then create each file exclusively to avoid races.
    for (name, _) in &fixtures {
        let path = dir.join(name);
        if path.try_exists()? {
            return Err(io::Error::new(
                io::ErrorKind::AlreadyExists,
                format!("refusing to overwrite {}", path.display()),
            ));
        }
    }
    for (name, bytes) in fixtures {
        let path = dir.join(name);
        File::create_new(&path)?.write_all(&bytes)?;
        println!("{}", path.display());
    }
    Ok(())
}
