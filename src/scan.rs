use crate::{Dtype, Fingerprint, Manifest, VERSION, header, invalid};
use sha2::{Digest, Sha256};
use std::io::{self, Read};

// A multiple of every supported element width. Each read starts on an element
// boundary even if the underlying reader returns short fragments.
const CHUNK: usize = 256 * 1024;

/// Results from one pass over a file. The file digest identifies the exact
/// artifact for downstream storage. The manifest ignores physical layout.
#[derive(Debug)]
pub struct Scan {
    pub file_sha256: String,
    pub payload_bytes: u64,
    pub manifest: Manifest,
}

struct HashReader<R> {
    reader: R,
    hash: Sha256,
}

impl<R: Read> Read for HashReader<R> {
    fn read(&mut self, buf: &mut [u8]) -> io::Result<usize> {
        let n = self.reader.read(buf)?;
        self.hash.update(&buf[..n]);
        Ok(n)
    }
}

/// Read one complete SafeTensors file, starting at byte zero. The header and
/// payload limit are checked before reading any weight bytes. Requires EOF.
/// The caller must ensure the input remains immutable throughout the scan.
pub fn scan(reader: impl Read, file_len: u64, max_bytes: u64) -> io::Result<Scan> {
    let mut input = HashReader {
        reader,
        hash: Sha256::new(),
    };
    let header = header::read(&mut input, file_len)?;
    if header.payload_bytes > max_bytes {
        return Err(invalid(format!(
            "tensor payload is {} bytes, exceeding the {max_bytes} byte budget",
            header.payload_bytes
        )));
    }

    // The parser stores metadata in a sorted map. Key order and whitespace
    // therefore have no effect on the metadata comparison.
    let mut metadata = Sha256::new();
    serde_json::to_writer(&mut metadata, &header.metadata)?;
    let mut tensors = Vec::with_capacity(header.tensors.len());
    let mut buf = vec![0; CHUNK];
    for tensor in header.tensors {
        let mut hash = Sha256::new();
        let mut offset = 0;
        while offset < tensor.bytes {
            let len = (tensor.bytes - offset).min(CHUNK as u64) as usize;
            let bytes = &mut buf[..len];
            input.read_exact(bytes)?;
            if let Some(i) = first_nonfinite(tensor.dtype, bytes) {
                let index = offset / tensor.dtype.width() as u64 + i as u64;
                return Err(invalid(format!(
                    "non-finite {:?} in {:?} at element {index}",
                    tensor.dtype, tensor.name
                )));
            }
            hash.update(bytes);
            offset += len as u64;
        }
        tensors.push(Fingerprint {
            name: tensor.name,
            dtype: tensor.dtype,
            shape: tensor.shape,
            sha256: format!("{:x}", hash.finalize()),
        });
    }
    if input.read(&mut [0])? != 0 {
        return Err(invalid("file contains bytes beyond the declared length"));
    }
    tensors.sort_unstable_by(|a, b| a.name.cmp(&b.name));
    Ok(Scan {
        file_sha256: format!("{:x}", input.hash.finalize()),
        payload_bytes: header.payload_bytes,
        manifest: Manifest {
            version: VERSION,
            metadata_sha256: format!("{:x}", metadata.finalize()),
            tensors,
        },
    })
}

// An all-ones exponent indicates NaN or infinity, independent of sign.
// Inspect the encoded words directly, without widening half-precision weights.
fn first_nonfinite(dtype: Dtype, bytes: &[u8]) -> Option<usize> {
    match dtype {
        Dtype::F16 | Dtype::BF16 => {
            let mask = if dtype == Dtype::F16 { 0x7c00 } else { 0x7f80 };
            bytes
                .as_chunks::<2>()
                .0
                .iter()
                .position(|&b| u16::from_le_bytes(b) & mask == mask)
        }
        Dtype::F32 => bytes
            .as_chunks::<4>()
            .0
            .iter()
            .position(|&b| !f32::from_le_bytes(b).is_finite()),
        Dtype::F64 => bytes
            .as_chunks::<8>()
            .0
            .iter()
            .position(|&b| !f64::from_le_bytes(b).is_finite()),
        _ => None,
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::io::Cursor;

    fn file(header: &str, data: &[u8]) -> Vec<u8> {
        let mut bytes = (header.len() as u64).to_le_bytes().to_vec();
        bytes.extend_from_slice(header.as_bytes());
        bytes.extend_from_slice(data);
        bytes
    }

    #[test]
    fn budget_rejects_before_reading_payload() {
        let bytes = file(
            r#"{"x":{"dtype":"U8","shape":[3],"data_offsets":[0,3]}}"#,
            b"abc",
        );
        let mut src = Cursor::new(&bytes);
        let err = scan(&mut src, bytes.len() as u64, 2).unwrap_err();
        assert!(err.to_string().contains("budget"));
        assert_eq!(src.position() as usize, bytes.len() - 3);
    }

    #[test]
    fn digests_cover_different_byte_ranges_and_unexpected_eof_fails() {
        let bytes = file(
            r#"{"x":{"dtype":"U8","shape":[3],"data_offsets":[0,3]}}"#,
            b"abc",
        );
        let n = bytes.len() as u64;
        let result = scan(bytes.as_slice(), n, 3).unwrap();
        assert_eq!(result.file_sha256, format!("{:x}", Sha256::digest(&bytes)));
        assert_eq!(
            result.manifest.tensors[0].sha256,
            format!("{:x}", Sha256::digest(b"abc"))
        );
        assert!(scan(&bytes[..bytes.len() - 1], n, 3).is_err());
        assert!(scan(bytes.as_slice().chain(&b"x"[..]), n, 3).is_err());
    }

    #[test]
    fn half_precision_exponents_are_distinct() {
        for (dtype, infinity) in [(Dtype::F16, 0x7c00_u16), (Dtype::BF16, 0x7f80)] {
            for sign in [0, 0x8000] {
                for bits in [0, 1, infinity - 1] {
                    assert_eq!(first_nonfinite(dtype, &(bits | sign).to_le_bytes()), None);
                }
                for bits in [infinity, infinity + 1, 0x7fff] {
                    assert_eq!(
                        first_nonfinite(dtype, &(bits | sign).to_le_bytes()),
                        Some(0)
                    );
                }
            }
        }
        assert_eq!(
            first_nonfinite(Dtype::F64, &f64::NEG_INFINITY.to_le_bytes()),
            Some(0)
        );
        assert_eq!(first_nonfinite(Dtype::U64, &[255; 8]), None);
    }

    #[test]
    fn nonfinite_index_crosses_buffer_boundary() {
        let len = CHUNK + 4;
        let header = format!(
            r#"{{"x":{{"dtype":"F32","shape":[{}],"data_offsets":[0,{len}]}}}}"#,
            len / 4
        );
        let mut data = vec![0; len];
        data[CHUNK..].copy_from_slice(&f32::NAN.to_le_bytes());
        let bytes = file(&header, &data);
        let err = scan(bytes.as_slice(), bytes.len() as u64, u64::MAX).unwrap_err();
        assert!(err.to_string().ends_with(&format!("element {}", CHUNK / 4)));
    }
}
