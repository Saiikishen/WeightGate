//! Pin a trusted SafeTensors checkpoint, then audit fine-tunes by exact tensor name.
//!
//! [scan()] streams the file once. [Manifest::review] compares logical contents,
//! independent of tensor order, JSON formatting and physical offsets. Use
//! [signed] to authenticate both the baseline and the allowed changes.

mod header;
mod scan;
pub mod signed;

use serde::{Deserialize, Serialize};
use std::collections::BTreeSet;
use std::io::{self, Read, Write};

pub use scan::{Scan, scan};

const VERSION: u32 = 1;
const MAX_LOCK_BYTES: u64 = 64 * 1024 * 1024;

fn invalid(message: impl Into<String>) -> io::Error {
    io::Error::new(io::ErrorKind::InvalidData, message.into())
}

fn valid_hash(s: &str) -> bool {
    s.len() == 64
        && s.bytes()
            .all(|b| b.is_ascii_digit() || (b'a'..=b'f').contains(&b))
}

fn read_lock_bytes(reader: impl Read) -> io::Result<Vec<u8>> {
    let mut bytes = Vec::new();
    reader.take(MAX_LOCK_BYTES + 1).read_to_end(&mut bytes)?;
    if bytes.len() as u64 > MAX_LOCK_BYTES {
        return Err(invalid("lock exceeds 64 MiB"));
    }
    Ok(bytes)
}

#[derive(Clone, Copy, Debug, Deserialize, Serialize, PartialEq, Eq)]
#[serde(rename_all = "UPPERCASE")]
enum Dtype {
    Bool,
    U8,
    I8,
    U16,
    I16,
    U32,
    I32,
    U64,
    I64,
    F16,
    BF16,
    F32,
    F64,
}

impl Dtype {
    fn width(self) -> usize {
        match self {
            Self::Bool | Self::I8 | Self::U8 => 1,
            Self::I16 | Self::U16 | Self::F16 | Self::BF16 => 2,
            Self::I32 | Self::U32 | Self::F32 => 4,
            Self::I64 | Self::U64 | Self::F64 => 8,
        }
    }
}

#[derive(Debug, Deserialize, Serialize)]
#[serde(deny_unknown_fields)]
struct Fingerprint {
    name: String,
    dtype: Dtype,
    shape: Vec<u64>,
    sha256: String,
}

/// A portable policy baseline. One entry per tensor, sorted by exact name.
#[derive(Debug, Serialize)]
pub struct Manifest {
    version: u32,
    metadata_sha256: String,
    tensors: Vec<Fingerprint>,
}

/// One change in the candidate, relative to the trusted baseline.
#[derive(Debug, Serialize, PartialEq, Eq)]
#[serde(rename_all = "snake_case")]
pub enum ChangeKind {
    Added,
    Removed,
    SchemaChanged,
    FrozenChanged,
    Allowed,
}

#[derive(Debug, Serialize)]
pub struct Change<'a> {
    pub name: &'a str,
    pub kind: ChangeKind,
}

/// Only explicitly allowed value changes can pass review.
#[derive(Debug, Serialize)]
pub struct Review<'a> {
    pub metadata_changed: bool,
    pub changes: Vec<Change<'a>>,
}

impl Review<'_> {
    pub fn passed(&self) -> bool {
        !self.metadata_changed && self.changes.iter().all(|c| c.kind == ChangeKind::Allowed)
    }
}

impl Manifest {
    pub fn tensor_count(&self) -> usize {
        self.tensors.len()
    }

    /// Write a deterministic JSON lock with stable ordering for code review.
    pub fn write(&self, mut writer: impl Write) -> io::Result<()> {
        let format = serde_json::ser::PrettyFormatter::with_indent(b" ");
        self.serialize(&mut serde_json::Serializer::with_formatter(
            &mut writer,
            format,
        ))?;
        writer.write_all(b"\n")
    }

    /// Read a trusted lock, rejecting unknown versions, duplicate or unsorted
    /// names and malformed digests. This does not authenticate its origin.
    pub fn read(reader: impl Read) -> io::Result<Self> {
        Self::from_bytes(&read_lock_bytes(reader)?)
    }

    fn from_bytes(bytes: &[u8]) -> io::Result<Self> {
        #[derive(Deserialize)]
        #[serde(deny_unknown_fields)]
        struct Lock {
            version: u32,
            metadata_sha256: String,
            tensors: Vec<Fingerprint>,
        }

        let lock: Lock = serde_json::from_slice(bytes).map_err(|e| {
            invalid(format!(
                "invalid lock at line {}, column {}",
                e.line(),
                e.column()
            ))
        })?;
        if lock.version != VERSION {
            return Err(invalid("unsupported lock version"));
        }
        if lock.tensors.is_empty()
            || !lock
                .tensors
                .windows(2)
                .all(|pair| pair[0].name < pair[1].name)
            || !valid_hash(&lock.metadata_sha256)
            || !lock.tensors.iter().all(|t| valid_hash(&t.sha256))
        {
            return Err(invalid(
                "expected sorted, unique tensors and lowercase SHA-256 digests",
            ));
        }
        Ok(Self {
            version: lock.version,
            metadata_sha256: lock.metadata_sha256,
            tensors: lock.tensors,
        })
    }

    /// A typo in a mutable tensor name is a policy configuration error.
    pub fn validate_allowlist(&self, allow: &BTreeSet<String>) -> io::Result<()> {
        for name in allow {
            if self.tensors.binary_search_by(|t| t.name.cmp(name)).is_err() {
                return Err(io::Error::new(
                    io::ErrorKind::InvalidInput,
                    format!("unknown tensor in allowlist: {name:?}"),
                ));
            }
        }
        Ok(())
    }

    /// Merge the two sorted inventories. An exception authorizes only changes
    /// to the data bytes, never to metadata, names, dimensions or element types.
    pub fn review<'a>(
        &'a self,
        candidate: &'a Self,
        allow: &BTreeSet<String>,
    ) -> io::Result<Review<'a>> {
        use std::cmp::Ordering;
        self.validate_allowlist(allow)?;
        let mut changes = Vec::new();
        let mut base = self.tensors.as_slice();
        let mut new = candidate.tensors.as_slice();
        while let ([a, left @ ..], [b, right @ ..]) = (base, new) {
            let (name, kind) = match a.name.cmp(&b.name) {
                Ordering::Less => {
                    base = left;
                    (&a.name, ChangeKind::Removed)
                }
                Ordering::Greater => {
                    new = right;
                    (&b.name, ChangeKind::Added)
                }
                Ordering::Equal => {
                    base = left;
                    new = right;
                    let kind = if a.shape != b.shape || a.dtype != b.dtype {
                        ChangeKind::SchemaChanged
                    } else if a.sha256 == b.sha256 {
                        continue;
                    } else if allow.contains(&a.name) {
                        ChangeKind::Allowed
                    } else {
                        ChangeKind::FrozenChanged
                    };
                    (&a.name, kind)
                }
            };
            changes.push(Change { name, kind });
        }
        changes.extend(base.iter().map(|t| Change {
            name: &t.name,
            kind: ChangeKind::Removed,
        }));
        changes.extend(new.iter().map(|t| Change {
            name: &t.name,
            kind: ChangeKind::Added,
        }));
        Ok(Review {
            metadata_changed: self.metadata_sha256 != candidate.metadata_sha256,
            changes,
        })
    }
}
