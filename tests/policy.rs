use std::collections::BTreeSet;
use std::io::{self, Read};
use weightgate::{ChangeKind, Manifest, Scan, scan};

fn model(header: &str, data: &[u8]) -> Scan {
    let mut bytes = (header.len() as u64).to_le_bytes().to_vec();
    bytes.extend_from_slice(header.as_bytes());
    bytes.extend_from_slice(data);
    scan(bytes.as_slice(), bytes.len() as u64, data.len() as u64).unwrap()
}

#[test]
fn repacking_preserves_policy_but_changes_artifact_identity() {
    let base = model(
        r#"{
        "__metadata__":{"format":"pt","task":"qa"},
        "a":{"dtype":"BF16","data_offsets":[0,2],"shape":[]},
        "b":{"dtype":"U8","data_offsets":[2,3],"shape":[1]}
    }"#,
        &[0, 63, 7],
    );
    let new = model(
        r#"{
        "b":{"shape":[1],"dtype":"U8","data_offsets":[0,1]},
        "a":{"dtype":"BF16","data_offsets":[1,3],"shape":[]},
        "__metadata__":{"task":"qa","format":"pt"}
    }  "#,
        &[7, 0, 63],
    );
    assert_ne!(base.file_sha256, new.file_sha256);
    let mut first = Vec::new();
    let mut second = Vec::new();
    base.manifest.write(&mut first).unwrap();
    new.manifest.write(&mut second).unwrap();
    assert_eq!(first, second);
    let lock = Manifest::read(first.as_slice()).unwrap();
    let review = lock.review(&new.manifest, &BTreeSet::new()).unwrap();
    assert!(review.passed() && review.changes.is_empty());
}

#[test]
fn metadata_is_frozen_even_if_every_tensor_can_change() {
    let base = model(
        r#"{"x":{"dtype":"I8","shape":[],"data_offsets":[0,1]}}"#,
        &[1],
    );
    let new = model(
        r#"{"x":{"dtype":"I8","shape":[],"data_offsets":[0,1]},"__metadata__":{"tag":"v2"}}"#,
        &[2],
    );
    let review = base
        .manifest
        .review(&new.manifest, &BTreeSet::from(["x".into()]))
        .unwrap();
    assert!(review.metadata_changed);
    assert_eq!(review.changes[0].kind, ChangeKind::Allowed);
    assert!(!review.passed());
}

#[test]
fn inventory_diff_accounts_for_both_ends_and_shared_names() {
    let base = model(
        r#"{
        "b":{"dtype":"U8","shape":[],"data_offsets":[0,1]},
        "c":{"dtype":"U8","shape":[],"data_offsets":[1,2]},
        "e":{"dtype":"U8","shape":[],"data_offsets":[2,3]}
    }"#,
        b"bce",
    );
    let new = model(
        r#"{
        "a":{"dtype":"U8","shape":[],"data_offsets":[0,1]},
        "c":{"dtype":"U8","shape":[],"data_offsets":[1,2]},
        "d":{"dtype":"U8","shape":[],"data_offsets":[2,3]}
    }"#,
        b"aXd",
    );
    let review = base
        .manifest
        .review(&new.manifest, &BTreeSet::new())
        .unwrap();
    use ChangeKind::{Added, FrozenChanged, Removed};
    let diff: Vec<_> = review
        .changes
        .into_iter()
        .map(|c| (c.name, c.kind))
        .collect();
    assert_eq!(
        diff,
        [
            ("a", Added),
            ("b", Removed),
            ("c", FrozenChanged),
            ("d", Added),
            ("e", Removed)
        ]
    );
}

#[test]
fn a_large_stream_uses_bounded_reads_and_a_single_pass() {
    struct Source<R> {
        input: R,
        largest_read: usize,
        bytes: u64,
    }
    impl<R: Read> Read for Source<R> {
        fn read(&mut self, buf: &mut [u8]) -> io::Result<usize> {
            self.largest_read = self.largest_read.max(buf.len());
            // Short reads need not align to floating-point boundaries.
            let cap = buf.len().min(4093);
            let n = self.input.read(&mut buf[..cap])?;
            self.bytes += n as u64;
            Ok(n)
        }
    }
    let h = br#"{"x":{"dtype":"F64","shape":[131073],"data_offsets":[0,1048584]}}"#;
    let payload = 1_048_584;
    let len = 8 + h.len() as u64 + payload;
    let prefix = (h.len() as u64).to_le_bytes();
    let input = prefix
        .as_slice()
        .chain(h.as_slice())
        .chain(io::repeat(0).take(payload));
    let mut source = Source {
        input,
        largest_read: 0,
        bytes: 0,
    };
    let result = scan(&mut source, len, payload).unwrap();
    assert_eq!(result.payload_bytes, payload);
    assert_eq!(source.bytes, len);
    assert!(source.largest_read <= 256 * 1024);
}
