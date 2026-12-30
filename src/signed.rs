//! Ed25519 approval of a baseline and the exact tensors permitted to change.
//!
//! [sign] consumes the result of a single trusted scan. [verify] requires an
//! independently supplied public key and source revision. A [VerifiedPolicy]
//! has no method for expanding its allowlist.

use crate::{MAX_LOCK_BYTES, Manifest, Review, Scan, invalid, read_lock_bytes, valid_hash};
use ed25519_dalek::pkcs8::{DecodePrivateKey, DecodePublicKey};
use ed25519_dalek::{Signature, Signer, SigningKey, VerifyingKey};
use serde::{Deserialize, Serialize};
use serde_json::value::RawValue;
use sha2::{Digest, Sha256};
use std::collections::BTreeSet;
use std::io::{self, Read, Write};
use zeroize::Zeroizing;

const DOMAIN: &[u8] = b"WeightGate signed policy v1\0";
const MAX_KEY_BYTES: usize = 4096;

#[derive(Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
struct Envelope<'a> {
    #[serde(borrow)]
    statement: &'a RawValue,
    signature: &'a str,
}

// Signing can borrow the existing manifest and allowlist. On the read path
// keep the embedded manifest as a slice until the source has been checked.
#[derive(Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
struct Statement<M, A> {
    version: u32,
    source: String,
    base_sha256: String,
    allow: A,
    manifest: M,
}

/// The signer asserts the source label. The digests identify the baseline
/// checkpoint, signing key and exact policy approved with that key.
#[derive(Debug, Clone, Serialize)]
pub struct Provenance {
    pub source: String,
    pub base_sha256: String,
    /// SHA-256 of the 32 raw bytes of the trusted Ed25519 verification key.
    pub signer_sha256: String,
    /// SHA-256 of the exact domain-prefixed message verified by Ed25519.
    pub policy_sha256: String,
}

/// A complete, bounded envelope ready for exclusive creation on disk.
pub struct SignedPolicy {
    bytes: Vec<u8>,
    pub provenance: Provenance,
}

impl SignedPolicy {
    pub fn write(&self, mut writer: impl Write) -> io::Result<()> {
        writer.write_all(&self.bytes)
    }
}

/// Only constructed after successful signature, source and policy validation.
pub struct VerifiedPolicy {
    manifest: Manifest,
    allow: BTreeSet<String>,
    provenance: Provenance,
}

impl VerifiedPolicy {
    pub fn provenance(&self) -> &Provenance {
        &self.provenance
    }

    pub fn allowed_names(&self) -> &BTreeSet<String> {
        &self.allow
    }

    pub fn review<'a>(&'a self, candidate: &'a Manifest) -> io::Result<Review<'a>> {
        self.manifest.review(candidate, &self.allow)
    }
}

fn input(message: &str) -> io::Error {
    io::Error::new(io::ErrorKind::InvalidInput, message)
}

/// Require a printable identifier and a revision separated by a single '@'.
/// WeightGate never resolves this label or contacts a model registry.
pub fn validate_source(source: &str) -> io::Result<()> {
    if source.len() > 512
        || !source.bytes().all(|b| b.is_ascii_graphic())
        || !source
            .split_once('@')
            .is_some_and(|(name, rev)| !name.is_empty() && !rev.is_empty() && !rev.contains('@'))
    {
        return Err(input(
            "expected a source like org/model@revision (up to 512 ASCII bytes)",
        ));
    }
    Ok(())
}

fn read_key(reader: impl Read) -> io::Result<Zeroizing<Vec<u8>>> {
    let limit = MAX_KEY_BYTES + 1;
    let mut buf = Zeroizing::new(Vec::with_capacity(limit));
    reader.take(limit as u64).read_to_end(&mut buf)?;
    if buf.len() > MAX_KEY_BYTES {
        return Err(input("PEM key exceeds 4 KiB"));
    }
    Ok(buf)
}

fn private_key(reader: impl Read) -> io::Result<SigningKey> {
    let pem = read_key(reader)?;
    std::str::from_utf8(&pem)
        .ok()
        .and_then(|s| SigningKey::from_pkcs8_pem(s).ok())
        .ok_or_else(|| input("expected an unencrypted Ed25519 PKCS#8 private key in PEM format"))
}

fn trusted_key(reader: impl Read) -> io::Result<VerifyingKey> {
    let pem = read_key(reader)?;
    std::str::from_utf8(&pem)
        .ok()
        .and_then(|s| VerifyingKey::from_public_key_pem(s).ok())
        .ok_or_else(|| input("expected an Ed25519 public key in PEM format"))
}

fn message(statement: &RawValue) -> Vec<u8> {
    [DOMAIN, statement.get().as_bytes()].concat()
}

fn provenance(source: &str, base: &str, key: &VerifyingKey, message: &[u8]) -> Provenance {
    Provenance {
        source: source.to_owned(),
        base_sha256: base.to_owned(),
        signer_sha256: format!("{:x}", Sha256::digest(key.as_bytes())),
        policy_sha256: format!("{:x}", Sha256::digest(message)),
    }
}

/// Approve a trusted scan with a dedicated Ed25519 PKCS#8 PEM key. Every
/// allowed name must already exist in the baseline. The key stays local.
pub fn sign(
    baseline: &Scan,
    source: &str,
    allow: &BTreeSet<String>,
    private_pem: impl Read,
) -> io::Result<SignedPolicy> {
    validate_source(source)?;
    baseline.manifest.validate_allowlist(allow)?;
    if !valid_hash(&baseline.file_sha256) {
        return Err(input("invalid baseline SHA-256"));
    }
    let statement = serde_json::value::to_raw_value(&Statement {
        version: 1,
        source: source.into(),
        base_sha256: baseline.file_sha256.clone(),
        allow,
        manifest: &baseline.manifest,
    })?;
    let message = message(&statement);
    let key = private_key(private_pem)?;
    let signature = key.sign(&message);
    let provenance = provenance(
        source,
        &baseline.file_sha256,
        &key.verifying_key(),
        &message,
    );
    let mut bytes = serde_json::to_vec(&Envelope {
        statement: &statement,
        signature: &format!("{signature:x}"),
    })?;
    bytes.push(b'\n');
    if bytes.len() as u64 > MAX_LOCK_BYTES {
        return Err(invalid("signed policy exceeds 64 MiB"));
    }
    Ok(SignedPolicy { bytes, provenance })
}

/// Authenticate a signed policy with a separately trusted Ed25519 SPKI PEM
/// public key. No fields from the statement are used until verification passes.
pub fn verify(
    reader: impl Read,
    public_pem: impl Read,
    expected_source: &str,
) -> io::Result<VerifiedPolicy> {
    validate_source(expected_source)?;
    let key = trusted_key(public_pem)?;
    let bytes = read_lock_bytes(reader)?;
    // serde structs can also deserialize from positional arrays. Only JSON
    // objects are part of this format. RawValue preserves the signed bytes.
    if bytes.iter().find(|b| !b.is_ascii_whitespace()) != Some(&b'{') {
        return Err(invalid("expected a signed policy object"));
    }
    let envelope: Envelope<'_> =
        serde_json::from_slice(&bytes).map_err(|_| invalid("invalid signed policy envelope"))?;
    let signature: Signature = envelope
        .signature
        .parse()
        .map_err(|_| invalid("invalid Ed25519 signature encoding"))?;
    let message = message(envelope.statement);
    key.verify_strict(&message, &signature)
        .map_err(|_| invalid("policy signature verification failed"))?;

    let raw = envelope.statement.get();
    if !raw.starts_with('{') {
        return Err(invalid("expected a signed statement object"));
    }
    let statement: Statement<&RawValue, Vec<String>> =
        serde_json::from_str(raw).map_err(|_| invalid("invalid signed policy statement"))?;
    if statement.version != 1 || !valid_hash(&statement.base_sha256) {
        return Err(invalid(
            "unsupported policy version or invalid baseline digest",
        ));
    }
    if statement.source != expected_source {
        return Err(invalid("signed source differs from expected source"));
    }
    let provenance = provenance(expected_source, &statement.base_sha256, &key, &message);
    drop(message);
    if !statement.manifest.get().starts_with('{') {
        return Err(invalid("expected an embedded manifest object"));
    }
    let manifest = Manifest::from_bytes(statement.manifest.get().as_bytes())?;
    if !statement.allow.windows(2).all(|pair| pair[0] < pair[1]) {
        return Err(invalid("expected sorted, unique allowed names"));
    }
    let allow = statement.allow.into_iter().collect();
    manifest
        .validate_allowlist(&allow)
        .map_err(|_| invalid("signed policy refers to an unknown tensor"))?;
    Ok(VerifiedPolicy {
        manifest,
        allow,
        provenance,
    })
}

#[cfg(test)]
mod tests {
    use super::*;
    use ed25519_dalek::pkcs8::EncodePublicKey;
    use serde_json::json;

    #[test]
    fn trusted_signature_still_requires_a_valid_policy() {
        let key = SigningKey::from_bytes(&[3; 32]);
        let public = key
            .verifying_key()
            .to_public_key_pem(Default::default())
            .unwrap();
        let digest = "a".repeat(64);
        let mut policy = json!({
            "version": 1,
            "source": "demo@v1",
            "base_sha256": digest,
            "allow": ["x"],
            "manifest": {
                "version": 1,
                "metadata_sha256": digest,
                "tensors": [{"name":"x","dtype":"U8","shape":[1],"sha256":digest}]
            }
        });
        let check = |value: &serde_json::Value| {
            let raw = serde_json::value::to_raw_value(value).unwrap();
            let sig = key.sign(&message(&raw));
            let bytes = serde_json::to_vec(&Envelope {
                statement: &raw,
                signature: &format!("{sig:x}"),
            })
            .unwrap();
            verify(bytes.as_slice(), public.as_bytes(), "demo@v1")
        };
        let verified = check(&policy).unwrap();
        assert!(verified.allowed_names().contains("x"));
        for allow in [json!(["x", "x"]), json!(["unknown"])] {
            policy["allow"] = allow;
            assert!(check(&policy).is_err());
        }
        policy["allow"] = json!([]);
        assert!(check(&policy).unwrap().allowed_names().is_empty());
        policy["version"] = json!(2);
        assert!(check(&policy).is_err());
        policy["version"] = json!(1);
        policy["manifest"]["version"] = json!(2);
        assert!(check(&policy).is_err());
    }
}
