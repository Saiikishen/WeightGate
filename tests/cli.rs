use ed25519_dalek::SigningKey;
use ed25519_dalek::pkcs8::{EncodePrivateKey, EncodePublicKey};
use serde_json::{Value, json};
use std::fs;
use std::path::PathBuf;
use std::process::Command;
use std::sync::atomic::{AtomicUsize, Ordering};

const MODEL: &str = "model.safetensors";
const LOCK: &str = "base.lock.json";
const SIGNED: &str = "base.signed.json";
const SOURCE: &str = "org/model@rev1";
const PUBLIC: &str = "public.pem";

fn header() -> Value {
    json!({
        "head": {"dtype": "F32", "shape": [1], "data_offsets": [0, 4]},
        "head.weight": {"dtype": "F32", "shape": [1], "data_offsets": [4, 8]}
    })
}

struct Fixture(PathBuf);

impl Fixture {
    fn pinned() -> Self {
        static NEXT: AtomicUsize = AtomicUsize::new(0);
        let id = NEXT.fetch_add(1, Ordering::Relaxed);
        let dir = std::env::temp_dir().join(format!("weightgate-{}-{id}", std::process::id()));
        #[cfg(unix)]
        {
            use std::os::unix::fs::DirBuilderExt;
            fs::DirBuilder::new().mode(0o700).create(&dir).unwrap();
        }
        #[cfg(not(unix))]
        fs::create_dir(&dir).unwrap();
        let fixture = Self(dir);
        fixture.write(header(), [1.0, 2.0]);
        fixture.run(&["pin", MODEL, LOCK, "--max-bytes", "8"], 0);
        fixture
    }

    fn with_keys() -> Self {
        let fixture = Self::pinned();
        // Deterministic placeholders for isolated CLI tests only.
        let signer = SigningKey::from_bytes(&[1; 32]);
        let other = SigningKey::from_bytes(&[2; 32]);
        let private = signer.to_pkcs8_pem(Default::default()).unwrap();
        fs::write(fixture.0.join("private.pem"), private.as_bytes()).unwrap();
        for (name, key) in [(PUBLIC, signer), ("other.pem", other)] {
            let pem = key
                .verifying_key()
                .to_public_key_pem(Default::default())
                .unwrap();
            fs::write(fixture.0.join(name), pem).unwrap();
        }
        fixture
    }

    fn sign(&self, allow: &str, code: i32) -> Value {
        self.run(
            &[
                "sign",
                MODEL,
                SIGNED,
                "--signing-key",
                "private.pem",
                "--source",
                SOURCE,
                "--allow",
                allow,
            ],
            code,
        )
    }

    fn verify(&self, lock: &str, model: &str, key: &str, source: &str, code: i32) {
        self.run(
            &[
                "verify",
                lock,
                model,
                "--public-key",
                key,
                "--source",
                source,
            ],
            code,
        );
    }

    fn write(&self, header: Value, values: [f32; 2]) {
        let mut bytes = serde_json::to_vec(&header).unwrap();
        bytes.resize(bytes.len().next_multiple_of(8), b' ');
        let mut file = (bytes.len() as u64).to_le_bytes().to_vec();
        file.extend(bytes);
        file.extend(values.into_iter().flat_map(f32::to_le_bytes));
        fs::write(self.0.join(MODEL), file).unwrap();
    }

    fn run(&self, args: &[&str], code: i32) -> Value {
        let output = Command::new(env!("CARGO_BIN_EXE_weightgate"))
            .current_dir(&self.0)
            .args(args)
            .arg("--json")
            .output()
            .unwrap();
        assert_eq!(output.status.code(), Some(code), "{args:?} {output:?}");
        if code != 2 {
            let report: Value = serde_json::from_slice(&output.stdout).unwrap();
            let expected = if code == 0 { "pass" } else { "reject" };
            assert_eq!(report["status"], expected, "{args:?} {report}");
            report
        } else {
            assert!(output.stdout.is_empty());
            Value::Null
        }
    }
}

impl Drop for Fixture {
    fn drop(&mut self) {
        let _ = fs::remove_dir_all(&self.0);
    }
}

#[test]
fn exceptions_are_exact_even_for_a_one_bit_change() {
    let fixture = Fixture::pinned();
    fixture.run(&["check", LOCK, MODEL], 0);
    fixture.write(header(), [1.0, f32::from_bits(2.0_f32.to_bits() ^ 1)]);
    fixture.run(&["check", LOCK, MODEL], 1);
    fixture.run(&["check", LOCK, MODEL, "--allow", "head"], 1);
    fixture.run(&["check", LOCK, MODEL, "--allow", "head.weight"], 0);
    fixture.run(&["check", LOCK, MODEL, "--allow", "head.typo"], 2);
    fixture.write(header(), [3.0, 4.0]);
    fixture.run(
        &[
            "check",
            LOCK,
            MODEL,
            "--allow",
            "head",
            "--allow",
            "head.weight",
        ],
        0,
    );
}

#[test]
fn exceptions_cannot_change_the_schema() {
    let fixture = Fixture::pinned();
    // Preserve byte lengths so these are valid checkpoints with different schemas.
    let mut reshaped = header();
    reshaped["head"]["shape"] = json!([1, 1]);
    let mut retyped = header();
    retyped["head"]["dtype"] = json!("I32");
    let mut renamed = header();
    let tensor = renamed.as_object_mut().unwrap().remove("head").unwrap();
    renamed["other"] = tensor;
    for schema in [reshaped, retyped, renamed] {
        fixture.write(schema, [1.0, 2.0]);
        fixture.run(&["check", LOCK, MODEL, "--allow", "head"], 1);
    }
}

#[test]
fn nonfinite_values_are_rejected_even_in_a_trainable_tensor() {
    let fixture = Fixture::pinned();
    for invalid in [f32::NAN, f32::INFINITY, f32::NEG_INFINITY] {
        fixture.write(header(), [invalid, 2.0]);
        fixture.run(&["check", LOCK, MODEL, "--allow", "head"], 1);
    }
    fixture.run(&["pin", MODEL, "invalid.lock.json"], 1);
    assert!(!fixture.0.join("invalid.lock.json").exists());
}

#[test]
fn budget_counts_only_payload_bytes_and_includes_the_limit() {
    let fixture = Fixture::pinned();
    fixture.run(&["check", LOCK, MODEL, "--max-bytes", "8"], 0);
    fixture.run(&["check", LOCK, MODEL, "--max-bytes", "7"], 1);
    fixture.run(&["pin", MODEL, "small.lock.json", "--max-bytes", "7"], 1);
    assert!(!fixture.0.join("small.lock.json").exists());
}

#[test]
fn pin_never_overwrites_and_bad_locks_are_operational_errors() {
    let fixture = Fixture::pinned();
    let path = fixture.0.join(LOCK);
    let original = fs::read(&path).unwrap();
    fixture.write(header(), [3.0, 2.0]);
    fixture.run(&["pin", MODEL, LOCK], 2);
    assert_eq!(fs::read(&path).unwrap(), original);
    fs::write(path, b"{}").unwrap();
    fixture.run(&["check", LOCK, MODEL], 2);
}

#[test]
fn only_the_signer_can_grant_tensor_exceptions() {
    let fixture = Fixture::with_keys();
    fixture.sign("head", 0);
    fixture.verify(SIGNED, MODEL, PUBLIC, SOURCE, 0);
    fixture.write(header(), [3.0, 2.0]);
    fixture.verify(SIGNED, MODEL, PUBLIC, SOURCE, 0);
    fixture.write(header(), [3.0, 4.0]);
    fixture.verify(SIGNED, MODEL, PUBLIC, SOURCE, 1);
    fixture.run(
        &[
            "verify",
            SIGNED,
            MODEL,
            "--public-key",
            PUBLIC,
            "--source",
            SOURCE,
            "--allow",
            "head.weight",
        ],
        2,
    );
    fixture.write(header(), [f32::NAN, 2.0]);
    fixture.verify(SIGNED, MODEL, PUBLIC, SOURCE, 1);
}

#[test]
fn verification_requires_the_trusted_key_and_pinned_source_before_model_io() {
    let fixture = Fixture::with_keys();
    fixture.sign("head", 0);
    fixture.verify(LOCK, MODEL, PUBLIC, SOURCE, 1);
    fixture.verify(SIGNED, MODEL, "other.pem", SOURCE, 1);
    fixture.verify(SIGNED, MODEL, PUBLIC, "org/model@rev2", 1);
    fixture.verify(SIGNED, "missing.safetensors", PUBLIC, SOURCE, 2);

    // Both the caller and the edited document now claim rev2. The signature must fail.
    let path = fixture.0.join(SIGNED);
    let signed = fs::read_to_string(&path).unwrap();
    assert!(signed.contains(SOURCE));
    fs::write(path, signed.replace(SOURCE, "org/model@rev2")).unwrap();
    fixture.verify(SIGNED, MODEL, PUBLIC, "org/model@rev2", 1);
    fixture.verify(SIGNED, "missing.safetensors", PUBLIC, "org/model@rev2", 1);
}

#[test]
fn signing_validates_names_and_never_replaces_an_existing_policy() {
    let fixture = Fixture::with_keys();
    fixture.sign("head.typo", 2);
    let path = fixture.0.join(SIGNED);
    assert!(!path.exists());
    fixture.sign("head", 0);
    let original = fs::read(&path).unwrap();
    fixture.sign("head.weight", 2);
    assert_eq!(fs::read(path).unwrap(), original);
    fixture.run(&["verify", SIGNED, MODEL, "--public-key", PUBLIC], 2);
    fixture.run(&["verify", SIGNED, MODEL, "--source", SOURCE], 2);
}

#[test]
fn pinning_selects_one_of_two_valid_policies_for_the_same_source() {
    let fixture = Fixture::with_keys();
    let first = fixture.sign("head", 0);
    let expected = first["provenance"]["policy_sha256"].as_str().unwrap();
    let args = [
        "verify",
        SIGNED,
        MODEL,
        "--source",
        SOURCE,
        "--public-key",
        PUBLIC,
        "--expect-policy",
        expected,
    ];
    let path = fixture.0.join(SIGNED);
    fs::rename(&path, fixture.0.join("first.signed.json")).unwrap();
    let second = fixture.sign("head.weight", 0);
    assert_ne!(
        first["provenance"]["policy_sha256"],
        second["provenance"]["policy_sha256"]
    );
    fixture.verify(SIGNED, MODEL, PUBLIC, SOURCE, 0);
    fixture.run(&args, 1);
    fixture.write(header(), [4.0, 2.0]);
    let mut approved_args = args;
    approved_args[1] = "first.signed.json";
    let verified = fixture.run(&approved_args, 0);
    assert_eq!(first["provenance"], verified["provenance"]);
    assert_eq!(verified["provenance"]["source"], SOURCE);
    assert_eq!(verified["provenance"]["base_sha256"], first["file_sha256"]);
    assert_ne!(verified["file_sha256"], first["file_sha256"]);
    assert_eq!(verified["review"]["changes"][0]["kind"], "allowed");
}

#[test]
fn policy_edits_and_ambiguous_envelopes_are_rejected() {
    let fixture = Fixture::with_keys();
    let report = fixture.sign("head", 0);
    let path = fixture.0.join(SIGNED);
    let original = fs::read_to_string(&path).unwrap();
    let digest = report["file_sha256"].as_str().unwrap();
    let changed_allow = original.replace(r#""allow":["head"]"#, r#""allow":["head.weight"]"#);
    let descriptor = original.replace(r#""dtype":"F32""#, r#""dtype":"I32""#);
    for edited in [
        changed_allow,
        descriptor,
        original.replace(digest, &"f".repeat(64)),
        original.replacen('{', r#"{"signature":"duplicate","#, 1),
        original.replacen('{', r#"{"extra":true,"#, 1),
        original.replacen(r#""signature":""#, r#""signature":"z"#, 1),
    ] {
        assert_ne!(original, edited);
        fs::write(&path, edited).unwrap();
        fixture.verify(SIGNED, MODEL, PUBLIC, SOURCE, 1);
    }
}

#[test]
fn signing_rejects_bad_keys_and_missing_revisions_without_writing() {
    let fixture = Fixture::with_keys();
    fixture.run(
        &[
            "sign",
            MODEL,
            SIGNED,
            "--signing-key",
            "private.pem",
            "--source",
            "org/model",
        ],
        2,
    );
    for key in [b"invalid".to_vec(), vec![b'x'; 4097]] {
        fs::write(fixture.0.join("private.pem"), key).unwrap();
        fixture.sign("head", 2);
        assert!(!fixture.0.join(SIGNED).exists());
    }
}

#[test]
#[ignore = "requires OpenSSL 3 on PATH or OPENSSL set to its executable"]
fn openssl_verifies_the_exact_signed_message() {
    use sha2::{Digest, Sha256};
    let fixture = Fixture::pinned();
    let openssl = |args: &[&str]| {
        let bin = std::env::var_os("OPENSSL").unwrap_or_else(|| "openssl".into());
        let status = Command::new(bin)
            .current_dir(&fixture.0)
            .args(args)
            .status()
            .unwrap();
        assert!(status.success(), "OpenSSL failed for {args:?}");
    };
    openssl(&["genpkey", "-algorithm", "ED25519", "-out", "private.pem"]);
    openssl(&["pkey", "-in", "private.pem", "-pubout", "-out", PUBLIC]);
    let report = fixture.sign("head", 0);
    fixture.verify(SIGNED, MODEL, PUBLIC, SOURCE, 0);

    let file = fs::read(fixture.0.join(SIGNED)).unwrap();
    let fields: std::collections::BTreeMap<String, &serde_json::value::RawValue> =
        serde_json::from_slice(&file).unwrap();
    let message = [
        b"WeightGate signed policy v1\0".as_slice(),
        fields["statement"].get().as_bytes(),
    ]
    .concat();
    assert_eq!(
        report["provenance"]["policy_sha256"],
        format!("{:x}", Sha256::digest(&message))
    );
    let signature: String = serde_json::from_str(fields["signature"].get()).unwrap();
    let bytes: Vec<u8> = (0..signature.len())
        .step_by(2)
        .map(|i| u8::from_str_radix(&signature[i..i + 2], 16).unwrap())
        .collect();
    fs::write(fixture.0.join("message"), message).unwrap();
    fs::write(fixture.0.join("signature"), bytes).unwrap();
    openssl(&[
        "pkeyutl",
        "-verify",
        "-pubin",
        "-inkey",
        PUBLIC,
        "-rawin",
        "-in",
        "message",
        "-sigfile",
        "signature",
    ]);
}
