use serde_json::{Value, json};
use std::fs;
use std::path::PathBuf;
use std::process::Command;
use std::sync::atomic::{AtomicUsize, Ordering};

const MODEL: &str = "model.safetensors";
const LOCK: &str = "base.lock.json";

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

    fn write(&self, header: Value, values: [f32; 2]) {
        let mut bytes = serde_json::to_vec(&header).unwrap();
        bytes.resize(bytes.len().next_multiple_of(8), b' ');
        let mut file = (bytes.len() as u64).to_le_bytes().to_vec();
        file.extend(bytes);
        file.extend(values.into_iter().flat_map(f32::to_le_bytes));
        fs::write(self.0.join(MODEL), file).unwrap();
    }

    fn run(&self, args: &[&str], code: i32) {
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
