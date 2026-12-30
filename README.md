# WeightGate

**Did a fine-tune change only the layers you approved?**

WeightGate is a Rust library and CLI for reviewing a single SafeTensors checkpoint before deployment. Pin the tensors in a trusted base model, then give the training job permission to change specific weights. The review works even when the exporter reorders the tensors.

For example, a training run may update `classifier.weight` while the encoder stays frozen. The bundled demo changes one bit in the encoder as well. WeightGate reports both changes.

```text
REJECT  check  2 tensors, 72 payload bytes
  ALLOW   values changed  "classifier.weight"
  REJECT  frozen weights changed  "encoder.weight"
```

## Try it locally

Use stable Rust with Cargo. No GPU, Python, training framework or downloaded weights are needed. Run these commands from the directory containing `Cargo.toml`. On Windows, if Cargo is missing from the current PowerShell session, run `$env:Path = "$HOME\.cargo\bin;$env:Path"` first.

```sh
cargo build --release --locked
cargo run --release --locked --example fixtures -- target/quickstart
cargo run --release --locked -- pin target/quickstart/base.safetensors target/quickstart/base.lock.json
cargo run --release --locked -- check target/quickstart/base.lock.json target/quickstart/tuned.safetensors --allow classifier.weight
cargo run --release --locked -- check target/quickstart/base.lock.json target/quickstart/drift.safetensors --allow classifier.weight
cargo run --release --locked -- check target/quickstart/base.lock.json target/quickstart/nonfinite.safetensors --allow classifier.weight --json
```

The tuned file passes despite its reversed storage order. The last two commands intentionally exit with code 1. The final case finds a NaN at zero-based element 1 of the trainable classifier. The fixture generator and `pin` refuse to overwrite files. To repeat the demo, reuse the existing lock and checkpoints or choose a fresh directory.

## Use it in a release pipeline

1. From a trusted build, run `weightgate pin base.safetensors base.lock.json`. Store the lock and approved tensor names somewhere the training job cannot modify. The lock contains names, types, dimensions and digests. It contains no weight values.
2. Stage the candidate as an immutable, regular file. Run the check below, replacing the example tensor names with the names in your lock.
3. Require exit code 0. Promote the exact artifact identified by `file_sha256`. If the path can be replaced, verify the digest of the bytes the loader actually uses.

```sh
weightgate check base.lock.json candidate.safetensors --allow classifier.weight --allow classifier.bias --max-bytes 8589934592 --json
```

The release binary lives at `target/release/weightgate` or `target\release\weightgate.exe`. With `--json`, model verdicts go to stdout and operational errors go to stderr.

| Exit | Meaning |
| --- | --- |
| 0 | Created a lock or accepted the candidate |
| 1 | Rejected the model for a policy violation, invalid layout, unsupported type, non-finite value or size limit |
| 2 | Argument, lock, allowlist or I/O error |

Every tensor starts frozen. Each `--allow` takes one exact, case-sensitive name from the lock. A misspelling is an error. No exception permits adding, deleting, renaming, reshaping or retyping a tensor. Metadata must match after sorting its keys. An empty map and absent metadata are equivalent. Even an allowed floating-point tensor must be finite.

## What the scanner does

| Stage | Systems technique | Code |
| --- | --- | --- |
| Read the directory | Decode the little-endian length, cap allocations, reject duplicate decoded keys and use checked arithmetic for shapes and offsets | [header.rs](src/header.rs) |
| Verify the payload | Sort by physical offsets, require full coverage, read each byte once and hash both each tensor and the full file | [scan.rs](src/scan.rs) |
| Check numbers | Test F16 and BF16 exponent bits directly and check F32 and F64 values in little-endian order | [scan.rs](src/scan.rs) |
| Review changes | Merge inventories sorted by name and classify every difference | [lib.rs](src/lib.rs) |
| Return a verdict | Create new locks exclusively and emit human-readable or JSON reports | [main.rs](src/main.rs) |

The implementation follows the [SafeTensors format](https://github.com/safetensors/safetensors#format) for the subset below. WeightGate adds explicit limits and a finite-value policy. [RustCrypto SHA-256](https://docs.rs/sha2/0.10.9/sha2/) fingerprints the exact encoded bytes. Even positive and negative zero have different fingerprints.

| Resource | Limit or support |
| --- | --- |
| Tensor payload | 16 GiB by default, adjustable with `--max-bytes` in bytes, inclusive |
| Header and lock | 16 MiB header, 64 MiB lock |
| Directory | 1–100,000 tensors, up to 100,000 metadata pairs, 1,024 UTF-8 bytes per tensor name, rank up to 32 |
| Dtypes | BOOL, signed and unsigned 8/16/32/64-bit integers, F16, BF16, F32, F64 |
| Layout | One file, including scalar and zero-length tensors, with no holes or overlaps |

The payload buffer is 256 KiB. Header storage and the inventory grow with metadata and tensor count. The byte limit applies to stored weights. It does not predict peak inference memory, activations, KV caches or dtype conversions. The scanner never executes model code.

## Trust boundary

The lock is unsigned. A party able to replace the lock or expand the allowlist can change what passes. A passing result establishes that the observed changes fit the policy. It cannot establish that the base model or an approved update behaves safely. Evaluate the model separately. Tokenizers, configuration, custom code, adapters with new keys, sharded checkpoints and quantized formats outside the listed types are outside this version's scope.

## Verify and measure

```sh
cargo test --locked
cargo fmt --all -- --check
cargo clippy --locked --all-targets -- -D warnings
cargo run --locked --release --example throughput
```

The benchmark generates 4, 64 and 256 MiB F16 zero streams in memory and reports the median of three scans per size. It includes both levels of hashing and numeric validation. Filesystem and model loading time are excluded. [Policy tests](tests/policy.rs) also simulate short, misaligned reads to verify that scanning proceeds in one pass with bounded payload reads.
