# WeightGate

**Did a fine-tune change only the layers you approved?**

WeightGate is a Rust library and CLI for reviewing a single SafeTensors checkpoint before deployment. A model owner can sign a baseline, its source revision and the exact tensor names allowed to change. A release job can verify that approval using only the owner's public key and compare the submitted weights. The review works even when the exporter reorders the tensors.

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

## Sign a baseline and verify a fine-tune

Use the fixtures above and a disposable key pair for a local walkthrough. Run these commands once in a fresh demo directory. The two [OpenSSL key generation](https://docs.openssl.org/3.5/man1/openssl-genpkey/) and [public key export](https://docs.openssl.org/3.5/man1/openssl-pkey/) commands can overwrite their output files. WeightGate itself has no OpenSSL runtime dependency.

```sh
openssl genpkey -algorithm ED25519 -out target/quickstart/demo-private.pem
openssl pkey -in target/quickstart/demo-private.pem -pubout -out target/quickstart/demo-public.pem
cargo run --release --locked -- sign target/quickstart/base.safetensors target/quickstart/base.signed.json --signing-key target/quickstart/demo-private.pem --source demo/classifier@v1 --allow classifier.weight --json
cargo run --release --locked -- verify target/quickstart/base.signed.json target/quickstart/tuned.safetensors --public-key target/quickstart/demo-public.pem --source demo/classifier@v1
cargo run --release --locked -- verify target/quickstart/base.signed.json target/quickstart/drift.safetensors --public-key target/quickstart/demo-public.pem --source demo/classifier@v1
```

The first verification passes. The second rejects the encoder change. Try changing the expected revision to `demo/classifier@v2` and notice that verification fails before the candidate is opened. The `verify` command refuses `--allow` and unsigned locks.

### Run it in a release pipeline

1. **Approve the baseline.** In a trusted job, scan an immutable base with `sign`. Supply a dedicated Ed25519 private key in unencrypted PKCS#8 PEM format from protected storage. Keep this key outside the repository, training system and release worker. Set `--source` to a stable identifier and immutable revision such as a repository name and full commit ID separated by `@`.
2. **Pin the decision.** Store the public key (SPKI PEM), expected source and `provenance.policy_sha256` from the signing report in trusted release configuration. Distribute the signed JSON alongside the model. Anyone may read it. It contains no weight values or private key material.
3. **Review the candidate.** Require `verify` with the protected inputs. Add `--expect-policy <digest>` to select exactly one approval if the same signer has issued multiple policies for this source. The verifier can independently enforce `--max-bytes`. A valid signature alone says nothing about whether an approval is current.
4. **Promote the checked bytes.** Require exit code 0 and run behavioral evaluations. Promote the immutable artifact identified by `file_sha256`. If a path could be replaced, check the digest again on the bytes used by the loader.

| JSON field | What it identifies |
| --- | --- |
| `file_sha256` | Exact file scanned by this command, including its header |
| `provenance.source` | Model name and revision asserted by the signer |
| `provenance.base_sha256` | Original baseline file scanned by the signer |
| `provenance.signer_sha256` | Fingerprint of the independently trusted public key |
| `provenance.policy_sha256` | Exact approval, including baseline, source and allowed names |

An authorized fine-tune usually has a different file digest from its baseline. The tensor comparison determines which changes are acceptable. The signer fingerprint identifies a key. Your release system determines which person or team controls it. See [signed policy format and trust assumptions](docs/signed-policy.md) for interoperability details.

### Command behavior

The release binary lives at `target/release/weightgate` or `target\release\weightgate.exe`. With `--json`, model verdicts go to stdout and operational errors go to stderr.

| Exit | Meaning |
| --- | --- |
| 0 | Created a lock or signed policy, or accepted the candidate |
| 1 | Rejected a signed policy, source, policy digest or model |
| 2 | Argument, key format, unsigned lock, allowlist or I/O error |

Every tensor starts frozen. Each `--allow` takes one exact, case-sensitive name from the lock. A misspelling is an error. No exception permits adding, deleting, renaming, reshaping or retyping a tensor. Metadata must match after sorting its keys. An empty map and absent metadata are equivalent. Even an allowed floating-point tensor must be finite.

## What the scanner does

| Stage | Systems technique | Code |
| --- | --- | --- |
| Read the directory | Decode the little-endian length, cap allocations, reject duplicate decoded keys and use checked arithmetic for shapes and offsets | [header.rs](src/header.rs) |
| Verify the payload | Sort by physical offsets, require full coverage, read each byte once and hash both each tensor and the full file | [scan.rs](src/scan.rs) |
| Check numbers | Test F16 and BF16 exponent bits directly and check F32 and F64 values in little-endian order | [scan.rs](src/scan.rs) |
| Review changes | Merge inventories sorted by name and classify every difference | [lib.rs](src/lib.rs) |
| Authenticate approvals | Verify the Ed25519 signature and expected source before accepting the signed permissions | [signed.rs](src/signed.rs) |
| Return a verdict | Create new locks exclusively and emit human-readable or JSON reports | [main.rs](src/main.rs) |

The implementation follows the [SafeTensors format](https://github.com/safetensors/safetensors#format) for the subset below. WeightGate adds explicit limits and a finite-value policy. [RustCrypto SHA-256](https://docs.rs/sha2/0.10.9/sha2/) fingerprints the exact encoded bytes. Even positive and negative zero have different fingerprints.

| Resource | Limit or support |
| --- | --- |
| Tensor payload | 16 GiB by default, adjustable with `--max-bytes` in bytes, inclusive |
| Header, policy and keys | 16 MiB header, 64 MiB unsigned lock or signed policy, 4 KiB per PEM key |
| Directory | 1–100,000 tensors, up to 100,000 metadata pairs, 1,024 UTF-8 bytes per tensor name, rank up to 32 |
| Dtypes | BOOL, signed and unsigned 8/16/32/64-bit integers, F16, BF16, F32, F64 |
| Layout | One file, including scalar and zero-length tensors, with no holes or overlaps |

The payload buffer is 256 KiB. Header storage and the inventory grow with metadata and tensor count. The byte limit applies to stored weights. It does not predict peak inference memory, activations, KV caches or dtype conversions. The scanner never executes model code.

## Trust boundary

The original `pin` and `check` commands remain unsigned. Use them only when both the lock and command arguments are trusted. For signed workflows, protect the choice of verification command, trusted key, expected source and policy digest. WeightGate does not fetch the source, validate a training history or prove the model behaves safely. Tokenizers, configuration, custom code, adapters with new keys, sharded checkpoints and quantized formats outside the listed types are outside this version's scope.

## Verify and measure

```sh
cargo test --locked
cargo fmt --all -- --check
cargo clippy --locked --all-targets -- -D warnings
cargo test --locked --test cli openssl_verifies -- --ignored
cargo run --locked --release --example throughput
```

The optional interoperability test requires OpenSSL 3 on the PATH or the `OPENSSL` environment variable set to its executable. It generates a disposable key and checks the exact WeightGate signature independently.

The benchmark generates 4, 64 and 256 MiB F16 zero streams in memory and reports the median of three scans per size. It includes both levels of hashing and numeric validation. Filesystem and model loading time are excluded. [Policy tests](tests/policy.rs) also simulate short, misaligned reads to verify that scanning proceeds in one pass with bounded payload reads.
