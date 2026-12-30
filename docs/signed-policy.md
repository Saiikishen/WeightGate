# WeightGate signed policy v1

A signed policy records a baseline and the changes a key holder authorizes. The release job supplies a trusted public key and expected source independently. A model directory is an inappropriate source of trust if the training job can replace both its contents and the public key.

## Signed message

The envelope is a UTF-8 JSON object with exactly two fields. `statement` is a JSON object. `signature` is the 64-byte Ed25519 signature written as 128 hexadecimal characters. The writer emits lowercase hex. The file size limit is 64 MiB including the envelope.

The signing input is the concatenation of these byte sequences in order.

1. The ASCII text `WeightGate signed policy v1` followed by one zero byte.
2. The original UTF-8 bytes of the `statement` object, starting at its opening brace and ending at its closing brace, inclusive.

WeightGate signs the complete message using Ed25519. Verification uses [ed25519-dalek strict verification](https://docs.rs/ed25519-dalek/2.2.0/ed25519_dalek/struct.VerifyingKey.html#method.verify_strict). Whitespace outside the statement is insignificant. Reformatting or reordering fields **inside** the statement invalidates its signature. Preserve the original signed JSON bytes when moving a policy between systems.

| Statement field | Required value |
| --- | --- |
| `version` | Integer 1 |
| `source` | Exact, case-sensitive `name@revision` with one separator, two nonempty parts and at most 512 printable ASCII bytes without spaces |
| `base_sha256` | Lowercase SHA-256 hex digest over all bytes of the original SafeTensors file |
| `allow` | Sorted array of unique, exact tensor names from the baseline, ordered by UTF-8 bytes. The empty array freezes every tensor |
| `manifest` | Version 1 lock object with metadata digest and the ordered tensor records emitted by `pin` |

The signing report's `policy_sha256` is the lowercase SHA-256 hex digest of the full signing input above. `signer_sha256` is the lowercase SHA-256 hex digest of the 32 raw Ed25519 public key bytes, excluding the PEM and SPKI wrappers. These digests are derived during verification.

## Verification order

1. Read the trusted SPKI PEM key and bounded envelope. Verify the signature over the original statement bytes before interpreting its claims.
2. Require the correct version and expected source. Validate the embedded inventory and allowlist. When supplied, require the independently recorded `--expect-policy` digest.
3. Open the immutable candidate and run the standard size, layout and finite-value checks. Reject any change outside the authorized tensor values. The verifier never merges additional command-line permissions.
4. Use the verified candidate file digest when selecting the artifact to deploy. Reject every nonzero process exit status.

## Operational limits

- The source label records the signer's assertion. The signing job is responsible for checking the upstream artifact and its revision before approval.
- A signed policy can be reused. Pin its digest to select one approval, and update the protected configuration when rotating keys or changing permissions. There is no online revocation or timestamp service.
- A successful review allows arbitrary finite changes to the named floating-point tensors. Apply separate model evaluations to assess the effects of those changes.
- The CLI reads an unencrypted PKCS#8 PEM file for signing. Limit access to a trusted signing job. A training worker needs neither the private key nor permission to alter the verification job.

See the [OpenSSL interoperability test](../tests/cli.rs) for an independent signature check using [openssl pkeyutl](https://docs.openssl.org/3.5/man1/openssl-pkeyutl/).
