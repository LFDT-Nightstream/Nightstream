# DR-017: The wire formats

Status: **Proposed** 2026-10-31, not accepted. DR-018, DR-020 and
DR-022 through DR-028 amended the formats under discussion. This
proposal covers historical kinds 1 through 10 only. See
[SPEC.md](../../SPEC.md) section 4 for current proof encodings.

DR-015 changed layouts without changing version 1. Persisted bytes
therefore need an explicit compatibility policy. The proposals below
do not grant compatibility across revisions.

## Decision proposed

1. **Header.** Keep the three ASCII bytes `PGL`, one kind byte and one version byte. Treat a short header, wrong magic and wrong kind as header errors. The kind and trusted shape determine body lengths.
2. **Bodies.** Keep four-byte little-endian counts and eight-byte canonical field words. Kind 1 held the profile, shape, counted terms, state width, ordered public cells and `pgl/pp`. Kind 2 held the fold index and accumulator in digest order. Kind 3 held the commitment. Kind 4 held output state, fresh commitment and proof. Keep derived lengths and tags out of the body.
3. **Former run package.** The proposal prefixed DR-014's package with the header and digest to reject a mismatch before decoding the witness. An empty run had no step transcript. At `43be9429`, `b = 1` and `b = 2` shared the parameter words and digest inputs despite different proof layouts and final bounds. A digest match alone could not identify the profile. DR-018 retired this package.
4. **Decider key.** Derive it from the trusted CCS, profile and seed. Serialized bytes could not establish trust in those inputs.
5. **Version.** Use one version across kinds read under the same key. Change it on any layout or semantic change and reject older versions. The proposal recommended version 2 after DR-015. That recommendation was never adopted.
6. **Decode limits.** Constrain allocations separately from the security profile. At the original shape, four bytes per extra matrix implied 672 extra accumulator bytes. The proposed limits were `ℓ₁ ≤ 23`, `s ≤ 3`, 255 units and `L ≤ 64`. A rank-one key could meet all four. These historical limits do not define the current profile.
7. **Vectors.** Prefer Lean-emitted encodings and rejection cases with an independent checker. A Rust round trip alone can preserve the same error in both directions.

## What changed

DR-018 used kind 5 for the IVC final proof. DR-020 changed it to two
slots and used kind 6 for refresh. DR-022 through DR-026 changed
parameters and lengths. DR-027 retired kinds 2, 4, 5 and 6, using 7,
8 and 9 for the stacked accumulator, bundle and one-slot final proof.
DR-028 used kind 10 for the compressed proof of one or more runs.
These changes kept version 1.

## Open

The historical profile choices were whether to restrict `b`, bind it
explicitly or trust a caller-selected profile, and whether production
entry points should enforce the security parameters. Resource limits
settle neither question. A light verifier must also authenticate its
key's public cells and digest together (DR-014). Decisions about key
serialization, version policy and vector ownership remain proposals.
