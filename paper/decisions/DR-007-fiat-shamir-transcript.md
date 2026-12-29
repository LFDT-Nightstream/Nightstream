# DR-007: v1's Fiat–Shamir transcript

Status: **Accepted** 2026-10-21 and **superseded in part by DR-008**
the same day. DR-008 replaces the SHAKE256 transcript, byte framing
and samplers. DR-010, DR-012, DR-014, DR-015, DR-018, DR-022, DR-026
and DR-027 amend the statement and schedule.

## Decision

1. Use strong Fiat-Shamir. Definition 15 requires each challenge to depend on its prefix. Bind the whole statement first so the challenges also depend on the relation and the instance.
2. Frame every operation unambiguously. The frame contains a kind byte, a one-byte label length, the ASCII label, an eight-byte little-endian payload length and the payload. `FramesInjective` covers well-formed operations. DR-008 retains the frames for tag derivation.
3. Draw challenges in the interactive sets. DR-008 and DR-023 specify the field sampler and its deviation from uniformity.
4. Allow one proof encoding. Fix all lengths from the parameters and reject noncanonical words, extra bytes and zero padding. Otherwise even one polynomial admits multiple encodings.

## Statement

The domain and the twelve little-endian parameter words
`q, N, κ, m, n, d, k, ν, L, B, B_C, T` enter the tag. The sponge takes
`pgl/pp`, `pgl/index`, `acc/digest`, `fresh/cm`, then `pgl/state` for
positive state width. Reject indices at or above 64. DR-011 binds the
setup and CCS. For DR-018 the CCS is the augmented circuit and the state
contains its input and output hashes.

## Step

DR-015 merged Π_CCS and Π_NC. Squeeze `sum/alpha`, `sum/beta` and
`sum/gamma`. Absorb each `sum/round` before squeezing `sum/r`.
Recover `c₁ = s_i − 2c₀ − Σ_{k≥2} c_k` from the round claim.
DR-027 absorbs `sum/values` before `sum/lambda` and `sum/claims` before
`fold/sigma`. Squeeze `fold/delta`, absorb `fold/F`, then squeeze
`fold/alpha` and `fold/c`. The proof concatenates the absorbed payloads
after the statement (`StackProofPayloads`).

The verifier checks the sum-check's final value. It uses `F` to compute
the next accumulator. A changed `F` can pass this step and produce an
invalid accumulator ([`F_changed`](../../vectors/README.md)).
The final relation check is essential. See [SPEC.md](../../SPEC.md)
sections 4 and 5 for the wire and [DR-013](DR-013-fiat-shamir-assumption.md)
for the assumption.
