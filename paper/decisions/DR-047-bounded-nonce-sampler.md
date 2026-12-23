# DR-047. Bind a bounded nonce to a v2 folding challenge

## Context

In v1, each folding challenge `c ∈ [−2, 2]^64` is drawn directly from five transcript words (`challengeOfDraw`, DR-023) with worst-case expansion `‖c‖_1 ≤ 128`.
That expansion factor forces rank `κ = 17` on v1's `m = 2^19` witness key and requires 32 padded rows in the Akita key polynomial (`ROW_VARS = 5`, leaving 15 of 32 rows zero-padded).
Tightening the Euclidean spectral operator norm `‖c‖_{op,2} ≤ T` down to `T = 27` shrinks the reverse-extraction Module-SIS norm enough to drop `κ` to 16 (`ROW_VARS = 4`, zero row padding) and cut witness width in half (`DR-048`).

Sampling directly from a fixed low-norm distribution inside the recursion circuit `F'` would require heavy unranking or lookup tables.
Instead, the prover searches a tiny bounded nonce space `[0, 2^b)` for a `[-2, 2]^64` challenge decoded from five uniform field words via DR-023's `challengeOfDraw` (accounting for the `< 2^−171` base-5 decoding bias) whose spectral norm passes an integer Q15 check.
The v1 transcript and sampler stay unchanged.

## Decision

For each ring challenge, take five canonical seed words from the transcript in squeeze order.
The prover supplies one nonce word with value below `2^b`.
Use DR-008's `Duplex.tag` with domain `ProtogaLattice/v2/sampler/bounded_nonce` and the single parameter word 2.
The operation counts in `boundedNoncePattern` carry no labels, so both operation frames use the empty byte string as their label.
Encode an absorb of six elements followed by a squeeze of five field elements (kind 3, count 5).
The resulting `boundedNonceTag` is `(13763274471182895413, 3355443435112844970)`.

Starting at that tag, `boundedNonceDraw` absorbs the five seed words followed by the nonce in one operation.
Decode the five output words with DR-023's `challengeOfDraw`.
For each of the 32 upper-half-plane roots of `X^64 + 1` (the odd-indexed 128th roots of unity), evaluate the Q15 integer real and imaginary inner products using the fixed `cos` table scaled by `2^15`, and require the squared Q15 magnitude to be at most `(32768 T − 91)^2`.
Inside `F'`, this check takes 864 degree-7 CCS rows (27 rows per root: 1 square, 1 slack equation, and 25 unsigned ternary slack digits in `{0, 1, 2}`) plus the `b`-bit nonce range check.
The prover may supply any nonce satisfying both checks.
The Lean prover and vectors pick the smallest passing nonce for reproducibility.

For positive advice width, `boundedStackOps` absorbs the advice for σ, δ and αF into the main sponge immediately after squeezing each corresponding five-word seed.
The δ nonce precedes the absorb of F. The final c nonce affects only its own draw (it is not absorbed into the main sponge, so the prover has up to `2^b` choices for `c` per step; grinding over all four nonces is bounded in the random-oracle model for singleton bad sets below, and remains open for Poseidon2).
The step tag binds the three absorbs with labels `fold/sigma_nonce`, `fold/delta_nonce` and `fold/alpha_nonce`, each with count `auxWidth` (one word).
The squeeze indices stay fixed. At width zero the pattern and operations reduce to v1 by definition.

The Key28 profile `v2SamplerT27B8` uses `T = 27` and `b = 8` (`256` candidate nonces).

## Formal Guarantees and Limits

Under the input dependency and row hypotheses of `fprime_challenge_bind_sound`, the decoded challenge has exact Euclidean operator norm at most `T` (`SpectralQ15GadgetSoundness`).
The threshold must fit 25 unsigned ternary digits (`< 3^25`) and the nonce range must fit the field.
The lane transition theorem `v2SamplerT27B8_transition` (`FPrimeBoundedNonceContract`) lifts the `F'` specification over the v1 sponge (with non-square extension parameter `r`, `t ≥ 1`, iteration limit `L = 2^k` with `2^k + 1 < q`, a valid application witness, and a matching next state) to a lane transition whose four replayed challenges (`σ`, `δ`, `αF`, `c`) each satisfy `‖c‖_{op,2} ≤ T`.

Completeness and grinding bounds are proved separately in `BoundedNonceQ15Completeness` and `BoundedNonceGrindingBound`:

- `boxQ15Accept_27_card_ge` proves that at least 35% of `[−2, 2]^64` passes the Q15 check at `T = 27`, and `uniform_t27_nonce8_honest_failure_lt` proves that the probability that 256 uniform independent five-word draws all fail is below `2^−128`.
- `boxQ15Accept_26_card_ge` proves at least a 6% pass rate at `T = 26`, and `uniform_t26_nonce11_honest_failure_lt` proves the corresponding `< 2^−128` bound at `(T, b) = (26, 11)`.
- No honest failure probability bound is claimed here for the deterministic Poseidon2 permutation.
- `bounded_nonce_grinding_adaptive_le` bounds adaptive nonce grinding in the random-oracle model for a total query budget `Qn` and per-transcript bad-set size `K` by `Qn · (1 + 2^−171) · K / 5^64`; `bounded_nonce_grinding_bits` specializes that expression to `Qn = 2^b` queries and a singleton bad set (`K = 1`), giving at most `2^−140` at `b = 8` and at most `2^−128` for `b ≤ 20`.
- `bounded_nonce_four_sequential` bounds the sum for four sequential requests with a singleton bad set and at most `2^b` trials each. The quantity `4 · 2^b · (1 + 2^−171) / 5^64` is at most `2^−138` for `b = 8` and `2^−126` for `b ≤ 20`.

## Cross-Language Verification

- Lean emitter: `lake exe pgl-sampler-v2-vectors` writes `vectors/sampler_v2/sampler.json`.
- Independent Python checker: `vectors/sampler_v2_check.py` recomputes the tag, sponge, decoder, Q15 sums, and all 864 row residuals, including four isolated negative cases (`high_norm_nonce_t27`, `nonce_out_of_range`, `transcript_seed_mismatch`, `forged_q15_slack_row`).
- Rust implementation and conformance tests: `crates/pgl-arith/src/rq/spectral.rs`, `crates/pgl-hash/src/bounded_nonce.rs`, the `#[cfg(test)]` Q15 CCS verification oracle `crates/protogalattice/src/tests/spectral_q15.rs` (production `F'` gadget rows are loaded from Lean's `key28` package), and `crates/protogalattice/src/tests/sampler_v2.rs`.

## Alternatives

- **Direct low-norm unranking (DP unranking + Bessel ODE tables):** eliminates the 8-bit nonce search but adds large lookup tables and non-trivial `F'` unranking logic. Rejected in favor of the 864-row Q15 spectral check with zero lookup tables and a small 8-bit nonce space.
- **Tighter threshold `T = 26, b = 11`:** reduces the operator bound by one unit at the cost of an 8× larger prover nonce search (`2,048` vs `256` candidates) and 3 extra nonce bits in `F'`. Rejected because `T = 27, b = 8` already gives 151.31 bits ADPS16 quantum on the extracted Module-SIS instance alone (over 23 bits above the 128-bit single-instance target; as noted in DR-048 and `TRUST.md`, the `2^114.7`-leaf tree extractor yields no concrete end-to-end knowledge-soundness bit level).
