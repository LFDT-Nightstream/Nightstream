# DR-042. Key28 balanced radix-7 profile and multi-profile compression binding

## Context

v1 commits witnesses of `m = 2^19` ring elements (`64 m = 2^25` lanes) at rank `κ = 17` using balanced ternary digits (`[-1, 1]`, 41 digits per `F_q` element) and `T = 128` challenge expansion.
Because `κ = 17` exceeds `2^4 = 16`, Akita pads the committed key polynomial to 32 rows (`ROW_VARS = 5`, 15 padded zero rows), putting the key polynomial at `2^30` field elements (`key30`).

Combining DR-041's bounded-nonce Q15 sampler (`T = 27`, `b = 8`) with balanced base-7 digits (`[-3, 3]`, 23 digits per `F_q` element) cuts witness width in half (`m = 2^18`, `2^24` lanes) and drops the Ajtai rank to `κ = 16` (`ROW_VARS = 4`, zero row padding).
The Akita key polynomial shrinks by 4x from `2^30` to `2^28` field elements (`key28`), while staying within `F'`'s existing degree-7 CCS gate (`b = 4`, degree-7 norm check `NC_7(w) = w (w^2 − 1)(w^2 − 4)(w^2 − 9)`).

## Decision

1. **Concrete parameter profiles (`Params.v2Key28` and `Params.v2Key28Ternary`).**
   Define `Params.v2Key28` alongside `Params.v1` without altering any v1 statement, vector, or frozen target:
   - `κ = 16`, `m = 2^18 = 262,144` ring elements (`ℓ₀ = 6`, `ℓ₁ = 18`, `ℓ = 24`),
   - balanced radix-7 digit encoding (`[-3, 3]`, `b = 4`, 23 digits per `F_q` element; `RadixSpanLayout`),
   - `L = 64` folds, DR-041 `v2SamplerT27B8` (`T_op = 27`, `b_nonce = 8`),
   - LogUp infinity bound `gamma_inf = 64 · 128 · 3 = 24,576` (preserving 100% honest LogUp completeness because every `c ∈ [−2, 2]^64` satisfies `‖c‖_1 ≤ 128`, with lookup table size `49,153 < 2^16`),
   - parameter words `[q, 64, 16, 262144, 8, 1, 1, 2, 64, 3, 2, 27]`, separating DR-008 step and accumulator tags from both `Params.v1` and `Params.v2Key28Ternary`.
   A ternary control profile `Params.v2Key28Ternary` (`κ = 16`, `m = 2^18`, `b = 2`, `gamma_inf = 8,192`, `T_op = 27`) is defined for comparison and negative cross-profile tests.

2. **Whole-witness `L_2` extraction and MSIS security.**
   Reverse fold extraction bounds the Euclidean norm of the extracted Module-SIS witness (`WholeL2LogUpExtraction`) using the spectral operator bound `T_op = 27` while LogUp checks each coefficient against `gamma_inf = 24,576`.
   Lean proves in `V2Key28ParamsAndAdps16Gate` the integer comparison that the `L_2` chain extraction bound for `Params.v2Key28` (`19,747,307,520`) sits strictly below `83,800,000,000`, the largest `10^8`-rounded Euclidean bound achieving `≥ 128` bits ADPS16 quantum for `(κ = 16, N = 64, m = 2^18, q = 2^64 - 59)` (`beta_bkz = 484` / 128.26 bits at `83.8e9` vs `beta_bkz = 483` / 127.995 bits at `83.9e9`, verified in `paper/checks/v2_security.py`).
   `paper/checks/v2_security.py` regression-pins both profiles with `paper/checks/msis_cost.py` (`sis_l2`, calibrated against `paper/checks/msis_estimates.json` for v1/SuperNeo/Table 5; `key28` itself has not yet been added to a Sage `msis_estimates.json` run):
   - `Params.v2Key28` (radix-7): `beta_bkz = 571`, `d = 3,832`, **151.31 bits** ADPS16 quantum, **166.73 bits** classical, **192.15 bits** MATZOV.
   - `Params.v2Key28Ternary`: `beta_bkz = 650`, `d = 4,018`, **172.25 bits** ADPS16 quantum, **189.80 bits** classical, **214.24 bits** MATZOV.
   These figures price the extracted Module-SIS instance alone; because key28's tree extractor has `2^37 · 3 · 9^24 ≈ 2^114.7` leaves, the formal reductions establish no concrete end-to-end knowledge-soundness bit level. `V2Key28LaneBindKnowledge` provides the interactive binding-route step theorem at `b = 4` and `boxQ15ChallengeSet 27` using the coarse `L_∞` operator bound `T = 128` (coefficient `L_∞` bound `18,874,368` → coarse whole-witness `L_2` bound `77,309,411,328 < 83,800,000,000`, pinned at **129.32 bits** ADPS16 quantum / **142.50 bits** classical / **168.97 bits** MATZOV in `paper/checks/v2_security.py`, distinct from the 151.31-bit chain bound and analogous to v1's `V1LaneBindKnowledge`), while key28 currently has no Fiat–Shamir security row.
   `v2Key28Lane_grid_error` publishes the accepted-set step error bound (`< 1 / 2^120`, `Exec.IVC.Key28.grid_error`) in `Claims/IVC/V2Key28KnowledgeSoundness.lean`.
   For up to 128 claims under `V2Key28CompressError`'s explicit size hypotheses (2 column variables, at most 24 witness variables per claim, lookup bounds at most 24,576, and at most 31 span variables), the compressed verifier's per-query soundness error is at most `2^−120`.

3. **Multi-profile compression key binding (`PGL-COMPRESS-VK2`).**
   - Non-v1 verification keys serialize with the 16-byte prefix `PGL-COMPRESS-VK2` followed by `u64` little-endian block count `blocks`, `u64` little-endian rank `κ`, and `u8` setup mode (`0` = recursive, `1` = direct), before the length-prefixed commitment and setup-prefix payloads (`CompressionKey.encodeVK2`).
   - v1 keys (`κ = 17`, recursive) retain `PGL-COMPRESS-VK1` unchanged so committed v1 keys and proofs stay byte-identical.
   - Both general and fresh-only compression verifiers enforce per-run rank equality against the key's rank (`CompressionKappaCheck`, implemented in `crates/protogalattice/src/compress/mod.rs`).
   - Under `VK2`, fresh-only compression absorbs `compress/wire_kind` into the transcript after the runs so kind-16 and kind-17 transcripts are domain-separated (`CompressionKeyV2Binding`, `FreshOnlyWireKindSeparation`).

4. **Concrete `key28` `F'` package, step proof format, and stock unpatched Akita schedules.**
   - Each `Params.v2Key28` step encodes 728 proof words and four little-endian DR-041 nonce words `(n_σ, n_δ, n_αF, n_c)`, totaling 5,856 bytes. `Key28.decode_eq_some_iff` proves canonical decoding. The main sponge binds the first three nonces in order as specified in DR-041. Rust implements this causal nonce transcript in `crates/protogalattice/src/folding/transcript/schedule.rs` and `crates/protogalattice/src/folding/prove.rs`, verified byte-for-byte against Lean's step, two-fold prover, and `F'` golden-assignment vectors in `crates/protogalattice/src/tests/key28_vectors.rs`.
   - Lean emits the concrete `key28` `F'` circuit in `vectors/lane_package_key28/` (`V2Key28LaneFPrime`, `v2Key28_fprime_sound`, `v2Key28_fprime_encodes`, `v2Key28_fprime_base`). It has 3,701 inputs including four trailing nonces, 97,918 circuit columns, 94,420 circuit rows, 4,263 witness batches, and 4,455,882 assembled cells with the reference `chainApp`.
   - Six schedules generated by stock unpatched `LayerZero-Labs/akita@d50f700` are committed under `crates/protogalattice/artifacts/`: `crates/protogalattice/artifacts/key28_v27.aks`, `crates/protogalattice/artifacts/key28_v28.aks`, `crates/protogalattice/artifacts/key28_direct_v27.aks`, `crates/protogalattice/artifacts/key28_direct_v28.aks`, `crates/protogalattice/artifacts/key19.aks`, and `crates/protogalattice/artifacts/key19_direct.aks`, along with their pinned `VK2` files `crates/protogalattice/artifacts/key28.vk`, `crates/protogalattice/artifacts/key28_direct.vk`, `crates/protogalattice/artifacts/key19.vk`, and `crates/protogalattice/artifacts/key19_direct.vk`.
   - `LaneKeyWireCodec` follows `crates/protogalattice/src/folding/mod.rs` for kind 11.
     Versions 1 (full) and 2 (compact) imply operator bound 128. Versions 3 (full) and 4 (compact) carry bound 27 as LE8 after the LE4 rank, range parameter and fold limit.
     The decoder checks the selected protocol, rejects explicit 128, validates the profile and CCS summary, and consumes the four digest words and all input.
     The caller authenticates the digest.
   - Using the `L_∞`-native SIS estimator documented in `paper/decisions/DR-043-linf-sis-estimator.md` (`paper/checks/msis_cost.py`), `paper/checks/akita_msis.py --proto-v2` checks every row of all six unpatched schedules against the pinned snapshot `paper/checks/akita_msis_v2_estimates.json` and per-family regression floors (asserted gating floors `L2 q ≥ 173.0` bits and `Linf β_bkz ≥ 639`; measured minima `L2 q = 173.57` bits across all six schedules, and on `key28` recursive `Linf β_bkz = 647`, `q = 171.46` bits, `MATZOV = 218.50` bits). Default production `compress::verify` / `verify_lane_ivc_compressed` remains v1-only and refuses `key28`; callers that explicitly opt into `key28` call `compress::verify_key28` / `protogalattice::verify_lane_ivc_compressed_key28` (admitting only the recursive `key28` profile matching Lean's pinned `crates/protogalattice/artifacts/key28.vk`), while direct mode stays internal to tests and benchmarks. Akita's `key28` schedules are estimated numerically and not formally proved in Lean, and end-to-end `key28` compressed security remains open across the four propositions in `Claims/Security/Open/V2Key28.lean`, the hypotheses assumed by `v2Key28Lane_knowledgeSound_compressed` (`Assumption1`, `Closed`, `AdmittedOpeningKnowledge`, and residual collision/broken-extraction terms), the Fiat–Shamir step, and concrete Akita opening verification.

5. **Concrete IVC completeness and knowledge soundness.**
   - `V2Key28LaneComplete` constructs the step-by-step prover and proves acceptance by `Key28.finalCheck` for valid runs of `n ≤ 64` folds with a final coefficient bound of `384 · n`, under the explicit antecedents `V2Key28LaneFits`, `Block.FitsSpans`, and `Key28.NoncesFound` for the base and each fold of that run.
   - `Key28.finalCheck_running` derives the running relation from the same executable final check used for completeness.
   - `V2Key28TreeExtraction` gives whole-witness extraction for valid strategies on accepted degree-seven trees, with `AllZero` for fresh trees.
   - `V2Key28LaneKnowledgeSound` proves reverse extraction for a fitting circuit under `Assumption1`, closure, initial-stage admission and an adversary step bound.
   - `V2Key28LaneCompressedKnowledgeSound` projects any run from a joint game for 1–64 runs on the same circuit.
     It assumes `V2Key28LaneFits`, `ReadyLayout`, `Assumption1`, closure and a simulator for each real strategy satisfying the opening bound and stage admission for the selected run.
     The result retains collision and broken-extraction terms.
     The caller still has to relate the aggregate messages and openings to the wire transcript.
   - `Key28.readyLayout_stock` proves the binary-index layout at `b = 4` using dynamic histogram placement (`Key28Schedule.placedLayout`, matching `crates/protogalattice/src/compress/layout.rs`).
     For `k` runs with `r` runs of at least two steps, `r` running claims precede `k` fresh claims, each on `2^24` witness cells, followed by aligned dynamic histogram slices (`countVars ((n − 1) · 384)`).
     `Key28.StockFits` requires both witness and inverse capacities on the selected stock row. `Key28.stockFits_batch` covers one run on `(26, 27)`, three on `(27, 28)`, and four on `(28, 28)`, or sixteen one-step runs on `(28, 28)`, for step counts up to 64.
   - `Key28PinnedMultiRunFileAcceptance` freezes the full kind-15 verifier (`Key28File.verifyStockRegisteredBits`) above the abstract `Key28File.VerifyOpening` callback, checked by both `nanoda` and Lean's default kernel (`formal/comparator/Trusted/V2Key28.lean`).
     It pins the exact 1,575 bytes of `crates/protogalattice/artifacts/key28.vk` (`Key28Transcript.key28Bytes`), the `[0..31]` seed, canonical kind-15 framing, dynamic stock row selection (`Key28Schedule.pick`), full Poseidon2 transcript replay (`Key28Transcript.replay`) using the circuit's `pp`, `S.rowVars = 4`, `Key28File.Passing` (24 fresh rounds, `ClaimCheck`/`FreshCheck`, main and key sum-checks), and the `verifyOpening` handoff (`Fin 3 → OpeningRequest` at `rowPoint 4 ω` and `sessionBytes`).
     The selected row fixes the layout and padding. Each running claim uses the bound 384 · (steps − 1).
     `Key28File.verifyStockRegisteredBits_witnesses` gives `RadixCompressSetup.Clear` under sound openings and `Key28File.Outside`.
     Both open claims use the stock verifier. Recovery requires one extractor per attacker across all submitted statements and proofs.

6. **Balanced base-7 arithmetic.**
   For a centered field value and candidate digit `|d| ≤ 3`, `Septenary.inv7_centre` proves that the signed product of `c − d` with `0x6DB6DB6DB6DB6DB7` modulo `2^64` has magnitude at most `(2^63 − 1)/7` exactly when 7 divides the difference. It then equals the quotient.
   For arbitrary `|c| ≤ 2^63 − 1`, `inv7_candidates` identifies the exceptional magnitude `|c − d| = 2^63 + 1`. The signed product passes there even though the integer difference is not divisible by 7.
   `septenary_step` proves quotient recovery for the selected balanced digit over this full input range. `septenary_balDigits` connects the step to the recursive encoding when the input fits the remaining digits.

## Measured Performance (`4 × 2` Compression)

Measured after the three causal main-sponge nonce absorbs in DR-041 on Linux x86_64 with Rust 1.99.1, default compiler flags (no `-C target-cpu`, fat LTO, `--test-threads=1`, `2026-12-22`), using the repository's existing pinned Akita dependencies with no local Akita patches or `Cargo.toml` changes (verifier at `LayerZero-Labs/akita@d50f700`, prover fork at `nicarq/akita@bee78ecd`, and schedules generated by stock `LayerZero-Labs/akita@d50f700`), comparing four two-step lane IVC runs (including real recursive `F'` steps with DR-041 bounded-nonce Q15 verification, full compressed final proof serialization, and compressed verification) on Lean-emitted `F'` packages.
The existing v1 benchmark (`crates/protogalattice/src/tests/compress_final.rs`) runs the `inverse` test application while the `key28` benchmarks (`crates/protogalattice/src/tests/key28_vectors.rs`) run the reference `chain` application; key commit, compression prove time, and peak RSS are dominated in both cases by `F'`'s witness width `m` and Akita's key polynomial size (`2^30` vs `2^28`).

| Metric (`4 × 2` lane IVC runs, default flags) | v1 `key30` (`κ = 17`, `m = 2^19`, base-3) | `key28` radix-7 recursive (`κ = 16`, `m = 2^18`, base-7) | `key28` radix-7 direct (`κ = 16`, `m = 2^18`, base-7) |
|---|---|---|---|
| Prover key commit | 2.1 s | 0.934 s (−56%) | 0.656 s (−69%) |
| 4 × 2 lane IVC recursive steps | 0.5 s | 0.901 s (+80%, includes Q15 nonce search on `chain`) | 0.667 s (+33%) |
| Compress prove | 3.86 s | 2.811 s (−27.2%) | 2.719 s (−29.6%) |
| Verify (cold) | 0.018 s | 0.020 s | 0.029 s |
| Peak RSS | 8.403 GiB (8,811,552 KiB) | 4.441 GiB (4,657,044 KiB, −47.1%) | 4.330 GiB (4,539,956 KiB, −48.5%) |
| Total serialized proof | 234,156 B | 228,565 B (−2.4%) | 226,660 B (−3.2%) |

Reproduce with:

```sh
cargo test --release --locked -p protogalattice --lib tests::key28_vectors::compress_key28_radix7_4x2_recursive_bench -- --ignored --exact --nocapture --test-threads=1
cargo test --release --locked -p protogalattice --lib tests::key28_vectors::compress_key28_radix7_4x2_direct_bench -- --ignored --exact --nocapture --test-threads=1
cargo test --release --locked -p protogalattice --lib tests::compress_final::compress_final_v1_four_two_step_runs -- --ignored --exact --nocapture --test-threads=1
```

Upstream Akita SIMD optimizations (which further narrow the remaining default-flag prove time on `key28`) are intentionally left out of scope so this change requires no edits to `Cargo.toml` or `Cargo.lock` beyond the existing pinned revisions (`LayerZero-Labs/akita@d50f700` for the verifier and schedules, `nicarq/akita@bee78ecd` for the prover).

## Cross-Language Verification

- Parameters and MSIS: `vectors/params/v2_key28.json`, `paper/checks/v2_security.py`, `paper/checks/akita_msis.py --proto-v2`.
- Step, codec, and rejection vectors: `vectors/lane_fs_key28/radix7_step.json`, `vectors/lane_fs_key28_check.py` (exercising the toy `log_m = 2` circuit for shared Lean/Rust folding-step and isolated rejection parity, while full-size `log_m = 18` parity covers `pp`, `F'` assembly, the golden base assignment, and Rust-generated recursive 5,856-byte proofs).
- `key28` `F'` package and golden assignment: `vectors/lane_package_key28/`, `vectors/lane_package_key28_check.py`.
- Multi-profile key binding, wire-kind, and full-size kind-15 replay vectors: `vectors/compression_v2_binding/binding.json`, `vectors/compression_v2_binding/kind15_key28_real.bin` + `.json` (a real 116,532-byte 2-step Rust `key28` kind-15 proof verified end-to-end by opt-in Rust `protogalattice::verify_lane_ivc_compressed_key28`, refused by default v1-only `verify_lane_ivc_compressed`, framing/hash/row-checked by `vectors/compression_v2_binding_check.py`, and replayed in Lean by `pgl-kind15-key28-vector` in `formal/scripts/kind15_key28_vector.lean` through `Key28File.replayRead`, Poseidon2 session, all 24+26+24 sum-check rounds, `ClaimCheck`, `FreshCheck`, `claimedSum`, `rowScale`, `key_weight`, `closed_part`, recomputed `matrix_part`, both terminal equalities, all three opening requests, and 11 isolated rejections; Akita opening verification stays in Rust).
- Rust conformance and adversarial tests: `crates/protogalattice/src/tests/key28_vectors.rs`, `crates/protogalattice/src/tests/compress_argument/binding_vectors.rs`, `crates/protogalattice/src/tests/lane_signed_encoding.rs`, and `crates/protogalattice/src/tests/compress.rs` (default-run SHA-256 digest pins for all six v2 `.aks` and four v2 `.vk` artifacts).

## Alternatives

- **Stay on balanced ternary (`b = 2`) at `κ = 16, m = 2^19` (`key29`):** avoids odd-radix base-7 encoding and keeps `gamma_inf = 8,192`, but only halves the Akita key polynomial (`2^30 → 2^29`) rather than shrinking it by 4× (`2^30 → 2^28`). Rejected in favor of base-7 (`b = 4`), which fits inside `F'`'s existing degree-7 gate and halves witness width (`m = 2^18`).
- **Replace v1 in place instead of adding a parallel profile:** would break byte compatibility with committed v1 keys, proofs, vectors, and all 514 v1 Lean status targets. Rejected to keep v1 completely unchanged and additive.
- **Expose `key28` through the default v1 verifier (`compress::verify` / `verify_lane_ivc_compressed`):** rejected while `key28`'s compressed security obligations remain open; default `compress::verify` and `verify_lane_ivc_compressed` stay v1-only, and callers explicitly opt into `key28` via `compress::verify_key28` / `protogalattice::verify_lane_ivc_compressed_key28` without adding a new Cargo feature flag.
