# DR-025: The Poseidon2 rule shared with SuperNeo

Status: **Accepted** by the owner, 2026-11-14 ("Yes, approve"), as a parameter shared with SuperNeo, the sister project, which adopts the same instance (SuperNeo's reply of 2026-11-14, relayed by the owner). It amends DR-008 and DR-022 (the instance). The Module-SIS target was agreed the same day, 120 bits in ADPS16's quantum core-SVP model (DR-024). All three units are done, 2026-11-14 (Units, Measured). **Amended** the same day: SuperNeo measured `x^3` at 5.7% slower per step in its degree-7 F′ (read, SuperNeo's message of 2026-11-14, relayed by the owner), and both projects agreed to share the rule and the generator, with α chosen per project ("shared rule and generator, alpha per project", SuperNeo's reply relayed by the owner). ProtogaLattice keeps `x^3` at 8 + 43, and SuperNeo returns to `x^7` at 8 + 22. v1's instance does not change. **Amended by DR-026**, 2026-11-14: the owner chose SuperNeo's instance for v1 too ("yes, start the switch to x^7"), so α is no longer chosen per project. DR-026's units 2 to 5 have replaced the `x^3` instance in Lean, the vectors, Rust and the paper checks, so this record's body describes v1 before DR-026.

The record marks where its claims come from, as DR-022 does: read, computed, inferred, measured or Lean.

## Problem

- **Two instances for one field.** DR-022 took `x^3` with 8 full and 42 partial rounds, the reference's Grain constants and the reference's random diagonal (Grain draw 25). SuperNeo took `x^7` with 8 + 22 rounds, SHAKE128 constants and a small-integer diagonal (read, PR 266 `decisions/poseidon2-p64-instance.md`).
- **42 rounds sit just under a newer bound.** ePrint 2026/1905 (Bak and Hostettler) gives a conservative designer bound for its bivariate resultant attack, `C_res2 = d^(2.5(R_F − 1) + 1.5 R_P)` (read, section 6). For `x^3` at `R_F = 8` it is `2^127.6` at 42 partial rounds and `2^130.0` at 43 (computed). Its best actual attack at `R_P = 41` costs `2^151` (read, Table 2).
- **The diagonal is shared for alignment, not for speed.** DR-022's random diagonal has full-size entries, so each partial round multiplies 16 lanes by them, 672 multiplications per permutation at 42 rounds (computed). Small integers are cheap, and the Poseidon2 paper advises them (ePrint 2023/323, section 5.2, read). This record first called the random diagonal slow natively. Unit 2 measured no native difference in `pgl-hash`. DR-022's instance takes a median of 1,795 ns per permutation, and the shared instance, with one round more, 1,822 ns (measured; Measured). v1 takes SuperNeo's diagonal so that both projects use one diagonal.

## Decision

| | DR-022 | DR-025, ProtogaLattice | DR-025, SuperNeo |
|---|---|---|---|
| S-box | `x^3` | `x^3` | `x^7` |
| Rounds | 8 + 42 | 8 + 43 | 8 + 22 |
| Round constants | the reference's Grain LFSR for (8, 42) | the reference's Grain LFSR for (8, 43) | the reference's Grain LFSR for (8, 22) |
| Internal diagonal `d` (`y_i = Σ_j x_j + d_i x_i`) | Grain draw 25 | `[1, 2, −2, 3, −3, 4, −4, −5, 6, −6, 7, −7, 8, −8, 9, −9]` | the same |
| `M_4`, `M_E` | Plonky3's `circ(2, 3, 1, 1)`, `circ(2 M_4, M_4, …)` | unchanged | unchanged |

- **The round rule.** `R_P` is the larger of the reference's rule with its margin and the smallest `R_P` with `C_res2 ≥ 2^128` at `R_F = 8`. For `x^3` these are 42 and 43, so 43, at `2^129.97` (`2^127.59` at 42). For `x^7` they are 22 and 19, so 22, at `2^141.77` (computed, `paper/checks/poseidon2_params.py`).
- **α per project.** Neither project verifies the other's proofs or recomputes the other's transcripts, and the transcripts already differ, so one permutation would buy only one cryptanalysis target. Each S-box fits its own F′. v1's rows are degree 3, so `x^3` is 171 rows per permutation and `x^7` would be 300 (computed, DR-019). SuperNeo's gate is degree 7, so `x^7` is 150 rows and `x^3` 171, and SuperNeo measured `x^3` 5.7% slower per step (read).
- **The diagonal.** It passes the reference's conditions, the irreducible minimal polynomials of `M_I^k` for `k ≤ 2t` and the subspace-trail checks for `k ≤ 4t` (computed by the review of PR 266). `poseidon2_params.py` asserts them since unit 1, with an invertible `M_I` and distinct entries of `d + 1` outside `{0, 1}` (computed).
- **Cost.** F′ spends 171 rows per permutation instead of 170, one row per S-box (computed, `poseidon2_params.py`; DR-019). A step's hashing is 97,983 rows instead of 97,410 (computed).
- **The known answer.** The permutation of `(0, 1, …, 15)` begins `0x38a59e67e70fc72b`, and the SHA-256 of the 171 constants and the diagonal is `bf5bd35d…22fe27` (computed, `poseidon2_params.py`). `vectors/poseidon2/v1.json` holds all 16 outputs, and Lean (`tests/Exec/ExecPoseidon2.lean`) and `pgl-hash` reproduce them. For SuperNeo's instance the permutation of `(0, 1, …, 15)` begins `0x6c19d75e3d73bf90, 0x06b1a0b06ce9921d`, and the SHA-256 of its 150 constants and the diagonal is `92cf8267…b8fc` (computed). `poseidon2_params.py` pins both, so each project checks the other's published vector.

## Units

1. **Lean and checks.** `Implementation/Transcript/Hash/Poseidon2.lean`'s `v1` at (8, 43) with the shared diagonal, `poseidon2_params.py`'s rule and pins, F′'s Poseidon2 gadget and sizes, the regenerated packages and vectors, and every Python checker. Done 2026-11-14 in `8377241`, `383eba4`, `9776c2d`, `fe09e73`, `fff46f1` and `28e061c`. With DR-024's children, F′ at `2^20` has 128,666 rows and 128,594 columns and the refresh circuit 560,490 and 559,103 (Lean `fprimeOn_v1_sized`, `refreshOn_v1_sized`). `grainDiagonal` and its check are deleted.
2. **Rust.** `pgl-hash`'s constants and diagonal, the vectors reproduced, and the IVC vectors with `ivc_check.py`. Done 2026-11-14 in `81b79e7`, `bfc345b`, `f52c2f0` and `0a7a7a7`. The IVC vectors are at both shared parameters, with live columns 133,421 and 586,714 and a 66-step final proof of 368,762,261 bytes, and `ivc_check.py` gives each of the 32 cases its reason (read, `vectors/ivc/ivc_v1.json`).
3. **Documents and measurements.** Done 2026-11-14, with DR-024's unit 4, in `d001305`, `d993a6e`, `b47f7b8`, `2aac2b1`, `2f1e14b`, `5372ed2`, `37fab63` and `14be342`, and the two records' own update (DR-024, Units).

## Measured

- **The native permutation** (measured by unit 2, 7 alternating runs of 2 M permutations, release, fat LTO). DR-022's instance takes a median of 1,795 ns (1,719 to 1,830) and the shared instance 1,822 ns, no measurable difference. A signed small-integer multiply in the internal layer took 2,535 ns, 37% slower, since the internal layer stopped unrolling, and it was not kept.
- **The IVC at `2^20`.** DR-024's Measured section gives the runs at `0a7a7a7`, which carry both records' changes. The 2-step final proof grows from 68,052,561 to 68,348,497 bytes, by 295,936 = `512 · 578` (computed), since the light circuit has 578 more live columns, 133,421 against 132,843, one more S-box column for each Poseidon2 call (inferred).
- **`pgl-package`** wrote both packages in 669 seconds at a peak resident set of 10.85 GB, one run beside `doc_names.py` (measured, unit 1). DR-023's 779 seconds at 12.18 GB ran under other concurrent load, so the two runs are not comparable.
