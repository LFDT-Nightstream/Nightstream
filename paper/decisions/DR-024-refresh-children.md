# DR-024: 14 refresh children, shared with SuperNeo

Status: **Superseded by DR-027** for v1, 2026-11-18: v1 drops DR-020's refresh (DR-027, "Dropping the refresh"), so its 14 children no longer concern ProtogaLattice. The choice stays SuperNeo's, whose `k_rho` is 14 and which keeps its own refresh. v1's hardest Module-SIS instance is now the light chain's, at 16,777,216, where κ = 18 gives 128.00 bits in ADPS16 quantum on a key of `2^23` (computed, DR-027), against the refresh's 122.70 below. Before that: **Accepted** by the owner, 2026-11-14 ("yes agreed on k_rho 14"), as a parameter shared with SuperNeo, the sister project, whose `k_rho` is the same count. It amends DR-020 (the refresh's `K`). The other joint parameters stay as they are until both projects agree: Poseidon2's rounds, constants and diagonal, and the Module-SIS target. All four units are done, 2026-11-14 (Units, Measured). **Amended by DR-025**, 2026-11-14: Poseidon2's rounds, constants and diagonal are shared too, so only the Module-SIS target waited. **Amended** 2026-11-14: the Module-SIS target shared with SuperNeo is 120 bits in ADPS16's quantum core-SVP model, with the default model's figure reported beside it. The owner left it to the two projects ("this doesnt seem lke a question for me?") and confirmed the record ("yes, record the target"). The refresh's instance is v1's hardest and gives 122.70 bits there at κ = 18 with 14 children, and SuperNeo's chain gives 127.20 (computed, DR-024, Measured). **Amended by DR-026**, 2026-11-14: v1's largest size is `2^22`, where the refresh's error is `250/q² + 37/5^64`, `2^−120.03` (Lean `V1RefreshErrors`; computed, `refresh_security.py`). A refresh proof is 210,560 bytes at `2^18` and 211,072 at `2^22` (Lean `V1RefreshSizes`). The refresh circuit has 583,512 live columns at `2^20`, and the final proof is 370,891,925 bytes after 66 steps (read, `vectors/ivc/ivc_v1.json`). The 14 children and the bounds do not change. The Module-SIS figures stay as computed at a key of `2^23` ring elements, and they bound v1's key of `2^22` from below (Lean `MSISPadWidth`).

The record marks where its claims come from, as DR-022 does: read, computed, inferred, measured or Lean.

## Problem

- **15 children were sized at `T = 336`.** A refresh splits a slot's witness into `K` children of base 2, so the children hold at most `2^K − 1`. They must hold the deepest slot, `accBound 64 = (K + 1 + 64)·T` (DR-020, section 3). At `T = 336`, 15 is the fewest, and DR-020 says so.
- **At `T = 128` (DR-022), 14 suffice.** `(14 + 1 + 64)·128 = 10,112 ≤ 2^14 − 1 = 16,383`, while 13 give `9,984 > 8,191` (Lean `V1RefreshNumbers`).
- **The refresh's norm sets v1's hardest Module-SIS instance.** Its bound is `8T(2^K − 1 + 64T)`. At `K = 15` it is 41,942,016, which gives 155.40 bits by the default model, 128.19 in ADPS16 classical and 116.34 in ADPS16 quantum at κ = 18 and `m = 2^23` (computed, DR-022).
- **SuperNeo uses 16** (`k_rho = 16`, `B = 2^16`; read, PR 266 `SPEC.md`). The two projects share parameters where they can (the owner, 2026-11-13).

## Decision

`K = 14`. A refresh splits the slot's witness into 14 children of base 2 and folds them with the fresh instance, 15 inputs, onto the zero accumulator (DR-020, section 3, with 14 in place of 15).

| At κ = 18, `m = 2^23` | `K = 15` | `K = 14` |
|---|---|---|
| `accBound 64` | 10,240 | 10,112 |
| Refresh MSIS bound `8T(2^K − 1 + 64T)` | 41,942,016 | 25,164,800 |
| Default model | 155.40 bits | 162.10 bits |
| ADPS16 classical | 128.19 bits | 135.20 bits |
| ADPS16 quantum | 116.34 bits | 122.70 bits |

The bits are the lattice estimator's at commit `3e48ef4` (computed, `paper/checks/msis_estimates.json`, rerun by unit 2), and `paper/checks/msis_cost.py` reproduces them to 0.01 bit. With 14 children v1 passes 120 bits in all three models at κ = 18 (computed). Each refresh proof carries one child fewer, 18 · 512 bytes of commitment and 8 · 512 of claims, so it is 193,536 bytes at `2^18` against 206,848 (Lean `V1RefreshSizes`). The depth cap must stay at most `⌊16,383/128⌋ − 15 = 112` (computed). It is 64.

With 14 children, κ = 17 gives 152.01 bits by the default model and 124.68 in ADPS16 classical, but 113.16 in ADPS16 quantum (computed, the same estimator run). κ stays 18.

## Units

Each unit ends in a check that passes, and the next starts only after it does.

1. **Lean.** `refreshK = 14`, the refresh's bounds and errors (`V1RefreshNumbers`, `V1RefreshErrors`, `V1BoundedChain`), the refresh circuit and its sizes. The check is `lake build --wfail`, `check.sh` and `doc_names.py`. Done 2026-11-14 in `5f97b81`. The chain's running bound is `16,383 + (64 − d)·128`, at most 24,575, and its largest Module-SIS bound is `8T · 24,575 = 25,164,800` at a refresh node, with 18,775,296 at a light node (Lean `V1BoundedChain`). The refresh's error is `167/q² + 32/5^64` at `2^23` (Lean `V1RefreshErrors`).
2. **Exports and checks.** The refresh vectors and both packages, `refresh_security.py`, `msis_estimates.py` (the refresh group, with the estimator), `msis_cost.py`'s table and the vector checkers. Done 2026-11-14 in `32d46a9` and `a5d0e26`. The estimator reran the 12 instances at the refresh's bound, and the other 13 came back unchanged. `refresh_check.py` passes at `K = 14` and fails at 15.
3. **Rust.** `REFRESH_K = 14`, the vectors reproduced, and the IVC vectors with `ivc_check.py`. Done 2026-11-14 in `bf711c1`, and the IVC vectors with DR-025's unit 2 in `0a7a7a7`.
4. **Documents and measurements.** DR-020's amendment, SPEC, AUDIT, README, DESIGN and the refresh step's time at `2^20`. Done 2026-11-14, with DR-025's unit 3, in `d001305`, `d993a6e`, `b47f7b8`, `2aac2b1`, `2f1e14b`, `5372ed2`, `37fab63` and `14be342`, and the two records' own update. DR-008's body, `paper/recursion-costs.md`, `SPEC.md`, `AUDIT.md`, `TRUST.md`, `README.md`, `crates/DESIGN.md` and `vectors/README.md` carry the current numbers, and DR-002, DR-004, DR-009, DR-014, DR-017, DR-018, DR-019, DR-020, DR-022 and DR-023 each record an amendment. `doc_names.py`, `check.sh` (with `spec.py`) and `status.py --check` pass. `paper/checks/refresh_toys.py`'s part 5 still runs its scheduler at `T = 336` and `K = 15`, DR-012's profile, since this unit changes no check script.

## Measured

Commit `0a7a7a7`, with DR-025's Poseidon2 instance, Apple M5 Pro (Mac17,16, 18 cores, 64 GiB), release build of the `memory` example, 2026-11-14. No other process used the CPU (checked with `ps`), and the 1-minute load average was 7.27 before the runs, falling from the previous unit's jobs. The commands are DR-023's (DR-023, Measured).

```
                         DR-023 (9d63f86)      DR-024 + DR-025 (0a7a7a7)
light step               2.103, 1.967 s        2.056, 1.986 s     median of steps 2 to 64
refresh step             14.52, 13.94 s        13.51, 13.22 s     step 66 of the count
finish                   9.47, 9.28 s          8.93, 8.82 s
66 steps, whole run      196.19, 185.51 s      188.22, 183.80 s
2 steps, whole run       41.24, 40.81 s        38.92, 37.19 s
max RSS (prover)         5,564.2 / 5,499.9 MiB 5,402.2 MiB (2 steps), 5,337.5 MiB (66 steps)
final proof, 2 steps     68,052,561 B          68,348,497 B
final proof, 66 steps    384,135,573 B         368,762,261 B
verify_ivc, 66 steps     2.880 s               2.766 s            median of 3; 2.734 to 2.769
max RSS (verifier)       5,403.8 MiB           5,195.4 MiB
```

- **The refresh step.** It moves by −6%, from a two-run mean of 14.23 s to 13.37 s, more than its 2% run-to-run spread (computed). One child fewer is one commitment fewer of 15 (inferred).
- **`finish` and the verifier.** `finish` moves by −5%, in line with the refresh circuit's 5.0% fewer live columns, which the fold into slot 1 follows (inferred). `ivc::verify_ivc` moves by −4%, as the 66-step proof does (inferred).
- **The rest.** The light step (−1%) and the whole 66-step run (−3%) move by less than their spread. The 2-step run moves by −7%, and these runs do not show why (computed from the means).
- **The final proof.** After 66 steps it shrinks by 15,373,312 bytes, `512 · 30,026`, since the refresh circuit has 586,714 live columns against 617,318 (computed; `vectors/ivc/ivc_v1.json`). After 2 steps it grows with DR-025's 43rd round (DR-025, Measured).
- **The estimator for both projects** (computed 2026-11-14, commit `3e48ef4`). SuperNeo's chain norm at `k_rho = 14`, κ = 18 and `2^28` gives 166.84 bits by the default model, 140.16 in ADPS16 classical and 127.20 in ADPS16 quantum, at block size 480. ProtogaLattice's refresh norm at `K = 14` and `2^29`, v1's `2^23` ring elements of 64 coefficients, gives 162.10, 135.20 and 122.70, at block size 463.
