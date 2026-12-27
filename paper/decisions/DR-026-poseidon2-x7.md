# DR-026: SuperNeo's Poseidon2 instance, `x^7` at 8 + 22

Status: **Accepted** by the owner, 2026-11-14 ("yes, start the switch to x^7"). It amends DR-025 (α is no longer chosen per project), DR-019 (the row gains a fourth form) and DR-020 and DR-022 (v1's largest size is `2^22`). Every record that states a v1 number this one moves carries an "Amended by DR-026" sentence in its status: DR-002, DR-004 to DR-015, DR-017 to DR-020 and DR-022 to DR-025. **Amended by DR-027**, 2026-11-18: v1's step is DR-027's stacked step. The CCS, the row, the degree and `n = sν = 8` do not change. Each instance sends one combined claim, so the fold has `ν = 2` claim rows, not `(s + 1)·ν = 10`, and `t = 1`, not 4 (Lean `stackRows_eq_zero_iff`, `Params.v1.stackT`). `n` still fixes `s = 4`, hence 6 readings and `λ⃗ ∈ E^3` (Lean `Params.v1.stackReads`, `Params.v1.stackLam`). v1 drops DR-020's refresh, so the refresh's figures below no longer describe v1. The stacked light step meets `2^−120` at `2^22` with 239 units over `E` (Lean `V1StackKnowledgeErrors`), and the owner kept `2^22` as v1's largest size on 2026-11-17 (DR-027, "Dropping the refresh"). **Amended by DR-028**, 2026-11-18: v1's one size is `2^20`, where the stacked step spends 221 units over `E` (Lean `V1StackKnowledgeErrors`), so the figures below at `2^22` no longer describe v1. **Amended by DR-032**, 2026-11-23: the row keeps its fourth form `s⁷`, its 4 matrices and its degree 7, and drops the cubic factor. It is SuperNeo's `a·b − c + s⁷ = 0`, and its first term is `(1, [0, 1])`, not `(1, [0, 1, 1])`. An S-box is still one row.

The record marks where its claims come from, as DR-022 does: read, computed, inferred, measured or Lean. "Measured on the prototype" means the throwaway branch `proto-deg7`, which ran end to end with 59 proofs stubbed and is not merged.

## Problem

- **Two instances for one field.** DR-025 shared the round rule, the constants' generator and the diagonal with SuperNeo, and left α to each project. ProtogaLattice kept `x^3` at 8 + 43 and SuperNeo `x^7` at 8 + 22. The two projects then had two permutations to analyse and two sets of known answers.
- **DR-025 kept `x^3` for a cost that the row can remove.** v1's row was `a · b · b = c`, of degree 3. On it `x^7` takes two rows per S-box, 300 per permutation against 171 (computed, DR-025). A row with one seventh power takes one row per S-box, 150 per permutation.
- **The prototype measured no prove-time cost.** With SuperNeo's instance and a degree-7 row, a light step took 1.921 s against 1.979 s and a refresh step 13.291 s against 13.218 s, with overlapping ranges (measured on the prototype, 5 alternating runs of 66 steps at `2^20`, Apple M5 Pro).

## Decision

v1 uses SuperNeo's instance. The `x^3` instance and the degree-3 row are deleted. No second profile is kept.

| | DR-025 (v1 until now) | DR-026 |
|---|---|---|
| S-box | `x^3` | `x^7` |
| Rounds | 8 + 43 | 8 + 22 |
| Round constants | the reference's Grain LFSR for (8, 43), 171 | the reference's Grain LFSR for (8, 22), 150 |
| Diagonal, `M_4`, `M_E` | DR-025's | unchanged |
| Row | `a · b · b = c` | `a · b · b + s^7 = c` |
| Matrices and terms | 3, `[(1, [0, 1, 1]), (−1, [2])]` | 4, `[(1, [0, 1, 1]), (−1, [2]), (1, [3, 3, 3, 3, 3, 3, 3])]` |
| CCS degree | 3 | 7 |
| Claim rows per instance, `(s + 1)·ν` | 8 | 10 |
| Ring elements of `F`, `t` | 3 | 4 |
| Largest size | `2^23` | `2^22` |

- **The round rule is DR-025's.** For `x^7` the reference's rule gives 22 and the resultant bound needs 19, so 22, at `C_res2 = 2^141.77` (computed, `paper/checks/poseidon2_params.py`).
- **The known answer.** The permutation of `(0, 1, …, 15)` begins `0x6c19d75e3d73bf90, 0x06b1a0b06ce9921d`, and the SHA-256 of the 150 constants and the diagonal is `92cf8267…b8fc` (computed, `poseidon2_params.py`, which DR-025 already pinned for SuperNeo). SuperNeo computed the same SHA-256 from its own `scripts/poseidon2/params.json` on 2026-11-15, over the same 1,328 bytes, and its permutation of `(0, 1, …, 15)` begins with the same three words (read, SuperNeo's reply relayed by the owner). The permutation is shared and the sponge is not. SuperNeo's sponge pads with `10*`, and v1's is DR-008's duplex.
- **The row.** Every builder but one sets `s = 0` and keeps its meaning (Lean `Row.holds_cubic`). The S-box writes `0 · 0 · 0 + x^7 = y` (Lean `Row.pow7`, `Row.pow7_holds`). A permutation is 150 rows and 150 columns (Lean `permBlockFC_sized`).
- **Where the shape lives.** `Params.v1` holds `m = 2^22`, `n = s·ν = 8`, `ℓ_n = 22` and degree 7. The 10 rows and `t = 4` derive from it (Lean `v1_shape`). Since DR-027 (2026-11-18) v1's fold has DR-027's 2 rows, and `t = 1` derives from it (Lean `Params.v1.stackT`). The IVC's shape reads v1's words at `m = 2^ℓ₁` and overrides nothing else.

## What degree 7 costs

- **A position round sends 8 elements of `E`, not 4.** Its arity is `max(2b, 7 + 1) + 1 = 9` against 5 (Lean `v1_rounds`). A light fold proof is 15,232 bytes at `2^20` against 11,392, and a refresh proof 210,816 against 193,664 (Lean `V1ProofLen`, `V1RefreshSizes`).
- **The knowledge error spends 8 units per position round.** The 120-bit target is fixed: every knowledge error is at most `2^−120`.

| Size | Light step, units over `q²` | Light `Er` | Refresh step, units over `q²` | Refresh `Er` |
|---|---|---|---|---|
| `2^18` | 200 | `2^−120.36` | 214 | `2^−120.26` |
| `2^20` | 218 | `2^−120.23` | 232 | `2^−120.14` |
| `2^22` | 236 | `2^−120.12` | 250 | `2^−120.03` |
| `2^23` | 245 | `2^−120.06` | 259 | `2^−119.98` |

  The units are Lean's (`V1KnowledgeErrors`, `V1RefreshErrors`) and the exponents are computed (`paper/checks/refresh_security.py`). The light step adds 23 units over `5^64` and the refresh 37. At `2^23` the refresh's 259 units are above `2^−120` (Lean `V1RefreshErrors`), so **v1's largest size drops from `2^23` to `2^22`**. The emitted size stays `2^20`.
- **The extraction tree grows.** The light step's tree at `2^22` has `2^34 · 3 · 5^6 · 9^22 · 1000` leaves, between `2^129` and `2^130`, against `2^112.9` at `2^23` before (Lean `v1_treeSize`). It is the AFK22 extractor's expected number of prover calls. The tree route to Module-SIS then loses about 129 bits, more than the 122.70 of ADPS16's quantum model (inferred; `paper/errata.md`, ERR-PGL-015). v1's claim rests on the binding route, as before.
- **The binding route.** Its error is `236/q² + 23/5^64`, its threshold is below `23/(8 · 2^121)`, about `2^−119.49`, and its expected calls are below 347, against 269 (Lean `V1BindArithmetic`).
- **Module-SIS does not move.** No norm bound depends on `s`, `t`, `m` or the degree. The fold's bound stays 8,388,608, the chain's 16,777,216 and the refresh's 25,164,800 (Lean `v1_bounds`, `V1BoundedChain`). The target is 120 bits in ADPS16's quantum core-SVP model, and the refresh's instance gives 122.70 at κ = 18 and a key of `2^23` ring elements (computed, DR-024). v1's key now has `2^22`, and a solution on it pads to one on the wider key, so 122.70 is a lower bound (Lean `isMSISSolution_padZero`). The estimator was not run again.

## Sizes at `2^20`

| | DR-025 | DR-026 | Source |
|---|---|---|---|
| Rows per permutation | 171 | 150 | Lean `sboxCount_v1` |
| Poseidon2 calls, light verifier in F′ | 231 | 278 | Lean `mergedStepCalls`, evaluated |
| Poseidon2 calls, refresh step | 2,135 | 2,321 | Lean `refreshStepCalls_v1` |
| F′, rows | 128,666 | 135,363 | Lean `fprimeOn_v1_sized` |
| F′, columns | 128,594 | 135,291 | Lean `fprimeOn_v1_sized` |
| Refresh circuit, rows | 560,490 | 554,973 | Lean `refreshOn_v1_sized` |
| Refresh circuit, columns | 559,103 | 553,586 | Lean `refreshOn_v1_sized` |
| Light fold proof | 11,392 B | 15,232 B | Lean `proofLen`, evaluated |
| Refresh fold proof | 193,664 B | 210,816 B | Lean `refreshProofLen`, evaluated |
| Live columns, light and refresh, with the reference block | 133,421 and 586,714 | 140,769 and 583,512 | read, `vectors/ivc/ivc_v1.json` |
| Final proof after 66 steps | 368,762,261 B | 370,891,925 B | measured, `vectors/ivc/ivc_v1.json` |
| A block's room | 462,033 columns, 488,078 rows | 465,214 columns, 493,595 rows | Lean `v1Fits_iff_20` |

At v1's largest size the accumulator is 2,220 elements of `Z_q` at `2^22`, against 2,030 at `2^23`, and a light proof 15,488 bytes against 11,584 (Lean `v1_sizes`). The golden circuit of DR-009 has 150 S-boxes, 166 rows and 183 columns, and its proof is 9,088 bytes (Lean `Poseidon2CircuitV1`). The deferred boot's profile takes v1's shape, so its fold sends 28 ring elements and its 64-fold cycle is 1,673,728 bytes, and none of its bounds moves (Lean `V1BootNumbers`, `V1RepairedSizes`).

F′ grows by 5% because its verifier makes 47 more calls, for the longer round messages and the two more claim rows. The refresh circuit shrinks by 1% because its 2,321 calls cost 150 rows each (inferred from the table).

## Measured

Commit `fe93152`, Apple M5 Pro (Mac17,16, 18 cores, 64 GiB), release build of the `memory` example at `2^20`, 2026-11-15. No build ran beside it, and the 1-minute load average was 2.50 before the runs. The commands are DR-023's (DR-023, Measured). The left column is DR-024's record of commit `0a7a7a7`, measured on 2026-11-14 in another session, so a difference below the 7% spread between this record's two 66-step runs shows nothing.

```
                         DR-024 + DR-025 (0a7a7a7)   DR-026 (fe93152)
light step               2.056, 1.986 s              2.029, 1.902 s      median of steps 2 to 64
refresh step             13.51, 13.22 s              13.52, 13.23 s      step 66 of the count
finish                   8.93, 8.82 s                8.18, 7.84 s
setup                    not recorded                18.52, 18.62 s
66 steps, whole run      188.22, 183.80 s            177.75, 168.26 s
2 steps, whole run       38.92, 37.19 s              28.69, 29.15 s
max RSS (prover)         5,402.2 / 5,337.5 MiB       4,812.8 MiB (2 steps), 4,746.2 MiB (66 steps)
final proof, 2 steps     68,348,497 B                72,116,049 B
final proof, 66 steps    368,762,261 B               370,891,925 B
verify_ivc, 66 steps     2.766 s                     2.604 s             median of 3; 2.602 to 2.618
max RSS (verifier)       5,195.4 MiB                 4,407.2 MiB
```

- **The steps.** The light step and the refresh step do not move (computed from the two runs each).
- **`finish` and the whole run.** `finish` moves by −10% and the 66-step run by −7% (computed from the means). The 2-step run moves by −24%, about 9 s, and the prototype's setup figures below point at setup (inferred).
- **The final proof.** After 2 steps it grows by 3,767,552 bytes. The light circuit's 7,348 more live columns, at 512 bytes each, are 3,762,176 of them (computed). After 66 steps it grows by 2,129,664 bytes (computed).
- **The prototype agreed** (measured on the prototype, 5 alternating runs of 66 steps against the `x^3` build in one session). Light step 1.979 → 1.921 s, refresh step 13.218 → 13.291 s with overlapping ranges, finish 8.789 → 7.996 s, setup 25.66 → 18.54 s.

## Units

Each unit ended in a check that passed before the next was committed.

1. **This record.** Done 2026-11-14 in `4a3d1d8`.
2. **Lean.** The hash instance, the row, `compile`, v1's shape in `Params.v1`, the verifier circuits, every size, error and tree target, with the documents and ERR-PGL-015's v1 figures. Done 2026-11-15 in `6146734`. `lake build --wfail` passes (3,224 jobs), `check.sh` passes all 8 checks, `status.py --check` is current with only `propext`, `Classical.choice` and `Quot.sound` on all 412 targets, and `doc_names.py` passes on 33 documents.
3. **Emitter and vectors.** Every family and both packages emitted again, and the vector checkers. Done 2026-11-15 in `a5f7747`. `package_check.py --pack`, `fs_check.py`, `run_check.py`, `refresh_check.py`, `golden_check.py`, `rq_check.py` and `circuit_check.py` pass. The three-matrix vector applications keep `n = 6` in their words.
4. **Rust.** `pgl-hash`, `ccs::cubic` (`ccs::row` since unit 7) with the four forms and the terms, the `pow7` gate, the two-matrix kind `Pow7`, the tests, the fuzz targets and the IVC vectors. Done 2026-11-15 in `9af2f42`. `cargo test --offline --workspace`, the ignored IVC tests in release, the IVC vectors regenerated unchanged with `ivc_check.py` (32 cases), clippy, the timing crate, both wasm checks, the 1.88.0 check, the 7 fuzz targets for 60 s each and `cargo deny check` pass. `manifest.py` matches 40 files.
5. **Paper checks.** Done 2026-11-15 in `fe93152`. All 14 scripts that CI runs and `build_errata.py --check` pass.
6. **Measurements.** Done 2026-11-15, in the commit that adds this section.
7. **Leftovers.** Done 2026-11-15.
   - `AUDIT.md` and `crates/DESIGN-HISTORY.md` state this record's measured figures, and AUDIT's figures for CI's jobs were measured again at `e42356a` (`1748f2a`).
   - `merged_costs.py` and `recursion_costs.py` price v1's step and no earlier one. Unit 5 had priced DR-010's step, DR-015's alternatives, DR-006's option (B) and the deleted run package again at this record's shape. Those figures are withdrawn and no record states them. DR-006, DR-010, DR-012, DR-014, DR-015 and `paper/recursion-costs.md` state their tables as computed at their dates, and name the commit whose scripts print them. All 14 scripts that CI runs and `build_errata.py --check` pass.
   - Rust's row kind `Cubic` is `Row`, Lean's name for the row, and `ccs::cubic` is `ccs::row`. The row has had degree 7 since this record. No package or vector file holds the name, so no vector changed. `paper/checks/cubic_security.py` is `paper/checks/step_security.py`, with the same content.

## Open

- SuperNeo publishes its own vector for the instance. `poseidon2_params.py` pins the digest and the first two outputs computed here. The two projects compare them when SuperNeo's vector is published.
