# DR-031: Module-SIS rank κ = 16

Status: **Accepted** by the owner, 2026-11-20 ("go with κ = 16"). It amends DR-022 (κ was 18), DR-027 (the accumulator's size) and DR-028 (the key polynomial, its schedules and the runs one argument takes), and each of them carries an "Amended by DR-031" note. The derivation, the units and the measurements below are Claude's.

**Amended by DR-030**, 2026-11-21, the owner's acceptance of that day ("yes accept DR-030, start H2 through H7"). v1's κ is 17, the smallest rank at 120 bits on the key of 2^21 ring elements that DR-030's steps need, 127.20 bits in ADPS16 quantum against 116.60 at κ = 16 (computed there). Lean, the vectors and Rust follow as DR-030's units H2 to H6 land. They landed on 2026-11-22. The extra row costs the compression one run. At κ = 17 one argument takes up to 128 runs at 2^−120, where κ = 16 allowed 129. 128 runs give 2^−120.0056 and 129 give 2^−119.9944 (computed from Lean's formula, `CompressLaneError`, whose bound holds for at most 128 runs and fails from 129).

**Amended by DR-033**, 2026-11-23, items 5 and 6, which the owner accepted ("yes to whatever u recommend"). Since item 6 a run of several steps has two claims, a running and a fresh one, and one argument takes up to 64 runs, 128 claims (Lean, `V1LaneFinalKnowledge`). At v1's key of 2^19 ring elements, item 5, 64 runs of several steps give 2^−120.02 (computed). κ stays 17. At 2^19 κ = 16 would also meet 120 bits, with 126.14 bits on the chain bound (computed, DR-033), and this record does not take it.

The record marks where its claims come from, as DR-028 does. "Lean" means a theorem or target on branch `kappa-16` proves it, on `propext`, `Classical.choice` and `Quot.sound` only. "Computed" means a script in `paper/checks` or arithmetic on stated numbers. "Measured" means a run on the owner's Mac mini (Apple M5 Pro, 18 cores, 64 GiB) on 2026-11-20. "Read" means the cited code says it. For SuperNeo, "read" means its code at `e57744b`, the commit Starstream pins.

## The decision in one picture

```
                         κ = 18 (DR-022)            κ = 16 (this record)
Module-SIS, chain bound  143.10 bits quantum        121.37 bits quantum        on v1's key of 2^20
key elements a column    19                         17                         κ rows and the mask
commitment products      36 a column                32 a column
accumulator              1,540 elements             1,412 elements
F′ at 2^20               94,077 × 94,148            88,491 × 88,562            columns × rows
room for a block         951,053 × 954,420          956,895 × 960,006
Akita's key polynomial   31 variables (18 → 32)     30 variables (16 rows)
a bits fold              2.104 s                    1.990 s                    medians, measured
compressed proof         112,944 B                  110,115 B                  vectors/compressed
```

## Problem

DR-022 sized κ = 18 for a key of `2^22` to `2^23` ring elements. DR-028 then made `2^20` v1's one size, so the key shrank to `2^20` ring elements, and κ stayed 18 because the rank was joint with SuperNeo. On 2026-11-19 the owner allowed v1 to differ from SuperNeo when the numbers justify it.

The rank sets the commitment's cost. A fold derives κ + 1 key elements a live column with SHAKE128, κ rows and the blinding mask, and takes 2κ ring products a column. The commitment was about 1.45 s of a 2.04 s `bits` fold before this record (measured, `crates/DESIGN.md`, "The commitment's word products in tiles"). κ also sets the accumulator, F′'s hashing of it and of the fresh commitment, and Akita's key polynomial.

## Decision

### 1. The target and the convention

The target is DR-012's 120 bits. Each Module-SIS instance is ℓ∞ MSIS with bound `β∞` on κN rows and mN columns over `F_q`, estimated as SIS in the ℓ2 norm with the bound `β∞ √(mN)` over the whole width, as `paper/checks/msis_estimates.py` does. Every solution of the ℓ∞ problem is one of that problem, so its cost bounds the ℓ∞ problem's from below. The estimates come from the lattice estimator at `3e48ef4` with Sage 10.9 under three cost models, the estimator's default, ADPS16 classical and ADPS16 quantum. Quantum core-SVP is the binding model and SuperNeo's choice (DR-024).

### 2. Every instance at κ = 16

v1's key has `m = 2^20` ring elements of `N = 64` coefficients over `q = 2^64 − 59` (Lean `V1MSIS`). The bounds come from Lean (`v1_bounds`, `v1_bindMSIS`, `V1StackFoldChain`), and the bits from the estimator (computed, `msis_estimates.json`, which `msis_cost.py` reproduces in CI to 0.01 bit).

| Instance | ℓ∞ bound | Default | ADPS16 classical | ADPS16 quantum |
|---|---|---|---|---|
| The chain, `16 L T² B`, the largest | 16,777,216 | 160.60 | 133.74 | 121.37 |
| A run's first node, `6T(γ + 63TB)` | 12,484,608 | 164.79 | 138.12 | 125.35 |
| The fold, `8Tγ` | 8,388,608 | 170.65 | 144.25 | 130.91 |
| The binding route, `6Tγ` | 6,291,456 | 175.39 | 149.21 | 135.42 |

Every instance clears 120 bits in all three models. The chain is the tightest, at 1.37 bits above the target in the quantum model.

The compression adds no instance at κ. Its Ajtai key is v1's key, and the final check it proves opens that key at `‖w‖∞ ≤ 8,192`, inside the chain's bound (Lean `CompressStackDecide`). Akita prices its own instances at its 169-bit policy, which κ does not enter (read, DR-028 section 3).

### 3. Why 16 and not another rank

On v1's key κ = 16 is the smallest rank at 120 bits in all three models. The smallest rank is 13 in the default model, 15 in ADPS16 classical and 16 in ADPS16 quantum. κ = 15 gives 110.51 bits in the quantum model and misses the target. κ = 17 gives 132.24 bits and costs one more key element and two more products a column (computed, `v1_security.py`).

### 4. The limits κ = 16 sets

- **The run's length.** The chain's bound grows with `L`. At κ = 16 it clears 120 bits in the quantum model up to `L = 70`, with 120.05 bits there and 119.78 at `L = 71` (computed with the lattice estimator through msis_estimates.py's estimate). v1's `L` is 64.
- **The key's width.** A solution on v1's key pads to one on any wider key that it begins (Lean `MSISPadWidth`), so a wider key is never harder. At `2^21` ring elements κ = 16 gives 116.60 bits in the quantum model (computed, `msis_estimates.json`). At κ = 16 a step's key must stay at or below `2^20` ring elements. A larger step needs a larger κ.

### 5. SuperNeo stays at 18

SuperNeo keeps κ = 18 with a key of `2^30` (read, `crates/neo-params/src/lib.rs`, its profile nightstream_p64_k14). Deviating from SuperNeo is allowed, the owner's rule of 2026-11-19.

### 6. What changes

The sizes at v1 before and after, from Lean unless marked.

| Quantity | κ = 18 | κ = 16 |
|---|---|---|
| Parameter words | `q, 64, 18, 2^20, 8, 1, 1, 2, 64, 1, 2, 128` | `q, 64, 16, 2^20, …` |
| Accumulator (`V1StackSizes`) | 1,540 elements | 1,412 elements |
| A fold's commitments, 2κ ring elements | 18,432 B | 16,384 B |
| A step's proof (`V1StackProofLen`) | 5,696 B | 5,696 B |
| The step's sponge calls and the digest's (`V1StackSpongeCalls`) | 178 and 129 | 168 and 118 |
| The stacked verifier in F′ (`StackVerifierV1`) | 53,228 × 53,282 | 51,070 × 51,124 |
| F′ at `2^20` (`StackFPrimeSized`) | 94,077 × 94,148 | 88,491 × 88,562 |
| F′'s inputs (`StackFPrimeV1`) | 3,437 columns | 3,181 columns |
| A block's room (`StackFPrimeV1`) | 951,053 columns, 954,420 rows | 956,895 columns, 960,006 rows |
| The reference run's final proof (measured, `vectors/ivc/`) | 50,035,877 B | 47,042,725 B |
| Its compressed proof (measured, `vectors/compressed/`) | 112,944 B | 110,115 B |
| Three runs in one argument (measured, the release test compress_final_v1_three_runs) | 178,142 B | 172,001 B |
| Akita's key polynomial | `6 + 20 + 5 = 31` variables | `6 + 20 + 4 = 30` variables |
| A run's ring equations, κ + 1 + s | 23 | 21 |
| One run's argument error (`CompressStackError`) | `2^−121.08` | `2^−121.11` |
| Runs one argument takes at 120 bits (`CompressStackError`) | 128 | 129 |

The step's proof holds no commitment, so it keeps its size. The uncompressed final proof loses about 3 MB because its witness holds F′'s columns, 5,842 fewer live columns of 512 bytes each.

The key polynomial puts 6 lane variables, 20 block variables and the rows' variables in that order. At κ = 18 the 18 rows were padded to 32, and at κ = 16 the 16 rows need no padding (Lean `CompressSetup.premises_v1` at `rowVars = 4`). Akita's schedules follow the key. Akita's planner at `d50f700` wrote key30_v28.aks, key30_v29.aks and key30_v30.aks for one to four runs, and key19.aks for the tests' key of 512 blocks, in 203 s, 159 s, 520 s and 286 s (measured), by DR-028's procedure. The pinned verification keys key30.vk and key19.vk are the keys of DR-011's seed, 2,073 and 552 bytes, and the ignored release test rebuilds the first and verifies an opening under it.

The argument's ring equations fall by two, so its error falls by `2/q²` and one argument takes 129 runs at the target. At 130 runs the error exceeds `2^−120` (Lean `error_gt_v1`).

### 7. Lean

`Params.v1` sets κ := 16. Every v1 theorem that states a number κ moves was recomputed and the build checks each. F′ was regenerated from Lean.

- **The profile and the bounds.** `v1_words`, `v1_sizes`, `v1_msis`, `v1_bindMSIS` and the deferred boot's sizes and instances.
- **The circuit.** The stacked IVC at v1 is `StackIVC … 16 …` in `v1StackBase`, `v1StackIVC`, `v1Runs` and the package's exporter. `stackStepCalls_v1`, `stackVerifier_v1_sized`, `stackFPrime_v1_sized`, `stackInSlot_width_v1` and `v1StackFits_room` state the new sizes. `lake exe pgl-stack-package` regenerated `vectors/stack_package/`, which Rust loads.
- **The transcript.** The tags and samples of `tests/Exec/ExecDuplex.lean` and `tests/Exec/ExecStackStep.lean` are `paper/checks/poseidon2_params.py`'s, recomputed at κ = 16 by that independent implementation, and Lean's own computation matches them.
- **The compression.** `error_le_v1`, `error_gt_v1`, `v1_error_129` and `v1_error_4` hold at κ = 16, and `V1StackFinalKnowledge` takes up to 129 runs with the key's rows in 4 variables.
- 48 targets' fingerprints moved (`formal/STATUS.md`). Every target still rests on `propext`, `Classical.choice` and `Quot.sound` only.

## Measured

`examples/full_step.rs` ran BASE `7cf9457` at κ = 18 against this record's tree, in five alternated pairs for each block, with the same block on both sides (BASE's room, 7,372 words for `bits`). Each run has three folds, and a run's fold is their mean. The 1-minute load averages were 3.2 to 17.7, and the Lima VM used about one core but for the last `toy` pair.

| Phase | `bits`, κ = 18 | `bits`, κ = 16 | `toy`, κ = 18 | `toy`, κ = 16 |
|---|---|---|---|---|
| a fold, median | 2.104 s | 1.990 s | 0.264 s | 0.240 s |
| the prover key, median | 2.86 s | 2.62 s | 2.83 s | 2.61 s |
| compression alone, median | 5.81 s | 5.56 s | 5.62 s | 5.26 s |
| verification, median | 0.112 s | 0.112 s | 0.037 s | 0.038 s |
| peak footprint | 22.6 GB | 21.0 GB | 22.4 GB | 20.9 GB |
| final proof, compressed | 112,960 B | 110,163 B | 113,018 B | 110,181 B |

- **A `bits` fold.** It was 0.060 to 0.186 s shorter in four pairs. In the fifth the κ = 16 run's folds took 2.681 s at a load of 15.3 with the VM at one core, and nothing seen explains it. Every pair's run retired 261 to 262 billion fewer instructions. The prediction was 0.14 to 0.17 s, 11% of the commitment's 1.45 s.
- **A `toy` fold.** It was 0.021 to 0.030 s shorter in the four pairs the VM left at one core, and 0.132 s in the fifth, whose κ = 18 run had the VM at 7.8 cores. The prediction was 0.014 s, too small for whole folds to resolve. The commitment's share predicted that much, and F′'s 6% fewer columns, most of a `toy` fold's work, add about as much again (inferred).
- **The prover key** was 0.03 to 0.54 s shorter in every pair, about 8%. The prediction was about 1 s, from DR-028's harness of random keys at 30 and 31 variables. The 14 padding rows at κ = 18 were zeros and cost little, so the saving follows the 18 to 16 rows of cells (inferred).
- **Compression** was 0.30 to 0.48 s shorter in every `toy` pair and in four `bits` pairs, and the peak footprint fell by 1.6 GB, against a predicted 18 to 20 GB.

The proofs are 2,797 to 2,837 bytes smaller compressed and 2,993,152 bytes smaller uncompressed (measured).

**The transaction example.** DR-028's unit C9 procedure, `crates/protogalattice/examples/transaction/check.py`, ran once on the κ = 16 tree. Each run's compressed proof is 110,102 to 110,181 bytes, and the three runs share one of 172,001 bytes, against 330,453 for the three alone. The node verifies the shared proof in 91 ms and each run's in 31 to 40 ms, and rejects the shared proof with one byte flipped. The client's maximum resident set was 20.3 GB and the node's 1.3 GB. The shared compression took 23.1 s in this one run with no κ = 18 run beside it, so it is not a comparison (measured). The commitment cannot change by more than its 11% of products and key elements, so a `bits` fold stays near 2 s.

## Alternatives

- **κ = 17.** 132.24 bits in the quantum model on v1's key, with room for `2^21` (127.20 bits). It keeps half the saving (computed).
- **κ = 15.** 110.51 bits in the quantum model, below the target (computed).
- **Keep 18 with SuperNeo.** 143.10 bits, 23 bits above the target at v1's size (computed).
- **κ = 16 with the key's rows padded to 32.** It keeps DR-028's schedules, but the key polynomial keeps 31 variables for 16 rows of data, so Akita opens twice the cells (inferred). The schedules were regenerated instead.

## Units

| Unit | Content |
|---|---|
| K1 | The instances at κ = 16 through the estimator, before any change. Done, 2026-11-20 |
| K2 | Lean: `Params.v1` at κ = 16, every v1 theorem, the run cap and `rowVars`, the vectors and F′'s package regenerated. Done, 2026-11-20 |
| K3 | Rust: `Profile::V1`, the key's row variables, Akita's schedules and the pinned keys, the IVC and compressed vectors, the paper checks. Done, 2026-11-20 |
| K4 | The docs, the measurements and this record. Done, 2026-11-20 |

## Sources

- This project: DR-012, DR-022, DR-024, DR-027, DR-028; Lean `Spec/Parameters/V1.lean`, `Spec/Parameters/Binding.lean`, `Exec/Stack/CompressError.lean`, `Exec/Circuit/StackFPrimeV1.lean`; `paper/checks/msis_estimates.py`, `msis_cost.py`, `v1_security.py`, `poseidon2_params.py`.
- SuperNeo at `e57744b`: `crates/neo-params/src/lib.rs` (read).
- The lattice estimator at `3e48ef4`, the commit SuperNeo pins.
