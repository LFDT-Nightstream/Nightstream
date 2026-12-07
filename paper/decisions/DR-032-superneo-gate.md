# DR-032: SuperNeo's row `a·b − c + s⁷`

Status: **Accepted** by the owner, 2026-11-23 ("okay start by changing to: Nightstream's a·b − c + s⁷ as you recommended"). The owner also asked to reuse as much of SuperNeo's code as possible ("use as much code from nightstream as possible to we dont get behind"). It supersedes DR-019's decision 1, the row `a·b·b = c`. It amends DR-026, whose fourth form `s⁷`, 4 matrices and degree 7 stay. DR-019 and DR-026 carry an "Amended by DR-032" sentence. The row landed in Lean, in the Python checkers and in Rust in one unit, and no cubic row is left.

The record marks where its claims come from. "Lean" means a statement Lean proves or a count Lean's own lists give. "Read" means the cited file says it. "Computed" means a script computes it. "Measured" means a run on the Mac mini on 2026-11-23. "Inferred" means this record derives it from the numbers beside it and nothing checks it. SuperNeo is read at origin/main `2e4818e`, in its Rust and Lean only.

## The decision in one picture

```
                 a·b·b + s⁷ = c (DR-019, DR-026)       a·b − c + s⁷ = 0 (SuperNeo)
terms            (1,[0,1,1]) (−1,[2]) (1,[3⁷])         (1,[0,1]) (−1,[2]) (1,[3⁷])
matrices         4                                     4
degree           7                                     7
x·y              2 rows and 1 more column              1 row
F′               106,943 cols, 107,014 rows (Lean)     95,434 cols, 95,505 rows (Lean)
Small memory     1,031,442 elements (Lean)             522,874 (Lean)
Small fold       2.726, 2.818 s (measured, U7)         1.553, 1.620 s (measured)
interleaving     3.45 to 3.55 s, 8 folds (measured)    2.48 to 2.50 s, 8 folds (measured)
security         Er 2^−120.01, MSIS 127.20 bits        the same (computed)
```

## Problem

- **Half of the memory block was products written as two squares.** DR-019's row has no bilinear term. So the memory compiler wrote each product of two forms as `(x+y)² = s` and `(x−y)² = s − 4v`. At Small that was 504,026 columns of the block's 1,031,442 (Lean, H9's breakdown).
- **SuperNeo's row has the product.** Its row is `a·b − c + s⁷ = 0` over 4 matrices (read, `NightstreamFPrime/Spec/ProductionRelation/GatePolynomial.lean`, `crates/nightstream/src/lifecycle/bounded_depth/relation.rs`). Its memory block writes a check with one product as one row and no column (read, `NightstreamFPrime/Layout/R1CS.lean`).
- **DR-019's reason was gone.** DR-019 chose `a·b·b` so that an S-box took 2 rows, not 4. Since DR-026 an S-box is one row of `s⁷` (Lean `Row.pow7`).

## Decision

### 1. The row is `a·b − c + s⁷ = 0`

A row holds when `(Az)·(Bz) − (Cz) + (Sz)^7 = 0`. The terms are `(1, [0, 1])`, `(−1, [2])` and `(1, [3, 3, 3, 3, 3, 3, 3])`, SuperNeo's `GatePolynomial.termData`. The CCS keeps 4 matrices and degree 7. Lean's `Row` keeps its four forms, and `Row.Holds` reads `a · b + s⁷ = c`.

| Builder | Row before | Row after | Rows, columns |
|---|---|---|---|
| `Row.equal`, `Row.output` | `(x−y)·1·1 = 0`, `0·0·0 = x−y` | `(x−y)·1 = 0`, `0·0 = x−y` | the same |
| `Row.bit` | `1·x·x = x` | `x·x = x` | the same |
| `Row.zeroProduct` | `a·b·b = 0` | `a·b = 0` | the same |
| `Row.pow7` | `0·0·0 + x⁷ = y` | `0·0 + x⁷ = y` | the same |
| `Row.inverse` | `inv·x·x = 1 − flag`, hint `(x^(q−2))²` | `inv·x = 1 − flag`, hint `x^(q−2)` | the same |
| `Row.product` | none. A product was `Row.twoSquares`, 2 rows and a column | `x·y = z` | 1 row less and 1 column less a product |

`Row.timesSquare`, `Row.square` and `Row.twoSquares` are deleted. The selection by a bit is `y + b·(x − y)`, and it no longer needs `b·b = b`.

### 2. Where the cubic factor did real work

Only the sampler's digit rows were cubic in a value that is not a bit (read, `Implementation/Circuits/Gadgets/Sampler.lean`). Each coefficient `c ∈ [−2, 2]` now has `s = c²` and the rows `c · c = s`, `c · (s − 1) = w` and `w · (s − 4) = 0`. Each base-3 digit `t` now has `u = t (t − 1)` and the rows `t · (t − 1) = u` and `u · (t − 2) = 0`. That is 222 more rows and columns a draw, 838 columns and 850 rows (Lean `drawFC_sized`), and 888 over F′'s 4 draws. The digits stay single columns, so the argument through the Chinese remainder theorem does not change. SuperNeo's sampler writes its digits as bits, 769 columns and 845 rows a draw (read, `WideReduction/Footprint.lean`).

Every other `b·b` had `b` a bit, a square, a zero product or the inverse's hint. The canonical test's `(b₀ + b₁)·b₂·b₂` and `inv·d·d` are one row each, `(b₀ + b₁)·b₂ = p` and `inv·d = b₃ + b₄ + b₅ + p` (Lean `canonical_sound`). H8's gated rows on `1 − pad` go back to SuperNeo's text, `a₂ − ((1 − pad)·a₀ + pad)` and `a₃ − (1 − pad)·a₁` (Lean `gatedRows_iff`, with no bit premise).

### 3. The memory compiler

The memory block's polynomials compile as SuperNeo's lowering does. A product of two polynomials is one column and one row `x·y = v`, its `lowerExpression`. A check with at most one product of two linear factors is one row and no column, its `directConstraint`. Our recognizer, `bilinearForm`, reads every sum with one such product, so it also takes the arm's rows that SuperNeo's shapes leave to the generic path. Any other check is its form and one more row. The sizes are `zeroCols` and `products` (Lean `zeroCircuit_sized`).

### 4. The sizes

| | Before | After | Source |
|---|---|---|---|
| F′, columns and rows | 106,943, 107,014 | 95,434, 95,505 | Lean `laneFPrime_v1_sized` |
| F′'s end and a block's first own column | 110,822, 110,831 | 99,313, 99,322 | Lean `v1_laneFirstColumn` |
| a block's first row | 107,022 | 95,513 | Lean `v1_laneFirstRow` |
| the verifier in F′, columns and rows | 54,552, 54,606 | 43,043, 43,097 | Lean, computed |
| a product in `E` | 6 rows and 6 columns | 3 and 3 | Lean `eMulCircuit_sized` |
| a product in `R_q` | 254 rows and columns | 127 | Lean `ringMulCircuit_sized` |
| the sampler's challenge of `C` | 616 columns, 628 rows | 838, 850 | Lean `drawFC_sized` |
| the first test plan's memory block | 8,382 own columns, 8,366 rows | 7,929, 7,913 | Lean `FirstPlan.block_sized` |
| the Small memory block, 47 state words | 2,123,379 own columns, 2,155,510 rows, 1,031,442 elements | 1,619,431, 1,651,562, 522,874 | Lean census, computed by the emitter |
| the same with F′'s columns | 1,142,273 elements at `ℓz = 22` | 626,816 at `ℓz = 21` | computed by the emitter |
| the interleaving memory block, 32 state words | 108,122 elements | 58,062 | computed by the emitter |
| the same with F′'s columns | 218,953 elements | 157,384 | computed by the emitter |
| the reference run's final proof | 56,853,109 bytes | 50,960,501 | measured, `vectors/ivc/` |
| its compressed final proof | 117,487 bytes | 117,523 | measured, `vectors/compressed/` |

### 5. The joined segments and their folds

The joined blocks are Starstream's segments of H7a, the application's rows on Lean's memory block and `F'`.

| | Before | After | Source |
|---|---|---|---|
| joined Small block, elements with F′'s | 1,404,171 at `ℓz = 23` | 855,786 at `ℓz = 22` | computed by the assembly |
| its rows and cells, without F′'s | 5,086,714 rows, 55,224,483 cells | 4,549,838 rows, 48,510,753 cells | computed by the assembly |
| the Small fold | 2.726 and 2.818 s | 1.553 and 1.620 s | measured, two runs |
| joined interleaving step, elements with F′'s | 240,756 | 178,883 at `ℓz = 19` | computed by the assembly |
| its rows and cells, without F′'s | 297,697 rows, 4,175,733 cells | 247,333 rows, 3,590,627 cells | computed by the assembly |
| an interleaving fold, a step less step 0 | 0.428 to 0.456 s | 0.303 to 0.321 s | measured, two runs |
| the interleaving's 8 folds | 3.45 to 3.55 s | 2.48 to 2.50 s | computed from the measured steps |

The runs were in release, one process each under `/usr/bin/time -l`, on 2026-11-23 with no Lean build running. The 1-minute load was 4.8 to 9.0 and vm_stat gave 26.3 to 42.3 GB free before them (measured). The Small run's peak footprint was 41.7 GB with its compression. The Small fold is 41% faster, and the interleaving's 8 folds 29% faster (computed). DR-032's plan had computed 1.73 to 1.86 s and 2.53 to 2.68 s from DR-030's model, so the model ran high on both (computed).

### 6. The step and its security do not move

| What | Why | Source |
|---|---|---|
| The degree | `s⁷` gives 7, so a position round sends `max(2b, 7 + 1) = 8` elements of `E` | Lean `V1LaneKnowledge`, computed |
| The rounds | 27 on the lane cube, `6 + 21` | Lean |
| The knowledge error | 254 units, `Er = 2^−120.01` | computed, `step_security.py`, `v1_security.py` |
| The binding threshold | `2^−119.42`, with 363.11 expected calls | computed |
| Module-SIS | 127.20 bits in ADPS16's quantum model at κ = 17 and `m = 2^21`. No norm bound reads the row | computed |
| The proof and the accumulator | 6,208 bytes and 1,982 elements | Lean, `vectors/params/v1.json` |

The term list is one word shorter, so `pp` and every package and vector of a circuit on the row changed. The golden circuit of DR-009 has its own CCS and did not change.

## What carried over from SuperNeo

- **The gate** is SuperNeo's `GatePolynomial.lean`, in Lean's `Row`, the bridge to the CCS and Rust's row terms.
- **The lowering** of the memory block follows SuperNeo's `Layout/R1CS.lean`.
- **The gated rows** are SuperNeo's `gatedRows` and `gatedRows_iff` again.
- **The converter.** Starstream's rows are `a·b = c`, our row with `s = 0`. The converter keeps its S-box rewrite and its bit rows and copies every other row as it is.
- **What stays ours.** The second challenge pair, the lane layout, the joined block and our IVC.

## Cost

- **A cubic in a value that is not a bit takes 2 rows.** Only the sampler has one, 888 rows and columns over F′ (Lean).
- **Every pp, package and vector of a circuit on the row changed.** Nothing is released, so the cost was the regeneration.

## Open

- **The gate's kernel.** The lane prover evaluates the row through its generic terms, and the term `a·b` costs one product less a point than `a·b·b`. SuperNeo's prover has a kernel that sums the gate's coefficients directly (read, `optimized_engine/application.rs`). We did not adapt it. The position rounds took 7 ms of a 179 ms fold in DR-030's unit H6c (measured), so it would save a few ms a fold at most (inferred).
- **Records at the old row.** `paper/checks/hybrid_costs.py` keeps DR-030's census and its model of F′ at each rank, which are DR-030's figures at their date.
