# DR-019: The row `a·b·b = c` replaces R1CS

Status: **Accepted**, 2026-11-10. The owner wants a proving step no slower than SuperNeo's 1.70 s (`crates/DESIGN-HISTORY.md`, "The prover passes over the witness's public padding") and said "lets go with your recommendation" to moving `F'` from R1CS rows to a cubic row with three matrices. The four choices under "What the owner decided" were taken at the plan's recommendation. It supersedes DR-018 item 4, "The constraint system stays R1CS". It amends DR-018 Phase 9's decisions 4 and 5 and `SPEC.md` section 2.7 when the units named under "Amendments" land. This record changes no Lean, no Rust and no vector. Unit 1 deletes three targets and changes no byte. Unit 4 landed on 2026-11-10: the row is `a·b·b = c` in Lean, in the Python checkers and in Rust, and no R1CS row is left in Lean's circuit layer or in Rust's builder. Unit 6 landed the same day. Lean emits `F'` from `2^18`, and v1's package in `vectors/package/` is `F'` at `2^18`. Unit 5 then timed Lean's `F'`, and a step with 5 links takes 1.435 s at `2^18` (item 6). **Amended by DR-022**, 2026-11-13: Poseidon2's S-box is `x^3`, one row `x·x·x = y` per S-box, where `x^7` took two. A Poseidon2 call takes 170 rows, where `x^7` took 300 (computed, `poseidon2_params.py`). The security table below is at DR-012's parameters. At DR-022's the proof is 11,264 to 11,584 bytes from `2^18` to `2^23` (computed, `recursion_costs.py`), `Er` moves by at most 0.01 bit (computed, `refresh_security.py`), and Module-SIS at κ = 18 is DR-022's table. **Amended by DR-025**, 2026-11-14: Poseidon2 has 8 full and 43 partial rounds, so a call takes 171 rows (computed, `poseidon2_params.py`). **Amended by DR-026**, 2026-11-14: the row gains a fourth form and is `a · b · b + s^7 = c`, with 4 matrices and the terms `[(1, [0, 1, 1]), (−1, [2]), (1, [3, 3, 3, 3, 3, 3, 3])]`, of degree 7. Every builder but the S-box sets `s = 0` and keeps its meaning (Lean `Row.holds_cubic`). An S-box `x^7` is one row (Lean `Row.pow7`, `Row.pow7_holds`), so a Poseidon2 call takes 150 rows. A position round sends 8 elements of `E`, and the step spends 236 units at v1's largest size, `2^22` (Lean `mergedUnits_v1`, `MergedFrontEndCountV1`, which replace this record's two statements named after R1CS). `Params.v1` records the degree 7, which closes this record's open item on `degCCS` (Lean `V1Profile`). The proof is 15,232 bytes at `2^20` and 15,488 at `2^22` (Lean `V1ProofLen`). The tables and sections below are at this record's row of degree 3. **Amended** 2026-11-15: `paper/checks/cubic_security.py` is named `paper/checks/step_security.py`, and Rust's row kind, named `Cubic` since unit 4, is named `Row`, as Lean's `Row` is. **Amended by DR-032**, 2026-11-23: the row is SuperNeo's `a·b − c + s⁷ = 0`, with the terms `[(1, [0, 1]), (−1, [2]), (1, [3, 3, 3, 3, 3, 3, 3])]`, 4 matrices and degree 7. Decision 1 is superseded. A product of two forms is one row, and the two squares are gone. `F'` is 95,434 columns and 95,505 rows at v1 (Lean `LaneFPrimeV1`).

The record marks where its claims come from. "Lean" means a statement Lean proves, at the commit of the unit it names or today. "Read" means the cited file says it. "Computed" means a script in `paper/checks/` asserts it. "Measured" means it was timed on the Mac mini on 2026-11-10. "Inferred" means this record derives it from the numbers beside it and nothing checks it. "Guess" means an estimate with no derivation.

## The decision in one picture

```
            R1CS before unit 3                  a·b·b = c
row         a · b = c                           a · b · b = c
terms       (1,[0,1]) (−1,[2])                  (1,[0,1,1]) (−1,[2])
matrices    3                                   3
x^7         4 rows  x², x⁴, x⁶, x⁷              2 rows  x·x·x = t,  x·t·t = y
Poseidon2   600 rows                            300 rows
x·y         1 row                               2 rows  (x+y)² = s,  (x−y)² = s − 4v
F' at 2^19  335,480 rows  339,008 cols  (Lean)  189,984 rows  193,512 cols  (Lean)
cells       7,711,941  (computed)               7,438,933  (computed)
smallest    2^19                                2^18, 69,652 columns left  (Lean, unit 6)
step        2.46 s  (measured, 5 links)         1.44 s  (measured, 5 links, 2^18, item 6)
security    Er 2^−120.94 at 2^19                the same number  (computed)
```

From unit 3 to unit 4 the R1CS `F'` wrote a product as two squares, and it took 345,378 rows and 348,906 columns at `2^19` (Lean, `FPrimeV1` at `965629f`). Since unit 4 `FPrimeV1` proves the right column's 189,984 and 193,512. The left column, and each count below that says "today", is the `F'` of `78e2c13`, before unit 3, with one R1CS row a product.

## Problem

- **A step is slower than SuperNeo's.** With 5 Poseidon2 links a step takes 2.46 s (measured, 2.44 to 2.52) against SuperNeo's 1.70 s (measured, `crates/DESIGN-HISTORY.md`).
- **A step's time follows what the circuit fills.** Since the prover passes over the padding, a step costs about 7.2 µs for each live position (measured, 2.461 s over 342,008). A live position is a row or a column that the assembly fills, whichever count is larger. So a faster step needs fewer live positions or less work in each.
- **The hash is 92.6% of `F'`.** 310,800 of `F'`'s 335,480 rows at `2^19` are the 4 rows of each S-box `x^7`, 518 Poseidon2 calls of 150 S-boxes (computed, `cubic_recount.py`).
- **DR-018 item 4 kept R1CS because no limit required the change.** Its reason was that "halving 5.46 s a step crosses no limit v1 has". The benchmark against SuperNeo is that limit.

## Decision

### 1. The row is `a·b·b = c`, with three matrices

A row holds when `(A z)·(B z)·(B z) = (C z)`. The CCS's terms become `(1, [0, 1, 1])` and `(−1, [2])`. `FqCCS.terms` already lists matrix indices with repeats, and the golden circuit has a term of degree 7.

Two facts bound every cubic row over three forms.

- **An S-box takes 2 rows.** One row reaches degree 3 and two rows reach degree 9, and `3 < 7 ≤ 9`. It needs 1 intermediate column (inferred, by degree).
- **A general product takes 2 rows.** A row for `x·y = z` would put three independent values through an invertible affine map into `(a, b, c)`. The map keeps the row polynomial's degree at 3, and `x·y − z` has degree 2 (inferred).

So the best count for an S-box, a square, a linear constraint, a bit and a general product is 2, 1, 1, 1 and 2 rows. `a·b·b = c` meets all five.

| Rows for | R1CS `a·b = c` | **`a·b·b = c`** | `a·a·a = c` | `a·b + b³ = c` | `a·b·d = c`, 4 matrices |
|---|---|---|---|---|---|
| `x^7` | 4 | **2** | 3 | 3 or 4 | 2 |
| A square | 1 | **1** | 2 | 2 | 1 |
| A linear constraint | 1 | **1** | 1 | 1 | 1 |
| A bit | 1 | **1** | 2 | 1 | 1 |
| A product that is zero | 1 | **1** | 4 | 1 | 1 |
| A selection by a bit | 1 | **1** | 4 | 2 | 1 |
| A general product | 1 | **2** | 4 | 2 | 1 |
| A Poseidon2 call | 600 | **300** | 450 | 450 to 600 | 300 |
| Step theorems | hold | **hold** | hold | hold | new proofs at `s = 4`, `t = 4` |

The columns for the three other cubic shapes are counted by hand from the row and not from a built circuit (inferred). A fourth matrix forces `t = 4`, since `(s + 1)·2 ≤ 2^t`, and with it new claims and new proofs. DR-018's degree-7 term has the same cost.

**A general product is two squares.** Lean's gadgets write `(x+y)² = s` and then `(x−y)² = s − 4v` (`Row.twoSquares`), with `s` in a column of its own. The two rows give `x·y = v` when 4 is invertible, so over an odd `q`. The product in `E` takes that as a hypothesis, and the product in `R_q` has it from its prime `q ≥ 4m − 1`. There is one product gadget and no square gadget.

**The form of a product is chosen by cells.** A step's time follows the live positions and the cells (item 4), and both squares hold both factors. The two tables below are unit 3's, computed at `965629f` by `cubic_products.py`, which unit 4 deleted. It read unit 3's R1CS package, took each pair of squares back to its product and counted `F'` at `2^19` under each form. The step is for `F'` with no application, by a least-squares fit to item 4's six stand-in runs, 6.335 µs a live position and 37.07 ns a cell (inferred from measured runs). The fit misses its own runs by up to 31 ms.

| Form of a product | Rows | Columns | Cells | Step | Against the first plan |
|---|---|---|---|---|---|
| Two squares, the first plan | 189,816 | 193,344 | 8,365,185 | 1.535 s | |
| A column for each factor above 80 cells, 1 row and 1 column a factor | 196,997 | 200,525 | 7,582,742 | 1.551 s | 16.5 ms slower |
| A column for each factor above 160 cells | 193,834 | 197,362 | 7,827,183 | 1.541 s | 5.5 ms slower |
| **Two squares, and each coefficient of a sampled challenge in a column** | **189,984** | **193,512** | **7,439,072** | **1.502 s** | **33.3 ms faster** |
| The same, and the 83 values of a left factor that 3 or more ring products share in columns | 190,804 | 194,332 | 6,971,344 | 1.490 s | 45.4 ms faster |
| The same as the chosen form, with one square for equal factors and one linear row for a constant factor | 189,260 | 192,788 | 7,415,050 | 1.496 s | 38.7 ms faster |
| Both of the last two | 189,998 | 193,526 | 6,943,222 | 1.483 s | 51.6 ms faster |

- **The chosen form is two squares with the sampler's column.** A challenge of `C` had each coefficient as the residue's four bits less 4, a form of 5 cells, so the challenge at a point was a form of 169 cells. The fold multiplies 37 ring elements by one challenge, at 83 points each, and each point wrote the 169 cells twice. The sampler now ends with one more row that puts the coefficient in a column (`columnCircuit`, in `coeffCircuit`). That is 168 rows and 168 columns once, and 926,113 fewer cells, 11% of `F'`.
- **A column for one product's long factor loses.** One live position costs as much as 171 cells in the fit, and a factor's column saves the factor's cells once.
- **Two forms are counted and not taken.** Shared values save 12 ms more and need a second ring product gadget. The special rows save 5 ms more and need a square gadget and a product that reads its factor as a constant. Each is under the fit's miss, and both together save 18 ms, 1.2% of a step. Unit 5 timed Lean's `F'`, and its runs' spread hides both ("Open").
- **The first count was 8,420,922 cells.** It wrote `x + y` and `x − y` with every cell of `x` and of `y`. `x − y` is empty in the 419 products of equal factors, 55,381 cells, and 356 more cells cancel (computed).

One product by kind, as the package has it (computed). The cells are the mean of one product in the cubic row, and of one R1CS row for comparison.

| Kind of product | Count | One R1CS row | Two squares, 2 rows and 1 column | The longer factor in a column, 3 rows and 2 columns | Both factors in columns, 4 rows and 3 columns | A row of its own, 1 row |
|---|---|---|---|---|---|---|
| With a form above 20 cells | 5,909 | 185 | 296 | 239 | 198 | |
| Of two forms of at most 20 cells | 2,474 | 16 | 36 | 29 | 29 | |
| By a single column | 623 | 9 | 22 | 19 | 22 | |
| Of equal factors | 419 | 196 | 144 | 263 | 209 | 140, one square |
| By a constant | 305 | 139 | 216 | 149 | 152 | 140, one linear row |

**A selection by a bit takes 1 row**, `v·e·e = out`, with `e·e = e`. It saves 1,802 rows (computed) and costs one hypothesis, that `e` is a bit where the accumulator's scaling uses it. Lean's selection gives `y + b·b·(x − y)` for any `b` (`SelectGadget`), and `F'` proves `e·e = e` from the zero test's result (`oneSub_bit`).

### 2. The step, the proof and the accumulator do not move

| What | Why | Source |
|---|---|---|
| A position round's message | `mergedKh b deg` is `max(2b, deg + 1)`, which is 4 at `b = 2` for degrees 2 and 3 | Lean, `formal/ProtogaLattice/Exec/FiatShamir/Step.lean` |
| The error units | mergedUnits_r1cs gave 153 at `2^23` for every degree at most 3. DR-026 replaced it with `mergedUnits_v1` | Lean |
| The proof's length | `proofLen` takes the message's length and not the degree | Lean, `V1ProofLen` |
| The accumulator | `PointAccInst` has no degree in its type, and `s = 3` and `t = 3` stay | Lean, `V1AccDigest` |
| The step's knowledge theorems | `V1BindShape` takes `mergedUnits 6 ℓ₁ 2 deg ≤ 255`, and `V1BindKnowledge` and `V1StepTreeSS` take the CCS's degree as a bound | Lean |
| The circuit layer | It reads the degree and the terms from the CCS. Only the row itself fixes degree 2 | Read, `formal/ProtogaLattice/Implementation/Circuits/` |

The round's polynomial now has degree exactly 4, so no slack is left. A term of degree 4 would lengthen the message. `V1BindShapes` states v1's shape at degree 2 and gains the same two facts at degree 3.

**The security numbers, against DR-012's target of 120 bits** (computed, `cubic_security.py`, which asserts that every column is equal at degrees 2 and 3). At `2^18` Lean's own lemmas give the same row. `V1BindShape 18 3 3` holds at 128 units, `v1_bindThreshold_le` puts the binding error under `2^−120` for any shape of at most 255 units, and `proofLen` is 7,920 bytes (checked at unit 6 with a scratch file that is not in the repository). No target states the numbers at `2^18`.

| Size | Units | `Er` | Binding threshold | Position round | Proof, bytes | Module-SIS, κ = 29 |
|---|---|---|---|---|---|---|
| `2^18` | 128 | `2^−120.99` | `2^−120.00` | 4 | 7,920 | 178.9 bits |
| `2^19` | 133 | `2^−120.94` | `2^−119.97` | 4 | 7,984 | 173.9 bits |
| `2^20` | 138 | `2^−120.89` | `2^−119.94` | 4 | 8,048 | 168.8 bits |
| `2^21` | 143 | `2^−120.83` | `2^−119.92` | 4 | 8,112 | 164.1 bits |
| `2^22` | 148 | `2^−120.79` | `2^−119.89` | 4 | 8,176 | 159.6 bits |
| `2^23` | 153 | `2^−120.74` | `2^−119.86` | 4 | 8,240 | 155.2 bits |

No parameter is chosen in this record. κ, `C`, `E`, `b`, `t`, `L`, the norm bounds and the hash stay. The rows from `2^19` to `2^23` are today's numbers. `2^18` is new, and it is the strongest row, since `Er` and Module-SIS both improve as the witness shortens.

### 3. `F'` takes 43% fewer rows and columns, and 4% fewer cells

Before unit 4, `cubic_recount.py` read unit 3's `F'` at `2^19` from `vectors/package/ccs.bin.xz`, put each row in a class and counted what the class costs under the new row (computed). It asserted Lean's 345,378 rows and 348,906 columns, the 518 calls, Lean's gadget counts for five classes, and that no row is a general product. The table below is that prediction. Unit 4 built the cubic `F'`, and Lean proves the predicted rows and columns at every size from `2^19` to `2^23` (`FPrimeV1`). At `cd05385` `cubic_recount.py` read the cubic package at `2^19` and asserted each class's rows and cells against the table. Since unit 6 it reads v1's package at `2^18`, where a size less takes 900 S-box rows, 2 selections and 108 squares from the table, and `F'` holds 7,406,094 cells (computed). Against the `F'` before unit 3, the rows go from 335,480 to 189,984, the columns from 339,008 to 193,512 and the cells from 7,711,941 to 7,439,072.

| Class | Rows in unit 3's R1CS | New form | Rows after | Cells in R1CS | Cells after |
|---|---|---|---|---|---|
| S-box, 518 calls of 150 | 310,800 | `x·x·x = t`, `x·t·t = y` | 155,400 | 5,847,678 | 5,381,478 |
| Bit, `x·(x − 1) = 0` | 12,278 | `1·x·x = x` | 12,278 | 36,834 | 36,834 |
| Equality, `(x − y)·1 = 0` | 522 | the same cells | 522 | 27,403 | 27,403 |
| Zero product, `a·b = 0` | 347 | the same cells, read as `a·b·b = 0` | 347 | 6,327 | 6,327 |
| Hinted inverse, `x·inv = 1 − flag` | 169 | `inv·x·x = 1 − flag` | 169 | 6,052 | 6,052 |
| Selection by the base case's bit | 1,802 | `v·e·e = out` | 1,802 | 13,274 | 13,274 |
| Square, two for each of 9,730 products | 19,460 | `1·x·x = s` | 19,460 | 3,349,550 | 1,967,704 |
| The circuit's own term `y₀·y₁·y₁` | | one more product in `E` | 6 | | not counted |
| **Total** | **345,378** (Lean) | | **189,984** | **9,287,118** | **7,439,072** |

**One difference, in the cells.** Lean's cubic `F'` at `2^19` holds 7,438,933 cells, 139 fewer than the table's 7,439,072 (computed, `cubic_recount.py` at `cd05385`). Every class has the predicted rows and cells but the squares. The prediction kept the old term's product `y₀·y₁`, 799 cells in 6 square rows, and gave the new product 6 rows with no cells. Lean's circuit multiplies a term's factors from the right. It writes `y₁·y₁` first, 183 cells, because the three differences of equal factors are empty forms, and then `y₀` by that result, 477 cells. So the term takes 660 cells in 12 rows.

`F'` checks its own CCS's terms in its rows (`termsFC`), so the row's shape adds one product in `E` to the circuit. A cell is an entry of one of the three matrices. The 168 equalities more than before unit 3 are the sampler's coefficient columns. A square row holds its form once under the new row and twice in R1CS, so the 9,730 products take 1,967,704 cells where unit 3's R1CS takes 3,349,550. Before unit 3 they took 1,775,213 as one R1CS row each.

The sizes. Lean proves the first row and the first own column from `2^18` to `2^23` (`FPrimeV1`, since unit 6 for `2^18`), and the row for `2^17` is computed from the duplex's call counts. A link is one Poseidon2 call of the reference application, 300 columns.

| Size | First row | First own column | Room, columns | Room, links | Room, general products |
|---|---|---|---|---|---|
| `2^17` | 188,264 | 191,772 | does not fit | | |
| **`2^18`** | **188,974** | **192,492** | **69,652** | **232** | **34,826** |
| `2^19` | 189,984 | 193,512 | 330,776 | 1,102 | 165,388 |
| `2^20` | 190,394 | 193,932 | 854,644 | 2,848 | 427,322 |
| `2^21` | 190,804 | 194,352 | 1,902,800 | 6,342 | 951,400 |
| `2^22` | 191,214 | 194,772 | 3,999,532 | 13,331 | 1,999,766 |
| `2^23` | 191,624 | 195,192 | 8,193,416 | 27,311 | 4,096,708 |

From `2^19` up the counts grow by 410 rows and 420 columns a size, one Poseidon2 call and 110 rows or 120 columns besides. From `2^18` to `2^19` they grow by 1,010 and 1,020, because the duplex takes 515 calls at `2^18` against 518.

### 4. A step with 5 links takes 1.54 s on a stand-in

The plan's unit P timed the row before any Lean was written. A scratch build gave the builder a cubic row kind and built a stand-in for `F'` that follows `F'`'s own layout, row by row. Each Poseidon2 call is a call, each bit row a bit row, and every other row a gate with the real row's cell counts on synthetic columns. The step prover folded it without recursion. The prover's source did not change for the term of degree 3. Nothing from the build lands.

All times are medians of 3 runs of 8 folding steps, with the range of the runs' medians, and the runs took turns on one binary (measured). A step is the prover's time plus the witness program's.

| Circuit | Package | Live positions | Cells | Step | µs per live position |
|---|---|---|---|---|---|
| Today's `F'`, 5 links (`examples/memory`) | `2^19` | 342,008 | | 2.461 s (2.437 to 2.519) | 7.19 |
| R1CS stand-in, 5 links | `2^19` | 342,014 | 7,784,455 | 2.451 s (2.438 to 2.522) | 7.17 |
| R1CS stand-in cut to the cubic's columns | `2^18` | 194,844 | 4,431,940 | 1.403 s (1.307 to 1.404) | 7.20 |
| Cubic stand-in, no link | `2^18` | 193,344 | 8,437,003 | 1.528 s (1.527 to 1.584) | 7.90 |
| **Cubic stand-in, 5 links** | **`2^18`** | **194,844** | **8,489,080** | **1.544 s (1.474 to 1.598)** | **7.93** |
| Cubic stand-in, 5 links | `2^19` | 194,844 | 8,489,080 | 1.591 s (1.552 to 1.650) | 8.16 |
| Cubic stand-in, 100 links | `2^18` | 223,344 | 9,478,687 | 1.746 s (1.746 to 1.761) | 7.82 |
| Cubic stand-in, 229 links, filled | `2^18` | 262,044 | 10,822,504 | 2.092 s (2.040 to 2.141) | 7.98 |

- **The stand-in is calibrated.** In R1CS at full size it folds in 2.451 s against 2.461 s for the real `F'`, and each of the prover's phases agrees within about 3% (measured).
- **The step is 37% faster, not 43%.** 1.544 s against 2.461 s. The prover alone takes 1.510 s, 7.75 µs per live position.
- **The cells carry the difference.** At the same 194,844 columns, the cubic stand-in holds 8,489,080 cells against 4,431,940 and takes 0.141 s longer. The phases that read cells take it. The claims take 0.152 s against 0.084 s, the coefficient rounds 0.526 s against 0.474 s, and the table setup 0.066 s against 0.040 s. The commitment does not read cells, 0.673 s against 0.696 s. The position rounds take 0.021 s against 0.020 s, so the degree itself costs nothing that these runs show.
- **The step stays under 1.70 s up to about 78 links** (inferred, a straight line through the medians at 5 and 100 links, 2.13 ms a link).
- **The stand-in uses the layout of `2^19`.** It has 852 more columns than the recount gives `F'` at `2^18`, so 229 links fill it where the recount leaves room for 232.
- **The stand-in has the first plan's products.** It writes each product as two squares on the factors that the R1CS `F'` of `78e2c13` had, 8,437,003 cells with no link. With the sampler's column `F'` holds 7,439,072 cells (computed), and the fit of item 1 gives 1.502 s for it against 1.535 s (inferred). Unit 5 measured Lean's `F'` (item 6).

The plan inferred 1.34 s at 5 links and 176 links under 1.70 s, from the columns alone at R1CS's 6.9 µs per live position. Both figures are wrong, because the stand-in's cubic `F'` holds 9% more cells in 43% fewer rows. The measured figures above replace them.

**Limits.** The stand-in is not Lean's package, and its gates sit on synthetic columns. Unit P's stopping rule was 8.7 µs per live position, and the measurement is under it. Unit 5 timed Lean's cubic `F'` (item 6).

### 5. What changes for Lean, the wire and an application

| Thing | Today | After |
|---|---|---|
| Lean's row | `a·b = c` (`Row.Holds`) | `a·b·b = c` |
| The CCS's words | `m, m, 3, 2, 1, 2, 0, 1, q−1, 1, 2, …` (`ccsWords`) | `m, m, 3, 2, 1, 3, 0, 1, 1, q−1, 1, 2, …`, one word longer |
| Rust's prover and verifier | fold over the terms (`ccs::combine` in `crates/protogalattice/src/ccs.rs`) | no change |
| The proof and the accumulator on the wire | 7,984 bytes at `2^19` | the same length |
| `pp` | hashes the CCS's words | a new digest for every application |
| A Poseidon2 trace in the package's witness | 600 columns, `x²`, `x⁴`, `x⁶`, `x⁷` | 300 columns, `x³`, `x⁷`. This is the one format change |
| `vectors/circuit/`, `package/`, `ivc/` | | regenerate |
| `vectors/rq/`, `range/`, `fs/`, `run/`, `golden/`, `params/` | | do not change |

An application built with `StepBuilder` (`crates/protogalattice/src/builder.rs`) changes its row kind. The builder is already generic over a sealed row kind that fixes the terms, and the assembly compares a block's terms with the package's.

```
today                                         after
the row kind R1cs                             a cubic row kind, R1cs removed
mul(x, y)          1 row, 1 column            mul(x, y)            2 rows, 2 columns
                                              a square x·x         1 row,  1 column
                                              a product x·y·y      1 row,  1 column
assert_eq(x, y)    1 row                      assert_eq(x, y)      1 row
an S-box is 4 × mul                           an S-box is x·x·x, then x·t·t
```

The builder's `Pow7` row kind is the golden vector's and does not change.

### 6. Lean's `F'` at `2^18` takes 1.44 s a step with 5 links

Unit 5 timed the `memory` example at `1349743` on the packages that `lake exe pgl-package 18` and `19` wrote, on the Mac mini on 2026-11-10 from 05:40 to 06:16. `crates/DESIGN-HISTORY.md`, "`F'` on the row `a·b·b = c`, at `2^18`", has every table and the method. All times are medians of the runs' own medians, with the range of those medians (measured).

```
              R1CS, 2^19        stand-in, 2^18      Lean's F', 2^18     Lean's F', 2^19
5 links       2.461 s           1.544 s             1.435 s             1.455 s
              (2.437 to 2.519)  (1.474 to 1.598)    (1.423 to 1.566)    (1.448 to 1.465)
runs          3 of 8 steps      3 of 8 steps        5 of 64 steps       5 of 64 steps
100 links                       1.746 s             1.680 s  (1.579 to 1.774), 6 runs of 9 steps
filled                          2.092 s, 229 links  1.992 s  (1.875 to 2.126), 232 links, 6 runs
SuperNeo   1.70 s, measured 2026-11-09, not run again beside these
```

- **The step is under 1.70 s.** 1.435 s with 5 links, 16% under. R1CS took 2.37 s in runs of 64 steps on 2026-11-09 (`crates/DESIGN-HISTORY.md`) and 2.461 s in unit P's runs of 8 steps, so the step is 39% under R1CS's at the same run length. The R1CS runs and these did not run in turns.
- **It crosses 1.70 s at about 110 links** (inferred). A link adds 2.5 ms (measured, the difference between 100 links and 5 in each of 6 rounds). The machine's state moves a step by about 0.1 s over minutes, so the crossing lies between about 60 and 130 links (inferred from the slowest and the fastest run at 5 links, 1.566 and 1.381 s).
- **What limits it.** The commitment takes 45% of a step's wall time and the coefficient rounds 35%, over the live positions. A whole folding step keeps 16.3 of the 18 cores busy, and 12 or more are busy for 81% of its wall time. The claims take 9%. The package's witness program takes 0.026 s, 1.6%. No region runs on one thread for more than 4% of a step (measured with a scratch build's timers and a samply profile, neither a timed result).
- **Against the stand-in.** Lean's `F'` is 0.07 to 0.11 s faster than the stand-in in runs of the same length. With 5 links it holds 1,034,249 fewer cells than the stand-in's 8,489,080, mostly the sampler's column, and 852 fewer columns. Item 1's fit gives 0.04 s for both (inferred). The rest is inside the runs' spread.
- **`2^18` against `2^19`.** 0.02 s apart, less than the range of the `2^18` runs. The final proof is 88,112,517 bytes against 176,192,981, and the proving process of a 64-step run peaks at 692 MiB against 804 MiB (measured). Runs of 9 steps at `2^18` peak at 776 to 811 MiB, since the peak follows the run's length.
- **`ivc::verify_ivc`** takes 0.588 s (0.586 to 0.592) on a proof of 64 steps at `2^18`, and the verifying process peaks at 523 MiB (measured, 5 runs).

## Cost

- **A general product takes 2 rows and 2 columns.** A product in `E` takes 6 rows where it took 3, and a product in `R_q` 166 where it took 83 (Lean, `EMulGadget` and `RingMulGadget`).
- **An application of general products gets slower above about 129,000 products a step** (inferred). With `P` products and nothing else a step filled 339,008 + `P` live positions on R1CS, at 7.19 µs each, and fills 193,512 + 2`P` at `2^19` now, at 7.46 µs each (item 6, 1.455 s over 195,012). The two times are equal at `P` = 128,573. The stand-in's 7.93 µs gave 104,143, and the plan's 146,000 came from the columns alone. A product's rows hold more cells than the average row, so the true number is lower (guess). A hash link always costs half the columns.
- **Everything made before unit 4 is void.** Every `pp`, setup, package, proof and vector of `circuit/`, `package/` and `ivc/` changes. Nothing is released, so the cost is the vectors.
- **`F'` grows for one unit.** Unit 3 moves products to two squares while the row is still R1CS, which pays 2 rows for a product it could write in 1. The plan predicted 345,210 rows and 348,738 columns before a block at `2^19`, and Lean proved both at `3e130d3`. With the sampler's 168 columns the prediction was 345,378 and 348,906, and Lean proves both (`FPrimeV1`, `v1_firstRow`, `v1_firstColumn`), with 710 rows and 720 columns more a size. That is 9,898 rows and 9,898 columns more than before unit 3, 3.0% and 2.9%. The cells go from 7,711,941 to 9,287,118, 20% more, because an R1CS square row writes its form twice (computed). The fit of item 1 gives a step 0.12 s slower for this one unit, 2.555 s against 2.434 s for `F'` alone (inferred, not measured). `ccs.bin.xz` goes from 4,375,172 bytes to 5,530,288, and the witness program from 3,860,485 words to 5,388,723, since each first square's column has a value. The vectors regenerate twice.
- **The audit's scope moves.** 3 targets go, about 20 are restated, and most of the circuit layer's fingerprints change.
- **Work.** 8 to 9 units (guess).

## What the owner decided

Each was taken at the plan's recommendation.

1. **Lean emits `F'` from `2^18`.** `F'` leaves 69,652 columns there, 232 links or 34,826 general products (computed, after unit 3. The owner saw 69,820 and 34,910). It does not fit `2^17`, where it needs 191,772 columns. A package's size no longer sets a step's time, 1.544 s at `2^18` against 1.591 s at `2^19` (measured). `2^18` halves the witness's and the final proof's bytes, and the stand-in's run peaks at 470 MiB against 580 MiB (measured). Module-SIS is 178.9 bits there and `Er` is `2^−120.99` (computed).
2. **The three targets that only describe the R1CS hash step are deleted.** `Poseidon2R1CSStep`, `Poseidon2R1CSv1` and `Poseidon2Agrees` are about `stepCCS`, a Poseidon2 step in R1CS from DR-018's Phase 2. Nothing but those three targets reads it (read, by a search of the repository). The reference application has been `chainApp` since Phase 9, proved by `AppBlock` and `FPrimeV1`. Keeping them would mean new proofs of about 170 lines that nothing reads. The count goes from 375 targets to 372.
3. **The vectors of the non-recursive step stay on their R1CS toys.** `vectors/fs/` and `vectors/run/` test DR-015's step on a boolean CCS of two rows, and Lean proves the step for any CCS. So "replaces R1CS" means the circuit layer, the builder and the assembly. `Ccs::from_r1cs` in `crates/protogalattice/src/ccs.rs` stays for those tests.
4. **This record is accepted before any unit changes a byte.**

Four choices are not the owner's call, and the counts in items 1 and 3 decide them. The row is `a·b·b = c`, a selection takes 1 row, a product is two squares with the sampler's coefficient in a column, and there is no square gadget.

## The plan

R1CS is the only row through unit 3, and the cubic row is the only row from unit 4. No unit holds both.

| Unit | Work | Bytes |
|---|---|---|
| P | Measure the premise on a stand-in | Done, 2026-11-10. Nothing lands |
| 0 | This record, `cubic_security.py` and `cubic_recount.py` in paper CI | Done, 2026-11-10. None |
| 1 | Delete the three targets of choice 2, the R1CS hash step and two unused program helpers | Done, 2026-11-10. Identical |
| 2 | Name the rows. Seven row builders in `Implementation/Circuits/Rows/Rows.lean`, each with a lemma for what its row means (an equality, an output, a bit, a zero product, a square, a product, a hinted inverse), and every gadget's rows built from them | Done, 2026-11-10. Identical |
| 3 | Products as two squares, still in R1CS, with each coefficient of a sampled challenge in a column | Done, 2026-11-10. `circuit/`, `package/` and `ivc/` regenerated |
| 4 | The row, in Lean, the Python checkers and Rust at once | Done, 2026-11-10. The same three regenerated, and `rq/`, `range/`, `params/`, `fs/`, `run/` and `golden/` regenerate unchanged |
| 5 | Time a step on Lean's package and write `crates/DESIGN.md`, this record and DR-018's Phase 9 | Done, 2026-11-10, after unit 6. None |
| 6 | The range `18 ≤ ℓ₁ ≤ 23`, and v1's package at `2^18` | Done, 2026-11-10. `package/` and `ivc/` regenerated |

- **Unit 2 changed no statement.** The fingerprints of 29 targets changed, because a fingerprint follows the definitions a statement reaches and the gadgets' rows now name their builders. `Row.Holds` and `Row.DependsBelow` are irreducible outside `Implementation/Circuits/Rows/Basic.lean`, so a gadget's proof compiles only through a builder's lemma, through `Row.holds_congr`, or by naming `Row.Holds`. Two proofs name it, `satC_compile_iff` and `Block.valid_ofCells`, which relate rows to matrices.
- **What unit 4 proved again after unit 2.** `Row.holds_congr` and the lemmas of `Row.equal`, `Row.output`, `Row.bit`, `Row.zeroProduct` and `Row.square`, whose meanings stay. The range check, the residue of the sampler, the link rows, the output rows, the two product gadgets and the three one-row circuits were not touched. Unit 4 rewrote the S-box, the selection and the hinted inverse of the zero test and of the canonical decomposition, whose rows changed, and the two proofs that relate rows to matrices. `Row.timesSquare`, the row itself, took the place of `Row.product`.
- **Unit 3 restated 11 targets.** `EMulGadget`, `RingMulGadget`, `HornerGadget`, `RoundChain`, `EqGadget` and `EqTableGadget` state the new row counts, 6 for a product in `E` and `2 (4m − 1)` for one in `R_q`. `EMulGadget`, `HornerGadget`, `RoundChain`, `EqGadget`, `EqTableGadget` and `MergedCheck` take an odd `q`. `CoeffSampler` states 79 rows, 76 columns and that the coefficient is one column. `FPrimeSized`, `FPrimeV1` and `V1Assembly` state the new sizes. The fingerprints of 7 more changed with no statement, `FoldStep`, `TranscriptChallenges`, `VerifierCircuit`, `FPrimeCircuit`, `FPrimeEncodes`, `V1Complete` and `V1Knowledge`. The plan named `RoundChain` and `MergedCheck` as proved again only, and did not name `CoeffSampler`.
- **`Row.product` had two users left after unit 3.** They were the last two rows of an S-box, `x⁶ = x⁴·x²` and `x⁷ = x⁶·x`, and the selection. Unit 4 wrote both as rows `a·b·b = c` and deleted `Row.product`.
- **Unit 4 restated 6 targets.** `CircuitR1CSBridge` became `CircuitBridge` and states the terms `a·b·b − c`. `Poseidon2Circuit` states 2 columns an S-box. `SelectGadget` states `y + b·b·(x − y)`, and `y + b·(x − y)` on a bit. `FPrimeV1` and `V1Assembly` state the new sizes, and `V1BindShapes` gains v1's shape at degree 3, at the same 153 units. The plan also named `BitGadget`, `CondEqGadget`, `IsZeroGadget`, `FPrimeEncodes`, `FPrimeSized` and `CompileCells`. Their statements did not change, because each reads its rows through a builder or through the CCS's own terms. The fingerprints of 31 more targets changed with no statement, since a fingerprint follows `Row.Holds`: those six, `AndThenSequence`, `Canonical64`, `CoeffSampler`, `EMulGadget`, `EqGadget`, `EqTableGadget`, `FoldStep`, `HornerGadget`, `MergedCheck`, `RingMulGadget`, `RoundChain`, `SpongeHash`, `ShapeCells`, `AppBlock`, `CapCheck`, `FPrimeCircuit`, `LinkedCCS`, `TranscriptChallenges`, `VerifierCircuit`, and the IVC's `V1CircuitSound`, `V1Complete`, `V1IVCComplete`, `V1IVCNonVacuous`, `V1Knowledge` and `V1VerifyAccepts`.
- **Unit 4's check passed.** Lean proves the recount's 189,984 + 410 (ℓ₁ − 19) rows and 193,512 + 420 (ℓ₁ − 19) columns (`FPrimeV1`), Rust's chain block equals Lean's `app.bin` byte for byte (`reference_block_is_leans` in `crates/protogalattice/src/tests/assembly.rs`), and `vectors/ivc_check.py` accepts Rust's run. `cubic_recount.py` now checks Lean's package against the prediction, and `cubic_products.py` is deleted.
- **The hint of the inverse is `(x^(q−2))²`**, not the plan's `x^(q−3)`. It is the inverse of `x·x` at every prime, `q = 2` included, and its proof is one line from the lemma for `x^(q−2)` (`inverse_hint`).
- **Unit 6 restated 4 targets**, `FPrimeV1`, `V1Assembly`, `V1Complete` and `V1Knowledge`, the four the plan named, and no other fingerprint changed. Each states the range `18 ≤ ℓ₁ ≤ 23`. `FPrimeV1` adds the sizes at `2^18`, 188,442 columns and 188,966 rows for `F'` without its 4,041 input columns, 188,974 for a block's first row and 192,492 for its first own column, the numbers unit 3 computed. `V1Assembly` names the two interface numbers through `v1FirstRow` and `v1FirstColumn`, which are those at `2^18` and the old formulas from `2^19`. The sizes are not one formula, since the step from `2^18` to `2^19` is 1,010 and not 410.
- **v1's package is `F'` at `2^18`.** It is the smallest size that holds `F'` (choice 1), and Rust reads the size from the package. `v1_h8` fixes it, so the golden step of `FPrimeV1` and `lake exe pgl-package` with no argument are at `2^18`. There is one pinned package. `lake exe pgl-package <ℓ₁> <dir>` writes the others, from 18 to 23, and nothing pins them.
- **What unit 6 changed outside Lean.** `vectors/package_check.py` expects `2^18`. One Rust test names the room that `F'` leaves, 73,170 rows and 69,652 own columns (`assembler_rejects_a_block_that_does_not_fit` in `crates/protogalattice/src/tests/assembly.rs`). No Rust source outside the tests changed. A final proof is 88,112,517 bytes where it was 176,192,981 (measured, `vectors/ivc/ivc_v1.json`).
- **Untouched** are the step's targets, `V1BindKnowledge`, `V1BindError`, `V1StepTreeSS`, `V1KnowledgeErrors`, `V1ProofLen`, `V1AccDigest`, `V1Sizes`, `V1MSIS` and `V1FoldChain` among them.

## Amendments

- **DR-018 item 4** is superseded now. R1CS stays the row in the code until unit 4.
- **DR-018 Phase 9, decision 5,** changes with unit 4. The builder's row kind for an application is the cubic row.
- **DR-018 Phase 9, decision 4,** changed with unit 6. Lean emits `F'` at each `ℓ₁` from 18 to 23.
- **`SPEC.md` section 2.7,** the row "`s`, `deg` | 3, 2", became 3, 3 with unit 4. Lean's profile `Params.v1` still has `degCCS = 2`, which step targets state (`V1Profile`, `V1Sizes` among them). Unit 4 did not restate a step target, and `mergedKh`, the error units and the proof's length are the same at both degrees (`V1BindShapes`, `cubic_security.py`).

## What would stop the route

- Lean's cubic `F'` in unit 5 takes more than 1.70 s a step with 5 links. It does not. It takes 1.435 s, 16% under (measured, item 6).
- The expected applications are mostly general products, above about 104,000 a step.
- `2^17` becomes a requirement. Only degree 7 reaches it, at the cost DR-018 item 4 gives.

## Open

- **Two forms of product are counted and not taken** (item 1). Shared values of a left factor save 12 ms and the special rows 5 ms, by a fit that misses its own runs by up to 31 ms. Unit 5 cannot see either. Its five runs at `2^18` span 0.14 s, and the machine's state moves a step by about 0.1 s. Neither is worth a second gadget on this evidence.
- **The sampler's column is worth 33 ms by the same fit**, 2 ms more than its miss. The cells it removes are counted from Lean's package, 926,113. Their cost a cell is inferred from the stand-in's runs. Unit 5 did not time `F'` without the column, so the 33 ms stays inferred.
- **`Params.v1.degCCS` is 2** while `F'`'s CCS has degree 3. Moving it restates step targets that state the profile, which unit 4 was told not to do. The owner decides whether the profile's degree moves.
- **mergedUnits_r1cs and MergedFrontEndCountR1CS keep their names.** They are step statements for a CCS of degree at most 3, named after R1CS, and renaming the second restates a step target. DR-026 replaced them with `mergedUnits_v1` and `MergedFrontEndCountV1`.
- **The margin is about 105 links.** 1.435 s against 1.70 s, at 2.5 ms a link (item 6). An application with more than about 110 links a step is slower than SuperNeo's light step. On R1CS it was slower from the first link.
- **The commitment key is derived again in every step.** It is 15% of a step's CPU time (measured, a samply profile). Keeping its live part would cost 1.8 GiB at 5 links (computed) and save at most about 0.2 s a step (inferred). Not built. `crates/DESIGN-HISTORY.md` has the numbers.

## Sources

- `paper/checks/cubic_security.py`, in paper CI, and `paper/checks/cubic_recount.py`, in paper CI until DR-020's unit 6 moved v1's package to two slots at `2^20` (2026-11-10). It counted a one-slot `F'` at `2^18` class by class against constants; Lean's `FPrimeV1` states the new sizes and `vectors/package_check.py` evaluates every row, so DR-020 deleted it. Its last version is at `af59fa1`. `paper/checks/cubic_products.py` was in paper CI from unit 3 to unit 4, and its last version is at `965629f`.
- Unit P's records, which are three rounds of nine configurations in turns on the Mac mini, 2026-11-10 from 00:06 to 00:15. Each run is 8 folding steps with the first left out. The scratch build and its records are not in the repository.
- Unit 5's records, 2026-11-10 from 05:40 to 06:16 on the Mac mini. They are 10 runs of 64 steps, 18 runs of 9 steps, 5 verifier runs, 5 runs of a scratch build with timers and one samply profile. They are not in the repository.
- `crates/DESIGN-HISTORY.md`, "The prover passes over the witness's public padding", for the 1.70 s target and the 6.9 µs per live position that the plan used.
- DR-012, "Security target". DR-015 sections 2 and 5. DR-018 item 4 and Phase 9.
