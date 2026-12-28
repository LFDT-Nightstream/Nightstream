# DR-051: A smaller final proof: cube members and a sum-check of degree 4

Status: **Proposed**, 2026-12-28, pending the owner's acceptance and cryptographic review. Nothing here is implemented in Rust. Lean has the reduced protocol for a run with no hash accumulator, with knowledge and conditional acceptance, and the counts. For a run past its first refresh Lean has the count of a design and the generic theorems, and no constructed register. **The target of this record, a final proof under 80 KB past the first refresh, is not reached**: the reduction built here brings the count to about 80.6 KB with one accumulator and 82.4 KB with both.

The record marks where each claim comes from. "Lean" means the named declaration in `formal/` proves it. "Computed" means arithmetic on stated numbers. "Measured" means a run that another record reports. "Inferred" means this record derives it and nothing checks it.

## Summary

DR-045 compresses the clear final verifier into one Akita argument. Its compact game runs one sum-check of degree 8, because a step circuit's rows hold a seventh power. Past the first refresh the final output is about 82.7 KB with one accumulator and 84.4 KB with both, above the owner's range of 75 to 80 KB.

This record lowers the degree of that sum-check from 8 to 4. The prover commits the cube `y = x^3` of each value that is raised to the seventh power, the row `x^7` becomes `y · y · x`, and one more row checks `y = x^3`. Every row then has degree 3, and with the equality factor the sum-check has degree 4.

| Question | Answer |
|---|---|
| What changes | Three more members of the batch hold cubes. A round's message is 3 elements of `E` with no hash accumulator, where it was 7 |
| What is proved | The rows with cubes agree with the rows of degree 7 wherever the cube rows vanish, so a table that clears the new batch clears the old one. The game around the new argument has the first game's knowledge bound, `queries / 2^119`, for the same event |
| What is built | The reduced protocol for a run with no hash accumulator, on the constructed setup of DR-045 section 11 |
| What is not built | The reduced protocol past the first refresh. It needs the bundled sums at degree 4, over cubes of the accumulators' witnesses in `K` |
| Bytes outside the opening | Before the first refresh: 2,744 where there were 4,808. Past it, by the count of the design: 5,192 and 7,016 where there were 7,256 and 9,048 |
| Against 80 KB | Before the first refresh: about 78.5 KB, inside. Past it: about 80.6 and 82.4 KB, outside by 0.6 and 2.4 KB |
| What would close the gap | Taking `α` and `τ` of each accumulator out of the clear (DR-045 section 9, options 1 and 2), about 79 to 80 KB by estimate. Not built |

## 1. Where the bytes are now

Past the first refresh with both accumulators, the constructed setup of DR-045 section 12 sends 1,131 elements of `ℤ_q` outside the opening, 9,048 B (Lean, `accRegisterShape_elements`). The parts (Lean, `compactOutput_breakdown`, with the two values more that the constructed setup names):

| Part | Bytes | Whose |
|---|---|---|
| Statement: step count, `z_0`, `z_n` | 72 | Ours |
| Two slot depths | 16 | Ours |
| `α`, `τ`, `η` of two accumulators' instances: 25, 26 and 1 elements of `K` each | 3,328 | Ours |
| The one sum-check: 33 rounds of 8 elements of `E` | 4,224 | Ours |
| Named values: 30 elements of `E` | 480 | Ours |
| The scalar main sum-check: 29 rounds of 2 elements of `E` | 928 | Ours |
| Akita's commitments and opening | about 75,400 | Akita's |

Akita's part is measured on synthetic dense tables on a probe branch (DR-045 section 9). No theorem states it. So about 89% of the final output is the opening argument's own output, and the room outside it is 4,600 B, 575 elements (computed: 80,000 − 75,400).

With one accumulator the count is 907 elements, 7,256 B. Before the first refresh it is 601 elements at a main table of `2^28` cells, 4,808 B, of which the one sum-check is 3,696 B (computed: `33 · 7 · 16`).

## 2. Cube members

**The rows.** A step's CCS is `A · B − C + D^7` on four matrices (Lean, `rSharedLongest`: the longest term has 7 matrices). `FqCCS.cubedComb` is its combination with a fifth variable for the cube of `D`: a term's factors `D^n` become `n / 3` copies of the cube and `n % 3` copies of `D` (Lean, `cubeFactors`, `cubeFactors_prod`). Where the fifth variable is `D^3` the two combinations agree (Lean, `FqCCS.eval_cubedComb`), and the combination with cubes has degree 3 at v1 (Lean, `FqCCS.cubedComb_degree`, `rSharedCubedLongest`). The closing lane's row `a · b − c + s^7` becomes `a · b − c + y · y · s` (Lean, `cubedRowGate`, `eval_cubedRowGate`).

**The extension of a batch.** `DirectFresh.Extension` adds members to a batch of DR-045: each has its own lane and two rows, and each old member gets a row over the columns of both that agrees with its old row wherever the new members' rows vanish. Cube members are one case (Lean, `Extension.ofCubes`: the new row of cube `t` is `y − x^3`).

- **Soundness.** A table that clears the extended batch clears the batch (Lean, `Extension.cleared_of_extended`). This is the equivalence that the smaller degree rests on. It holds for every choice of the cube lanes' weights.
- **Completeness.** A table that clears the batch and the new members clears the extended batch (Lean, `Extension.extended_of_cleared`). A cube member's rows vanish at a row where its cell holds the cube (Lean, `Extension.ofCubes_held`).
- **Degree.** The extended batch has degree `d + 1` when every row has degree at most `d` (Lean, `Extension.degree`).

**Cube cells.** If each cube lane reads one cell of the table a row, or none at a row where the source value is zero, and those cells are inside the table, distinct and unread by the batch, then a table that clears the batch agrees outside the cells with a table that clears the extended batch (Lean, `Extension.ofCubes_table`). A toy instance has those hypotheses, and its zero table clears nothing (Lean, `toy_cube_table`, `toy_zero_fails`).

**The two registers.** The batch of the register with no hash accumulator has three members with a seventh power: the two kinds' shared step lanes and the closing lane. The batch with a first table has a fourth member, of linear claims, which keeps its row. Each batch is extended by three cube members and every row then has degree at most 3 (Lean, `Register.cubes`, `Register.cubes_degree`, `AccRegister.cubes`, `AccRegister.cubes_degree`).

## 3. A second register on the same two tables

The setup of DR-045's game, `DirectCloseCoin`, cannot hold the smaller degree as it is. Its sums of the bundled claims read the two tables alone, and they must start at the bundled sum for every table. A sum of degree 4 reads the committed cubes, and it is the bundled sum only when the cubes are the cubes. So this record adds a structure beside it and changes nothing of it.

- `DirectCloseCoin.gameWith` is the game with drawn positions around any argument on the two tables. The setup's game is the game around its own argument (Lean, `DirectCloseCoin.game_eq_gameWith`). Knowledge and acceptance follow from what the argument alone shows (Lean, `DirectCloseCoin.gameWith_sound`, `DirectCloseCoin.gameWith_complete_prob`).
- `DirectCloseCoin.Reduced` is a second register on the setup's packed table: its own batch, weights, round encoding, named values and degree. Its sums of the bundled claims read both messages, and they need start at the bundled sum only for a table that clears the batch.
- The game around its argument has the first game's conclusion. With ideal openings, every strategy of the prover in the state-restoration experiment with `Q` restorations makes the verifier accept a transcript without the relaxed predicate, or one that is not spot-checked, with probability at most `Q · ε` (Lean, `Reduced.sound`). On a setup with no hash accumulator the event is that the clear final verifier rejects the accepted claim (Lean, `Reduced.sound_clear`), and under DR-028's opening knowledge each real prover wins with probability at most `Q · ε + εAkita` (Lean, `Reduced.real_sound_clear`).
- A prover whose table clears the second register and whose bundled claims are true is accepted with probability 1, for lossless encodings (Lean, `Reduced.game_complete_prob`).
- An extension of each view's batch, with weights for the new lanes and sums for the bundled claims, is a second register (Lean, `Extra.reduced`). Its binding is the setup's, by the soundness of the extension. With no hash accumulator there is no sum, and a round's message is the quotient by the equality factor, as many elements as the rows' degree (Lean, `Extra.Side.absent`, `Extra.absent_lossless`).

## 4. The reduced protocol for a run with no hash accumulator

`registerReduced` is the second register of DR-045 section 11's setup, with the three cube members. At variant R's sizes it is `rRegisterReduced`, for any shape of the register and any weights `cube` of the cube lanes. The statement is `RDirectCloseCubed`, proved by `rDirectCloseCubed_of` and stated at the deployed parameters as `V1RDirectCloseCubed` and `V1RDirectCloseCubedTen`. It has no setup among its hypotheses.

- **Degree 4.** The one sum-check has degree 4 and a round's message is 3 elements of `E` (Lean, `rRegisterReduced_sizes`, `rRegisterReduced_shape`).
- **Knowledge.** Every strategy of the prover in the state-restoration experiment with `queries` restorations makes the verifier accept two tables whose clear claim the clear final verifier rejects with probability at most `queries / 2^119`, with ideal openings. That is at most `2^−55` for at most `2^64` restorations. Under opening knowledge with the error `εAkita` it is `queries / 2^119 + εAkita`. The bound is the first game's: the draws' sizes are at most 300 over `|E|` in both (Lean, `rRegisterReduced_fits`).
- **Lossless encodings** (Lean, `registerReduced_lossless`).
- **Acceptance.** A prover whose table clears the first register and, at every row, holds against `cube t` the cube of value 3 of member `t`, is accepted with probability 1 (Lean, `registerReduced_clears`).

Knowledge holds for every `cube`. Acceptance is conditional on a table that holds the cubes. See limitation 2.

## 5. The count

Elements of `ℤ_q` outside the commitments and the opening, 8 B each (Lean, `compactCubed_elements`, `compactCubed_bytes`, `compactCubed_breakdown`, `compactCubed_saving`; the script `paper/checks/refresh_certificate_costs.py` asserts the same numbers).

- No hash accumulator, light kind alone: `189 + 6 index + 4 main`, where the compact game sends `391 + 14 index + 4 main`. The difference is `202 + 8 index`: four elements of `E` fewer a round, and three more named values.
- Past the first refresh with `a` accumulators, by the count of the design: `421 + 228 a`, where the constructed setup sends `683 + 224 a`. A round sends 4 elements where it sent 8. The named values grow by the three cube lanes' values and one value of `K` for each accumulator's cube.

| Case | Outside, degree 8 | Outside, with cubes | Akita's part (measured) | Total with cubes | Against 80 KB |
|---|---|---|---|---|---|
| One step | 3,832 B | 2,216 B | 69.8 KB | about 72.0 KB | Inside |
| Up to 7 steps | 4,232 B | 2,424 B | 74.6 KB | about 77.0 KB | Inside |
| 64 or 65 steps, `2^28` cells | 4,808 B | 2,744 B | 75.8 KB | about 78.5 KB | Inside; it was over by 0.6 KB |
| The same, `2^29` cells | 4,840 B | 2,776 B | 74.9 to 75.4 KB | about 77.7 to 78.2 KB | Inside |
| Past the first refresh, one accumulator | 7,256 B | 5,192 B (design) | 75.4 KB | about 80.6 KB | Over by 0.6 KB |
| Past the first refresh, both, the largest | 9,048 B | 7,016 B (design) | 75.4 KB | about 82.4 KB | Over by 2.4 KB |

The rows with no hash accumulator count the messages of a constructed register (Lean, `rRegisterReduced_shape`, `rRegisterReduced_shape_both`). The two rows past the first refresh count a design for which no register is constructed. Every total is a count plus Akita's measured part, and no row is a measured argument. Lean states the totals with Akita's part as a parameter (Lean, `compactCubed_against_limit`): at most 78,544 B before the first refresh, and 80,592 and 82,416 B past it with 75,400 B for Akita's part.

## 6. Limitations

1. **Past the first refresh nothing is constructed.** The sum-check there carries the two bundled claims, whose sums over `K` have degree 8. Bringing them to degree 4 needs the cubes of each accumulator's witness in `K`, committed in the first table, rows for them over the coordinates of `K`, and the bundled sum's rounds over those cubes. `Extra.reduced` takes such sums as an input (`Extra.Side`), `AccRegister.cubes` has the batch, and neither the sums nor a register is built. The count of section 5 for those rows is of that design.
2. **No honest table with cubes is shown at variant R's sizes.** `Extension.ofCubes_table` gives one from cells that are inside the table, distinct and unread. At v1 the batch has `2^33` rows and the main table `2^29` cells, so a cube lane cannot have a cell a row. It needs a cell only at a row whose source value is not zero, so it needs a bound on the rows of a step circuit that hold a seventh power. `RDirectCloseCubed` takes any circuits and has no such bound, and the table of DR-045 section 11 has cells of `ℤ_q`, which the cubes are but which is not proved here. So acceptance at v1 is conditional on a table that holds the cubes.
3. **The cube cells may need a larger table.** They are more cells of the main table. If they push it from `2^29` to `2^30` cells, the opening is about 8.6 KB larger (measured, DR-045 section 6), more than the cubes save. The number of rows with a seventh power in the deployed circuits is not measured here.
4. **The limits of DR-045 stand**: interactive coins, ideal openings or an opening knowledge with no number, counts in place of measurements outside Akita's part, and no Rust.

## 7. Other reductions, not built

The room outside the opening past the first refresh is 575 elements, and the design with cubes sends 649 and 877. Of these, 208 an accumulator are `α` and `τ` in the clear. The estimates below are inferred.

1. **Derive `α` and `τ` from a sponge state** (DR-045 section 9, option 2). About 3.1 KB less with both accumulators. With cubes: about 79.3 KB with both.
2. **Put `α` and `τ` behind committed tensor tables.** Each point is split in `t` pieces whose equality tables are committed before the challenges, and the verifier reads `t` values of `K` a point. With cubes: about `421 + (28 + 8 t) a` elements, which is 465 and 509 at `t = 2`, about 79.1 and 79.5 KB. The tables have to fit the first table, and the rows that tie them to the committed points are not designed.
3. **Smaller**: stopping the lanes' rounds after the 26 row variables for the bundled claims, about 96 B; the first round's known sum, about 32 B.

Either of the first two with the cubes would bring every case under 80 KB by these estimates. Neither is built or proved.

## Changelog

- **Cube members and the second register, 2026-12-28.** First version. The reduced protocol is constructed with no hash accumulator, the count past the first refresh is of a design, and the target under 80 KB past the first refresh is not reached.
