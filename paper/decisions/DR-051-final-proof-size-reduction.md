# DR-051: A smaller final proof: cube members and a sum-check of degree 4

Status: **Proposed**, 2026-12-28, pending the owner's acceptance and cryptographic review. Nothing here is implemented in Rust. Lean has the reduced protocol with knowledge, for a run with no hash accumulator and, since section 8, for a run past its first refresh, and the counts. Since section 10 it has acceptance of the honest prover with no hash accumulator, with the cubes inside the main table. **The target of this record, a final proof under 80 KB past the first refresh, is not reached by what is constructed**: the constructed register past the first refresh counts about 80.7 KB with one accumulator and 82.5 KB with both. Since section 11 it has the register that keeps each accumulator's points committed, constructed at degree 4 with the same knowledge bound. Its total on the wire is `3,997 + akita` B with one accumulator and `4,413 + akita` B with both, where `akita` is Akita's commitments and opening. At the measured 75,396 to 75,528 B for a precommitted table of `2^25` cells that is 79,393 to 79,525 B and 79,809 to 79,941 B, inside 80,000 B by 59 to 191 B with both accumulators: by count, with the opening as measured on synthetic tables at a precommitted shape that is not this register's, for a protocol whose downstream soundness theorems are not yet restated. **The register's first message has `2^25 + 664` cells, and at the measured shapes that hold them the total with both accumulators is over 80,000 B**, by 25 to 154 B (section 12). Section 12 lists what the size chain does not cover. Since section 14 the honest table of this register is built on a cell map with disjoint ranges and its honest prover is accepted with probability 1 at v1's sizes; the same section proves by count that with both accumulators the cells committed before the coins cannot be one aligned block of `2^25` cells, so with both accumulators the register of section 11 as counted there is outside 80,000 B at every measured shape that holds them. Section 13 constructs four further reductions, 352 B together with both accumulators; the register with all of them, `rHiddenSolved`, is `4,061 + akita` B on the wire with both accumulators and `3,773 + akita` B with one. At the measured 75,612 to 75,741 B for a precommitted table of `2^26` cells, the smallest aligned shape that holds the first message with both accumulators, that is 79,673 to 79,802 B: inside 80,000 B by 198 to 327 B, by count, with the opening as measured on synthetic tables, on a cell map whose aligned block is not yet built, for a protocol whose downstream soundness theorems are not yet restated. The honest table and acceptance of section 14 are proved for `rHidden` and not yet for `rHiddenSolved`.

The record marks where each claim comes from. "Lean" means the named declaration in `formal/` proves it. "Computed" means arithmetic on stated numbers. "Measured" means a run that another record reports. "Inferred" means this record derives it and nothing checks it.

## Summary

DR-045 compresses the clear final verifier into one Akita argument. Its compact game runs one sum-check of degree 8, because a step circuit's rows hold a seventh power. Past the first refresh the final output is about 82.7 KB with one accumulator and 84.4 KB with both, above the owner's range of 75 to 80 KB.

This record lowers the degree of that sum-check from 8 to 4. The prover commits the cube `y = x^3` of each value that is raised to the seventh power, the row `x^7` becomes `y · y · x`, and one more row checks `y = x^3`. Every row then has degree 3, and with the equality factor the sum-check has degree 4.

| Question | Answer |
|---|---|
| What changes | Three more members of the batch hold cubes. A round's message is 3 elements of `E` with no hash accumulator, where it was 7 |
| What is proved | The rows with cubes agree with the rows of degree 7 wherever the cube rows vanish, so a table that clears the new batch clears the old one. The game around the new argument has the first game's knowledge bound, `queries / 2^119`, for the same event |
| What is built | The reduced protocol on the constructed setups of DR-045 section 11: for a run with no hash accumulator (section 4) and for a run past its first refresh (section 8) |
| What is built since | The register with each accumulator's points `α` and `τ` out of the clear (section 11) |
| What is built since | The honest table of that register, and acceptance of the honest prover of every run with probability 1 (section 14) |
| What is not built | A map in which the cells committed before the coins are one aligned block (section 14), and the theorems past the game for either register of degree 4 (section 11) |
| Do the cubes fit the table | Yes, by a proved upper bound on the rows with a seventh power, for a block with at most about 1.8 million such rows. No table grows at `2^28` or `2^29` cells (section 10) |
| Bytes outside the opening | By the count of elements, before the first refresh: 2,744 where there were 4,808. Past it, constructed: 5,256 and 7,112 where there were 7,256 and 9,048. The wire has 37 B more with one committed group and 53 B more with two (section 12) |
| Against 80 KB | Before the first refresh: 78,518 to 78,586 B at the measured opening, inside. Past it with shown points: about 80.8 and 82.6 KB, outside. Past it with committed points, with a precommitted table of `2^25` cells: 79,393 to 79,525 B and 79,809 to 79,941 B at the measured opening, inside by 59 to 191 B with both accumulators. With a precommitted table of `2^26` cells, which the register's first message needs as it is laid out: 80,025 to 80,154 B with both accumulators, outside, and inside with one. Each by count, with the opening as measured on synthetic tables at a precommitted shape that is not this register's, for a protocol whose downstream soundness theorems are not yet restated |
| What lowers the count most | Keeping `α` and `τ` of each accumulator committed (sections 9 and 11): 3,944 and 4,360 B of messages, 3,997 and 4,413 B on the wire, counted on the constructed register |
| What the size chain does not cover | Section 12: the measured shape is not the register's, and the cube cells and the trees' cells collide in the recorded layout |
| Further reductions | Section 13: three more are constructed in Lean, with the first game's bound for the same event: `rHiddenSolved` counts `3,773 + akita` B with one accumulator and `4,061 + akita` B with both, 288 B less than `rHiddenShared` with both. With both accumulators that is 79,457 to 79,589 B at the measured opening with a precommitted table of `2^25` cells, inside by 411 to 543 B, and 79,673 to 79,802 B with `2^26`, inside by 198 to 327 B. Each by count, with the opening as measured on synthetic tables at a precommitted shape that is not this register's, with the first message's shape not yet realised, for a protocol whose downstream soundness theorems are not yet restated. `η` committed (48 B) is a design |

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
| Akita's commitments and opening | 75,396 to 75,528, median 75,465 (measured with a precommitted table of `2^25` cells, section 12) | Akita's |

Akita's part is measured on synthetic dense tables on a probe branch (DR-045 section 9). No theorem states it. So about 89% of the final output is the opening argument's own output, and the room outside it is at most 4,604 B at the smallest sample and 4,472 B at the largest, of which 53 B are wire items that are no message of the game (computed: 80,000 − 75,396 and 80,000 − 75,528; section 12).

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

Knowledge holds for every `cube`. This statement's acceptance is conditional on a table that holds the cubes. Section 10 builds that table for the honest prover and removes the condition.

## 5. The count

Elements of `ℤ_q` outside the commitments and the opening, 8 B each (Lean, `compactCubed_elements`, `compactCubed_bytes`, `compactCubed_breakdown`, `compactCubed_saving`; the script `paper/checks/refresh_certificate_costs.py` asserts the same numbers).

- No hash accumulator, light kind alone: `189 + 6 index + 4 main`, where the compact game sends `391 + 14 index + 4 main`. The difference is `202 + 8 index`: four elements of `E` fewer a round, and three more named values.
- Past the first refresh with `a` accumulators, constructed (section 8): `425 + 232 a`, where the setup with degree 8 sends `683 + 224 a` (Lean, `accCubedRegisterShape_elements`, `rAccReduced_shape`, `accCubedRegisterShape_saving`). A round sends 4 elements where it sent 8. The named values grow by the three cube lanes' values and four values of `E` for each accumulator's tower member. The first version of this record counted a design at `421 + 228 a`. The constructed register names both coordinates of each accumulator's value `D` once more, which is `4 + 4 a` elements more.
- Past the first refresh with the points committed, constructed (section 11): `441 + 52 a` (Lean, `hiddenPointsShape_elements`, `rHidden_shape`).

The columns "Outside" are the count of elements. The totals add the frame of section 12, 37 B with one committed group and 53 B with two, and Akita's part as measured on synthetic tables.

| Case | Outside, degree 8 | Outside, with cubes | Akita's part (measured) | Total with cubes | Against 80 KB |
|---|---|---|---|---|---|
| One step | 3,832 B | 2,216 B | 69.8 KB | about 72.0 KB | Inside by count |
| Up to 7 steps | 4,232 B | 2,424 B | 74.6 KB | about 77.1 KB | Inside by count |
| 64 or 65 steps, `2^28` cells | 4,808 B | 2,744 B | 75,737 to 75,805 B | 78,518 to 78,586 B | Inside by count; it was over by 0.6 KB |
| The same, `2^29` cells | 4,840 B | 2,776 B | 74,847 to 74,917 B | 77,660 to 77,730 B | Inside by count |
| Past the first refresh, one accumulator | 7,256 B | 5,256 B (constructed) | 75,396 to 75,528 B | 80,705 to 80,837 B | Over by about 0.8 KB |
| Past the first refresh, both, the largest | 9,048 B | 7,112 B (constructed) | 75,396 to 75,528 B | 82,561 to 82,693 B | Over by about 2.6 KB |
| The same with the points committed, one accumulator | 7,256 B | 3,944 B (constructed) | 75,396 to 75,528 B, with a precommitted table of `2^25` cells | 79,393 to 79,525 B | Inside by 475 to 607 B, by count |
| The same, with a precommitted table of `2^26` cells | 7,256 B | 3,944 B (constructed) | 75,612 to 75,741 B | 79,609 to 79,738 B | Inside by 262 to 391 B, by count |
| The same with the points committed, both | 9,048 B | 4,360 B (constructed) | 75,396 to 75,528 B, with a precommitted table of `2^25` cells | 79,809 to 79,941 B | Inside by 59 to 191 B, by count |
| The same, with a precommitted table of `2^26` cells | 9,048 B | 4,360 B (constructed) | 75,612 to 75,741 B | 80,025 to 80,154 B | Over by 25 to 154 B |

The rows marked constructed, and those with no hash accumulator, count the messages of a constructed register (Lean, `rRegisterReduced_shape`, `rRegisterReduced_shape_both`, `rAccReduced_shape`, `rHidden_shape`). Every total is a count plus Akita's measured part, and no row is a measured argument. Lean states each total as a function of Akita's part `akita`, the commitments with their lengths and the opening (Lean, `CompactShape.wireBytes`, `CompactWire.card_le`, `compactCubed_against_limit`, `pastRefresh_against_limit`):

| Case | Total on the wire | At most 80,000 B exactly when |
|---|---|---|
| Before the first refresh, `2^28` cells | `2,781 + akita` | `akita ≤ 77,219` |
| Before the first refresh, `2^29` cells | `2,813 + akita` | `akita ≤ 77,187` |
| Past it, shown points, one accumulator | `5,309 + akita` | `akita ≤ 74,691` |
| Past it, shown points, both | `7,165 + akita` | `akita ≤ 72,835` |
| Past it, committed points, one accumulator | `3,997 + akita` | `akita ≤ 76,003` |
| Past it, committed points, both | `4,413 + akita` | `akita ≤ 75,587` |
| Past it, committed points, each `D` named once (section 13), one accumulator | `3,965 + akita` | `akita ≤ 76,035` |
| The same, both | `4,349 + akita` | `akita ≤ 75,651` |

The measured Akita's part past the first refresh, at a final table of `2^29` cells with one precommitted table of `2^25`, is 75,396 to 75,528 B with median 75,465: 110 openings of 74,438 to 74,570 B and two commitments of 471 B, each with its length of 8 B (measured on synthetic tables by the probe on the local branch `nico/direct-close-size-probe`, commit `d82969ba`, report `size-measure/REPORT.md`; not a run of the protocol; Lean, `pastRefresh_measured`). The 60 dense samples are 75,402 to 75,512 B, and the contents of the tables, dense, ternary or 224 million nonzero cells, do not move the size. An earlier measurement of 75,421 to 75,470 B was two seeds. At the measurement the totals with the points committed are 79,393 to 79,525 B and 79,809 to 79,941 B, 79,462 B and 79,878 B at the median (Lean, `pastRefresh_at_measurement`, `pastRefresh_at_median`). An earlier version of this record took 75,400 B for Akita's part. That number is below the median and below every dense sample. With both accumulators the margin is 59 to 191 B, by count, with the opening as measured on synthetic tables at a precommitted shape that is not this register's, for a protocol whose downstream soundness theorems are not yet restated.

The size depends on the shape of the precommitted group, and the baseline is the only measured shape at which the count with both accumulators fits (Lean, `pastRefresh_other_shapes`):

| Precommitted group, final table `2^29` | Samples | Akita's part, min / median / max | Frame | Both accumulators, 4,360 B | One accumulator, 3,944 B |
|---|---|---|---|---|---|
| One table of `2^25` cells (baseline) | 110 | 75,396 / 75,465 / 75,528 B | 53 B | 79,809 to 79,941 B, inside by 59 to 191 B | 79,393 to 79,525 B, inside |
| One table of `2^26` cells, also when it holds `2^25 + 664` cells | 60 | 75,612 / 75,675 / 75,741 B | 53 B | 80,025 to 80,154 B, over | 79,609 to 79,738 B, inside |
| One group of two tables of `2^25` cells | 20 | 75,585 / 75,664 / 75,704 B | 69 B | 80,014 to 80,133 B, over | 79,598 to 79,717 B, inside |
| `2^25` and a second group of `2^11` cells | 30 | 75,898 / 75,946 / 76,000 B | 69 B | 80,327 to 80,429 B, over | 79,911 to 80,013 B, over at the largest |

Two more facts bound what these totals mean. The format does not keep the total under 80,000 B: on the baseline row the verifier accepts an opening of up to 77,479 B, with which the total with both accumulators is 82,850 B (computed in the report from the schedule row; Lean, `pastRefresh_format_bound`). So "at most 80,000 B" is a statement about honest proofs, whose opening varies by seed with a standard deviation of about 28 B. And a precommitted group that is not an aligned block of the main table, a power of two in size, needs a further batch of degree 2 of about 800 B to tie it (arithmetic in the report, not built), with which nothing fits with both accumulators.

## 6. Limitations

1. **Past the first refresh the register with shown points is over 80 KB.** Section 8 constructs it at degree 4. Its total at Akita's measured part is 80,730 to 80,779 B with one accumulator and 82,586 to 82,635 B with both. The register with the smallest count is that of section 11. By the measured opening it is inside with one accumulator, and with both it is outside at every shape that holds its first message (sections 12 and 14).
2. **Past the first refresh the honest table with cubes is built for one register of the two.** With no hash accumulator the table is built and the honest prover is accepted (section 10). Past the first refresh the honest table is built for the register with committed points and its honest prover is accepted (section 14). For the register with shown points, `accReduced`, it is not built, and its acceptance stays conditional on a table that holds the cubes.
3. **The fit depends on the block, and the opening is not measured again.** The block of the light circuit is any, and a block may have up to `2^26 − 120,278` rows. The cubes fit for a block with at most about 1.8 million rows whose seventh form is written (section 10 has each bound). The three measured blocks are within every bound but one: a run of 2 to 7 steps needs `2^25` cells where it had `2^24`. The opening's size with the cube cells in the table is not measured.
4. **The limits of DR-045 stand**: interactive coins, ideal openings or an opening knowledge with no number, counts in place of measurements outside Akita's part, and no Rust.

## 7. Other reductions, as first estimated

The room outside the opening past the first refresh is at most 575 elements, and the design with cubes sends 649 and 877. Of these, 208 an accumulator are `α` and `τ` in the clear. The estimates below are inferred.

1. **Derive `α` and `τ` from a sponge state** (DR-045 section 9, option 2). About 3.1 KB less with both accumulators. With cubes: about 79.3 KB with both.
2. **Put `α` and `τ` behind committed tensor tables.** Each point is split in `t` pieces whose equality tables are committed before the challenges, and the verifier reads `t` values of `K` a point. With cubes: about `421 + (28 + 8 t) a` elements, which is 465 and 509 at `t = 2`, about 79.1 and 79.5 KB. The tables have to fit the first table, and the rows that tie them to the committed points are not designed.
3. **Smaller**: stopping the lanes' rounds after the 26 row variables for the bundled claims, about 96 B; the first round's known sum, about 32 B.

Either of the first two with the cubes would bring every case under 80 KB by these estimates. Neither is built or proved. Section 9 corrects both estimates, and section 13 evaluates the third item.

## 8. The reduced protocol past the first refresh

Past the first refresh the one sum-check carries, beside the batch, one bundled claim for each hash accumulator: a sum over the `2^26` rows of the accumulator's witness of `eq(τ, row)` times the step circuit's row, over `K`. The row holds a seventh power of a value `D` of `K`.

**Cubes in `K` over the coordinates of `E`.** A batch's columns are in `E`, and `K = E[g]/(g^2 − ρ)`. With `D = d₀ + d₁ g` and a committed `Y = y₀ + y₁ g`, the equation `Y = D^3` is two rows of degree 3: `y₀ = d₀^3 + 3 ρ d₀ d₁^2` and `y₁ = 3 d₀^2 d₁ + ρ d₁^3` (Lean, `towerCubeLo`, `towerCubeHi`, `tower_cube_of_rows`, `tower_rows_of_cube`). Each kind has one more member of the batch, a tower member, whose four values are `d₀`, `d₁`, `y₀`, `y₁` and whose two rows are these (Lean, `AccRegister.towerCubes`, `towerCubes_degree`). With the three cube members of section 2 the batch has nine members and rows of degree 3.

**The bundled sum with cubes.** With the table `Y` in place of `D^3` the summand is `eq · (A · B − C + Y · Y · D)`, of degree 4. Its rounds are true with degree 4, it starts at the bundled sum when `Y` is the cube of `D` at every row, and it ends in the named values (Lean, `FqCCS.cubedBundle_rounds`, `cubedBundle_start`, `cubedBundle_final`; at the setup, `accCubed_rounds`, `accCubed_starts`, `accCubed_ends`).

**The register.** `accCubes` is the extension of the setup `accSetup` by the three cube members and the two tower members, and `accReduced` is the second register on the setup's two tables (Lean, `accCubes`, `accSide`, `accReduced`). A table that clears its batch holds every tower member's cube (Lean, `accCubes_towerHeld`), so each bundled sum with cubes starts at the true bundled sum, and the register binds what the setup's register binds. Its encodings lose nothing, and a table that clears the setup's batch and holds the cubes clears it (Lean, `accReduced_lossless`, `accReduced_clears`).

**At v1's sizes** (Lean, `RDirectCloseAccCubed`, `v1RDirectCloseAccCubed`, `v1RDirectCloseAccCubedTen`), on the constructed setup `rAccSetup`, for every weights of the cube cells:

- The one sum-check has degree 4 and a round's message is 4 elements of `E` (Lean, `rAccReduced_sizes`).
- Every strategy of the prover in the state-restoration experiment with `queries` restorations makes the verifier accept two tables that lack the relaxed predicate on Poseidon2 or the spot check with probability at most `queries / 2^119`, which is at most `2^−55` for `2^64` restorations. This is the event and the bound of the setup with degree 8 (`RDirectCloseAccSetup`). The error is not negative, and the largest draw has size 270 against the bound 300 (Lean, `rAccReduced_fits`).
- With Akita's openings the bound is `queries / 2^119 + εAkita` under DR-028's `OpeningKnowledge`, which has no number.
- A table that clears the setup's batch and holds the cubes is accepted with probability 1.

**Where the cubes are.** A first message of the setup is typed by the setup, which this record does not change, so the cubes' cells are cells of the main table, read through weights that the statement takes as any. The brief for this work placed them in the first table. That would change the first message's type.

**What is not shown.** That an honest run past its first refresh has a table that holds the cubes. Section 10 counts the cells and shows that they fit the `2^29` cells. The cells' layout and the table are not built for this register. Limitation 2 of section 6 stands for it.

## 9. Hidden points: the design with the smallest count

**The first option of section 7 does not match the protocol.** In ePrint 2025/753 and in `foldClaim` (`formal/ProtogaLattice/Spec/Accumulation/Hash/Step.lean`), a new accumulator's `τ` is the fold of the earlier claims' `τ` by the challenge `γ`, and its `α` is the point of the second sum-check, whose coordinates are drawn one a round after that round's message is absorbed. Neither is the squeeze of one sponge state. A verifier that recomputes them reads every round's message, which is more than the points (inferred from the code).

**One point hidden is not enough.** Beside an Akita's part of 75,396 B or more there is room for at most 575 elements. With both points of two accumulators in the clear, the statement, the depths, the points and the main sum-check are 535 elements, and 33 rounds need at least 66. With `τ` alone hidden the same parts are 335, and with 33 rounds of 4 elements of `E` they are 599 (Lean, `pastRefresh_room`). So with both accumulators both points leave the clear.

**The design.** The prover keeps `α` and `τ` in the first table, as it keeps the rest of the accumulator's instance. Nothing of them is sent.

1. *Half tables of `eq`.* For `τ` of 26 coordinates the prover commits the tables `eq(τ_low, ·)` and `eq(τ_high, ·)` of `2^13` cells of `K` each, and the same for `α`. `eq` on all coordinates is the product of the two (Lean, `eqVal_split`, `binEquiv_split_mod_div`).
2. *Tie rows.* Each half table is the leaves of a committed binary tree. The root is 1, and at each node two rows tie its children to it and to one coordinate of the committed point: `child₁ = parent · τ_c`, of degree 2, and `child₀ + child₁ = parent`. Where the rows vanish the leaves are `eq(τ, ·)`, with no error (Lean, `eqTieRow`, `eqTieSum`, `eqTied_leaves`; the honest tree is tied, `eqTree_tied`). All trees' rows sit in one more member of the batch at different rows.
3. *The bundled sum reads the half tables.* Its summand is `eq_low · eq_high · comb`. The combination has total degree 5, but in each round one of the two factors does not depend on the round's variable, so the round polynomial has degree 4 and the sum-check's degree does not grow (Lean, `splitEq_rounds`, `splitTruth_nil`, `splitTruth_final`).
4. *The evaluation claim joins the sum-check.* The claim `ŵ(α) = μ` on the accumulator's codeword is the sum over the rows of `eq(α, ·)` times the codeword, a second sum of degree 3 with the half tables, mixed into the same sum-check by the same challenge. It ends in the half tables' values, `μ`, and a linear form of the committed coefficients at the sum-check's point, which the verifier weighs itself.

**The count** (Lean, `hiddenPointsShape`, `hiddenPointsShape_elements`, `hiddenPointsShape_breakdown`): of each instance only `η` is shown. The named values are the constructed register's, one tie member's eight, and for each accumulator six values of `K`: four half tables at the point, the coefficient form and `μ`. That is `441 + 52 a` elements: 493 and 545, which are 3,944 and 4,360 B.

**The error** (inferred). No challenge is added. The tie rows hold exactly, the second sum is mixed by the challenge that mixes the bundled sums, and every draw's size stays under 300, so the bound for a restoration stays `2^−119`. The event changes: the accepted claim no longer names `α` and `τ`, so it says that some committed `α` and `τ` satisfy the relaxed predicate.

**What is proved and what is not** (as of this section; section 11 builds the register). The tie rows' soundness and completeness, the split of `eq`, and the degree of a sum with two half tables are proved for every field. In this section the register is not built: `accSetup` shows `α` and `τ` in its view and its fourth member weighs the table by `α`, and this record does not change `accSetup`. It needs a setup whose view has `η` alone, the tie member, the two sums as an `Extra.Side` with two claims a kind, and the binding of the relaxed predicate from them. The count of this section is of the design.

**Counted and measured.** Every number of bytes of a message in this record is a count of a message type that Lean states. The wire has 53 B more that are no message (section 12). Akita's part, 75,396 to 75,528 B at `2^29` cells with a precommitted table of `2^25`, is 110 samples on synthetic tables (the size probe at commit `d82969ba`, section 5). The trees add `2^18` cells of `ℤ_q` for an accumulator (section 11), and no measurement here checks the opening with them, with the points' cells and with the cube cells.

## 10. The rows with a seventh power, and where the cubes go

This section answers limitations 2 and 3 as they stood: how many cube cells the deployed circuits need, whether they fit the main table without growing it, and whether the honest prover is accepted.

**What is counted.** A step circuit is a list of rows `a · b + s^7 = c`. A row of the compiled CCS has a cell in the fourth matrix only if the row's form `s` is written with a constant or a term (Lean, `rowUsed_compile`). So the rows of a circuit with a seventh power are at most the rows of its list with such a form (Lean, `sevenths_linkedCCS_le`). The 8 link rows have none (Lean, `seventhRows_linkRows`), and the rest block of the refresh circuit has none (Lean, `seventhRows_rest`).

**The counts are upper bounds.** Every row of variant R is counted as if it had a seventh power: this record does not count the S-box rows of the verifier inside the step circuit. The exact number is smaller. The bounds are enough for the fit.

| Circuit | Rows with a seventh power, at most | Lean |
|---|---|---|
| Light step, any number of children | 120,270 and the block's rows whose seventh form is written | `rLight_sevenths` |
| Refresh step, 9 children | 1,374,043, whatever the block | `rRefresh_sevenths` |
| Refresh step, 10 children | 1,392,635 | `rRefresh_sevenths_ten` |
| Closing lane with no hash accumulator, `cap` places | `56,603 + 611 cap`: every row | `rRegisterLane_rows` |
| Closing lane past the first refresh | 867,294: every row | `rAccLane_rows` |

**The layout** (Lean, `slotCell`, `Register.cubeCell`, `rCubeLayout`). A hosted slot of a kind gets one cell for each row of that kind's circuit with a seventh power, in the order of the rows. The closing lane gets one cell a row. No two rows share a cell, and the cells are one run of `Register.cubeCount` cells from a first cell (Lean, `Register.cubeCell_range`, `Register.cubeCell_apart`). The cube lanes' weights read that one cell (Lean, `cubeAt`, `rCubeWeights`). With these the hypotheses of `Extension.ofCubes_table` hold for the register's batch (Lean, `Register.cubes_table`).

**The cubes are cells of `ℤ_q`.** A column of the batch over a table of cells of `ℤ_q` is a value of `ℤ_q` (Lean, `Register.baseColumn_map`), so its cube is one. The table with the cubes written has the columns of the table it is written on and holds each cube against the layout's weights (Lean, `Register.cubeTable_columns`, `Register.cubeTable_cubes`).

**The room, case by case.** `b` is the number of rows of the block whose seventh form is written, at most the block's rows. Each line is a theorem: for a block within the bound, the cells are inside the table and touch no cell that the batch reads (Lean, `CubesFit`, `AccCubesFit`). The bounds are sufficient, not exact.

| Case | Table | Free cells used | Cube cells, at most | Fits for `b` up to | Lean |
|---|---|---|---|---|---|
| One step | `2^22` | 2,036,504 between the closing lane's 60,648 columns and the slot | `176,873 + b` | 1,859,620 | `rCubes_oneStep` |
| Up to 7 steps | `2^24` | 2,032,748 between the closing lane's 64,404 columns and the slots | `902,159 + 7 b` | 161,511 | `rCubes_sevenStep` |
| Up to 7 steps, one more variable | `2^25` | 16,777,216 past the slots | `902,159 + 7 b` | 2,267,863 | `rCubes_sevenStepWide` |
| Before the first refresh, 65 slots | `2^28` | 130,023,424 past the slots | `7,913,257 + 65 b` | 1,878,617 | `rCubes_beforeRefresh` |
| Both kinds, no hash accumulator, 9 children | `2^29` | 262,144,000 past the slots | `97,226,052 + 65 b` | 2,537,199 | `rCubes_bothKinds` |
| The same, 10 children | `2^29` | 262,144,000 | `98,434,532 + 65 b` | 2,518,607 | `rCubes_bothKinds_ten` |
| Past the first refresh, one accumulator, 9 children | `2^29` | 245,366,656 past the first message's cells | `98,478,719 + 69 b` | 2,128,810 | `rAccCubes_one` |
| Past the first refresh, both accumulators, 9 children | `2^29` | 228,589,312 | `103,974,891 + 69 b` | 1,806,006 | `rAccCubes_both` |
| One accumulator, 10 children | `2^29` | 245,366,656 | `99,687,199 + 69 b` | 2,111,296 | `rAccCubes_one_ten` |
| Both accumulators, 10 children | `2^29` | 228,589,312 | `105,257,739 + 69 b` | 1,787,414 | `rAccCubes_both_ten` |

Past the first refresh the count has four more cells of `ℤ_q` for each row with a seventh power of each hosted accumulator's circuit: the cube of a value of `F_{q^4}` is two coordinates over `F_{q^2}` (section 8), each two cells (Lean, `rAccCubeCells`). That layout is counted and not built.

**What does not fit, and what does.**

- The tables of `2^22` and `2^24` cells have no cell past their slots (Lean, `smallest_tables_full`). Their cubes go in the unused cells of the closing lane's block, which holds a block of 1,859,620 such rows for one step and of 161,511 for 7 steps.
- The measured blocks have 1,132,258, 606,748 and, side by side, 1,739,022 rows (DR-046; they are numbers in Lean, `wasmShape`, `interleavingShape`, `jointShape`, and no block with them is defined). Counting every one of their rows, each is within every bound above but that of 7 steps in `2^24` cells (Lean, `measured_rows`). So a run of 2 to 7 steps of a measured block needs `2^25` cells. This does not touch the size limit, which is set by the tables of `2^29` cells.
- With the joint block and both accumulators the cubes take at most 223,967,409 of the 228,589,312 cells past the first message (computed). Those 228,589,312 cells include the trees' `2^19` cells of section 11, so this layout does not fit as recorded: the cube cells and the trees' cells collide (section 12). With the cubes after the trees there are 225,968,128 cells, and the joint block is within the bound by 10,403 rows with 10 children (Lean, `room_after_trees`).
- A block is any list of rows that fits the light circuit, up to `2^26 − 120,278` rows. A block with more rows of a seventh power than a bound above does not fit that case by this layout. No theorem here says that it cannot fit by another: the counts are upper bounds.
- No table of `2^28` cells holds the register past the first refresh, with or without cubes (Lean, `acc_table_needs_29`).

**The honest prover is accepted, with no hash accumulator.** The honest table of DR-045 section 11 with the cubes written is a main message that clears the second register, of degree 4, with the layout's weights (Lean, `registerReduced_honest_clears`, `registerReduced_complete`). For this the honest table's claim is shown to read the closing lane's input columns and the hosted slots alone (Lean, `registerSetup_honest_table`), so cells past the slots are free. At v1's sizes:

- Every claim with no hash accumulator that the clear final verifier accepts and that fits the shape, the second game accepts with probability 1, at every shape whose table the cube cells fit (Lean, `RDirectCloseCubedComplete`, `v1RDirectCloseCubedComplete`, `v1RDirectCloseCubedCompleteTen`).
- The honest prover of a valid run of at most 65 steps is accepted with probability 1 on Poseidon2, for a block that fits the light circuit, with 9 and 10 children (Lean, `V1RDirectCloseCubedHonest`, `V1RDirectCloseCubedHonestTen`), and at each shape of the table above under its bound on the block (Lean, `V1RDirectCloseCubedShapes`, `V1RDirectCloseCubedShapesTen`).
- For every `1 ≤ n ≤ 65` a run of `n` steps of the reference block, which has 154 rows, is accepted at each of the four shapes that hosts it (Lean, `V1RDirectCloseCubedNonVacuous`, `V1RDirectCloseCubedNonVacuousTen`). So the statements are not empty.

No table is a hypothesis in these statements.

**What is not built.** Past the first refresh: the cells of the tower cubes, the table, and acceptance of `accReduced` by the honest prover. The count above says that the cells fit. The pieces that remain are the layout of four cells a tower row with weights for the two coordinates, the columns of the batch with a first table left unchanged by the cube cells, and the honest table of DR-045 section 11 past the first refresh with cells free past the first message's cells.

**The effect on the opening** (inferred, not measured). The cubes add no variable to a table of `2^28` or `2^29` cells, so the main table has the measured number of cells. That the opening has the same size is not shown: past the first refresh the first message's cells are more than the measured precommitted table and are not an aligned block (section 12). They add at most about 121 million cells of `ℤ_q` before the first refresh and about 224 million past it with the joint block, to tables that had those cells at zero. Akita's 75,396 to 75,528 B are samples on synthetic tables of `2^29` cells with a precommitted table of `2^25`. A final table with 224 million nonzero cells measured the same size as a dense one (section 5), so the cube cells' contents are not expected to move it. The shape of the precommitted group does (section 5).

## 11. The register with the points committed, constructed

Section 9's design is built in Lean (`formal/ProtogaLattice/Proofs/IVC/Scheme/DirectCloseRegister/Hidden*.lean`, `PointTable.lean`, `TieMembers.lean`, and at v1's sizes `formal/tests/V1R/TwoSlotRDirectCloseHidden.lean`). This section says what it is, what is proved, and what is not.

**Two things the design did not say.**

1. *The closing lane reads the points.* The closing lane hashes each accumulator's instance, and `α` and `τ` were constants of its rows. A verifier that does not have them cannot form those rows. The lane here has the points on columns (Lean, `hiddenRows`, `hiddenRows_sound`, `hiddenRows_length`: the closing lane's rows and eleven more). Those columns are the points' cells: 204 cells of `ℤ_q` for a kind, after the lane's 57,768 input columns (Lean, `pointTable`, `pointSetup`). The setup `accSetup` is not changed. `pointSetup` is a new setup beside it with the same first and main messages.
2. *The evaluation claim pads `α`.* `α` has 25 coordinates and the rows have 26. The claim on the codeword is read with `α` padded by a zero (Lean, `padPoint`, `evaluation_start`), which needs the point no longer than the rows, and each half of the split has at least one coordinate (Lean, `TreeSizes`).

**The register** (Lean, `hiddenRegister`, a `DirectCloseCoin.Sided` on `pointSetup`). Its batch has 17 members on 21 lanes: the setup's, the three cube members and two tower members of section 8, and the tie members of eight trees, four for a kind: the two halves of `τ` and the two halves of `α`, each of depth 13 (Lean, `hiddenFull`, `hiddenTrees`, `ties_tied`, `hiddenFull_tied`). Its rows have degree at most 4 (Lean, `hiddenFull_degree`). The one sum-check carries four sums, two for a kind: the bundled sum, claimed at `η`, and the evaluation claim, claimed at zero (Lean, `hiddenTruth`, `hiddenClaimed`, `hiddenBundle_rounds`, `hiddenEval_rounds`). Both read the points through the trees' leaves.

**The verifier reads no point** (Lean, `hiddenRegister_blind`, `rHidden_blind`, `CompactView.hide_eq`). Two views with the same statement, depths, positions, challenges and `η`s have the same batch, weights, forms, named values, claimed values and ends, whatever their `α` and `τ`. This is what lets the count leave the points out.

**What a cleared table binds** (Lean, `hiddenRegister`'s field `binds`). A table that clears the batch and whose sums start at their claimed values has the lanes' checks, the paths, the check on each accumulator's two tables and the bundled claims, at the first message's points, which the points' cells hold. These are the four facts that `accSetup` binds.

**Knowledge at v1's sizes** (Lean, `RDirectCloseHidden`, `rDirectCloseHidden_of`, `v1RDirectCloseHidden`, `v1RDirectCloseHiddenTen`). For every strategy of the prover in the state-restoration experiment with `queries` restorations, the verifier accepts two tables that lack the relaxed predicate on Poseidon2 at the drawn elements, or the spot check, with probability at most `queries / 2^119`. For at most `2^64` restorations that is at most `2^−55`. The error is not negative.

- *The event is the same.* It is word for word the event of `RDirectCloseAccSetup` and `RDirectCloseAccCubed`: `DirectCloseRelaxed` at the accepted claim and `SpotChecked`. Section 9 inferred that the event would change to "some committed `α` and `τ`". It does not: the accepted transcript of the game is the two tables, and its claim names each accumulator's whole instance.
- *The added error is proved, not inferred* (Lean, `rHidden_fits`, `Sided.Fits.of_sizes`). The mixing draw has 8 coordinate claims where it had 4, a draw of the one sum-check has 33 rounds, degree 4 and 17 members, which is size 54, and the main draw has 21 lanes of 4 values, size 27. The largest draw is still the batching draw, size 270 against the bound 300. So the bound for a restoration is `2^−119`, the same number as before.
- With Akita's openings the bound is `queries / 2^119 + εAkita` under DR-028's `OpeningKnowledge`, which has no number.

**The theorems past the game.** Every theorem that reads the event past the game (`extraction_at_on`, `every_prover_at`, the ideal lane's, the compressed transfer's and the final composition's) is stated for the game of a setup with its own register of degree 8 (`DirectCloseCoin.game`, and the same game on `DirectCloseCoin.withLog`). None is stated for a second register, so none covers the register of section 8 either. They read the game through one step, `DirectCloseCoin.restores_le_add_on`. That step and the next are proved for this register with the same event and the same number (Lean, `Sided.withLog`, `Sided.restores_le_add_on`, `Sided.extraction_at_on`, `rHidden_restores`). What is left is the lift of a prover of the game to the game with a list of queries (`TwoSlotRDirectCloseCoinLift.lean`, about 900 lines for the setup's own game) and restating the theorems after it. No consumer is known to fail. None is proved for this register beyond that step.

**Acceptance** (Lean, `hiddenRegister_lossless`, `hiddenRegister_starts`, `Sided.game_complete_prob`, the last part of `RDirectCloseHidden`). The encodings lose nothing. A prover whose accumulators' bundled claims hold and whose words extend to `µ` at `α`, and whose table clears the register's batch, is accepted with probability 1. That some table clears the batch for an honest run is shown in section 12.

**The count** (Lean, `rHidden_shape`, `rHidden_sizes`, `hiddenPointsShape_elements`, `pastRefresh_against_limit`). A round's message is 4 elements of `E` for 33 rounds. The named message is the register of section 8's, the two tie lanes' four values and each accumulator's three leaf lanes' four. Of an accumulator's instance only `η` is shown. That is `441 + 52 a` elements of `ℤ_q`: 3,944 B with one accumulator and 4,360 B with both (Lean, `hiddenPointsShape_fields`). On the wire, with the frame's 53 B, the totals are `3,997 + akita` and `4,413 + akita` B: 79,393 to 79,525 B and 79,809 to 79,941 B at the measured Akita's part with a precommitted table of `2^25` cells (Lean, `pastRefresh_at_measurement`). There they are inside 80,000 B, and with a precommitted table of `2^26` cells the total with both accumulators is over (Lean, `pastRefresh_other_shapes`), by count, with the opening as measured on synthetic tables at a precommitted shape that is not this register's, for a protocol whose downstream soundness theorems are not yet restated.

**Cells** (Lean, `rHidden_cells`, `rHiddenSizes`, `rTreeSizes`; computed in the script). The register adds 408 point cells and `2^19` tree cells to the main table: 524,696 cells, 262,348 for a kind. Section 9 said `2^17` for an accumulator. It is `2^18`, because each tree node is a value of `K` in four cells of `ℤ_q` and each tree has `2^14` nodes. The trees are placed from cell `148 · 2^21`, after the first table, and end at cell 310,902,784. The table has `2^29 = 536,870,912` cells, so the register stays inside it. Where the cube cells of an honest run go is decided in section 14: the layout of section 10 would write them on the trees' cells, so they start after the trees. Knowledge does not depend on it.

**Counted, measured, inferred.**

- Counted and proved in Lean: every number of bytes of a message of the game, the frame's 53 B as a type with its count, the degree, the draws' sizes, the bound `queries / 2^119`, the cells' addresses.
- Read from the Rust wire format and not from a Lean protocol: which items the frame has (section 12).
- Measured, 110 samples, on synthetic tables with a precommitted table of `2^25` cells: Akita's part, 75,396 to 75,528 B at `2^29` cells. This register's first message has `2^25 + 664` cells (section 12), and with a precommitted table of `2^26` cells Akita's part is 75,612 to 75,741 B. With both accumulators the margin under 80,000 B is 59 to 191 B at the first measurement, the total is over by 25 to 154 B at the second, and it stays inside for any Akita's part of at most 75,587 B.
- Inferred: that a deployed prover commits the points before the coins are drawn. In the game the first message is fixed before the coins, as in every game of DR-045, and the points are part of it. The count leaves them out because the verifier's checks read none of them. A deployment has to put them in the group committed before the challenges, where the rest of the accumulator's witness already is.

## 12. What the size chain does not cover

A review of sections 5 to 11 checked each step from the count to "inside 80 KB" and found five gaps. Each is a checked statement in Lean. None touches the knowledge bound of section 11.

**1. The parameter was below the measurement.** Earlier versions took 75,400 B for Akita's part. The probe at commit a4b07cc8 had measured two openings, 74,463 and 74,512 B, and two commitments of 471 B with their lengths of 8 B: 75,421 and 75,470 B. The re-measurement of section 5 has 110 samples of 75,396 to 75,528 B with median 75,465 (Lean, `pastRefresh_measured`). The totals of this record now take Akita's part as a parameter and are stated at the measurement (Lean, `pastRefresh_against_limit`, `pastRefresh_at_measurement`).

**2. The count left out wire items.** `CompactShape.elements` counts the game's messages. The wire format of the compressed proof (`crates/protogalattice/src/lifecycle/compressed/codec.rs`, as the size probe parsed it at commit a4b07cc8) also has these items, which are no message of the game (Lean, `CompactFrame`, `CompactShape.frameBytes`, `hiddenPointsShape_fields`):

| Item | Bytes | Source |
|---|---|---|
| Header | 5 | The probe, section A |
| Each committed table's value at the main sum-check's point, an element of `E` | 16 a table, 32 past the first refresh | The probe, section A ("Value of `W`") and section D |
| The opening's length | 8 | The probe, section A |
| The main rounds' count | 8 | The probe, section A |

That is 37 B with one committed group and 53 B with two. Each commitment's length of 8 B is inside Akita's part. The frame is read from the Rust format of the proof that exists today. No Rust implements the direct close and no codec for a proof with two commitments exists, so the 53 B are the existing codec's items by analogy and the format may differ. A third table's value makes the frame 69 B. Lean states the frame as a type and counts it (Lean, `CompactWire.card_le`). It does not state that a verifier needs each item.

**3. The first message is larger than the measured precommitted table and shaped unlike it.** The measurement is of a final table of `2^29` cells with one precommitted table of `2^25` cells. The register's first table has `2^25 + 256` cells, and with the 408 point cells the cells fixed before the challenges are `2^25 + 664` (Lean, `firstGroup_exceeds_measured`). The first table starts at cell `131 · 2^21`, which is not a multiple of `2^25`, and crosses the boundary of two aligned blocks (Lean, `firstTable_unaligned`). So a precommitted group that holds it has `2^26` cells, or the layout moves. The re-measurement of section 5 has a precommitted table of `2^26` cells that holds `2^25 + 664`: Akita's part is 75,620 to 75,725 B, and all the samples with a table of `2^26` are 75,612 to 75,741 B. **With both accumulators the total is then 80,025 to 80,154 B, over 80,000 B at every sample** (Lean, `pastRefresh_other_shapes`), and with each `D` named once it is 80,024 B at the median (Lean, `sharedPoints_other_shapes`). The total fits with both accumulators only if the cells fixed before the challenges are brought to an aligned block of at most `2^25` cells, 664 cells fewer than they are, which no layout of this record does, or if the counted part falls by 154 B or more (section 13). If the first message is one aligned block of `2^26` cells, the free cells hold a block of at most 1,312,115 rows with a seventh power, below the joint shape's 1,739,022 (Lean, `alignedFirst_room`; a scenario, not a layout of this record).

**4. The cube cells and the trees' cells collide in the recorded layout.** Section 10 places the cube cells from the end of the first message, cell `147 · 2^21 + 256` with both accumulators, and proves them inside the table (`AccCubesFit`, `rAccCubes_both`). Section 11 places the trees from cell `148 · 2^21` and proves them inside the table (`rTreeSizes`). Both hold and the two runs share cells as soon as the cubes take more than `2^21 − 256` cells (Lean, `cubes_meet_trees_both`, `cubes_meet_trees_one`, `cubes_cover_trees`, `recorded_layouts_collide`). With the cubes after the trees the room is 225,968,128 cells where section 10 has 228,589,312, the block's bound falls to 1,768,017 rows with 9 children and 1,749,425 with 10, and the joint shape's 1,739,022 rows stay within both (Lean, `room_after_trees`). This is being fixed in separate work, which builds the honest table and its cell map. This record does not fix it.

**5. The theorems past the game are not restated for the registers of degree 4.** The knowledge bound of sections 4, 8 and 11 is on the game. The composed statements read the game of a setup with its own register of degree 8. Until these are restated for `rHidden`, "inside 80 KB" is a size of a protocol with no composed bound:

- the lift of a prover to the game with a list of queries (`TwoSlotRDirectCloseCoinLift.lean`: `lift_restores`, `lift_le`, `lift_preserves`);
- `DirectCloseCoin.extraction_at_on` past its first step, `lifted_extraction_at`, `every_prover_at`, `every_prover_at_output`, `every_prover_atMost`, and at v1 `V1RDirectCloseAccEvery`;
- the honest run with the list of queries, `V1RDirectCloseAccLoggedHonest`;
- the ideal lane, `V1RDirectCloseIdealLaneExtracts` and `lifted_extraction_at_given`;
- the compressed transfer, `V1RDirectCloseCompressedTransferGives`, and `V1RDirectCloseCompressedHonest`;
- the final composition, `v1_final_composition`, `v1_final_complete` and the statements of `TwoSlotRFinalHonest.lean`.

For this register the first two steps are proved (`Sided.restores_le_add_on`, `Sided.extraction_at_on`, `rHidden_restores`), and the first for the register of section 13 (`rHiddenShared_restores`).

**What "inside 80 KB" means in this record.** Each such statement is by count, with the opening as measured on synthetic tables at a precommitted shape that is not this register's, for a protocol whose downstream soundness theorems are not yet restated.

## 13. Further reductions in the counted part

The counted part past the first refresh is `441 + 52 a` elements and the frame: 3,997 and 4,413 B. This section evaluates each further reduction that was proposed or found. "Design" means counted here and not constructed. The numbers are for both accumulators, with one accumulator in brackets.

| Reduction | Saves | Status |
|---|---|---|
| A round sends one element fewer | 0 | Already used in every round; a further element cannot be dropped |
| The 7 index rounds send 3 elements | 96 B (96 B) | Constructed (Lean, `Split`, `hiddenSplit`, `rHiddenSplit`), same bound, no added error; the degree of those rounds stays 4 |
| The first round's known sum | 0 | Not reproduced |
| Statement and depths | 14 B as an encoding; 72 B by a definition | Not adopted |
| The tower lane's two values of `D` | 64 B (32 B) | Constructed (Lean, `hiddenShared`, `rHiddenShared`) |
| `µ` and the coefficient form as one value | 64 B (32 B) | Constructed (Lean, `Sided.recombined`, `hiddenMerged`), same bound |
| Named values that the last check is affine in | 128 B (64 B) constructed; at most 192 B (160 B) more | Constructed for the first leaf value of each `τ` and each word's value less its `µ` (Lean, `Solved`, `hiddenSolved`, `rHiddenSolved`), same bound, no division. The matrices' values depend on the deployed CCS's terms and are not checked |
| `η` committed | 48 B (16 B) | Design, not constructed; needs `η` on 4 cells an accumulator and a linear claim whose weights read the mixing challenge |
| Rows of degree 2 | 528 B | Does not fit the table by the recorded bound on the cube cells |
| Counts and lengths that the shape fixes | 32 B | Wire format, not protocol |

**Rounds**. The one sum-check's rounds use `RoundCodec.derived 3`: a polynomial of degree 4 has five coefficients, four are sent, and the verifier derives the fifth from the running claim. The main sum-check sends two of three. So each round already leaves one out. Three elements cannot encode the polynomials of degree at most 4 with a given sum: they are `|E|^4` and the messages `|E|^3` (Lean, `threeElements_lose`, `degreeFour_same_start`). With no hash accumulator a round is a known linear factor times a quotient and three elements suffice, which section 4 uses. With a hash accumulator the sums of the bundled claims ride on the same rounds and have no known factor, since `τ` is committed.

**The index rounds** (section 7, item 3). The side sums have 26 variables and the batch 33. In the last 7 rounds the side sums' part of the round polynomial is a constant times a power of two (`padRound`). The prover sends that constant once after round 26, and each of the 7 rounds is the linear factor times a quotient plus a known constant, three elements. That is 7 elements of `E` fewer and one more: 96 B. This is constructed. `splitSumcheck` is a sum-check in two phases with a message between them that the second phase's encoding reads, and `Split` is a register with a second encoding for the later rounds (`formal/ProtogaLattice/Proofs/Compression/Fresh/Direct/SplitClaim.lean`, `formal/ProtogaLattice/Proofs/IVC/Scheme/TwoSlotRDirectCloseSplit.lean`). Knowledge does not read the constant that the prover names: every message of either encoding decodes to a polynomial of degree at most 4 with the claimed sum, so a false claim stays false at each round off the same bad sets, and the draws have the sizes of the first game's (Lean, `splitSumcheck_avoids`, `splitSumcheck_densityLe`, `Split.sound`). The bound is `queries / 2^119` for the same event, with no added error. The degree of the later rounds is not lower: the quotient has degree 3 and the round polynomial degree 4, as in the first 26. The honest prover names the mixing challenge times the mixed sums at the point of the first 26 rounds, and each later round has a message (Lean, `offsetQuotient_encodes_rounds`, `hiddenSplit_lossless`). The "first round's known sum" of section 7 was not reproduced: the encoding already uses the running claim in every round, the first included.

**Statement and depths**. The statement `n`, `z_0`, `z_n` is 72 B. A verifier that already holds the statement receives none of it, and the probe's own extrapolation leaves the input states out for that reason. Whether the 80,000 B include the statement is a definition for the owner. This record keeps it in the count. Each depth is below `2^7` (Lean, `compactSlots`) and would fit one byte, 14 B less, as an encoding.

**Named values**. The named values are evaluations that the last check reads through products, so they cannot be batched in general. Three relations remove some.

- *The tower lane's `D`.* The register of section 11 names the two coordinates of each accumulator's `D` twice: as a value of the kind's two matrix lanes, which the bundled sum reads, and as two values of the kind's tower lane, which the tower member's rows read (section 5 notes the second naming). The two are the same form of the table at every view and every point: the tower lane's weights repeat over the index variables, so their extension is the matrix's row extension at the first 26 coordinates (Lean, `towerD_form`, `tower_matrix_forms`). So the message holds them once and the verifier copies them: 2 elements of `E` an accumulator, 32 B. This is constructed. `hiddenShared` is `hiddenRegister` with another named message, and `rHiddenShared` is it at variant R's sizes (`formal/tests/V1R/TwoSlotRDirectCloseHiddenShared.lean`). Its batch, weights, round encoding, sums and last checks are those of `rHidden` (Lean, `rHiddenShared_checks`). A register with another encoding of the named values keeps the knowledge bound when each decoded message is a decoding of the first register's (Lean, `Sided.renamed`, `Sided.renamed_fits`), so the bound is `queries / 2^119` for the same event, with no added error (Lean, `RDirectCloseHiddenShared`, `v1RDirectCloseHiddenShared`, `v1RDirectCloseHiddenSharedTen`, `rHiddenShared_fits`, `rHiddenShared_restores`). The encodings still lose nothing, because the two forms agree for every table (Lean, `hiddenShared_lossless`). The count is `441 + 48 a` elements (Lean, `rHiddenShared_shape`, `sharedPointsShape_elements`).
- *`µ` and the coefficient form.* The evaluation claim ends in the product of two leaf values times the coefficient form minus `µ` (Lean, `hiddenEvalEnd`). Only the difference is read. One lane value with the difference of the two weights replaces both: 2 elements of `E` an accumulator. This is constructed. `Sided.recombined` is a register whose lanes name combinations of their values by a matrix, for a register none of whose rows reads the changed lanes and whose ends are the same of the combined values, and `hiddenMerged` is `hiddenShared` with the word's two coordinates less `µ`'s on one lane (Lean, `Extension.ties_residual_leaves`, `merged_rows`, `merged_ends`, `hiddenMerged_lossless`). The bound and the event are unchanged.
- *Values that the last check is affine in.* Every named value is a linear form of the one table. So where the last check's function is affine in a set of named values, at any values of the others, the prover leaves that set out: the verifier computes each coefficient as a difference of two values of the function at the sent values, the final claim fixes the combination, and the main sum-check binds it as one form of the table. The verifier divides by nothing, and the values left out may be multiplied by named values that are sent. This is constructed as a game and a register (Lean, `solvedGame`, `solved_iff`, `Solved`, `Solved.sound`; `formal/ProtogaLattice/Proofs/Compression/Fresh/Direct/SolvedClaim.lean`, `formal/ProtogaLattice/Proofs/IVC/Scheme/TwoSlotRDirectCloseSolved.lean`), with the draws and the bad sets of the first game, so the bound is `queries / 2^119` for the same event with no added error. Row by row: a kind's three lanes of leaf tables are read by no row of the batch (Lean, `Extension.ties_terminal_leaves`, `hiddenFull_terminal_affine`). The bundled sum ends in the first leaf value of `τ` times the second times the CCS's combination, and the evaluation claim in the two leaf values of `α` times the word's value less `µ`'s (Lean, `hiddenBundleEnd`, `hiddenEvalEnd`, `hiddenEnd_affine`). `hiddenSolved` leaves out the two coordinates of the first leaf value of `τ` and of the word's value less `µ`'s: 4 elements of `E` an accumulator, 64 B. The bundled sums' values were ruled out in the first version of this section because each is multiplied by a named leaf value; that product does not prevent it, and what prevents leaving out a matrix's value together with the leaf value is that the two are multiplied with each other. The candidates of the first version, the third matrix's value of each of the three lanes and the two values of the linear claims, and the first and third matrix's two coordinates of each accumulator in place of its leaf value, are affine only if the deployed CCS's terms hold those matrices once and never together. The register is generic in the CCS, so that is a fact of the deployed circuits' terms, and it is not checked. They would save at most `(2 a + 8) · 16` B more, 160 and 192.

**`η` committed**. `η` is the claimed value of the bundled sum, so the verifier's first claim needs it. The prover can keep `η` on cells, send the mixed first claim, one element of `E`, and the verifier binds it to the cells by one linear claim in the main sum-check. That is 4 elements of `ℤ_q` an accumulator less and 2 more in all: 48 B with both, 16 B with one. It adds 4 committed cells an accumulator to the first message, 8 with both, since `η` is an element of the field of degree 4. It is not constructed, for two reasons that are work and not obstacles. The closing lane takes `η` as a constant of its forms, so `η` needs columns of that lane, as the points have in section 11. And the linear claim's weights are the powers of the mixing challenge of the sums, which is drawn inside the argument, where a register's forms read the view and the point alone; the game needs a main sum-check whose forms read that challenge, as `solvedGame`'s read the sent values.

**Rows of degree 2.** With rows of degree 2 the one sum-check would send 3 elements a round with hash accumulators, 528 B less. A seventh power then takes three committed cells where it takes one. With both accumulators the recorded bound on the cube cells is `103,974,891 + 69 b`, and three times the 103,974,891 of an empty block is more than the 225,968,128 cells after the trees (Lean, `degreeTwo_rows_overflow`). The bound counts every row as a row with a seventh power, so this is no proof that the exact cells cannot fit. An opening at `2^30` cells measured 83.0 KB. Not pursued.

**The sum.** Constructed past `rHidden`: 64 B for each `D` named once, 96 B for the index rounds, 64 B for `µ` named with its word and 128 B for the values left out, 352 B with both accumulators and 224 B with one. `rHiddenSolved` counts `429 + 36 a` elements, `3,773 + akita` B with one accumulator and `4,061 + akita` B with both, at most 80,000 B exactly when Akita's part is at most 76,227 B and 75,939 B (Lean, `rHiddenSolved_shape`, `solvedPointsShape_elements`, `solvedPoints_against_limit`). At the measured Akita's part with a precommitted table of `2^25` cells that is 79,169 to 79,301 B and 79,457 to 79,589 B, inside by 411 to 543 B with both accumulators. With a precommitted table of `2^26` cells, which the register's first message needs as it is laid out, it is 79,385 to 79,514 B and 79,673 to 79,802 B, inside by 198 to 327 B with both. With one group of two tables of `2^25` cells it is 79,662 to 79,781 B with both. With a second group of `2^11` cells it is 79,975 to 80,077 B with both, over at the largest sample, and inside with one accumulator (Lean, `solvedPoints_at_measurement`, `solvedPoints_at_wider_table`, `solvedPoints_other_shapes`). Each is by count, with the opening as measured on synthetic tables at a precommitted shape that is not this register's, with the first message's shape not yet realised, for a protocol whose downstream soundness theorems are not yet restated. The format admits more: at the verifier's bound on the opening the total with both accumulators is 82,498 B (Lean, `solvedPoints_format_bound`). The register is `rHiddenSolved` (`formal/tests/V1R/TwoSlotRDirectCloseHiddenSolved.lean`): its shape is tied to its message types, its knowledge step is `rHiddenSolved_restores`, its encodings lose nothing, and it accepts a table that clears it (Lean, `RDirectCloseHiddenSolved`, `v1RDirectCloseHiddenSolved`). `rHiddenSplit` is the register without the values left out, `3,837 + akita` and `4,189 + akita` B (Lean, `splitPoints_against_limit`).

**What is still a design.** `η` committed would bring the bytes outside Akita's part to 4,013 with both accumulators and 3,757 with one, and the matrices' values, if the deployed CCS's terms allow, at most 192 and 160 B less (Lean, `solvedPoints_designs`). With the 14 B of the depths' encoding and the 32 B of the frame's counts everything found adds to at most 638 B with both accumulators, of which 352 B are constructed. The first version of this section found at most 398 B and no way to 600 B; the values left out are what changed. The rest of the margin is in Akita's part, which is 95% of the total.

## 14. The honest table of the register with committed points

Two statements of this section are superseded by section 15. The aligned block of `2^26` cells has room for the cubes at the measured count of rows with a seventh power, where this section compares with the count of every row. The aligned maps need no change to the setup of the points: section 15 moves cells by a permutation of the table.

Section 11 left acceptance conditional on a table that clears the register. This section builds that table and proves that the honest prover is accepted (Lean, `formal/ProtogaLattice/Proofs/IVC/Scheme/DirectCloseRegister/HiddenWidth.lean`, `TieHonest.lean`, `HiddenCells.lean`, `HiddenClears.lean`, `HiddenTable.lean`, `HiddenHonest.lean`, and at v1's sizes `formal/tests/V1R/TwoSlotRDirectCloseHiddenCells.lean` and `TwoSlotRDirectCloseHiddenHonest.lean`).

**The cube cells of section 10 collide with the trees.** Section 10 starts the cube cells at the end of the first table, cell `147 · 2^21 + 256` with both accumulators. The trees start at cell `148 · 2^21`. More than `2^21 − 256` cube cells reach the trees, and every deployed circuit has more (Lean, `accCubes_cover_trees`, `accCubes_both_meet_trees`, `accCubes_one_meet_trees`). So the cubes start after the trees.

**The cell map of the main table of `2^29` cells**, past the first refresh, with `a` accumulators (Lean, `CellMap`, `rHiddenMap`, `hiddenRanges`, `hiddenRanges_disjoint`, `rHiddenLane_inside`, `rHiddenCubeBase_eq`):

| Cells | From | To (exclusive) | Committed |
|---|---|---|---|
| Closing lane's input columns | 0 | 57,768 | after the coins |
| Points `α` and `τ`, 204 cells a kind | 57,768 | 58,176 | before the coins |
| Lane's own columns | 58,176 | 919,056 | after |
| Drawn positions, 134 a kind | `2^20` | `2^20 + 268` | after |
| Step slots, 65 a kind | `2^21` | `131 · 2^21` | after |
| First table: messages and coefficients, then roots, `µ` and `x` | `131 · 2^21` | `131 · 2^21 + a · (2^24 + 128)` | before |
| Trees of the points, eight of `2^14` nodes of 4 cells | `148 · 2^21` | `148 · 2^21 + 2^19` | after |
| Cubes of values of `ℤ_q`, one cell a row with a seventh power of each slot, and one a lane row | `148 · 2^21 + 2^19` | that plus 65 · (*s_light* + *s_refresh*) + 867,294 | after |
| Light kind's cubes over `K`, 4 cells a row with a seventh power | after those | plus 4 · *s_light* | after |
| Refresh kind's cubes over `K` | after those | plus 4 · *s_refresh* | after |

*s_light* and *s_refresh* are the numbers of rows with a seventh power of the two circuits. The ranges are pairwise apart and inside the table for a block with at most 1,768,017 rows whose seventh form is written with 9 children and 1,749,425 with 10 (Lean, `rHiddenCells_both`, `rHiddenCells_both_ten`). With the light kind's accumulator alone the count allows 1,847,672 and 1,830,158 (`rHiddenCells_one`, `rHiddenCells_one_ten`), but the table that is built writes both kinds' cubes at every shape, so the theorems below use the bounds for both. The measured joint block has 1,739,022 rows (`hidden_measured_rows`). The bounds are upper bounds: every row of a circuit counts as a row with a seventh power, and the true number is not measured.

**The lane starts 408 cells later than the lane of `accSetup`.** Its own columns start at cell 58,176 where those of `accSetup` start at 57,768, with the same width (Lean, `hiddenWidth_eq`). The honest lane witness of `accSetup` is at the old cells, so it is not reused: the lane's witness is generated again at the new cells (Lean, `hidden_clears`).

**The honest table** (Lean, `hiddenTable`). It is the honest main table of DR-045 section 12 with the points on their cells and the lane's columns filled, and then, written on cells that no member of the first batch reads:

- each cube lane's cell holds the cube of the value it reads (`Register.cubeTable`);
- each row with a seventh power has four cells with the cube of the form of the seventh power's matrix on the accumulator's `(x, w)`, an element of `K` (`towerTable`, `towerValue`, `tower_written`);
- each tree node's four cells hold the partial product of the point's coordinates in the table (`treeTable`, `treeTable_held`).

No tie row is unsatisfiable: a table whose node cells hold the trees clears the tie members (`ties_cleared`).

**What is proved.**

- `hidden_written`: on a cell map, `hiddenTable` clears the batch of 17 members, with the cube lanes' weights on the cube cells and the tower members' weights on theirs.
- `hiddenRegister_honest_at_on`, `hiddenRegister_complete_on`, `hiddenRegister_complete`: for a claim that the clear final verifier accepts and that fits the register, the game of the register accepts with probability 1. The accepted transcript's clear claim is the claim with the honest openings at the drawn positions, its declared words are the codewords, it has the relaxed final predicate and it is spot-checked. No table is a hypothesis.
- At v1's sizes (`rHidden_complete`, `rHidden_honest`, `V1RDirectCloseHiddenHonest`, `V1RDirectCloseHiddenHonestTen`): for the deployed circuits, every block that fits its spans and has at most 1,768,017 rows whose seventh form is written (1,749,425 with 10 children), and every valid run on the schedule of `1 ≤ n < q` steps, at a shape that hosts the run's accumulators, the honest prover of `rHidden` is accepted with probability 1. These are the runs of `V1RDirectCloseAccSetupHonest`, with the bound on the block added.
- Non-vacuity (`V1RDirectCloseHiddenNonVacuous`, `V1RDirectCloseHiddenNonVacuousTen`): the reference block has at most 154 such rows, and runs of every length below `q` exist that the game accepts, with one accumulator from 66 steps and both from 4,291.

So the bound of `V1RDirectCloseHidden` is on a verifier that accepts, and limitation 2 of section 6 is closed for this register.

**The cells committed before the coins are not one aligned block.** The opening argument takes a group of tables of exactly `2^k` cells with one point for a group. The model's "first message is a block of the one table" costs nothing more only if that block is an aligned block of `2^k` cells of the main table. In the map above it is two pieces, the points at cell 57,768 and the first table at `131 · 2^21`, and neither is aligned (Lean, `first_group_pieces`).

- *Both accumulators do not fit a block of `2^25` cells.* The first `2^25` cells of the first table are the two kinds' messages and coefficients, each any vector of `2^21` elements of `K`, with no cell idle (Lean, `first_block_full`). The 256 cells past them are four blocks of 64 for the roots and for `µ` and `x`, of which 80 are in use. With the 408 point cells the cells in use are `2^25 + 488` (`first_group_used`, `first_group_over`). No map puts them in `2^25` cells.
- *A block of `2^26` cells leaves too little room by the count.* An aligned block of `2^26` cells past the step slots starts at cell `160 · 2^21`. With the cubes in one range after it the count fits a block of at most 430,703 rows. With every other cell free the room is 194,510,848 cells against a count of 223,967,409 for the joint block (Lean, `aligned_block_cubes`, `aligned_block_room`).
- *One accumulator fits a block of `2^25` cells*, `2^24 + 536` cells (`first_group_one`). The aligned block past the step slots starts at `144 · 2^21`. With the cubes in one range after the trees the count fits a block of at most 1,482,950 rows, below the joint block; with the free cells in any order it fits 1,895,141 (`aligned_block_cubes`, `aligned_block_room`). That map is not built: the setup places the points at the end of the lane's input columns, so moving them into the block changes `pointSetup`, and using the free cells before the block changes the cube layout from one range to several.

**Against 80,000 B, with the measured opening** (measured on synthetic tables, `size-measure/REPORT.md` of the design scratch, 2026-12-28; the 53 B of framing are inferred there). The Akita part at a main table of `2^29` cells and one group of `2^25` cells committed before is 75,402 to 75,528 B over 110 samples, above the 75,400 B used in sections 9 to 11.

| Cells committed before the coins | One accumulator (3,944 B counted) | Both (4,360 B counted) |
|---|---|---|
| One aligned table of `2^25` | inside, by at least 475 B | inside by 59 to 191 B, but the cells do not fit it |
| One table of `2^26` | inside, by at least 262 B | 80,138 to 80,154 B at worst, outside |
| One group of two tables of `2^25` | inside | 80,133 B at worst, outside |
| `2^25` and a second small group | at the limit | 80,429 B at worst, outside |

So with both accumulators the register with committed points is not inside 80,000 B by measurement: its cells before the coins need more than `2^25`, and every measured shape that holds them is over by 14 to 154 B. With one accumulator it is inside once the aligned map is built. A reduction of about 150 B in the counted part would bring the group of two tables of `2^25` inside with both, and then the room for the cubes is the open question above.

**Counted, measured, inferred.**

- Proved in Lean: the cell map and that its ranges are apart and inside the table for the stated blocks; that the honest table clears the register; acceptance with probability 1 at v1's sizes; the collision; the cells before the coins and what fits which block.
- Counted, upper bounds: the cube cells. The number of rows with a seventh power of the deployed circuits is not measured.
- Measured, on synthetic tables: the opening's size at each shape. Nothing is measured on the honest table of this section.
- Not built: the aligned map; the opening argument's group as an object of the Lean model; the theorems past the game (section 11).

**With every reduction of section 13.** The totals of this section take the register that names each `D` once, 4,349 B with both accumulators. The register with all four reductions of section 13 is 4,061 B (Lean, `solvedPoints_against_limit`), so by count the totals with both accumulators are 79,662 to 79,781 B with two tables of `2^25` cells and 79,673 to 79,802 B with one of `2^26`. That register is not yet placed on an aligned map, and its honest acceptance is not yet proved; both are needed before this is more than a count.

## 15. The aligned cell maps

Section 14 ends with the cells committed before the coins in two pieces that are not an aligned block, and with the aligned map not built. This section builds three aligned maps and proves on each what section 14 proves on its map (Lean, `formal/ProtogaLattice/Proofs/IVC/Scheme/TwoSlotRDirectCloseMoved.lean`, `DirectCloseRegister/HiddenMoved.lean`, and at v1's sizes `formal/tests/V1R/TwoSlotRDirectCloseAligned.lean`, `TwoSlotRDirectCloseAlignedHonest.lean`, `TwoSlotRDirectCloseAlignedShared.lean`). The definitions are new and stand beside the old ones. No statement of sections 10 to 14 changes.

**How the points move.** The closing lane reads the points at its columns 57,768 to 58,176, and the lane's rows address those columns directly, so no parameter of the setup moves them. The map is instead rearranged after the fact. Every sum of the game is a sum over all `2^29` cells, and such a sum is the same when the table, the weights and the forms are composed with one permutation of the cells (Lean, `cubeSum_moved`). So a setup and a register composed with a permutation bind the same statement, have the same sizes and messages, accept the same prover and keep the same knowledge bound (Lean, `DirectCloseCoin.moved`, `Sided.moved`, `Sided.moved_fits`, `moved_lossless`, `moved_clears`, `moved_starts`, `Sided.moved_complete_coins`). The permutation used exchanges the 408 cells of the points with the 408 cells right after the first table and fixes every other cell (Lean, `swapPerm`, `movedPoints_first`, `movedPoints_main`). The first table's start and the trees' start were already free parameters of the sizes, so they are set to aligned cells (Lean, `AlignedBases`, `rAlignedAccSizes`, `rAlignedHiddenSizes`, `rAlignedTreeSizes`).

**The three maps** (Lean, `bothBlockBases`, `bothTablesBases`, `oneBlockBases`, `alignedRanges`, `aligned_starts`). Each has the same cells before cell `131 · 2^21` as the map of section 14, with the 408 old point cells left idle: lane inputs 0 to 57,768, idle 57,768 to 58,176, lane's own columns to 919,056, drawn positions from `2^20`, step slots from `2^21` to `131 · 2^21`. The cells from `131 · 2^21` to the block are idle. The rest:

| | Both accumulators, one block of `2^26` | Both accumulators, two blocks of `2^25` | One accumulator, one block of `2^25` |
|---|---|---|---|
| Block committed before the coins | `160 · 2^21` to `192 · 2^21` | `144 · 2^21` to `160 · 2^21`, and `160 · 2^21` to `176 · 2^21` | `144 · 2^21` to `160 · 2^21` |
| First table in it | from `160 · 2^21`, `2^25 + 256` cells | from `144 · 2^21`: the messages and coefficients fill the first block, the 256 cells of roots, `µ` and `x` open the second | from `144 · 2^21`, `2^24 + 128` cells |
| Points, 408 cells | right after the first table | right after the first table, in the second block | right after the first table |
| Cells in use in the block | `2^25 + 664` | `2^25` and 664 | `2^24 + 536` |
| Idle cells in the block | 33,553,768 | 0 and `2^25 − 664` | 16,776,680 |
| Trees, `2^19` cells | from `192 · 2^21` | from `176 · 2^21` | from `160 · 2^21` |
| Cubes | from the trees' end | from the trees' end | from the trees' end |
| Bound on the rows with a seventh power, 9 and 10 children | 430,703 and 412,111 | 916,999 and 898,407 | 1,403,295 and 1,384,703 |

An `η` kept on cells (section 13) would add 4 cells an accumulator. The idle cells of each block hold them.

**What is proved on the maps.**

- *Alignment.* Each block starts at a multiple of its size and has exactly that size (`aligned_starts`). Every cell that the first message fixes is inside the block (`aligned_holds`), and no range that the main message fills meets the block (`aligned_excludes`).
- *Disjointness.* The eleven ranges are pairwise apart and inside the `2^29` cells when the cubes end inside them (`alignedRanges_apart`, `alignedRanges_disjoint`).
- *Which message fixes which cell.* The table of the moved setup at a cell of the first table or of the points does not depend on the main message, and at every other cell it does not depend on the first message (`rAligned_before`, `rAligned_after`).
- *Fit.* The cubes end inside the table for a block with at most the bound's rows whose seventh form is written, with 9 and with 10 children, and each bound is the largest for its map (`rAlignedCells_nine`, `rAlignedCells_ten`, `aligned_bounds`). The bounds are on `seventhRows` of the block's rows, as every bound of sections 10 and 14 already was.
- *Knowledge.* The register `rAligned` on the setup `rAlignedSetup` has the sizes and messages of `rHidden`, its draws fit with error `2^−119`, its encodings lose nothing, and the bound is `queries / 2^119` for the same event, with the composition step that the theorems past the game read (`rAligned_sizes`, `rAligned_fits`, `rAligned_lossless`, `rAligned_sound`, `rAligned_restores`). The same holds for the register with each `D` named once, whose 4,349 B and 3,965 B the totals below use (`rAlignedShared`, `rAlignedShared_shape`, `rAlignedShared_fits`, `rAlignedShared_lossless`, `rAlignedShared_sound`, `rAlignedShared_restores`).
- *The honest prover is accepted.* The honest table is `hiddenTable` at the map's bases with the points' cells exchanged. For a claim that the clear final verifier accepts and that fits the register, the game accepts with probability 1 (`hiddenRegister_moved_complete`, `rAligned_complete`, `rAligned_honest`). At the deployed instance this holds on each of the three maps for every block that fits its spans and is within the map's bound, for every valid run on the schedule of `1 ≤ n < q` steps, with one accumulator for `n ≤ 4290` and both for every `n` (`V1RDirectCloseAlignedHonest`, `V1RDirectCloseAlignedHonestTen`). The map with one block of `2^25` cells is stated for shapes with one accumulator.
- *Non-vacuity.* The reference block has at most 154 rows with a seventh power, and runs of every length below `q` exist that the game accepts on each map (`V1RDirectCloseAlignedNonVacuous`, `V1RDirectCloseAlignedNonVacuousTen`).

**The measured rows with a seventh power.** Sections 10 and 14 compare their bounds with the joint block's 1,739,022 rows, because the number of rows with a seventh power was not measured. It is now measured by a Rust probe of the benchmark's circuits (probe commit 5766dda4, `seventh-count/REPORT.md` of the design scratch, 2026-12-28). For the create transition the WASM block has 7,868 such rows of 1,132,258 and the interleaving block 109,164 of 606,748. The joint block was not built by the probe: its count is the sum, 117,032, and at most 16 rows of joining, 117,048. The largest of the transitions that the probe built gives 117,648. The number is fixed by the circuit and not by the trace. These are measurements and an inference, and no Lean fact.

What changes: the objection of section 14 to the block of `2^26` cells, "too little room by the count", compared a bound on the rows with a seventh power with the count of all rows. Against the measured count every map has room. The smallest bound, 412,111, holds the joint block with 295,063 rows to spare, and the bounds of sections 10 and 14 hold it with more than 1,600,000 to spare (Lean, `aligned_measured`, `measured_sevenths`, `hidden_measured_sevenths`, `alignedFirst_measured`). The bound of 7 steps in `2^24` cells of section 10, 161,511, which the count of all rows failed, holds too. The theorems still take the bound as a hypothesis on the block.

**Against 80,000 B, with the measured opening** (`size-measure/REPORT.md` of the design scratch, synthetic tables). The bytes outside Akita's part are those of `rHiddenShared`: 4,349 B with both accumulators and 3,965 B with one.

| Cells committed before the coins | Akita's part, measured | Total | Against 80,000 B |
|---|---|---|---|
| Both accumulators, one table of `2^26` | 75,612 to 75,741 B | 79,961 to 80,090 B | over at most samples, by up to 90 B |
| Both accumulators, one group of two tables of `2^25` | 75,585 to 75,704 B | 79,934 to 80,053 B | over at most samples, by up to 53 B |
| One accumulator, one table of `2^25` | 75,396 to 75,528 B | 79,361 to 79,493 B | inside by at least 507 B |

**With both accumulators the final proof is not inside 80,000 B on either map.** It needs the further savings of section 13 that are under construction: the 96 B of the index rounds would bring the largest samples to 79,994 B and 79,957 B. With one accumulator, which is every run of at most 4,290 steps, it is inside.

**The choice with both accumulators: two tables of `2^25` in one group.** It is 27 to 37 B smaller at the measured opening, and it leaves more than twice the room for the cubes. Both maps hold the measured circuits, so the bytes decide. The choice rests on one reading of the opening's interface that was not measured: that each table of a group of two is an aligned block of `2^25` cells of the main table and that this ties at no extra cost, as one aligned block does. The measurement of that shape used two synthetic tables. If that reading fails, the map with one block of `2^26` cells is proved to the same extent and costs the 27 to 37 B.

**Counted, measured, inferred, not proved.**

- Proved: everything under "What is proved on the maps".
- Measured: the rows with a seventh power of the WASM and interleaving blocks; the opening's size at each shape on synthetic tables.
- Inferred: the joint block's count as a sum and at most 16 rows; the 53 B of framing; that a group of two tables is two aligned blocks.
- Not proved: the opening argument's group is not an object of the Lean model. That a block is aligned, holds every cell that the first message fixes and meets no other range is proved. That the opening then needs no extra reduction to tie the group to the main table is an argument about the opening's interface and not a theorem.
- Not proved: that the honest table is zero at the idle cells of a block. The theorems say that no range of the main message meets the block and that the cells outside the first table and the points do not depend on the first message.
- Not stated: acceptance of the honest prover for the register with each `D` named once, on any map. It is stated for `rAligned`, which differs in the named message alone.
- Not restated: the theorems past the game (section 11) at the aligned setups.

## Changelog

- **The aligned cell maps, 2026-12-28.** Section 15: three cell maps with the cells committed before the coins in aligned blocks, one of `2^26` or two of `2^25` cells with both accumulators and one of `2^25` with one, are built by a permutation of the cells, with the fit, the knowledge bound and acceptance of the honest prover proved on each. The measured rows with a seventh power, at most 117,048 for the joint block, are within every bound. With both accumulators the total at the measured opening is 79,934 to 80,090 B and still over at most samples; with one it is inside.
- **The honest table with committed points, 2026-12-28.** Section 14: the cube cells of section 10 collide with the trees and start after them; the honest table is built on the new cell map and the honest prover of the register with committed points is accepted with probability 1 at v1's sizes, for a block within a stated bound. The cells committed before the coins are not an aligned block, both accumulators need more than `2^25` of them, and by the measured opening the register with both accumulators is outside 80,000 B at every shape that holds them.
- **Three further reductions constructed, 2026-12-28.** Section 13: the 7 index rounds send 3 elements after one that the prover names (96 B), each `µ` is named with its word (64 B with both accumulators), and the message leaves out the values that the last check is affine in, the first leaf value of each `τ` and each word's value less its `µ` (128 B with both). Each has the first game's bound for the same event. `rHiddenSolved` counts `3,773 + akita` and `4,061 + akita` B: with both accumulators 79,457 to 79,589 B at the measured opening with a precommitted table of `2^25` cells and 79,673 to 79,802 B with `2^26`, by count, with the opening as measured on synthetic tables at a precommitted shape that is not this register's, with the first message's shape not yet realised, for a protocol whose downstream soundness theorems are not yet restated. `η` committed stays a design, and the matrices' values are not checked against the deployed CCS's terms.
- **The size chain corrected, 2026-12-28.** Sections 5, 9, 10 and 11 no longer take 75,400 B for Akita's part: the totals are functions of it, stated at the re-measured 75,396 to 75,528 B for a precommitted table of `2^25` cells, with the 53 B of wire items that the count left out. Past the first refresh with both accumulators the total is 79,809 to 79,941 B by count at that shape, 59 to 191 B inside, and 80,025 to 80,154 B with the precommitted table of `2^26` cells that the register's first message needs as it is laid out. Section 12 records what the chain does not cover. Section 13 evaluates further reductions: the two values of each accumulator's `D` that were named twice are named once in a constructed register, `rHiddenShared`, with the same bound, which counts `4,349 + akita` B with both accumulators, 79,745 to 79,877 B at the baseline measurement. Everything else found adds to under 400 B and is not constructed, so the target of 600 B in the counted part is not reached.
- **The register with the points committed, 2026-12-28.** Section 11: the register of section 9's design is constructed at degree 4 with the bound of the setup for the same event, and counts 3,944 and 4,360 B outside the opening, 79,344 and 79,760 B with Akita's part at 75,400 B. Acceptance is conditional on a table that clears it. The theorems past the game are not restated for it.
- **The count and the honest table, 2026-12-28.** Section 10: the rows with a seventh power of the deployed circuits are bounded, the cube cells fit every table of `2^28` and `2^29` cells for a block within a stated bound, and with no hash accumulator the honest prover of the register of degree 4 is accepted with the cubes inside the table. Limitations 2 and 3 are rewritten. Past the first refresh the cells are counted and the table is not built.
- **Past the first refresh, 2026-12-28.** Section 8: the reduced protocol past the first refresh is constructed at degree 4, with the bound of the setup, and counts 5,256 and 7,112 B outside the opening, over the limit. Section 9: the sponge derivation is withdrawn, the design with hidden points counts 3,944 and 4,360 B, and its tie rows and its degree are proved. No register with hidden points is built.
- **Cube members and the second register, 2026-12-28.** First version. The reduced protocol is constructed with no hash accumulator, the count past the first refresh is of a design, and the target under 80 KB past the first refresh is not reached.
