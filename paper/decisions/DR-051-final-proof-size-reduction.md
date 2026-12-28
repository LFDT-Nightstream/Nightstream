# DR-051: A smaller final proof: cube members and a sum-check of degree 4

Status: **Proposed**, 2026-12-28, pending the owner's acceptance and cryptographic review. Nothing here is implemented in Rust. Lean has the reduced protocol with knowledge and conditional acceptance, for a run with no hash accumulator and, since section 8, for a run past its first refresh, and the counts. **The target of this record, a final proof under 80 KB past the first refresh, is not reached by what is constructed**: the constructed register past the first refresh counts about 80.7 KB with one accumulator and 82.5 KB with both. Section 9 has a design that counts 79.3 and 79.8 KB, with two of its lemmas proved and no register.

The record marks where each claim comes from. "Lean" means the named declaration in `formal/` proves it. "Computed" means arithmetic on stated numbers. "Measured" means a run that another record reports. "Inferred" means this record derives it and nothing checks it.

## Summary

DR-045 compresses the clear final verifier into one Akita argument. Its compact game runs one sum-check of degree 8, because a step circuit's rows hold a seventh power. Past the first refresh the final output is about 82.7 KB with one accumulator and 84.4 KB with both, above the owner's range of 75 to 80 KB.

This record lowers the degree of that sum-check from 8 to 4. The prover commits the cube `y = x^3` of each value that is raised to the seventh power, the row `x^7` becomes `y · y · x`, and one more row checks `y = x^3`. Every row then has degree 3, and with the equality factor the sum-check has degree 4.

| Question | Answer |
|---|---|
| What changes | Three more members of the batch hold cubes. A round's message is 3 elements of `E` with no hash accumulator, where it was 7 |
| What is proved | The rows with cubes agree with the rows of degree 7 wherever the cube rows vanish, so a table that clears the new batch clears the old one. The game around the new argument has the first game's knowledge bound, `queries / 2^119`, for the same event |
| What is built | The reduced protocol on the constructed setups of DR-045 section 11: for a run with no hash accumulator (section 4) and for a run past its first refresh (section 8) |
| What is not built | A register with each accumulator's points `α` and `τ` out of the clear (section 9), and an honest table with cubes at v1's sizes (section 6) |
| Bytes outside the opening | Before the first refresh: 2,744 where there were 4,808. Past it, constructed: 5,256 and 7,112 where there were 7,256 and 9,048 |
| Against 80 KB | Before the first refresh: about 78.5 KB, inside. Past it, constructed: about 80.7 and 82.5 KB, outside by 0.7 and 2.5 KB |
| What would close the gap | Keeping `α` and `τ` of each accumulator committed (section 9): 3,944 and 4,360 B outside the opening, about 79.3 and 79.8 KB by count. The register is not built |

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
- Past the first refresh with `a` accumulators, constructed (section 8): `425 + 232 a`, where the setup with degree 8 sends `683 + 224 a` (Lean, `accCubedRegisterShape_elements`, `rAccReduced_shape`, `accCubedRegisterShape_saving`). A round sends 4 elements where it sent 8. The named values grow by the three cube lanes' values and four values of `E` for each accumulator's tower member. The first version of this record counted a design at `421 + 228 a`. The constructed register names both coordinates of each accumulator's value `D` once more, which is `4 + 4 a` elements more.
- Past the first refresh with hidden points, a design (section 9): `441 + 52 a` (Lean, `hiddenPointsShape_elements`).

| Case | Outside, degree 8 | Outside, with cubes | Akita's part (measured) | Total with cubes | Against 80 KB |
|---|---|---|---|---|---|
| One step | 3,832 B | 2,216 B | 69.8 KB | about 72.0 KB | Inside |
| Up to 7 steps | 4,232 B | 2,424 B | 74.6 KB | about 77.0 KB | Inside |
| 64 or 65 steps, `2^28` cells | 4,808 B | 2,744 B | 75.8 KB | about 78.5 KB | Inside; it was over by 0.6 KB |
| The same, `2^29` cells | 4,840 B | 2,776 B | 74.9 to 75.4 KB | about 77.7 to 78.2 KB | Inside |
| Past the first refresh, one accumulator | 7,256 B | 5,256 B (constructed) | 75.4 KB | about 80.7 KB | Over by 0.7 KB |
| Past the first refresh, both, the largest | 9,048 B | 7,112 B (constructed) | 75.4 KB | about 82.5 KB | Over by 2.5 KB |
| The same with hidden points, one accumulator | 7,256 B | 3,944 B (design) | 75.4 KB | about 79.3 KB | Inside by count |
| The same with hidden points, both | 9,048 B | 4,360 B (design) | 75.4 KB | about 79.8 KB | Inside by count |

The rows marked constructed, and those with no hash accumulator, count the messages of a constructed register (Lean, `rRegisterReduced_shape`, `rRegisterReduced_shape_both`, `rAccReduced_shape`). The two rows with hidden points count a design for which no register is constructed. Every total is a count plus Akita's measured part, and no row is a measured argument. Lean states the totals with Akita's part as a parameter (Lean, `compactCubed_against_limit`, `pastRefresh_against_limit`): at most 78,544 B before the first refresh; 80,656 and 82,512 B past it for the constructed register with 75,400 B for Akita's part; and at most 79,344 and 79,760 B for the design with hidden points when Akita's part is at most 75,400 B. The design fits 80,000 B for any Akita's part of at most 75,640 B.

## 6. Limitations

1. **Past the first refresh the constructed register is over 80 KB.** Section 8 constructs it at degree 4. Its count with Akita's measured part is 80,656 B with one accumulator and 82,512 B with both. The register that would fit, section 9, is a design.
2. **No honest table with cubes is shown at variant R's sizes.** `Extension.ofCubes_table` gives one from cells that are inside the table, distinct and unread. At v1 the batch has `2^33` rows and the main table `2^29` cells, so a cube lane cannot have a cell a row. It needs a cell only at a row whose source value is not zero, so it needs a bound on the rows of a step circuit that hold a seventh power. `RDirectCloseCubed` takes any circuits and has no such bound, and the table of DR-045 section 11 has cells of `ℤ_q`, which the cubes are but which is not proved here. So acceptance at v1 is conditional on a table that holds the cubes.
3. **The cube cells may need a larger table.** They are more cells of the main table. If they push it from `2^29` to `2^30` cells, the opening is about 8.6 KB larger (measured, DR-045 section 6), more than the cubes save. The number of rows with a seventh power in the deployed circuits is not measured here.
4. **The limits of DR-045 stand**: interactive coins, ideal openings or an opening knowledge with no number, counts in place of measurements outside Akita's part, and no Rust.

## 7. Other reductions, as first estimated

The room outside the opening past the first refresh is 575 elements, and the design with cubes sends 649 and 877. Of these, 208 an accumulator are `α` and `τ` in the clear. The estimates below are inferred.

1. **Derive `α` and `τ` from a sponge state** (DR-045 section 9, option 2). About 3.1 KB less with both accumulators. With cubes: about 79.3 KB with both.
2. **Put `α` and `τ` behind committed tensor tables.** Each point is split in `t` pieces whose equality tables are committed before the challenges, and the verifier reads `t` values of `K` a point. With cubes: about `421 + (28 + 8 t) a` elements, which is 465 and 509 at `t = 2`, about 79.1 and 79.5 KB. The tables have to fit the first table, and the rows that tie them to the committed points are not designed.
3. **Smaller**: stopping the lanes' rounds after the 26 row variables for the bundled claims, about 96 B; the first round's known sum, about 32 B.

Either of the first two with the cubes would bring every case under 80 KB by these estimates. Neither is built or proved. Section 9 corrects both estimates.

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

**What is not shown.** That an honest run has a table that holds the cubes inside `2^29` cells. Limitation 2 of section 6 stands for both registers.

## 9. Hidden points: the design that fits

**The first option of section 7 does not match the protocol.** In ePrint 2025/753 and in `foldClaim` (`formal/ProtogaLattice/Spec/Accumulation/Hash/Step.lean`), a new accumulator's `τ` is the fold of the earlier claims' `τ` by the challenge `γ`, and its `α` is the point of the second sum-check, whose coordinates are drawn one a round after that round's message is absorbed. Neither is the squeeze of one sponge state. A verifier that recomputes them reads every round's message, which is more than the points (inferred from the code).

**One point hidden is not enough.** Beside an opening of 75,400 B there is room for 575 elements. With both points of two accumulators in the clear, the statement, the depths, the points and the main sum-check are 535 elements, and 33 rounds need at least 66. With `τ` alone hidden the same parts are 335, and with 33 rounds of 4 elements of `E` they are 599 (Lean, `pastRefresh_room`). So with both accumulators both points leave the clear.

**The design.** The prover keeps `α` and `τ` in the first table, as it keeps the rest of the accumulator's instance. Nothing of them is sent.

1. *Half tables of `eq`.* For `τ` of 26 coordinates the prover commits the tables `eq(τ_low, ·)` and `eq(τ_high, ·)` of `2^13` cells of `K` each, and the same for `α`. `eq` on all coordinates is the product of the two (Lean, `eqVal_split`, `binEquiv_split_mod_div`).
2. *Tie rows.* Each half table is the leaves of a committed binary tree. The root is 1, and at each node two rows tie its children to it and to one coordinate of the committed point: `child₁ = parent · τ_c`, of degree 2, and `child₀ + child₁ = parent`. Where the rows vanish the leaves are `eq(τ, ·)`, with no error (Lean, `eqTieRow`, `eqTieSum`, `eqTied_leaves`; the honest tree is tied, `eqTree_tied`). All trees' rows sit in one more member of the batch at different rows.
3. *The bundled sum reads the half tables.* Its summand is `eq_low · eq_high · comb`. The combination has total degree 5, but in each round one of the two factors does not depend on the round's variable, so the round polynomial has degree 4 and the sum-check's degree does not grow (Lean, `splitEq_rounds`, `splitTruth_nil`, `splitTruth_final`).
4. *The evaluation claim joins the sum-check.* The claim `ŵ(α) = μ` on the accumulator's codeword is the sum over the rows of `eq(α, ·)` times the codeword, a second sum of degree 3 with the half tables, mixed into the same sum-check by the same challenge. It ends in the half tables' values, `μ`, and a linear form of the committed coefficients at the sum-check's point, which the verifier weighs itself.

**The count** (Lean, `hiddenPointsShape`, `hiddenPointsShape_elements`, `hiddenPointsShape_breakdown`): of each instance only `η` is shown. The named values are the constructed register's, one tie member's eight, and for each accumulator six values of `K`: four half tables at the point, the coefficient form and `μ`. That is `441 + 52 a` elements: 493 and 545, which are 3,944 and 4,360 B.

**The error** (inferred). No challenge is added. The tie rows hold exactly, the second sum is mixed by the challenge that mixes the bundled sums, and every draw's size stays under 300, so the bound for a restoration stays `2^−119`. The event changes: the accepted claim no longer names `α` and `τ`, so it says that some committed `α` and `τ` satisfy the relaxed predicate.

**What is proved and what is not.** The tie rows' soundness and completeness, the split of `eq`, and the degree of a sum with two half tables are proved for every field. The register is not built: `accSetup` shows `α` and `τ` in its view and its fourth member weighs the table by `α`, and this record does not change `accSetup`. It needs a setup whose view has `η` alone, the tie member, the two sums as an `Extra.Side` with two claims a kind, and the binding of the relaxed predicate from them. The count of this section is of the design.

**Counted and measured.** Every number of bytes outside the opening in this record is a count of a message type that Lean states. Akita's part, 75,400 B at `2^29` cells, is one measurement on synthetic tables (DR-045 section 9). The trees add `2^17` cells of `ℤ_q` for an accumulator, far below the table's `2^29`, and no measurement here checks that the opening stays at 75,400 B with them and with the cube cells.

## Changelog

- **Past the first refresh, 2026-12-28.** Section 8: the reduced protocol past the first refresh is constructed at degree 4, with the bound of the setup, and counts 5,256 and 7,112 B outside the opening, over the limit. Section 9: the sponge derivation is withdrawn, the design with hidden points counts 3,944 and 4,360 B, and its tie rows and its degree are proved. No register with hidden points is built.
- **Cube members and the second register, 2026-12-28.** First version. The reduced protocol is constructed with no hash accumulator, the count past the first refresh is of a design, and the target under 80 KB past the first refresh is not reached.
