# DR-045: The compression game of the direct close

Status: **Proposed**, 2026-12-26, pending the owner's acceptance and cryptographic review. Nothing here is implemented in Rust. Lean states the game, proves its knowledge with ideal openings and under Akita's opening knowledge, its reduction to the clear final verifier of DR-044 check by check, its composition with a bound for the clear verifier, completeness at the level of the claims and of the run for a complete register, and a count of the final output outside the opening. A setup of the game is constructed for a run with no hash accumulator only, in section 11 (limitation 1). Section 9 adds a compact game with fewer bytes outside the opening, its counts, and two parts of its setup at the deployed instance. The compact game has the first game's theorems of knowledge, composition, the composed experiment and completeness at the level of the claims. It has no theorem that its run accepts the honest prover. Section 10 corrects the model of the opened positions: in the games of sections 1 to 9 the verifier's view holds positions that are computed from the whole accumulated message, which a verifier that holds a commitment cannot compute. The game of section 10 draws the positions as the verifier's coins and concludes a relaxed predicate, and it is the game that a register and an implementation should target. Section 11 constructs the setup of the game of section 10 for a run before its first refresh, at the deployed instance, and with it the game's theorems for such a run take no setup as a hypothesis; a run past its first refresh has no constructed setup. Every size in this record is a count of a specified layout plus a measurement of Akita's commitments and opening alone, on synthetic dense tables, on a probe branch; no whole argument is measured, for one step or for more. The record concerns the two-slot scheme, which is outside deployed v1 (DR-027 governs v1).

The record marks where each claim comes from. "Lean" means the named declaration in `formal/` proves it. "Computed" means arithmetic on stated numbers. "Measured" means a run that another record or note reports. "Read" means the cited file says it. "Inferred" means this record derives it and nothing checks it.

## Summary

DR-044 fixes the clear final verifier of variant R, `DirectCloseAccepts`. This record specifies the public-coin game that compresses it into one Akita argument, on DR-034's direct path, and proves what the game gives.

Under the direct close nothing that the final verifier accepts depends on the lattice commitment. A fold verifier whose accumulator is never decided binds nothing. The proved and the heuristic security both rest on the hash certificates and Poseidon2 alone. The scheme as closed this way is hash-based, with a lattice fold that gives no assurance, unless the optional slot check of DR-043 is added. The game of this record compresses that verifier and adds nothing for the lattice fold.

| | |
|---|---|
| The game | Statement and first table; consistency point; main table; batching challenge; a sum-check for each accumulator's bundled-system claim; DR-034's direct game on both tables with one scalar main sum-check and one opening (Lean, `DirectCloseCompression.game`) |
| Opened positions, games of sections 1 to 9 | The spot-check decider's own draw on the permutation from the accumulator and its whole message. The verifier's view holds them, so those games model a verifier that is given the positions. Superseded by section 10 |
| Opened positions, game of section 10 | The verifier's coins, drawn after the first message. The spot check is a count for one fixed word, with density at most `2^-121` for both kinds at 134 positions (Lean, `direct_close_coin_spot_count`, `rSpotDraw_values`). The conclusion is the relaxed predicate `DirectCloseRelaxed`, not `DirectCloseAccepts` (Lean, `DirectCloseCoin.game`, `sound`) |
| Knowledge, ideal openings | The verifier accepts two tables whose clear claim `DirectCloseAccepts` rejects with probability at most `Q · ε` (Lean, `DirectCloseCompression.sound`); `ε ≤ 2^-119` at v1 for sizes of at most 300 (Lean, `V1RDirectCloseCompression`) |
| Knowledge, Akita's openings | At most `Q · ε + εAkita` under `OpeningKnowledge` for this game (Lean, `real_sound`). `εAkita` has no number |
| Composition | Game error, clear verifier's error and `εAkita` as three terms (Lean, `composed`, `composed_real`). For the ideal step circuits and an idealised register the game and the ideal direct close are one experiment with one inequality (Lean, `direct_close_composed_extraction`; for the game of section 10, `direct_close_coin_composed_knowledge`; limitation 2) |
| Deployed circuits | Two named hypotheses, `two_slot_direct_close_transfer` and `OpeningKnowledge`, and a setup of the game that no theorem constructs, which is a third hypothesis. The two conclusions are about two experiments that no theorem links (Lean, `V1RDirectCloseCompressionDeployed`) |
| The constructed setup (section 11) | For a run with no hash accumulator: the statement, both depths and one table of cells of `ℤ_q`; a register of the kinds' shared step lanes, the closing lane with no opening and the clear check. `binds` proved; knowledge for `DirectCloseAccepts` on any `O` at `queries / 2^119`, with 9 and 10 children (Lean, `rRegisterSetup`, `V1RDirectCloseSetup`, `V1RDirectCloseSetupDeployed`). The run's completeness is proved from cells that open; the honest cells are not constructed. No setup with a hash accumulator |
| Outside the opening, as the game sends it | 985 elements for one step; `1013 + 8m` before the first refresh, 1,533 at 65 steps; `1019 + 1224a + 8m` past it, 4,499 with both accumulators and 129 steps (Lean, `oneStep_elements`, `beforeRefresh_elements`, `pastRefresh_elements`) |
| Against 75 to 80 KB | One step: about 77.6 KB, inside. 65 steps: about 88.5 KB as sent, outside by about 8.5 KB. Past the first refresh: about 111.4 KB as sent, outside by about 31 KB. Each total, the one-step total included, is the count of this record's layout plus the measured Akita commitments and opening; none is a measurement of the argument (section 6) |
| The compact game (section 9) | The same five parts of the same two tables, with one sum-check for every lane and both bundled claims, encoded rounds, shared lanes, and only `α`, `τ`, `η` of an instance in the clear (Lean, `DirectCloseCompact.game`, `sound`, `real_sound`, `V1RDirectCloseCompact`) |
| Outside the opening, compact game | 479 elements for one step; 601 to 605 before the first refresh at any number of steps; 903 with one accumulator and 1,127 with both past it (Lean, `compactOutput_cases`) |
| Compact game against 75 to 80 KB | One step: about 73.6 KB, inside. Before the first refresh: about 78.8 KB up to 7 steps, 79.7 to 80.6 KB at 64 and 65 steps, at the limit. Past the first refresh: about 82.6 KB with one accumulator and 84.4 KB with both, over by 2.6 and 4.4 KB. Each total, the one-step total included, is a count plus the measured Akita part (computed, section 9) |
| The one-step case and the live benchmark | Same form of game, another register. The benchmark's measured size does not apply unchanged (section 7) |

## Problem

- **DR-044 left the Akita stage open.** It fixed the statement, `DirectCloseAccepts` on Poseidon2, and specified no argument for it.
- **The operator's rule is the size.** The final output has to stay around 75 to 80 KB on the live benchmark, and the scheme has to stay a true IVC. Every other choice follows that.
- **The clear verifier is too large to wrap as a circuit.** It absorbs two messages of `2^23` base elements and evaluates up to 129 circuits of `2^26` rows. So the game commits the tables and proves the checks over them, as DR-034 does for the single-lane scheme.

## Decision

### 1. The game

`DirectCloseCompression.game` (Lean, `Proofs/IVC/Scheme/TwoSlotRDirectCloseCompression.lean`), on a permutation `O`, with challenges in a field `E` over which the accumulators' field `K` is an algebra. At v1 `E = F_q[u]/(u^2 − 2)` and `K` is the degree-4 extension.

1. **Statement and first table** (`CloseOpening`). The step count `n`, `z_0`, `z_n`, and for each kind with a hash accumulator its instance, its message `w` and the coefficient vector `c` of the message's interpolant.
2. **Opened positions** (`spotPlaces`). Those that the spot-check decider's sponge on `O` gives the accumulator's root, its claim and `w`.
3. **Consistency point** `ρ` of `E^ℓz`, with the bad set `pointBad`.
4. **Main table** (`CloseBody`). The last running instance and side state, each kind's pending steps and the last step with their assignments, and for each kind the paths and the opened symbols of its positions.
5. **Batching challenge** `γ` of `E`, with the bad set `batchBad`.
6. **Bundled sum-check** for each kind with an accumulator (`bundlePart`): `ℓ₀ + ℓ₁` rounds from the claimed `η`, with round polynomials over `K` and challenges in `E` (`subfieldSumcheck`), after which the prover names the values that the sum-check ends in.
7. **DR-034's direct game** `DirectFresh.jointGame` on both tables as one packed table: the batched fresh sum-checks of the lanes, the lanes' named values, and one scalar main sum-check that ends in the opening.

The verifier's own computations, the final check of each bundled sum-check, the batches and the weight tables, are functions of its view of the transcript: the statement, the instances, the opened positions and the two challenges (Lean, `CloseView`, `CloseTranscript.view`). The view has no field for a cell of a table, but it is not free of the tables: its positions are `spotPlaces`, a function of every cell of the accumulator's message. A verifier that holds the first table's commitment and not the message cannot compute this view. An earlier revision of this record said that the view holds no cell of a table; that was wrong. Section 10 has the game whose view holds drawn positions.

Adaptations of the game as it was first described, each with its reason:

- **`γ` is drawn after the main table.** The opened symbols are cells of the main table. A `γ` drawn before they are fixed batches nothing: the prover would pick symbols after seeing it.
- **One `ρ` and one `γ` serve both kinds.** The bad sets are unions, so the densities are `2ℓz/|E|` and `(t_light + t_refresh + 2)/|E|` (Lean, `pointBad_density`, `batchBad_density`).
- **The statement carries each accumulator's whole instance**, 248 elements a kind, and not a digest with claim points. The clear verifier opens the accumulator digest of the side state against the instance, and the lanes read the instance.
- **The joint claim's bad challenges are two sets in two stages**, the point's and then the batch's, in place of the one set `jointExceptions` over pairs. The game draws them at different moves.
- **The prover's messages may be absent** (`Option`), so that a prover can abort and the result type stays one type.
- **The game covers claims with a proof**, `n ≥ 1`. A claim of no step has no proof and needs no argument.
- **The bundled-system claim is a sum-check over `K` with challenges in `E`.** Its end values and the joint claim's linear forms are named values of the one register, so there is one main sum-check and one opening point.
- **Weight tables are computed in the clear** by the verifier (section 8).

### 2. How the drawing of the positions reduces to the clear verifier's

This section describes the games of sections 1 to 9, and section 10 supersedes it as the model of a verifier that holds commitments. What follows is true of those games as Lean states them: they are games of a verifier that is handed the sponge's positions.

With ideal openings the committed first table is the message. So the game's positions are defined as the spot-check decider's own: `spotPlaces` is `spotPositions` of `spotSqueezeOn` on `O` at the accumulator and `w`. An accepted transcript then gives `DirectCloseAccepts` on `O` literally, by `run_spotDecideM`, and the bound that DR-044 proves for the clear verifier's spot check (`spotDecide_sound` inside `V1RDirectCloseSound`) applies to the clear claim with no change. The game adds no term for the positions, and no new spot bound is stated (Lean, `directCloseAccepts_of_checks`, `game_avoids`).

What is not covered. In the deployed protocol the sponge absorbs the commitment of the first table and not the message. Two commitments to one message, for example with another `c` or other padding, draw other positions, so a prover can grind over commitments. The ideal game has no commitment and draws from `w` alone; `c` is not absorbed. In these games the step from positions drawn from the commitment to positions drawn from the message is parked inside the opening-knowledge hypothesis and its `εAkita` (inferred). That is more than an opening hypothesis should carry, and section 10 removes it: there the positions are the verifier's coins and the hypothesis is about openings alone.

### 3. The reduction, check by check

`directCloseAccepts_of_checks` (Lean) gives each conjunct of `directCloseAccepts_iff` from one part of what the game shows.

| Check of the clear verifier | Part | Game component |
|---|---|---|
| `1 ≤ n < q` | `LaneChecked` | The public statement |
| The last public input's output half is the claimed state's hash | `LaneChecked` | The public statement against the last step's public input in the main table |
| Both slot depths within the cap | `LaneChecked` | The public statement and the running instance's cells |
| The pending and accumulator digests open | `LaneChecked` | The closing lane |
| Every uncertified step's circuit | `LaneChecked` | One direct fresh lane a step |
| At most `cap` pending steps a kind | `LaneChecked` | The main table's layout |
| Each path has the tree's height and runs to its position | `PathsOpen` | The closing lane, with the positions as public inputs |
| Each path opens its symbol under the root on `O` | `PathsOpen` | The closing lane |
| The opened symbol is the symbol of the codeword of `w` at the position | `JointClaimed` | The joint claim `JointClaim` on the two tables |
| The positions are the decider's draw | by definition | `spotPlaces` |
| The claim's evaluation holds of the codeword of `w` | `JointClaimed` | The joint claim |
| The claim's bundled-system part holds of `w` | `Bundled` | The bundled sum-check |

The closing lane `closeLaneFC` checks the digests and the paths. It does not derive the positions, does not check that a leaf is the codeword's symbol, checks no accumulator claim, no step circuit, no output half, no step count and no depth cap (read, the module docstring of `Implementation/FPrime/TwoSlot/CloseLane.lean`, section "What the lane does not check"). At 134 openings a kind it has 860,880 columns and 866,935 rows, below `2^20` (Lean, `closeLane_r_134`).

`game_avoids` (Lean) then shows the five parts off the bad sets: `jointGame_avoids` clears the register, the setup's field `binds` turns a cleared register into `LaneChecked`, `PathsOpen`, `JointAccepted` and the true named values, the bundled sum-check gives `Bundled`, and the two bad sets turn `JointAccepted` into `JointClaimed` (`card_consistencyHolds_le`, `card_batch_bad_le`).

### 4. Knowledge and completeness

- **Ideal openings.** For a setup whose draws fit with error at most `ε` (`Fits`), a prover with `Q` queries in the state-restoration experiment makes the verifier accept two tables whose clear claim `DirectCloseAccepts` rejects on `O` with probability at most `Q · ε` (Lean, `DirectCloseCompression.sound`). The extractor reads the two tables and does not rewind.
- **Akita's openings.** Under `OpeningKnowledge S.game winsOf (CloseForged O) Q εAkita`, each prover wins with probability at most `Q · ε + εAkita` (Lean, `real_sound`). The hypothesis is DR-028's, in the form of DR-043. `εAkita` is a term of its own and is never added to a count of permutation queries.
- **At v1.** With `|E| = q^2`, 134 positions a kind, a bundled degree of at most 300, batches of at most 300 for rounds, degree and members together and at most 298 lanes and named values, `ε ≤ 2^-119` (Lean, `V1RDirectCloseCompression`, `V1RDirectCloseCompressionTen`, `three_hundred_le`). At `2^64` queries of the state-restoration experiment that is `2^-55` (computed).
- **Completeness at the level of the claims.** For a clear claim that `DirectCloseAccepts` accepts and coefficients of which each message is the systematic message, the honest transcript holds that claim, has all five parts at every challenge, and neither challenge has a bad value (Lean, `honest_claim`, `honest_checks`, `honest_off_bad`). That the game's run accepts the honest prover is a separate theorem, for a complete register (limitation 3).

### 5. Composition

- **With a bound for the clear verifier.** For any property `Fails` of a clear claim, such as that an extractor returns no valid run: the game's verifier accepts two tables whose clear claim fails with probability at most `Q · ε` plus the probability that the clear verifier accepts that claim on `O` and it fails (Lean, `composed`). With Akita's openings and a bound `δ` on the second, at most `Q · ε + δ + εAkita` (Lean, `composed_real`).
- **With the ideal direct close.** For every permutation and certificates within the bound that verify and open the export digests, the ideal final verifier accepts each clear claim that the clear one accepts (Lean, `directCloseIdealAccepts_iff`, as `V1RDirectCloseCompression` restates it). So a transcript that the game accepts on `σ` yields, except on the game's bad paths, a clear claim to which `V1RDirectCloseSound` applies: below a `2^-54` share of the permutations, the extractor returns a valid run or a collision. For the ideal step circuits and a setup on every permutation the two bounds are one inequality in one experiment, `queries · ε + directError` (Lean, `direct_close_composed_extraction`, `V1RDirectCloseComposed`; limitation 2 states its scope).
- **The deployed circuits.** Under `two_slot_direct_close_transfer` at the deployed instance, `OpeningKnowledge` for the game on Poseidon2, and a setup of the game on Poseidon2, which no theorem constructs and which is therefore a third hypothesis: the conclusion `V1RDirectCloseDeployedKnowledgeSoundStatement` holds at the transfer's error, and each prover with Akita's openings makes the verifier accept a statement with no accepted clear claim with probability at most `Q/2^119 + εAkita` (Lean, `V1RDirectCloseCompressionDeployed`). The two conclusions are about two experiments, the first over a sampled seed and two machines' tapes and the second over the game's coins at a fixed seed, and no theorem links them. The proposition now asks that each decider opens at least 134 positions; without that it is false for a decider with no position.

### 6. The final output and its size

The final output is `CloseOutput` (Lean, `Proofs/IVC/Scheme/TwoSlotRDirectCloseOutput.lean`): the part outside the opening, the tables' commitments, and one Akita opening. Outside the opening (`CloseOutside`): `n`, `z_0`, `z_n`; each accumulator's instance; each bundled sum-check's round polynomials and named values; the round polynomials of the step lanes' batch and of the closing lane's batch; the register's named values; the round polynomials of the scalar main sum-check. The transcript's tables do not appear: they are behind the commitments.

The count is of the game as it sends its messages: every round polynomial with all its coefficients, 2 base elements for an element of `E` and 4 for one of `K`, so 16 and 32 bytes (Lean, `CloseShape.elements`, `CloseOutside.card`).

| Case | Shape | Elements outside the opening | Bytes | Commitments |
|---|---|---|---|---|
| One step, no hash accumulator | Step lane of 26 rounds and degree 8, closing lane of 20 rounds and degree 8, 2 lanes of 4 values, main sum-check of 22 rounds | 985 | 7,880 | 1 |
| `m` uncertified steps before the first refresh, `m ≤ 65` | One batch for the step lanes, `m + 1` lanes, main sum-check of 28 rounds | `1013 + 8m`; 1,533 at 65 | 12,264 at 65 | 1 |
| Past the first refresh, `a` accumulators, `m ≤ 129` | Also 3 lanes and one bundled sum-check of 26 rounds and degree 8 over `K` for each accumulator, main sum-check of 29 rounds | `1019 + 1224a + 8m`; 4,499 at `a = 2`, `m = 129` | 35,992 | 2 |

(Lean, `oneStep_elements`, `beforeRefresh_elements`, `pastRefresh_elements`, `closeOutput_bytes`.) The tables fit the cells of those main sum-checks: `2^21 + 2^20 ≤ 2^22`, `65 · 2^21 + 2^20 ≤ 2^28`, and `129 · 2^21 + 2^20 + 2 · 2^24 ≤ 2^29` (Lean, `closeTable_cells`). The shapes are this record's layout. No setup of the game is constructed with them.

The bytes of the commitments and the opening are measurements. No theorem states them. Only Akita's commitments and opening are measured, on synthetic dense tables of the stated sizes, and not on tables of a run of the direct close. No argument of this record is run or measured as a whole, for one step or for more: every total below is the count of this record's layout, which no constructed register backs (limitation 1), plus that measurement. The measurements are those of the size probe on branch `nico/direct-close-size-probe`, commit a4b07cc8 (measured there, not on this branch): an Akita single-group opening of dense cells is 69.3 KB at `2^22`, 74.1 KB at `2^24`, 75.3 KB at `2^28`, 74.4 KB at `2^29` and 83.0 KB at `2^30`; a commitment is 471 B at every size; a second precommitted table of `2^24` or `2^25` cells beside a `2^28` main table changes the opening by under 100 B and adds 479 B. Commitments and opening together at the direct close are 76.2 KB at 65 steps and 75.4 KB at 129 steps. The 76.2 KB figure carries a second commitment. The 65-step case before the first refresh has one committed group, for which the figure is the single-group opening and one commitment, 75.3 + 0.47 = about 75.8 KB (computed). The table below keeps the 76.2 KB for the first game, so its 88.5 KB is about 0.4 KB high; section 9 uses 75.8 KB. Earlier measurements of Akita's opening are in DR-028, DR-034 and DR-037.

**Verdict against 75 to 80 KB** (computed: the proved count of the layout plus the measured commitments and opening; no row is a measured argument).

| Case | Commitments and opening | Outside, as sent | Total | Against 80 KB |
|---|---|---|---|---|
| One step | 69.3 + 0.5 KB | 7.9 KB | about 77.6 KB | Inside by the count; not measured |
| 65 steps | 76.2 KB | 12.3 KB | about 88.5 KB | Over by about 8.5 KB |
| 129 steps, both accumulators | 75.4 KB | 36.0 KB | about 111.4 KB | Over by about 31 KB |

- **One step is inside by the count.** The 7.9 KB outside the opening are a count of the layout and the 69.8 KB are Akita's measured part at a table of `2^22` synthetic cells. The one-step argument is not built or measured, the count assumes a round degree of 8 that is not proved for the deployed circuits, and no register is constructed. DR-034's compressed round encoding would lower the count further.
- **A run of 2 to 65 steps does not fit as sent.** Already at a main table of `2^24` cells, up to 7 steps, the total is about 82.7 KB (computed: 74.1 + 0.5 + 8.1). The cheapest change is the encoding and the lanes, not the game: DR-034's round compression, and shared lanes in place of one lane a step. The probe extrapolates the whole argument to 83.3 to 84.4 KB with shared lanes and to 88 to 93 KB with one lane a step (computed there from the encoding; not measured). So with the cheapest change this case is still over by about 3.3 to 4.4 KB.
- **A run past the first refresh does not fit.** As sent it is over by about 31 KB. Of the 36.0 KB outside, 15.2 KB are the two bundled sum-checks over `K` (computed: `2 · (26 · 9 + 4) · 32`), 7.9 KB the two instances, and 8.7 KB the named values of 136 lanes. The cheapest changes, in order: shared lanes; one bundled sum-check for both kinds under a batching challenge, which halves 15.2 KB; DR-034's round compression. The probe's extrapolation with shared lanes, 83.3 to 84.4 KB, is the best figure in hand, and it is over by 3.3 to 4.4 KB.
- **The main table must stay at or below `2^29` cells.** At `2^30` the opening is 8.6 KB larger (measured, the probe). `closeTable_cells` shows the layout of this record does.

So by these counts the target is met for one step and missed for longer runs, by about 3 to 4 KB at best and more as the game is sent. Meeting it needs fewer bytes outside the opening than the direct path's encoding gives, or a smaller opening.

### 7. Is the one-step case the live benchmark's game?

No. It has the same form and another register.

- **Same form.** With no hash accumulator the argument is `DirectFresh.jointGame` on the register and the packed table, with no sum-check before it, and neither challenge has a bad value, so a verifier need not draw them (Lean, `argument_of_no_accumulator`, `bad_of_no_accumulator`). That is the form of the benchmark's game: one table and DR-034's direct game (`RegisteredLanes.openingGame`).
- **Another register.** The benchmark's register is the six lanes of the single-lane scheme, with 22, 22, 21, 21, 21 and 20 rounds over a table of `2^24` cells in DR-034's count, `2^22` at this revision (read, DR-034; measured, the probe). The one-step direct close has variant R's step lane of `2^26` rows and `2^21` columns and the closing lane of 866,935 rows, over a table of `2^22` cells.
- **So the measured 76,173 to 77,698 B do not apply unchanged.** The live benchmark's joint proof at this revision is 75,437 B, with an opening of 69,289 B over a `2^22` table, and the ledger-wrapped proof is 80,593 B (measured, the probe). The one-step case has the same table size, so the same opening is the estimate, and the difference is outside the opening: 7,880 B as sent here against 6,148 B there (computed).

### 8. The weight tables

The verifier computes the weight tables of the joint claim in the clear (`WeightTableCost.lean` counts the work). The alternative is to prove each weight table's evaluation inside the argument by a sum-check, which `WeightStructure.lean` shows has round degree 22 for `ν = 21` or 26 for `ν = 25`. Over 21 rounds that is `21 · 23 = 483` or `21 · 27 = 567` elements of `E` for each such sum-check, 7.7 or 9.1 KB (computed). Section 6 shows there is no room for it, so the tables stay in the clear.

### 9. The compact game

Section 6 puts only the one-step case inside 75 to 80 KB. This section changes the game's messages, not what it shows: the compact game `DirectCloseCompact.game` (Lean, `Proofs/IVC/Scheme/TwoSlotRDirectCloseCompact.lean`) shows the same five parts of the same two tables, so the reduction of section 3 applies unchanged (`directCloseAccepts_of_checks`). The game of sections 1 to 8 stays as it is, beside this one.

**The messages.**

1. The prover names a first message. The first table of the clear claim is read from it (`opening`).
2. The verifier draws the consistency point `ρ`.
3. The prover names a main message, from which the main table (`body`), the packed table of cells and the values shown in the clear are read.
4. The verifier draws the batching challenge `γ` and a mixing challenge `ζ`.
5. **One sum-check** for every lane of the register and for both kinds' bundled claims (`DirectFresh.sharedGame`, Lean, `Proofs/Compression/Fresh/Direct/SharedClaim.lean`). The lanes are one batch. The bundled claims ride on the same rounds and the same challenges as a side claim.
6. The prover names the named values, and the scalar main sum-check runs on the packed table with two elements a round (`DirectFresh.compactMainGame`).

**What changed, and why each change is sound.**

- **One sum-check in place of four.** The step lanes' batch, the closing lane's batch and the two bundled sum-checks become one. A sum of true round polynomials is the true round polynomial of the sum (Lean, `RoundTruth.add`, `RoundTruth.sum`, `RoundTruth.const_mul`), and a sum over fewer variables pads to more (`roundTruth_pad`). The verifier's final check splits the last value into the lanes' part and the side claim's (`sharedGame_avoids`).
- **Round polynomials over `E`.** A bundled claim is over `K = F_{q^4}` and its true rounds are over `K`. The game takes coordinates of `K` over `E`, linear forms that vanish together only at zero, applies them to the claim and to the round polynomials (`mapCoeffs`, `RoundTruth.restrict`), and mixes the `2 · coords` coordinate claims by powers of `ζ` (`mix`). A wrong bundled claim leaves a nonzero polynomial in `ζ` of degree below `2 · coords`, so `ζ` misses it except with probability `2 · coords / |E|` (`claimed_of_mix`, `Fits.mix`). At v1 `coords = 2` on the basis `1, v` (Lean, `rCompactField`). The sum-check challenges stay in `E`, embedded in `K`, as in the bundled sum-check of section 1.
- **Encoded rounds.** A round's message is the message of a `RoundCodec` (Lean, `Proofs/Compression/Game/CodedSumCheck.lean`). `RoundCodec.derived` sends `d + 1` elements for degree `d + 1` and the verifier derives the missing coefficient from the running claim. `RoundCodec.quotient` sends `d` elements when the polynomial is a known linear factor times a quotient, DR-034's encoding. The codec is a parameter of the game, and every decoded polynomial has the degree and the sum that the check needs by the codec's own fields (`codedSumcheck_avoids`), so no encoding can weaken the round check.
- **Shared lanes.** The setup's batch is a function of the verifier's view and has no fixed number of lanes a step. In the layout counted below, each kind's uncertified steps are one lane with `index` more variables, a slot of the lane holding a step, so the number of rounds is `26 + index` and the named values are those of one lane, whatever the number of steps. Each slot's public input is routed from the closing lane's cells, so no per-step value is sent in the clear. In Lean this routing is part of `binds`.
- **Less of an instance in the clear.** The verifier's view holds `α`, `τ` and `η` of each accumulator's instance (`AccShown`, `CompactView`). The root, `µ` and `x` stay in the first table. The verifier needs `α` and `τ` in the clear for the weights it computes (section 8), and `η` as the side claim's claimed sum.
- **Messages are cells.** The prover names messages of the setup's types and the two tables are decoded from them. A register can only bind what its cells determine, and the game of section 1 took the two tables themselves as messages.

**The committed groups.** There are two: one precommitted group and the main table as the one final group (`CompactShape.commitments`). Everything committed before the challenges is in the precommitted group: both kinds' messages and both kinds' coefficient tables. The Akita probe on branch `nico/native-lattice-decider-probe`, commit 86e3294a, measured that the number of precommitted groups matters far more than their size: beside a `2^28` or `2^29` main table and one precommitted table of `2^24` or `2^25` cells, two more groups raised the opening by 7.6 to 8.5 KB, and one group holding several tables cost 0.0 to 1.2 KB (measured there, not on this branch). A run with no hash accumulator has the main table alone.

**What Lean proves of the compact game** (`Claims/TwoAccumulator/DirectCloseCompact.lean`, `Proofs/Compression/Fresh/Direct/RegisterBatch.lean`, `Proofs/IVC/Scheme/DirectCloseRegister/Decode.lean`, `Setup.lean`, `SetupComplete.lean`, `SetupClears.lean`, `Proofs/IVC/Scheme/TwoSlotRDirectCloseCoinClear.lean`, `Proofs/IVC/Scheme/TwoSlotRDirectCloseCoinComplete.lean`, `tests/V1R/TwoSlotRDirectCloseSetup.lean` (the constructed setup), `tests/V1R/TwoSlotRDirectCloseCompact.lean`): knowledge with ideal openings at `Q · ε` (`sound`) and with Akita's openings at `Q · ε + εAkita` (`real_sound`); the composition in two and three terms (`composed`, `composed_real`); the game and the ideal direct close in one experiment (`direct_close_compact_composed_extraction`); completeness at the level of the claims, with no bad value of `ρ`, `γ` or `ζ` for the honest tables (`honest_complete`); with no accumulator no challenge is bad and the side claim is the zero sum from zero (`bad_of_no_accumulator`); `ε ≤ 2^-119` at v1 for sizes of at most 300, at 9 and 10 children (`V1RDirectCloseCompact`, `V1RDirectCloseCompactTen`); and the deployed circuits under the same two named hypotheses and a setup that is not constructed (`V1RDirectCloseCompactDeployed`). Not proved of the compact game: that its run accepts the honest prover. The first game has that for a complete register (limitation 3); the compact game's one sum-check with a side claim and its scalar main sum-check have no completeness theorem on this branch.

**The count** (Lean, `Proofs/IVC/Scheme/TwoSlotRDirectCloseCompactOutput.lean`: `CompactShape.elements`, `CompactOutside.card`, `compactOutput_cases`, `compactOutput_bytes`). Elements of `ℤ_q`, 8 bytes each, 2 for an element of `E`.

| Case | Shape | Elements | Bytes | Groups |
|---|---|---|---|---|
| One step | One sum-check of 26 rounds, 7 elements of `E` a round; 8 named values; main sum-check of 22 rounds | 479 | 3,832 | 1 |
| Before the first refresh, any number of steps | One sum-check of `26 + index` rounds, 7 a round; 8 named values; main sum-check of `main` rounds | `391 + 14 · index + 4 · main`; 601 at `index = 7`, `main = 28`; 605 at `main = 29` | 4,808; 4,840 | 1 |
| Past the first refresh, `a` accumulators | One sum-check of 33 rounds, 8 a round; `12 + 8a` named values; `α`, `τ`, `η` of each instance; main sum-check of 29 rounds | `679 + 224a`; 903 at `a = 1`; 1,127 at `a = 2` | 7,224; 9,016 | 2 |

Against the game as first sent the count falls by 506, 932 and 3,372 elements (Lean, `compactOutput_saving`). Past the first refresh with both accumulators the 9,016 B are: 72 for the statement, 16 for the two slot depths, 3,328 for `α`, `τ` and `η` of two instances, 4,224 for the one sum-check, 448 for the named values and 928 for the main sum-check (Lean, `compactOutput_breakdown`). 65 uncertified steps of a kind fit `2^7` slots (Lean, `compactSlots`). The shapes are this record's layout, and no setup is constructed with them.

**Verdict against 75 to 80 KB** (computed: the proved count of the layout plus the measured commitments and opening of section 6; no row is a measured argument, the one-step row included).

| Case | Commitments and opening | Outside | Total | Against 80 KB |
|---|---|---|---|---|
| One step | 69.8 KB | 3.8 KB | about 73.6 KB | Inside by the count, below the range; not measured |
| Up to 7 steps, table of `2^24` cells | 74.6 KB | 4.2 KB (`index = 3`, `main = 24`: 529 elements) | about 78.8 KB | Inside |
| 64 or 65 steps, table of `2^28` cells, one committed group | 75.8 KB (75.3 + 0.47) | 4.8 KB | about 80.6 KB | Over by about 0.6 KB |
| The same, table padded to `2^29` cells | 74.9 to 75.4 KB | 4.8 KB | about 79.7 to 80.2 KB | At the limit |
| Past the first refresh, one accumulator | 75.4 KB | 7.2 KB | about 82.6 KB | Over by about 2.6 KB |
| Past the first refresh, both accumulators | 75.4 KB | 9.0 KB | about 84.4 KB | Over by about 4.4 KB |

- **One step is inside by the count**, with about 6 KB to spare. It is a count plus Akita's measured part, as every row is.
- **A run before its first refresh is inside up to 7 steps and at the limit at the cap.** Between 8 and 63 steps the table has `2^25` to `2^27` cells, whose openings are not measured. No figure is given for them: the measured openings are not monotone in the table's size (75.3 KB at `2^28` and 74.4 KB at `2^29`), so an interpolation between the `2^24` and `2^28` figures has no support in the data. At 64 and 65 steps the case has one committed group, and the figure used is the single-group opening with one commitment, 75.3 + 0.47 = about 75.8 KB, for a total of about 80.6 KB. An earlier revision used 76.2 KB, the direct close's measurement with a second commitment, and gave 81.0 KB. The single-group opening measured smaller at `2^29` than at `2^28`, so padding the table to `2^29` cells gives 79.7 KB from that figure and 80.2 KB from the direct close's 75.4 KB. No run of this case is built or measured.
- **A run past its first refresh is outside**, by 2.6 KB with one accumulator and 4.4 KB with both. The room outside the opening is 4.6 KB (computed: 80 − 75.4).

**The floor past the first refresh, and what sets it** (computed from the count's parts; not a theorem about all games). With both accumulators:

- `α` and `τ` of two instances are `2 · (25 + 26)` elements of `K`, 3,264 B. The verifier computes the weights of the joint claim from `α` and `eq(τ, ·)` at the sum-check's point from `τ`. Both are nonlinear in the point, so they are not named values, and proving the weights inside is the sum-check that section 8 rules out.
- The one sum-check has 33 rounds, 26 for the rows of a step and 7 for the slots, and a step's rows have degree 7 from the S-box, so a round has degree 8 and sends at least 7 elements of `E`: 3,696 B. The side claim does not share the lanes' linear factor, which is why the count has 8 a round, 4,224 B.
- The main sum-check sends 2 elements of `E` for each of 29 rounds, 928 B.

These three are 7,888 B with the 7-element rounds, already 3.3 KB above the room. So in this design no encoding brings a run past its first refresh under 80 KB with a 75.4 KB opening. The proved count is 9,016 B and the floor of the design is about 8.0 KB, a total of about 83.4 KB.

**The two cheapest further options** (inferred; neither is specified, proved or measured).

1. **Put `τ` behind a tensor table.** `τ` is fixed before the final proof, so the precommitted group can hold the two half-tables of `eq(τ, ·)`, `2 · 2^13` elements of `K` an accumulator, with one small lane of degree 2 in the shared batch for their tensor form against the committed `τ`. Then `eq(τ, r)` is a product of two named values and `τ` leaves the clear. Saves about 0.7 KB an accumulator (computed: 832 B of `τ` less about 130 B of named values), about 1.4 KB with both, for a total of about 83.0 KB. Cost: one lane and its binding in `binds`; no new group; about `2^17` more cells. The same does not work for `α`: the weight of a message symbol is a product of 25 factors in `α`, which is the weight sum-check of section 8.
2. **Derive `α` and `τ` from a sponge state.** Both come from the challenges of the last refresh fold (inferred; to be checked against DR-041's step). If the accumulator's instance held the sponge state they are squeezed from, the verifier would read that state, 12 elements, and recompute them in about 50 permutation calls. Saves about 3.1 KB with both accumulators, for a total of about 81.3 KB. Cost: a change of the accumulator's instance and of the step circuit that folds it, and a new proof of DR-041's step for it.

The second option takes `τ` out of the clear as well, so the two do not add: the best total is about 81 KB, still above 80. Smaller savings exist and do not change the verdict: stopping the lanes' rounds after the 26 row variables for the side claim saves about 96 B, and the first round's known sum about 32 B. Closing the last kilobyte needs a smaller opening, which is Akita's parameter policy and not this game.

**The setup at the deployed instance.** Two parts are theorems, and the rest is not constructed.

- **Field part** (Lean, `rCompactField`): the generator `2` of the code's points gives `evaluates` for each kind's code; the two coordinates of `F_{q^4}` over `F_{q^2}` on the basis `1, v` vanish together only at zero (`coord_faithful`); and `2 ≠ 0` in `F_{q^2}` (`two`).
- **The bundled sum's rounds** (Lean, `Proofs/Accumulation/Hash/BundleRounds.lean`: `FqCCS.bundle_roundTruth`, and at the deployed instance `rCompactBundle`): for a CCS read as a system, the bundled sum has true rounds of degree at most one more than the CCS's longest term, it starts at `EquationSystem.bundle` (`bundle_rounds`, `bundle_start`), and after the last challenge it is the extension of `eq(τ, ·)` times the CCS's combination of the matrices' extensions at the point, which is the form that `bundle_end` asks for once a layout makes those extensions named values.
- **Not constructed**: the batch and its lanes (`batch`, `weights`, `degrees`, `fits`, `rounds`, `forms`), the layout that makes the matrices' extensions named values (`bundle_end`), and `binds`. `binds` needs the closing lane's rows as lanes of the batch on Poseidon2 and the routing of each slot's public input, and the closing lane is a circuit of 866,935 rows that is not compiled to lanes in Lean. So no theorem states `Nonempty` of the setup, and limitation 1 stands for the compact game.

**Where further committed pieces would attach.** The setup keeps the table and the groups open to more: a lane is one more member of the batch, a claimed sum is one more term of the side claim under `ζ`, and a table committed before the challenges is more cells of the first message. If the lattice accumulators are ever decided in this opening, the probe's design is (read, the probe; not built here): ternary digit tables, 9 a slot, as cells of the precommitted group; an exact ternary sum-check as one more lane of the batch, 0 to 1,664 B; the linear relation as one more claimed sum of the side claim; and a committed key group, which is a third group, 1.1 to 1.7 KB of opening, a key sum-check of 1,280 B and 22 to 25 GB of prover memory. Akita's own range check gives no bound on a root table, so it cannot serve as the norm proof (read, the probe).

**Named values and batching.** A named value that enters the verifier's final check linearly can be batched with others into one value by a challenge: the game does this for the coordinates of the bundled claims, and the main sum-check opens all named values under one random combination. A named value that enters a product cannot. A lane's final check evaluates the lane's polynomial at the named values, and a product of two values is not a function of a random combination of them, so each factor of a ring-product lane must be named on its own. What does remove per-lane values is sharing: lanes of one form become one lane with index variables, whose named values are those of one lane, at 7 elements of `E` for each index variable in this count.

### 10. The game with drawn positions

**The fault that this section corrects.** In the games of sections 1 to 9 the verifier's view takes its positions from `spotPlaces`: the clear decider's sponge over the accumulator's root, its claim and the whole message (Lean, `CloseTranscript.view`, `CompactView.of`). A verifier of one Akita argument holds a commitment to the first table and never the message, so it cannot compute that view. Those games are sound games of a verifier that is handed the right positions, and the step to a verifier that derives positions itself was left inside the Akita hypothesis (section 2). Their theorems stay as stated. The game of this section is the one to implement.

**The game** (Lean, `DirectCloseCoin.game`, `Proofs/IVC/Scheme/TwoSlotRDirectCloseCoin.lean`). It is the compact game with one more draw.

1. The prover names a first message. The first table is read from it, and it declares a word under each accumulator's root (`DirectCloseCoin.word`). The declared word is not sent and is no cell that the verifier reads: it is the word that the committed tree's leaves hold, named so that the game can count against it.
2. The verifier draws the positions, one field element a position and kind (`SpotCoins`), and the consistency point `ρ`. A field element names a position as in the clear decider (`spotPositions`), so the bias of that decoding is in the count.
3. The prover names the main message, with the paths and the symbols at the drawn positions.
4. The verifier draws `γ` and `ζ`, and the compact game's argument runs at the drawn positions.

The verifier's view (`CompactView.at`) holds the statement, `α`, `τ`, `η`, the shown values, the drawn positions and the challenges. It is a function of the first message's opening and the coins, and of no cell of the message.

**The spot check is a count for one word** (Lean, `card_coinBad_le`, `coinBad_density_le`, claim `direct_close_coin_spot_count`). For two words farther apart than the radius, the draws at whose every position they agree have density at most `((2^ν − e − 1)/2^ν)^t · (1 + 2^ν/q)^t`. No sponge, no permutation and no query is in the statement, because the word is fixed before the draw. The bad set of the positions' draw is this set for the declared word and the codeword of the message (`spotExceptions`).

**The conclusion is a relaxed predicate** (Lean, `DirectCloseRelaxed`, `directCloseRelaxed_of_checks`, claim `direct_close_coin_reduction`). `DirectCloseRelaxed O l claim` is every check of the clear final verifier with the decider's checks at the positions that the lists `l` name. The clear verifier is the relaxed predicate at the lists that its own sponge squeezes (`directCloseAccepts_iff_at`). An accepted transcript off the bad sets has `DirectCloseRelaxed` at the drawn elements and `SpotChecked`: each accumulator's message is within the radius of the declared word. It does not have `DirectCloseAccepts`, and cannot: that predicate fixes the positions by a sponge over the message, and the drawn positions are others. `DirectCloseAccepts` and its theorems stay the statement of the uncompressed scheme (DR-044).

**The setup** (Lean, `DirectCloseCoin`). It has the fields of `DirectCloseCompact` and `word`, and `binds` and `bundle_end` hold at every choice of positions, since the positions are an input of the view. `DirectCloseCoin.toCompact` gives a setup of the compact game from one of this game, so a register built for this game also serves the names of section 9. A register has to target: the structure `DirectCloseCoin`; the view `CompactView.at`; and in `binds` the conclusions `LaneChecked`, `PathsOpenAt O pl` and `JointAcceptedAt generator pl` for every `pl`.

**Knowledge** (Lean, `DirectCloseCoin.sound`, `real_sound`, `composed`, `composed_real`; claims `direct_close_coin_knowledge_ideal`, `direct_close_coin_knowledge`). For a setup whose draws fit `ε`, the positions' draw among them, a prover with `Q` restorations makes the verifier accept a transcript without `DirectCloseRelaxed` at the drawn elements and `SpotChecked` with probability at most `Q · ε`, and at most `Q · ε + εAkita` under `OpeningKnowledge` for this game. The opening hypothesis no longer carries a step about the positions. At v1 with 134 positions and sizes of at most 300, `ε ≤ 2^-119` (Lean, `V1RDirectCloseCoin`, `V1RDirectCloseCoinTen`).

**The extractor in one experiment** (Lean, `Proofs/IVC/Scheme/TwoSlotRDirectCloseCoinComposed.lean`: `coin_composed_knowledge`, `coin_composed_knowledge_real`; claims `direct_close_coin_composed_knowledge`, `direct_close_coin_composed_knowledge_real`; at v1 `V1RDirectCloseCoinComposed`, `V1RDirectCloseCoinComposedTen`). Over a uniform permutation and the coins, an experiment of at most `n` queries that is a run of the state-restoration experiment of the game has the event `CoinExtractionFails` with probability at most

`queries · ε + coinError(n + coinCloseCalls)`, and `+ εAkita` under `OracleOpeningKnowledge`.

- `queries · ε` is the game's term. The positions' draw is inside `ε`, so the count for one word is paid once for each restoration of the game. In the composed bound of the games of sections 1 to 9 the spot term is inside `directError` and is paid for each permutation query, through the sponge's squeeze.
- `coinError` is the ideal direct close's error at given positions (Lean, `Proofs/IVC/Scheme/DirectCloseCoin.lean`, `coinClose_knowledgeSound_trace`): each kind's step error once, the capacity and digest collisions of the trees, and the escapes of each accumulator's tree. It has no squeeze term and does not depend on the number of positions. The route: off the tree's escapes and off the positions' bad set, the accumulator is near (`near_of_coinDecideM`, claim `direct_close_coin_near`), and the ideal extraction of DR-044 applies.
- At v1: `queries / 2^119 + rCoinError`, with `rCoinError < 2^-54` at `2^64` queries and `2^49` exported certificates a kind (Lean, `rCoinError_values`).

**Scope of the event, stated plainly.** `CoinExtractionFails` asks four things of the experiment's output beside acceptance: the exported certificates verify on the permutation and open the export digests; and `WordAnchored`, that for each accumulator the declared word is the word read under the root on a prefix of the experiment's queries on which the root is fixed. `Interaction.Plays` does not force `WordAnchored`. An honest experiment has it, and an experiment that declares another word is outside the event, so the bound does not cover it. In an implementation the declared word is the committed tree's leaves and the anchoring is what the register's Merkle lanes are for, but that is `binds`, which is not constructed. The unconditional statement, the same bound for the event without `WordAnchored`, is not proved. It needs a game whose bad sets read the experiment's trace, which `Compression.Game.Game` and `Plays` do not have.

**Is 134 still the least number of positions?** No, and the question changes. In DR-044 the count is set by `rDirectError`, where the spot term is multiplied by the permutation queries: 134 is the least there, and still is for the clear verifier. In this game the positions' draw is one draw of the game. Its density for both kinds is at most `2^-119`, the size of the game's other draws, from 132 positions, is above `2^-119` at 131, and is at most `2^-121` at 134 (Lean, `rSpotDraw_values`). So 132 a kind are the least for which the positions' draw is no larger than the other draws, and the deployed 134 are kept, two more. These are values of the count and no attack is shown.

**Fiat–Shamir and grinding.** The game draws the positions as true coins. A deployed argument derives them from the transcript after the first commitment, and a prover can then try many first commitments. In the model that is a restoration, and the bound pays `ε` for each one: `queries · ε` is the grinding term, with `queries` the number of first messages that the prover tries, not the number of permutation queries of the experiment. No theorem here compiles the coins by Fiat–Shamir, and this record claims no number for the compiled argument. Two commitments to one message draw different positions; that is covered by the restorations and not by a separate term.

**The idealised register.** The composed theorems take a setup for every permutation `σ`. A setup's `binds` on a uniform `σ` asks for lanes that check Merkle openings on `σ`, which needs gates that query the oracle. The deployed register is on the fixed Poseidon2 permutation, where no composed theorem applies and the statement is the open proposition `two_slot_direct_close_transfer`.

**Completeness** (Lean, `DirectCloseCoin.honest_complete`, `spotAcceptsAt_coinOpen`; claim `direct_close_coin_complete`). At the level of the claims: for a claim with the relaxed predicate at the drawn elements and a first message that declares each accumulator's codeword, the transcript has every part and no draw has a bad value. An honest accumulator has the relaxed predicate at every draw. That the run accepts the honest prover is not proved for this game.

**Sizes.** The game changes no message of the compact game: the positions are the verifier's and the declared word is not sent. So the count of section 9 is the count of this game (inferred; `compactOutput_cases` is stated for the layout and not for a setup of either game).

### 11. The constructed setup for a run with no hash accumulator

Sections 1 to 10 state their games for every setup and construct none. This section constructs a setup of the game of section 10 for a run with no hash accumulator, which is every run before its first refresh, and proves its fields at the deployed instance (Lean, `Proofs/IVC/Scheme/DirectCloseRegister/Setup.lean`, `registerSetup`; at v1 `tests/V1R/TwoSlotRDirectCloseSetup.lean`, `rRegisterSetup`). A run past its first refresh has no constructed setup.

**The messages.** The first message is the statement: the step count, `z_0` and `z_n`. There is no first table and no group committed before the challenges. The main message is both depths, sent in the clear, and one packed table of cells of `ℤ_q` (`Shown = Slots ℕ`). The table that the argument opens is the cells' image in `E`.

**The register** (Lean, `Proofs/Compression/Fresh/Direct/RegisterBatch.lean`, `Register.batch`; `registerBatch`). One batch of three members at degree 8.

- Members 0 and 1 are the kinds' shared step lanes (`SharedLane.Hosts`). A slot's gate is the closing lane's bit of the slot's place and its public input is in the closing lane's cells, so the lane reads both where they are (`stepGate`, `stepCell`, `stepRead`). Slot `cap` of a kind is the last step.
- Member 2 is the closing lane's rows with no opening (`closeRows` at 0 positions a kind), at the public inputs that the view fixes: the statement and the depths.
- **The checks that belong to no lane.** The clear final verifier checks `0 < n < q` and both depths within the cap. They are no row. The verifier computes them from its view, and the batch carries the result: member 2's range polynomial is the constant 0 when they hold and the constant 1 when they do not (`RegisterClear`, `Register.clear_of_cleared`). A view that fails them has a batch that no table clears, so `binds` gives them.
- **The register of the light kind alone.** Before the first refresh no step of the refresh kind is pending. That register gives the refresh kind's lane no slot, and adds `cap + 1` rows to member 2: the kind that ran last is the light kind, and no place of the refresh kind holds a step (`lightOnlyRows`). So no step of the refresh kind is left unchecked, and the refresh lane's four named values are zero and are not sent.

**The layout at v1** (Lean, `rRegisterSizes`, `rRegisterLane_inside`, `closeLane_r_clear`, `closeInputWidth_r_clear`). With `cap` places a kind, the closing lane with no opening has `4,088 + 18 cap` input columns, `56,560 + 608 cap` columns of its own and `56,602 + 610 cap` rows. Column `c` is cell `c`, so the lane is inside the first `2^21` cells. The step slots are `2^21` cells each from cell `2^21`. The shapes (`RegisterShape`):

| Shape | Kinds with slots | Places a kind | Index variables | Main table | Elements outside the table |
|---|---|---|---|---|---|
| One step | light | 0 | 0 | `2^22` cells | 479 |
| At most 7 steps | light | 6 | 3 | `2^24` cells | 529 |
| Before the first refresh | light | 64 | 7 | `2^28` cells | 601 |
| Both kinds, no accumulator | both | 64 | 7 | `2^29` cells | 613 (computed) |

**Binding** (Lean, `register_binds`, `registerChecked`, `registerLane_cells`). A table that clears the batch of a view decodes to a main table (`registerBody`) with `LaneChecked` at the view's statement. The closing lane gives `CloseCellsOpen` (`closeRegisterOpens_iff`), each shared lane gives the system of every slot whose gate is 1 (`SharedLane.sat_routed`), and the clear check gives the step count and the depths. The setup holds no accumulator, so the conclusions `PathsOpenAt` and `JointAcceptedAt` of `binds` and the field `bundle_end` have nothing to say, and the setup is a setup on every function `O`: it opens no path.

**What is now unconditional on a setup, and on what** (Lean, `tests/V1R/TwoSlotRDirectCloseSetup.lean`).

- `V1RDirectCloseSetup`, `V1RDirectCloseSetupTen`, with 9 and 10 children, at every shape and on every `O`, Poseidon2 among them. The draws fit `2^-119`. A prover with `queries` restorations makes the verifier accept two tables whose clear claim the clear final verifier `DirectCloseAccepts` rejects with probability at most `queries / 2^119`, and at most `queries / 2^119 + εAkita` under `OpeningKnowledge`. With no accumulator the relaxed predicate of section 10 is the clear verifier's (`directCloseAccepts_of_relaxed`, `DirectCloseCoin.sound_clear`), so the target is `DirectCloseAccepts` and no declared word is in the statement.
- `V1RDirectCloseSetupExists`, `v1RDirectCloseSetup_nonempty`: the goal that Open 1 stated, at the deployed seeded instance on Poseidon2, with the sizes that `V1RDirectCloseCoin` asks.
- `V1RDirectCloseSetupDeployed`: the deployed circuits under two hypotheses, the open proposition `two_slot_direct_close_transfer` and `OpeningKnowledge`. The setup is not a third hypothesis.
- `V1RDirectCloseSetupComposed`: `V1RDirectCloseCoinComposed` on this setup. On it `WordAnchored` holds of every transcript, because no accumulator is in one.

**What stays idealised.** `V1RDirectCloseSetupComposed` is still an experiment over a uniform permutation and the coins for the ideal step circuits, and its event still names exported certificates. The setup exists on every permutation only because it opens no path; a setup with a hash accumulator on a uniform permutation would need lanes that query the oracle (section 10). `V1RDirectCloseSetupDeployed` still has two conclusions about two experiments. `εAkita` has no number and no theorem compiles the coins by Fiat–Shamir.

**Completeness** (Lean, `Proofs/IVC/Scheme/TwoSlotRDirectCloseCoinComplete.lean`, `Proofs/IVC/Scheme/DirectCloseRegister/SetupComplete.lean`, `SetupClears.lean`). `DirectCloseCompact.RegisterComplete` asks that every main message whose decoded table has the checks clears the batch. No register with cells of its own has that: the decoded table does not read the closing lane's own columns, and a table with wrong values there fails. The statement proved is on the prover's table.

- `DirectCloseCoin.game_complete`: the game with drawn positions accepts, with probability 1, a prover whose main message clears the batch at each draw, for a setup with lossless encodings.
- `registerSetup_lossless`: this setup's encodings lose nothing. A round is 7 elements, the quotient by the round's equality factor, because the setup has no side claim (`quotient_encodes_rounds`).
- `register_clears`: a table whose closing-lane input cells open (`CloseCellsOpen`) and whose slots hold satisfied steps or zeros is completed, on the closing lane's own columns alone, to a table that clears the batch. It is the converse of `register_binds` at the level of the cells.
- `rRegisterSetup_accepts`: at v1, the game accepts a statement with such a table with probability 1.

Not proved: that a run of variant R gives such a table. That is the assignment of the closing lane's input columns from a run, the inverse of the lane's column forms over about ten column ranges, and the step witnesses in their slots.

**The counts are now counts of a setup** (Lean, `rRegisterSetup_shape`, `registerShape_elements`). In the register of the light kind alone the setup's message types are those that `compactBeforeRefresh` counts: 9 elements of statement, 2 depths, `26 + index` rounds of 7 elements of `E`, 8 named values of `E`, and `wVars` rounds of 2 elements of `E`. That is `391 + 14 index + 4 wVars` elements of `ℤ_q`: 479, 529 and 601 at the three shapes, the numbers of section 9. No number of section 9 changes. The sizes in kilobytes are still these counts plus Akita's part measured on synthetic tables (limitation 7).

## Alternatives

- **Draw `γ` with `ρ`, before the main table.** Rejected: unsound in the game, since the opened symbols are not yet fixed.
- **Put the opened symbols in the first table.** It would let `γ` be drawn once with `ρ`. Rejected for now: the first table would then depend on the positions, which are drawn from it.
- **Wrap `directCloseVerifierM` as one circuit.** Rejected: the verifier absorbs `2^23` base elements a kind in 699,071 permutation calls (DR-044, section 6), which the joint claim on the two tables replaces with a check at one point.
- **Keep `DirectCloseAccepts` as the conclusion of the game with drawn positions.** Rejected: it is false. The clear predicate fixes its positions by the sponge over the message, and the drawn positions differ from them except by chance.
- **Draw the positions as bits or as positions of the cube.** Rejected: the clear decider reads a position off a field element, and the closing lane takes it that way. Drawing field elements reuses `spotPositions` and keeps the decoding's bias in the count.
- **Put the anchoring of the declared word in the game.** It would remove `WordAnchored` from the event. Rejected for now: the game's bad sets would have to read the experiment's queries, a change to `Game` and `Plays` that every other game of the library would carry.
- **Define acceptance of a compressed final proof by a field of the claim**, as `CompressedAccepts` of DR-043 does. Rejected: every event here is an event of the game's own result, so the bounds are about a verifier that runs.

## What Lean proves, and what it does not

Proved, with no hypothesis beyond those stated (`#audit_axioms` reports `propext`, `Classical.choice` and `Quot.sound` alone):

| Claim (`Claims/TwoAccumulator/DirectCloseCompression.lean`) | Statement |
|---|---|
| `direct_close_compression_reduction` | The five parts give `DirectCloseAccepts` for the clear claim |
| `direct_close_compression_knowledge_ideal` | At most `Q · ε` with ideal openings |
| `direct_close_compression_knowledge` | At most `Q · ε + εAkita` under `OpeningKnowledge` |
| `direct_close_compression_composed`, `direct_close_compression_composed_real` | The composition in two and in three terms |
| `direct_close_compression_complete` | Completeness at the level of the claims |
| `direct_close_compression_no_accumulator` | With no accumulator the argument is the direct game |
| `direct_close_compression_output_count`, `direct_close_compression_output_cases` | The count outside the opening and its three cases |

| Claim of the compact game (`Claims/TwoAccumulator/DirectCloseCompact.lean`) | Statement |
|---|---|
| `direct_close_compact_knowledge_ideal`, `direct_close_compact_knowledge` | At most `Q · ε` with ideal openings, and `Q · ε + εAkita` under `OpeningKnowledge` |
| `direct_close_compact_composed`, `direct_close_compact_composed_real` | The composition in two and in three terms |
| `direct_close_compact_complete`, `direct_close_compact_no_accumulator` | Completeness at the level of the claims; no bad challenge with no accumulator |
| `direct_close_compact_bundle_rounds` | The bundled sum of a CCS has true rounds, with no hypothesis |
| `direct_close_compact_output_count`, `direct_close_compact_output_cases`, `direct_close_compact_output_breakdown` | The count outside the opening, its cases and its parts |

| Target at the deployed instance (`tests/V1R/TwoSlotRDirectCloseCompression.lean`) | Statement |
|---|---|
| `V1RDirectCloseCompression`, `V1RDirectCloseCompressionTen` | The game at 9 and at 10 children, for the deployed and the ideal step circuits, on every permutation, with `ε ≤ 2^-119` |
| `V1RDirectCloseCompressionDeployed` | The deployed circuits under two named hypotheses and a setup that is not constructed; two conclusions about two experiments |

| Target of the compact game (`tests/V1R/TwoSlotRDirectCloseCompact.lean`) | Statement |
|---|---|
| `V1RDirectCloseCompact`, `V1RDirectCloseCompactTen` | The compact game at 9 and at 10 children, for the deployed and the ideal step circuits, on every permutation, with `ε ≤ 2^-119` |
| `V1RDirectCloseCompactDeployed` | The deployed circuits under two named hypotheses and a setup that is not constructed; two conclusions about two experiments |
| `rCompactField`, `rCompactBundle` | The field part of the setup and the bundled sums' true rounds at the deployed instance |

| Claim of the game with drawn positions (`Claims/TwoAccumulator/DirectCloseCoin.lean`) | Statement |
|---|---|
| `direct_close_coin_spot_count` | The draws on which two far words agree at every position have density at most `spotShare` |
| `direct_close_coin_near` | Accepted openings at given positions, spot-checked against the word under a fixed root, give a near accumulator off the tree's escapes |
| `direct_close_coin_reduction` | The parts at given positions give `DirectCloseRelaxed` |
| `direct_close_coin_knowledge_ideal`, `direct_close_coin_knowledge` | At most `Q · ε` with ideal openings, and `Q · ε + εAkita` under `OpeningKnowledge` |
| `direct_close_coin_complete` | Completeness at the level of the claims |
| `direct_close_coin_composed_knowledge`, `direct_close_coin_composed_knowledge_real` | `queries · ε + coinError`, and `+ εAkita` under `OracleOpeningKnowledge`, for the event `CoinExtractionFails` |

| Target of the game with drawn positions (`tests/V1R/TwoSlotRDirectCloseCoin.lean`) | Statement |
|---|---|
| `V1RDirectCloseCoin`, `V1RDirectCloseCoinTen` | The game at 9 and at 10 children with `ε ≤ 2^-119` |
| `V1RDirectCloseCoinComposed`, `V1RDirectCloseCoinComposedTen` | `queries / 2^119 + rCoinError`, with `rCoinError < 2^-54` |
| `rSpotDraw_values`, `rCoinError_values` | 132 positions are the least for a positions' draw of at most `2^-119`; the error in closed form |

Limitations:

1. **A setup is constructed for a run with no hash accumulator only** (section 11), for the game of section 10: `rRegisterSetup`, with `binds` proved, before the first refresh. For a run with a hash accumulator the following stands for all three games. `DirectCloseCompression` has fields that are hypotheses of every theorem: `binds` (a cleared register gives the lanes' checks, the paths, the joint check and the true named values), `bundle_rounds`, `bundle_start`, `bundle_end` (the bundled sum-check's true rounds), `evaluates`, `degrees`, `positive` and `routing`. `binds` is the row binding of DR-034's game, which is a hypothesis there as well (`RegisteredLanes.RowBinding`). No theorem gives a setup at the deployed layout, so no theorem says that the sizes of section 6 are those of a sound register. The same holds of `DirectCloseCompact`: its field part and its bundled sums' rounds are proved at the deployed instance, and its batch, `bundle_end` and `binds` are hypotheses (section 9).
2. **The composition is one inequality for the ideal step circuits, in a new experiment.** `Game.prob` fixes the permutation and counts no query of the prover, so `composed_real` still takes the clear verifier's error as a hypothesis `δ`, and `V1RDirectCloseCompressionDeployed` is still a conjunction about two experiments. `direct_close_composed_extraction` joins the game and the ideal direct close in `Compression.Game.Interaction`: a tree of counted queries to the permutation and of the verifier's draws, with the probability over a uniform permutation and the coins. The counted queries are the experiment's, which are the prover's: `Interaction.Plays` counts no query as a move of the game, and the game's verifier asks none. An earlier revision said that the count is the prover's and the verifier's together; in the games of sections 1 to 9 the verifier's positions come from a sponge over the message at no counted query, which is the fault of section 10. The bound is `queries · ε` plus `directError` at the experiment's queries and the ideal verifier's (Lean; `V1RDirectCloseComposed`, `V1RDirectCloseComposedTen` at `queries/2^119 + rDirectError`, with `rDirectError < 2^-54`). The event names the exported certificates, which the game does not bind, and the step circuits are the ideal ones. Three limits of its scope. The event `ExtractionFails` covers provers whose output carries certificates that verify: it bounds accepted outputs with valid certificates from which no run is extracted, and it is not a bound on the probability that the game accepts a false statement. The register is idealised: the theorem takes a setup on every permutation `σ`, and `binds` on a uniform `σ` needs lanes that check Merkle openings by oracle gates; the deployed register is on fixed Poseidon2, where the statement is the open proposition `two_slot_direct_close_transfer`. And for the game of section 10 the event also asks `WordAnchored`. A `Game.Strategy` is not such a prover: it reads the game, which is a function of the permutation, at no counted query.
3. **Completeness of the game's run holds for a complete register.** `direct_game_complete` proves that DR-034's direct game accepts a table that clears the register with probability 1, and `direct_close_game_complete` that this game accepts the honest prover with probability 1 (Lean; `V1RDirectCloseGameComplete`, `V1RDirectCloseGameCompleteTen`). The second takes `RegisterComplete`, the converse of `binds`, as a hypothesis on the setup. For the constructed setup of section 11 the game of section 10 accepts, with probability 1, a statement for which the prover has a table whose closing-lane input cells open and whose slots hold its steps (`rRegisterSetup_accepts`); that a run gives such a table is not proved.
4. **The classical random oracle model, with a rewinding extractor, for Akita.** `εAkita` has no number (ePrint 2026/1983, Theorem 3.10, as DR-028 cites it).
5. **The lattice fold is not decided.** The game compresses a verifier that opens neither lattice accumulator. See the Summary.
6. **No zero knowledge.** Nothing here states it for the argument or the opening.
7. **No argument is measured as a whole, the one-step argument included**, for any of the games. Only Akita's commitments and opening are measured, on synthetic dense tables of the tables' sizes, on a probe branch. The bytes outside the opening are a count of a specified layout that no constructed register backs, and the totals with shared lanes are the probe's extrapolation. Every total of this record is such a count plus that measurement.
8. **Rust is not implemented.** The probe names what an implementation must lift: `compress::MAX_RUNS` is 64; index-variable shared lanes are not implemented; the direct path takes one claim group, so a second table needs two-group schedule rows; the 128-bit policy is not exposed by the integration (read, the probe's note).
9. **In the games of sections 1 to 9 the positions are a function of the message**, which their verifier's view holds (section 2). The game of section 10 draws them. Its composed bound holds for the event with `WordAnchored`, which `Plays` does not force, and it has no theorem for the Fiat–Shamir compilation of the coins (section 10).
10. **The game's error at `2^64` restorations is `2^-55`**, beside the ideal direct close's `2^-54`. For the ideal step circuits and an idealised register they are added in one experiment (limitation 2: `queries / 2^119 + rDirectError`, and `queries / 2^119 + rCoinError` for the game of section 10). For the deployed circuits they are terms of different experiments and no theorem adds them.
11. **The deployed statement has three hypotheses and two unlinked conclusions.** `V1RDirectCloseCompressionDeployed` and `V1RDirectCloseCompactDeployed` take the open proposition, Akita's opening knowledge and a setup with `binds` that no theorem constructs. Their two conjuncts are about two experiments, and no theorem links them. For a run with no hash accumulator `V1RDirectCloseSetupDeployed` has the first two hypotheses and a constructed setup (section 11); its two conjuncts are still about two experiments.

## Ways this could be wrong, for a reviewer

- `binds` is where a layout can be unsound. Check that a register for it routes every uncertified step's assignment and the closing lane's to the cells that `CloseBody` names, and that the positions enter the closing lane as public inputs taken from `CloseView`.
- The batches, the weights and `bundleEnd` read `CloseView`. Check that an implementation's verifier computes them from the statement, the instances, the positions and the challenges, and from nothing the prover holds.
- `pointBad` is fixed by the first table and `batchBad` by both tables and the point. Check that the Fiat–Shamir transcript absorbs the first commitment before `ρ` and the main commitment before `γ`.
- The count takes 4 named values a lane and a degree of 8 for both fresh batches. Another layout changes the numbers of section 6.
- `CloseForged` quantifies over all clear claims of the statement. Check that this is the event that Akita's theorem can deliver.
- The declared word of section 10 is not a message. Check that an implementation's first commitment fixes it, that is, that the register's Merkle lanes open the committed tree's own leaves, and that the positions are derived after that commitment is absorbed.
- The relaxed predicate is weaker than `DirectCloseAccepts` for a fixed list of positions: at positions that a prover chooses it says little. It is only meaningful with the draw. Check that nothing downstream reads `DirectCloseRelaxed` without `SpotChecked` or without the positions being the verifier's.
- The counts rest on assumptions that no Lean statement links to a setup:
  - a round degree of 8 for the step lanes and the shared sum-check. It is not proved for the deployed circuits, and a higher degree adds elements to every round;
  - four values of `K` for each bundled claim's end. A layout whose bundled sum ends in more matrix extensions names more;
  - zero bytes for the routing of each slot's public input from the closing lane's cells. The routing is part of `binds` and is not constructed;
  - no entry for the joint claim's linear forms: the count has no named value for them;
  - the table of the shared lane. One lane of `2^7` slots of a step of `2^21` columns is `2^28` cells alone, so with the closing lane and anything else the main table is above `2^28`, and the `2^28` rows of the tables hold only if the lane is the whole table.

## Open

1. A setup of the game of section 10 for a run with a hash accumulator, with `binds` proved. Section 11 constructs the setup with no accumulator (`v1RDirectCloseSetup_nonempty`). Left: the first table's cells for each accumulator's root, `α`, `τ`, `η`, message and coefficients; the closing lane at 134 positions a kind with its paths (`PathsOpenAt`); the forms of the joint claim (`JointAcceptedAt`); `bundle_end` for the bundled sum's end in named values; and the declared word.
2. The composed experiment for the deployed step circuits and a register on fixed Poseidon2. For the ideal step circuits and a setup on every permutation the one inequality is proved (limitation 2). Also open: the composed bound of section 10 without `WordAnchored` in the event, and a theorem for the Fiat–Shamir compilation of the positions' coins.
3. The honest prover's cells for the setup of section 11: from a run of variant R with no hash accumulator, a table whose closing-lane input cells open (`CloseCellsOpen`, with zeros in the places with no step) and whose slots hold the steps' witnesses, which decodes to the run's clear claim. With it `rRegisterSetup_accepts` gives completeness of the run. Also open: completeness of the run with a hash accumulator.
4. With the compact game: the 2.6 to 4.4 KB above 80 KB past the first refresh, and a measurement at the cap before it.
5. Rust, and a measurement of the whole argument.
6. `two_slot_direct_close_transfer`, and a number for `εAkita`.

## Sources

- This project: DR-028, DR-034, DR-037, DR-041, DR-043, DR-044. Lean: `Proofs/IVC/Scheme/TwoSlotRDirectCloseCompression.lean`, `Proofs/IVC/Scheme/TwoSlotRDirectCloseOutput.lean`, `Proofs/Accumulation/Hash/CloseConsistency.lean`, `Proofs/Accumulation/Hash/WeightStructure.lean`, `Proofs/Accumulation/Hash/WeightTableCost.lean`, `Proofs/Compression/Fresh/Direct/Composition.lean`, `Proofs/FPrime/TwoSlot/CloseLaneSize.lean`, `Claims/TwoAccumulator/DirectCloseCompression.lean`, `tests/V1R/TwoSlotRDirectCloseCompression.lean`. The compact game: `Proofs/Compression/Game/CodedSumCheck.lean`, `Proofs/Compression/Fresh/Direct/SharedClaim.lean`, `Proofs/IVC/Scheme/TwoSlotRDirectCloseCompact.lean`, `Proofs/IVC/Scheme/TwoSlotRDirectCloseCompactOutput.lean`, `Proofs/Accumulation/Hash/BundleRounds.lean`, `Claims/TwoAccumulator/DirectCloseCompact.lean`, `tests/V1R/TwoSlotRDirectCloseCompact.lean`. The game with drawn positions: `Proofs/Accumulation/Hash/SpotDecider/Coins.lean`, `Proofs/IVC/Scheme/TwoSlotRDirectCloseCoin.lean`, `Proofs/IVC/Scheme/DirectCloseCoin.lean`, `Proofs/IVC/Scheme/TwoSlotRDirectCloseCoinComposed.lean`, `Claims/TwoAccumulator/DirectCloseCoin.lean`, `tests/V1R/TwoSlotRDirectCloseCoin.lean`.
- The size probe: branch `nico/direct-close-size-probe`, commit a4b07cc8.
- The Akita group probe: branch `nico/native-lattice-decider-probe`, commit 86e3294a.
- Akita: ePrint 2026/1983, Theorem 3.10, as DR-028 cites it.

## Revision history

- **A constructed setup for a run with no hash accumulator, 2026-12-26.** Section 11 added. The setup of the game of section 10 is constructed for a run before its first refresh: the statement as first message, both depths and one table of cells of `ℤ_q` as main message, and a register of the kinds' shared step lanes, the closing lane with no opening and the clear check of the step count and the depths. `binds` is proved (`register_binds`). At v1 with 9 and 10 children the game's knowledge for the clear final verifier holds on every `O` with no setup among the hypotheses (`V1RDirectCloseSetup`, `V1RDirectCloseSetupTen`, `V1RDirectCloseSetupDeployed`, `V1RDirectCloseSetupComposed`), the counts 479, 529 and 601 are counts of this setup's messages (`rRegisterSetup_shape`), and the game accepts a statement whose cells open (`rRegisterSetup_accepts`). Not constructed: a setup with a hash accumulator, and the honest prover's cells (limitations 1, 3 and 11; Open 1 and 3).
- **The positions as the verifier's coins, and corrections, 2026-12-26.** A review found that the games of sections 1 to 9 give their verifier positions computed from the whole message, and that this record and the status page read stronger than the theorems. Section 10 added: the game with drawn positions, its count for one word, the relaxed predicate, the composed bound `queries · ε + coinError`, and 132 against 134 positions. Corrected: the claim that the view holds no cell of a table (section 1); "two named hypotheses and no other", which left out the unconstructed setup (Summary, section 5, limitation 11); the description of the counted queries (limitation 2); the scope of `ExtractionFails` and the idealised register (limitation 2); stale statements that no theorem joins the game and the ideal direct close and that completeness is at the level of the claims only (Summary, sections 4 and 5, limitation 10, Open 2 and 3); the statement that the compact game has the same theorems; every size, which is a count of a layout plus a measurement of Akita's part alone, the one-step total included (sections 6 and 9, limitation 7); the 65-step total of the compact game, 80.6 and not 81.0 KB; the interpolation between `2^24` and `2^28`; and the count's unlinked assumptions (Ways this could be wrong).
- **The game's run and the composed experiment, 2026-12-26.** Three statements that this record listed as open are proved (Lean, `Claims/TwoAccumulator/CompressionRuns.lean`). The direct game and this game accept the honest prover with probability 1, the second for a register that is complete (`direct_game_complete`, `direct_close_game_complete`; limitation 3, Open 3). The game and the ideal direct close are one experiment over the permutation and the coins, with the bound `queries · ε + directError` at the total query count, for the ideal step circuits (`direct_close_composed_extraction`, on `Interaction.exists_computation`, which fixes the coins of an experiment with an oracle; limitation 2, Open 2). Still open: a setup with `binds` and `RegisterComplete` proved, the deployed step circuits, and a number for `εAkita`.
- **The compact game, 2026-12-26.** Section 9 added. One sum-check for every lane and both bundled claims, encoded rounds, shared lanes, and `α`, `τ`, `η` alone of an instance in the clear. Outside the opening: 479 elements for one step, 601 to 605 before the first refresh, 903 and 1,127 past it. One step and short runs are inside 80 KB, the cap before the first refresh is at the limit, and runs past the first refresh are over by 2.6 to 4.4 KB. The field part of the setup and the bundled sums' rounds are proved at the deployed instance; the batch and `binds` are not constructed. Every limitation of the first game stands, and the lattice fold is still not decided.
