# DR-045: The compression game of the direct close

Status: **Proposed**, 2026-12-26, pending the owner's acceptance and cryptographic review. Nothing here is implemented in Rust. Lean states the game, proves its knowledge with ideal openings and under Akita's opening knowledge, its reduction to the clear final verifier of DR-044 check by check, its composition with a bound for the clear verifier, completeness at the level of the claims, and a count of the final output outside the opening. No setup of the game is constructed for the deployed layout (limitation 1). Section 9 adds a compact game with fewer bytes outside the opening, with the same theorems, its counts, and two parts of its setup at the deployed instance. The record concerns the two-slot scheme, which is outside deployed v1 (DR-027 governs v1).

The record marks where each claim comes from. "Lean" means the named declaration in `formal/` proves it. "Computed" means arithmetic on stated numbers. "Measured" means a run that another record or note reports. "Read" means the cited file says it. "Inferred" means this record derives it and nothing checks it.

## Summary

DR-044 fixes the clear final verifier of variant R, `DirectCloseAccepts`. This record specifies the public-coin game that compresses it into one Akita argument, on DR-034's direct path, and proves what the game gives.

Under the direct close nothing that the final verifier accepts depends on the lattice commitment. A fold verifier whose accumulator is never decided binds nothing. The proved and the heuristic security both rest on the hash certificates and Poseidon2 alone. The scheme as closed this way is hash-based, with a lattice fold that gives no assurance, unless the optional slot check of DR-043 is added. The game of this record compresses that verifier and adds nothing for the lattice fold.

| | |
|---|---|
| The game | Statement and first table; consistency point; main table; batching challenge; a sum-check for each accumulator's bundled-system claim; DR-034's direct game on both tables with one scalar main sum-check and one opening (Lean, `DirectCloseCompression.game`) |
| Opened positions | The spot-check decider's own draw on the permutation from the accumulator and its message. The clear verifier's spot bound applies unchanged; no new bound is needed with ideal openings (section 2) |
| Knowledge, ideal openings | The verifier accepts two tables whose clear claim `DirectCloseAccepts` rejects with probability at most `Q · ε` (Lean, `DirectCloseCompression.sound`); `ε ≤ 2^-119` at v1 for sizes of at most 300 (Lean, `V1RDirectCloseCompression`) |
| Knowledge, Akita's openings | At most `Q · ε + εAkita` under `OpeningKnowledge` for this game (Lean, `real_sound`). `εAkita` has no number |
| Composition | Game error, clear verifier's error and `εAkita` as three terms (Lean, `composed`, `composed_real`). The ideal direct close's bound is not joined to them in one inequality (limitation 2) |
| Deployed circuits | Two named hypotheses and no other: `two_slot_direct_close_transfer` and `OpeningKnowledge` (Lean, `V1RDirectCloseCompressionDeployed`) |
| Outside the opening, as the game sends it | 985 elements for one step; `1013 + 8m` before the first refresh, 1,533 at 65 steps; `1019 + 1224a + 8m` past it, 4,499 with both accumulators and 129 steps (Lean, `oneStep_elements`, `beforeRefresh_elements`, `pastRefresh_elements`) |
| Against 75 to 80 KB | One step: about 77.6 KB, inside. 65 steps: about 88.5 KB as sent, outside by about 8.5 KB. Past the first refresh: about 111.4 KB as sent, outside by about 31 KB (computed from the counts and the measured openings, section 6) |
| The compact game (section 9) | The same five parts of the same two tables, with one sum-check for every lane and both bundled claims, encoded rounds, shared lanes, and only `α`, `τ`, `η` of an instance in the clear (Lean, `DirectCloseCompact.game`, `sound`, `real_sound`, `V1RDirectCloseCompact`) |
| Outside the opening, compact game | 479 elements for one step; 601 to 605 before the first refresh at any number of steps; 903 with one accumulator and 1,127 with both past it (Lean, `compactOutput_cases`) |
| Compact game against 75 to 80 KB | One step: about 73.6 KB, inside. Before the first refresh: about 78.8 KB up to 7 steps, 79.7 to 81.0 KB at 64 and 65 steps, at the limit. Past the first refresh: about 82.6 KB with one accumulator and 84.4 KB with both, over by 2.6 and 4.4 KB (computed, section 9) |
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

The verifier's own computations, the final check of each bundled sum-check, the batches and the weight tables, are functions of its view of the transcript: the statement, the instances, the opened positions and the two challenges, and no cell of a table (Lean, `CloseView`, `CloseTranscript.view`).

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

With ideal openings the committed first table is the message. So the game's positions are defined as the spot-check decider's own: `spotPlaces` is `spotPositions` of `spotSqueezeOn` on `O` at the accumulator and `w`. An accepted transcript then gives `DirectCloseAccepts` on `O` literally, by `run_spotDecideM`, and the bound that DR-044 proves for the clear verifier's spot check (`spotDecide_sound` inside `V1RDirectCloseSound`) applies to the clear claim with no change. The game adds no term for the positions, and no new spot bound is stated (Lean, `directCloseAccepts_of_checks`, `game_avoids`).

What is not covered. In the deployed protocol the sponge absorbs the commitment of the first table and not the message. Two commitments to one message, for example with another `c` or other padding, draw other positions, so a prover can grind over commitments. The ideal game has no commitment and draws from `w` alone; `c` is not absorbed. The step from positions drawn from the commitment to positions drawn from the message is inside the opening-knowledge hypothesis and its `εAkita` (inferred). An implementation should absorb the statement and the first commitment in the decider's capacity, and the hypothesis has to be read as covering it.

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
- **Completeness at the level of the claims.** For a clear claim that `DirectCloseAccepts` accepts and coefficients of which each message is the systematic message, the honest transcript holds that claim, has all five parts at every challenge, and neither challenge has a bad value (Lean, `honest_claim`, `honest_checks`, `honest_off_bad`). It is not a statement that the game accepts the honest prover (limitation 3).

### 5. Composition

- **With a bound for the clear verifier.** For any property `Fails` of a clear claim, such as that an extractor returns no valid run: the game's verifier accepts two tables whose clear claim fails with probability at most `Q · ε` plus the probability that the clear verifier accepts that claim on `O` and it fails (Lean, `composed`). With Akita's openings and a bound `δ` on the second, at most `Q · ε + δ + εAkita` (Lean, `composed_real`).
- **With the ideal direct close.** For every permutation and certificates within the bound that verify and open the export digests, the ideal final verifier accepts each clear claim that the clear one accepts (Lean, `directCloseIdealAccepts_iff`, as `V1RDirectCloseCompression` restates it). So a transcript that the game accepts on `σ` yields, except on the game's bad paths, a clear claim to which `V1RDirectCloseSound` applies: below a `2^-54` share of the permutations, the extractor returns a valid run or a collision. The two bounds are not one inequality (limitation 2).
- **The deployed circuits.** Under `two_slot_direct_close_transfer` at the deployed instance and `OpeningKnowledge` for the game on Poseidon2, and no other hypothesis: the conclusion `V1RDirectCloseDeployedKnowledgeSoundStatement` holds at the transfer's error, and each prover with Akita's openings makes the verifier accept a statement with no accepted clear claim with probability at most `Q/2^119 + εAkita` (Lean, `V1RDirectCloseCompressionDeployed`). The proposition now asks that each decider opens at least 134 positions; without that it is false for a decider with no position.

### 6. The final output and its size

The final output is `CloseOutput` (Lean, `Proofs/IVC/Scheme/TwoSlotRDirectCloseOutput.lean`): the part outside the opening, the tables' commitments, and one Akita opening. Outside the opening (`CloseOutside`): `n`, `z_0`, `z_n`; each accumulator's instance; each bundled sum-check's round polynomials and named values; the round polynomials of the step lanes' batch and of the closing lane's batch; the register's named values; the round polynomials of the scalar main sum-check. The transcript's tables do not appear: they are behind the commitments.

The count is of the game as it sends its messages: every round polynomial with all its coefficients, 2 base elements for an element of `E` and 4 for one of `K`, so 16 and 32 bytes (Lean, `CloseShape.elements`, `CloseOutside.card`).

| Case | Shape | Elements outside the opening | Bytes | Commitments |
|---|---|---|---|---|
| One step, no hash accumulator | Step lane of 26 rounds and degree 8, closing lane of 20 rounds and degree 8, 2 lanes of 4 values, main sum-check of 22 rounds | 985 | 7,880 | 1 |
| `m` uncertified steps before the first refresh, `m ≤ 65` | One batch for the step lanes, `m + 1` lanes, main sum-check of 28 rounds | `1013 + 8m`; 1,533 at 65 | 12,264 at 65 | 1 |
| Past the first refresh, `a` accumulators, `m ≤ 129` | Also 3 lanes and one bundled sum-check of 26 rounds and degree 8 over `K` for each accumulator, main sum-check of 29 rounds | `1019 + 1224a + 8m`; 4,499 at `a = 2`, `m = 129` | 35,992 | 2 |

(Lean, `oneStep_elements`, `beforeRefresh_elements`, `pastRefresh_elements`, `closeOutput_bytes`.) The tables fit the cells of those main sum-checks: `2^21 + 2^20 ≤ 2^22`, `65 · 2^21 + 2^20 ≤ 2^28`, and `129 · 2^21 + 2^20 + 2 · 2^24 ≤ 2^29` (Lean, `closeTable_cells`). The shapes are this record's layout. No setup of the game is constructed with them.

The bytes of the commitments and the opening are measurements. No theorem states them. They are those of the size probe on branch `nico/direct-close-size-probe`, commit a4b07cc8 (measured there, not on this branch): an Akita single-group opening of dense cells is 69.3 KB at `2^22`, 74.1 KB at `2^24`, 75.3 KB at `2^28`, 74.4 KB at `2^29` and 83.0 KB at `2^30`; a commitment is 471 B at every size; a second precommitted table of `2^24` or `2^25` cells beside a `2^28` main table changes the opening by under 100 B and adds 479 B. Commitments and opening together at the direct close are 76.2 KB at 65 steps and 75.4 KB at 129 steps. Earlier measurements of Akita's opening are in DR-028, DR-034 and DR-037.

**Verdict against 75 to 80 KB** (computed: the proved count plus the measured commitments and opening).

| Case | Commitments and opening | Outside, as sent | Total | Against 80 KB |
|---|---|---|---|---|
| One step | 69.3 + 0.5 KB | 7.9 KB | about 77.6 KB | Inside |
| 65 steps | 76.2 KB | 12.3 KB | about 88.5 KB | Over by about 8.5 KB |
| 129 steps, both accumulators | 75.4 KB | 36.0 KB | about 111.4 KB | Over by about 31 KB |

- **One step fits.** It fits as sent, and DR-034's compressed round encoding lowers it further.
- **A run of 2 to 65 steps does not fit as sent.** Already at a main table of `2^24` cells, up to 7 steps, the total is about 82.7 KB (computed: 74.1 + 0.5 + 8.1). The cheapest change is the encoding and the lanes, not the game: DR-034's round compression, and shared lanes in place of one lane a step. The probe extrapolates the whole argument to 83.3 to 84.4 KB with shared lanes and to 88 to 93 KB with one lane a step (computed there from the encoding; not measured). So with the cheapest change this case is still over by about 3.3 to 4.4 KB.
- **A run past the first refresh does not fit.** As sent it is over by about 31 KB. Of the 36.0 KB outside, 15.2 KB are the two bundled sum-checks over `K` (computed: `2 · (26 · 9 + 4) · 32`), 7.9 KB the two instances, and 8.7 KB the named values of 136 lanes. The cheapest changes, in order: shared lanes; one bundled sum-check for both kinds under a batching challenge, which halves 15.2 KB; DR-034's round compression. The probe's extrapolation with shared lanes, 83.3 to 84.4 KB, is the best figure in hand, and it is over by 3.3 to 4.4 KB.
- **The main table must stay at or below `2^29` cells.** At `2^30` the opening is 8.6 KB larger (measured, the probe). `closeTable_cells` shows the layout of this record does.

So the target is met for one step and missed for longer runs, by about 3 to 4 KB at best and more as the game is sent. Meeting it needs fewer bytes outside the opening than the direct path's encoding gives, or a smaller opening.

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

**What Lean proves of the compact game** (`Claims/TwoAccumulator/DirectCloseCompact.lean`, `tests/V1R/TwoSlotRDirectCloseCompact.lean`): knowledge with ideal openings at `Q · ε` (`sound`) and with Akita's openings at `Q · ε + εAkita` (`real_sound`); the composition in two and three terms (`composed`, `composed_real`); completeness at the level of the claims, with no bad value of `ρ`, `γ` or `ζ` for the honest tables (`honest_complete`); with no accumulator no challenge is bad and the side claim is the zero sum from zero (`bad_of_no_accumulator`); `ε ≤ 2^-119` at v1 for sizes of at most 300, at 9 and 10 children (`V1RDirectCloseCompact`, `V1RDirectCloseCompactTen`); and the deployed circuits under the same two named hypotheses and no other (`V1RDirectCloseCompactDeployed`).

**The count** (Lean, `Proofs/IVC/Scheme/TwoSlotRDirectCloseCompactOutput.lean`: `CompactShape.elements`, `CompactOutside.card`, `compactOutput_cases`, `compactOutput_bytes`). Elements of `ℤ_q`, 8 bytes each, 2 for an element of `E`.

| Case | Shape | Elements | Bytes | Groups |
|---|---|---|---|---|
| One step | One sum-check of 26 rounds, 7 elements of `E` a round; 8 named values; main sum-check of 22 rounds | 479 | 3,832 | 1 |
| Before the first refresh, any number of steps | One sum-check of `26 + index` rounds, 7 a round; 8 named values; main sum-check of `main` rounds | `391 + 14 · index + 4 · main`; 601 at `index = 7`, `main = 28`; 605 at `main = 29` | 4,808; 4,840 | 1 |
| Past the first refresh, `a` accumulators | One sum-check of 33 rounds, 8 a round; `12 + 8a` named values; `α`, `τ`, `η` of each instance; main sum-check of 29 rounds | `679 + 224a`; 903 at `a = 1`; 1,127 at `a = 2` | 7,224; 9,016 | 2 |

Against the game as first sent the count falls by 506, 932 and 3,372 elements (Lean, `compactOutput_saving`). Past the first refresh with both accumulators the 9,016 B are: 72 for the statement, 16 for the two slot depths, 3,328 for `α`, `τ` and `η` of two instances, 4,224 for the one sum-check, 448 for the named values and 928 for the main sum-check (Lean, `compactOutput_breakdown`). 65 uncertified steps of a kind fit `2^7` slots (Lean, `compactSlots`). The shapes are this record's layout, and no setup is constructed with them.

**Verdict against 75 to 80 KB** (computed: the proved count plus the measured commitments and opening of section 6).

| Case | Commitments and opening | Outside | Total | Against 80 KB |
|---|---|---|---|---|
| One step | 69.8 KB | 3.8 KB | about 73.6 KB | Inside, below the range |
| Up to 7 steps, table of `2^24` cells | 74.6 KB | 4.2 KB (`index = 3`, `main = 24`: 529 elements) | about 78.8 KB | Inside |
| 64 or 65 steps, table of `2^28` cells | 76.2 KB | 4.8 KB | about 81.0 KB | Over by about 1.0 KB |
| The same, table padded to `2^29` cells | 74.9 to 75.4 KB | 4.8 KB | about 79.7 to 80.2 KB | At the limit |
| Past the first refresh, one accumulator | 75.4 KB | 7.2 KB | about 82.6 KB | Over by about 2.6 KB |
| Past the first refresh, both accumulators | 75.4 KB | 9.0 KB | about 84.4 KB | Over by about 4.4 KB |

- **One step is inside**, with about 6 KB to spare.
- **A run before its first refresh is inside up to 7 steps and at the limit at the cap.** Between 8 and 63 steps the table has `2^25` to `2^27` cells, whose openings are not measured; they lie between the `2^24` and `2^28` figures if the opening grows with the table. At 64 and 65 steps the total is 81.0 KB with the measured 76.2 KB. The single-group opening measured smaller at `2^29` than at `2^28` (74.4 against 75.3 KB), so padding the table to `2^29` cells gives 79.7 KB from that figure and 80.2 KB from the direct close's 75.4 KB. No run of this case is measured as a whole.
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

## Alternatives

- **Draw `γ` with `ρ`, before the main table.** Rejected: unsound in the game, since the opened symbols are not yet fixed.
- **Put the opened symbols in the first table.** It would let `γ` be drawn once with `ρ`. Rejected for now: the first table would then depend on the positions, which are drawn from it.
- **Wrap `directCloseVerifierM` as one circuit.** Rejected: the verifier absorbs `2^23` base elements a kind in 699,071 permutation calls (DR-044, section 6), which the joint claim on the two tables replaces with a check at one point.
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
| `V1RDirectCloseCompressionDeployed` | The deployed circuits under the two named hypotheses |

| Target of the compact game (`tests/V1R/TwoSlotRDirectCloseCompact.lean`) | Statement |
|---|---|
| `V1RDirectCloseCompact`, `V1RDirectCloseCompactTen` | The compact game at 9 and at 10 children, for the deployed and the ideal step circuits, on every permutation, with `ε ≤ 2^-119` |
| `V1RDirectCloseCompactDeployed` | The deployed circuits under the two named hypotheses |
| `rCompactField`, `rCompactBundle` | The field part of the setup and the bundled sums' true rounds at the deployed instance |

Limitations:

1. **No setup is constructed.** `DirectCloseCompression` has fields that are hypotheses of every theorem: `binds` (a cleared register gives the lanes' checks, the paths, the joint check and the true named values), `bundle_rounds`, `bundle_start`, `bundle_end` (the bundled sum-check's true rounds), `evaluates`, `degrees`, `positive` and `routing`. `binds` is the row binding of DR-034's game, which is a hypothesis there as well (`RegisteredLanes.RowBinding`). No theorem gives a setup at the deployed layout, so no theorem says that the sizes of section 6 are those of a sound register. The same holds of `DirectCloseCompact`: its field part and its bundled sums' rounds are proved at the deployed instance, and its batch, `bundle_end` and `binds` are hypotheses (section 9).
2. **The composition is one inequality for the ideal step circuits, in a new experiment.** `Game.prob` fixes the permutation and counts no query of the prover, so `composed_real` still takes the clear verifier's error as a hypothesis `δ`, and `V1RDirectCloseCompressionDeployed` is still a conjunction about two experiments. `direct_close_composed_extraction` joins the game and the ideal direct close in `Compression.Game.Interaction`: the prover and the game's verifier ask the permutation by counted queries, and the probability is over a uniform permutation and the coins. The bound is `queries · ε` plus `directError` at the experiment's queries and the ideal verifier's (Lean; `V1RDirectCloseComposed`, `V1RDirectCloseComposedTen` at `queries/2^119 + rDirectError`, with `rDirectError < 2^-54`). The event names the exported certificates, which the game does not bind, and the step circuits are the ideal ones. A `Game.Strategy` is not such a prover: it reads the game, which is a function of the permutation, at no counted query.
3. **Completeness of the game's run holds for a complete register.** `direct_game_complete` proves that DR-034's direct game accepts a table that clears the register with probability 1, and `direct_close_game_complete` that this game accepts the honest prover with probability 1 (Lean; `V1RDirectCloseGameComplete`, `V1RDirectCloseGameCompleteTen`). The second takes `RegisterComplete`, the converse of `binds`, as a hypothesis on the setup: no setup is constructed (limitation 1).
4. **The classical random oracle model, with a rewinding extractor, for Akita.** `εAkita` has no number (ePrint 2026/1983, Theorem 3.10, as DR-028 cites it).
5. **The lattice fold is not decided.** The game compresses a verifier that opens neither lattice accumulator. See the Summary.
6. **No zero knowledge.** Nothing here states it for the argument or the opening.
7. **Sizes for runs longer than one step are unmeasured as a whole**, for both games. The commitments and the opening are measured at the tables' sizes; the bytes outside the opening are a count of the game as sent, and the totals with shared lanes are the probe's extrapolation.
8. **Rust is not implemented.** The probe names what an implementation must lift: `compress::MAX_RUNS` is 64; index-variable shared lanes are not implemented; the direct path takes one claim group, so a second table needs two-group schedule rows; the 128-bit policy is not exposed by the integration (read, the probe's note).
9. **The positions are drawn from the message in the game and from a commitment in the protocol** (section 2).
10. **The game's error at `2^64` queries is `2^-55`**, beside the ideal direct close's `2^-54`. They are terms of different experiments and are not added by a theorem.

## Ways this could be wrong, for a reviewer

- `binds` is where a layout can be unsound. Check that a register for it routes every uncertified step's assignment and the closing lane's to the cells that `CloseBody` names, and that the positions enter the closing lane as public inputs taken from `CloseView`.
- The batches, the weights and `bundleEnd` read `CloseView`. Check that an implementation's verifier computes them from the statement, the instances, the positions and the challenges, and from nothing the prover holds.
- `pointBad` is fixed by the first table and `batchBad` by both tables and the point. Check that the Fiat–Shamir transcript absorbs the first commitment before `ρ` and the main commitment before `γ`.
- The count takes 4 named values a lane and a degree of 8 for both fresh batches. Another layout changes the numbers of section 6.
- `CloseForged` quantifies over all clear claims of the statement. Check that this is the event that Akita's theorem can deliver.

## Open

1. A setup of either game at the deployed layout, with `binds` proved. For the compact game the open goal is `Nonempty ((v1Scheme base circuits B lays words seed).DirectCloseCompact (v1Deciders base seed) Shown (Duplex.poseidonZ Q) (Fq2 Q 2))` with sizes of at most 300.
2. One inequality for the composed experiment: a model in which the game's prover queries the permutation.
3. Completeness of the game.
4. With the compact game: the 2.6 to 4.4 KB above 80 KB past the first refresh, and a measurement at the cap before it.
5. Rust, and a measurement of the whole argument.
6. `two_slot_direct_close_transfer`, and a number for `εAkita`.

## Sources

- This project: DR-028, DR-034, DR-037, DR-041, DR-043, DR-044. Lean: `Proofs/IVC/Scheme/TwoSlotRDirectCloseCompression.lean`, `Proofs/IVC/Scheme/TwoSlotRDirectCloseOutput.lean`, `Proofs/Accumulation/Hash/CloseConsistency.lean`, `Proofs/Accumulation/Hash/WeightStructure.lean`, `Proofs/Accumulation/Hash/WeightTableCost.lean`, `Proofs/Compression/Fresh/Direct/Composition.lean`, `Proofs/FPrime/TwoSlot/CloseLaneSize.lean`, `Claims/TwoAccumulator/DirectCloseCompression.lean`, `tests/V1R/TwoSlotRDirectCloseCompression.lean`. The compact game: `Proofs/Compression/Game/CodedSumCheck.lean`, `Proofs/Compression/Fresh/Direct/SharedClaim.lean`, `Proofs/IVC/Scheme/TwoSlotRDirectCloseCompact.lean`, `Proofs/IVC/Scheme/TwoSlotRDirectCloseCompactOutput.lean`, `Proofs/Accumulation/Hash/BundleRounds.lean`, `Claims/TwoAccumulator/DirectCloseCompact.lean`, `tests/V1R/TwoSlotRDirectCloseCompact.lean`.
- The size probe: branch `nico/direct-close-size-probe`, commit a4b07cc8.
- The Akita group probe: branch `nico/native-lattice-decider-probe`, commit 86e3294a.
- Akita: ePrint 2026/1983, Theorem 3.10, as DR-028 cites it.

## Revision history

- **The game's run and the composed experiment, 2026-12-26.** Three statements that this record listed as open are proved (Lean, `Claims/TwoAccumulator/CompressionRuns.lean`). The direct game and this game accept the honest prover with probability 1, the second for a register that is complete (`direct_game_complete`, `direct_close_game_complete`; limitation 3, Open 3). The game and the ideal direct close are one experiment over the permutation and the coins, with the bound `queries · ε + directError` at the total query count, for the ideal step circuits (`direct_close_composed_extraction`, on `Interaction.exists_computation`, which fixes the coins of an experiment with an oracle; limitation 2, Open 2). Still open: a setup with `binds` and `RegisterComplete` proved, the deployed step circuits, and a number for `εAkita`.
- **The compact game, 2026-12-26.** Section 9 added. One sum-check for every lane and both bundled claims, encoded rounds, shared lanes, and `α`, `τ`, `η` alone of an instance in the clear. Outside the opening: 479 elements for one step, 601 to 605 before the first refresh, 903 and 1,127 past it. One step and short runs are inside 80 KB, the cap before the first refresh is at the limit, and runs past the first refresh are over by 2.6 to 4.4 KB. The field part of the setup and the bundled sums' rounds are proved at the deployed instance; the batch and `binds` are not constructed. Every limitation of the first game stands, and the lattice fold is still not decided.
