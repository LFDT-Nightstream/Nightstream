# DR-045: The compression game of the direct close

Status: **Proposed**, 2026-12-26, pending the owner's acceptance and cryptographic review. Nothing here is implemented in Rust. Lean states the game, proves its knowledge with ideal openings and under Akita's opening knowledge, its reduction to the clear final verifier of DR-044 check by check, its composition with a bound for the clear verifier, completeness at the level of the claims, and a count of the final output outside the opening. No setup of the game is constructed for the deployed layout (limitation 1). The record concerns the two-slot scheme, which is outside deployed v1 (DR-027 governs v1).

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

| Target at the deployed instance (`tests/V1R/TwoSlotRDirectCloseCompression.lean`) | Statement |
|---|---|
| `V1RDirectCloseCompression`, `V1RDirectCloseCompressionTen` | The game at 9 and at 10 children, for the deployed and the ideal step circuits, on every permutation, with `ε ≤ 2^-119` |
| `V1RDirectCloseCompressionDeployed` | The deployed circuits under the two named hypotheses |

Limitations:

1. **No setup is constructed.** `DirectCloseCompression` has fields that are hypotheses of every theorem: `binds` (a cleared register gives the lanes' checks, the paths, the joint check and the true named values), `bundle_rounds`, `bundle_start`, `bundle_end` (the bundled sum-check's true rounds), `evaluates`, `degrees`, `positive` and `routing`. `binds` is the row binding of DR-034's game, which is a hypothesis there as well (`RegisteredLanes.RowBinding`). No theorem gives a setup at the deployed layout, so no theorem says that the sizes of section 6 are those of a sound register.
2. **The composition is one inequality for the ideal step circuits, in a new experiment.** `Game.prob` fixes the permutation and counts no query of the prover, so `composed_real` still takes the clear verifier's error as a hypothesis `δ`, and `V1RDirectCloseCompressionDeployed` is still a conjunction about two experiments. `direct_close_composed_extraction` joins the game and the ideal direct close in `Compression.Game.Interaction`: the prover and the game's verifier ask the permutation by counted queries, and the probability is over a uniform permutation and the coins. The bound is `queries · ε` plus `directError` at the experiment's queries and the ideal verifier's (Lean; `V1RDirectCloseComposed`, `V1RDirectCloseComposedTen` at `queries/2^119 + rDirectError`, with `rDirectError < 2^-54`). The event names the exported certificates, which the game does not bind, and the step circuits are the ideal ones. A `Game.Strategy` is not such a prover: it reads the game, which is a function of the permutation, at no counted query.
3. **Completeness of the game's run holds for a complete register.** `direct_game_complete` proves that DR-034's direct game accepts a table that clears the register with probability 1, and `direct_close_game_complete` that this game accepts the honest prover with probability 1 (Lean; `V1RDirectCloseGameComplete`, `V1RDirectCloseGameCompleteTen`). The second takes `RegisterComplete`, the converse of `binds`, as a hypothesis on the setup: no setup is constructed (limitation 1).
4. **The classical random oracle model, with a rewinding extractor, for Akita.** `εAkita` has no number (ePrint 2026/1983, Theorem 3.10, as DR-028 cites it).
5. **The lattice fold is not decided.** The game compresses a verifier that opens neither lattice accumulator. See the Summary.
6. **No zero knowledge.** Nothing here states it for the argument or the opening.
7. **Sizes for runs longer than one step are unmeasured as a whole.** The commitments and the opening are measured at the tables' sizes; the bytes outside the opening are a count of the game as sent, and the totals with shared lanes are the probe's extrapolation.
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

1. A setup of the game at the deployed layout, with `binds` proved.
2. One inequality for the composed experiment: a model in which the game's prover queries the permutation.
3. Completeness of the game.
4. The 3 to 4 KB above 80 KB for runs longer than one step.
5. Rust, and a measurement of the whole argument.
6. `two_slot_direct_close_transfer`, and a number for `εAkita`.

## Sources

- This project: DR-028, DR-034, DR-037, DR-041, DR-043, DR-044. Lean: `Proofs/IVC/Scheme/TwoSlotRDirectCloseCompression.lean`, `Proofs/IVC/Scheme/TwoSlotRDirectCloseOutput.lean`, `Proofs/Accumulation/Hash/CloseConsistency.lean`, `Proofs/Accumulation/Hash/WeightStructure.lean`, `Proofs/Accumulation/Hash/WeightTableCost.lean`, `Proofs/Compression/Fresh/Direct/Composition.lean`, `Proofs/FPrime/TwoSlot/CloseLaneSize.lean`, `Claims/TwoAccumulator/DirectCloseCompression.lean`, `tests/V1R/TwoSlotRDirectCloseCompression.lean`.
- The size probe: branch `nico/direct-close-size-probe`, commit a4b07cc8.
- Akita: ePrint 2026/1983, Theorem 3.10, as DR-028 cites it.

## Revision history

- **The game's run and the composed experiment, 2026-12-26.** Three statements that this record listed as open are proved (Lean, `Claims/TwoAccumulator/CompressionRuns.lean`). The direct game and this game accept the honest prover with probability 1, the second for a register that is complete (`direct_game_complete`, `direct_close_game_complete`; limitation 3, Open 3). The game and the ideal direct close are one experiment over the permutation and the coins, with the bound `queries · ε + directError` at the total query count, for the ideal step circuits (`direct_close_composed_extraction`, on `Interaction.exists_computation`, which fixes the coins of an experiment with an oracle; limitation 2, Open 2). Still open: a setup with `binds` and `RegisterComplete` proved, the deployed step circuits, and a number for `εAkita`.
