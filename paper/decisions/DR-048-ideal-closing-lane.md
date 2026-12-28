# DR-048: An ideal closing lane, and one wider assumption for the table game of the deployed register

Status: **Proposed**, 2026-12-27, pending the owner's acceptance and cryptographic review. Nothing here is implemented in Rust. The record concerns the final proof of the two-slot scheme, variant R of DR-041 with the direct close of DR-044 and DR-045, which is outside deployed v1 (DR-027 governs v1).

The record marks where each claim comes from. "Lean" means the named declaration in `formal/` proves it. "Literature" means the cited paper states it and Lean does not. "Argued" means this record derives it and nothing checks it.

## Summary

Past the first refresh, the compressed final proof opens paths of each hash accumulator's tree, and the closing lane hashes those paths on Poseidon2 by rows. A hash that rows compute cannot be replaced by a random permutation, so the bound of DR-045 for every prover was in two experiments that no theorem joined. The proposition that was assumed to join them is expected false.

This record adds an ideal closing lane with no hash of a tree, whose final verifier checks the opened paths' hashes on the permutation in the clear. For it, one setup, one game and one prover are in one experiment over a uniform permutation. It then states one wider assumption: the soundness of the interactive table game of the deployed register with the deployed step circuits. That game is not the final output. Section 5 lists what else the final output needs.

| | |
|---|---|
| The ideal lane | `CloseMode.ideal`: the closing lane with the positions' digits and no hash row (Lean, `closeLaneFC`) |
| Its setup | `accSetupIdeal`: the setup of `accSetup` at that lane. Its register names no permutation (Lean, `accSetupIdeal_shape`) |
| Its final verifier | The game's acceptance and `PathsHashOn σ`: every opened path hashes from its leaf to the root on `σ` (Lean, `IdealLaneCertified`) |
| Knowledge soundness, or a collision of the fixed sponges | Every state-restoration prover, over a uniform permutation, at v1's sizes: the extractor returns neither a run nor a collision of the instance's sponges with probability at most `n / 2^119 + rCoinError`, below `2^-53`, with no term left (Lean, `V1RDirectCloseIdealLaneKnowledge`) |
| Soundness at a claim with no run | The same number plus the probability that the extractor returns a collision of the instance's fixed sponges. That term is not of the ideal model and has no bound there (Lean, `V1RDirectCloseIdealLane`, `collision_share_zero_of_free`) |
| Not degenerate at any permutation | On each permutation some prover, built with that permutation's hashes, is accepted with probability 1 (Lean, `accSetupIdeal_complete`, `V1RDirectCloseIdealLaneHonest`). This is not completeness over a sampled permutation |
| The deployed lane | A table that clears the deployed register has the ideal lane's conclusions and the clear check on Poseidon2 (Lean, `accSetup_gives_ideal`). The converse is not proved |
| The assumption | `two_slot_direct_close_compressed_transfer`: soundness of the interactive table game of the deployed register with the deployed step circuits, for bounded machines over a sampled seed (assumed). At v1 it is `V1RDirectCloseCompressedTransfer`, at the canonical codes of DR-049 |
| Deleted | The seeded proposition on the two Poseidon2 terms of DR-045 section 12. Its class of provers was empty at v1, and with a class that is not empty it is expected false (section "Deleted") |

## Problem

- **A hash checked by rows cannot be idealised.** The deployed closing lane has rows that compute Poseidon2 on each opened path. A table satisfies those rows only for Poseidon2. So the register of `accSetup` binds the opened paths on Poseidon2 alone, and no setup with an accumulator binds on every permutation (Lean, `DirectCloseCoin.degenerate_of_binds_every` shows what binding on every permutation would force).
- **The bound was in two experiments.** DR-045 section 12 bounds the game's half on the fixed Poseidon2 and the extraction half over a uniform permutation, for the same lifted prover. Two terms on the fixed Poseidon2 were left: the probability that a fixed extractor fails on an anchored transcript, and the probability that it returns a collision of a fixed sponge.
- **The assumption on those terms is expected false.** A seeded proposition bounded the two terms for bounded machines over a sampled seed. It is deleted (section "Deleted"). Both terms are events of one fixed extractor that reads the prover's queries. On a fixed computable hash a prover computes every hash itself and asks no query. The extractor then reads nothing of the prover's hashes and finds no run, for an honest prover of a valid run as well. A review found the proposition expected false for this reason (argued; no Lean theorem refutes it).

## Decision

### 1. The construction

The ideal closing lane removes the rows that hash an accumulator's tree. Each opening keeps the digits of its position and nothing else. Every other row of the register, the layout, the messages and the two tables are unchanged. The final verifier of the ideal game reads the opened paths from the accepted transcript and checks each one on the permutation in the clear: from the leaf, up the path, to the accumulator's root.

This is the construction of ePrint 2023/1646, sections 1.1.2 and 2.3: remove the oracle's gates from the circuit, read the query-answer pairs from an augmented instance, and check them against the oracle (literature). The last step of that work, from the scheme with the oracle back to the scheme whose circuit computes the hash, is an open conjecture there too (literature). It is the assumption of section 4 here.

In Lean the lane has a mode, `CloseMode`, with the deployed mode as the default. Every definition and theorem of the closing lane, the register and the setup is stated once over the mode. No deployed statement changed its meaning. `closeOpensFC` is the only definition that reads the mode.

### 2. The ideal verifier is not succinct

The ideal verifier reads every opened path: 134 paths a kind, each of the tree's height. That is the price of the construction and it is forced. A succinct argument in the random oracle model whose verifier makes few queries cannot have its soundness proved by an extractor that only reads queries when the oracle is computed inside the proved statement (literature: ePrint 2024/728, Theorems 1 and 2; ePrint 2026/3552, Theorem 2, informal). So the object with a proof in the ideal model is the one whose verifier makes the queries itself, and the deployed object, whose rows make them, is reached by an assumption.

The ideal lane is smaller than the deployed one, since it has no hash rows (Lean, `closeLane_ideal_r_134`, `closeRegister_ideal_fits`):

| | Deployed lane | Ideal lane |
|---|---|---|
| Own columns | 860,880 | 126,024 |
| Rows | 866,935 | 131,007 |
| Input columns | 57,768 | 57,768 |

Both fit the deployed layout's `2^20` cells for the lane, so the ideal setup uses the deployed layout (Lean, `rAccSizesIdeal`, `rAccLaneIdeal_inside`).

### 3. What is proved

All of it is for the game whose messages are the tables, with drawn positions.

- **Binding with no permutation.** A table that clears the ideal register has the lanes' checks, paths of the tree's height that run to the drawn positions, and the check on each accumulator's two tables (Lean, `accSetupIdeal_shape`, `DirectCloseCoin.BindsShape`).
- **Knowledge soundness or a collision of the fixed sponges, for every prover, one experiment, with no term left.** Take any state-restoration prover of the ideal game with at most `m` queries of the permutation and at most `n` restorations. Over a uniform permutation, the probability that the game accepts its lift, the opened paths hash on the permutation, the certificates are valid on it, and the extractor returns neither a run on the schedule nor a collision of one of the instance's sponges is at most `n · ε` plus the ideal verifier's error (Lean, `DirectCloseCoin.composed_extraction_ideal`, `coin_composed_knowledge_ideal`). The probability that the ideal final verifier accepts the prover itself is at most that plus the probability that the extractor succeeds on the lift (Lean, `DirectCloseCoin.composed_certified_ideal`).
- **At v1's sizes.** With 9 and 10 children, the ideal step circuits, `m + 2 · (n + 1) ≤ 2^64` and at most `2^49` exported certificates a kind: `n / 2^119 + rCoinError`, which is below `2^-53` (Lean, `V1RDirectCloseIdealLaneKnowledge`, `V1RDirectCloseIdealLaneKnowledgeTen`). What is below `2^-53` is the failure of knowledge soundness or a collision of the fixed sponges: the extractor succeeds when it returns a run or such a collision, and no theorem bounds the second outcome. The comparison of the prover with its lift is stated for every property of the prover's output, with the property on both sides, and on the lift alone the verifier accepts with valid certificates while the extractor returns neither outcome with probability below `2^-53` (Lean, `V1RDirectCloseIdealLaneJoint`, `share_certified_not_extracted_le`). At `2^64` queries and `2^49` certificates a kind `rCoinError` is about `2^-54.375`, and with `n = 2^62` restorations the sum is about `2^-54.16` (computed from the closed form, not a Lean statement).
- **At a claim with no valid run.** The probability that the ideal final verifier accepts a prover with valid certificates for a claim with no valid run of the application is at most that number plus the probability that the extractor returns a collision of one of the instance's sponges (Lean, `ideal_prover_no_run`, `V1RDirectCloseIdealLane`). That last term is not a quantity of the ideal model. The state hash and the pending, accumulator and export digests are on the instance's own sponge, the fixed Poseidon2 sponge, and the sampled permutation is used by the trees, the spot sponge and the certificates alone. The term is zero when the fixed sponges have no collision, on every permutation (Lean, `collision_share_zero_of_free`), so sampling the permutation says nothing of it.
- **Why the state hash is not put on the sampled permutation.** The step circuits compute the state hash and the three digests by rows, and their soundness is proved for the Poseidon2 sponge alone (Lean, `idealStep_sound` takes `X.sponge = Duplex.v1`). An instance whose state hash is on the sampled permutation would need step circuits whose rows compute that permutation, and one circuit is sound for every permutation only if it accepts nothing (argued; it is the argument of `degenerate_of_binds_every` for the step circuit). The clear check that idealises the closing lane does not carry over: the final verifier would have to hold every step of the run. So a birthday bound for this term is not available, and collision resistance of the fixed sponges stays an assumption (`OpenSecurity.two_slot_ideal_sponge_collision`).
- **Not degenerate at any permutation.** For a claim that the clear final verifier accepts on a function `O`, the ideal game accepts at every challenge, on a transcript whose paths hash on `O` and that has the relaxed final predicate on `O` (Lean, `accSetupIdeal_complete`). At v1's sizes, for a run past its first refresh with one accumulator or both, on every permutation some prover with 72 restorations and no query is accepted with probability 1 with valid certificates (Lean, `V1RDirectCloseIdealLaneHonest`, `V1RDirectCloseIdealLaneHonestTen`). The prover is a different one for each permutation: its cells hold that permutation's hashes. Completeness over the sampled permutation is a different statement and is not proved: one prover, with a counted number of queries, that the ideal final verifier accepts with probability 1 on every permutation. Two parts of it are proved. A value of the permutation that counted calls compute and a family of provers indexed by it give one prover with those queries and the experiment of each permutation's prover (Lean, `Restorer.after`, `Restorer.prob_erase_after`, `Restorer.exists_prover_of_computes`). And a prover that is accepted with probability 1 over the permutation has a lift on which the extractor returns a run or a collision of a fixed sponge with probability at least `1 - (n / 2^119 + rCoinError)`, above `1 - 2^-53` (Lean, `V1RDirectCloseIdealLaneExtracts`). The family is not built: the honest prover of each permutation comes from an existential main table, and its accepted event fixes the clear claim and not the opened symbols, so no theorem says that the prover of one permutation is accepted on another permutation with the same honest hashes.
- **The deployed lane at the real hash.** A table that clears the deployed register has the ideal lane's conclusions and the clear check on Poseidon2 (Lean, `accSetup_gives_ideal`). This is one direction for one table. That a table of the ideal lane whose paths hash on Poseidon2 completes to a table of the deployed lane is not proved, so the two games are not shown to accept the same provers.

### 4. The widened transfer assumption

`two_slot_direct_close_compressed_transfer` (Lean statement, `Proofs/IVC/Scheme/TwoSlotRDirectCloseIdealLaneTransfer.lean`, exported in `Claims/Security/Open/Security.lean`) is the sibling of `two_slot_direct_close_transfer` for the game with drawn positions. It is the soundness of the interactive table game of the deployed register. It is assumed and not proved. At the deployed v1 instance with the constructed setup `rAccSetup` it is the definition `V1RDirectCloseCompressedTransfer` (`tests/V1R/TwoSlotRDirectCloseCompressedTransfer.lean`), stated at the canonical codes `v1Codes` of DR-049.

- **Experiment.** A uniform 32-byte seed keys the instance and is in every tag. A machine within a profile prints the prover's tree from the seed and a tape. Every tree has at most `n` restorations. The permutation is the fixed Poseidon2.
- **Statement.** Three conclusions. `ε` is not negative. The class of provers holds an honest family: one that the machine prints and that the game accepts with probability 1 on claims with a valid run (`DirectCloseCompressedHonest`). And the mean over the seed and the tape of the probability that the game with drawn positions accepts a claim with no valid run of the application is at most `ε n` (`DirectCloseCompressedSound`).
- **Why the first two.** Without them the third held at every `ε`, a negative one included, at a profile with no control: no machine fits it, so the class of provers is empty. With them the proposition is false there, and false at a negative `ε` (Lean, `compressed_transfer_false_of_no_control`, `compressed_transfer_false_of_neg`, and at v1 `V1RDirectCloseCompressedTransferGives`).
- **Hypotheses.** Seven: the seed is in the parameter words, in the certificates' tree tags and in the deciders' tags; each deployed step circuit is sound for its layout with certificates on Poseidon2 and its layout is ranged; the compiled steps are on the deployed circuits' systems; each decider opens at least 134 positions. They hold together at the deployed v1 instance (Lean, `V1RDirectCloseCompressedTransferPremises`). The setup at v1 is the constructed one, whose draws fit `2^-119` (Lean, `v1Setup_fits`).
- **The codes.** A machine reads a prover's view and prints its moves by codes. The table game's main message holds a table, a function on `ℕ`, and a position holds that message, so the game's moves have no injective code (Lean, `Restorer.not_injective_of_tables`, `v1Setup_no_move_code`). An earlier class of provers asked for a pair of injective codes. It had no element at this game, and a statement over every such pair was over none. That class is deleted. The proposition takes `Restorer.Codes`: the view is written as bits and the machine's output is read as a move by a decoder. The codes are parameters and nothing is asked of them. Two limits follow. A decoder chosen with the seed can read one string as a move that no machine within the profile finds, so the proposition has meaning only for codes that one machine computes. And a family with a move that the decoder does not read is printed within no profile (Lean, `Restorer.not_prints_of_unread`). At this game no decoder reads every move, so at every codes some family with at most one restoration is outside the class at every profile (Lean, `v1Setup_unread`). The proposition bounds the families whose moves the named decoder reads. DR-049 defines canonical codes of the v1 game (`v1Codes`): their decoder reads every move whose tables have the declared size, and the v1 proposition is stated at them. The generic proposition still takes the codes.
- **What it yields.** Where the hypotheses hold, the proposition is exactly its three conclusions (Lean, `compressed_transfer_iff`). The bound is on the event of the earlier bounds, acceptance with valid certificates for a claim with no valid run (Lean, `DirectCloseCompressedSound.certified`).
- **Sanity.** It holds at `ε = 1` at a profile that prints an accepted family, and every accepted family is printed within some profile at codes that tell its nodes apart (Lean, `compressed_transfer_one`, `compressed_transfer_one_of_family`). One family of the class whose mean probability of the event is above `ε n` refutes it (Lean, `compressed_transfer_false_of_family`). A tree that wins at one seed moves the mean by `2^-256`.

The proposition transfers nothing by its statement. The bound of section 3 is evidence for it and not a premise. It covers three uses of Poseidon2 where the proved bound has an ideal permutation or an extractor's outcome: the certificates that the refresh circuits verify by rows, the opened paths that the closing lane hashes by rows, and the fixed sponges of the instance, whose collisions the proved bound returns as an outcome. It is plain soundness and asserts no extractor, so the objection against the earlier proposition does not apply to it: an honest prover of a valid run does not cause its event.

### 5. From the table game to the final output

The proposition of section 4 is about a game whose messages are the two tables. The final output of the scheme is a proof with commitments in place of the tables and no interaction. Reaching it takes three more assumptions, and no theorem composes any of them with section 4 yet.

- **The opening argument.** The tables are replaced by commitments with an opening argument. Its obligation is `opening_assumption` of DR-047. The protocol of the direct close is not in the shape that proposition asks (Lean, `DirectCloseCoin.committedFirst_not_inShape`).
- **The step to a proof with no interaction.** The game with drawn positions is interactive. The compiled form over a sponge is a separate statement, and nothing here derives it for the deployed lane.
- **Collision resistance of the fixed sponges.** The state hash and the pending, accumulator and export digests are on the fixed Poseidon2 sponge. `OpenSecurity.two_slot_ideal_sponge_collision` states it for a bounded machine over a sampled seed.

## What stays open

- **The transfer itself.** No theorem proves `two_slot_direct_close_compressed_transfer` at an `ε` below 1 with a profile that prints an honest family. At `ε = 1` it holds where the class holds an honest family, and it is false at a profile with no control.
- **An honest family of the deployed step circuits.** No theorem shows that some profile prints a family that the deployed table game accepts with probability 1. The honest provers that are built are for the ideal step circuits, and the machine that would run one is not built.
- **Canonical codes.** The codes of the proposition are parameters. Codes that one machine computes are not defined for the v1 game.
- **The composition to the final output.** Section 5.
- **The collision term has no number.** It is a collision of the instance's fixed Poseidon2 sponge, which a prover can hold with no query. It is not a quantity of the ideal model, and the knowledge form leaves no such term.
- **Commitments are idealised.** The game's messages are the tables. The step to committed tables is the assumption of DR-047.
- **Machine-bounded adversaries are not joined.** The proved bound is for query-bounded provers at one instance. The assumption is for machine-bounded provers over a sampled seed. No theorem relates the two classes.
- **Completeness over the sampled permutation.** The honest prover of section 3 is one prover for each permutation, with that permutation's hashes as data. One prover that computes the hashes by a counted number of queries and is accepted on every permutation is not built.
- **The converse at Poseidon2.** That a table of the ideal lane whose paths hash on Poseidon2 completes to a table of the deployed lane, by filling the hash rows' cells, is not proved.

## Deleted

The seeded proposition on the two Poseidon2 terms, `two_slot_direct_close_poseidon_terms_seeded` of DR-045 section 12, is deleted with everything that took it. Two reasons, either enough.

- **It was vacuous at v1.** Its class of provers was the families that one machine computes at a pair of injective codes of the game's views and moves. The moves of the game of the constructed setup have no injective code (Lean, `rAccSetup_no_move_code`, `v1Setup_no_move_code`). So at variant R's sizes the proposition quantified over no codes and held of no prover. The target that claimed its class held an accepted family was stated for every such pair of codes, and so for none.
- **With a class that is not empty it is expected false.** Section "Problem". Both terms are events of a fixed extractor that reads the prover's queries, and a prover of a fixed computable hash asks none. A regression theorem showed what the proposition forced on an accepted family: the fixed extractor succeeds on its lift, however few queries it asks. That theorem is deleted with its subject. No Lean theorem refutes the proposition.

Deleted declarations:

- `two_slot_direct_close_poseidon_terms_seeded`, `seededTerms`, `seededTerms_le_two`, `two_slot_direct_close_poseidon_terms_seeded.mono`, `poseidon_terms_seeded_two`, `poseidon_terms_seeded_of_all_but`, `DirectCloseCoin.seeded_no_run_of_terms`, `poseidon_terms_seeded_false_of_family`: the whole file `Proofs/IVC/Scheme/TwoSlotRDirectClosePoseidonTermsSeeded.lean`, with its export and paragraph in `Claims/Security/Open/Security.lean` and its import in `Proofs.lean`.
- `TwoAccumulator.direct_close_coin_seeded_prover_open` (`Claims/TwoAccumulator/DirectCloseCoinEvery.lean`).
- `RDirectCloseAccSeededFor`, `rDirectCloseAccSeeded_of`, `V1RDirectCloseAccSeeded`, `V1RDirectCloseAccSeededTen`, `V1RDirectCloseAccSeededNonVacuous` (`tests/V1R/TwoSlotRDirectCloseAccOpen.lean`), with the setup, the side gadgets and the honest prover that only they used. `seeded_premises`, `V1RDirectCloseAccSeededPremises` and `rTreeTags` in that file are facts about the tags and stay. `V1RDirectCloseAccSetupSeeded` and `V1RDirectCloseSetupSeeded` are facts about the constructed setups, name no proposition and stay.
- The regression theorem on what the proposition forced on an accepted family, and the two theorems that no pair of injective codes exists at the constructed setup and at the seeded family (`tests/V1R/TwoSlotRDirectCloseIdealLaneRegression.lean`). `rAccSetup_no_move_code` states the second fact with no pair.
- `Restorer.Computes`, `Restorer.exists_computes` and the pair of injective codes they were over (`Proofs/Compression/Game/RestorerMachine.lean`). `Restorer.Codes` and `Restorer.Prints` replace them. The class of `opening_assumption` (DR-047, section 7) moved to them as well.
- The paragraphs on the proposition in DR-045 section 12, DR-046 section 7 and DR-013 are marked as deleted, and those in `TRUST.md` and `Claims/README.md` are rewritten.

## References

- ePrint 2023/1646, sections 1.1.2 and 2.3.
- ePrint 2024/728, Theorems 1 and 2.
- ePrint 2026/3552, Theorem 2 (informal).
