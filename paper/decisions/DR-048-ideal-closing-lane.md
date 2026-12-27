# DR-048: An ideal closing lane, and one wider assumption for the compressed final proof

Status: **Proposed**, 2026-12-27, pending the owner's acceptance and cryptographic review. Nothing here is implemented in Rust. The record concerns the final proof of the two-slot scheme, variant R of DR-041 with the direct close of DR-044 and DR-045, which is outside deployed v1 (DR-027 governs v1).

The record marks where each claim comes from. "Lean" means the named declaration in `formal/` proves it. "Literature" means the cited paper states it and Lean does not. "Argued" means this record derives it and nothing checks it.

## Summary

Past the first refresh, the compressed final proof opens paths of each hash accumulator's tree, and the closing lane hashes those paths on Poseidon2 by rows. A hash that rows compute cannot be replaced by a random permutation, so the bound of DR-045 for every prover was in two experiments that no theorem joined. The proposition that was assumed to join them is expected false.

This record adds an ideal closing lane with no hash of a tree, whose final verifier checks the opened paths' hashes on the permutation in the clear. For it, one setup, one game and one prover are in one experiment over a uniform permutation. It then states one wider assumption that carries the ideal step circuits and the ideal lane to the deployed compressed final proof.

| | |
|---|---|
| The ideal lane | `CloseMode.ideal`: the closing lane with the positions' digits and no hash row (Lean, `closeLaneFC`) |
| Its setup | `accSetupIdeal`: the setup of `accSetup` at that lane. Its register names no permutation (Lean, `accSetupIdeal_shape`) |
| Its final verifier | The game's acceptance and `PathsHashOn σ`: every opened path hashes from its leaf to the root on `σ` (Lean, `IdealLaneCertified`) |
| Soundness | Every state-restoration prover, over a uniform permutation, at v1's sizes: `n / 2^119` plus a term below `2^-54` plus a collision term with no number (Lean, `V1RDirectCloseIdealLane`) |
| Completeness | On every permutation the same game accepts an honest prover with probability 1 (Lean, `accSetupIdeal_complete`, `V1RDirectCloseIdealLaneHonest`) |
| The deployed lane | At Poseidon2 the deployed register gives the ideal lane's conclusions and the clear check (Lean, `accSetup_gives_ideal`) |
| The assumption | `two_slot_direct_close_compressed_transfer`: soundness of the deployed step circuits with the compressed final proof, for bounded machines over a sampled seed (assumed) |
| Expected false | `two_slot_direct_close_poseidon_terms_seeded`, kept with a warning and listed for deletion |

## Problem

- **A hash checked by rows cannot be idealised.** The deployed closing lane has rows that compute Poseidon2 on each opened path. A table satisfies those rows only for Poseidon2. So the register of `accSetup` binds the opened paths on Poseidon2 alone, and no setup with an accumulator binds on every permutation (Lean, `DirectCloseCoin.degenerate_of_binds_every` shows what binding on every permutation would force).
- **The bound was in two experiments.** DR-045 section 12 bounds the game's half on the fixed Poseidon2 and the extraction half over a uniform permutation, for the same lifted prover. Two terms on the fixed Poseidon2 were left: the probability that a fixed extractor fails on an anchored transcript, and the probability that it returns a collision of a fixed sponge.
- **The assumption on those terms is expected false.** `two_slot_direct_close_poseidon_terms_seeded` bounds the two terms for bounded machines over a sampled seed. Both terms are events of one fixed extractor that reads the prover's queries. On a fixed computable hash a prover computes every hash itself and asks no query. The extractor then reads nothing of the prover's hashes and finds no run, for an honest prover of a valid run as well. A review found the proposition expected false for this reason (argued; no Lean theorem refutes it).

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
- **Soundness for every prover, one experiment.** Take any state-restoration prover of the ideal game with at most `m` queries of the permutation and at most `n` restorations. Over a uniform permutation, the probability that the game accepts, the opened paths hash on the permutation, the certificates are valid on it, and the claim has no valid run of the application is at most `n · ε` plus the ideal verifier's error plus the probability that the extractor returns a collision of a fixed sponge (Lean, `DirectCloseCoin.composed_certified_ideal`, `ideal_prover_no_run`, `ideal_prover_no_run_atMost`).
- **At v1's sizes.** With 9 and 10 children, the ideal step circuits, `m + 2 · (n + 1) ≤ 2^64` and at most `2^49` exported certificates a kind: `n / 2^119`, plus `rCoinError`, which is below `2^-54`, plus the collision term (Lean, `V1RDirectCloseIdealLane`, `V1RDirectCloseIdealLaneTen`).
- **Completeness on every permutation.** For a claim that the clear final verifier accepts on a function `O`, the ideal game accepts at every challenge, on a transcript whose paths hash on `O` and that has the relaxed final predicate on `O` (Lean, `accSetupIdeal_complete`). At v1's sizes, for a run past its first refresh with one accumulator or both, on every permutation some prover with 72 restorations and no query is accepted with probability 1 with valid certificates (Lean, `V1RDirectCloseIdealLaneHonest`, `V1RDirectCloseIdealLaneHonestTen`). So the game is not degenerate at any permutation.
- **The deployed lane at the real hash.** A table that clears the deployed register has the ideal lane's conclusions and the clear check on Poseidon2 (Lean, `accSetup_gives_ideal`). So the deployed game is the ideal game with the clear check done by rows, at the real hash only.

### 4. The widened transfer assumption

`two_slot_direct_close_compressed_transfer` (Lean statement, `Proofs/IVC/Scheme/TwoSlotRDirectCloseIdealLaneTransfer.lean`, exported in `Claims/Security/Open/Security.lean`) is the sibling of `two_slot_direct_close_transfer` for the compressed final proof. It is assumed and not proved.

- **Experiment.** A uniform 32-byte seed keys the instance and is in every tag. A machine within a profile computes the prover's tree from the seed and a tape. Every tree has at most `n` restorations. The permutation is the fixed Poseidon2.
- **Statement.** The mean over the seed and the tape of the probability that the game with drawn positions accepts a claim with no valid run of the application is at most `ε n`.
- **Hypotheses.** Seven: the seed is in the parameter words, in the certificates' tree tags and in the deciders' tags; each deployed step circuit is sound for its layout with certificates on Poseidon2 and its layout is ranged; the compiled steps are on the deployed circuits' systems; each decider opens at least 134 positions. They hold together at the deployed v1 instance (Lean, `V1RDirectCloseCompressedTransferPremises`).
- **What it yields.** Where the hypotheses hold, the proposition is exactly the deployed statement `DirectCloseCompressedSound` (Lean, `compressed_transfer_iff`, `V1RDirectCloseCompressedTransferGives`). That statement bounds the event of the earlier bounds, acceptance with valid certificates for a claim with no valid run (Lean, `DirectCloseCompressedSound.certified`).
- **Sanity.** It holds at `ε = 1` (Lean, `compressed_transfer_one`). One family of the class whose mean probability of the event is above `ε n` refutes it (Lean, `compressed_transfer_false_of_family`). A tree that wins at one seed moves the mean by `2^-256`.

The proposition transfers nothing by its statement. The bound of section 3 is evidence for it and not a premise. It covers three uses of Poseidon2 where the proved bound has an ideal permutation: the certificates that the refresh circuits verify by rows, the opened paths that the closing lane hashes by rows, and the fixed sponges of the instance. It is plain soundness and asserts no extractor, so the objection against the earlier proposition does not apply to it: an honest prover of a valid run does not cause its event.

## What stays open

- **The transfer itself.** `two_slot_direct_close_compressed_transfer` is unproved for every `ε` below 1.
- **The collision term has no number.** The instance's own sponge is the fixed Poseidon2 sponge. The bound over a uniform permutation leaves the probability that the extractor returns a collision of it (`CoinCollisionExtracted`), which a prover can cause with no query.
- **Commitments are idealised.** The game's messages are the tables. The step to committed tables is the assumption of DR-047.
- **Machine-bounded adversaries are not joined.** The proved bound is for query-bounded provers at one instance. The assumption is for machine-bounded provers over a sampled seed. No theorem relates the two classes.
- **One honest prover for the uniform experiment.** The honest prover of section 3 is one prover for each permutation, with that permutation's hashes as data. A single prover that computes the hashes by queries is not built.
- **The converse at Poseidon2.** That a table of the ideal lane whose paths hash on Poseidon2 completes to a table of the deployed lane, by filling the hash rows' cells, is not proved.
- **The non-interactive form.** The assumption is stated for the interactive game with drawn positions.

## Listed for deletion

These depend on the proposition that is expected false. They are kept in this change and carry a warning.

- `two_slot_direct_close_poseidon_terms_seeded`, `seededTerms`, `seededTerms_le_two`, `two_slot_direct_close_poseidon_terms_seeded.mono`, `poseidon_terms_seeded_two`, `poseidon_terms_seeded_of_all_but`, `DirectCloseCoin.seeded_no_run_of_terms`, `poseidon_terms_seeded_false_of_family` (`Proofs/IVC/Scheme/TwoSlotRDirectClosePoseidonTermsSeeded.lean`), and its export in `Claims/Security/Open/Security.lean`.
- `TwoAccumulator.direct_close_coin_seeded_prover_open` (`Claims/TwoAccumulator/DirectCloseCoinEvery.lean`).
- `RDirectCloseAccSeededFor`, `rDirectCloseAccSeeded_of`, `V1RDirectCloseAccSeeded`, `V1RDirectCloseAccSeededTen`, `V1RDirectCloseAccSeededNonVacuous` (`tests/V1R/TwoSlotRDirectCloseAccOpen.lean`). `seeded_premises`, `V1RDirectCloseAccSeededPremises` and `rTreeTags` in that file are facts about the tags and stay.
- The paragraphs on the proposition in DR-045 section 12, DR-013, DR-046, `TRUST.md` and `Claims/README.md`.

## References

- ePrint 2023/1646, sections 1.1.2 and 2.3.
- ePrint 2024/728, Theorems 1 and 2.
- ePrint 2026/3552, Theorem 2 (informal).
