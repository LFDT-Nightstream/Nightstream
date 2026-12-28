# DR-050: The final verifier of the direct close and a conditional end-to-end bound

Status: **Proposed**, 2026-12-27, repaired 2026-12-28 (section "The first version was vacuous") and extended the same day after a second review (sections 4, 7 and 8) and repaired again after a third (section "The third review"), pending the owner's acceptance and cryptographic review. Nothing here is implemented in Rust. The record concerns the final proof of the two-slot scheme, variant R of DR-041 with the direct close of DR-044 and DR-045, which is outside deployed v1 (DR-027 governs v1).

The record marks where each claim comes from. "Lean" means the named declaration in `formal/` proves it. "Literature" means the cited paper states it and Lean does not. "Argued" means this record derives it and nothing checks it.

## Summary

Before this record the formalization had no statement about the final output. It had the table game of the direct close with its soundness assumption (DR-048), an assumption on the opening argument that the direct close could not take (DR-047, item (g)), and a compile theorem for Fiat–Shamir that no protocol of the scheme used.

This record defines the committed direct close with the argument's rounds as moves, defines the final verifier from it, and proves one conditional bound on the probability that the final verifier accepts a claim with no valid run. The bound takes four named propositions. None of them is proved in general. A bound below 1 is not the milestone: for a verifier that rejects everything all four are theorems and the bound is `72 · 2^−119` (section 8). The milestone is a proposition of Lean, `DirectCloseFinalMilestone`: one opening argument that is complete, a final verifier that accepts an honest proof, a machine within the attack profile that prints one, codes of the table game that read every prover within the verifier's bounds, an honest family in the class of each game, the four propositions with the lift asked at the map of the two trees, and the bound below 1 (section 8). For a verifier that accepts an honest proof, one instance has two of the four as theorems: the commitments are truncated tables and the argument checks them in the clear (section 7). Its bound and its milestone rest on the other two, H1 and H3, on three premises about honest machines that are not proved, and on numbers that are not named, so no instance with a bound below 1 is proved for a verifier that accepts an honest proof.

**What the truncated instance is worth.** In it the commitments are the tables, so the committed game is the table game with the tables sent, and the whole soundness error is H1: the full soundness of the interactive final proof at fixed Poseidon2, for a machine profile that is not named. The instance has no security content beyond H1 and the Fiat–Shamir heuristic H3. Its value is that the composition is consistent in form for one complete verifier: the statements fit together, with H2 and L discharged, for an argument that accepts honest proofs. Of the opening argument Lean proves completeness and `Reads` and nothing else. The honest proof string and the initial state `z0` of its statement come from existence statements; neither is written out as an explicit object. One is an assumption a cryptographer would accept as an assumption. One extends a published theorem and needs review. One is a heuristic. One is an unfinished proof, and it is the largest gap; its provable part is now a theorem and the rest is restated alone (`aligned_path_lift`, section 4).

| | |
|---|---|
| The protocol | `DirectCloseCoin.fine`: first commitment, the public coins and messages of the argument as moves, second commitment after the first coins, one opening argument at the end (Lean definition) |
| Its shape | Two checkpoints. It is in the shape `InShapeAt 1` and not in the published shape `InShape` (Lean, `DirectCloseCoin.fine_inShapeAt`, `DirectCloseCoin.fine_not_inShape`) |
| The same game | A strategy that makes the table game `DirectCloseCoin.game` accept, on clear parts within the size bound, makes the protocol with ideal openings accept (Lean, `DirectCloseCoin.fine_ideal_canEnsure`). One direction only: the protocol also checks the size bound, which the table game does not |
| Finite messages | Every message of the committed game is finite when the commitments are, so a proof codec exists (Lean, `DirectCloseCoin.fine_exists_codec`, `v1_final_codec_exists`) |
| The final verifier | `directCloseFinalVerify`: seed, statement, proof string to a verdict, by the compile step of `compiledVerify` on the committed game (Lean definition) |
| Completeness | If the table game can be made to accept on clear parts within the size bound and the opening argument is complete, some proof string is accepted (Lean, `direct_close_final_complete`, `v1_final_complete`). At v1, at the reference block, the final verifier accepts a proof string for the statement of a run of every length `1 ≤ n < q` (`n ≤ 4290` where the register hosts one accumulator), for every opening argument that is complete (Lean, `v1_final_verify_accepts_every`). Two such arguments are in Lean: the one that accepts everything (`v1_acceptAll_verify_accepts_every`) and the clear check on truncated tables (`v1_truncated_verify_accepts`) |
| The bound | `direct_close_final_composition`, and `v1_final_composition` at the v1 sizes (Lean, conditional on the four propositions) |
| Not built | The opening argument, both commitments, the commitment key, the proof codec and the codes of the committed game are parameters, and the final verifier is parametric in them. No final output exists and no size is measured. The one instance with a complete argument whose soundness reduces to H1 and H3 (section 7) sends the tables themselves and is not succinct. Its honest proof string is not an explicit object: it comes from an existence statement (`v1_truncated_verify_accepts`), and so does `z0` |

## Problem

The target is a final output that is one succinct lattice opening argument. Three steps separate the table game from it: the tables become commitments, the coins become hashes of the transcript, and the verdict becomes a function of a proof string. DR-047 stated the first step for a protocol with one commitment in the first message. The direct close commits its second table after the first coins, so that statement was vacuous for it (Lean, `DirectCloseCoin.committedFirst_assumption_vacuous`).

The brief for this work asked for the three conditions of the published theorem, `InShape`, `SegmentSound` and `RowSound`, to be proved for the real protocol from the existing theorems of the table game. That is not possible, for two reasons.

1. The protocol has two checkpoints. `InShape` is false for it (Lean, `DirectCloseCoin.fine_not_inShape`).
2. `SegmentSound` and `RowSound` are round-by-round statements about a relation on the first message. The relation the final theorem needs is "the claim has a valid run". The only soundness statement for that relation is the assumption of DR-048, which is computational and about whole runs of bounded machines. It gives no bad set per round. The round-by-round facts that Lean does have are about the relaxed predicate with the spot check, and they are used here as the stage errors (`DirectCloseCoin.fine_stageCostLe`).

So the composition goes through a path-form extraction and a lift, described next.

## Decision

### 1. The committed protocol

`TGame` (`Proofs/Compression/Commit/PublicGame.lean`) is a game whose prover messages are public and whose bad sets read hidden tables. `TGame.protocol` turns one into a `CommitProtocol`. The shared sum-check and the argument of the direct close are rewritten in that form and proved equal to the existing games (Lean, `sharedGame_eq_public`, `DirectCloseCoin.argument_eq_public`). This works because the claimed sum of the side claim is public: it is read from the shown accumulators and not from a table.

`DirectCloseCoin.fine sized commit₁ commit₂ argue` is the committed protocol. Its view is the public path and its end is one row for `argue`. The clear parts of its first message are bounded in the type: the step count is below the field's order (`Seen.Sized`), which is the bound the scheme already needs to read the count as a field element, and the shown value of the main table, which at v1 is the two depths of the accumulators, satisfies the predicate `sized`, which at v1 is the slot cap of the two-slot parameters (`v1Sized`). A strategy that makes the table game accept on clear parts within these bounds makes the protocol with ideal openings accept (Lean, `DirectCloseCoin.fine_ideal_canEnsure`), and an explained accepted path of the protocol carries the statement of its tables (Lean, `DirectCloseCoin.fine_explained_statement`). The protocol with ideal openings is not proved equal to the table game: it checks the size bound and the table game does not.

### 2. The two-checkpoint assumption

`two_checkpoint_opening_assumption` (`Proofs/Compression/Commit/TwoCheckpoint.lean`) is the assumption on the opening argument for a protocol with a second commitment after coins.

**It is not Theorem 10.45 of ePrint 2026/1983.** It is an extension that needs a cryptographer's review. It differs from the published theorem in two ways:

- The second table is committed after the first segment's coins. The published theorem has every commitment in the first message.
- The conclusion is about the accepted path: the strategy returns tables for both checkpoints that explain the path the verifier saw (`Committed.PathExplained`), or a solution, or it fails. The published theorem concludes a relation on the statement.

It keeps the published form otherwise: one named strategy `E`, the expected number of reruns at most `2 (n + 2) tree`, the failure share at most `(n + 1) (εopen + ∑ es) + δsetup`, and the kernel term `δ attack n` at every machine profile. In place of conditions (b) and (c) it asks that the ideal game after the first message costs at most `es` by stages (`Game.StageCostLe`). The stage errors are proved for the direct close (Lean, `DirectCloseCoin.fine_stageCostLe`, with `rounds + wVars + 10` stages).

It holds at trivial numbers (Lean, `two_checkpoint_opening_assumption_one`). Three lemmas show what refutes it. A family of the class whose accepted and unexplained share is above the bound refutes it at any protocol (`two_checkpoint_opening_assumption_false_of_unexplained`). For the strategy that returns nothing it is the soundness of the committed game outright (`checkpoint_extraction_pair.silent_accepted`, `two_checkpoint_opening_assumption_silent_false`). For a toy protocol with one path and an opening argument that accepts everything it is false at small errors (`accepting_not_two_checkpoint_assumption`); that lemma is about the toy and not about the direct close. On the direct close itself, see section 6.

### 3. The final verifier

`Committed.finalVerify` is `compiledVerify` on the real committed game, followed by a comparison of the statement read from the view. `directCloseFinalVerify` is its instance at `DirectCloseCoin.fine`. The permutation is a parameter `σ`; at v1 it is `fieldPermutation`.

### 4. The four propositions

| | Proposition | What it says | Kind |
|---|---|---|---|
| H1 | `DirectCloseCompressedSound`; at v1 `V1RDirectCloseCompressedTransfer` | A bounded machine's prover of the table game at fixed Poseidon2 gets a claim with no valid run accepted with probability at most `ε m` (DR-048). It is the full soundness of the interactive final proof, and no machine profile is named at which it is claimed. In the truncated instance it is the whole soundness error (section 7) | Assumption a cryptographer would accept as an assumption |
| H2 | `two_checkpoint_opening_assumption` | Section 2 | Extension of a published theorem, needs review |
| H3 | `fiat_shamir_fixed` | For every admitted machine against the final verifier at the fixed permutation there is a family of provers of the interactive committed game, printed within a second profile, that of the committed game's provers, and with at most `n` restorations, with `Pr[final verifier accepts a bad statement] ≤ slack · Pr[committed game accepts a bad view] + fserr`. It also asks `1 ≤ slack` and `0 ≤ fserr` | Heuristic at a fixed permutation. Assumption, and stronger than the proved case |
| L | `explained_path_lift` | For every family of provers of the committed game there is a family of provers of the table game, printed within the profile of H1 and with at most `m` restorations, with `Pr[accepted, explained by the strategy's tables, bad] ≤ Pr[table game accepts, bad] + lifterr`. It also asks `0 ≤ lifterr` and that the class of the committed game's provers holds a family | Unfinished proof |

The sanity lemmas, with what each one covers.

- H2: section 2. The refutation on a real object is conditional (section 6).
- H3 holds at `slack = 1`, `fserr = 1` (`fiat_shamir_fixed_one`). It is false at `slack < 1` or `fserr < 0` (`fiat_shamir_fixed_false_of_slack`, `fiat_shamir_fixed_false_of_neg`), when the class of the committed game's provers is empty and a machine is admitted (`fiat_shamir_fixed_false_of_no_control`, `fiat_shamir_fixed_false_of_unread`), and for an admitted machine that beats every family (`fiat_shamir_fixed_false_of_adversary`). It does not give the bound alone: for the toy protocol whose opening argument accepts everything it holds at `slack = 1`, `fserr = 0` while an admitted machine forges with probability 1 (`fiat_shamir_fixed_alone`).
- L holds at `lifterr = 1` given a family in each class (`explained_path_lift_one`). It is false at `lifterr < 0` (`explained_path_lift_false_of_neg`), for codes of the committed game that read no move (`explained_path_lift_false_of_unread`), for a family that no family of the table class matches (`explained_path_lift_false_of_family`), and for a table profile with no control (`explained_path_lift_false_of_no_control`). For the strategy that returns nothing it holds at `lifterr = 0` (`explained_path_lift_silent`); H2 for that strategy is then the committed game's soundness outright, so the pair gives nothing for free.
- H1: DR-048 and DR-049 (`compressed_transfer_false_of_family`, `compressed_transfer_false_of_no_control`, `compressed_transfer_false_of_neg`).

Not every one of these is a refutation on the direct close with a real opening argument. The one real argument in Lean is the clear check on truncated tables (section 7), for which H2 and L are theorems.

**H3 and the two cases.** For a uniform permutation the Fiat–Shamir step is a theorem: `Committed.final_uniform_le_sim` bounds the final verifier's acceptance by a simulated prover of the interactive game, from `compiled_le_sim`. That theorem is not composed into the bound, because its simulator is a Lean function and no machine class prints it, and because the closing lane's rows are Poseidon2's (DR-048). For the fixed Poseidon2 permutation the step is a heuristic and has no proof. `fiat_shamir_fixed` is that heuristic as a proposition. It also asserts that the family is printed within that second profile, which the uniform theorem does not give. The two cases are kept apart: the bound below takes the fixed case only.

**L is not an assumption.** It is a step of the proof that is missing. The strategy of H2 finds the tables by rewinding, after it has seen coins. A prover of the table game must send the first table before the first coin. So the lifted prover must produce a first table before the first coin, and it must be the table the strategy would later find, often enough. Lean's statement does not say how: the lifted family is any family of the table class, so it may run the committed prover ahead on coins of its own, or guess. The known way to get the table with a small loss is straight-line (online) extraction. The published theorem does not give it. The nearest statement in the literature is ePrint 2025/902, Theorem 7.1, with a tail term (Literature). The machine classes of H1 and H2 do not line up without it: H2 is about provers of the committed game at codes of that game, H1 about provers of the table game at the canonical codes of DR-049. L is the bridge and it is flagged as unfinished.

**L, split into a theorem and its open part.** L held two things. The first is a fact of the two game trees and is now a theorem for every commitments and every opening argument: `DirectCloseCoin.fineEmb` maps the tree of the committed game into the tree of the table game along a choice of tables, and tables that explain an accepted path send it to an accepting path of the table game, on those tables and the same coins, with the transcript of the tables (Lean, `DirectCloseCoin.fine_explained_aligned`, from `TGame.emb_explained`). The second is the order of extraction. `aligned_path_lift` (`Proofs/Compression/Commit/AlignedLift.lean`) is L with the event of the first fact in place of the explanation, so it names no explanation and no relaxed opening, and `explained_path_lift_of_aligned` gives L from it and the theorem. What `aligned_path_lift` leaves open is only that the strategy names its tables after the coins while a prover of the table game sends its first table before them. Its maps are a parameter: at the maps that keep nothing it holds at error 0 for every strategy (`aligned_path_lift_cut`), so it has content only at the maps of the protocol. `direct_close_aligned_lift` is `aligned_path_lift` with the maps fixed to `DirectCloseCoin.fineEmb`, it gives L (`explained_path_lift_of_direct_close_aligned`), and it is the form the milestone asks. Its sanity lemmas: it holds at error 1 given a family in each class (`aligned_path_lift_one`), and it is false at a negative error, for codes that read no move, and for a family that no family of the table class matches (`aligned_path_lift_false_of_neg`, `aligned_path_lift_false_of_unread`, `aligned_path_lift_false_of_family`). For a strategy whose tables are read off the messages nothing is open and it holds at error 0 (`aligned_path_lift_reader`, `explained_path_lift_reader`): the committed prover, memoised and mapped along the tree map, is a prover of the table game, printed by the same machine with the same number of restorations (`Restorer.Prints.along`, `Restorer.AtMost.along`, `Emb.prob_replay_le`). That holds at the codes of the committed game that are the table game's read through the map (`Restorer.Codes.pull`), not at free codes. Those codes read a move only at a position the map keeps (`Emb.Live`), which excludes a position at a draw inside the opening argument and every position below a message whose clear part is not that of its table. So the class at those codes is smaller than the class of all provers, for the clear check too: a prover that names the path stopped after a first message with no clear part is in no profile's class (`truncated_class_excludes`). An earlier version of this record said that nothing is excluded for the clear check; that was false. What is proved in its place, for the truncated tables: every path the committed verifier accepts is at a kept position, with each draw on it (`truncated_accepted_kept`), so for every family of provers some family that restores and names kept positions alone, with no more restorations, is accepted with a view in any set at least as often (`truncated_confined_share`, from `Restorer.exists_within`). That is a statement about provers and not about machines: the family found replaces a restoration at a position that is not kept by its best coins, it depends on the permutation, and no profile is shown to print it at those codes.

**Collision resistance of the fixed sponges** is not a separate premise on this route. H1 is stated at fixed Poseidon2 and already covers a prover that wins by a collision. The knowledge route over the ideal closing lane, where a collision is an explicit output, is not composed here.

### 5. The bound

`direct_close_final_composition` (Lean). For every machine `Adv` admitted by the profile `attack`:

```
Pr[ FinalBreak ] ≤ slack · ( (n + 1) · (εopen + ∑ es) + δsetup + δ attackC n + ε m + lifterr ) + fserr
```

with `es` the list of `rounds + wVars + 10` copies of the setup's stage error `ε₀`. The right side is `finalBound`.

- The probability is `evidenceChance 32 Adv`: over a uniform seed of 32 bytes and the machine's tape.
- `FinalBreak seed output`: the output is the bytes of a proof string, and for some statement the final verifier at that seed accepts the string, and the statement has no valid run (`NoValidRun`: no list of application witnesses of length exactly `steps − restCount` is a valid run from `z0` to `zn`).
- `δ attackC n` is the kernel term of H2 at the profile of the committed game's provers.
- `n` bounds the restorations of the committed game's provers (`Restorer.AtMost`: how many times a prover rewinds the verifier to an earlier position) and `m` those of the table game's provers. Neither bounds a prover's queries to the permutation, and neither is the step count of the statement. `tree` is the size of the tree in H2.

The proof is four inequalities: H3, then a split of accepted paths into those the strategy explains and the rest, H2 on the rest (`checkpoint_extraction_pair.unexplained` and the kernel term), L and H1 on the explained ones.

At the v1 sizes (`v1Setup`, `tests/V1R/TwoSlotRFinalComposition.lean`), `v1_final_composition` has `es = List.replicate 72 (1 / 2 ^ 119)`, so `∑ es = 72 / 2^119`. Every other number is a symbol. It takes `120278 + B.rows.length ≤ 2 ^ 26`.

The four propositions hold together at the v1 sizes at errors 1, given one printed family for each game (Lean, `v1_final_composition_trivial`). That lemma takes the codec and the codes as parameters, so alone it does not show the parameter list is inhabited. `v1_final_parameters_inhabited` does: it gives one concrete choice of every parameter at which all premises hold and a machine is admitted. The choice is degenerate on purpose: unit commitments, the opening argument that accepts everything, the strategy that returns nothing, `slack = 1` and every error 1, and the admitted machine breaks the verifier with probability 1. So the premises are jointly satisfiable at errors 1, by an object that is not secure. They are also jointly satisfiable at a bound below 1 by a verifier that accepts nothing (section 8). For a verifier that accepts an honest proof, section 7 is the state.

### 6. The opening argument that accepts everything, on the direct close

`DirectCloseCoin.acceptAll` is the opening argument that accepts every row. It is complete (Lean, `DirectCloseCoin.fine_acceptAll_argueComplete`), so completeness says nothing about soundness. With it the committed game can be made to accept a claim with no valid run (`direct_close_acceptAll_forgeable`), an admitted machine breaks the final verifier with probability 1 (`direct_close_acceptAll_forged`, `v1_final_break_occurs`), and therefore any numbers at which the four propositions hold for it give a bound of at least 1 (`direct_close_acceptAll_bound`, `v1_acceptAll_bound`).

This does not say which of the four fails for it. The direct refutation of H2 is conditional: `direct_close_opening_false_of_failed` refutes H2 on the direct close given a printed family whose accepted paths fail the ideal check with share above the bound (`FailedAccepted`). Building that family needs a concrete path of the v1 argument that fails a check of the ideal game, which is register algebra not done here.

### 7. Commitments in the clear

`DirectCloseCoin.clearArgue` is the opening argument for commitments that are the tables themselves: it accepts a row exactly when the tables it is given open to it (Lean, `clearArgue_accepts_iff`, `clearArgue_rejects_absent`). It is complete, and the final verifier is complete with it (`fine_clear_argueComplete`, `fine_clear_final_complete`). So one real argument has completeness and a rejection lemma.

With the untruncated tables as commitments the instance has no proof codec at v1: the first table holds a step count in `ℕ` and the second a function on `ℕ` (Lean, `v1_clear_no_codec`). That is an artefact of that choice of commitment and not a fact about the protocol. The final verifier accepts a step count only below `q` and depths only within `v1Sized`, and the last test of the argument reads the first `2^29` cells of the main table. The instance below commits to exactly what is read.

**Truncated tables.** `DirectCloseCoin.Truncation` (`Proofs/IVC/Scheme/TwoSlotRFinalTruncated.lean`) is a pair of types of truncated tables with a cut of each table and a lift back, such that the lift of a cut agrees with the table on the clear parts and on the first `2^wVars` cells. The commitment of a table is its cut and the opening argument is the clear check on the lifts. No existing definition is changed. At v1 (`v1Truncation`, `tests/V1R/TwoSlotRFinalWitness.lean`) a truncated first table has a step count below `q` and a truncated main table has depths within `v1Sized` and `2^29` cells; both types are finite. The family form is `Proofs/IVC/Scheme/TwoSlotRFinalWitness.lean`.

What Lean proves for this instance:

- **A codec exists at v1** (`v1_truncated_codec_exists`).
- **The opening argument is complete** (`Truncation.fine_argueComplete`, `truncated_argueComplete`, `v1_truncated_complete`), and **the final verifier accepts a proof string** for the statement of a run of every length `1 ≤ n < q` at the reference block (`v1_truncated_verify_accepts`).
- **H2 is a theorem at `εopen = 0`, `δsetup = 0` and kernel term 0**, with no slack in the openings (`Relaxation.exact`), for the strategy that returns the tables read off the commitments (`PathExtractor.reader`), at any codes and any `tree` (`two_checkpoint_opening_of_reads`, `truncated_opening`, `v1_truncated_opening`). The strategy reruns nothing.
- **L is a theorem at `lifterr = 0`** for that strategy, at the codes `truncatedCodes` (the table game's codes read through the tree map), with one profile and one number of restorations for both games, where the committed class holds a family (`truncated_lift`, `v1_truncated_lift`).
- **The reduced bound** (`truncated_final_composition`, `v1_truncated_final_composition`): from H1 at the profile of the committed game's provers and H3 at the codes `truncatedCodes` and the same profile, for every machine that `attack` admits,

```
Pr[ FinalBreak ] ≤ slack · ( (n + 1) · 72 · 2^−119 + ε n ) + fserr
```

  at the v1 sizes. The family the lift needs in the committed class is the one H3 gives for the admitted machine.
- **The lift at the map of the trees** (`truncated_aligned_lift`), which is the form the milestone asks.
- **The canonical codes of the table game are faithful at v1** (`v1Codes_faithful`): with the relabelling that cuts each main table at `2^29`, they read every move at a position within the verifier's bounds, and two lists of events at such positions with one view are equal.
- **The milestone** (`truncated_milestone`, `v1_truncated_milestone`): `DirectCloseFinalMilestone` for this instance from H1, H3, a machine within `attack` that prints an accepted honest proof at every seed (`printer`), an honest family in the table class (`DirectCloseCompressedHonest`), an honest family in the committed class at `truncatedCodes` (`DirectCloseCommittedHonest`), and the inequality `finalBound … < 1` at the numbers. The three premises about honest machines are hypotheses at the profiles of the statement. Some profile admits a machine that prints an honest proof (`v1_truncated_honest_printer_exists`): a table of one proof string for each of the `2^256` seeds, with no bound on its size.
- **A converse in one form** (`truncated_final_break_of_ensure`, `truncated_final_breaker_of_ensure`): a prover of the table game that can ensure, against every coin, an accepted transcript with no valid run and clear parts within the bounds gives a proof string that the final verifier accepts for a statement with no valid run. For a table prover that wins with probability below 1 no converse is proved: at a fixed permutation the coins of a proof string are functions of the string.

How the two steps that were missing are proved.

- **H2.** The missing step was a bound on accepted paths whose tables fail the ideal check. It is not obtained by relabelling the committed game into the ideal game along a map of messages: the map from a clear message to a table is not injective, and a message whose clear part disagrees with its table has no image. It is obtained on the committed game's own tree. `CommitProtocol.checked` is the committed game with the tables' bad sets put back at the draws, along the tables read off the messages (`CommitProtocol.Reads`), and `restore_avoids` applies to it. The stage errors bound its bad sets (`checked_densityLe`), and a path that avoids them and is accepted is explained (`audit_result`). `Truncation.fine_reads` proves `Reads` for the truncated instance.
- **L.** The translation of provers across the two trees is `Restorer.along` on the memoised prover, along the tree map `Emb`. The printing survives with no overhead because the codes of the committed game are defined through the map (`Restorer.Codes.pull`, `Restorer.Prints.along`). So the statement holds at those codes and not at free ones, and H3 is taken at them.
- **The last test and the truncation.** At an arbitrary end of the public argument the last test reads the main table's extension at a point of any length, so it does not read only the first `2^wVars` cells. At an end that the public argument can reach the point has `wVars` coordinates and it does (`publicArgument_ends`, `argumentTest_congr`). `Truncation` is therefore stated by cells and not by the test.

What this instance is not, and what it does not settle.

- **It is not succinct.** A commitment is a table of `2^29` field elements. It is no candidate for the final output. It does not show that the four propositions and completeness are consistent on a real object: H1 and H3 are unproved for it, so their joint truth with completeness is not shown. It shows that the composition is consistent in form for one complete verifier, with H2 and L discharged, and it fixes what H1 and H3 must say. Its whole soundness error is H1, and it has no security content beyond H1 and the heuristic H3. Of the opening argument only completeness and `Reads` are proved.
- **H1 and H3 are not proved.** H3 is taken at the codes `truncatedCodes`, which are defined with a classical choice of a preimage of each move; nothing is claimed about a machine computing them.
- **No number is named.** `slack`, `fserr`, `ε`, `n` and the profiles are symbols, so the inequality `< 1` of the milestone is a hypothesis.
- **Fixed permutation and hardwired breaks.** At a fixed permutation every fixed family of provers is printed within some profile. If a break of the table game or of the final verifier exists as a fixed family, H1 and H3 are false at every profile large enough to print it. So H1 and H3 can hold only at profiles too small to hardwire a break, and no profile is named in this record or in Lean.
- **The milestone's premise `DirectCloseCompressedHonest`**, an honest family within the table profile, is a hypothesis of `v1_truncated_milestone` at that same profile. Some profile holds one at the canonical codes (`v1RDirectCloseCompressedHonest`, DR-049), with no bound on its size.
- **The milestone's premises `printer` and `DirectCloseCommittedHonest`** are hypotheses too. No prover that computes an honest proof is built as a machine, and no machine is shown to print an accepted family of the committed game at `truncatedCodes`. Every accepted path is at a position those codes keep (`truncated_accepted_kept`), which is necessary for such a family and not sufficient.
- **The honest proof string and `z0` are not explicit objects.** They come from existence statements (`v1_truncated_verify_accepts`).

### 8. What the milestone is

A verifier that rejects everything is sound, and that is true and harmless. What was wrong in this record is that it treated "a bound below 1" as the thing to reach.

- **All four propositions at a bound below 1, for a verifier that accepts nothing.** Where every end of the committed game rejects (`Rejecting`), H2 and H3 hold at errors 0 (`Rejecting.opening_zero`, `Rejecting.fs_zero`). With the argument that rejects everything (`rejectAll`) and codes of the table game that read one move (`Restorer.Codes.onlyName`), all four hold and the bound is the stage term alone (`direct_close_rejectAll_statements`, `direct_close_rejectAll_statements_closed`); at v1 it is `72 · 2^−119` for every machine (`v1_rejectAll_bound`).
- **Free `sized` and codes of the table game.** `sized` and the codes of the table game are parameters of `direct_close_final_composition`. With `sized := fun _ => False` the committed game rejects everything and the final verifier returns false on every input (`direct_close_rejecting_of_sized`, `direct_close_final_verify_false_of_sized`). With codes that read one move H1 holds at 0 (`direct_close_table_zero_of_onlyName`). With any codes cut down to read no final move at a path to an accepted transcript with no valid run, H1 holds at 0 as well, and every family that names no such path stays in the class (`direct_close_table_zero_of_cleanCodes`, `prints_cleanCodes`).
- **A profile with no control.** `attack` is a parameter. At a profile with no control no machine is admitted and H3 holds at `slack = 1`, `fserr = 0` with no content (`fiat_shamir_fixed_of_no_control`).
- **The milestone as a proposition.** `DirectCloseFinalMilestone` (`Proofs/IVC/Scheme/TwoSlotRFinalMilestone.lean`) asks, for one opening argument with fixed commitments, `sized` and codes, the following ten things, in this order.
  1. The argument is complete at every seed.
  2. At every seed the final verifier accepts some proof string for a statement that has a valid run.
  3. One machine that `attack` admits prints, at every 32-byte seed and on every tape, a proof string that the final verifier accepts for a statement with a valid run (`FinalHonest`).
  4. The codes of the table game read every prover within the bounds of the final verifier (`Restorer.Codes.Faithful` at `FinalWithin`): up to one relabelling of positions they read every move at a position whose first table has a step count below `q` and whose main table has a shown value within `sized`, and two lists of events at such positions with one view are equal.
  5. The table class holds an honest family (`DirectCloseCompressedHonest`).
  6. The committed class holds a family, with at most `n` restorations, that the committed verifier accepts with probability 1 with a view whose statement has a valid run (`DirectCloseCommittedHonest`).
  7. H1.
  8. H2.
  9. H3.
  10. L at the map of the two trees (`direct_close_aligned_lift`), and `finalBound … < 1`.

  It gives the bound (`DirectCloseFinalMilestone.sound`).
- **The tie that was chosen.** `sized` and the codes of both games stay parameters of the generic theorem, because the truncated instance and a later succinct one need them free. The degenerate choices are excluded by the premises 1 to 6. A rejecting protocol is no milestone (`not_milestone_of_rejecting`, `not_milestone_rejectAll`), nor is `sized := fun _ => False` (`not_milestone_of_sized`), nor is a profile `attack` with no control (`not_milestone_of_no_control`). Codes that read one move have no honest family (`not_honest_of_onlyName`, `not_milestone_of_onlyName`); that lemma covers only those codes. Codes cut down to read no final move at a bad accepted path are excluded by premise 4 where a path within the bounds is walked to such a transcript (`not_faithful_cleanCodes`, `not_milestone_of_cleanCodes`); where no such path is walked the cut codes are the codes they were cut from (`cleanCodes_eq`) and H1 at them is a fact of the game. The lift is asked at `fineEmb` and not at free maps, because at the maps that keep nothing its open part is free (`aligned_path_lift_cut`).

## What Lean proves

All theorems are audited in `tests/Meta/FinalCompositionAxioms.lean`, `tests/Meta/FinalWitnessAxioms.lean`, `tests/Meta/FinalMilestoneAxioms.lean`, `tests/V1R/TwoSlotRFinalComposition.lean`, `tests/V1R/TwoSlotRFinalNonVacuity.lean` and `tests/V1R/TwoSlotRFinalWitness.lean`, on the three standard axioms.

| Declaration | What it says |
|---|---|
| `Committed.inShape_iff`, `Committed.InShapeAt.mono` | The published shape is the shape with no checkpoint after the first message |
| `checkpoint_extraction_pair.unexplained`, `checkpoint_extraction_pair.accepted` | What H2 gives: the share of accepted and unexplained paths, and of accepted paths, for a bounded prover |
| `TGame.protocol_ideal`, `TGame.protocol_checkpoints`, `TGame.protocol_argueComplete` | A public game over hidden tables as a committed protocol |
| `sharedGame_eq_public`, `DirectCloseCoin.argument_eq_public`, `DirectCloseCoin.fine_ideal_canEnsure` | The public form of the argument is the argument, and an accepting strategy of the table game within the size bound is one of the fine protocol with ideal openings |
| `Game.Codable.exists_codec`, `Game.not_codec_of_infinite`, `Committed.exists_codec`, `DirectCloseCoin.fine_exists_codec`, `v1_final_codec_exists` | A game with finite messages and draws of field powers has a codec, a game with an infinite first message has none, and the committed direct close has one |
| `DirectCloseCoin.fine_inShapeAt`, `DirectCloseCoin.fine_not_inShape` | Two checkpoints, and not the published shape |
| `DirectCloseCoin.fine_stageCostLe`, `DirectCloseCoin.fine_explained_statement` | The stage errors, and the statement of an explained path is the statement of its tables |
| `Committed.final_complete`, `DirectCloseCoin.fine_final_complete`, `direct_close_final_complete`, `v1_final_complete` | Completeness of the final verifier given a complete opening argument |
| `Committed.final_uniform_le_sim` | The Fiat–Shamir step over a uniform permutation |
| `final_composition`, `direct_close_final_composition`, `v1_final_composition` | The conditional bound |
| `direct_close_final_composition_trivial`, `v1_final_composition_trivial` | The premises hold together at errors 1, for given codecs and codes |
| `v1_final_parameters_inhabited`, `v1_acceptAll_verify_accepts_every`, `v1_final_break_occurs` | The parameter list has a concrete inhabitant at v1, the final verifier returns true on a proof string, and `FinalBreak` occurs. All three at the opening argument that accepts everything |
| `v1_final_verify_accepts_every` | At the reference block the final verifier accepts a proof string for the statement of a run of every length `1 ≤ n < q`, for every complete opening argument |
| `fiat_shamir_fixed_alone`, `direct_close_acceptAll_bound`, `v1_acceptAll_bound`, `direct_close_opening_false_of_failed` | Sections 4 and 6 |
| `clearArgue_accepts_iff`, `fine_clear_argueComplete`, `fine_clear_final_complete`, `v1_clear_no_codec` | Section 7, the untruncated tables |
| `Emb`, `Restorer.along`, `Restorer.AtMost.along`, `Emb.prob_replay_le`, `Restorer.Codes.pull`, `Restorer.Prints.along` | A map of game trees, the prover mapped along it, and its printing at the codes read through the map |
| `CommitProtocol.checked`, `checked_densityLe`, `audit_result`, `two_checkpoint_opening_of_reads` | H2 at errors 0 for a protocol whose tables are read off its messages |
| `TGame.emb_explained`, `DirectCloseCoin.fineEmb`, `DirectCloseCoin.fine_explained_aligned` | The structural part of L, for every commitments and opening argument |
| `aligned_path_lift`, `explained_path_lift_of_aligned`, `aligned_path_lift_one`, `aligned_path_lift_false_of_neg`, `aligned_path_lift_false_of_unread`, `aligned_path_lift_false_of_family`, `aligned_path_lift_reader`, `explained_path_lift_reader` | The open part of L, L from it, its sanity lemmas, and L at error 0 for tables read off the messages |
| `publicArgument_ends`, `argumentTest_congr`, `Truncation.fine_argueComplete`, `Truncation.fine_reads` | The last test reads the first `2^wVars` cells at a reachable end; the truncated instance is complete and its tables are read off its messages |
| `truncated_opening`, `truncated_lift`, `truncated_final_composition`, `truncated_milestone` | Section 7, for every truncation |
| `v1Truncation`, `v1_truncated_codec_exists`, `v1_truncated_complete`, `v1_truncated_verify_accepts`, `v1_truncated_opening`, `v1_truncated_lift`, `v1_truncated_final_composition`, `v1_truncated_milestone` | Section 7 at the v1 sizes |
| `Rejecting.opening_zero`, `Rejecting.fs_zero`, `direct_close_rejectAll_statements_closed`, `v1_rejectAll_bound`, `direct_close_final_verify_false_of_sized`, `direct_close_table_zero_of_onlyName` | Section 8: the four propositions at a bound below 1 for a verifier that accepts nothing |
| `DirectCloseFinalMilestone`, `DirectCloseFinalMilestone.sound`, `not_milestone_of_rejecting`, `not_milestone_rejectAll`, `not_milestone_of_sized`, `not_milestone_of_onlyName` | Section 8: the milestone and what it excludes |
| `fiat_shamir_fixed_of_no_control`, `not_milestone_of_no_control`, `FinalHonest`, `direct_close_honest_printer_exists`, `v1_truncated_honest_printer_exists` | H3 is free at a profile with no control, which is no milestone; some profile admits a machine that prints an honest proof |
| `Restorer.Codes.Faithful`, `Restorer.exists_prints_of_faithful`, `Restorer.Codes.clean_eq`, `Restorer.Codes.not_faithful_clean`, `direct_close_table_zero_of_cleanCodes`, `prints_cleanCodes`, `cleanCodes_eq`, `not_faithful_cleanCodes`, `not_milestone_of_cleanCodes`, `v1Codes_faithful` | Codes that read every prover within a bound, the cut codes that are not such codes, and the canonical codes at v1 |
| `aligned_path_lift_cut`, `direct_close_aligned_lift`, `explained_path_lift_of_direct_close_aligned`, `truncated_aligned_lift` | The open part of L is free at maps that keep nothing; L at the map of the trees |
| `truncated_class_excludes`, `truncated_class_names`, `TGame.emb_kept`, `Truncation.fine_accepted_kept`, `truncated_accepted_kept`, `Restorer.exists_within`, `Emb.exists_names_live`, `truncated_confined_share` | The committed class at `truncatedCodes` leaves provers out; every accepted path is kept; a family confined to kept positions is accepted at least as often |
| `DirectCloseCommittedHonest` | An accepted honest family in the committed class, a premise of the milestone |
| `direct_close_final_break_of_ensure`, `direct_close_final_breaker_of_ensure`, `truncated_final_break_of_ensure`, `truncated_final_breaker_of_ensure` | A break of the table game that can be ensured is a break of the final verifier |

## The first version was vacuous

The first version of this record, of 2026-12-27, claimed a conditional bound. An independent review proved in Lean that the bound was empty. The defects, and what was changed:

1. **No proof codec existed.** The first message of the committed game held the step count as a natural number, and the shown depths as slots of natural numbers. A codec is an injection of the messages into a finite type, so there was none. With no codec, `FinalBreak` was false for every output, the final verifier could not be instantiated, the bound held at 0 with no hypothesis, the lemma that the premises hold together was true from a false premise, and the premises of completeness contradicted each other. Now the step count is below the field's order in the type, the shown value satisfies a size predicate that is finite at v1, a codec is proved to exist, the verifier is proved to return true on an input, and `FinalBreak` is proved to occur. At the time of that repair the last two were shown only for the opening argument that accepts everything; section 7 now has acceptance for an argument that is also sound given H1 and H3.
2. **`fiat_shamir_fixed` at `slack = 0` was the conclusion of the theorem.** It now asks `1 ≤ slack` and `0 ≤ fserr`, and `fiat_shamir_fixed_alone` shows it does not bound the break alone.
3. **`explained_path_lift` held for free in two cases**: at any negative error when the codes of the committed game read no move, so that its class was empty, and at error 0 for the strategy that returns nothing. It now asks `0 ≤ lifterr` and a family in the committed class. The second case stays true and is recorded with the reason it gives nothing (section 4).
4. **The sanity refutations were about a toy protocol.** Section 6 states what is now proved on the direct close and what is not.
5. **Sentences of this record overstated.** "Jointly satisfiable" rested on the false premise of item 1. "At most `n` queries" described a bound on restorations. "The lift needs the first table without rewinding" described one route and not the Lean statement. "Each has both sanity lemmas" and "fails for a bad object" did not say the object was a toy. Each is corrected above.

## The third review

A third independent review, of 2026-12-28, found that the milestone proposition could be met with no content and that sentences of this record were false. Each probe of that review is now a lemma of the tree or no longer applies.

1. **The milestone did not ask that `attack` admit a machine.** At a profile with no control H3 holds outright (`fiat_shamir_fixed_of_no_control`). The milestone now asks a machine within `attack` that prints an accepted honest proof (`FinalHonest`), and such a profile is no milestone (`not_milestone_of_no_control`). At v1 the premise is a hypothesis: only a table of `2^256` proof strings is shown to print one (`v1_truncated_honest_printer_exists`).
2. **The completeness premises did not exclude cut codes of the table game.** Codes that read no final move at a bad accepted path make H1 hold at 0 and keep every honest family (`direct_close_table_zero_of_cleanCodes`, `prints_cleanCodes`). The milestone now asks codes that are faithful within the verifier's bounds. The canonical codes are (`v1Codes_faithful`); the cut codes are not where a path within the bounds is walked to a bad accepted transcript (`not_faithful_cleanCodes`). This record said that `not_milestone_of_onlyName` excludes degenerate codes; it covers the codes that read one move and no others.
3. **The committed class at `truncatedCodes` leaves provers out**, and nothing showed it holds an accepted prover. Section 4 has the correction and what is proved. The milestone now asks an accepted honest family in that class (`DirectCloseCommittedHonest`), which is a hypothesis at v1.
4. **`aligned_path_lift` is free at maps that keep nothing** (`aligned_path_lift_cut`). The milestone now asks it at `fineEmb`.
5. **No converse was stated.** Section 7 has the one that is proved and the one that is not.
6. **Sentences of this record overstated.** "Nothing is excluded" for the clear check was false. "Consistent on a real object" was not shown while H1 and H3 are unproved. "A sound and complete argument" named an argument whose soundness is H1 and H3. Each is corrected above, and the summary now says what the truncated instance is worth.

## Open items

None of the following is proved in Lean.

**(a) The lift, `explained_path_lift`. Unfinished proof, now reduced to `aligned_path_lift`.** The structural part is a theorem and the lift is proved for tables read off the messages (section 4). What is open is `aligned_path_lift` for a strategy that finds its tables by rewinding, which is the case of every succinct commitment. Three concerns about the statement itself, none resolved. First, it bounds the lifted prover by a worst-case count of restorations (`AtMost m`), while a rewinding extractor has an expected cost; a lift built on rewinding would not fit the statement without a truncation and its loss. Second, it has no kernel term, so `lifterr` has to absorb every case in which the prover breaks the binding of the first commitment; with a real commitment `lifterr` is then at least the chance of a binding break and is not a number the statement lets anyone compute. Third, this is the shape of statement that DR-047 deleted for having no kernel term (DR-047, item (b)). A reviewed version probably needs the kernel term and an expected-cost class. To discharge it: an online extractor for the first commitment, or a change of H1 to a table game whose prover sends the first table after the coins it depends on. The first changes the opening argument's theorem (ePrint 2025/902 has a tail term). The second changes the assumption of DR-048.

**(b) The two-checkpoint assumption. Unpublished, unchecked.** To discharge it: a written proof of the five hypotheses of DR-047, item (a), and of the path-form conclusion of DR-047, item (b), reviewed by a cryptographer; then the strategy as a Lean object (DR-047, item (h)).

**(c) Fiat–Shamir at fixed Poseidon2. Heuristic.** It cannot be proved for a fixed permutation. To reduce it: state the composition over a uniform permutation with the simulator of `Committed.final_uniform_le_sim` as a printed machine. That needs a closing lane whose rows do not compute the permutation (DR-048).

**(d) The table game's soundness. Assumed.** DR-048 and DR-049.

**(a′) No instance below error 1 for a verifier that accepts an honest proof.** Sections 7 and 8. A verifier that accepts nothing reaches `72 · 2^−119` with nothing assumed, which is why the bound alone is no milestone. The truncated instance accepts an honest proof and has H2 and L proved; its milestone is conditional on H1, H3, a machine within `attack` that prints an honest proof, an honest family in the table class, an honest family in the committed class at `truncatedCodes`, and numbers with `finalBound < 1`, none of which is established. No profile is named at which H1 or H3 could hold (section 7). Its whole soundness error is H1, so it has no security content beyond H1 and H3. No succinct instance exists.

**(a‴) The honest machines.** Three premises of the milestone are about machines and are hypotheses at v1. First, a machine within a stated profile that computes an accepted honest proof string; what is proved is a table of one string for each seed. Second, an honest family of the table game within a stated profile; DR-049 has one within some profile. Third, an accepted family of the committed game printed at `truncatedCodes` over the canonical codes within a stated profile and with a stated number of restorations: `DirectCloseCommittedHonest` at `v1Codes`. For the third, what is proved is that accepted paths are at kept positions. What is missing is a prover of the committed game that the verifier accepts with probability 1 in the sense of `acceptedShare`, the fact that the map of the trees sends distinct kept moves to distinct moves, and the fact that the canonical codes read the images of its moves.

**(a⁗) The converse for a prover that wins with probability below 1.** `truncated_final_breaker_of_ensure` needs a table prover that wins against every coin. A statement of the form `tableShare ≤ c · Pr[FinalBreak] + err` for a machine built from the table prover is not proved, and at a fixed permutation it is not expected without a heuristic: the coins of a proof string are functions of the string.

**(a″) Which proposition fails for the argument that accepts everything.** Section 6. The unconditional refutation of H2 on the direct close is not proved.

**(e) The parameters.** `commit₁`, `commit₂`, `argue`, the key, the codec of the proof string, the codes of the committed game, the relaxation `rel`, `Solves` and the strategy are free. The opening argument is the one declared exception to the rule against hypotheses on free objects. Until the others are definitions, H2, H3 and L are statements about whatever is supplied, and a supplied object can make them false (the sanity lemmas show how).

**(f) Completeness at an honest run.** `v1_final_complete` takes the table game accepting with probability 1, in the form of `rAccSetup_complete`, on clear parts within the size bound. It is instantiated at the reference block for runs of every length `1 ≤ n < q` and every complete opening argument (`v1_final_verify_accepts_every`), among them the clear check on truncated tables (`v1_truncated_verify_accepts`). No instance has a succinct opening argument.

**(g) No final output.** No succinct opening argument is built, the final verifier is parametric in the commitments and the argument, no size is measured, and nothing is implemented in Rust. The sizes of DR-045 are counts.

## Rejected options

- **Prove `SegmentSound` and `RowSound` for the fine protocol.** Not available: see Problem.
- **State the composition with the published `opening_assumption`.** Vacuous: the protocol is not in the published shape.
- **Put the lift inside the two-checkpoint assumption.** Rejected: it would hide an unfinished proof inside an assumption on the opening argument.
- **Compose the uniform-permutation theorem with H1.** Rejected: H1 is at fixed Poseidon2, so the two would be in different experiments.

## References

- ePrint 2026/1983, revision of 2026-11-23: Theorem 10.45, Theorem 10.17, Definition 10.16.
- ePrint 2025/902: Theorem 7.1.
- DR-044, DR-045, DR-047, DR-048, DR-049.
