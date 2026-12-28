# DR-050: The final verifier of the direct close and a conditional end-to-end bound

Status: **Proposed**, 2026-12-27, repaired 2026-12-28 (section "The first version was vacuous"), pending the owner's acceptance and cryptographic review. Nothing here is implemented in Rust. The record concerns the final proof of the two-slot scheme, variant R of DR-041 with the direct close of DR-044 and DR-045, which is outside deployed v1 (DR-027 governs v1).

The record marks where each claim comes from. "Lean" means the named declaration in `formal/` proves it. "Literature" means the cited paper states it and Lean does not. "Argued" means this record derives it and nothing checks it.

## Summary

Before this record the formalization had no statement about the final output. It had the table game of the direct close with its soundness assumption (DR-048), an assumption on the opening argument that the direct close could not take (DR-047, item (g)), and a compile theorem for Fiat–Shamir that no protocol of the scheme used.

This record defines the committed direct close with the argument's rounds as moves, defines the final verifier from it, and proves one conditional bound on the probability that the final verifier accepts a claim with no valid run. The bound takes four named propositions. None of them is proved, and no instance is known in which the four hold together with a bound below 1. One is an assumption a cryptographer would accept as an assumption. One extends a published theorem and needs review. One is a heuristic. One is an unfinished proof, and it is the largest gap.

| | |
|---|---|
| The protocol | `DirectCloseCoin.fine`: first commitment, the public coins and messages of the argument as moves, second commitment after the first coins, one opening argument at the end (Lean definition) |
| Its shape | Two checkpoints. It is in the shape `InShapeAt 1` and not in the published shape `InShape` (Lean, `DirectCloseCoin.fine_inShapeAt`, `DirectCloseCoin.fine_not_inShape`) |
| The same game | A strategy that makes the table game `DirectCloseCoin.game` accept, on clear parts within the size bound, makes the protocol with ideal openings accept (Lean, `DirectCloseCoin.fine_ideal_canEnsure`). One direction only: the protocol also checks the size bound, which the table game does not |
| Finite messages | Every message of the committed game is finite when the commitments are, so a proof codec exists (Lean, `DirectCloseCoin.fine_exists_codec`, `v1_final_codec_exists`) |
| The final verifier | `directCloseFinalVerify`: seed, statement, proof string to a verdict, by the compile step of `compiledVerify` on the committed game (Lean definition) |
| Completeness | If the table game can be made to accept on clear parts within the size bound and the opening argument is complete, some proof string is accepted (Lean, `direct_close_final_complete`, `v1_final_complete`). At v1, for the opening argument that accepts everything, the final verifier accepts a proof string for the reference run of 66 steps (Lean, `v1_final_verify_accepts`) |
| The bound | `direct_close_final_composition`, and `v1_final_composition` at the v1 sizes (Lean, conditional on the four propositions) |
| Not built | The opening argument, both commitments, the commitment key, the proof codec and the codes of the committed game are parameters. No final output exists and no size is measured |

## Problem

The target is a final output that is one succinct lattice opening argument. Three steps separate the table game from it: the tables become commitments, the coins become hashes of the transcript, and the verdict becomes a function of a proof string. DR-047 stated the first step for a protocol with one commitment in the first message. The direct close commits its second table after the first coins, so that statement was vacuous for it (Lean, `DirectCloseCoin.committedFirst_assumption_vacuous`).

The brief for this work asked for the three conditions of the published theorem, `InShape`, `SegmentSound` and `RowSound`, to be proved for the real protocol from the existing theorems of the table game. That is not possible, for two reasons.

1. The protocol has two checkpoints. `InShape` is false for it (Lean, `DirectCloseCoin.fine_not_inShape`).
2. `SegmentSound` and `RowSound` are round-by-round statements about a relation on the first message. The relation the final theorem needs is "the claim has a valid run". The only soundness statement for that relation is the assumption of DR-048, which is computational and about whole runs of bounded machines. It gives no bad set per round. The round-by-round facts that Lean does have are about the relaxed predicate with the spot check, and they are used here as the stage errors (`DirectCloseCoin.fine_stageCostLe`).

So the composition goes through a path-form extraction and a lift, described next.

## Decision

### 1. The committed protocol

`TGame` (`Proofs/Compression/Commit/PublicGame.lean`) is a game whose prover messages are public and whose bad sets read hidden tables. `TGame.protocol` turns one into a `CommitProtocol`. The shared sum-check and the argument of the direct close are rewritten in that form and proved equal to the existing games (Lean, `sharedGame_eq_public`, `DirectCloseCoin.argument_eq_public`). This works because the claimed sum of the side claim is public: it is read from the shown accumulators and not from a table.

`DirectCloseCoin.fine sized commit₁ commit₂ argue` is the committed protocol. Its view is the public path and its end is one row for `argue`. The clear parts of its first message are bounded in the type: the step count is below the field's order (`Seen.Sized`), which is the bound the scheme already needs to read the count as a field element, and the shown accumulators satisfy the predicate `sized`, which at v1 is the slot cap of the two-slot parameters (`v1Sized`). A strategy that makes the table game accept on clear parts within these bounds makes the protocol with ideal openings accept (Lean, `DirectCloseCoin.fine_ideal_canEnsure`), and an explained accepted path of the protocol carries the statement of its tables (Lean, `DirectCloseCoin.fine_explained_statement`). The protocol with ideal openings is not proved equal to the table game: it checks the size bound and the table game does not.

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
| H1 | `DirectCloseCompressedSound`; at v1 `V1RDirectCloseCompressedTransfer` | A bounded machine's prover of the table game at fixed Poseidon2 gets a claim with no valid run accepted with probability at most `ε m` (DR-048) | Assumption a cryptographer would accept as an assumption |
| H2 | `two_checkpoint_opening_assumption` | Section 2 | Extension of a published theorem, needs review |
| H3 | `fiat_shamir_fixed` | For every admitted machine against the final verifier at the fixed permutation there is a family of provers of the interactive committed game, printed within a second profile, that of the committed game's provers, and with at most `n` restorations, with `Pr[final verifier accepts a bad statement] ≤ slack · Pr[committed game accepts a bad view] + fserr`. It also asks `1 ≤ slack` and `0 ≤ fserr` | Heuristic at a fixed permutation. Assumption, and stronger than the proved case |
| L | `explained_path_lift` | For every family of provers of the committed game there is a family of provers of the table game, printed within the profile of H1 and with at most `m` restorations, with `Pr[accepted, explained by the strategy's tables, bad] ≤ Pr[table game accepts, bad] + lifterr`. It also asks `0 ≤ lifterr` and that the class of the committed game's provers holds a family | Unfinished proof |

The sanity lemmas, with what each one covers.

- H2: section 2. The refutation on a real object is conditional (section 6).
- H3 holds at `slack = 1`, `fserr = 1` (`fiat_shamir_fixed_one`). It is false at `slack < 1` or `fserr < 0` (`fiat_shamir_fixed_false_of_slack`, `fiat_shamir_fixed_false_of_neg`), when the class of the committed game's provers is empty and a machine is admitted (`fiat_shamir_fixed_false_of_no_control`, `fiat_shamir_fixed_false_of_unread`), and for an admitted machine that beats every family (`fiat_shamir_fixed_false_of_adversary`). It does not give the bound alone: for the toy protocol whose opening argument accepts everything it holds at `slack = 1`, `fserr = 0` while an admitted machine forges with probability 1 (`fiat_shamir_fixed_alone`).
- L holds at `lifterr = 1` given a family in each class (`explained_path_lift_one`). It is false at `lifterr < 0` (`explained_path_lift_false_of_neg`), for codes of the committed game that read no move (`explained_path_lift_false_of_unread`), for a family that no family of the table class matches (`explained_path_lift_false_of_family`), and for a table profile with no control (`explained_path_lift_false_of_no_control`). For the strategy that returns nothing it holds at `lifterr = 0` (`explained_path_lift_silent`); H2 for that strategy is then the committed game's soundness outright, so the pair gives nothing for free.
- H1: DR-048 and DR-049 (`compressed_transfer_false_of_family`, `compressed_transfer_false_of_no_control`, `compressed_transfer_false_of_neg`).

Not every one of these is a refutation on the direct close with a real opening argument. No such object exists in Lean.

**H3 and the two cases.** For a uniform permutation the Fiat–Shamir step is a theorem: `Committed.final_uniform_le_sim` bounds the final verifier's acceptance by a simulated prover of the interactive game, from `compiled_le_sim`. That theorem is not composed into the bound, because its simulator is a Lean function and no machine class prints it, and because the closing lane's rows are Poseidon2's (DR-048). For the fixed Poseidon2 permutation the step is a heuristic and has no proof. `fiat_shamir_fixed` is that heuristic as a proposition. It also asserts that the family is printed within that second profile, which the uniform theorem does not give. The two cases are kept apart: the bound below takes the fixed case only.

**L is not an assumption.** It is a step of the proof that is missing. The strategy of H2 finds the tables by rewinding, after it has seen coins. A prover of the table game must send the first table before the first coin. So the lifted prover must produce a first table before the first coin, and it must be the table the strategy would later find, often enough. Lean's statement does not say how: the lifted family is any family of the table class, so it may run the committed prover ahead on coins of its own, or guess. The known way to get the table with a small loss is straight-line (online) extraction. The published theorem does not give it. The nearest statement in the literature is ePrint 2025/902, Theorem 7.1, with a tail term (Literature). The machine classes of H1 and H2 do not line up without it: H2 is about provers of the committed game at codes of that game, H1 about provers of the table game at the canonical codes of DR-049. L is the bridge and it is flagged as unfinished.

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

The four propositions hold together at the v1 sizes at errors 1, given one printed family for each game (Lean, `v1_final_composition_trivial`). That lemma takes the codec and the codes as parameters, so alone it does not show the parameter list is inhabited. `v1_final_parameters_inhabited` does: it gives one concrete choice of every parameter at which all premises hold and a machine is admitted. The choice is degenerate on purpose: unit commitments, the opening argument that accepts everything, the strategy that returns nothing, `slack = 1` and every error 1, and the admitted machine breaks the verifier with probability 1. So the premises are jointly satisfiable at errors 1, by an object that is not secure. Nothing shows them satisfiable with a bound below 1.

### 6. The opening argument that accepts everything, on the direct close

`DirectCloseCoin.acceptAll` is the opening argument that accepts every row. It is complete (Lean, `DirectCloseCoin.fine_acceptAll_argueComplete`), so completeness says nothing about soundness. With it the committed game can be made to accept a claim with no valid run (`direct_close_acceptAll_forgeable`), an admitted machine breaks the final verifier with probability 1 (`direct_close_acceptAll_forged`, `v1_final_break_occurs`), and therefore any numbers at which the four propositions hold for it give a bound of at least 1 (`direct_close_acceptAll_bound`, `v1_acceptAll_bound`).

This does not say which of the four fails for it. The direct refutation of H2 is conditional: `direct_close_opening_false_of_failed` refutes H2 on the direct close given a printed family whose accepted paths fail the ideal check with share above the bound (`FailedAccepted`). Building that family needs a concrete path of the v1 argument that fails a check of the ideal game, which is register algebra not done here.

### 7. Commitments in the clear

`DirectCloseCoin.clearArgue` is the opening argument for commitments that are the tables themselves: it accepts a row exactly when the tables it is given open to it (Lean, `clearArgue_accepts_iff`, `clearArgue_rejects_absent`). It is complete, and the final verifier is complete with it (`fine_clear_argueComplete`, `fine_clear_final_complete`). So one real argument has completeness and a rejection lemma.

Three things asked for this instance are not done.

- **It has no proof codec at v1.** The tables of the direct close are not finite types: the first table holds a step count in `ℕ` and the second a function on `ℕ` (Lean, `v1_clear_no_codec`). So the final verifier does not exist for it, and it is stated for one setup and not as a family over seeds (the type of the tables depends on the seed, and `finalProtocol` needs one commitment type).
- **H2 at errors 0 with an explicit strategy is not proved.** The strategy is clear: read the tables off the commitments. The missing step is the bound on accepted paths whose tables fail the ideal check. That is state-restoration soundness of the committed game with the tables' bad sets, and the existing theorem (`restore_sound`) is about a game's own bad sets, which are empty for the committed game.
- **L at `lifterr = 0` is not proved.** It needs a translation of provers of the committed game into provers of the table game, across two different game trees, together with the printing of the translated family at the table codes.

So the reduction of the bound to H1 and H3 alone is not stated, and no instance with a bound below 1 exists.

## What Lean proves

All theorems are audited in `tests/Meta/FinalCompositionAxioms.lean`, `tests/V1R/TwoSlotRFinalComposition.lean` and `tests/V1R/TwoSlotRFinalNonVacuity.lean`, on the three standard axioms.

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
| `v1_final_parameters_inhabited`, `v1_final_verify_accepts`, `v1_final_break_occurs` | The parameter list has a concrete inhabitant at v1, the final verifier returns true on a proof string, and `FinalBreak` occurs. All three at the opening argument that accepts everything |
| `fiat_shamir_fixed_alone`, `direct_close_acceptAll_bound`, `v1_acceptAll_bound`, `direct_close_opening_false_of_failed` | Sections 4 and 6 |
| `clearArgue_accepts_iff`, `fine_clear_argueComplete`, `fine_clear_final_complete`, `v1_clear_no_codec` | Section 7 |

## The first version was vacuous

The first version of this record, of 2026-12-27, claimed a conditional bound. An independent review proved in Lean that the bound was empty. The defects, and what was changed:

1. **No proof codec existed.** The first message of the committed game held the step count as a natural number, and the shown accumulators as slots of natural numbers. A codec is an injection of the messages into a finite type, so there was none. With no codec, `FinalBreak` was false for every output, the final verifier could not be instantiated, the bound held at 0 with no hypothesis, the lemma that the premises hold together was true from a false premise, and the premises of completeness contradicted each other. Now the step count is below the field's order in the type, the shown value satisfies a size predicate that is finite at v1, a codec is proved to exist, the verifier is proved to return true on an input, and `FinalBreak` is proved to occur.
2. **`fiat_shamir_fixed` at `slack = 0` was the conclusion of the theorem.** It now asks `1 ≤ slack` and `0 ≤ fserr`, and `fiat_shamir_fixed_alone` shows it does not bound the break alone.
3. **`explained_path_lift` held for free in two cases**: at any negative error when the codes of the committed game read no move, so that its class was empty, and at error 0 for the strategy that returns nothing. It now asks `0 ≤ lifterr` and a family in the committed class. The second case stays true and is recorded with the reason it gives nothing (section 4).
4. **The sanity refutations were about a toy protocol.** Section 6 states what is now proved on the direct close and what is not.
5. **Sentences of this record overstated.** "Jointly satisfiable" rested on the false premise of item 1. "At most `n` queries" described a bound on restorations. "The lift needs the first table without rewinding" described one route and not the Lean statement. "Each has both sanity lemmas" and "fails for a bad object" did not say the object was a toy. Each is corrected above.

## Open items

None of the following is proved in Lean.

**(a) The lift, `explained_path_lift`. Unfinished proof.** Three concerns about the statement itself, none resolved. First, it bounds the lifted prover by a worst-case count of restorations (`AtMost m`), while a rewinding extractor has an expected cost; a lift built on rewinding would not fit the statement without a truncation and its loss. Second, it has no kernel term, so `lifterr` has to absorb every case in which the prover breaks the binding of the first commitment; with a real commitment `lifterr` is then at least the chance of a binding break and is not a number the statement lets anyone compute. Third, this is the shape of statement that DR-047 deleted for having no kernel term (DR-047, item (b)). A reviewed version probably needs the kernel term and an expected-cost class. To discharge it: an online extractor for the first commitment, or a change of H1 to a table game whose prover sends the first table after the coins it depends on. The first changes the opening argument's theorem (ePrint 2025/902 has a tail term). The second changes the assumption of DR-048.

**(b) The two-checkpoint assumption. Unpublished, unchecked.** To discharge it: a written proof of the five hypotheses of DR-047, item (a), and of the path-form conclusion of DR-047, item (b), reviewed by a cryptographer; then the strategy as a Lean object (DR-047, item (h)).

**(c) Fiat–Shamir at fixed Poseidon2. Heuristic.** It cannot be proved for a fixed permutation. To reduce it: state the composition over a uniform permutation with the simulator of `Committed.final_uniform_le_sim` as a printed machine. That needs a closing lane whose rows do not compute the permutation (DR-048).

**(d) The table game's soundness. Assumed.** DR-048 and DR-049.

**(a′) No instance below error 1.** Section 7. Until an opening argument is built, or the instance with commitments in the clear is finished at a finite size, the bound is not known to be reachable by any object.

**(a″) Which proposition fails for the argument that accepts everything.** Section 6. The unconditional refutation of H2 on the direct close is not proved.

**(e) The parameters.** `commit₁`, `commit₂`, `argue`, the key, the codec of the proof string, the codes of the committed game, the relaxation `rel`, `Solves` and the strategy are free. The opening argument is the one declared exception to the rule against hypotheses on free objects. Until the others are definitions, H2, H3 and L are statements about whatever is supplied, and a supplied object can make them false (the sanity lemmas show how).

**(f) Completeness at an honest run.** `v1_final_complete` takes the table game accepting with probability 1, in the form of `rAccSetup_complete`, on clear parts within the size bound. It is instantiated at the reference run of 66 steps only for the opening argument that accepts everything (`v1_final_verify_accepts`). No instance has a real opening argument.

**(g) No final output.** No opening argument is built, no size is measured, and nothing is implemented in Rust. The sizes of DR-045 are counts.

## Rejected options

- **Prove `SegmentSound` and `RowSound` for the fine protocol.** Not available: see Problem.
- **State the composition with the published `opening_assumption`.** Vacuous: the protocol is not in the published shape.
- **Put the lift inside the two-checkpoint assumption.** Rejected: it would hide an unfinished proof inside an assumption on the opening argument.
- **Compose the uniform-permutation theorem with H1.** Rejected: H1 is at fixed Poseidon2, so the two would be in different experiments.

## References

- ePrint 2026/1983, revision of 2026-11-23: Theorem 10.45, Theorem 10.17, Definition 10.16.
- ePrint 2025/902: Theorem 7.1.
- DR-044, DR-045, DR-047, DR-048, DR-049.
