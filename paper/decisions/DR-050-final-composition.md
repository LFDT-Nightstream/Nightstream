# DR-050: The final verifier of the direct close and a conditional end-to-end bound

Status: **Proposed**, 2026-12-27, pending the owner's acceptance and cryptographic review. Nothing here is implemented in Rust. The record concerns the final proof of the two-slot scheme, variant R of DR-041 with the direct close of DR-044 and DR-045, which is outside deployed v1 (DR-027 governs v1).

The record marks where each claim comes from. "Lean" means the named declaration in `formal/` proves it. "Literature" means the cited paper states it and Lean does not. "Argued" means this record derives it and nothing checks it.

## Summary

Before this record the formalization had no statement about the final output. It had the table game of the direct close with its soundness assumption (DR-048), an assumption on the opening argument that the direct close could not take (DR-047, item (g)), and a compile theorem for Fiat–Shamir that no protocol of the scheme used.

This record defines the committed direct close with the argument's rounds as moves, defines the final verifier from it, and proves one conditional bound on the probability that the final verifier accepts a claim with no valid run. The bound takes four named propositions. None of them is proved. One is an assumption a cryptographer would accept as an assumption. One extends a published theorem and needs review. One is a heuristic. One is an unfinished proof, and it is the largest gap.

| | |
|---|---|
| The protocol | `DirectCloseCoin.fine`: first commitment, the public coins and messages of the argument as moves, second commitment after the first coins, one opening argument at the end (Lean definition) |
| Its shape | Two checkpoints. It is in the shape `InShapeAt 1` and not in the published shape `InShape` (Lean, `DirectCloseCoin.fine_inShapeAt`, `DirectCloseCoin.fine_not_inShape`) |
| The same game | With ideal openings the protocol is the table game `DirectCloseCoin.game` (Lean, `DirectCloseCoin.game_eq_fine_ideal`) |
| The final verifier | `directCloseFinalVerify`: seed, statement, proof string to a verdict, by the compile step of `compiledVerify` on the committed game (Lean definition) |
| Completeness | If the table game can be made to accept and the opening argument is complete, some proof string is accepted (Lean, `direct_close_final_complete`, `v1_final_complete`) |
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

`DirectCloseCoin.fine commit₁ commit₂ argue` is the committed protocol. Its view is the public path and its end is one row for `argue`. With ideal openings it is the table game (Lean, `DirectCloseCoin.game_eq_fine_ideal`), so no theorem of DR-045 or DR-048 is restated.

### 2. The two-checkpoint assumption

`two_checkpoint_opening_assumption` (`Proofs/Compression/Commit/TwoCheckpoint.lean`) is the assumption on the opening argument for a protocol with a second commitment after coins.

**It is not Theorem 10.45 of ePrint 2026/1983.** It is an extension that needs a cryptographer's review. It differs from the published theorem in two ways:

- The second table is committed after the first segment's coins. The published theorem has every commitment in the first message.
- The conclusion is about the accepted path: the strategy returns tables for both checkpoints that explain the path the verifier saw (`Committed.PathExplained`), or a solution, or it fails. The published theorem concludes a relation on the statement.

It keeps the published form otherwise: one named strategy `E`, the expected number of reruns at most `2 (n + 2) tree`, the failure share at most `(n + 1) (εopen + ∑ es) + δsetup`, and the kernel term `δ attack n` at every machine profile. In place of conditions (b) and (c) it asks that the ideal game after the first message costs at most `es` by stages (`Game.StageCostLe`). The stage errors are proved for the direct close (Lean, `DirectCloseCoin.fine_stageCostLe`, with `rounds + wVars + 10` stages).

It holds at trivial numbers and fails for a bad object (Lean, `two_checkpoint_opening_assumption_one`, `accepting_not_two_checkpoint_assumption`).

### 3. The final verifier

`Committed.finalVerify` is `compiledVerify` on the real committed game, followed by a comparison of the statement read from the view. `directCloseFinalVerify` is its instance at `DirectCloseCoin.fine`. The permutation is a parameter `σ`; at v1 it is `fieldPermutation`.

### 4. The four propositions

| | Proposition | What it says | Kind |
|---|---|---|---|
| H1 | `DirectCloseCompressedSound`; at v1 `V1RDirectCloseCompressedTransfer` | A bounded machine's prover of the table game at fixed Poseidon2 gets a claim with no valid run accepted with probability at most `ε m` (DR-048) | Assumption a cryptographer would accept as an assumption |
| H2 | `two_checkpoint_opening_assumption` | Section 2 | Extension of a published theorem, needs review |
| H3 | `fiat_shamir_fixed` | For every admitted machine against the final verifier at the fixed permutation there is a family of provers of the interactive committed game, printed within a second profile, that of the committed game's provers, and with at most `n` queries, with `Pr[final verifier accepts a bad statement] ≤ slack · Pr[committed game accepts a bad view] + fserr` | Heuristic at a fixed permutation. Assumption, and stronger than the proved case |
| L | `explained_path_lift` | For every family of provers of the committed game there is a family of provers of the table game, printed within the profile of H1 and with at most `m` queries, with `Pr[accepted, explained by the strategy's tables, bad] ≤ Pr[table game accepts, bad] + lifterr` | Unfinished proof |

Each has both sanity lemmas. H2: above. H3: `fiat_shamir_fixed_one`, `fiat_shamir_fixed_false_of_adversary`, `fiat_shamir_fixed_false_of_no_control`. L: `explained_path_lift_one`, `explained_path_lift_false_of_family`, `explained_path_lift_false_of_no_control`. H1: DR-048 and DR-049.

**H3 and the two cases.** For a uniform permutation the Fiat–Shamir step is a theorem: `Committed.final_uniform_le_sim` bounds the final verifier's acceptance by a simulated prover of the interactive game, from `compiled_le_sim`. That theorem is not composed into the bound, because its simulator is a Lean function and no machine class prints it, and because the closing lane's rows are Poseidon2's (DR-048). For the fixed Poseidon2 permutation the step is a heuristic and has no proof. `fiat_shamir_fixed` is that heuristic as a proposition. It also asserts that the family is printed within that second profile, which the uniform theorem does not give. The two cases are kept apart: the bound below takes the fixed case only.

**L is not an assumption.** It is a step of the proof that is missing. The strategy of H2 finds the tables by rewinding, after it has seen coins. A prover of the table game must send the first table before the first coin. So the lift needs the first table without rewinding, which is straight-line (online) extraction. The published theorem does not give it. The nearest statement in the literature is ePrint 2025/902, Theorem 7.1, with a tail term (Literature). The machine classes of H1 and H2 do not line up without it: H2 is about provers of the committed game at codes of that game, H1 about provers of the table game at the canonical codes of DR-049. L is the bridge and it is flagged as unfinished.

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
- `n` bounds the queries of the committed game's provers and `m` those of the table game's provers. `tree` is the size of the tree in H2.

The proof is four inequalities: H3, then a split of accepted paths into those the strategy explains and the rest, H2 on the rest (`checkpoint_extraction_pair.unexplained` and the kernel term), L and H1 on the explained ones.

At the v1 sizes (`v1Setup`, `tests/V1R/TwoSlotRFinalComposition.lean`), `v1_final_composition` has `es = List.replicate 72 (1 / 2 ^ 119)`, so `∑ es = 72 / 2^119`. Every other number is a symbol. It takes `120278 + B.rows.length ≤ 2 ^ 26`.

The four propositions hold together at the v1 sizes at errors 1, given one printed family for each game (Lean, `v1_final_composition_trivial`). This shows the premises are jointly satisfiable. It says nothing about the numbers.

## What Lean proves

All theorems are audited in `tests/Meta/FinalCompositionAxioms.lean` and `tests/V1R/TwoSlotRFinalComposition.lean`, on the three standard axioms.

| Declaration | What it says |
|---|---|
| `Committed.inShape_iff`, `Committed.InShapeAt.mono` | The published shape is the shape with no checkpoint after the first message |
| `checkpoint_extraction_pair.unexplained`, `checkpoint_extraction_pair.accepted` | What H2 gives: the share of accepted and unexplained paths, and of accepted paths, for a bounded prover |
| `TGame.protocol_ideal`, `TGame.protocol_checkpoints`, `TGame.protocol_argueComplete` | A public game over hidden tables as a committed protocol |
| `sharedGame_eq_public`, `DirectCloseCoin.argument_eq_public`, `DirectCloseCoin.game_eq_fine_ideal` | The fine protocol with ideal openings is the table game |
| `DirectCloseCoin.fine_inShapeAt`, `DirectCloseCoin.fine_not_inShape` | Two checkpoints, and not the published shape |
| `DirectCloseCoin.fine_stageCostLe`, `DirectCloseCoin.fine_explained_statement` | The stage errors, and the statement of an explained path is the statement of its tables |
| `Committed.final_complete`, `DirectCloseCoin.fine_final_complete`, `direct_close_final_complete`, `v1_final_complete` | Completeness of the final verifier given a complete opening argument |
| `Committed.final_uniform_le_sim` | The Fiat–Shamir step over a uniform permutation |
| `final_composition`, `direct_close_final_composition`, `v1_final_composition` | The conditional bound |
| `direct_close_final_composition_trivial`, `v1_final_composition_trivial` | The premises hold together at errors 1 |

## Open items

None of the following is proved in Lean.

**(a) The lift, `explained_path_lift`. Unfinished proof.** To discharge it: an online extractor for the first commitment, or a change of H1 to a table game whose prover sends the first table after the coins it depends on. The first changes the opening argument's theorem (ePrint 2025/902 has a tail term). The second changes the assumption of DR-048.

**(b) The two-checkpoint assumption. Unpublished, unchecked.** To discharge it: a written proof of the five hypotheses of DR-047, item (a), and of the path-form conclusion of DR-047, item (b), reviewed by a cryptographer; then the strategy as a Lean object (DR-047, item (h)).

**(c) Fiat–Shamir at fixed Poseidon2. Heuristic.** It cannot be proved for a fixed permutation. To reduce it: state the composition over a uniform permutation with the simulator of `Committed.final_uniform_le_sim` as a printed machine. That needs a closing lane whose rows do not compute the permutation (DR-048).

**(d) The table game's soundness. Assumed.** DR-048 and DR-049.

**(e) The parameters.** `commit₁`, `commit₂`, `argue`, the key, the codec of the proof string, the codes of the committed game, the relaxation `rel`, `Solves` and the strategy are free. The opening argument is the one declared exception to the rule against hypotheses on free objects. Until the others are definitions, H2, H3 and L are statements about whatever is supplied, and a supplied object can make them false (the sanity lemmas show how).

**(f) Completeness at an honest run.** `v1_final_complete` takes the table game accepting with probability 1, in the form of `rAccSetup_complete`. It is not instantiated at a reference run.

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
