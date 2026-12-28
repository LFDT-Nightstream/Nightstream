# DR-047: One assumption on the opening argument, in the shape the paper proves

Status: **Proposed**, 2026-12-27, pending the owner's acceptance and cryptographic review. Nothing here is implemented in Rust. Lean defines the committed game and the extraction experiment and states the assumption about them. **The assumption is not connected to the final proof.** No theorem takes it as a hypothesis, the list of open claims (`Claims.Security.Open.Security`) does not export it, and it is vacuous for the direct close's protocol (Lean, `DirectCloseCoin.committedFirst_assumption_vacuous`). The theorems of DR-045 still take the earlier forms. The record concerns the final proof of the two-slot scheme, variant R of DR-041 with the direct close of DR-044 and DR-045, which is outside deployed v1 (DR-027 governs v1).

The record marks where each claim comes from. "Lean" means the named declaration in `formal/` proves it. "Literature" means the cited paper states it and Lean does not. "Argued" means this record derives it and nothing checks it.

## Summary

The final proof commits to tables with a lattice commitment and proves claims about them with an opening argument. The Lean theorems of DR-045 are about the ideal game, in which the prover sends the tables themselves. They are meant to reach the real protocol through an assumption on the opening argument.

This record states that assumption as `opening_assumption`. It has the shape of the published theorem. It is about one rewinding strategy that the statement names before any prover. The strategy reruns the prover a bounded number of times in expectation, rarely fails, and rarely returns a Module-SIS solution.

| | |
|---|---|
| The protocol | `Compression.Committed`: the first message holds the committed table, then a `Compression.CommitProtocol` (Lean) |
| The experiment | `Game.experiment`: the prover runs once, then a rewinding strategy (`Game.Rewinder`) reruns it on challenge tables of its choice (Lean definition, after Definition 10.15 of the paper) |
| The strategy | `Committed.Extractor`: a parameter of the assumption. It reads the key, the first run and its reruns, and no prover, seed or tape. It is a free object: the paper's extractor is not a Lean definition |
| The assumption | `opening_assumption`: Theorem 10.45 of the paper for a protocol in the published shape, with conditions (a), (b) and (c), and with the kernel term at every machine profile (assumed) |
| What it gives | `opening_assumption.no_bad_claim`: a bounded prover gets a bad first message accepted with probability at most the error plus the kernel term (Lean) |
| Why a kernel term | A strategy that holds a solution never fails and never reruns (Lean, `Committed.failure_solver`, `Committed.reruns_solver`). The kernel term rejects it (Lean, `Committed.kernel_solver`, `solver_not_pair`) |
| What the strategy must be | For the strategy that picks a witness by choice, the assumption is soundness and no more (Lean, `chooser_pair_iff_sound`). So the assumption says as much as the named strategy is a checkable definition |
| The commitment | The rank-17 Ajtai map over the v1 ring. Two different openings within a norm bound give a Module-SIS solution (Lean, `Ajtai.solves_of_two_openings`, `Ajtai.solution_of_two_openings`) |
| Not covered | The direct close's protocol is not in the published shape (Lean, `DirectCloseCoin.committedFirst_not_inShape`). Nine items are open, listed below. DR-050 adds the fine-grained protocol and a two-checkpoint variant of the assumption, which is an extension and not the paper's theorem |

## Problem

### The first hypothesis had a free type

`Game.OpeningKnowledge`, `OracleOpeningKnowledge`, `RestoreKnowledge`, `OracleRestoreKnowledge` and `LiftedOpeningKnowledge` each take a type of real provers that no file defines and a function that gives each one a winning probability. An empty type satisfies them. Their callers still take them.

### The first form of this record was dropped

The first revision of this record replaced those hypotheses by one proposition about two defined games. It said that every bounded prover of the committed game has a bounded prover of the ideal game that wins as often, up to an error, or outputs a Module-SIS solution. A review found three faults.

- **A table satisfies it.** The ideal prover was a tree for each seed. A tree can hold a solution for each seed's key and output it. Then the proposition holds with no error and says nothing about the opening argument.
- **A seed-dependent encoding satisfies it.** The codes by which a machine reads and writes moves were free parameters. A decoder chosen with the seed can read any string as a solution.
- **It asked for more than the paper proves.** It asked for an online extractor: an ideal prover that plays the ideal game move by move, within worst-case budgets on its queries and restorations. The paper's extractor rewinds, and the paper bounds its expected number of reruns, not the worst case (Literature: ePrint 2026/1983, Theorem 10.17). The online form is published only with a tail term `ℓ/N` (Literature: ePrint 2025/902, Theorem 7.1, with Lemmas 5.5 and 5.8).

### The second form was provable outright

The second revision stated extraction by rewinding with a kernel term. A second review proved it in Lean in four ways and found two more faults. Each is fixed in the present statement, and each has a regression theorem in `formal/tests/Compression/OpeningAssumption.lean` or beside the statement.

| Finding | Fix | Lean |
|---|---|---|
| The extractor was chosen after the prover, as any function. It could return a witness by choice. With solutions for the keys, the proposition at no rerun and no error was equivalent to soundness, so the tree size, the rerun bound and the errors constrained nothing | The strategy is a parameter, named before the prover. The equivalence is kept as a theorem about the strategy by choice, so a reader sees why the strategy has to be a definition | `chooser_pair_iff_sound`, `opening_assumption_chooser_of_sound`; `reader_assumption`, `silent_not_assumption_revealing` |
| At a machine profile that admits no machine the class was empty and the kernel bound was discharged. The proposition was then a theorem | The kernel bound is asked at every profile, by a kernel term that is a function of the profile. A family is in the class at some profile at codes that tell its nodes apart and read its moves | `machineClass_zero_empty`, `machineClass_zero_time_empty`; `solver_not_pair_of_small`, `solver_not_pair_zero`, `accepting_not_assumption_of_small`, `accepting_not_assumption_zero` |
| Over an empty oracle space every probability is `0 / 0 = 0` | The propositions ask for an inhabited space | `share_of_isEmpty`; `failure_silent_revealing` |
| It was vacuous for the direct close and no theorem took it, yet the list of open claims exported it | The export is removed. The vacuity is a named theorem | `DirectCloseCoin.committedFirst_assumption_vacuous`; a check in the test file that the export is absent |
| Condition (c) of Theorem 10.45 was missing: nothing related the ideal check to the row that the opening argument proves | The statement names the row, and takes condition (c) as a hypothesis | `Committed.RowSound`, `Committed.accepting_rowSound_iff`; `accepting_not_rowSound_full`, `accepting_assumption_of_full_row` |
| The statement of Module-SIS hardness for machines and the statement of the reduction had a free solver profile and allowed a negative bound. The reduction was false for every protocol with a prover. The statement of extraction along the accepted path had no kernel term, so it held at error 0 when the keys have solutions | The three statements are deleted. Open items (b) and (f) say what would have to be stated | none: the statements no longer exist |

## Decision

### 1. The protocol

A `Compression.Committed` protocol has a first message that holds a table, and then a `Compression.CommitProtocol` chosen by the clear part of that message (Lean, `Spec/Compression/Commit/Protocol.lean`).

- **The committed game.** The prover sends the clear part of the table and a commitment to the table. The verifier's draws and the later messages follow. The opening argument runs last (`Committed.real`).
- **The ideal game.** After the first message, the game is played on a candidate table (`Committed.idealAt`). Each draw has a bad set, which is a function of the tables.

The published theorem is about a narrower shape, `Committed.InShape`: after the first message, every message is its own clear part, and the ideal check is a test with no move. In that shape the node of the ideal game that a public transcript reaches depends only on the transcript and the first table (Literature: ePrint 2026/1983, Definition 10.16).

### 2. The experiment

A state-restoration prover asks the random oracle, restores the verifier at any earlier position to get coins there, and at the end names one path. This is the model of the Fiat-Shamir transform.

The extraction experiment (Lean definition, `Proofs/Compression/Commit/Rewind.lean`) runs the prover once. A rewinding strategy then reads that run. The strategy may flip coins of its own, and may rerun the prover on a challenge table that it chooses: a list of answers to the prover's first restorations, after which the coins are new. The experiment counts the reruns.

Two choices make the experiment the paper's.

- **The oracle is a table.** A position that the prover restores twice gets the same coins both times. The tree's older experiment, `Restorer.erase`, draws new coins the second time. The run on a table, `Restorer.replay`, keeps the answer at each position. It is defined for every prover, so no class of provers is restricted. It equals the older experiment for the prover that skips its repeated restorations (Lean, `Restorer.replay_memo`, `Restorer.prob_replay`), and for the prover itself when it restores each position once (Lean, `Restorer.prob_replay_of_fresh`).
- **The final path is read by position.** The verifier accepts a path when every draw on it was answered at that position with the coins on the path (Lean definition, `Game.follow`). The older reading compares nodes, so it treats two positions with equal nodes as one. It accepts at least as often (Lean, `Game.follow_walk`, `Committed.prob_accepted_view_le`).

### 3. The strategy is named, and it is a free object

The assumption takes a rewinding strategy `E` as a parameter (`Committed.Extractor`). For a key and a first run, `E` is a `Game.Rewinder`. It is one object for every family of provers, every seed and every tape. It reads the key, the first run and the runs it asks for. This is what the paper's extractor reads: the auxiliary input, the statement and the reruns (Literature: ePrint 2026/1983, Definition 10.15).

Nothing else is asked of `E`. The paper's extractor, the tree extractor of Theorem 10.17 for the checkpoint structure of Theorem 10.45, is not a definition in Lean. Until it is, a statement supplies its own `E`, and the assumption is only as strong as that `E` is concrete.

The weakest case is a theorem. Let `E` return a witness by `Exists.choose` when the first run has one, and a solution when the run is accepted and has none. If the keys have solutions, the assumption for this `E` at no rerun and no error is equivalent to soundness of the committed protocol (Lean, `chooser_pair_iff_sound`). It then follows from soundness at every tree size and every nonnegative error (Lean, `opening_assumption_chooser_of_sound`). The tree size and the rerun bound constrain nothing for it.

**No structural condition excludes the strategy by choice.** Three candidates were considered (Argued).

- "The output is a stated function of the prover messages in the collected runs." Every `Rewinder` without coins is such a function, and the strategy by choice is one whose function is the choice. A condition that names the function moves the freedom from `E` to the function.
- "A machine within a profile computes `E`." The tree has no machine model of a strategy. It would also need codes of the openings that are definitions: with free codes, a decoder can map the code of a commitment to a chosen opening of it, as in the fault of the first form.
- "The strategy is uniform in the relaxed relation." Lean cannot state parametricity of a function inside the logic.

What Lean does show is that the strategy matters. For a toy protocol whose commitment is the table and whose argument is sound, the strategy that reads the commitment meets every bound at 0, with all hypotheses of the assumption true (Lean, `reader_assumption`). The strategy that returns nothing fails with probability 1 on the same protocol (Lean, `failure_silent_revealing`, `silent_not_assumption_revealing`).

### 4. The assumption

`opening_assumption` (Lean statement, `Proofs/Compression/Commit/Extraction.lean`; assumed, not proved) names, before the provers:

- a protocol, its relaxed openings, an oracle over an inhabited space, a commitment key for each 32-byte seed, and a predicate that says what a solution for a key is;
- the application relation `Rapp` on the first clear part and the table;
- the row `Row` that the opening argument is declared to prove of the table, given the first clear part and the verifier's view;
- the numbers of the opening argument: `tree`, `εopen` and `δsetup`;
- the codes `codes` by which a machine reads a prover's view and its output is read as a move, and the kernel term `δ attack n` at each machine profile `attack`;
- the rewinding strategy `E`.

It has four hypotheses about the protocol.

1. The protocol is in the published shape (`Committed.InShape`).
2. Condition (a): a first message and a table outside `Rapp` are doomed. From there, no path of the ideal game that avoids the bad sets is accepted (`Committed.SegmentSound`). Condition (b) is the definition of doomed (Lean, `Committed.doomed_draw`, `Committed.doomed_recv`). The tree proves (a) from an `Avoids` theorem of its ideal game (Lean, `Committed.SegmentSound.of_avoids`).
3. Condition (c): at every end of the ideal game, if `Row` holds, the ideal check accepts (`Committed.RowSound`).
4. The draws of the ideal game have stage densities `es`, none negative (`Game.StageCostLe`).

Its conclusion is `opening_extraction_pair` for `E`. Against every family of state-restoration provers with at most `n` restorations, `E` does all three of the following.

- It reruns the prover at most `2 (n + 2) tree` times in expectation.
- It fails with probability at most `(n + 1) (εopen + ∑ es) + δsetup`. To fail means that the verifier accepts and `E` returns neither a relaxed opening of the first commitment whose table has `Rapp`, nor a solution for the seed's key.
- At every profile `attack` such that one machine within `attack` computes the family, `E` returns a solution with probability at most `δ attack n`.

The first two bounds hold for every prover, with no bound on its machine, as in the paper. The third depends on the prover's machine: in the paper that term is the advantage of a Module-SIS algorithm that runs the prover.

All probabilities are means over the seed, the prover's tape, the oracle and the coins.

### 5. How the formulas read against the paper

Each formula was compared with the paper's text (Literature: ePrint 2026/1983, revision of 2026-11-23, pages 77, 78, 95, 100 and 101). Nobody has checked the Lean statement against the paper's proof.

| Lean | Paper | Reading condition |
|---|---|---|
| `2 (n + 2) tree` reruns | "runs `P*` at most `2 (Q + 2) Tree⁰_ck(sch)` times in expectation", Theorem 10.45 | `tree` is `Tree⁰_ck(sch)`, the tree size without application batching. It is not `Tree_ck(sch)`, which is `2 Tree⁰_ck(sch)` at a batching root (Theorem 10.46) |
| `(n + 1) (εopen + ∑ es)` | `(Q + 1) (ε⁰_int(sch) + ∑_t ε_app,t)`, equation (209) | `εopen` is `ε⁰_int(sch)`, the interactive error without application batching. It is not `ε_int(sch)`. `es` are the `ε_app,t` |
| `n` | `Q`, the number of queries of the prover to the Fiat-Shamir oracle, where a query to one coordinate stream counts once | `n` bounds the restorations of a prover. A restoration is a query at one address, so `n` is at least `Q` and both bounds grow with `Q` (Argued) |
| `δsetup` | `∆_setup`, equation (208) | The statistical distance between the expanded and the uniform setup |
| `δ attack n` | `∑_I Adv_I(B_I)`, equation (208), with the running time of `B_I` in equation (200) | See below |
| no term | `Pr[(z, O) ∉ Good]`, equation (208) | The event `Good` is taken to be sure |
| `Committed.RowSound` | Condition (c): "if `ξ_f` passes every verifier check that it determines and `Row_ξf(σ)` holds, then `D(ξ_f; σ) = 0`" | `Row x v m` stands for both conjuncts: the checks that the public transcript settles are part of the row |

Two points go beyond a renaming (Argued).

- **The split of (208).** The paper bounds one event, "accepted and no witness", by four terms. Lean bounds two events: the strategy fails, and the strategy returns a solution. The paper's proof supports the split in the uniform-setup experiment: with probability at most the address sum the verifier accepts and the output is in neither relation, and the Module-SIS term bounds how often it is a kernel vector (the proof of Theorem 10.45, and Corollary 10.49 for the opening alone). In the experiment with the expanded setup each of the two events may gain `∆_setup`, and (208) charges it once. So the `δ` of a statement has to include `∆_setup` if its keys come from seeds.
- **The kernel term is a function of the profile.** Equation (200) gives `B_I` the expected running time `T_FS(A, Q, sch) + T_embed(I) + T_coll(I)`, where `T_FS` is at most `(Q + 2) Tree_ck(sch)` runs of the prover with polynomial work. So `δ attack n` stands for the largest Module-SIS advantage at that running time, which grows with `attack`, `n` and `tree`. Lean does not derive it. Nothing in Lean ties `δ` to a Module-SIS statement (open item (f)).

### 6. Why the kernel term is part of the proposition

Without the third bound, the proposition is true for a useless reason. If every key has a solution, the strategy that returns the solution never fails and never reruns (Lean, `Committed.failure_solver`, `Committed.reruns_solver`). An Ajtai key always has unbounded kernel vectors, and a solution predicate that forgets the norm bound makes this strategy available.

With the third bound, that strategy is rejected: it returns a solution with probability 1 (Lean, `Committed.kernel_solver`), so it fails the pair wherever a family is in the class at a profile whose kernel term is below 1 (Lean, `solver_not_pair`). No profile shelters it at codes that tell a family's nodes apart and read its moves, because such a family is in the class at some profile (Lean, `solver_not_pair_of_small`). At codes that read nothing the class is empty at every profile and this strategy satisfies the pair (Lean, `solver_pair_of_unread`): section 7.

### 7. The class of provers

The class is a definition, `Committed.machineClass`: the families that one machine within the profile `attack` prints from the seed and the tape (`Restorer.Prints`).

One part is still a parameter: the codes (`Restorer.Codes`). A view is written as bits by a function, and the machine's output is read as a move by a decoder. Nothing is asked of either. Until the codes of a protocol's messages are defined, a statement over the class names its codes.

**The class was over codes that may not exist (fourth revision, 2026-12-27).** The class was first stated over a pair of injective codes of the views and of the moves. A position of a game holds the messages on its path. Where a message is a table on `ℕ`, the moves have no injective code (Lean, `Restorer.not_injective_of_tables`, `Committed.not_injective_move_of_tables`), so such a pair does not exist, and a proposition stated for every pair is stated for none. Decided by proof for the two cases: a pair exists at the two toy protocols of the test file, and none exists at a protocol whose first message holds a table (Lean at commit `15331de2`, `accepting_wire_nonempty`, `revealing_wire_nonempty`, `wire_isEmpty_of_tables`, `tabled_wire_isEmpty`; the pair and these four theorems are deleted since). The class is now over decoded moves, which exist at every game.

What the codes decide (Lean, in `formal/ProtogaLattice/Proofs/Compression/Commit/Extraction.lean` and the test file):

- A family is in the class at some profile at codes that tell its nodes apart and read its moves (`Committed.machineClass_exists`).
- Where the positions of the committed game are countably many, codes exist at which every family is in the class at some profile (`Committed.machineClass_exists_of_countable`). The two toy protocols are such (`accepting_class_nonempty`, `revealing_class_nonempty`), and at those codes the assumption is false for the argument that accepts everything with no hypothesis on the codes (`accepting_not_assumption_at_codes`).
- A family with a move that the decoder does not read is in the class at no profile (`Committed.machineClass_not_of_unread`). At codes that read nothing the class is empty at every profile (`machineClass_unread_empty`), the third bound asks nothing, and the strategy that holds a solution satisfies the pair (`solver_pair_of_unread`).
- At a protocol whose first message holds a table, every codes leaves a family with at most one restoration outside the class at every profile (`Committed.machineClass_none_of_tables`, `tabled_class_none`). Nothing more is known there: no codes make the class hold every family, and which families a given decoder reads is a property of that decoder.

So the proposition at the codes `codes` bounds the families whose moves `codes` reads, and no other. It is still quantified over free codes. It reads as a claim about every bounded prover only where the named codes read every move, which needs countably many positions.

A class can be empty. It is empty at a profile with no control (Lean, `machineClass_zero_empty`), and at a profile with no time, whatever its control and its codes (Lean, `machineClass_zero_time_empty`). A family that the codes tell apart and read is in the class at some profile (Lean, `Committed.machineClass_exists`). This is why the kernel bound is asked at every profile and not at one.

The second review inferred that the codes alone can empty the class at a profile that is otherwise inhabited. With decoded moves this is a theorem: a decoder that reads nothing empties the class at every profile (Lean, `machineClass_unread_empty`). It does affect the assumption: the kernel bound is asked at every profile, and at such codes it asks nothing at any (Lean, `solver_pair_of_unread`). The assumption has content only at codes that read the provers it is to bound.

### 8. What the strategy returns

The strategy returns a relaxed opening (`Committed.Relaxed`), not the table that an honest committer holds. The paper's extractor reaches an opening in the relaxed relation of the commitment, which has the slack of the extraction (Literature: ePrint 2026/1983, Theorem 10.46). The table is read from the relaxed opening. The relaxed relation is a parameter, and a statement names it. `Committed.Relaxed.exact` is the relation with no slack.

### 9. The row, and what condition (c) does

In the paper the application segment "must end with the row that the suffix proves" (Literature: ePrint 2026/1983, the remark after the proof of Theorem 10.45). The opening argument proves the row for the extracted table. Condition (c) turns the row into acceptance by the ideal check, and conditions (a) and (b) turn that into the application relation.

In Lean the opening argument is the field `argue` of the protocol's close. It is a game with no verifier defined. So Lean cannot check that `argue` proves `Row`. The row is a declaration by the statement. Two consequences follow.

- A protocol whose ideal check asks for more than the named row is outside the assumption. For the protocol whose check rejects and whose argument accepts, condition (c) holds exactly for the rows that never hold (Lean, `Committed.accepting_rowSound_iff`). At the row that always holds, which that argument does prove, the assumption is vacuous (Lean, `accepting_assumption_of_full_row`). At a row with condition (c) the assumption is false for every strategy (Lean, `accepting_not_assumption`).
- A statement that names the empty row satisfies condition (c) for every protocol. It then asserts that `argue` proves a row that nothing satisfies. Lean does not stop this. A reviewer of a statement that takes the assumption has to check that the named row is the one the opening argument proves.

### 10. The commitment

At v1 the commit map is `Ajtai.commit`, the product of a rank-17 key over `F_q[X]/(X^64 + 1)` with the table (Lean, `Proofs/Compression/Commit/Ajtai.lean`). A solution is a nonzero kernel vector within a norm bound. The bound is part of the predicate (`Ajtai.Solves`).

- Two different openings of one commitment, each with coefficients at most `B` in absolute value, differ by a solution within `2B`, at every width (Lean, `Ajtai.solves_of_two_openings`).
- At width `2^19` and `2B ≤ 2^24` the difference is a solution of the tree's Module-SIS experiment for the key (Lean, `Ajtai.solution_of_two_openings`, against `Params.ModuleSISGame.solution`). The same holds under the first `n ≤ 2^19` columns of such a key (Lean, `Ajtai.solution_of_two_openings_narrow`).

### 11. Where the assumption comes from

It is the composition theorem of the opening argument (Literature): ePrint 2026/1983, revision of 2026-11-23, Theorem 10.45, with the extraction experiment of Definition 10.15, the checkpoints of Definition 10.16, and the generic Theorem 10.17. Theorem 10.46 is its instance for the batched opening.

## What Lean proves

Every name is a declaration in `formal/`. All theorems are audited in `tests/Meta/OpeningArgumentAxioms.lean`.

| Declaration | What it says |
|---|---|
| `opening_extraction_pair.sound` | The pair gives soundness at every profile, at the sum of the error and the kernel term (`opening_sound`): a bounded prover gets accepted a first message that no relaxed opening explains with at most that probability |
| `opening_sound.bad_claim`, `opening_assumption.no_bad_claim` | The composition that soundness consumes. If the ideal game avoids "accepted with a bad first message" and has condition (c), a bounded prover gets a bad first message accepted with probability at most `(n + 1) (εopen + ∑ es) + δsetup + δ attack n` |
| `chooser_pair_of_sound`, `chooser_pair_iff_sound`, `opening_assumption_chooser_of_sound` | Section 3: for the strategy by choice the proposition is soundness |
| `Committed.reruns_solver`, `Committed.failure_solver`, `Committed.kernel_solver`, `solver_not_pair`, `solver_not_pair_of_small` | Section 6: a strategy that holds a solution meets the first two bounds, and the kernel term rejects it at every profile, at codes that read the refuting family |
| `Committed.accepting_rowSound_iff` | Section 9: condition (c) for the protocol whose check rejects |
| `accepting_not_sound`, `accepting_not_pair`, `accepting_not_assumption`, `accepting_not_assumption_of_small` | Each proposition is false for an opening argument that accepts everything, for every strategy, every relaxed relation and every solution predicate, when the numbers sum to less than 1 |
| `opening_extraction_pair_one`, `opening_assumption_one` | The pair holds at the error 1 for the strategy that returns nothing, and the assumption holds when `δsetup` is at least 1. So the content is in the numbers |
| `opening_extraction_pair.mono` | The pair passes to larger numbers |
| `opening_extraction_pair_of_all_but` | If the strategy meets the rerun bound at every seed and the other two bounds at every seed outside a set, the pair holds with that set's share of the `2^256` seeds added to the error and to the kernel term. A break hardwired for one seed costs `2^-256` |
| `Committed.machineClass_exists`, `Committed.machineClass_exists_name`, `Committed.machineClass_exists_of_injective`, `Committed.machineClass_exists_of_countable` | A family of provers is in the class at some profile at codes that tell its nodes apart and read its moves, and such codes exist for every family where the positions are countably many |
| `Committed.machineClass_not_of_unread`, `Committed.not_injective_move_of_tables`, `Committed.machineClass_none_of_tables`, `solver_pair_of_unread` | Section 7: what the codes decide |
| `Restorer.replay_memo`, `Restorer.prob_replay`, `Restorer.prob_replay_of_fresh`, `Restorer.fresh_memo`, `Restorer.atMost_memo` | Section 2: the run on a table is the older experiment of the prover that skips its repeated restorations |
| `Game.follow_walk`, `Committed.prob_accepted_view_le` | Section 2: the older reading of the final path accepts at least as often |
| `DirectCloseCoin.game_eq_ideal` | `DirectCloseCoin.game` is the ideal game of `DirectCloseCoin.committed`, with the view dropped |
| `DirectCloseCoin.committedFirst_not_inShape`, `DirectCloseCoin.committedFirst_assumption_vacuous` | That protocol is not in the published shape: its ideal check is the whole argument, which starts with a draw. So the assumption holds of it for every argument, every strategy and every number |
| `Ajtai.solves_of_two_openings`, `Ajtai.solution_of_solves`, `Ajtai.solution_of_two_openings`, `Ajtai.solution_of_two_openings_narrow` | Binding with the norm bound, section 10 |

The regression theorems are in `tests/Compression/OpeningAssumption.lean`. The table under "The second form was provable outright" lists them.

## Choices made in the Lean statement

- **The hypotheses stay hypotheses.** The shape, conditions (a) and (c) and the densities are premises of the assumption, as in the paper. A protocol or a row outside them makes the assumption true and useless: a theorem that takes the assumption has to prove them to use it (`opening_assumption.no_bad_claim`). Making them conjuncts would let a theorem read them off an unproved proposition.
- **The application relation and the row are parameters.** The paper's extractor tests the application relation at its checkpoint, so the strategy may depend on it. The statement names both before the strategy.
- **The stage densities are asked to be nonnegative.** `Game.StageCostLe` asks nothing of an entry of `es` past the last draw of a path. A negative entry there would make the error negative and the assumption false for every protocol.
- **The seeds-left-out lemma keeps the strategy.** The strategy is fixed before the seeds, so `opening_extraction_pair_of_all_but` cannot replace it on the bad seeds. It asks for the rerun bound at every seed.
- **The bounds are means over the seed.** They say nothing about one seed.

## Open items

None of the following is proved in Lean. Each is labelled with its status in the literature.

**(a) The second commitment after the first coins. Unpublished, unchecked.** The published theorem has one commitment, in the first message. The final proof commits its second table after the verifier has drawn the opened positions and the consistency point. The argued route is a two-checkpoint instance of the paper's generic Theorem 10.17. Definition 10.16 allows a set of checkpoints, and Corollary 10.25 and Proposition 10.44 are the tools. Five hypotheses have to be proved on paper:

1. A first table outside the relation is doomed at the first checkpoint.
2. The first segment is round-by-round sound, with bad sets that read the first table only.
3. Doomed carries from the first checkpoint to the second, for every second table.
4. The second segment is round-by-round sound, and the end condition holds.
5. The commitment binds at both checkpoints, and the shape of the second commitment is fixed by the first message.

Reordering the protocol so that both commitments come first is not available at the size target: the closing lane holds the hash paths at the drawn positions, so the second table depends on the draw.

Lean now states the variant, as `two_checkpoint_opening_assumption` (`Proofs/Compression/Commit/TwoCheckpoint.lean`; DR-050, section 2). **It is not the paper's theorem.** It is an extension of Theorem 10.45 that needs a cryptographer's review, and the five hypotheses above are still unproved on paper. It holds at trivial numbers (Lean, `two_checkpoint_opening_assumption_one`). It fails for a toy protocol with one path whose opening argument accepts everything (Lean, `accepting_not_two_checkpoint_assumption`); that lemma is not about the direct close. On the direct close the refutation is conditional on a family whose accepted paths fail the ideal check (Lean, `direct_close_opening_false_of_failed`; DR-050, section 6).

**(b) A conclusion that reads the accepted path. Unpublished, unchecked.** The final proof's conclusion reads the accepted path: which positions were opened and at which point the tables were checked. The published theorem concludes a relation on the statement. A path-level variant is needed. The earlier Lean statement was deleted, because it had no kernel term. The statement of DR-050, `checkpoint_extraction_pair` inside `two_checkpoint_opening_assumption`, names its strategy (`PathExtractor`) and carries the kernel term, as `opening_extraction_pair` does. Its conclusion is that the strategy's tables explain the accepted path (`Committed.PathExplained`). Nobody has written the proof.

**(c) The spot check's bad set. Unpublished, unchecked.** The bad set of the spot check reads a declared word that no commitment binds. Committing the word would cost a table of `2^30` cells. The chosen direction is a variant whose bits read the prover's query log at the checkpoint. That variant is not yet designed.

**(d) The opening verifier is not a Lean object. Unpublished, unchecked.** The opening argument for the final proof is the field `argue` of the protocol's close, a parameter. The assumption says something only for the argument and the row that a statement names, and nothing checks that the argument proves the row (section 9).

**(e) The Module-SIS inventory is not written. Unpublished, unchecked.** The schedule for `2^29` cells is not fixed, so the list of Module-SIS instances inside the opening argument does not exist. The tree's Module-SIS experiment has rank 17 and width `2^19`, and it matches none of those instances.

**(f) The reduction to Module-SIS has no statement. Unpublished, unchecked.** `δ` is an assumption of its own. The earlier statements of hardness for machines and of the reduction were deleted: the solver's profile was free, so hardness at a profile with no machine was true at a negative bound and the reduction was false for every protocol with a prover. An honest statement ties the solver's profile to the prover's profile, `n` and `tree` by equation (200), and asks for a nonnegative bound. That needs the strategy as a machine, with its expected running time, which Lean does not have.

**(g) The committed instance is coarse. Unpublished, unchecked.** In `DirectCloseCoin.committed` the ideal check is the whole of the game's argument on the two tables. In the committed game those moves are inside `argue`. The protocol is not in the published shape, so the assumption is vacuous for it (Lean, `DirectCloseCoin.committedFirst_assumption_vacuous`). The fine-grained protocol, with the argument's rounds as moves of the tree, is `DirectCloseCoin.fine` (DR-050, section 1). It has two checkpoints: it is in the shape `InShapeAt 1` and not in the published shape (Lean, `DirectCloseCoin.fine_inShapeAt`, `DirectCloseCoin.fine_not_inShape`). So `opening_assumption` is vacuous for it too, and the theorem of the final proof, `direct_close_final_composition`, takes the two-checkpoint variant of item (a) and not this record's assumption.

**(h) The extractor is not a Lean object. Published, not formalised.** The strategy of the assumption is a free parameter (section 3). Defining the tree extractor of Theorem 10.17 for the checkpoint structure of Theorem 10.45 as a `Committed.Extractor` would make the assumption a statement about a fixed algorithm. It needs the opening verifier of item (d) first.

**(i) The codes are not definitions. Unpublished, unchecked.** The class of provers takes its codes as a parameter (section 7). Whether codes alone can empty the class at an inhabited profile is not settled in Lean.

## Rejected options

- **Prove it from Module-SIS in Lean.** Rejected on cost. It means formalising the opening argument, its verifier, the paper's extractor and its running time.
- **Keep the free-type hypothesis, or an earlier form of this record.** Rejected: see Problem.
- **An extractor under an existential quantifier.** Rejected: the second form. A function of Lean chosen after the prover is not an algorithm.
- **Assert that the class has a stated accepting prover.** This would also stop an empty class from discharging the kernel bound. Rejected: it adds a fact about machines to an unproved proposition, and the kernel term as a function of the profile is closer to equation (200).
- **The online form.** ePrint 2025/902, Theorem 7.1, gives state-restoration soundness with a tail term `ℓ/N` (Lemmas 5.5 and 5.8). It is not the theorem of the opening argument that the final proof uses.

## References

- ePrint 2026/1983, revision of 2026-11-23: Theorem 10.45 with conditions (a) to (c) and equations (208) and (209), equation (200), Theorem 10.46, Corollary 10.49, Definition 10.15, Definition 10.16, Theorem 10.17, Corollary 10.25, Proposition 10.44.
- ePrint 2025/902: Theorem 7.1, Lemmas 5.5 and 5.8.
- DR-028, DR-041, DR-044, DR-045.
