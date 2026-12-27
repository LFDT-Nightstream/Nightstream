# DR-047: One assumption on the opening argument, in the shape the paper proves

Status: **Proposed**, 2026-12-27, pending the owner's acceptance and cryptographic review. Nothing here is implemented in Rust. Lean defines the committed game and the extraction experiment and states the assumption about them. No theorem takes the assumption as a hypothesis yet: the theorems of DR-045 still take the earlier forms. The record concerns the final proof of the two-slot scheme, variant R of DR-041 with the direct close of DR-044 and DR-045, which is outside deployed v1 (DR-027 governs v1).

The record marks where each claim comes from. "Lean" means the named declaration in `formal/` proves it. "Literature" means the cited paper states it and Lean does not. "Argued" means this record derives it and nothing checks it.

## Summary

The final proof commits to tables with a lattice commitment and proves claims about them with an opening argument. The Lean theorems of DR-045 are about the ideal game, in which the prover sends the tables themselves. They reach the real protocol through an assumption on the opening argument.

This record states that assumption as `opening_assumption`. It has the shape of the published theorem: an extractor that reruns the prover a bounded number of times in expectation, together with a bound on how often that extractor returns a Module-SIS solution.

| | |
|---|---|
| The protocol | `Compression.Committed`: the first message holds the committed table, then a `Compression.CommitProtocol` (Lean) |
| The experiment | `Game.experiment`: the prover runs once, then an extractor with rewinding access (`Game.Rewinder`) reruns it on challenge tables of its choice (Lean definition, after Definition 10.15 of the paper) |
| The assumption | `opening_assumption`: Theorem 10.45 and Theorem 10.46 of the paper for a protocol in the published shape, with the kernel term for provers that a bounded machine computes (assumed) |
| What it gives | `opening_assumption.no_bad_claim`: a bounded prover gets a bad first message accepted with probability at most the error plus the kernel term (Lean) |
| Why two halves | Extraction with no kernel term is true with no error for an extractor that holds a solution (Lean, `opening_extraction_of_solutions`). The kernel term rejects that extractor (Lean, `kernel_of_solutions`) |
| The commitment | The rank-17 Ajtai map over the v1 ring. Two different openings within a norm bound give a Module-SIS solution (Lean, `Ajtai.solves_of_two_openings`, `Ajtai.solution_of_two_openings`) |
| Not covered | The direct close's protocol is not in the published shape (Lean, `DirectCloseCoin.committedFirst_not_inShape`). Seven items are open, listed below |

## Problem

### The first hypothesis had a free type

`Game.OpeningKnowledge`, `OracleOpeningKnowledge`, `RestoreKnowledge`, `OracleRestoreKnowledge` and `LiftedOpeningKnowledge` each take a type of real provers that no file defines and a function that gives each one a winning probability. An empty type satisfies them. Their callers still take them.

### The earlier form of this record was dropped

The previous revision of this record replaced those hypotheses by one proposition about two defined games. It said that every bounded prover of the committed game has a bounded prover of the ideal game that wins as often, up to an error, or outputs a Module-SIS solution. A review found three faults.

- **A table satisfies it.** The ideal prover was a tree for each seed. A tree can hold a solution for each seed's key and output it. Then the proposition holds with no error and says nothing about the opening argument.
- **A seed-dependent encoding satisfies it.** The codes by which a machine reads and writes moves were free parameters. A decoder chosen with the seed can read any string as a solution.
- **It asked for more than the paper proves.** It asked for an online extractor: an ideal prover that plays the ideal game move by move, within worst-case budgets on its queries and restorations. The paper's extractor rewinds, and the paper bounds its expected number of reruns, not the worst case (Literature: ePrint 2026/1983, Theorem 10.17). The online form is published only with a tail term `ℓ/N` (Literature: ePrint 2025/902, Theorem 7.1, with Lemmas 5.5 and 5.8).

The proposition and every lemma about it are deleted from Lean.

## Decision

### 1. The protocol

A `Compression.Committed` protocol has a first message that holds a table, and then a `Compression.CommitProtocol` chosen by the clear part of that message (Lean, `Spec/Compression/Commit/Protocol.lean`).

- **The committed game.** The prover sends the clear part of the table and a commitment to the table. The verifier's draws and the later messages follow. The opening argument runs last (`Committed.real`).
- **The ideal game.** After the first message, the game is played on a candidate table (`Committed.idealAt`). Each draw has a bad set, which is a function of the tables.

The published theorem is about a narrower shape, `Committed.InShape`: after the first message, every message is its own clear part, and the ideal check is a test with no move. In that shape the node of the ideal game that a public transcript reaches depends only on the transcript and the first table (Literature: ePrint 2026/1983, Definition 10.16).

### 2. The experiment

A state-restoration prover asks the random oracle, restores the verifier at any earlier position to get coins there, and at the end names one path. This is the model of the Fiat-Shamir transform.

The extraction experiment (Lean definition, `Proofs/Compression/Commit/Rewind.lean`) runs the prover once. An extractor then reads that run. The extractor may flip coins of its own, and may rerun the prover on a challenge table that it chooses: a list of answers to the prover's first restorations, after which the coins are new. The experiment counts the reruns.

Two choices make the experiment the paper's.

- **The oracle is a table.** A position that the prover restores twice gets the same coins both times. The tree's older experiment, `Restorer.erase`, draws new coins the second time. The run on a table, `Restorer.replay`, keeps the answer at each position. It is defined for every prover, so no class of provers is restricted. It equals the older experiment for the prover that skips its repeated restorations (Lean, `Restorer.replay_memo`, `Restorer.prob_replay`), and for the prover itself when it restores each position once (Lean, `Restorer.prob_replay_of_fresh`).
- **The final path is read by position.** The verifier accepts a path when every draw on it was answered at that position with the coins on the path (Lean definition, `Game.follow`). The older reading compares nodes, so it treats two positions with equal nodes as one. It accepts at least as often (Lean, `Game.follow_walk`, `Committed.prob_accepted_view_le`).

### 3. The assumption

`opening_assumption` (Lean statement, `Proofs/Compression/Commit/Extraction.lean`; assumed, not proved) is stated for a protocol, an oracle, a commitment key for each 32-byte seed, a predicate that says what a solution for a key is, and the numbers of the opening argument: the size `tree` of its tree of transcripts, its interactive error `εopen`, and the loss `δsetup` of its setup.

It has three hypotheses about the protocol.

1. The protocol is in the published shape (`Committed.InShape`).
2. A first message and a table outside the application relation are doomed: from there, no path of the ideal game that avoids the bad sets is accepted (`Committed.SegmentSound`). The tree proves this hypothesis from an `Avoids` theorem of its ideal game (Lean, `Committed.SegmentSound.of_avoids`).
3. The draws of the ideal game have stage densities `es`, none negative (`Game.StageCostLe`).

Its conclusion is `opening_extraction_pair`. For every family of state-restoration provers with at most `n` restorations, one family of extractors does all three of the following.

- It reruns the prover at most `2 (n + 2) tree` times in expectation.
- It fails with probability at most `(n + 1) (εopen + ∑ es) + δsetup`. To fail means that the verifier accepts and the extractor returns neither a relaxed opening of the first commitment whose table has the application relation, nor a solution for the seed's key.
- If one machine within a stated profile computes the family of provers, the extractor returns a solution with probability at most `δ n`.

The first two bounds hold for every prover, with no bound on its machine, as in the paper. The third is for bounded provers only: in the paper that term is the advantage of a Module-SIS algorithm that runs the prover.

All probabilities are means over the seed, the prover's tape, the oracle and the coins.

### 4. Why the kernel term is part of the proposition

Without the third bound, the proposition is true for a useless reason. If every key has a solution, the extractor that returns the solution never fails and never reruns (Lean, `opening_extraction_of_solutions`). An Ajtai key always has unbounded kernel vectors, and a solution predicate that forgets the norm bound makes this extractor available.

With the third bound, that extractor is rejected: it returns a solution with probability 1 (Lean, `kernel_of_solutions`). So `δ` carries the Module-SIS assumption. Lean assumes `δ`. Lean does not derive it from Module-SIS hardness (open item (f)).

### 5. The class of provers

The class is a definition, `Committed.machineClass`: the families that one machine within the profile `attack` computes from the seed and the tape (`Restorer.Computes`).

One part is still a parameter: the codes by which the machine reads its view and writes its moves. The tree has no encoding of the positions of a game that is a definition, for this game or any other. Until the codes of a protocol's messages are defined, a statement over the class names its codes. Every family is in the class at some profile (Lean, `Committed.machineClass_exists`), so the class is not empty, and a profile large enough to hold a table over the seeds admits every family.

### 6. What the extractor returns

The extractor returns a relaxed opening (`Committed.Relaxed`), not the table that an honest committer holds. The paper's extractor reaches an opening in the relaxed relation of the commitment, which has the slack of the extraction (Literature: ePrint 2026/1983, Theorem 10.46). The table is read from the relaxed opening. The relaxed relation is a parameter, and a statement names it. `Committed.Relaxed.exact` is the relation with no slack.

### 7. The commitment

At v1 the commit map is `Ajtai.commit`, the product of a rank-17 key over `F_q[X]/(X^64 + 1)` with the table (Lean, `Proofs/Compression/Commit/Ajtai.lean`). A solution is a nonzero kernel vector within a norm bound. The bound is part of the predicate (`Ajtai.Solves`).

- Two different openings of one commitment, each with coefficients at most `B` in absolute value, differ by a solution within `2B`, at every width (Lean, `Ajtai.solves_of_two_openings`).
- At width `2^19` and `2B ≤ 2^24` the difference is a solution of the tree's Module-SIS experiment for the key (Lean, `Ajtai.solution_of_two_openings`, against `Params.ModuleSISGame.solution`). The same holds under the first `n ≤ 2^19` columns of such a key (Lean, `Ajtai.solution_of_two_openings_narrow`).

### 8. Where the assumption comes from

It is the knowledge-soundness theorem of the opening argument (Literature): ePrint 2026/1983, revision of 2026-11-23, Theorem 10.46, with the composition Theorem 10.45, the extraction experiment of Definition 10.15, the checkpoints of Definition 10.16, and the generic Theorem 10.17.

Lean's statement is a transcription and nobody has checked it against the paper line by line. The formulas `2 (n + 2) tree` and `(n + 1) (εopen + ∑ es) + δsetup` are the paper's bounds as this record reads them (Argued).

## What Lean proves

Every name is a declaration in `formal/`. All theorems are audited in `tests/Meta/OpeningArgumentAxioms.lean`.

| Declaration | What it says |
|---|---|
| `opening_extraction_pair.sound` | The pair gives soundness at the sum of the error and the kernel term (`opening_sound`): a bounded prover gets accepted a first message that no relaxed opening explains with at most that probability |
| `opening_sound.bad_claim`, `opening_assumption.no_bad_claim` | The composition that soundness consumes. If the ideal game avoids "accepted with a bad first message", a bounded prover gets a bad first message accepted with probability at most `(n + 1) (εopen + ∑ es) + δsetup + δ n` |
| `opening_extraction_of_solutions`, `kernel_of_solutions` | Section 4: extraction alone is true through a solver, and the kernel term rejects the solver |
| `accepting_not_sound`, `accepting_not_pair`, `accepting_not_assumption`, `accepting_not_assumption_exists` | Each proposition is false for an opening argument that accepts everything, for every relaxed relation and every solution predicate, when the numbers sum to less than 1 |
| `opening_extraction_pair_one`, `opening_assumption_one` | The pair holds at the error 1, and the assumption holds when `δsetup` is at least 1. So the content is in the numbers |
| `opening_extraction_pair.mono` | The pair passes to larger numbers |
| `opening_extraction_pair_of_all_but` | If the three bounds hold at every seed outside a set, the pair holds with that set's share of the `2^256` seeds added to the error. A break hardwired for one seed costs `2^-256` |
| `Committed.machineClass_exists` | Every family of provers is in the class at some profile |
| `Restorer.replay_memo`, `Restorer.prob_replay`, `Restorer.prob_replay_of_fresh`, `Restorer.fresh_memo`, `Restorer.atMost_memo` | Section 2: the run on a table is the older experiment of the prover that skips its repeated restorations |
| `Game.follow_walk`, `Committed.prob_accepted_view_le` | Section 2: the older reading of the final path accepts at least as often |
| `DirectCloseCoin.game_eq_ideal` | `DirectCloseCoin.game` is the ideal game of `DirectCloseCoin.committed`, with the view dropped |
| `DirectCloseCoin.committedFirst_not_inShape` | That protocol is not in the published shape: its ideal check is the whole argument, which starts with a draw |
| `Ajtai.solves_of_two_openings`, `Ajtai.solution_of_solves`, `Ajtai.solution_of_two_openings`, `Ajtai.solution_of_two_openings_narrow` | Binding with the norm bound, section 7 |

Three statements are definitions only. No theorem proves them and no theorem takes them: `inventory_sis_hard`, `reduction_to_sis` and `opening_extraction_path`.

## Choices made in the Lean statement

- **The stage densities are asked to be nonnegative.** `Game.StageCostLe` asks nothing of an entry of `es` past the last draw of a path. A negative entry there would make the error negative and the assumption false for every protocol.
- **The reduction is stated with the extractor inside.** The statement "every extractor with few expected reruns rarely returns a solution" is false: an extractor is a tree for each seed, and the tree that returns the seed's solution reruns nothing (Lean, `kernel_of_solutions`). The tree has no class of extractors that a machine computes. So `reduction_to_sis` says that Module-SIS hardness gives the whole assumption with the kernel term `δ + slack n`. It cannot yet be separated from the paper's theorem.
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

**(b) A conclusion that reads the accepted path. Unpublished, unchecked.** The final proof's conclusion reads the accepted path: which positions were opened and at which point the tables were checked. The published theorem concludes a relation on the statement. A path-level variant is needed. `opening_extraction_path` states it in Lean. Nobody has written its proof.

**(c) The spot check's bad set. Unpublished, unchecked.** The bad set of the spot check reads a declared word that no commitment binds. Committing the word would cost a table of `2^30` cells. The chosen direction is a variant whose bits read the prover's query log at the checkpoint. That variant is not yet designed.

**(d) The opening verifier is not a Lean object. Unpublished, unchecked.** The opening argument for the final proof is the field `argue` of the protocol's close, a parameter. The assumption says something only for the argument that a statement names (`accepting_not_assumption`).

**(e) The Module-SIS inventory is not written. Unpublished, unchecked.** The schedule for `2^29` cells is not fixed, so the list of Module-SIS instances inside the opening argument does not exist. The tree's Module-SIS experiment has rank 17 and width `2^19`, and it matches none of those instances.

**(f) The reduction to Module-SIS is stated, not proved. Unpublished, unchecked.** `reduction_to_sis` says that hardness for machines within a profile (`inventory_sis_hard`) gives the kernel term. Until it is proved, `δ` is an assumption of its own.

**(g) The committed instance is coarse. Unpublished, unchecked.** In `DirectCloseCoin.committed` the ideal check is the whole of the game's argument on the two tables. In the committed game those moves are inside `argue`. The protocol is not in the published shape (Lean, `DirectCloseCoin.committedFirst_not_inShape`), so the assumption says nothing about it. A fine-grained protocol, with the argument's rounds as moves of the tree, is future work.

## Rejected options

- **Prove it from Module-SIS in Lean.** Rejected on cost. It means formalising the opening argument, its verifier, the paper's extractor and its running time.
- **Keep the free-type hypothesis, or the earlier form of this record.** Rejected: see Problem.
- **The online form.** ePrint 2025/902, Theorem 7.1, gives state-restoration soundness with a tail term `ℓ/N` (Lemmas 5.5 and 5.8). It is not the theorem of the opening argument that the final proof uses.

## References

- ePrint 2026/1983, revision of 2026-11-23: Theorem 10.45, Theorem 10.46, Definition 10.15, Definition 10.16, Theorem 10.17, Corollary 10.25, Proposition 10.44.
- ePrint 2025/902: Theorem 7.1, Lemmas 5.5 and 5.8.
- DR-028, DR-041, DR-044, DR-045.
