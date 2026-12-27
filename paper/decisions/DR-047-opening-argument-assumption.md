# DR-047: One assumption on the opening argument, about a defined game

Status: **Proposed**, 2026-12-27, pending the owner's acceptance and cryptographic review. Nothing here is implemented in Rust. Lean defines the committed game and states the assumption about it. No theorem takes the assumption as a hypothesis yet: the theorems of DR-045 still take the earlier forms, and moving them is the next change. The record concerns the final proof of the two-slot scheme, variant R of DR-041 with the direct close of DR-044 and DR-045, which is outside deployed v1 (DR-027 governs v1).

The record marks where each claim comes from. "Lean" means the named declaration in `formal/` proves it. "Literature" means the cited paper states it and Lean does not. "Argued" means this record derives it and nothing checks it.

## Summary

The final proof commits to two tables with a lattice commitment and proves claims about them with an opening argument. The Lean theorems of DR-045 are about the ideal game, in which the prover sends the tables themselves. They reach the real protocol through a hypothesis on the opening argument.

That hypothesis was about nothing. It quantified over a type of real provers that no file defines and a function that gives each one a winning probability. Nobody could instantiate it, and a trivial choice of the type satisfies it.

This record replaces it by one open proposition, `opening_argument_restoration`, about a defined game.

| | |
|---|---|
| The protocol | `Compression.CommitProtocol`: any number of messages that hold a table, interleaved with the verifier's draws (Lean) |
| Its two games | `CommitProtocol.ideal`, where tables are the messages, and `CommitProtocol.real`, where commitments are the messages and the opening argument runs last (Lean) |
| The assumption | `opening_argument_restoration`: every bounded prover of the committed game has a bounded prover of the ideal game that wins as often, up to an error, or outputs a Module-SIS solution (assumed) |
| The direct close | `DirectCloseCoin.game` is the ideal game of `DirectCloseCoin.committed` (Lean, `DirectCloseCoin.game_eq_ideal`) |
| The commitment | The rank-17 Ajtai map over the v1 ring. Two different openings within a norm bound give a Module-SIS solution (Lean, `Ajtai.solves_of_two_openings`, `Ajtai.solution_of_two_openings`) |
| Not in the literature | The second table is committed after the first coins. The published theorem has every commitment in the first message |
| Still a parameter | The verifier of the opening argument for the final proof is not defined in Lean |

## Problem

- **The hypothesis had a free type.** `Game.OpeningKnowledge`, `OracleOpeningKnowledge`, `RestoreKnowledge`, `OracleRestoreKnowledge` and `LiftedOpeningKnowledge` each take a type `Real` and a function from `Real` to the real numbers that gives each element a winning probability, and say that every element of `Real` has an ideal prover that wins as often. `Real` is the type of provers "with Akita's openings". No file defines it.
- **It was never instantiated.** No theorem supplies a `Real` that is a prover of a protocol. Every theorem that takes the hypothesis is a statement about whatever type its caller picks.
- **A degenerate type satisfies it.** With an empty `Real`, or with a winning probability that is constantly zero, the hypothesis holds and says nothing.
- **It named no class of adversaries.** It had no bound on the real prover's machine, no seed, and no statement of what the ideal prover may cost.

## Decision

### 1. The protocol and its two games

A `CommitProtocol` is a tree with three kinds of node (Lean, `Spec/Compression/Commit/Protocol.lean`).

- **A message.** In the ideal game the prover sends a table. In the committed game it sends the table's clear part and a commitment to the table. The protocol continues by the clear part alone, so both games have the same moves in the same order.
- **A draw.** The verifier draws coins. In the ideal game the draw has a bad set, a function of the tables sent so far. In the committed game it has none.
- **The close.** In the ideal game the verifier runs a check on the tables. In the committed game it runs the opening argument on the key and the commitments. The close also fixes the verifier's view: the coins and the clear parts on the path.

Any number of messages and draws may alternate. A message with no hidden part has its table as its clear part.

### 2. The assumption

`opening_argument_restoration` (Lean statement, `Proofs/Compression/Commit/Restoration.lean`; assumed, not proved) is about the state-restoration experiments of the two games. A state-restoration prover asks the random oracle, restores the verifier at any earlier position to redraw its coins, and at the end names one path. This is the model of the Fiat–Shamir transform.

Fixed first: a protocol and a commitment key for each 32-byte seed, the oracle, the predicate that says what a Module-SIS solution for a key is, two machine profiles `attack` and `extract`, the ideal prover's budgets, and the error `ε`.

The class of adversaries. A committed prover is a family of state-restoration provers of the committed game, one for each seed and each random tape. One machine within the profile `attack` computes the whole family: given the seed, the tape and what the prover has read so far, it prints the next move (`Restorer.Computes`). Every prover of the family asks at most `m` queries and makes at most `n` restorations.

The proposition. For every such family there is a family of state-restoration provers of the ideal game, computed by one machine within `extract`, with at most `qs m n` queries and `rs m n` restorations, such that for every event `W`:

> the mean over the seed and the tape of "the committed verifier accepts and `W` holds" is at most the mean of "the ideal verifier accepts and `W` holds, or the ideal prover's output holds a Module-SIS solution for the seed's key", plus `ε n m`.

The ideal family is chosen before `W`.

### 3. What the event may read

`W` reads the seed, the oracle, the prover's output and the verifier's view. It does not read the prover's queries. The two provers are different programs and ask different queries, so an event about the queries of one says nothing about the other.

DR-045's extraction event reads queries. It is bounded on the ideal family instead, which is a family of provers of the ideal game like any other. `opening_argument_restoration.transfer_split` (Lean) is that composition: a bound for the ideal verifier's event in terms of a quantity that may read the ideal prover's queries, a bound on the mean of that quantity, and a bound on finding a solution give a bound for every committed prover of the class. For the direct close, `DirectCloseCoin.ideal_no_run` (Lean) gives the first of the three from DR-045's theorem for every prover.

### 4. The commitment

At v1 the commit map is `Ajtai.commit`, the product of a rank-17 key over `F_q[X]/(X^64 + 1)` with the table (Lean, `Proofs/Compression/Commit/Ajtai.lean`). A solution is a nonzero kernel vector within a norm bound. The bound is part of the predicate: a kernel vector with no bound is found by linear algebra.

- Two different openings of one commitment, each with coefficients at most `B` in absolute value, differ by a solution within `2B`, at every width (Lean, `Ajtai.solves_of_two_openings`).
- At width `2^19` and `2B ≤ 2^24` the difference is a solution of the tree's Module-SIS experiment for the key (Lean, `Ajtai.solution_of_two_openings`, against `Params.ModuleSISGame.solution`). The same holds under the first `n ≤ 2^19` columns of such a key (Lean, `Ajtai.solution_of_two_openings_narrow`).
- That experiment has rank 17, width `2^19` and the bound `2^73` on the sum of squared coefficients. A wider key, another rank, another ring or a larger `B` gives a solution in the first sense only. The matrices inside the opening argument are such instances. Nothing in Lean states their hardness.

### 5. Where the assumption comes from

It is the published knowledge-soundness theorem of the opening argument, recast (Literature): ePrint 2026/1983, revision of 2026-11-23, Theorem 10.46, with the composition Theorem 10.45, the extraction Definitions 10.15 and 10.16, and Theorem 10.17. The paper proves that an extractor obtains the committed tables or a Module-SIS solution from a prover that convinces the verifier. This record states the same as the existence of an ideal state-restoration prover: the ideal prover runs the extractor and sends the tables it finds.

The recasting is argued, not checked. No one has written the proof that the paper's extractor yields a prover of the ideal game within stated budgets.

### 6. One extension that is not in the literature

The published theorem puts every root commitment in the first message. This protocol commits its second table after the first coins: the verifier draws the opened positions and the consistency point between the two tables.

The argued route is a second checkpoint: extract the first table at the first commitment and the second at the second, using the paper's Corollary 10.25 and Proposition 10.44. **Nobody has checked this route.** Until someone does, the assumption for a protocol with a commitment after coins is stronger than what is published.

### 7. An open restriction

The paper extracts for a relation on the statement. The final proof's conclusion depends on the verifier's coins: which positions were opened and at which point the tables were checked. The proposition lets `W` read the view, coins included, which the published statement does not cover.

A second gap is in Lean. DR-045's event for "accepted with valid certificates" asks that the claim in the prover's output equals the clear claim of the two tables. That claim holds the tables' content, so it is not a function of the verifier's view and cannot be `W`. To use the theorem, the ideal prover's output has to be rebuilt from the path it names. That step is not written.

### 8. What is still a parameter

The opening argument is the field `argue` of the protocol's close, a public-coin game on the key, the commitments and the view. **The verifier of the opening argument for the final proof is not defined in Lean.** The clear parts and the commit maps of the direct close's protocol are parameters too (`DirectCloseCoin.committed`). So the proposition is about a protocol parameter until that verifier is defined, and it says something only for the argument that a statement names: it is false for an argument that accepts everything (Lean, `opening_argument_restoration_accepting_false`).

In `DirectCloseCoin.committed` the ideal check is the whole of the game's argument on the two tables, from the mixing challenge to the last sum-check. In the committed game those moves are inside `argue`. A finer protocol, with the sum-check rounds as moves of the tree, is expressible and is not written.

### 9. Rejected options

- **Prove it from Module-SIS in Lean.** Rejected on cost. It means formalising the opening argument, its verifier, the extractor of the cited theorems and its running time.
- **Keep the free-type hypothesis.** Rejected: see Problem.
- **Let `W` read the queries.** Rejected: see section 3.

An alternative route exists and is not taken (Literature): ePrint 2025/902, Theorem 7.1, proves state-restoration soundness for a scheme that commits in every round, which covers a commitment after coins directly. The sizes available for it at the final proof's `2^29` cells are asymptotic estimates.

## What Lean proves

Every name is a declaration in `formal/`. All are audited in `tests/Meta/OpeningArgumentAxioms.lean`.

| Declaration | What it says |
|---|---|
| `opening_argument_restoration.transfer` | Under the assumption, a bound `δ` for every ideal family within the extraction profile and the budgets bounds every committed family of the class by `δ + ε` |
| `opening_argument_restoration.transfer_split` | The same with the ideal bound in three parts, one of which may read the ideal prover's queries |
| `opening_argument_restoration.mono` | It passes to a larger error |
| `opening_argument_restoration_one`, `opening_argument_restoration_one_exists` | It holds at `ε = 1`, at some extraction profile |
| `opening_argument_restoration_of_all_but` | If every prover of the class wins at most `δ` outside a set of bad seeds, it holds at `δ` plus the bad seeds' share of the `2^256` seeds. A break hardwired for one seed costs `2^-256` |
| `opening_argument_restoration_false_of_family` | One family of the class above `δ + ε`, where `δ` bounds every ideal family, refutes it |
| `opening_argument_restoration_accepting_false` | It is false at every error below 1 for an opening argument that accepts everything |
| `opening_argument_class_inhabited` | Every family of committed provers is computed within some profile |
| `Restorer.prob_erase_le_mapGame`, `Restorer.prob_erase_le_mapTo` | A prover of a game has, in the game with its results relabelled, an event of the relabelled result at least as often |
| `DirectCloseCoin.game_eq_ideal` | `DirectCloseCoin.game` is the ideal game of `DirectCloseCoin.committed`, with the view dropped, for every choice of the clear parts, the commitments and the opening argument |
| `DirectCloseCoin.ideal_no_run` | DR-045's bound for every prover, for a prover of that ideal game |
| `Ajtai.solves_of_two_openings`, `Ajtai.solution_of_solves`, `Ajtai.solution_of_two_openings`, `Ajtai.solution_of_two_openings_narrow` | Binding with the norm bound, section 4 |

## What is not proved

1. **The assumption**, for any error below 1 and any pair of profiles.
2. **The recasting** of the published theorem as an ideal prover (section 5).
3. **The second checkpoint** (section 6).
4. **The statement that depends on coins** (section 7).
5. **The opening argument's verifier** is not defined (section 8).
6. **No theorem takes the assumption yet.** The theorems that take the earlier forms are unchanged. `opening_argument_restoration` is exported with the open security obligations (`Claims/Security/Open/Security.lean`) and is a hypothesis of nothing.
7. **The step from the view to DR-045's event** (section 7, second paragraph), and that the ideal family, carried to `DirectCloseCoin.game`, is computed within a profile at that game's codes.
8. **Hardness of Module-SIS** for any key, and for the instances inside the opening argument in any form.
9. **A profile below a table.** A profile whose control holds a table over the seeds computes every family, so the assumption is expected false at such an attack profile. No theorem says at which profiles it holds.

## References

- ePrint 2026/1983, revision of 2026-11-23: Theorem 10.46, Theorem 10.45, Definitions 10.15 and 10.16, Theorem 10.17, Corollary 10.25, Proposition 10.44. Theorem 3.10 of the same paper is the generic special-soundness lemma and is not the scheme's theorem.
- ePrint 2025/902: Theorem 7.1.
- DR-028, DR-044, DR-045.
