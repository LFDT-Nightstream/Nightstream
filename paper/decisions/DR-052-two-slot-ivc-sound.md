# DR-052: The top soundness statement of the two-slot IVC, its security definition and its assumptions

Status: **Proposed**, 2026-12-29, pending cryptographic review. The owner approved the security definition and the assumption ledger and decided the eight choices of section 3. Nothing here is implemented in Rust. The record concerns the final proof of the two-slot scheme, variant R of DR-041 with the direct close of DR-044 and DR-045 and the register of DR-051, which is outside deployed v1 (DR-027 governs v1). **The theorem is conditional. Four of its hypotheses are assumptions that no one has proved, and the fifth says that seven error terms are within a budget for which there is no evidence.** No final proof object exists.

The record marks where each claim comes from. "Lean" means the named declaration in `formal/` proves it. "Assumed" means it is a hypothesis of a Lean theorem. "Computed" means arithmetic on stated numbers. "Measured" means a run that another record reports. "Inferred" means this record derives it and nothing checks it.

## Summary

| Question | Answer |
|---|---|
| What is stated | One theorem, `two_slot_ivc_sound`: a machine within a named profile prints a final proof that the verifier accepts for a statement with no valid run with probability at most `2^−100`, over a uniform seed of 32 bytes and the machine's tape |
| Under what | The bound of the table game, the opening assumption with two checkpoints, the Fiat-Shamir step at fixed Poseidon2, the lift, and that the seven error terms are within the budget of section 4. None is proved |
| For which object | The final verifier of the game on any first table (DR-051, sections 21 and 22), at the v1 sizes, with nine refresh children and a key of `2^20` ring elements |
| What is not a Lean definition | Both commitments, the opening argument, the key, the tags and the decoder. They are the fields of one structure, `Argued.FinalParts`, so a later instantiation is one application |
| What the theorem does not have | Zero knowledge. Quantum adversaries. Any premise about an honest prover |
| Does it say the proof is at most 80,000 B | No. Size is a count beside a measurement (section 9). Section 8 lists fifteen places where the size and the soundness statement describe different objects |
| Is the budget believable | Not shown. Section 6 gives one reason, inferred, to doubt the Fiat-Shamir row at this profile and target |

## 1. The statement

Lean, `formal/tests/V1R/TwoSlotIvcSound.lean`. The same statement is the proposition `V1RTwoSlotIvcSound`, closed by `v1RTwoSlotIvcSound`.

```lean
theorem two_slot_ivc_sound (P : V1FinalParts base circuits B lays words μ s host)
    (X : Argued.Reduction P)
    (table : TableGameSound
      (fun seed => (v1FreeSolved base circuits B lays words μ s host seed).game)
      (v1FreeCodes base circuits B lays words μ s host) X.attackT fieldPermutation X.table)
    (opening : two_checkpoint_opening_assumption P.protocol P.key
      (fun _ : Unit => answer fieldPermutation) X.rel X.Solves X.tree X.εopen X.δsetup X.codes
      X.kernel X.strategy)
    (fs : fiat_shamir_fixed P.protocol P.key P.tag P.cod (answer fieldPermutation)
      (Argued.FinalBad (v1FreeReduced base circuits B lays words μ s host))
      X.codes v1Attack X.attackC v1Restorations X.slack X.fserr)
    (lift : Argued.direct_close_aligned_lift
      (v1FreeReduced base circuits B lays words μ s host) v1Sized P.commit₁ P.commit₂ P.argue
      P.key X.codes (v1FreeCodes base circuits B lays words μ s host) X.strategy X.attackC
      X.attackT v1Restorations X.tableRestorations X.lifterr)
    (budget : (X.terms v1Restorations).Within v1Budget)
    {bits : ℕ → ℕ} (Adv : Run bits) (admitted : v1Attack.Admits bits Adv) :
    evidenceChance 32 Adv (Argued.FinalBreak
      (v1FreeReduced base circuits B lays words μ s host) v1Sized P.commit₁ P.commit₂ P.argue
      P.key P.tag P.cod) ≤ 1 / 2 ^ 100
```

The base list, the two step circuits, the application block, the layouts, the words, the aligned map, the shape and its hosting are universally quantified. The proof is `v1_free_final_composition` at the theorem's numbers, then `bound_le_of_within`. Its axioms are `propext`, `Classical.choice` and `Quot.sound` (Lean, the audit line of the same file).

**What the two structures hold.**

| Structure | Fields | Role |
|---|---|---|
| `Argued.FinalParts` (`V1FinalParts` at v1) | `Key`, `Com₁`, `Com₂`, `commit₁`, `commit₂`, `argue`, `key`, `tag`, `cod` | The parts of the final proof that are not Lean definitions. Nothing is asked of them but that the two commitment types are inhabited |
| `Argued.Reduction` | `codes`, `rel`, `Solves`, `strategy`, `tree`, `attackC`, `attackT`, `tableRestorations`, `kernel`, `table`, `slack`, `fserr`, `εopen`, `δsetup`, `lifterr` | The objects that the four assumed statements name. `Reduction.terms` reads the seven error terms off it as an `ErrorTerms` |

A hypothesis that mentions a field of the reduction is a hypothesis about that field. The theorem holds for every reduction, so whoever claims the four assumptions also names the codes, the strategy, the two inner profiles and the seven numbers.

## 2. The security definition

**The object.** The final proof is a list of elements of `ℤ_q`, printed as 8-byte words (`Argued.FinalBreak` reads the output through `Exec.Duplex.bytesOfElems`). It is for a public statement, a `Claim` that holds a step count, an initial state `z0` and a final state `zn`. Which accumulator kinds are present is the prover's choice in its first message. No theorem makes it a function of the statement (DR-051, section 21).

**The verifier.** One function, `Argued.directCloseFinalVerify`, maps seed, statement and proof string to a verdict. It is `finalVerify` on the committed game of `Argued.finalProtocol`, with every challenge read from a duplex sponge on the fixed Poseidon2 permutation `fieldPermutation`.

| Part | Lean object |
|---|---|
| Rounds and last test of the argument (`v1FreeReduced`, game `v1FreeSolved`) | A definition |
| Decoder of the proof string, both commitments, the key, the tags, the opening argument | Fields of `Argued.FinalParts`. Lean has no verifier of the opening argument |
| Codes of the committed game, relaxed openings, the predicate of a solution, the rewinding strategy | Fields of `Argued.Reduction` |
| Codes of the table game | A definition, `v1FreeCodes` |

**The game.** A seed of 32 bytes is drawn uniformly. The adversary is one machine. It reads the seed and a uniform tape and prints bits. It chooses the statement and the proof after it sees the seed. There is no oracle. The permutation is fixed and never sampled, so the machine asks no query and computes Poseidon2 itself. The adversary wins on the event `Argued.FinalBreak`: its output is the bits of a proof string that the verifier accepts for some statement for which `NoValidRun` holds.

`NoValidRun` says that no list of application witnesses of length `steps − restCount` is a valid run from `z0` that ends in `zn`. Refresh steps run no step of the application. Several step counts give one application count, for example 65 and 66 (TRUST.md, row on variant R). The probability is `evidenceChance 32`, a mean over the seed and the tape. It says nothing about one fixed seed.

**The adversary class.** Every machine `Adv` with `v1Attack.Admits bits Adv`. A `MachineProfile` is three numbers. Its control bounds the size of the machine's finite control. Its tape and time are polynomials that bound the random tape and the expected number of transitions on an input of a given length. The model is Mathlib's `Turing.FinTM2`. The class is classical and it admits lookup tables: control is advice. Section 5 gives the values.

Two more profiles are fields of the reduction and appear in the hypotheses. `attackC` bounds machines that print provers of the committed game and `attackT` those of the table game (`Restorer.Prints`). `v1Restorations` and `tableRestorations` bound the state restorations of those provers (`Restorer.AtMost`). Neither bounds queries, the step count or the attacker's work. No query bound appears in the statement.

**The bound.** `finalBound` is

    slack · ((n + 1) · (εopen + Σ es) + δsetup + kernel + table + lifterr) + fserr

with `es` the 72 stages of `2^−119`: three draws before the argument and 69 of its rounds (Lean, `v1FreeReduced_fits`). The theorem states the conclusion as `≤ 1 / 2 ^ 100`, which is what the budget of section 4 gives.

**Public parameters at the v1 sizes.** "v1" here means the sizes.

| Parameter | Value | Lean name |
|---|---|---|
| Field order `q` | `2^64 − 59` | `Params.v1Modulus` |
| Ring, commitment rank, key | `F_q[X]/(X^64 + 1)`, rank 17, `2^20` ring elements | the indices of `rSteps` |
| Folding cap, expansion | 64 folds, 128 | `Params.TwoSlot.cap`, `Params.TwoSlot.expansion` |
| Children of a refresh | 9 | `nine_children` |
| Challenge field | a draw fits `2^−119` | `v1FreeReduced_fits` |
| Permutation | Poseidon2, rate 12, capacity 4 | `fieldPermutation` |
| Opened positions a kind | 134 | `directClosePositions` |
| Bound on shown depths | each at most 64 | `v1Sized` |
| Main table, first-table blocks | `2^29` cells. One block of `2^26`, two of `2^25`, or one of `2^25` | `AlignedMap` |
| First accumulator, second | from 66 steps, from 4,291 steps | `accumulated_light_iff`, `accumulated_refresh` |
| Canonical codes of the table game | 138 nodes deep, `2^35 + 2^34 + 1091` bits a node | `v1FreeBitCodes_within` |
| Seed | 32 bytes | the `32` of `evidenceChance 32` |

## 3. The eight choices

| # | Choice | Reason |
|---|---|---|
| 1 | No zero knowledge in v1. A limitation | No statement says that a commitment hides, and adding one changes the statement and may change the counted bytes |
| 2 | Classical adversaries only. A limitation | Machines are classical, the extraction rewinds, and the opening argument's Fiat-Shamir analysis is classical. No step carries over as stated |
| 3 | The target is 100 bits: the conclusion is `≤ 2^−100` | The stages are fixed at `72 / 2^119` and are multiplied by the restorations, so 100 bits leaves room for the other terms and a higher target does not (section 4) |
| 4 | The stated milestone is the succinct one. The truncated-table instance is evidence that the statement's shape is not vacuous, and nothing else | In the truncated instance the commitments are the tables, so it is no candidate for the final output |
| 5 | Nine refresh children, key of `2^20` ring elements. The variants with ten children are not in the top statement | Ten children on that key estimate at 120.84 quantum bits, 0.84 above 120, by the computation of section 10. The existing theorems with ten children are left as they are |
| 6 | The opening hypothesis is `two_checkpoint_opening_assumption`. `OpeningKnowledge` is not a premise | `OpeningKnowledge` is the older form and is not a premise of `v1_free_final_composition` |
| 7 | The honest class is separated from the attack class | With one profile for both, a profile wide enough for the honest prover's table is wide enough for a table of any break. The soundness theorem has no honest premise. The honest statements are at profiles of their own (section 7) |
| 8 | The attack profile has a control of `2^64`, and time and tape as the library's polynomials, with the values of section 5 | A control of `2^64` is a nonuniform machine of `2^64` units with any advice of that size |

## 4. The budget

Each number is an assumption with no evidence. No theorem, measurement or published analysis in this repository supports any of them. They were chosen so that the sum fits, and for no other reason.

| Term | Budget | In units `u = 2^−119` | What it is |
|---|---|---|---|
| `slack` | 2 | factor | Factor of the Fiat-Shamir step |
| `fserr` | `2^−101` | 262,144 | Error of the Fiat-Shamir step |
| `εopen` | `2^−113` | 64 | Extraction error of the opening argument |
| `δsetup` | `2^−105` | 16,384 | Setup loss of the opening argument |
| `kernel` | `2^−105` | 16,384 | Kernel term of the opening assumption, at `attackC` and 72 restorations |
| `table` | `2^−104` | 32,768 | Bound of the table game at `tableRestorations` |
| `lifterr` | `2^−105` | 16,384 | Error of the lift |
| stages | `72 / 2^119` | 72 | Proved (`v1FreeReduced_fits`) |
| restorations `n` | 72 | | `v1Restorations`, the count of the honest family (`v1_free_truncated_honest`) |

**The arithmetic** (Lean, `budget_arithmetic`, `v1Budget_bound`, `bound_le_of_within`).

    (n + 1) · (εopen + stages)        = 73 · (64 + 72) u  =   9,928 u
    + δsetup + kernel + table + lifterr = 16,384 + 16,384 + 32,768 + 16,384 u = 81,920 u
    inner sum                                              =  91,848 u
    slack · inner                     = 2 · 91,848 u       = 183,696 u
    + fserr                           = 183,696 + 262,144 u = 445,840 u
    2^−100                                                  = 524,288 u

So the bound at the budget is `445,840 / 2^119`, about `2^−100.23`. `bound_le_of_within` gives `finalBound ≤ 2^−100` for any error terms within the budget with `0 ≤ slack`, and `fiat_shamir_fixed` supplies `1 ≤ slack` and `0 ≤ fserr`.

**The cap on restorations** (Lean, `cap_arithmetic`, `restorations_le_of_target`). The stages are multiplied by `n + 1` and by a factor of at least 1. So with every other term at zero, a bound of at most `2^−100` forces `(n + 1) · 72 ≤ 2^19`, that is `n ≤ 7280`. The theorem takes 72. A statement at more than 7,280 restorations of the committed game's provers cannot have this target at these stages.

## 5. The attack profile

`v1Attack` is a control of `2^64`, and the polynomial `X + 2` for both the tape and the expected number of transitions.

- **Control.** Choice 8.
- **Time.** `X + 2` is the least polynomial at which `Argued.weak_printer_of_floor` applies, so that the class holds a machine that prints an accepted honest proof (`v1Attack_time`, `v1Attack_weak_printer`). The proof of the theorem uses nothing of the time or the tape. Each further unit widens the class and so strengthens the Fiat-Shamir row, which is unproved, and buys nothing that is proved. A transition of a machine with a control of `2^64` runs one statement of the control, which may be long, so the work of a machine in the class is bounded by the product of control and time and not by 258 (inferred from `Turing.FinTM2`; nothing in Lean states it).
- **Tape.** The same polynomial, for the same reason.
- **What this does not settle.** Whether a machine within this profile can read its whole seed, compute Poseidon2 and run an honest prover is not shown. The class is narrow in time by design. Widening it is a change of one definition, and the theorem's proof does not change. The assumptions do: they are then claimed for a larger class.

## 6. The assumption ledger

Rows 1, 2, 5 and 6 and the budget are the hypotheses of the theorem. The other rows are behind them or beside them.

| # | Name | Statement | Status | Evidence | What would discharge it |
|---|---|---|---|---|---|
| 1 | Table-game soundness. Hypothesis `table` | `TableGameSound`. For every family of state-restoration provers of the seed's table game that one machine within `attackT` prints at `v1FreeCodes`, with at most `m` restorations, the mean probability that the game accepts a claim with `NoValidRun` is at most the bound at `m` | Assumed. Proved at the bound 1 only (`tableGameSound_one`, `v1RFreeTableGameTransfer_one`) | On ideal objects only. Game knowledge `queries / 2^119` with ideal openings (`rAlignedFree_sound`). Every prover on Poseidon2 with two terms that are not bounded (`v1RDirectCloseAlignedFreeEvery`). Ideal lane over a uniform permutation below `2^−53` (`v1RDirectCloseAlignedFreeIdealLane`, `v1RDirectCloseAlignedFreeIdealLaneWitness`) | Not provable at a fixed permutation and a fixed profile (DR-050, section 9). Either it is accepted at a named profile and bound, or rows 7 to 9 are closed and joined in one experiment |
| 2 | Opening argument's knowledge, two checkpoints. Hypothesis `opening` | `two_checkpoint_opening_assumption`. For a protocol in `Committed.InShapeAt 1` with stage costs `es`, the named strategy explains every accepted path, up to `(n + 1)(εopen + Σ es) + δsetup` and the kernel term, with at most `2 (n + 2) tree` expected reruns | Assumed. Not a published theorem. It extends ePrint 2026/1983, Theorem 10.45. Proved at `δsetup ≥ 1` (`two_checkpoint_opening_assumption_one`) and for truncated tables at errors 0 (`Argued.truncated_opening`) | False for an argument that accepts everything, on a toy protocol (`accepting_not_two_checkpoint_assumption`). Stage costs proved (`v1FreeReduced_fits`) | A written proof of the five hypotheses of DR-047, item (a), and of the path conclusion, item (b), reviewed by a cryptographer. Then the opening argument and the strategy as Lean definitions |
| 3 | `OpeningKnowledge` for the game | For every real prover there is a strategy against the game with ideal openings that wins the event at most `ε` less often | **Not a premise** (choice 6). Not discharged for any game | With ideal openings the rest is proved (`rAlignedFree_sound`) | Nothing is needed for this theorem |
| 4 | Kernel term, Module-SIS | The term `kernel` inside row 2. `Ajtai.solves_of_two_openings` proves that two openings within `B` give a kernel vector within `2B` | Assumed, at the budget `2^−105`. The term is not derived from Module-SIS and no reduction is stated (DR-047, item (f)). The opening argument's own matrices for a table of `2^29` cells are not listed anywhere (DR-047, item (e)) | `Ajtai.solution_of_two_openings` at rank 17 and width `2^19`, which matches none of the opening argument's instances | A schedule row pinned for `2^29` cells with one precommitted group, its Module-SIS inventory, estimates for each matrix, and a reduction that ties the solver's profile to the prover's |
| 5 | Fiat-Shamir at fixed Poseidon2. Hypothesis `fs` | `fiat_shamir_fixed`. For every machine within `v1Attack` there is a family of provers of the committed game, printed within `attackC`, with at most 72 restorations, and the chance that the final verifier accepts a bad view is at most `slack` times the chance that the committed game does, plus `fserr` | Assumed. A heuristic. It also asserts a printed family, which the proved case does not give | Over a uniform permutation the step is a theorem (`Committed.final_uniform_le_sim`), not composed into the bound. Alone it bounds nothing (`fiat_shamir_fixed_alone`) | Cannot be proved for a fixed permutation. To reduce it, compose over a uniform permutation with the simulator as a printed machine. That needs a closing lane whose rows do not compute the permutation (DR-050, item (c)) |
| 6 | Aligned path lift for succinct commitments. Hypothesis `lift` | `Argued.direct_close_aligned_lift`, which is `aligned_path_lift` at the maps `Argued.fineEmb`. For every printed family of provers of the committed game there is a printed family of provers of the table game with at most `m` restorations whose bad acceptance is at least the strategy's aligned share, less `lifterr`. It gives `explained_path_lift` (`Argued.explained_path_lift_of_direct_close_aligned`) | Assumed. An unfinished proof, not an assumption about a primitive. Proved at error 0 when tables are read off the messages (`aligned_path_lift_reader`, `Argued.truncated_aligned_lift`), which no succinct commitment allows | The structural half is proved (`Argued.fine_explained_aligned`). The statement has no kernel term and a worst-case count of restorations, which a rewinding lift does not fit (DR-050, item (a)) | An online extractor for the first commitment, or a table game whose prover sends the first table later. Probably a restated proposition with a kernel term and an expected-cost class |
| 7 | Collision resistance of the fixed sponges | `two_slot_ideal_sponge_collision`. Every admitted machine prints a collision of one of the five sponges with probability at most `δ`, over a sampled seed | Assumed. Proved at `δ = 1` only. Not a separate premise: row 1 already covers a prover that wins by a collision | Every proved knowledge bound ends in "a valid history or a collision" (`V1RDirectCloseSound`, `v1RDirectCloseAlignedFreeIdealLane`). `CoinCollisionExtracted` on Poseidon2 is not bounded | A number at a named profile, taken as an assumption on Poseidon2 |
| 8 | Ideal step circuits to deployed circuits | The proved bounds use refresh circuits with no verifier block and a final verifier that is given every certificate. The deployed circuits verify a certificate by rows. The gap is the open proposition `two_slot_direct_close_transfer`, and for the game `two_slot_table_game_transfer` | Assumed outright, inside row 1 | A satisfying refresh assignment holds a certificate that verifies on Poseidon2 (`RDeployedSound`). Completeness of the deployed scheme (`V1RComplete`) | A recursion theorem for a circuit that computes the permutation it is modelled on. None is known |
| 9 | Ideal lane's clear checks to the deployed verifier | The ideal lane checks opened paths' hashes in the clear on the permutation. The deployed closing lane hashes them by rows on Poseidon2. `AnchoredExtractionFails` and `CoinCollisionExtracted` for a lift are bounded over a uniform permutation and not on Poseidon2 | Not stated as one proposition for this register, inside row 1 | Over a uniform permutation the first term is below `2^−54` (`rAlignedFreeAnchors_of`). The two halves are two experiments | A statement that joins the Poseidon2 half and the uniform half in one experiment |
| 10 | Honest prover as a machine in a profile | The honest side of `Argued.SeparatedMilestone`: `Argued.HonestSide` at three profiles of its own | **Not a premise of the theorem** (choice 7). Proved at some profiles for truncated tables at the reference block (`v1_free_truncated_honest_side`). Those profiles hold tables with no stated bound | The honest family restores 72 times and asks no query | The honest prover as a computing machine with stated control and time |
| 11 | Joint satisfiability at the budget. Hypothesis `budget`, with rows 1, 2, 5 and 6 | That the four statements hold for one reduction whose seven error terms are within `v1Budget` (`ErrorTerms.Within`) | **Assumed. Not provable with what exists.** It is the content of the theorem's hypotheses taken together | They hold together at errors 1 (`v1_free_final_composition_trivial`), which says nothing | Numbers with evidence for each term |
| 12 | Completeness of the opening argument | `CommitProtocol.ArgueComplete`. Where the ideal check can be won, the argument can be won | Not a premise of the theorem. A field of the honest side. Proved for truncated tables | `v1_free_final_accepts` | The opening argument as a definition with a completeness proof |
| 13 | The declared word's binding | The word is in no committed table. The lift replaces it by the word under the root on the queries asked (`Solved.free_lifted_spotAnchored_at`) | Inside row 1. Proved for the game with the query list. In the game's own knowledge statement the spot-check conjunct binds nothing (`spotChecked_encodedWord`) | `Solved.free_every_prover_at_no_run` | Nothing more for this theorem |
| 14 | An accumulator's content | A digest is the one exported by some satisfied refresh circuit (`IdealScheme.Written`). No statement ties it to a position of the extracted history | Inside row 1. Not stated (DR-051, section 23, item 2) | `walk_accumulated`, `coinClose_settled_trace` | `walk_accumulated` with the history's witness at that step |

**A reason to doubt row 5 at this profile and target** (inferred; nothing checks it). The Fiat-Shamir step at a fixed permutation is exposed to a prover that tries many first messages and keeps one whose challenges suit it. The profile's machines compute Poseidon2 themselves, and the tree's machine for one permutation has a control near `2^36` units (computed from the node counts behind `KeyPoseidon.permutation`; its control is the symbol `KeyPoseidon.permutationCost`, with no numeral in Lean). A control of `2^64` then holds on the order of `2^28` unrolled permutations. If a machine can use them for `2^28` tries at one stage of error between `2^−126` and `2^−119`, its chance is between `2^−98` and `2^−91`, which is above `2^−100`. Whether the time bound of section 5 prevents this is not shown. So the row at `fserr = 2^−101` with a control of `2^64` may be false, and a reviewer should decide between a smaller control, a lower target, or a time bound that is argued to prevent it. A table of breaks does not raise the same doubt: by count a control of `2^64` holds far fewer than the `2^256` seeds (inferred).

**The restorations and a query count** (inferred). In the proved analogue over a uniform permutation the number of restorations grows with the prover's queries. The theorem fixes 72, the honest count, and the cap is 7,280. So the Fiat-Shamir row asks that every machine in the class has a family with at most 72 restorations, with the whole cost of the adversary's search inside `fserr`. That is a strong reading of the heuristic.

## 7. What is shown about vacuity, and what is not

**The milestone with the honest side separated** (Lean, `formal/ProtogaLattice/Proofs/IVC/Scheme/TwoSlotRFinalArguedSeparated.lean`, `formal/tests/V1R/TwoSlotRFinalFreeSeparated.lean`: `Argued.HonestSide`, `Argued.SeparatedMilestone`, `Argued.SeparatedMilestone.sound`, `Argued.SeparatedMilestone.weak_printer`, `Argued.SeparatedMilestone.target_ge_of_forgery`, `Argued.SeparatedMilestone.of_milestone`, `Argued.weak_printer_of_floor`, `Argued.finalHonest_of_accepted`, `V1FreeSeparatedMilestone`, `V1FreeSeparatedMilestone.sound`). `Argued.SeparatedMilestone` is `Argued.DirectCloseFinalMilestone` with its three conjuncts about honest machines moved to three profiles of their own. In place of a machine within the attack profile it asks two inequalities: the attack profile's control is at least the length of one accepted honest proof plus 14, and its time is at least `k + 2`. From these `Argued.weak_printer_of_floor` builds a machine within the attack profile that prints an accepted honest proof at one seed, so its chance is positive and not 1. `Argued.SeparatedMilestone.sound` uses the four statements and the bound and no field of the honest side. `two_slot_ivc_sound_of_separated` is the theorem from the milestone at `v1Attack` with terms within the budget.

**(a) The honest side holds, at profiles of its own** (Lean, `v1_free_truncated_honest_side`, `v1_free_separated_of_truncated`). At the reference block with truncated tables, for every aligned map with a hosted accumulator, there are profiles at which the whole honest side holds with 72 restorations. With the two inequalities on the attack profile, an inhabited class of the committed game, the bound of the table game and the Fiat-Shamir step, and a bound below a target below 1, the truncated instance meets the separated milestone, with the opening assumption and the lift proved at errors 0. This is evidence that the shape of the statement can be met. It is not the succinct object (choice 4). Its honest profiles and its floor have no number: they come from an existence statement, so the instance is not shown to meet the milestone at `v1Attack` in particular.

**(b) Degenerate parts fail** (Lean, `Argued.not_separated_of_rejecting`, `Argued.not_separated_of_breaker`, `v1_free_not_separated_rejectAll`, `v1_free_not_separated_acceptAll`). With the opening argument that rejects everything the separated milestone is false at every profile and every number: its honest side asks an accepted proof. With the opening argument that accepts everything it is false at every attack profile that admits one named machine, which prints an accepted proof of a statement with no valid run at every seed. That machine is a table of one string for each of the `2^256` seeds, so its profile is not `v1Attack`. Two limits follow and are stated here plainly. The soundness theorem alone excludes no parts: with an argument that rejects everything its conclusion holds trivially, and only the milestone's honest side excludes that. And the argument that accepts everything is excluded at `v1Attack` only by the hypotheses being false there, which is expected and is not a theorem.

**(c) Joint satisfiability is the assumption.** That the bound of the table game, the opening assumption, the Fiat-Shamir step and the lift hold for one reduction with error terms within the budget, for the succinct parts, is not proved and cannot be with what exists. Row 1 and row 5 are not provable at a fixed permutation at all. This record does not claim it. It is what a reader accepts or does not.

**The honest prover and the attack class.** No theorem says that an honest prover is a machine within `v1Attack`, beyond the table of one string of `v1Attack_weak_printer`.

## 8. Where size and soundness describe different objects

1. **The first commitment.** In the theorem `commit₁` is any function of the whole first message, declared words included. The count has no commitment outside Akita's part. No statement says that the commitment to the first table and the one Akita opens are one object.
2. **Encodings.** An `η` is one element of the extension in the clear part and four elements of `ℤ_q` on the wire. The step count and the depths are naturals below bounds in the clear part and elements of `ℤ_q` on the wire. The map from the committed protocol's messages to the wire's fields is prose (`rAlignedFreeWire_of_clear` is one half).
3. **No decoder.** `cod` is a parameter. No Lean verifier reads the counted bytes back.
4. **The opening is a number.** `argue` is a parameter, a game with a verdict. Akita's part is the parameter `akita` of the count.
5. **Truncated tables.** The only instance of the milestone has the tables as commitments, each cut at `2^29` cells, and is not succinct.
6. **Which commitment.** DR-047, section 10, and `Ajtai.commit` describe a rank-17 commitment over the ring. Such a commitment is 17 · 64 · 8 = 8,704 B (computed). The measured commitment is 471 B from Akita's own setup. They are different objects.
7. **Which hash draws the opening's challenges.** In the theorem every draw of the committed game, those of the opening argument included, is compiled on the Poseidon2 duplex. The pinned Akita verifier draws its challenges from its own Keccak transcript (default feature `transcript-keccak` at revision `d50f700`), seeded by a session string, and uses grinding nonces. Row 5 does not cover it as stated.
8. **Grinding.** The measured opening holds proof-of-work nonces of up to 1,107 to 1,140 B. The Lean game has no such move and the bound has no term for it.
9. **The measured shape and the Lean map.** The probe opens separate groups, each at its own point. The Lean map is ranges of cells inside one table of `2^29` cells, with the block's table read at the first coordinates of the main point. That one opening of a group gives that value at no further cost is a reading of the interface (DR-051, sections 15 and 16).
10. **The honest table was never opened.** No opening of the honest table of this register is measured, with the trees, the points' cells and the cube cells.
11. **Size is a statement about honest proofs.** The verifier accepts up to 82,740 B. No theorem bounds an honest proof's bytes, and no prover produces these bytes.
12. **The verifier's coefficient.** The last check needs the weights' value on five or four aligned blocks. No closed form is stated. It is time and no byte, and it is not in any cost claim.
13. **Kinds present.** One counted byte carries which kinds have an accumulator. In the theorem it is the prover's choice and nothing ties it to the step count except extraction (`Solved.free_every_prover_at_unplaced`).
14. **Ideal against deployed.** Every probability with a proved number is about ideal step circuits, a uniform permutation and clear path checks. The bytes are for the deployed circuits on Poseidon2.
15. **The Rust verifier that exists.** `compress/verifier.rs` checks the v1 final argument with three polynomials, the key, `W` and `V`. No Rust implements the direct close, its two-table last check or its codec. Of the pinned Akita verifier, the profile and schedule checks, the descriptor binding, the grinding check, and the root and suffix were read for this list; its stages below those were not, and nothing here is verified beyond that point.

## 9. Measurements behind the 80,000 B claim

These are not assumptions of the theorem. All are measured on synthetic tables, on the probe branch `nico/direct-close-size-probe` at `d82969ba`, 2026-12-28. The totals are those of DR-051, sections 16 and 21. The sample counts are from the measurement's own report, which is not in this repository. None is a run of the protocol.

| Quantity | Value | Samples | Label |
|---|---|---|---|
| Akita's part, final `2^29`, one precommitted table of `2^25` | 75,396 to 75,528 B, median 75,465 | 110 | Measured, synthetic tables |
| Akita's part, one precommitted table of `2^26` | 75,612 to 75,741 B | 60 | Measured, synthetic tables |
| Akita's part, one group of two tables of `2^25` | 75,585 to 75,704 B | 20 | Measured, synthetic tables |
| Each commitment | 471 B, plus 8 B of length | every run | Measured |
| Bytes outside Akita's part | 4,062, 4,078 and 3,774 B on the three maps | none | A count, proved as a count (`rAlignedFree_output`) |
| Frame, 21 B and 16 B a committed table | by analogy with an existing codec | none | Inferred. No codec for two commitments exists |
| Totals | 79,674 to 79,803 B, 79,663 to 79,782 B, 79,170 to 79,302 B | as above | Count plus measurement (`alignedFree_at_measurement`) |
| Verifier's bound on the opening | 77,704 B and 77,479 B. Totals of 82,724, 82,740 and 82,211 B | none | Computed. The format admits them (`alignedMap_format_bound`, one byte less there) |

The worst margin with both accumulators is 197 B. The seed-to-seed standard deviation is about 28 B. No tail was sampled and no retry was tested.

**A later measurement with a real witness, 2026-12-29** (measured, on the throwaway branches `nico/real-final-proof-probe` at `20347687` and `nico/real-final-proof-export` at `fed43c79`; the report is not in this repository). The opening is run on the three Lean maps with the witness of the captured `authorized_amount.create()` in the light kind's 65 step slots, 20.5% of the cells, 30 seeds a map, every sample accepted by the opening's upstream verifier.

| Map | Akita's part, min / median / max | Counted outside | Total, min / median / max | Worst margin | Over 80,000 B |
|---|---|---|---|---|---|
| Both accumulators, one table of `2^26` | 75,606 / 75,670 / 75,726 B | 4,062 B | 79,668 / 79,732 / 79,788 B | 212 B | 0 of 30 |
| Both accumulators, two tables of `2^25` | 75,575 / 75,667 / 75,743 B | 4,078 B | 79,653 / 79,745 / 79,821 B | 179 B | 0 of 30 |
| One accumulator, one table of `2^25` | 75,391 / 75,456 / 75,525 B | 3,774 B | 79,165 / 79,230 / 79,299 B | 701 B | 0 of 30 |

- **Each total is a sum of a measured opening and a Lean count. It is not the length of an object.** No Rust produces the counted bytes.
- **No final proof past the first refresh exists.** Rust has no two-slot scheme: no refresh step, no certificate, and a run stops at 64 steps. The largest real final proof is that of the captured create, one step, no accumulator: 75,392 B, the same bytes in two processes, accepted (measured).
- **Layout.** On paired seeds the two-table opening minus the one-table opening is −5 B, standard error 9 B. The choice is one table of `2^26` cells.
- **Presence byte.** On the two-slot schedule each accumulator's presence is a function of the step count, with thresholds 66 and 4,291 (measured by a test). The byte stays until Lean proves that an honest run has no accumulator before its threshold.
- **Mutation.** 0 accepted of 23,149 sampled mutants, 5,039 on the real one-step proof and 18,110 on three openings, and 0 of 149,440 in a pass over every byte of one opening (measured). No Lean decoder ran on these bytes, since none exists.

## 10. Module-SIS estimates of the folding commitment

**Computed with the textbook formula, not with the community lattice estimator.** The numbers are core-SVP bits from the standard block-size formula in double precision, with the ℓ∞ bound converted to ℓ2 over the full key width. No external software was run. They are estimates of a model and no proof of hardness.

| Instance (rank 17, `q = 2^64 − 59`, ring degree 64, ℓ∞ bound) | Key width | Classical core-SVP bits | Quantum core-SVP bits |
|---|---|---|---|
| One slot, chain bound 16,777,216 | `2^19` | 151.26 | 137.27 |
| Two slots, 9 children, refresh node 18,465,792 | `2^19` | 149.80 | 135.94 |
| **Two slots, 9 children, refresh node 18,465,792** | **`2^20`** | **144.25** | **130.91** |
| Two slots, 10 children, refresh node 38,621,184 | `2^19` | 138.12 | 125.35 |
| Two slots, 10 children, refresh node 38,621,184 | `2^20` | 133.15 | 120.84 |

The row in bold is the instance of choice 5. The refresh node's bound is the largest norm of a run (Lean, `Params.TwoSlot.nodes_nine`, `Params.TwoSlot.lightNode_le_refreshNode`). DR-041 records 130.65 quantum bits for the same instance from an earlier computation.

**The community lattice estimator, 2026-12-29** (measured: output of the public `lattice-estimator` at commit `6876cd0` under Sage; flattened SIS, `n = 1088`, Euclidean bound from the ℓ∞ bound over the full key width).

| Instance | Key width | Tool's default model | ADPS16 classical | ADPS16 quantum | Block size |
|---|---|---|---|---|---|
| One slot, chain bound 16,777,216 | `2^19` | 177.40 | 151.26 | not run | 518 |
| Two slots, 9 children | `2^19` | 175.73 | 149.50 | 135.68 | 512 |
| **Two slots, 9 children** | **`2^20`** | **170.42** | **143.96** | **130.65** | **493** |
| Two slots, 10 children | `2^20` | 159.82 | 132.86 | 120.58 | 455 |

The tool agrees with DR-041's 130.65 and sits one block size below the textbook table. Its ℓ∞ mode did not return in 9 minutes on the chain instance and was stopped. The opening argument's own instances are not estimated, since they are not pinned.

**Under the direct close the folding commitment is not on this theorem's path.** The final verifier of the direct close opens neither lattice accumulator, and no hypothesis of the theorem is about Module-SIS for the folding key (DR-044, limitation 2; TRUST.md, rows on DR-044 and DR-045). The estimates above say how hard it is to break the binding of the folding commitment. They give this theorem no assurance and it needs none from them. The Module-SIS instances that the theorem does depend on are the opening argument's own, inside the kernel term of row 4, and they are not listed anywhere.

## 11. Inherited from TRUST.md

| Item | What the statement inherits | Status |
|---|---|---|
| Lean kernel, toolchain `v4.36.0`, Mathlib | Every theorem | Trusted |
| The statements as read by people | `Argued.FinalBreak`, `NoValidRun`, the profiles | Trusted |
| Challenges uniform in the challenge field | Every stage error | Assumed with the sponge model |
| Poseidon2 as fixed permutation, SHAKE for tags and key | Rows 1, 5 and 7 | Assumed |
| The claim with no valid run at v1 is a claim of no step (`v1_nontrivial`) | The event is not empty | Proved, weak |
| Reading of `n` steps as `n − restCount` application steps | The event | Proved (`scheduledRun_iff_application`) |
| No zero knowledge | The final proof hides nothing by any statement | Recorded |

## 12. Limitations

1. **No zero knowledge** (choice 1).
2. **Classical adversaries only** (choice 2).
3. **Every hypothesis is unproved**, and the budget has no evidence (sections 4 and 6).
4. **The parts are parameters.** The theorem is about whatever commitments, opening argument, key, tags and decoder are supplied. For the parts of a real opening argument nothing is known to hold.
5. **The profile is narrow in time** (section 5), and the Fiat-Shamir row may be false at it (section 6).
6. **The bound is a mean over the seed.**
7. **No final proof object exists**, and no theorem bounds a proof's bytes (section 8).
8. **The evidence behind row 1 is about ideal objects** (DR-051, sections 19, 22 and 23).

## 13. Files and audits

Files: `formal/ProtogaLattice/Proofs/IVC/Scheme/TwoSlotRFinalArguedSeparated.lean`, `TwoSlotRFinalArguedParts.lean`, `formal/tests/V1R/TwoSlotRFinalFreeSeparated.lean`, `formal/tests/V1R/TwoSlotIvcSound.lean`. Audits: `formal/tests/Meta/FinalSeparatedAxioms.lean` and the audit lines of the two test files. Every audited theorem depends on `propext`, `Classical.choice` and `Quot.sound` and on no other axiom.

## Changelog

- 2026-12-29: sections 9 and 10 gain the measurement with a real witness and the community estimator's output.
- 2026-12-29: first version.
