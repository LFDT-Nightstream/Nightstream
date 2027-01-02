# DR-052: The top soundness statement of the two-slot IVC, its security definition and its assumptions

Status: **Proposed**, 2026-12-29, pending cryptographic review. The owner approved the security definition and the assumption ledger and decided the eight choices of section 3. Nothing here is implemented in Rust. The record concerns the final proof of the two-slot scheme, variant R of DR-041 with the direct close of DR-044 and DR-045 and the register of DR-051, which is outside deployed v1 (DR-027 governs v1). **The theorem is conditional. Four of its hypotheses are assumptions that no one has proved, and a fifth says that seven error terms are within a budget for which there is no evidence. Two more are facts of the opening argument's steps that no one can prove while the steps are a parameter, and an eighth says that the verifier accepts some string.** On 2026-12-29 the theorem was moved from a verifier that reads field elements through a free decoder to the verifier that reads the final proof's bytes (section 1, DR-053). No final proof object exists. The statement was changed on 2026-12-29 from a fixed advantage of `2^−100` to a bound of work over `2^100`, after a review found the Fiat-Shamir hypothesis of the first version very likely false (section 6). The owner decided the new form. On 2026-12-30 the theorem was restated in the ideal-permutation model: the Fiat-Shamir hypothesis about the fixed Poseidon2 permutation and a fixed second hash is gone, the outer step of the transformation is a Lean theorem over a uniform permutation, and the inner step is one named proposition in the same model, not proved (sections 1, 4 and 6). The owner has not decided a security target or a cost model for the restated bound; this record gives the bound as a function of the queries and the advice. Later on 2026-12-30 a review outside this repository corrected the record. It was 48 idea notes with five skeptic reports, two prototypes and one estimator run. Two numbers of the earlier budget are not reachable by the published reductions. The hypothesis `opening` cannot hold at a real row as the first table is typed. The acceptance hypothesis may be false at a pinned row. Sections 4, 6, 8, 9, 12, 14 and 15 hold the corrections. No Lean statement changed.

The record marks where each claim comes from. "Lean" means the named declaration in `formal/` proves it. "Assumed" means it is a hypothesis of a Lean theorem. "Computed" means arithmetic on stated numbers. "Measured" means a run that another record reports. "Inferred" means this record derives it and nothing checks it. "Read" means the cited source line or paper statement says it. "Proved outside the tree" means a Lean file outside this repository checks it and nothing in `formal/` does.

## Summary

| Question | Answer |
|---|---|
| What is stated | One theorem, `two_slot_ivc_sound`, in the ideal-permutation model. The outer transcript's permutation is uniform over the permutations of 16 field elements and the opening verifier's channel is fixed by an inner oracle that is uniform over a finite type. An adversary of a class `admits`, with no advice, at most `outer` queries of the first and `inner` of the second, prints a byte string that the final verifier accepts for a statement with no valid run with probability at most `permSlack(Q^16, N) · finalBound(n) + (N² + N) / (Q^4 − 1)`, with `N = outer + calls` and `n` the restorations of section 4. `two_slot_ivc_sound_with_advice` gives `2^S` times the bound for `S` bits of advice. `two_slot_ivc_knowledge` is knowledge soundness at the committed tables |
| What the bound is at the earlier budget | `permSlack · M / 2^100 + (N² + N) / (Q^4 − 1)` with `M = outer + inner + calls` (Lean, `two_slot_ivc_sound_within`). At `M = 2^20`, `2^40`, `2^64` that is `2^−80`, `2^−60`, `2^−36`. The earlier statement gave `2^−72`, `2^−52`, `2^−28` at a control of the same size, because it charged 258 statement nodes for each unit (section 4). No advantage of `2^−100` is claimed at any number of queries, and no target is decided |
| Under what | The inner step of the Fiat-Shamir transformation (`IdealRow.InnerStep`), the opening assumption with two checkpoints, the lift and the bound of the table game, each for provers whose oracle is the uniform outer permutation; that the outer codec decodes each draw from at least one squeezed element; that the outer game has runs of at most 73 draws; that the outer queries and calls are at most `Q^12`; and that the verifier accepts some string at every seed, permutation and oracle. The first four are proved for no row. **The outer step of the transformation is proved** (`IdealRow.viewChance_le_hybrid`) |
| For which queries and class | Lean states the theorem for every `outer`, `inner` and class of adversaries. The class is a parameter: the model does not bound what an adversary computes between queries, and the inner step can hold only for a class whose members the profile `X.attackC` can simulate. The empty class satisfies it and the statement then says nothing. No class is named (section 5) |
| For which object | The final verifier of the game on any first table (DR-051, sections 21 and 22), at the v1 sizes with nine refresh children. The folding key of the instance has `2^20` ring elements, and no hypothesis is about that key (section 10). The verifier is `OpeningInstance.Row.verify` at a limit of 80,000 B: it decodes bytes with `OpeningFinalProof.decode`, runs the outer game on the outer permutation and runs `OpeningVerifier.verify` on the opening proof's bytes on the channel of the inner oracle (`IdealRow.verify`). The register of the game still hashes by rows on Poseidon2 (section 8) |
| What is a Lean definition now | The commitment type (32 coefficients), the decoder of the bytes, the opening verifier's replay from bytes, the committed game's opening argument as the game of a list of steps, the one key for every seed, the length check |
| What is not a Lean definition | The fields of one structure, `OpeningInstance.Row`: the commit maps, the opening argument's steps, bad sets and check, its transcript, the grinding plan, the format's numbers, the tag, the codec of the outer game and the elements that the outer transcript reads. Each is an interface that no source fixes (section 1) |
| What the theorem does not have | Zero knowledge. Quantum adversaries. Any premise about an honest prover |
| Does it say the proof is at most 80,000 B | For accepted strings, yes: the verifier refuses a longer string, so every accepted string has at most 80,000 B (Lean, `accepted_length`). It does not say that an honest proof is that short; that is a measurement (section 9). Section 8 marks each of the nineteen earlier differences between size and soundness as closed, narrowed or open, and adds two |
| Is the bound believable | Not shown. The outer step is proved and adds `N² / 2^256` and a factor within `2^−700` of 1. Everything else in the bound is a number of an unproved hypothesis. Section 6 lists what makes the inner step doubtful. The kernel number and the lift number of the earlier budget are not reachable by the one published reduction for each (section 4) |
| Does a degenerate object satisfy it | A verifier that rejects everything has the conclusion at 0 and fails the hypothesis of `IdealRow.Accepting` (Lean, `rejecting_ideal_sound`). The empty class of adversaries satisfies every hypothesis about adversaries and the conclusion is then empty. No row is shown to have the hypothesis of `IdealRow.Accepting` in the ideal model: the toy row's accepted strings are for Poseidon2 alone (section 7) |

## 1. The statement

Lean, `formal/tests/V1R/TwoSlotIvcSound.lean`. The same statement is the proposition `V1RTwoSlotIvcSound`, closed by `v1RTwoSlotIvcSound`.

```lean
theorem two_slot_ivc_sound (outer inner : ℕ)
    (P : V1IdealRow base circuits B lays words μ s host) (X : P.row.Reduction)
    (admits : P.Class) (_accepting : P.Accepting v1ProofLimit)
    (positive : ∀ z : Fin 32 → UInt8,
      Codec.Positive (P.shape (List.ofFn z)) (P.row.codec (List.ofFn z)))
    (outerRuns : ∀ z : Fin 32 → UInt8, RunsLe (v1Runs + 1) (P.shape (List.ofFn z)) 0)
    (few : outer + P.row.calls ≤ Fintype.card (ZMod Q) ^ 12)
    (step : P.InnerStep X.codes admits
      (Argued.FinalBad (σ := fieldPermutation)
        (v1FreeReduced base circuits B lays words μ s host)) v1ProofLimit
      (v1Runs + 1) outer inner (v1IdealRestorations P outer inner) X.attackC X.slack
      (X.fserr + P.row.ground inner))
    (opening : two_checkpoint_opening_assumption P.row.protocol (fixedKey P.row.key)
      (fun τ : Perm (Block (ZMod Q) 12 4) => answer τ) X.rel X.Solves X.tree X.εopen X.δsetup
      X.codes X.kernel X.strategy)
    (lift : aligned_path_lift P.row.protocol (fixedKey P.row.key)
      (fun τ : Perm (Block (ZMod Q) 12 4) => answer τ) X.strategy
      (fun seed => (v1FreeReduced base circuits B lays words μ s host seed).game)
      (fun seed w => (v1FreeReduced base circuits B lays words μ s host seed).fineEmb v1Sized
        (P.row.commitMain seed) (P.row.argue seed) (fixedKey P.row.key seed)
        (P.row.commitFirst seed) w)
      (fun seed T => (v1Scheme base circuits B lays words seed).NoValidRun
        T.close.claim.statement)
      X.codes (v1FreeCodes base circuits B lays words μ s host) X.attackC X.attackT
      (v1IdealRestorations P outer inner) X.tableRestorations X.lifterr)
    (table : IdealRow.TableGameUniform
      (σ := fieldPermutation) (A := v1FreeReduced base circuits B lays words μ s host) (v1FreeCodes base circuits B lays words μ s host)
      X.attackT X.table) :
    P.Sound admits v1ProofLimit outer inner
      (permSlack (Fintype.card (Block (ZMod Q) 12 4)) (outer + P.row.calls) *
          finalBound X.slack (X.fserr + P.row.ground inner) X.εopen X.δsetup
            (X.kernel X.attackC (v1IdealRestorations P outer inner))
            (X.table X.tableRestorations) X.lifterr (List.replicate 72 (1 / 2 ^ 119))
            (v1IdealRestorations P outer inner) +
        ((Duplex.spongeError 1 0 (Fintype.card (ZMod Q) ^ 12) (Fintype.card (ZMod Q) ^ 4)
          (outer + P.row.calls) : ℚ) : ℝ))
```

with

```lean
def v1Runs : ℕ := 72
def v1ProofLimit : ℕ := 80000
abbrev V1Row : Type 1 :=
  OpeningInstance.Row (σ := fieldPermutation) (v1FreeReduced base circuits B lays words μ s host) v1Sized
abbrev V1IdealRow : Type 1 :=
  OpeningInstance.IdealRow (σ := fieldPermutation) (v1FreeReduced base circuits B lays words μ s host) v1Sized
noncomputable def v1IdealRestorations (P : V1IdealRow base circuits B lays words μ s host) (outer inner : ℕ) : ℕ :=
  P.row.restorations (outer + inner)
```

and, in `formal/ProtogaLattice/Proofs/Compression/Opening/IdealPermutationRow.lean` and `IdealPermutationAdvice.lean`:

- `IdealRow` is a row with an inner oracle: a finite inhabited type `Inner`, the types of a query and a reply, the map `reply` and the map `channel` from a value of the inner oracle to the opening verifier's channel. The field `channel` of the row itself is not read. At the pinned verifier the inner oracle is a permutation of the Keccak state and the channel is the duplex on it; nothing in Lean says so, and each field is an interface.
- `P.verify outer inner limit seed stmt bytes` is `Row.verify` with the outer transcript on the permutation `outer` and the opening verifier on `P.channel inner`.
- `P.Break outer inner limit seed bytes` says that `P.verify outer inner limit seed` accepts `bytes` for some statement with `NoValidRun`.
- `IdealAdversary P advice tape` holds `hint`, any function from the two oracles to `advice` bits that does not read the seed, and `run`, a computation from the advice, the seed and the coins that asks forward and inverse queries of the outer permutation and queries of the inner oracle and prints a byte string. `Adv.Queries outer inner` bounds the queries on every path.
- `P.chance limit Adv` is the probability of `Break` over a uniform 32-byte seed, the coins, a uniform inner oracle and a uniform outer permutation, all independent.
- `P.Class` is a predicate on adversaries with no advice. `P.Sound admits limit outer inner bound` says that every adversary of the class within the two query counts has `chance ≤ bound`. `P.SoundWithAdvice` is the same for adversaries with advice whose version at each advice string is of the class.
- `P.Accepting limit` says that at every outer permutation, inner oracle and 32-byte seed the verifier accepts some string for some statement.
- `P.shape seed` is the outer game of a seed with its results forgotten: the game outside the opening argument and one draw of the 4 session words.
- `P.InnerStep` is the inner step of the Fiat-Shamir transformation (section 6, row 5).
- `IdealRow.TableGameUniform` is `TableGameSound` with the provers' oracle a uniform permutation.
- `Row.restorations`, `Row.calls` and `Row.ground` are as before, at the field `row`: the restorations at `Q` queries are the runs times `Q` plus the calls.

The numbers of queries, the base list, the two step circuits, the application block, the layouts, the words, the aligned map, the shape and its hosting, the row with its inner oracle, the reduction and the class are universally quantified. The proof is `IdealRow.ideal_composition`: the proved outer step `IdealRow.viewChance_le_hybrid`, then `step`, then the tail of `byte_composition` for provers with an oracle (`acceptedShare_le_of_table`). Its axioms are `propext`, `Classical.choice` and `Quot.sound` (Lean, the audit line of the same file).

Beside it, in the same file:

- `two_slot_ivc_sound_with_advice`: from `P.Sound … bound`, `P.SoundWithAdvice … (2 ^ advice * bound)`. The guessing bound.
- `two_slot_ivc_knowledge`: knowledge soundness at the committed tables (section 2).
- `two_slot_ivc_sound_within`: the bound at the earlier budget (section 4).
- `rejecting_ideal_sound`: a verifier that rejects everything has the conclusion at 0 and fails `Accepting`.


**The first version, removed.** It fixed `v1Attack` at a control of `2^64`, `v1Restorations = 72` and a conclusion of `≤ 1 / 2 ^ 100`. It is no instance of the present theorem at any `k`: at `k = 64` the present bound is `2^−28`. It was deleted and not kept as a corollary.

**The second version, renamed.** Until 2026-12-29 the name `two_slot_ivc_sound` was a theorem about `Argued.directCloseFinalVerify`, a verifier that reads a list of field elements on one sponge, with both commitment types, both commit maps, the key, the tags, the opening argument and the decoder as the free fields of `Argued.FinalParts`. A review showed that it holds of a verifier that rejects everything, and that nothing in it is about the bytes. That theorem is kept as `two_slot_ivc_sound_elements`, because the truncated-table instance is an instance of it and not of the byte verifier: a truncated table is no commitment of 32 coefficients (section 7, item (a)). It is no longer the top statement.

**What changed from the second version to the third.**

| Hypothesis | Change |
|---|---|
| `Row.Accepting`, bound as _accepting | New. The verifier accepts some string at every 32-byte seed. The proof does not use it, which is why the binder's name starts with an underscore; it removes the verifiers that reject everything from the statement. It asks nothing of the accepted statement |
| `grinds` | New. The row has at most `2^26` proofs of work. It makes the grinding term at most `work / 2^102` (`v1Ground_le`) |
| `runs` | Same statement, at the committed game of the row, whose opening argument is the game of the row's steps. `Row.runsLe` proves it at 72 plus the steps' challenges, not at 72. `Row.runsLe_items` proves it at 72 for a row whose steps start with an item and have no run above 72, and the three planned rows are such rows (`Interfaces.row_runs`, DR-053, section 10) |
| `table` | Unchanged |
| `opening` | Same proposition, at the committed protocol of the row and the one key |
| `fs` | `fiat_shamir_fixed` replaced by `fiat_shamir_two_transcripts`: the outer transcript on Poseidon2 and the opening verifier on the row's own channel. Its error is `X.fserr` plus the grinding term `P.ground (v1Work k)` |
| `lift` | Same proposition, at the row's commit maps and argument |
| `budget` | Against `v1ByteBudget`, which gives the Fiat-Shamir error outside grinding `N / 2^102` in place of `N / 2^101`. The other `N / 2^102` is the grinding term's |

No hypothesis was removed.

**The third version, removed.** Until 2026-12-30 `two_slot_ivc_sound` was a family in a work parameter `k` about `OpeningInstance.Row.verify` on the fixed Poseidon2 permutation, for machines within `v1Attack k`, with the conclusion `≤ (258 · 2^k + calls) / 2^100`. Its hypothesis `fs` was `fiat_shamir_two_transcripts` at fixed functions, and no published theorem is about a fixed permutation. It was deleted and not kept under another name: nothing uses it. `Row.FiatShamir` and `Row.byte_final_composition` stay in `ByteVerifier.lean` as the composition over a fixed function, with no instance.

**What changed from the third version to the present one.**

| Hypothesis | Change |
|---|---|
| `fs` | **Removed.** Replaced by a proved outer step and the hypothesis `step` (`IdealRow.InnerStep`). `step` names no fixed function: the outer permutation and the inner oracle are uniform. It asks what is left: that the opening verifier's own transcript is a sound transformation of the opening argument's game against `inner` queries, that the 4 session words separate the sessions of the simulator's restorations, and that the composed prover is printed within `X.attackC` |
| the profile `v1Attack k` | **Removed.** Replaced by the two query counts and a class `admits` of adversaries |
| `positive`, the outer runs, `few` | New. Facts of the outer codec, of the outer game and of the number of queries, which the proved outer step needs. the hypothesis of the outer runs at 73 follows where some pair of tables exists (`IdealRow.shape_runsLe`) |
| `table`, `opening`, `lift` | Same propositions for provers whose oracle is the uniform outer permutation, in place of the fixed one. `lift` is stated as `aligned_path_lift` at the map `fineEmb` |
| `grinds`, `runs`, `budget` | No longer hypotheses of the theorem. They are the hypotheses of `two_slot_ivc_sound_within`, which turns the theorem's bound into `permSlack · M / 2^100 + spongeError` |
| the hypothesis of `IdealRow.Accepting` | `IdealRow.Accepting`: at every outer permutation and inner oracle, not only at Poseidon2 |


**What the two structures hold.**

| Structure | Fields | Role |
|---|---|---|
| `OpeningInstance.Row` (`V1Row` at v1) | `Key`, `key`, `Table₁`, `Table₂`, `table₁`, `table₂`, `commit₁`, `commit₂`; `steps`, `bad`, `check`, `State`, `channel`, `descriptor`, `start`, `sites`, `bits`, `covered`; `header`, `headerSize`, `kinds`, `kindsFit`, `shape`, `tables`, `first`, `main`, `slotsFit`, `nonResidue`; `tag`, `codec`, `elements` | What no source fixes of the final proof's bytes and their verifier. Each field is documented as an interface in the structure's docstring. `format`, `commitFirst`, `commitMain`, `argue`, `protocol`, `verdict`, `outer`, `verify`, `Break`, `Accepting`, `calls`, `runs`, `restorations` and `ground` are definitions from these fields and no field |
| `Row.Reduction` | `α`, `Sol`, `codes`, `rel`, `Solves`, `strategy`, `tree`, `attackC`, `attackT`, `tableRestorations`, `kernel`, `table`, `slack`, `fserr`, `εopen`, `δsetup`, `lifterr` | The objects that the four assumed statements name. `Reduction.terms` reads the seven error terms off it as an `ErrorTerms`. `fserr` is the Fiat-Shamir error outside the grinding term |
| `OpeningInstance.IdealRow` (`V1IdealRow` at v1) | `row`, `Inner`, `finite`, `inhabited`, `Query`, `Reply`, `reply`, `channel` | A row and the inner oracle that fixes the opening verifier's channel. `verify`, `Break`, `Accepting`, `chance`, `Sound`, `shape`, `InnerStep` are definitions from these fields |

**What is a definition and what is a parameter.**

| Object | Status | Lean |
|---|---|---|
| `Com₁`, `Com₂` | Definition: 32 coefficients | `OpeningInstance.Com` |
| `key` as a function of the seed | Definition: one key for every seed. The key itself and its type are fields of the row. **The key does not depend on the 32-byte seed**, because the setup seed that our caller passes is a constant. The constant is our caller's choice and not the library's (read, corrected 2026-12-30): the seed is a field of Akita's setup descriptor, and our verifier fills it with `sample_akita_setup_seed()` (`protogalattice/src/compress/akita/verifier.rs:42-43, 59-60`; the function is at `akita-types/src/proof/setup.rs:220-226`). A key that depends on the seed is a change of our caller and of the prover fork's setup, with no change of the opening protocol (DR-053, section 8) | `OpeningInstance.fixedKey` |
| `commit₁`, `commit₂` | Definitions over two interfaces each: the map from a message to its table and the commit map from the key and a table to 32 coefficients | `OpeningInstance.commitFirst`, `OpeningInstance.commitMain` |
| `argue` | Definition over three interfaces: the game of the row's steps, with the row's bad sets and check | `OpeningInstance.argueGame` |
| Decoder of the bytes | Definition, canonical | `OpeningFinalProof.decode`, `OpeningFinalProof.decode_iff` |
| Opening verifier on bytes | Definition over the row's steps, check and channel | `OpeningVerifier.verify`, `OpeningVerifier.verify_iff` |
| Length check | Definition | `withinLimit`, `Row.verify_length`, `accepted_length` |
| `tag` | Parameter. A function of the seed. **Nothing makes it read the seed**: no source fixes the domain of the direct close's outer transcript | `Row.tag` |
| Codec of the outer game | Parameter, for one game that does not depend on the opening proof's bytes | `Row.codec`, `OpeningInstance.sessionShape_eq` |
| Elements that the outer transcript reads of a decoded proof | Parameter. Nothing makes it read every byte | `Row.elements` |
| Steps, bad sets, check, channel, descriptor, first state, grinding plan, format numbers, commit maps | Parameters | the fields of `OpeningInstance.Row` |

A hypothesis that mentions a field of the reduction is a hypothesis about that field. The theorem holds for every reduction, so whoever claims the four assumptions also names the codes, the strategy, the two inner profiles and the seven numbers.

## 2. The security definition

**The object.** The final proof is a byte string, the encoding of an `OpeningFinalProof.FinalProof` of the row's format: the byte of hosted kinds, the messages before the main sum-check, the two commitments, the main sum-check's rounds, the tables' values and the opening proof (DR-053, section 4). `Row.Break` reads the machine's output as the bits of such a string. It is for a public statement, a `Claim` that holds a step count, an initial state `z0` and a final state `zn`. Which accumulator kinds are present is the prover's choice in its first message. No theorem makes it a function of the statement (DR-051, section 21).

**The verifier.** One function, `OpeningInstance.Row.verify`, maps a limit, the seed, a statement and a byte string to a verdict. It runs five steps.

1. It refuses a string of more than `limit` bytes. The theorem is at `v1ProofLimit = 80000`.
2. It decodes the string with `OpeningFinalProof.decode`, which accepts exactly the encodings of final proofs.
3. It runs the game outside the opening argument on a duplex sponge on the outer permutation, on the field elements `Row.elements` of the decoded proof. In the model the permutation is uniform; the deployed verifier uses Poseidon2 (`fieldPermutation`).
4. It squeezes 4 session words from that sponge.
5. It runs `OpeningVerifier.verify` on the opening proof's bytes, on the channel of the inner oracle, from the state after the preamble of the session words and the row's descriptor. It accepts when that verifier does and the view holds the statement.

This is `twoTranscriptAccepts` with the length check (`withinLimit`). In Lean the outer game is the committed game with a last draw of the session words whose leaf is the opening verifier's verdict (`OpeningInstance.sessionProtocol`). The codec of the outer transcript is for a game that does not depend on the opening bytes (`OpeningInstance.sessionShape_eq`).

| Part | Lean object |
|---|---|
| Rounds and last test of the argument (`v1FreeReduced`, game `v1FreeSolved`) | A definition |
| Decoder of the bytes, commitment type, opening verifier's replay, length check, the key as one key for every seed | Definitions (section 1) |
| Commit maps, the opening argument's steps, bad sets, check and channel, the grinding plan, the format's numbers, the tag, the outer codec, the outer elements | Fields of `OpeningInstance.Row` |
| Codes of the committed game, relaxed openings, the predicate of a solution, the rewinding strategy | Fields of `Row.Reduction` |
| Codes of the table game | A definition, `v1FreeCodes` |

**The model.** The outer permutation is uniform over the permutations of `Block (ZMod Q) 12 4`, 16 field elements. The inner oracle is uniform over the finite type `P.Inner` and fixes the opening verifier's channel. The two are independent. **Replacing them by Poseidon2 and Keccak is a heuristic step.** It is the only step of this statement that is about a fixed function in the two transcripts. The instance itself still holds Poseidon2: section 8 lists where.

**The game.** A seed of 32 bytes, the adversary's coins, the inner oracle and the outer permutation are drawn uniformly and independently. The adversary gets its advice, which is any function of the two oracles of `S` bits and does not read the seed, then the seed and its coins. It asks forward and inverse queries of the outer permutation and queries of the inner oracle, and prints a byte string. It chooses the statement and the proof after it sees the seed. It wins on the event `IdealRow.Break`: the verifier at the two oracles accepts its string for some statement for which `NoValidRun` holds (`IdealRow.break_iff`).

`NoValidRun` says that no list of application witnesses of length `steps − restCount` is a valid run from `z0` that ends in `zn`. Refresh steps run no step of the application. Several step counts give one application count, for example 65 and 66 (TRUST.md, row on variant R). The probability is `evidenceChance 32`, a mean over the seed and the tape. It says nothing about one fixed seed.

**The adversary.** Two query counts and a class. `outer` bounds the queries of the outer permutation and `inner` those of the inner oracle, on every seed, coins and path. The two are separate parameters. Nothing bounds what an adversary computes between queries, so the statement is for the adversaries of a class `admits`, a parameter (section 5). The advice is `S` bits in `two_slot_ivc_sound_with_advice` and none in `two_slot_ivc_sound`. **What replaced `v1Attack k`:** the pair of counts and the class. The profile of a Turing machine is no longer in the top statement.

Two profiles are still fields of the reduction and appear in the hypotheses. `attackC` bounds machines that print provers of the committed game and `attackT` those of the table game (`Restorer.Prints`). They are there because the kernel term and the bound of the table game are computational: they are false for provers that no bounded machine prints. `v1IdealRestorations P outer inner` and `tableRestorations` bound the state restorations of those provers.

**The bound.** `finalBound` is

    slack · ((n + 1) · (εopen + Σ es) + δsetup + kernel + table + lifterr) + fserr

with `es` the 72 stages of `2^−119`: three draws before the argument and 69 of its rounds (Lean, `v1FreeReduced_fits`). The Fiat-Shamir error `fserr` of the bound is `X.fserr + P.row.ground inner`, the error of the inner step outside grinding plus the grinding term at the inner queries. The conclusion is

    permSlack(Q^16, N) · finalBound(n) + (N² + N) / (Q^4 − 1),   N = outer + calls

`permSlack(S, N)` is the product of `S / (S − k)` over `k < N`, the cost of answering `N` fresh queries of a permutation of `S` states with independent uniform states; it is at most `1 / (1 − N² / S)` (`permSlack_le_inv`). The last term is `Duplex.spongeError 1 0 Q^12 Q^4 N`, the collisions of capacities over one starting tag.

**Knowledge soundness** (Lean, `two_slot_ivc_knowledge`, from `IdealRow.ideal_knowledge`). For every event `Bad` of the accepted view and every adversary of the class there is a family of state-restoration provers of the committed games, printed within `X.attackC`, with at most `n` restorations, such that the strategy `X.strategy` reruns it at most `2 (n + 2) · X.tree` times in expectation, and the probability that the verifier accepts the adversary's string with a view in `Bad` is at most

    permSlack · (slack · ((n + 1)(εopen + 72 / 2^119) + δsetup + kernel + explained(Bad)) + fserr + ground) + spongeError

where `explained(Bad)` is the probability that the strategy's tables explain an accepted path with a view in `Bad`. It assumes `step` for `Bad` and `opening`, and not the lift or the table game. **Where the extractor rewinds:** the strategy is a rewinder of the committed game's prover, with the factor `2 (n + 2) · tree` on the expected reruns (the first conjunct of `checkpoint_extraction_pair`). The simulator of the outer step does not rewind: it answers each query of the adversary once. **What is extracted** is the tables of the two commitments along the accepted path, not the witnesses of a run of the application. **The missing lemma for a run:** an extractor from tables that explain an accepted path to a valid run, which is what `lift` and `table` assume as a bound in the soundness statement; no statement in Lean returns a run.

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
| 3 | The target is 100 bits of work over advantage: the conclusion is `≤ (v1Work k + calls) / 2^100` for every work parameter `k` | Changed on 2026-12-29. The first version stated `≤ 2^−100` for one class. The stages are fixed at `72 / 2^119` and are multiplied by the restorations, and the proved Fiat-Shamir step ties the restorations to the adversary's queries. So a fixed advantage near `2^−100` holds at no real work bound: it caps the restorations at 7,280 (`restorations_le_of_target`). A bound that grows with the work is the form the composition gives (section 4) |
| 4 | The stated milestone is the succinct one. The truncated-table instance is evidence that the statement's shape is not vacuous, and nothing else | In the truncated instance the commitments are the tables, so it is no candidate for the final output |
| 5 | Nine refresh children, key of `2^20` ring elements. The variants with ten children are not in the top statement | Ten children on that key estimate at 120.84 quantum bits, 0.84 above 120, by the computation of section 10. The existing theorems with ten children are left as they are |
| 6 | The opening hypothesis is `two_checkpoint_opening_assumption`. `OpeningKnowledge` is not a premise | `OpeningKnowledge` is the older form and is not a premise of `v1_free_final_composition` |
| 7 | The honest class is separated from the attack class | With one profile for both, a profile wide enough for the honest prover's table is wide enough for a table of any break. The soundness theorem has no honest premise. The honest statements are at profiles of their own (section 7) |
| 8 | The attack profile at `k` has a control of `2^k`, and time and tape as the library's polynomials, with the values of section 5. The work is the control times the expected transitions on a seed, `258 · 2^k` | Changed on 2026-12-29 from one profile with a control of `2^64`. A control of `2^k` is a nonuniform machine of `2^k` units with advice. One transition runs up to `2^k` statement nodes, so the 258 expected transitions are no bound on the work (`v1Attack_work`). The library has no other measure of work for these machines |

Choices 3 and 8 were made for the statement over a fixed permutation. The statement of 2026-12-30 counts queries, has no work parameter and fixes no target. The owner has not decided a target or a cost model for it, and this record does not.

## 4. The bound, term by term

The theorem's bound is a formula in the two query counts and the numbers of the hypotheses. Each number of a hypothesis is an assumption with no evidence. No target is fixed here.

**The quantities.**

| Quantity | Value | Lean | Label |
|---|---|---|---|
| Outer queries `T₁`, inner queries `T₂` | Parameters `outer`, `inner` | `IdealAdversary.Queries` | The adversary's forward and inverse queries of the outer permutation, and its queries of the inner oracle, on every path |
| Advice `S` | 0 in `two_slot_ivc_sound`; a parameter in `two_slot_ivc_sound_with_advice` | `IdealAdversary.hint` | Bits that may depend on both oracles and not on the seed |
| Verifier's calls `calls` | The outer permutation's calls of the compiled outer game on its longest path, the largest over the 32-byte seeds. The opening verifier's calls on its channel are not in it | `Row.calls` | A definition from the codec `Row.codec`. No numeral |
| Outer calls `N` | `T₁ + calls` | | Computed |
| Runs of the outer game | 73: the 72 draws outside the opening argument and the draw of the session words | the hypothesis of the outer runs, `IdealRow.shape_runsLe` | Proved where a pair of tables exists |
| Restorations of the outer simulator | `73 · N` | `IdealRow.viewChance_le_hybrid`, `two_transcripts_uniform_le_sim` | **Proved, derived.** One run of draws for each query and each call |
| Factor of the outer step | `permSlack(Q^16, N)`, at most `1 / (1 − N² / Q^16)` | the same theorems, `permSlack_le_inv` | **Proved, derived.** Within `2^−700` of 1 for `N ≤ 2^160` (computed) |
| Error of the outer step | `(N² + N) / (Q^4 − 1)`, about `N² / 2^256` | `Duplex.spongeError 1 0 Q^12 Q^4 N` | **Proved, derived** |
| Restorations `n` of the composed prover | `D · (T₁ + T₂ + calls)`, with `D` the least bound on the runs of the committed game | `v1IdealRestorations`, `Row.restorations` | A definition. It is the number that `step` is assumed at. It is not derived: the outer step alone gives `73 · N` |
| Grinding term | `P.row.ground T₂`, at most `T₂ · sites / 2^128` | `Row.ground`, `Row.ground_le`, `v1Ground_le` | Proved as arithmetic from the row's plan. It is added to the error at which `step` is assumed |

**The bound as a formula** (Lean, `two_slot_ivc_sound`), with `u = 2^−119`:

    permSlack(Q^16, N)
      · ( slack · ( (n + 1) · (εopen + 72 u) + δsetup + kernel(attackC, n) + table(m) + lifterr )
          + fserr + ground(T₂) )
      + (N² + N) / (Q^4 − 1)

and with `S` bits of advice, `2^S` times it (Lean, `two_slot_ivc_sound_with_advice`).

| Term | Proved or assumed | Where it comes from |
|---|---|---|
| `permSlack(Q^16, N)` | Proved | Outer step |
| `(N² + N) / (Q^4 − 1)` | Proved | Outer step: collisions of capacities |
| `72 u` for each of `n + 1` | The stage errors are proved (`v1FreeReduced_fits`). That they are multiplied by `n + 1` is the form of the opening assumption | `opening` |
| `slack`, `fserr` | Assumed | `step`, the inner step |
| `ground(T₂)` | The number is arithmetic on the row's plan. That it is the right error is assumed | `step` |
| `εopen`, `δsetup` | Assumed | `opening`. The paper's setup term is 0, and it has no referent while the key is one constant (below) |
| `kernel(attackC, n)` | Assumed | `opening`; Module-SIS behind it, with no reduction stated (row 4). The published reduction gives a term that is quadratic in the queries (below) |
| `table(m)` | Assumed | `table` |
| `lifterr` | Assumed | `lift`. Not reachable at the earlier budget by a rewinding lift (below) |
| `2^S` | Proved | The guessing bound (`IdealRow.Sound.advice`) |

**The bound at the earlier budget** (Lean, `two_slot_ivc_sound_within`, `v1ByteBudget`, `bound_le_of_within`, `v1ByteBudget_within`, `v1Ground_le`). With `M = T₁ + T₂ + calls`, a committed game with runs of at most 72 draws (`runs`), at most `2^26` proofs of work (`grinds`) and the seven error terms within `v1ByteBudget M`, the bound is at most

    permSlack(Q^16, N) · M / 2^100 + (N² + N) / (Q^4 − 1)

The budget is the earlier one with `M` in the place of the work `258 · 2^k + calls`. Its shares, in units `u`:

| Term | Budget at `M` | In units `u` | Part of `M / 2^100` after the factor | Status |
|---|---|---|---|---|
| `slack` | 2 | factor | | Assumed (`step`) |
| `fserr` outside grinding | `M / 2^102` | 131,072 `M` | 25.0% | Assumed (`step`). **It no longer holds the outer transcript**: that part is proved and outside the budget |
| grinding term | at most `T₂ / 2^102` | at most 131,072 `M` | at most 25.0% | Arithmetic from the plan and `grinds`; its meaning is assumed (`step`) |
| `εopen` | `2^−113` for each restoration | 64 | 1.76% | Assumed |
| stages | `72 / 2^119` for each restoration | 72 | 1.98% | Proved (`v1FreeReduced_fits`) |
| `δsetup` | `M / 2^105` | 16,384 `M` | 6.25% | Assumed. **The number has no referent**: the paper's term is 0 under exact rejection sampling, and the theorem has one constant key (read, below) |
| `kernel` | `M / 2^105` | 16,384 `M` | 6.25% | Assumed, at `attackC` and `n` restorations. **Not reachable from Module-SIS through the published reduction**, whose term is quadratic in the queries (computed from read numbers, below) |
| `table` | `M / 2^104` | 32,768 `M` | 12.5% | Assumed, at `tableRestorations` |
| `lifterr` | `M / 2^105` | 16,384 `M` | 6.25% | Assumed. **Not reachable by a rewinding lift**, the one published technique (inferred, below) |
| unused | | 78,720 `M` − 272 | 15.0% | Computed |
| outer step | `N² / 2^256`, outside the budget | at most `2^−73` `M` for `N ≤ 2^64` | below `2^−85`% | **Proved** |

So of the earlier bound, the part that was a Fiat-Shamir assumption about a fixed permutation is still half of the budget, and it is now the inner step in the ideal model. What the proof removed is the outer transcript from that assumption, the profile, and the factor 258. What is proved of the sum is the stage part, 1.98%, and the outer step's term.

**Three numbers of the budget against their sources** (2026-12-30). The three numbers stay assumed. This record chooses no other budget.

- **`kernel ≤ M / 2^105` does not follow from Module-SIS through the published reduction** (computed from read numbers).
  - The reduction is that of ePrint 2026/1983: Theorem 10.17, Theorem 10.45, equation (197), and Remark 10.50 with equation (216) (read). It runs the prover `2 (Q + 2) · Tree_ck` times in expectation.
  - Take one unit of work for each query and each run (assumed), and a solver whose advantage is at most its work over `2^λ`. The term is then near `N² · 2^(54.76 − λ)` on the row with one block at `n = 72 N`, times the number of matrix instances in one reading (computed). It is quadratic in the queries. The budget is linear.
  - The budget then needs `λ` of about 158 to 164 bits plus `log₂ N`. Three computations give 158.05, 159.76 and 164.0, each plus `log₂ N`.
  - The tree sizes are `2^47.59` on the rows with one block and with two tables, and `2^48.35` on the row with one accumulator (computed from the pinned site lists).
  - The estimates on file for the opening's matrices are between 121 and 169 bits, depending on the model (DR-053, section 9).
  - The strict-time form of Remark 10.50 has a square root. It needs 271.5 bits at every `N` (computed).
  - The reduction of the paper is for a setup vector that is drawn in the experiment (read: Lemma 10.20, in the proof of Theorem 10.45). The row's key is one constant, so the reduction as published is not about this key.
  - This is a loss of the reduction and no attack (inferred). The cheapest known break of binding solves one instance once, with no factor in the queries.
- **`lifterr ≤ M / 2^105` is not reachable by a rewinding lift** (inferred).
  - The one published technique is ePrint 2025/902, Theorem 7.1 with Lemma 5.8. Its additive tail is `ℓ / R` for `R` rewinds a move (read).
  - At the budget that is about `2^106` rewinds a move at `2^28` queries and `2^62` at `2^72` (computed: `2^29 · 2^105 / N`).
  - The bound of the table game grows with the work of the lifted prover, and that prover holds the rewinds. Balanced against a table bound that is linear in that work, the best total is `2^−5.4` at `k = 20` of the earlier work parameter (inferred). So `lift`, `table` and the budget cannot hold together through a rewinding lift.
  - `aligned_path_lift` is existential. No lower bound rules out every lift. Theorem 7.1 is for another compiler, so it is the analogue of the lift and not the lift.
- **`δsetup ≤ M / 2^105`: the paper's term is 0, and the term has no referent here** (read).
  - In ePrint 2026/1983, Theorem 10.46 and Appendix L, the setup term is the distance of the decoded setup vector from a uniform one. Exact rejection sampling makes it 0.
  - The library rejects a candidate at or above the modulus (read: Jolt `solinas/mod.rs:79-100`).
  - The setup seed is a constant (read: Akita `akita-types/src/proof/setup.rs:220-226`). So the theorem has one key and no distribution of keys from which a distance could be taken.
  - Setting the number to 0 in the present theorem proves nothing. `δsetup` is a parameter of the unproved `opening`, so a smaller number is a stronger assumption.

**Before and after** (computed, `calls` neglected, `T₁ + T₂ = T`).

| `T` | Before: `258 · T / 2^100`, a control of `T` | After, the stated bound `T / 2^100` | After, the budget's sum `445,568 T u` | Outer step's term `T² / 2^256` | Stage part before, `2 · 72 · 72 · 258 T u` | Stage part after, `2 · 72 · 72 T u` |
|---|---|---|---|---|---|---|
| `2^20` | `2^−71.99` | `2^−80.00` | `2^−80.23` | `2^−216` | `2^−77.65` | `2^−85.66` |
| `2^40` | `2^−51.99` | `2^−60.00` | `2^−60.23` | `2^−176` | `2^−57.65` | `2^−65.66` |
| `2^64` | `2^−27.99` | `2^−36.00` | `2^−36.23` | `2^−128` | `2^−33.65` | `2^−41.66` |

The 8.01 bits are `log₂ 258`. They come from counting queries in place of the statement nodes of a machine that asks no query. They are a change of the unit: the earlier column is at a control of `T`, which is a work of `258 T`. They are not a stronger claim about one adversary, and the numbers of the budget are assumed in both columns.

**The factor 72** (inferred; nothing in Lean checks it). The stage part is `(n + 1) · 72 u` with `n = 72 M`, so 72 enters twice: once as the runs of draws for each query and once as the sum of the 72 stage errors for each restoration. One of the two is slack. A restoration draws one challenge again and meets the bad set of one stage, so `n` restorations cost `n · max es` and the last path costs `Σ es`: `(n + 72) u` in place of `(n + 1) · 72 u`. That is `log₂ 72 = 6.17` bits on the stage part, from `2^−85.66` to `2^−91.83` at `T = 2^20`. **It is not proved, and it would not move the bound**: the stage part is 1.98% of the budget, so the sum goes from `2^−80.23` to `2^−80.27` at `T = 2^20`, `2^−60.27` at `2^40` and `2^−36.27` at `2^64`. The other 72 cannot go: with one restoration for each call the outer step is false for two draws read from one answer (Lean, `tests/Compression/GameCompileNecessity.lean`). The missing lemma is `checkpoint_extraction_pair` with the path's failure bounded by `n · (εopen + max es) + Σ es + δsetup`; the form `(n + 1)(εopen + Σ es)` is a conjunct of the opening assumption, which is assumed, so the change is a change of an assumption and was not made.

**Why no fixed target** (Lean, `cap_arithmetic`, `restorations_le_of_target`). Unchanged: the stages are multiplied by `n + 1` and by a factor of at least 1, so a bound of at most `2^−100` forces `n ≤ 7280`.

## 5. The adversary class

The model bounds queries and not computation. Three hypotheses are computational: the kernel term of the opening assumption, the bound of the table game, and the printed families of `step` and `lift`. Each speaks of provers that one machine within a profile prints (`Restorer.Prints`). For an adversary that computes without bound between its queries they are false or empty. So the theorem is for the adversaries of a class `admits`, and `step` ties the class to the profile `X.attackC`.

- **The class is a parameter and none is named.** `two_slot_ivc_sound` holds for every class. For the empty class it says nothing. For the class of every adversary `step` is false wherever an adversary wins the hybrid game more often than `fserr`, because the family it asks for is printed within a bounded profile.
- **What a named class would be** (inferred). The adversaries that a machine within a stated profile runs when its permutation and hash gates are answered by the oracles. Then `outer` and `inner` are at most the machine's work, and the family of `step` is the machine with the two simulators wired in. No such class is defined in Lean, and no theorem says that the simulators stay printed within a profile.
- **Advice.** The hint is `S` bits about the two oracles. `two_slot_ivc_sound_with_advice` costs `2^S`. An honest reading of nonuniform advice at `S` in the thousands is therefore not covered.
- **The earlier profile.** `v1Attack k`, `v1Work` and the statements about them stay in the file for `two_slot_ivc_sound_elements` and the truncated tables, which are still about a fixed permutation (section 7, item (a)).
- **The honest prover.** No theorem says that an honest prover is an adversary of a class, or that it makes a stated number of queries.


## 6. The assumption ledger

Rows 1, 2, 5, 6, 17, 18, 19 and 20 are the hypotheses of the theorem. Rows 11, 15 and 16 are the hypotheses of `two_slot_ivc_sound_within`. The other rows are behind them or beside them. Rows 1, 2 and 6 are now stated for provers whose oracle is a uniform outer permutation; their text below is otherwise unchanged.

| # | Name | Statement | Status | Evidence | What would discharge it |
|---|---|---|---|---|---|
| 1 | Table-game soundness. Hypothesis `table` | `TableGameSound`. For every family of state-restoration provers of the seed's table game that one machine within `attackT` prints at `v1FreeCodes`, with at most `m` restorations, the mean probability that the game accepts a claim with `NoValidRun` is at most the bound at `m` | Assumed. Proved at the bound 1 only (`tableGameSound_one`, `v1RFreeTableGameTransfer_one`) | On ideal objects only. Game knowledge `queries / 2^119` with ideal openings (`rAlignedFree_sound`). Every prover on Poseidon2 with two terms that are not bounded (`v1RDirectCloseAlignedFreeEvery`). Ideal lane over a uniform permutation below `2^−53` (`v1RDirectCloseAlignedFreeIdealLane`, `v1RDirectCloseAlignedFreeIdealLaneWitness`). **The ideal-lane statement has caps** (read and computed, 2026-12-30): at most `2^64` queries and `2^49` certificates a kind (`RAlignedFreeIdealLaneKnowledgeFor`, `rCoin_sound`). At `m = N` and `n = 72 N` the cap is `145 · N ≤ 2^64`, so the statement is silent above `k = 48.8` in the earlier work parameter, `N = 258 · 2^k`. At `2^49` certificates its term is above `N / 2^104` for `k < 39` with two terms, or `k < 41` with the verifier's calls counted | Not provable at a fixed permutation and a fixed profile (DR-050, section 9). Either it is accepted at a named profile and bound, or rows 7 to 9 are closed and joined in one experiment |
| 2 | Opening argument's knowledge, two checkpoints. Hypothesis `opening` | `two_checkpoint_opening_assumption`. For a protocol in `Committed.InShapeAt 1` with stage costs `es`, the named strategy explains every accepted path, up to `(n + 1)(εopen + Σ es) + δsetup` and the kernel term, with at most `2 (n + 2) tree` expected reruns | Assumed. Not a published theorem. It extends ePrint 2026/1983, Theorem 10.45. Proved at `δsetup ≥ 1` (`two_checkpoint_opening_assumption_one`) and for truncated tables at errors 0 (`Argued.truncated_opening`). **It cannot hold at a real row as the first table is typed** (computed; the falsity is inferred, 2026-12-30). A table of the type `First` is zero outside `firstWidth + 408` cells (`rAlignedSolved_group_off`). The committed block has `2^25 − 664` cells more on the two maps with both accumulators and `2^24 − 536` more on the map with one. `PathFails` counts every accepted path that the returned tables do not explain. A prover whose block has a stray cell is accepted, and no table of the type `First` has its commitment, short of a collision (inferred) | False for an argument that accepts everything, on a toy protocol (`accepting_not_two_checkpoint_assumption`). Stage costs proved (`v1FreeReduced_fits`) | A written proof of the five hypotheses of DR-047, item (a), and of the path conclusion, item (b), reviewed by a cryptographer. Then the opening argument and the strategy as Lean definitions. Before either, the type `First` widened to the aligned blocks |
| 3 | `OpeningKnowledge` for the game | For every real prover there is a strategy against the game with ideal openings that wins the event at most `ε` less often | **Not a premise** (choice 6). Not discharged for any game | With ideal openings the rest is proved (`rAlignedFree_sound`) | Nothing is needed for this theorem |
| 4 | Kernel term, Module-SIS | The term `kernel` inside row 2. `Ajtai.solves_of_two_openings` proves that two openings within `B` give a kernel vector within `2B` | Assumed, at the budget `2^−105`. The term is not derived from Module-SIS and no reduction is stated (DR-047, item (f)). **The budget number is not reachable through the published reduction**: its term is quadratic in the queries and needs about 158 to 164 bits plus `log₂ N` (section 4; computed from read numbers, 2026-12-30). The number stays assumed. The matrices of the planned rows are listed and estimated in DR-053, section 9, at 121 to 169 bits, depending on the model (measured and read). The two compression maps of each commitment are not estimated | `Ajtai.solution_of_two_openings` at rank 17 and width `2^19`, which matches none of the opening argument's instances | A schedule row pinned for `2^29` cells with one precommitted group, its Module-SIS inventory, estimates for each matrix, and a reduction that ties the solver's profile to the prover's |
| 5 | The inner step of the Fiat-Shamir transformation, ideal model. Hypothesis `step` | `IdealRow.InnerStep`. For every adversary of the class with no advice and at most `outer` and `inner` queries there is a family of provers of the committed game, printed within `attackC`, with at most `n = v1IdealRestorations` restorations, such that the probability that the simulator of the adversary wins the hybrid game (`IdealRow.hybridShare`) is at most `slack` times the mean probability that the committed games accept the family, plus `fserr + ground(inner)`. In the hybrid game the outer messages and challenges are interactive, the 4 session words are a uniform draw, and the opening verifier reads the opening bytes on the channel of the inner oracle | **Assumed. Not proved.** The outer step that precedes it is proved: `two_transcripts_uniform_le_sim`, `IdealRow.viewChance_le_hybrid`, with `73 · N` restorations and the error `spongeError`, both derived | The published theorem of this kind for one duplex sponge is ePrint 2025/536, Theorem 6.1: error at most the state-restoration error at `t` queries plus `25 t² / |Σ|^c` and terms of the codec's bias (read from the paper's text). It has one transcript, no session from a second transcript and no proof of work, so it is not this proposition | A proof in Lean of three things: the duplex-sponge transformation for the opening verifier's channel once the inner oracle is a defined permutation with a defined duplex; that 4 uniform session words separate the at most `73 · N` sessions, a collision term near `(73 N)² / Q^4`; and that the composed prover is printed within `attackC` for the class |
| 6 | Aligned path lift for succinct commitments. Hypothesis `lift` | `Argued.direct_close_aligned_lift`, which is `aligned_path_lift` at the maps `Argued.fineEmb`. For every printed family of provers of the committed game there is a printed family of provers of the table game with at most `m` restorations whose bad acceptance is at least the strategy's aligned share, less `lifterr`. It gives `explained_path_lift` (`Argued.explained_path_lift_of_direct_close_aligned`) | Assumed. An unfinished proof, not an assumption about a primitive. Proved at error 0 when tables are read off the messages (`aligned_path_lift_reader`, `Argued.truncated_aligned_lift`), which no succinct commitment allows. **At the earlier budget the error is not reachable by a rewinding lift**, the one published technique (section 4; inferred, 2026-12-30). The number stays assumed | The structural half is proved (`Argued.fine_explained_aligned`). The statement has no kernel term and a worst-case count of restorations, which a rewinding lift does not fit (DR-050, item (a)) | An online extractor for the first commitment, or a table game whose prover sends the first table later. Probably a restated proposition with a kernel term and an expected-cost class |
| 7 | Collision resistance of the fixed sponges | `two_slot_ideal_sponge_collision`. Every admitted machine prints a collision of one of the five sponges with probability at most `δ`, over a sampled seed | Assumed. Proved at `δ = 1` only. Not a separate premise: row 1 already covers a prover that wins by a collision | Every proved knowledge bound ends in "a valid history or a collision" (`V1RDirectCloseSound`, `v1RDirectCloseAlignedFreeIdealLane`). `CoinCollisionExtracted` on Poseidon2 is not bounded | A number at a named profile, taken as an assumption on Poseidon2 |
| 8 | Ideal step circuits to deployed circuits | The proved bounds use refresh circuits with no verifier block and a final verifier that is given every certificate. The deployed circuits verify a certificate by rows. The gap is the open proposition `two_slot_direct_close_transfer`, and for the game `two_slot_table_game_transfer` | Assumed outright, inside row 1 | A satisfying refresh assignment holds a certificate that verifies on Poseidon2 (`RDeployedSound`). Completeness of the deployed scheme (`V1RComplete`) | A recursion theorem for a circuit that computes the permutation it is modelled on. None is known |
| 9 | Ideal lane's clear checks to the deployed verifier | The ideal lane checks opened paths' hashes in the clear on the permutation. The deployed closing lane hashes them by rows on Poseidon2. `AnchoredExtractionFails` and `CoinCollisionExtracted` for a lift are bounded over a uniform permutation and not on Poseidon2 | Not stated as one proposition for this register, inside row 1 | Over a uniform permutation the first term is below `2^−54` (`rAlignedFreeAnchors_of`). The two halves are two experiments | A statement that joins the Poseidon2 half and the uniform half in one experiment |
| 10 | Honest prover as a machine in a profile | The honest side of `Argued.SeparatedMilestone`: `Argued.HonestSide` at three profiles of its own | **Not a premise of the theorem** (choice 7). Proved at some profiles for truncated tables at the reference block (`v1_free_truncated_honest_side`). Those profiles hold tables with no stated bound | The honest family restores 72 times and asks no query | The honest prover as a computing machine with stated control and time |
| 11 | Joint satisfiability at the budget. Hypothesis `budget`, with rows 1, 2, 5 and 6 | That the four statements hold for one reduction whose seven error terms are within `v1ByteBudget` at `M = outer + inner + calls` (`ErrorTerms.Within`). Since 2026-12-30 it is a hypothesis of `two_slot_ivc_sound_within` and not of the theorem | **Assumed. Not provable with what exists.** It is the content of the theorem's hypotheses taken together | They hold together at errors 1 (`v1_free_final_composition_trivial`), which says nothing | Numbers with evidence for each term |
| 12 | Completeness of the opening argument | `CommitProtocol.ArgueComplete`. Where the ideal check can be won, the argument can be won | Not a premise of the theorem. A field of the honest side. Proved for truncated tables | `v1_free_final_accepts` | The opening argument as a definition with a completeness proof |
| 13 | The declared word's binding | The word is in no committed table. The lift replaces it by the word under the root on the queries asked (`Solved.free_lifted_spotAnchored_at`) | Inside row 1. Proved for the game with the query list. In the game's own knowledge statement the spot-check conjunct binds nothing (`spotChecked_encodedWord`) | `Solved.free_every_prover_at_no_run` | Nothing more for this theorem |
| 14 | An accumulator's content | A digest is the one exported by some satisfied refresh circuit (`IdealScheme.Written`). No statement ties it to a position of the extracted history | Inside row 1. Not stated (DR-051, section 23, item 2) | `walk_accumulated`, `coinClose_settled_trace` | `walk_accumulated` with the history's witness at that step |
| 15 | Runs of draws of the committed game. Hypothesis `runs` of `two_slot_ivc_sound_within` | `Game.RunsLe 72` for the committed game of every 32-byte seed, the opening argument's challenges included: no more than 72 draws follow one another with no message between them | Assumed. A fact of the row's steps, which are a parameter. Proved at 72 plus the steps' challenges for every row, given a pair of tables (`Row.runsLe`). Proved at 72 for the toy row (`v1ToyRow_runs`) and, for the verifier of field elements, for the truncated tables (`v1_free_truncated_runs`) | The defined part of the game has 72 draws on a path (`Argued.final_real_drawsLe`) | Done for the three planned rows (`Interfaces.row_runs`, DR-053, section 10). Left: a row that Rust registers |
| 16 | Number of proofs of work. Hypothesis `grinds` of `two_slot_ivc_sound_within` | The row's steps hold at most `2^26` proofs of work | Assumed. A number of the row's steps. Proved for the toy row, which has none (`v1ToyRow_grinds`) | With each site covered at 128 bits the grinding term is at most `work · sites / 2^128` (`OpeningVerifier.groundCost_le`, `Row.ground_le`). The paper's proof gives no proof-of-work credit at the fold sites, 8 a row (read; DR-053, sections 7 and 10) | The pinned row's grinding plan as a Lean value (DR-053, open item (a)) |
| 17 | The verifier accepts something. Hypothesis of `IdealRow.Accepting` | `IdealRow.Accepting 80000`: at every outer permutation, inner oracle and 32-byte seed the verifier accepts some string of at most 80,000 B for some statement | Assumed. **Not used by the proof.** It restricts the statement to rows whose verifier is not the one that rejects everything (`rejecting_ideal_sound`). It is weaker than completeness. **Proved for no row**: the toy row's accepted string is an honest string for Poseidon2 alone. **It may be false at a pinned row** (read; the falsity is inferred, 2026-12-30). It asks an accepted string at every seed, every outer permutation and every inner oracle. On a channel whose proof of work never passes, the opening verifier accepts nothing (proved outside the tree, not rechecked). If the inner type of a row with a proof of work holds such a value, the hypothesis is false there and the theorem says nothing of that row. That value is not constructed | `Row.Accepting` on Poseidon2 for the toy row (`v1ToyRow_accepting`) | An honest prover for the row over every permutation, or a toy codec that is honest at every permutation |
| 18 | The class of adversaries. Parameter `admits` | Any predicate on adversaries with no advice | A parameter. **The empty class satisfies `step` and the conclusion is then empty.** For the class of every adversary, `step` asks a printed family within a bounded profile for an unbounded computation and is false wherever such an adversary wins more often than `fserr` | None | A named class, for example the adversaries that a machine within a stated profile runs with oracle gates, and a proof that the simulator of the outer step and the prover of the inner step stay printed |
| 19 | The outer codec's draws. Hypothesis `positive` | `Codec.Positive`: every draw of the outer game is decoded from at least one squeezed element | Assumed. An interface property of the field `codec` of the row | It holds of any codec that squeezes for each challenge | The codec as a definition |
| 20 | Runs of draws of the outer game. Hypothesis of the outer runs | `Game.RunsLe 73` for the outer game of every 32-byte seed: the 72 draws of a path outside the opening argument and the draw of the session words | Assumed in the theorem. **Proved where some pair of tables exists at the seed** (`IdealRow.shape_runsLe`, from `Argued.final_runsLe` and `v1FreeReduced_fits`) | A pair of tables exists at the reference block for a shape that hosts an accumulator (`v1ToyRow_runs` takes it from `v1_free_truncated_accepts`) | A pair of tables at every block, map and seed |
| 21 | The outer queries are few. Hypothesis `few` | `outer + calls ≤ Q^12`, about `2^768` | A restriction on the parameters, not an assumption | | |


**Why row 5 was restated** (the first claim is Lean; the rest is inferred). A restoration is one draw of a challenge (`Restorer.restore`), and 72 is one pass over the 72 stages. The first version asked row 5 at 72 restorations for a class with a control of `2^64`. It said that every machine of that class is matched by a prover that never retries a challenge, with the whole cost of the machine's search inside `fserr = 2^−101`. The proved step over a uniform permutation gives `D · (Q + calls)` restorations for `Q` queries. With `D = 72` and `calls` near 800 that is more than 72 restorations for an adversary that asks nothing. A machine that tries many first messages and keeps one whose challenges suit it was not covered at any useful work. The first version's own estimate of that doubt, `2^28` tries, was low: it took the tree's machine for one permutation, of a control near `2^36`, and a machine of the class may use wider symbols. So the row was very likely false, and the statement was changed.

**What the proved outer step removed from the earlier list.** Queries are counted, so the inference from statement nodes to permutations is gone. The bound is on every path's queries, so expected work is gone. The outer permutation is uniform, so advice about a fixed permutation is gone from the statement with no advice, and advice is a stated parameter in the other. The outer simulator is constructed and its restorations are counted.

**What still makes row 5 doubtful** (inferred; nothing checks any of it).

- **The printed family.** The row asserts a family of provers that one machine within `attackC` prints. The proved outer step gives a simulator with coins that no machine prints, and the adversary of the model is not a machine. This is why the class is a parameter (row 18).
- **The session words.** The proposition holds the claim that 4 words, `2^256` values, separate the sessions of up to `73 · N` restorations. Two restorations with one session give the opening verifier the same challenges for two outer transcripts. The term is near `(73 N)² / 2^256` and is not derived.
- **The inner oracle is not a model of Keccak yet.** `IdealRow.channel` is any function of the inner oracle's value. Nothing says that the channel is a duplex on a permutation, that its capacity is 512 bits, or that its domain separation holds. For a channel that ignores the inner oracle the proposition is the earlier fixed-function hypothesis for the opening argument.
- **Grinding.** The term `ground(inner)` is the allowance `inner · sites / 2^128`. It is derived from no model of the hash: that each proof of work costs `2^bits` queries of a uniform oracle is the content, and it is inside the assumed step.
- **The seed as a salt.** As before: the field `tag` of the row may ignore the seed.
- **Advice beyond the guessing bound.** `two_slot_ivc_sound_with_advice` multiplies by `2^S`. The route of the literature is ePrint 2018/226, Theorem 1 (read from the paper's text): a bound in the bit-fixing model with `P` fixed points passes to `S` bits of advice at an added `6 (S + log γ⁻¹) · T / P + γ`. No bound of this verifier in the bit-fixing model is proved, so nothing better than `2^S` is claimed.

## 7. What is shown about vacuity, and what is not

**The milestone with the honest side separated** (Lean, `formal/ProtogaLattice/Proofs/IVC/Scheme/TwoSlotRFinalArguedSeparated.lean`, `formal/tests/V1R/TwoSlotRFinalFreeSeparated.lean`: `Argued.HonestSide`, `Argued.SeparatedMilestone`, `Argued.SeparatedMilestone.sound`, `Argued.SeparatedMilestone.weak_printer`, `Argued.SeparatedMilestone.target_ge_of_forgery`, `Argued.SeparatedMilestone.of_milestone`, `Argued.weak_printer_of_floor`, `Argued.finalHonest_of_accepted`, `V1FreeSeparatedMilestone`, `V1FreeSeparatedMilestone.sound`). `Argued.SeparatedMilestone` is `Argued.DirectCloseFinalMilestone` with its three conjuncts about honest machines moved to three profiles of their own. In place of a machine within the attack profile it asks two inequalities: the attack profile's control is at least the length of one accepted honest proof plus 14, and its time is at least `k + 2`. From these `Argued.weak_printer_of_floor` builds a machine within the attack profile that prints an accepted honest proof at one seed, so its chance is positive and not 1. `Argued.SeparatedMilestone.sound` uses the four statements and the bound and no field of the honest side. `two_slot_ivc_sound_elements_of_separated` is the theorem for the verifier of field elements from the milestone at `v1Attack k` and `v1Restorations P k`, with the runs of draws and with terms within the budget. The milestone is about the verifier of field elements and is not restated for the verifier on bytes.

**(a) For the verifier of field elements at truncated tables the honest side, the runs of draws, the opening assumption and the lift are proved. The table game's bound and the Fiat-Shamir step stay assumed.** This instance is one of `two_slot_ivc_sound_elements` and none of the present theorem: a truncated table is no commitment of 32 coefficients, so it is no `V1Row`. (Lean, `v1_free_truncated_honest_side`, `v1_free_truncated_runs`, `v1_free_separated_of_truncated`, `v1TruncatedParts`, `v1TruncatedReduction`, `two_slot_ivc_sound_truncated`, `honest_le_v1Restorations`).

- At the reference block with truncated tables, for every aligned map with a hosted accumulator, there are profiles at which the whole honest side holds with 72 restorations, and so at every larger number (`Argued.HonestSide.mono`).
- The committed game of the truncated tables has runs of at most 72 draws at every seed, so the hypothesis `runs` holds for them. The proof takes a pair of tables from an accepted proof string (`Argued.truncated_tables_of_accepted`).
- `v1_free_separated_of_truncated` now holds at every number of restorations from 72, with profiles and a floor that do not depend on the number. The restorations of the theorem are at least 72 where the committed game has a draw (`honest_le_v1Restorations`).
- `two_slot_ivc_sound_truncated` is `two_slot_ivc_sound_elements` at the truncated tables as parts. Its bound follows from three statements: the bound of the table game, the Fiat-Shamir step at the restorations of the theorem, and the budget on the factor, the Fiat-Shamir error and the table term. The opening assumption and the lift are theorems there, at errors 0, where the committed class holds a family.

So parts whose verifier accepts an honest proof meet every hypothesis of the theorem for field elements that is not row 1, row 5 or the budget. That is all this shows: rows 1 and 5 are not proved for the truncated tables either. It is not the succinct object (choice 4). The honest profiles and the floor of the separated milestone have no number: they come from an existence statement. The floor is one number for every `k`, so the truncated instance has the control of the separated milestone at `v1Attack k` for every large enough `k`, and no particular `k` is shown.

**(b) Degenerate parts of the verifier of field elements.** (Lean, `rejecting_never_broken`, `Argued.not_separated_of_rejecting`, `Argued.not_separated_of_breaker`, `v1_free_not_separated_rejectAll`, `v1_free_not_separated_acceptAll`.) **`two_slot_ivc_sound_elements` holds of parts that reject everything.** For parts whose committed game accepts at no end, the conclusion holds at 0 for every machine of every profile, with none of the hypotheses (`rejecting_never_broken`). The commitments may then bind nothing and the tags may ignore the seed. So the soundness theorem alone excludes no parts and says nothing of these. What excludes them is the separated milestone: with the opening argument that rejects everything it is false at every profile and every number, because its honest side asks an accepted proof. With the opening argument that accepts everything the milestone is false at every attack profile that admits one named machine, which prints an accepted proof of a statement with no valid run at every seed. That machine is a table of one string for each of the `2^256` seeds, so it is not shown to be within `v1Attack k` for any `k`. The argument that accepts everything is excluded at `v1Attack k` only by the hypotheses being false there, which is expected and is not a theorem.

Item (d) is about a row on the fixed Poseidon2 permutation and the statement before 2026-12-30, whose hypotheses `fs` and `budget` it names. Item (e) is about the present statement.

**(d) The verifier on bytes: the row that rejects everything is excluded, and the toy row is broken** (Lean, `formal/tests/V1R/TwoSlotIvcSoundToy.lean`: `v1ToyRow`, `v1ToyRow_accepts`, `v1ToyRow_accepting`, `v1ToyRow_broken`, `v1ToyRow_grinds`, `v1ToyRow_ground`, `v1ToyRow_runs`, `toyStatement_noValidRun`, `toyStatement_validRun`, `toyBytes_short`).

- **A row whose verifier rejects everything is no row of the theorem**: the hypothesis of `Row.Accepting` fails for it. The proof does not use that hypothesis, so the conclusion still holds of such a row, at 0. The hypothesis makes the statement not be about it.
- **`Row.Accepting` is not completeness.** It asks one accepted string at each seed, for any statement. A verifier that accepts one fixed string and no honest proof meets it.
- **One row meets `Row.Accepting`, `grinds` and `runs`.** `v1ToyRow` is a value of `V1Row` for every block. Its opening argument has no step and its check accepts every transcript, so the opening proof is the empty string and nothing reads the commitments. Its commit maps are constant. Its outer codec is chosen and not computed. Its outer transcript reads one bit of the proof, which selects one of two statements of no step: from the zero state to itself, which has a valid run, and from the zero state to the state of ones, which has none. The verifier accepts a proof of 959 B plus the aligned wire of the zero shape for each, at every seed (`v1ToyRow_accepts`). `runs` is proved at the reference block.
- **The toy row is a broken verifier** (`v1ToyRow_broken`): at every seed it accepts a string for a statement with no valid run. So the conclusion of the theorem fails at the toy row for a machine that prints that string, and the four assumed statements cannot hold together at it within the budget where the profile admits such a machine (inferred from `v1ToyRow_broken`; the machine is not built). **The theorem is not stated at the toy row.**
- **What this shows and what it does not.** The type `V1Row` is inhabited, the verifier on bytes accepts bytes, and the three hypotheses about the row alone can be met. It shows nothing about a row with a real opening argument. **No row is known at which every hypothesis of the theorem holds**, and none is known at which `table`, `opening`, `fs` and `lift` are proved. For the verifier on bytes there is no counterpart of the truncated instance of item (a).

**(e) The statement in the ideal model, checked against degenerate objects** (Lean, `rejecting_ideal_sound`; the rest is inferred from the definitions).

- **A verifier that rejects everything** has the conclusion at 0 for every class and fails the hypothesis of `IdealRow.Accepting`. Excluded.
- **The empty class** satisfies `step` with any numbers, and `Sound` then holds of no adversary. Not excluded by a hypothesis. A reader who claims `step` names the class.
- **An inner oracle with one value** makes the inner oracle a fixed function. The model allows it: `Inner` is any finite inhabited type. The statement is then the earlier one for the opening verifier's channel, with the outer step still proved.
- **The toy row** is a row on Poseidon2. As the field `row` of an ideal row it is not shown to have the hypothesis of `IdealRow.Accepting`: its `elements` is an honest outer string for Poseidon2 and for no other permutation. It is also not shown broken in the ideal model. **No row is known to have the hypothesis of `IdealRow.Accepting` in the ideal model.** The earlier statement had one, the broken toy row.
- **A pinned row may fail the hypothesis of `IdealRow.Accepting`** (inferred, 2026-12-30; row 17). A row with a proof of work accepts nothing on a channel whose proof of work never passes. Then the statement is not about that row.
- **A verifier that accepts everything** is not built in the ideal model. If one is, `step`, `opening`, `lift` and `table` cannot hold together at it for a class that holds an adversary printing one bad string, as before.


**(c) Joint satisfiability is the assumption.** That the bound of the table game, the opening assumption, the Fiat-Shamir step and the lift hold for one reduction with error terms within the budget, for the succinct parts, is not proved and cannot be with what exists. Row 1 and row 5 are not provable at a fixed permutation at all. This record does not claim it. It is what a reader accepts or does not.

**The honest prover and the attack class.** No theorem says that an honest prover is an adversary of a class of the present statement. For `two_slot_ivc_sound_elements`, no theorem says that an honest prover is a machine within `v1Attack k`, beyond the table of one string of `v1Attack_weak_printer`, which needs `2^k` to be at least the length of that string in bits plus 14.

## 8. Where size and soundness describe different objects

Each of the nineteen items of the earlier version is marked. "Narrowed again" marks an item that the planned rows of DR-053, section 10, narrowed further. "Closed" means a Lean declaration removes the difference. "Narrowed" means part of it is a definition now and the named part is still an interface or an assumption. "Open" means nothing changed.

| # | Difference | Status | Lean, and what is left |
|---|---|---|---|
| 1 | **The first commitment.** `commit₁` was any function of the whole first message. No statement said that the commitment to the first table and the one the opening argument opens are one object | Narrowed | `OpeningInstance.commitFirst`: the row's commit map of the row's table of the message, 32 coefficients. Left: the table map `table₁` and the commit map are interfaces. Nothing says that the opening argument's check opens that commitment: `check` is an interface |
| 2 | **Encodings.** The map from the committed protocol's messages to the wire's fields was prose | Narrowed | Bytes to fields is a definition and canonical (`OpeningFinalProof.decode_iff`, `OpeningFinalProof.encode_injective`). Left: fields to the outer transcript's elements is the interface `Row.elements`, and the elements to the game's messages the interface `Row.codec` |
| 3 | **No decoder.** `cod` was a parameter and no Lean verifier read the counted bytes | Closed for the bytes | `OpeningFinalProof.decode`, `Row.verify`, `Row.verify_length`: the verifier accepts only encodings of final proofs. Item 2 holds what is left |
| 4 | **The opening is a number.** `argue` was any game with a verdict | Narrowed again | `OpeningInstance.argueGame`, `OpeningVerifier.verify`, `OpeningVerifier.verify_iff`: the game of a list of steps and its replay from bytes. The steps of the three planned rows are Lean values, 1,682, 1,682 and 1,635 steps, generated from Akita's records on the planner's files (`OpeningPinned.pinned`, DR-053, section 10), and Lean's decoder at those steps agrees with Akita's readers on real proofs and their mutants (DR-053, section 11, measured). Left: the bad sets and the check (DR-053, open item (b)); the public strings absorbed between the items (open item (k)); the rows are the planner's and no Rust registers them. Stage 1 without the norm check is a Lean function that accepts the three real openings and rejects the mutants of its last items that Rust rejects there (DR-053, section 12); it is not part of `check` yet, and the later checks are not modelled |
| 5 | **Truncated tables.** The only instance of the milestone has the tables as commitments | Open | It is now an instance of `two_slot_ivc_sound_elements` only. The verifier on bytes has the toy row, which is broken (section 7, item (d)). A planned row is a row once the interfaces of `OpeningInstance.Interfaces` are chosen, and none is chosen |
| 6 | **Which commitment.** The record described a rank-17 commitment of 8,704 B; the measured one is 471 B | Narrowed | The commitment of the theorem is `OpeningInstance.Com`, the 32 coefficients of the wire's commitment (DR-053, section 4). The profiles of the two commitments of each planned row are values, and the header Lean writes for each is the 215 bytes of a measured commitment (`OpeningPinned.pinned_headers`); the first commitment of the map with two tables holds 2 polynomials, which the format's profile could not say before `OpeningFinalProof.GroupProfile`. Left: the commit map is an interface, and no binding statement names it |
| 7 | **Which hash draws the opening's challenges.** Every draw was compiled on the Poseidon2 duplex | Narrowed again | `fiat_shamir_two_transcripts`, `Row.FiatShamir`, `twoTranscriptAccepts`, `byte_composition`: the opening verifier runs on its own channel, from the session that the outer transcript squeezes. The channel of a planned row is a value: Keccak in overwrite mode as the verifier runs it (`OpeningKeccak.boundChannel`, `OpeningInstance.KeccakInterfaces`), and with the public strings of the verifier's log it gives all 561, 561 and 545 challenges of the three real openings (measured; DR-053, section 12). Left: the public strings between the items are the interface `between`, of which Lean derives 33 of 143. The hypothesis is unproved (row 5) |
| 8 | **Grinding.** The Lean game had no such move and the bound no term | Narrowed | `OpeningVerifier.Step.grind`, `Row.ground`, `Row.ground_le`, `v1Ground_le`: the proofs of work are steps, and the grinding term is a summand of the Fiat-Shamir error, at most `work / 2^102`. Left: the term enters as an allowance in the assumed step `fs` and is derived from no model of the hash. The plan of each planned row is a value: its bits are those of the steps and every site is covered at 128 bits (`oneBlock_checked` and its neighbours), with 559, 559 and 543 proofs of work, so `grinds` holds (`Interfaces.row_grinds`). The losses are Akita's numbers and come from no bad set. The fold-response search is not in it (DR-053, section 7). The paper's proof takes no proof-of-work credit at the 8 fold sites of a row (read; DR-053, section 10). Since 2026-12-30 the term is at the inner queries, `P.row.ground inner`, inside the assumed inner step |
| 9 | **The measured shape and the Lean map.** | Open | |
| 10 | **The honest table was never opened.** | Open | |
| 11 | **Size is a statement about honest proofs.** The verifier accepted up to 82,740 B | Narrowed | `accepted_length`: the verifier accepts at most 80,000 B. The format bounds 82,724, 82,740 and 82,211 B are now theorems of the planned rows with no hypothesis (`OpeningPinned.pinned_length_le`), so the format alone does not give 80,000 B on any map. Left: no theorem bounds an honest proof's bytes, so the limit refuses the honest proofs above it (`withinLimit_iff`, `OpeningFinalProof.Within`), and no prover produces these bytes. 2026-12-30: on the map with one accumulator the length is a property of the format at a terminal budget of 22,365 B. The format bound of that row is 80,000 B exactly (computed: 51,796 + 1,107 + 22,365 + 4,732), and 40 of 40 openings on it were accepted with no refused attempt (measured). That row has another digest than the planned one. On the two maps with both accumulators no fixed budget of the row does this: at the worst nonces the limit leaves 21,852 and 21,836 B for the response, below the mean honest response of 22,152 B (the 21,836 B is proved outside the tree; the mean is measured). DR-053, section 13, has the recommendation |
| 12 | **The verifier's coefficient.** | Open | |
| 13 | **Kinds present.** | Open | The byte is a field of the decoded proof. Nothing ties it to the step count |
| 14 | **Ideal against deployed.** | Open | |
| 15 | **The Rust verifier that exists.** | Open | |
| 16 | **The setup and the seed.** No statement derived the key or the tag from the seed | Narrowed | The key is one key for every seed by definition (`OpeningInstance.fixedKey`), with the reason: the setup seed that our caller passes is a constant. That constant is our caller's choice and not the library's (read; section 1). Left: the tag is a function of the seed that nothing makes read it, and the opening transcript sees the seed through the interfaces `descriptor` and `start` |
| 17 | **Which maps.** | Open | |
| 18 | **The step count's range.** | Open | |
| 19 | **No bound on the length.** | Closed | `withinLimit`, `Row.verify_length`, `accepted_length`. The limit was chosen over the format bound because the format admits 82,211 to 82,740 B (DR-053, section 4; proved for the planned rows in `OpeningPinned.pinned_length_le`) |

Two differences are new with the verifier on bytes.

20. **The opening verifier's hash calls are not counted.** `P.calls` counts the outer Poseidon2 calls. `OpeningVerifier.Channel` is a triple of functions with no count. The bound's `N` therefore leaves out the opening verifier's own calls. Open.
21. **The outer transcript need not read every byte.** `Row.elements` is any function of the decoded proof. Nothing says that the two transcripts together read every field. A byte that neither reads can be changed in an accepted proof. This does not affect the bound and it is a difference from a verifier that binds its whole proof. Open.

One difference is narrowed by a measurement, 2026-12-29.

22. **The Lean decoder had never read real bytes.** Narrowed, measured (DR-053, section 11). Lean's decoder of the opening proof stream, at the items of the three planned rows, was run on the three opening proofs of seed 1 and on 53,867 altered strings, beside Akita's readers. It decodes each proof and re-encodes it to the same bytes, with the item boundaries of the Rust reader. Lean refused 5,957 altered strings and Rust refused each of them at the same item. Rust accepted 146 strings, each the unaltered proof, and Lean decodes them. No string is decoded by one and refused by the other. Left: the final proof's outer bytes, which no Rust produces; one seed a map; the checks.

One difference is narrowed by a measurement and a definition, 2026-12-30.

23. **The opening verifier's computation was an interface at every part.** Narrowed (DR-053, section 12). Values now: the transcript and the proofs of work, the challenge codec, and Stage 1 without the norm check. Measured: Lean's transcript gives every challenge and every word of a proof of work of the three real openings, and Lean's Stage 1 accepts at each of the 21 levels. Proved: two different Stage 1 round messages of degree `d` agree at no more than `d` challenges (`OpeningStageOne.advance_agree_card_le`). Left as interfaces: the public strings, the descriptor, `check` (Stage 1 is not wired in; the reduction, the ring-switch, the norm check, Stage 2, Stage 3 and the terminal check are not modelled), `bad`, and the commit maps. Rows 1, 5, 9, 10 and 12 to 18 are unchanged.

Four differences are new or changed with the ideal model, 2026-12-30.

24. **Item 7, the hash of the opening's challenges.** Narrowed. The channel is now a function of a uniform inner oracle (`IdealRow.channel`). Left: the Keccak duplex of the planned rows is a Lean value (`OpeningKeccak.channel`, item 23), but `IdealRow.channel` is not tied to it and no permutation under it is the ideal object, and the inner step is unproved.
25. **Item 20, the opening verifier's calls.** Narrowed. The adversary's queries of the inner oracle are a parameter of the statement, `inner`. Left: the verifier's own calls on the channel are still not counted, because the channel has no count.
26. **The model and the deployed functions.** New. The theorem is about a uniform outer permutation and a uniform inner oracle. The verifier whose bytes are measured uses Poseidon2 and Keccak. The step between them is heuristic and is stated once, in the theorem's docstring.
27. **The size result is for one fixed permutation and the soundness result for all.** New. The measured proofs and the planned rows are honest proofs on Poseidon2. The hypothesis of `IdealRow.Accepting` asks an accepted string at every permutation, and no honest prover is defined over a permutation that is a parameter.

**Hypotheses that are still about something other than the real verifier.**

| Hypothesis | What it is about | What the real verifier has |
|---|---|---|
| `table` | The table game of `v1FreeReduced`, whose register hashes by rows on the fixed Poseidon2 inside the circuits, for provers with a uniform outer oracle. The collisions of the five fixed sponges (row 7) and the step from ideal to deployed circuits (rows 8 and 9) are inside it | The same circuits. The hypothesis is still about a fixed function and mixes it with a uniform one that the game does not use for its register |
| `opening` | The committed protocol of the row, whose commit maps, steps, bad sets and check are fields. Its first table is of a type that cannot hold about `2^25` cells of the committed block (row 2) | Akita's commitment and opening argument, which no Lean definition gives |
| `step` | The row's channel as any function of an inner oracle; a class of adversaries that is a parameter | Keccak in a defined duplex mode |
| `lift` | The map between two trees of Lean games | No counterpart; a proof obligation, not a property of the verifier |
| `positive`, the outer runs | The row's outer codec, a field; the outer game | The pinned transcript's encoding, which no Lean definition gives |
| the hypothesis of `IdealRow.Accepting` | Every permutation and oracle. It may be false at a pinned row (row 17) | One permutation, and an honest prover that is measured and not defined |
| the row `P` | Any value of `OpeningInstance.IdealRow` | The pinned verifier. Nothing says that the row is its |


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
- **Mutation.** 0 accepted of 23,149 sampled mutants, 5,039 on the real one-step proof and 18,110 on three openings, and 0 of 149,440 in a pass over every byte of one opening (measured). No Lean decoder ran on these bytes then. One has run since on the three openings of seed 1 and their mutants (DR-053, section 11).

**A larger sample, 2026-12-30** (measured; the prototype report is outside this repository). The same probe in its mode with the real witness, seeds from 1001, 318 openings a map, 954 in all. The opening's upstream verifier accepted every one.

| Map | Opening, min / median / max | Total, min / median / max | Worst margin | Over 80,000 B |
|---|---|---|---|---|
| Both accumulators, one table of `2^26` | 74,607 / 74,715 / 74,805 B | 79,627 / 79,735 / 79,825 B | 175 B | 0 of 318 |
| Both accumulators, two tables of `2^25` | 74,644 / 74,711 / 74,808 B | 79,680 / 79,747 / 79,844 B | 156 B | 0 of 318 |
| One accumulator, one table of `2^25` | 74,432 / 74,504 / 74,590 B | 79,164 / 79,236 / 79,322 B | 678 B | 0 of 318 |

- **The openings are 74,432 to 74,808 B.** An opening here is without the two commitments. Akita's part in the tables above is the opening plus 958 B.
- **The worst margins are 175, 156 and 678 B.** They replace the 212, 179 and 701 B of the 30 seeds.
- **Each total is still a sum** of a measured opening and Lean's count of the bytes outside it.
- **What varies** (measured). The terminal response is 22,153 B with a standard deviation of 30 B. The nonces are 573 or 557 B with a standard deviation of 1.4 B. Every other byte is fixed by the row.
- **The sample reaches 3 standard deviations.** The limit is 8.5 to 9.1 standard deviations above the mean on the two maps with both accumulators. Past the sample everything is a model. A Gaussian fit gives a first attempt over the limit with probability `2^−64`, `2^−56` and `2^−491` on the three maps (inferred).
- **No theorem bounds the honest proof as the source stands.** The honest prover refuses a response only above the caps that the verifier enforces, so its longest proof is the format bound: 82,724, 82,740 and 82,211 B (read and computed).
- **The prover is deterministic** (measured: one input gave the same bytes in two processes). A proof over the limit stays over it when it is made again.
- The table has 20.5% real cells, as before.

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

The tool agrees with DR-041's 130.65 and sits one block size below the textbook table. Its ℓ∞ mode did not return in 9 minutes on the chain instance and was stopped. The opening argument's own instances were not estimated in this run. They were estimated on 2026-12-30 for the planned rows (DR-053, section 9).

**Under the direct close the folding commitment is not on this theorem's path.** The final verifier of the direct close opens neither lattice accumulator, and no hypothesis of the theorem is about Module-SIS for the folding key (DR-044, limitation 2; TRUST.md, rows on DR-044 and DR-045). The estimates above say how hard it is to break the binding of the folding commitment. They give this theorem no assurance and it needs none from them. The Module-SIS instances that the theorem does depend on are the opening argument's own, inside the kernel term of row 4. DR-053, section 9, lists those of the planned rows with the community estimator's output on 28 of them: the weakest is 121.18 classical and 109.98 quantum bits under a conservative conversion (measured, 2026-12-30). That run does not reproduce the library's own label of 169 bits, and the two compression maps of each commitment are not in it.

## 11. Inherited from TRUST.md

| Item | What the statement inherits | Status |
|---|---|---|
| Lean kernel, toolchain `v4.36.0`, Mathlib | Every theorem | Trusted |
| The statements as read by people | `Row.verify`, `Row.Break`, `NoValidRun`, the profiles | Trusted |
| Challenges uniform in the challenge field | Every stage error | Assumed with the sponge model |
| Poseidon2 as fixed permutation, SHAKE for tags and key | Rows 1, 5 and 7 | Assumed |
| The claim with no valid run at v1 is a claim of no step (`v1_nontrivial`) | The event is not empty | Proved, weak |
| Reading of `n` steps as `n − restCount` application steps | The event | Proved (`scheduledRun_iff_application`) |
| No zero knowledge | The final proof hides nothing by any statement | Recorded |

## 12. Limitations

1. **No zero knowledge** (choice 1).
2. **Classical adversaries only** (choice 2).
3. **The four assumed statements are proved for no row**, and the numbers of the earlier budget have no evidence (sections 4 and 6). Two of those numbers, the kernel term and the lift error, are not reachable by the published reductions, and the setup term has no referent (section 4).
4. **The row is a parameter.** The theorem is about whatever commit maps, steps, bad sets, check, channel, grinding plan, format numbers, tag, outer codec and outer elements are supplied. Nothing says that a row is the pinned verifier's or that its commit maps bind. For the row of a real opening argument nothing is known to hold.
5. **The hypothesis of `IdealRow.Accepting` is weaker than completeness, the proof does not use it, and no row is shown to have it in the ideal model** (section 7, item (e)). It may be false at a pinned row (ledger row 17). No theorem says that the verifier accepts an honest proof.
6. **The bound is a function of the queries and no fixed advantage.** At the earlier budget and `2^64` queries it is `2^−36`. No target is decided.
7. **The adversary is bounded by its queries and by a class that is a parameter.** No class is named, and the empty class makes the statement empty (section 5). Advice is covered by the guessing bound `2^S` alone.
8. **The model is ideal and the inner step is unproved.** Replacing the uniform outer permutation and inner oracle by Poseidon2 and Keccak is heuristic. The inner step of the transformation is a hypothesis in the ideal model, and section 6 lists what makes it doubtful. The table game's hypothesis is still about Poseidon2 inside the circuits (section 8).
9. **The verifier's calls and the runs of draws have no numeral.** `calls` is a definition from the outer codec and leaves out the opening verifier's hash calls. The hypothesis of the outer runs is proved where a pair of tables exists (`IdealRow.shape_runsLe`). The hypothesis `runs` of `two_slot_ivc_sound_within` is proved at the three planned rows (`Interfaces.row_runs`).
10. **The bound is a mean over the seed.**
11. **No final proof object exists.** Every accepted string has at most 80,000 B because the verifier checks it; no theorem bounds an honest proof's bytes (section 8, item 11).
12. **The evidence behind row 1 is about ideal objects** (DR-051, sections 19, 22 and 23).
13. **Five questions were not examined.** The review of 2026-12-30 gave each to one reader, and the five readers produced nothing. Nothing is known about them from that review.
    - Whether the heuristic step from the uniform permutation and oracle to Poseidon2 and Keccak can be supported.
    - An estimate of the opening's Module-SIS instances in the infinity norm.
    - The risk from the ring and module structure of those instances.
    - What the library's own label of 169 bits measures.
    - Whether the two compression maps of a commitment bind.
14. **`opening` cannot hold at a real row as the first table is typed** (ledger row 2; the falsity is inferred).

## 13. Files and audits

Files: `formal/ProtogaLattice/Proofs/IVC/Scheme/TwoSlotRFinalArguedSeparated.lean`, `TwoSlotRFinalArguedParts.lean`, `TwoSlotRFinalArguedRuns.lean`, `formal/ProtogaLattice/Proofs/Compression/Opening/Transcripts.lean`, `ByteVerifier.lean`, `IdealLeaves.lean`, `IdealPermutation.lean`, `IdealPermutationRow.lean`, `IdealPermutationAdvice.lean`, `formal/tests/V1R/TwoSlotRFinalFreeSeparated.lean`, `formal/tests/V1R/TwoSlotIvcSound.lean`, `formal/tests/V1R/TwoSlotIvcSoundToy.lean`, and for the planned rows `formal/ProtogaLattice/Proofs/Compression/Opening/Pinned/` with `formal/tests/V1R/TwoSlotROpeningPinned.lean`. Audits: `formal/tests/Meta/FinalSeparatedAxioms.lean` and the audit lines of the test files, `formal/tests/V1R/TwoSlotROpeningInstance.lean` included. Every audited theorem depends on `propext`, `Classical.choice` and `Quot.sound` and on no other axiom.

## 14. Tried and refuted

Recorded on 2026-12-30 so that nobody tries these again without a new idea. Each line is a claim of the review's idea notes and the verdict of a skeptic who read the tree at `86a0a2aa`. The notes and the verdicts are outside this repository. The evidence of each verdict is read source, reruns of scratch files and arithmetic, and is not repeated here. **No standing proposal of the review moves an assumed share of the bound to proved in the theorem as stated** (read, every verdict).

| Claim | Outcome | Why |
|---|---|---|
| A specialisation of the tree's sponge theorem removes the outer half of the Fiat-Shamir hypothesis and gains 0.4 bits | Refuted | The tree already has it: `two_transcripts_uniform_le_sim`. The sponge term is added to the bound. It replaces no line |
| A query-counting model removes the Fiat-Shamir hypothesis and gains 0.4 bits | Refuted | The theorem already counts queries over a uniform permutation. The inner step is not proved for the verifier on bytes. The machine profile cannot leave `table`, whose register hashes on the fixed Poseidon2 |
| Price the handoff of the session over a uniform outer permutation as a new term | Refuted | The outer step is already proved. The clash of two sessions lives inside `IdealRow.InnerStep`, over up to `73 · N` restorations. The formula is checked by no lemma |
| A key and a tag that read the seed repair two hypotheses that cannot hold | Refuted | The kernel row bounds `PathSolved` of a strategy, not the printing of a vector, so a stored kernel vector does not by itself falsify it. A seeded key makes Lean differ from Rust |
| `opening` follows at its exact numbers from row knowledge, prefix locality and a collision map | Refuted | The sketch covers two of the three conjuncts. The kernel bound stays a hypothesis on the new strategy. `Rewinder` is a finite tree, so the step with independent copies does not apply as written |
| Move the kernel number into the conclusion as a solver's success and gain 0.09 bits | Refuted | No gain: the number returns as a term of the conclusion with no bound, and a new hypothesis enters. The proposed statement does not type-check. The adversary of the model is an oracle computation, so the solver built from it is no machine |
| Two degenerate instances satisfy every hypothesis | Refuted | Neither is built. `IdealRow.Accepting` is known for no row, so "every hypothesis is provable" fails |
| A better proximity-gap theorem reduces `table` | Dead end | Agreement at the unique-decoding radius is already free of hypotheses in Lean. The Johnson regime gives at most 1.59 bits on a proved term |
| A Merkle extraction bound reduces `table` | Dead end | Already proved over a uniform permutation. At `k = 91` of the earlier work parameter it is `2^−34.3` of the table budget |
| Another number of spot checks reduces `table` | Dead end | The error is a Lean theorem. 134 positions use `2^−11.1` of the table budget, and 122 would do |
| A batching step of the table game holds an assumed error | Dead end | Every batching step has a proved bad set |
| A transcript lemma for the certificate inside the circuit discharges part of `table` | Dead end | `compiled_sound` exists and never enters the top theorem. No oracle-model theorem reaches rows that compute the permutation |
| Tighter counting of restorations gains 0.37, 0.6 or 3.6 bits | Overclaimed | Corrected to 0.06, 0.06 and 0.05 bits of the bound. The longest run of draws is 6, not 2 or 3. The term that restorations multiply is 3.74% of the bound. The 258 was the unit of the earlier cost model, and no transcript argument recovers it |
| Proof-of-work credit at the 8 fold sites of a row | Not supported | ePrint 2026/1983, page 71, says a fold term is not reduced by proof of work (DR-053, section 10) |
| The strict-time form of Remark 10.50 doubles the kernel term | Corrected (measured on the rendered page 104) | The form has a square root |
| The address form of the opening's error gains 1 bit | Overclaimed | At most 0.06 bits. Its model is a random oracle with one address a stage, not a duplex sponge |
| The advice range falls from `k ≤ 78` to `k ≤ 34` | Moot | Neither the premise nor the range is in this record since the restatement |
| Restating or zeroing a parameter of an unproved hypothesis gains 0.09 to 0.19 bits | Overclaimed | Three notes do this. Nothing moves to proved. Count 0 |
| A byte facade over Poseidon2 for the opening's transcript | Dead end | A word of `F_q` read as 8 bytes is `2^−58` from uniform, and ePrint 2025/536, Theorem 6.1, charges that for each query |
| Prove `lift` at the earlier budget by a rewinding lift | Dead end (inferred) | Section 4. No lower bound for lifts that do not rewind exists |

One proposal removes a hypothesis outright with a proof checked outside the tree: one pathwise hypothesis in place of `lift` and `table`, which the pair implies. It is for the composition over a fixed oracle and is not ported to `IdealRow.ideal_composition`. The new hypothesis is as unproved as `table`. It is not adopted here.

## 15. Open for the owner: numbers that bear on the reserved decisions

**Nothing in this section is decided and nothing is recommended.** The owner keeps five decisions: the bit target and the cost model; a larger challenge field or repetition; when Rust work starts; zero knowledge; quantum adversaries. The numbers below are from the review of 2026-12-30, with its labels.

**Bit target and cost model.**

- The firm gain over every standing proposal of the review is about 0.5 bits of the bound (computed from the corrected verdicts). 0.4 of it needs a fork of the Rust transcript.
- The term that the restorations multiply is 3.74% of the bound, 19,584 of 524,288 units (computed). Its ceiling is 0.055 bits.
- The 258 turned a control into statement nodes. It is 8.01 bits against the control and nothing against the work (computed).
- The kernel term through the published reduction needs about 158 to 164 bits plus `log₂ N` of Module-SIS, with one unit of work for each run (assumed). On file: 121 to 169 bits, and about 186 in one model (section 4; DR-053, section 9).
- The same term is near `N² · 2^(54.76 − λ)` on the row with one block (computed). At `λ = 169` it is within the kernel budget for `N ≤ 2^9.2` and passes the whole bound `N / 2^100` from `N = 2^14.2`. At `λ = 186.2` the two thresholds are `2^26.4` and `2^31.4`. The strict form with linear advantage needs 271.5 bits at every `N`.
- Tree sizes: `2^47.59` and `2^48.35` with the present checkpoints, `2^46.35` with one checkpoint (computed).
- Two readings of bit security at `k = 0` of the earlier work parameter give 97.71 and 95.92 bits (computed). The definition of ePrint 2018/077, Definition 8, is work over advantage with a stated range of work (read).
- A class with a strict bound on time, reached by Markov's inequality, halves the exponent: `2^−35` in place of `2^−72` at `k = 20` of the earlier work parameter (computed).
- Advice. The proved bound has the factor `2^S`. The form of the bit-fixing route is `S · N² / 2^256` (read: ePrint 2018/226; the composition is inferred). The best attack that the review names is `S / (640,000 · 2^256)`, a gap of `N²` (one note; not checked).
- The sponge term is `(N² + N) / (Q^4 − 1)`, which is `2^−112` at `N = 2^72` (computed). The cheapest attack on the outer sponge alone is a collision of capacities near `2^128` calls of the permutation (inferred).

**A larger challenge field, or repetition.**

- The largest draw of a stage is `270 / q² = 2^−119.92` (proved outside the tree). The 72 draws sum to `1.352 · 2^−119` at the exact degrees and `7.16 · 2^−119` at the classes that Lean proves (computed).
- The opening's weight a query with no credit at the fold sites is `2^−118.42`. The sums over the sites are `2^−114.70` to `2^−114.99` with no proof-of-work credit (measured).
- A shift query buys 0.9125 bits at the radius 15/32. 132 queries give `2^−120.455`. Eight more bits cost 9 queries a step (computed).
- A fixed target of `2^−100` allows 101 calls of the permutation in the present form of the bound, and 87,369 to 174,738 in the sharp form (computed in the notes).
- An extractor that does not rewind would need a transform of the Fischlin or Pass kind (ePrint 2024/1724, 2026/1679), which is repetition (read).
- Rank 2 at the root lifts the weakest Module-SIS instances to about 256 conservative quantum bits at no commitment byte (read and computed). The outer matrices of fold 1 (118.19), of the group of `2^26` (122.43) and of fold 4 (125.08) stay. One more rank at fold 4 costs 512 B against a margin of 156 to 175 B.

**The start of Rust work.**

- One transcript for both verifiers, on the outer Poseidon2 sponge: 8 to 12 days of Rust, a fork of the two transcript crates, a new challenge codec and protocol version. 0 proof bytes, 345 to 370 more calls of the permutation, 1.2 to 1.3 ms more on a verifier of 7.1 to 7.7 ms, and the honest prover's hashing for proofs of work from about 2 ms to about 10.8 ms (the calls are measured; the days are the skeptic's). The pinned upstream verifier stops being the reference and the real bytes must be captured again.
- The route that keeps two transcripts needs no fork and 16 to 25 days of Lean. Two permutations stay in the model.
- No Rust registers the three planned rows. The outer bytes have no Rust codec. No Rust verifier has the check of 80,000 B (read).
- Three changes each force a new capture of real bytes and mutants: the budget of 22,365 B changes the digest of the row with one accumulator; another coding of the response changes the wire; rank 2 regenerates three rows.
- The differential test of the checks would cost about 22 core-hours of the Lean interpreter on the 53,867 existing mutants (computed).
- The recommendations of DR-053, section 13, need Rust: the outer transcript of the direct close has none, and the terminal search that knows the limit needs a patched copy of the prover's fork.

**Zero knowledge.**

- A terminal search that tests the length changes the distribution of the response by at most the rate of refusal, in total variation (inferred).
- A refused terminal attempt shows in the 12-bit nonce of the fold response (one note).
- Fitted rate of refusal at the first attempt: `2^−64`, `2^−56` and `2^−491` on the three maps. At the budget of 22,365 B it is `2^−37` to `2^−42`, and under a slimmer codec alone `2^−17` to `2^−25` (inferred from fits). The samples are tables with 20.5% real cells.

**Quantum adversaries.**

- Every Fiat-Shamir theorem that this record cites is classical (ePrint 2025/536, 2026/1983, 2021/1377). No note of the review gives a bound with a quantum oracle.
- The outer and opening cells of radius 7 read 110 conservative quantum bits by the Euclidean conversion and above 169 in the planner's infinity-norm model (measured and read; DR-053, section 9). One note reads about 498 quantum bits in a third model. The planner's gate is "ADPS16 quantum, LGSA shape, at least 169 bits" (read).
- The estimate on file for the folding commitment is 144.25 classical and 130.91 quantum core-SVP bits (section 10). The folding commitment is not on this theorem's path.

## Changelog

- 2026-12-30: **corrections from a review of the assumptions, two prototypes and an estimator run. No Lean statement changed.** Section 4: the kernel number and the lift number of the earlier budget are marked not reachable by the published reductions, and the setup number as having no referent; all three stay assumed and no other budget is chosen. Ledger: row 1 (the caps of the ideal-lane evidence), row 2 (`opening` cannot hold at a real row as the first table is typed), row 4 (the kernel number; the matrices are now listed and estimated in DR-053), row 6 (the lift), row 16 (no proof-of-work credit at fold sites) and row 17 (the acceptance hypothesis may be false at a pinned row). Section 1 and section 8, item 16: the constant setup seed is our caller's choice and not the library's. Section 8, item 11: the length is a property of the format on the map with one accumulator at a budget of 22,365 B, and on no map with both accumulators. Section 9: a sample of 954 openings, 74,432 to 74,808 B, with worst margins of 175, 156 and 678 B. Section 10: the opening's instances are estimated in DR-053, section 9. Section 12: limitations 3 and 5 extended, limitation 13 (five questions that were not examined) and limitation 14 new. New section 14, tried and refuted. New section 15, numbers for the decisions that the owner keeps; nothing there is decided. Docstrings of `Opening/Pinned/Rows.lean`, `Pinned/Runs.lean` and `Opening/Transcripts.lean` now name `two_slot_ivc_sound_within` for `grinds` and `runs` and say that `fiat_shamir_two_transcripts` is no hypothesis of the top theorem.
- 2026-12-30: **the opening transcript of the planned rows is a Lean value, and Stage 1 is a Lean function, both run on real bytes** (DR-053, section 12). Section 8: rows 4 and 7 narrowed again, item 23 new. `Step.draw` holds a number of squeezed bytes.
- 2026-12-30: **the theorem restated in the ideal-permutation model.** The hypothesis `fs`, a Fiat-Shamir statement about the fixed Poseidon2 permutation and a fixed second function, is removed. The outer step is a Lean theorem over a uniform permutation (`two_transcripts_uniform_le_sim`, `IdealRow.viewChance_le_hybrid`): the adversary's opening bytes are kept out of the choice of the game by compiling the game that returns its path (`Game.leaves`), the simulator's restorations are `73 · (outer + calls)` and the error is `Duplex.spongeError`, both derived. The inner step is one named proposition in the same model, `IdealRow.InnerStep`, not proved. `two_slot_ivc_sound` keeps its name and is now about `IdealRow.verify`, for an adversary of a class with two query counts in place of the profile `v1Attack k`; the earlier theorem is deleted. New beside it: `two_slot_ivc_sound_with_advice` (the guessing bound `2^S`), `two_slot_ivc_knowledge` (knowledge at the committed tables), `two_slot_ivc_sound_within` (the bound at the earlier budget, `permSlack · M / 2^100 + spongeError`) and `rejecting_ideal_sound`. Sections 1, 2, 4, 5, 6, 7, 8 and 12 are rewritten for it. No target or cost model is decided.
- 2026-12-29: **the three planned opening rows are Lean values, and the decoder ran on real bytes.** The steps, the grinding plan, the commitment profiles and the size sums of the rows that the planner wrote for the three maps are values and theorems (DR-053, section 10). The hypotheses `grinds` and `runs` hold at a planned row (`Interfaces.row_grinds`, `Interfaces.row_runs`, the latter by the new `Row.runsLe_items`). The bad sets, the check, the transcript, the commit maps and the outer tag, codec and elements stay interfaces, so the theorem's assumed statements are shown at no real row. Lean's decoder agrees with Akita's readers on three real openings and 53,867 altered strings (measured). Changed in this record: the table of hypotheses and section 4 for `runs`, ledger row 15, section 8 (items 4, 5, 6, 8, 11 and 19, new item 22), section 9 (the last bullet), limitation 9 and section 13.
- 2026-12-29: **the theorem moved onto the verifier that reads the final proof's bytes.** A review showed that the statement about `Argued.directCloseFinalVerify` holds of a verifier that rejects everything and reads field elements through a free decoder. `two_slot_ivc_sound` is now about `OpeningInstance.Row.verify`: it refuses a string above 80,000 B, decodes with `OpeningFinalProof.decode`, runs the outer game on Poseidon2 and runs `OpeningVerifier.verify` on the opening bytes on a second transcript. The commitment type, the key as one key for every seed, the commit maps over interfaces and the opening argument as the game of a list of steps are the definitions of DR-053. What stays a parameter is one structure, `OpeningInstance.Row`. The Fiat-Shamir hypothesis is `fiat_shamir_two_transcripts`, with the grinding term as a summand of its error. New hypotheses of `Row.Accepting` and `grinds`; none removed. The earlier statement is kept as `two_slot_ivc_sound_elements` for the truncated tables. New in Lean: the module `Opening/ByteVerifier.lean`, the proof of `byte_composition`, `Row.byte_final_composition`, `accepted_length`, `v1Ground_le`, `v1ByteBudget`, and the toy row of `tests/V1R/TwoSlotIvcSoundToy.lean`, which meets `Row.Accepting`, `grinds` and `runs` and is a broken verifier. Changed in this record: the status line, the summary, sections 1, 2, 4, 6 (row 5, row 15, new rows 16 and 17), 7 (new item (d)), 8 (each item marked, two added), 12 and 13.
- 2026-12-29: **the theorem restated as a bound of work over `2^100`.** A review found the Fiat-Shamir hypothesis of the first version very likely false: it asked 72 restorations, one pass with no retry, for every machine with a control of `2^64`, at an error of `2^−101`. The theorem is now a family in a work parameter `k`, with a control of `2^k`, a work of `258 · 2^k` statement nodes, the restorations `D · (work + calls)` of the proved step over a uniform permutation, a budget whose shares grow with the work, and the bound `(work + calls) / 2^100`. The first statement is no corollary and is deleted. New hypothesis `runs`. New in Lean: `Argued.FinalParts.calls`, `runs`, `restorations` and `uniform_atMost`, the module `Scheme.TwoSlotRFinalArguedRuns`, `v1_free_truncated_runs`, `two_slot_ivc_sound_truncated`, `rejecting_never_broken`, `v1Attack_work`. Changed in this record: the summary, sections 1, 2, 4, 5 and 12, choices 3 and 8, ledger rows 5 and 11 and the new row 15, the two notes after the ledger, section 7, and four differences added to section 8. Six sentences of the first version are corrected: "narrow in time" (sections 5 and 12), "the count of the honest family" for the restorations (section 4), "far fewer than the `2^256` seeds" (section 6), "a key of `2^20` ring elements" as the object's key (summary), the `2^28` estimate (section 6), and "evidence that the shape of the statement can be met" (section 7).
- 2026-12-29: sections 9 and 10 gain the measurement with a real witness and the community estimator's output.
- 2026-12-29: first version.
