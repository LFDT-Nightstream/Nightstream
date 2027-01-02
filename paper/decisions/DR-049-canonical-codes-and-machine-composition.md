# DR-049: Canonical codes of the games, and composition of machines within profiles

Status: **Proposed**, 2026-12-27, pending the owner's acceptance and review. Section 6 added the same day. Lean only. Nothing here changes the protocol or the Rust code.

The record marks where each claim comes from. "Lean" means the named declaration in `formal/` proves it. "Argued" means this record derives it and nothing checks it.

## Summary

The open propositions on bounded provers took an encoding as a parameter (`Restorer.Codes`), and the library had no way to show that a machine built from two machines is within a profile. This record defines the encoding for the v1 table game and states composition for `MachineProfile.Admits`.

| | |
|---|---|
| Codes of one message | `BitCode`: a width, an encoder of that width, a decoder, and the set of values it reads back (`Sized`) (Lean) |
| Codes of a game | `BitCodes`: a `BitCode` at each node. `BitCodes.codes` is the `Restorer.Codes` they give (Lean) |
| What is proved of them | A sized move is read back, the view is injective on sized events, and the lengths are bounded by the width and the depth (Lean, `BitCodes.readMove_moveBits`, `BitCodes.view_injective`, `BitCodes.pos_length_le`, `BitCodes.view_length_le`, `BitCodes.moveBits_length_le`) |
| The v1 table game | `v1Codes`: width at most `2^35 + 129`, depth at most 137 (Lean, `v1BitCodes_within`, `v1CanonicalCodes`) |
| The v1 proposition | `V1RDirectCloseCompressedTransfer` is stated at `v1Codes` and takes no codes (Lean definition) |
| Tables past the declared size | The game reads no cell of the main table from `2^29` on, so a prover has the experiment of the prover with its tables cut there, and the bound of the proposition reaches it (Lean, `v1Setup_reads`, `Restorer.erase_relabel`, `V1RDirectCloseTableCut`) |
| An honest family in the class | At the reference block some profile prints a family that the game accepts with probability 1 on a claim with a valid run, so the proposition holds there at the error 1 (Lean, `V1RDirectCloseCompressedHonest`). The profile is existential and its machine is a table |
| Composition | `MachineProfile.then`, `MachineProfile.Admits.then`: a machine with no coins after another, within a stated profile (Lean) |
| Pairing | `MachineProfile.both`, `MachineProfile.Admits.both`: two machines with no coins on one input, printing both outputs framed (Lean) |
| The additive-fold assumption | Its class is over profiles and stages. It holds at a class that holds any given stage, through one kernel vector and a table machine (Lean, `TwoAccumulator.additive_fold_classes`, `v1TwoSlotStepsAdditiveClasses`) |
| The next stage's machine | On framed tapes, within the stage's profile plus a fixed overhead when the stage's machine prints at most `m` bits (Lean, `StageProduct.framed_next`). No lower bound |
| Not built | A machine that computes the view. An extractor for the additive-fold assumption that finds its output. The honest v1 prover within an explicit profile. Canonical codes of a committed table protocol. Each is in "What stays open" |

## Problem

- **The codes were free.** `two_slot_direct_close_compressed_transfer` and `opening_assumption` bound the families that a machine prints at codes that the statement takes. DR-048 section 4 records two limits: a decoder chosen with the seed can read a move that no machine finds, and a decoder that reads nothing empties the class. With no codes defined for v1, the v1 proposition was over an arbitrary pair.
- **The table game has no injective code.** A message of the game holds a function on `ℕ` (Lean, `Restorer.not_injective_of_tables`, `v1Setup_no_move_code`). A canonical code has to say which tables it reads.
- **No composition at the profile level.** `PhysicalTapeSequence.machine` and `PhysicalTapeFanout.machine` already run one machine after another and two machines on one input. They were used for machines of linear time (`PhysicalAffineProgram.compose`, `PhysicalAffineProgram.product`, `PhysicalBitProgram.At.compose`). No lemma stated them for `MachineProfile.Admits`, which is the predicate the open propositions use.

## Decision

### 1. Codes of a message and of a game

`Proofs/Compression/Game/BitCode.lean` and `Proofs/Compression/Game/CanonicalCodes.lean`.

- **A message.** A `BitCode` has a fixed width. `BitCode.read` takes the code from the front of a string, so codes concatenate with no separator (Lean, `BitCode.read_encode_append`). The encoder is injective on the sized values (Lean, `BitCode.encode_injective`).
- **The pieces.** `BitCode.unit`, `BitCode.bool`, `BitCode.nat` (a number below `2^w`), `BitCode.zmod` and `BitCode.fin` (little-endian at a width that holds the modulus), `BitCode.prod`, `BitCode.option`, `BitCode.vec`, and `BitCode.retractOn` for a type that embeds in a coded one.
- **A table.** `BitCode.table c zero n` writes the first `n` cells of a function on `ℕ` and reads back the function that is `zero` from cell `n` on. A table is sized when it is `zero` from cell `n` on (Lean, `BitCode.table_sized`). Two tables that agree below `n` have one code (Lean, `BitCode.table_encode_congr`).
- **A game.** `BitCodes g` holds a code at each draw and each receive. A position is written node by node: one bit that says whether the path goes on, then the coins or the message (`BitCodes.pos`). An event is a tag bit, then the answer, or the position and the coins drawn there (`BitCodes.event`). The view is the events one after another (`BitCodes.view`). A move is two tag bits and the query, the position, or the position and the output (`BitCodes.moveBits`), and `BitCodes.readMove` is the decoder.
- **Round trip and injectivity.** `BitCodes.readPos_pos`, `BitCodes.readEvent_event`, `BitCodes.readMove_moveBits`, `BitCodes.view_injective`: for sized positions, events and moves (Lean). No hypothesis other than size.
- **Lengths.** For codes at most `w` wide in a game at most `d` nodes deep (`BitCodes.Within`): a position has at most `d (w + 1) + 1` bits, a view of `n` events at most `n` times `BitCodes.eventBound`, a move at most `2 + |T| + d (w + 1) + 1 + |α|` bits (Lean, `BitCodes.pos_length_le`, `BitCodes.view_length_le`, `BitCodes.moveBits_length_le`).
- **Building them.** `BitCodes.ofDraw`, `BitCodes.ofRecv`, `BitCodes.bind`, `BitCodes.ite`, each with its `Within` lemma (Lean, `BitCodes.Within.ofDraw`, `BitCodes.Within.ofRecv`, `BitCodes.Within.bind`, `BitCodes.Within.ite`).

### 2. The trivial codes are excluded

DR-048 section 4 names two ways for the codes to make the proposition empty or false.

- **A decoder that reads nothing.** `BitCodes.codes_reads`: the decoder reads every sized move (Lean). So `Restorer.not_prints_of_unread` applies to no family of sized moves, and every family whose reached events and moves are sized is printed within some profile (Lean, `BitCodes.exists_prints_of_sized`).
- **A view that carries the next move.** The view of no events is the empty string and the view of a list is the concatenation of its events' bits (Lean, `BitCodes.view_nil`, `BitCodes.view_append`). An event's bits are a function of that event and of the node codes, and of no prover, seed or tape. That is the property proved.
- **Not proved: one machine computes the view.** The events have no encoding before this one, so "a machine computes `view`" needs a reference encoding of events to be a statement. None is defined. The missing lemma is in "What stays open".

### 3. The v1 table game

`Proofs/IVC/Scheme/TwoSlotRDirectCloseCoinCodes.lean` and `tests/V1R/TwoSlotRDirectCloseCanonicalCodes.lean`.

- **The node codes for any setup.** `DirectCloseCoin.bitCodes` takes a code for each kind of message (`DirectCloseCoin.MessageCodes`: the first message, the main message, the spot coins, a field element, a round message, the named claims). `DirectCloseCoin.bitCodes_within`: the depth is at most `2 n + 2 wVars + 13` for batches of at most `n` variables (Lean).
- **The v1 message codes.** A base-field element is 64 bits (`baseCode`), an element of the quadratic extension 128 (`fieldCode`), a Poseidon2 block 1024 (`blockCode`), a query 1025 (`queryCode`). The first message is `2^34 + 2^31 + 32322` bits and is sized when its depth is below `2^64` (Lean, `firstCode_width`, `firstCode_sized`). The main message is `2^35 + 128` bits: two depths of 64 bits and the table as `2^29` coefficients. It is sized when the depths are below `2^64` and the table is zero from cell `2^29` on (Lean, `mainCode_width`, `mainCode_sized`).
- **The output type is `Unit`.** The proposition's event reads the transcript and not the prover's output, and erasing the output keeps the probability (Lean, `Restorer.prob_erase_mapOut`). So `v1Codes` fixes the output type, and the v1 proposition no longer quantifies over it.
- **The bounds.** `v1BitCodes_within`: width at most `2^35 + 129`, depth at most 137. `v1CanonicalCodes` proves `V1CanonicalCodes`: the round trip, injectivity of the view, a position of at most `137 (2^35 + 130) + 1` bits, a view of `n` events of at most `n (2^35 + 1155 + 137 (2^35 + 130))` bits, a move of at most `1028 + 137 (2^35 + 130)` bits, and the two properties of section 2 (Lean).
- **Non-vacuity.** `tableMove_sized`: the restoration at a position whose main table is zero from cell `2^29` on is sized. `tableMove_same_code`: two tables that agree below `2^29` give one code, so the size bound cannot be dropped (Lean). `v1Codes_prints_of_sized`: every sized family is printed within some profile (Lean).
- **The proposition.** `V1RDirectCloseCompressedTransfer` is `two_slot_direct_close_compressed_transfer` at `v1Codes`. `V1RDirectCloseCompressedTransferGives` keeps its conclusions and adds one: a family with at most one restoration that is printed within no profile at `v1Codes` exists, by `v1Setup_unread`, since a table that is not zero past `2^29` is not sized (Lean). The class holds the provers whose tables have the declared size. The generic proposition is unchanged.
- **A table past the declared size is no escape.** `tests/V1R/TwoSlotRDirectCloseTableCut.lean`. The game after a main message is the game after that message with its table cut at `2^29`: the body, the depths and the opened cells are equal (Lean, `DirectCloseCoin.Reads`, `accSetup_reads`, `v1Setup_reads`, from `sharedGame_congr`). A map of messages that the game does not tell from the identity is a `Relabel`, and a prover with its positions mapped has the same experiment at every oracle and log (Lean, `Restorer.erase_relabel`), with the same restorations and queries. So under `DirectCloseCompressedSound` at a profile, a family whose family with cut tables is printed within the profile is bounded with its own tables (Lean, `DirectCloseCompressedSound.relabel`), and every family whose step counts and depths are below `2^64` has a profile that prints its cut family (Lean, `DirectCloseCompressedSound.reaches`, `V1RDirectCloseTableCut`). The main message stays a table on `ℕ`: the type was not changed to a finite table, and `v1Setup_no_move_code` and `v1Setup_unread` stay true. A step count or a depth of `2^64` or more is still outside every class, and no map brings it back, because the game reads both.
- **The class holds an honest family at the reference block.** `tests/V1R/TwoSlotRDirectCloseCompressedHonest.lean`. For a run on the schedule of 66 steps of `chainApp`, at every seed, a prover asks no query, restores at most 72 times, restores and names sized positions alone, and is accepted with probability 1 on every oracle on a transcript whose claim is not `NoValidRun` (Lean, `honest_sized`). Some profile prints the family, `DirectCloseCompressedHonest` holds there, and `V1RDirectCloseCompressedTransfer` holds there at the error 1 with no hypothesis (Lean, `V1RDirectCloseCompressedHonest`). The profile is existential: it is the one of `v1Codes_prints_of_sized`, a table of the family's moves, with no stated size.

### 4. The committed game at the toy protocols

`tests/Compression/OpeningCanonicalCodes.lean`. `acceptingBitCodes` and `revealingBitCodes` are the node codes of the committed games of `Committed.accepting` and `revealing`. At the canonical codes every family of provers is in the class at some profile, for codes of the queries, the answers and the output that size every value (Lean, `accepting_class_canonical`, `revealing_class_canonical`, and `accepting_class_bool` for Boolean ones). The assumption is false there for the argument that accepts everything (Lean, `accepting_not_assumption_canonical`).

### 5. Composition of machines within profiles

`Implementation/Machines/Cost/ProfileSequence.lean` and `Proofs/History/Extraction/Stage/Finite/Compose.lean`.

- **The longest output.** `MachineProfile.reach P` is `X + 1 + control · time`. A machine with no coins within `P` prints at most that many bits on an input of `n` bits (Lean, `MachineProfile.Admits.output_length_le`).
- **One after another.** `MachineProfile.then P Q` has control `P.control + Q.control + 43`, tape `P.tape + Q.tape`, and time `P.time + Q.time ∘ P.reach + 2 P.reach + 4`. `MachineProfile.Admits.then`: machines with no coins within `P` and `Q` that compute `f` and `g` give a machine within `P.then Q` that computes `g` after `f` (Lean). The machine is `PhysicalTapeSequence.machine`.
- **Two on one input.** `MachineProfile.both P Q` has control `P.control + Q.control + 62` and time `P.time + Q.time + 2 (X + 1) + 2 P.reach + 2 Q.reach + 7`. `MachineProfile.Admits.both`: the machine prints `FoldProjectionMachine.frame` of the two outputs (Lean). The machine is `PhysicalTapeFanout.machine`.
- **Typed maps.** `realizes_then`: two typed maps that machines compute compose within `P.then Q` when the first one's output encoding is the second one's input encoding (Lean).
- **Non-vacuity.** `FiniteStageAdvance.table_then_table`, `FiniteStageAdvance.table_both_table`: two table machines are within the profiles. `FiniteStageAdvance.tableThen_profile`: for two tables the control is the two controls and 43, and the time is `4 X + 9 + 3 c (X + 1)` at the first table's control `c` (Lean).
- **The time is not additive.** The second machine runs on the first one's output, which can be `control · time` long, and moving that output costs two passes. So `P.then Q` is not `P.plus c 1` for a fixed `c`. Composition with a fixed additive overhead holds only for a first machine whose output length is bounded by a fixed function of the input.
- **Coins.** Both lemmas are for machines with no coins, which is what `Restorer.Prints` and `realizes` use. `PhysicalTapeSequence.outputs` gives both machines the same input frame, so a machine with coins after another needs the coins split, which is not stated.

### 6. The additive-fold assumption at a class with stages

`Proofs/IVC/Scheme/TwoSlotLongRun.lean`, `Proofs/IVC/Scheme/TwoSlotAdditiveInstance.lean`, `Proofs/History/Extraction/Stage/CountableWire.lean` and `tests/V1/TwoSlotLongRun.lean`.

`two_slot_additive_fold_knowledge` took a wire, a class of profiles and an overhead `c`, and asked the next stage of every admitted stage within `P.plus c 1`. Its only known instances were at classes that admit no stage. This section records why, what changed, and the instance.

- **Blocker 1, the tape of the next stage.** `Stage.next` has the tape `st.Tape × E.Coins`, and `StageWire.tape` gives each type its own encoding. For some wire no machine within a given profile reads the stage's tape out of the product's (Lean, `StageProduct.projection_obstruction`, from before this record). When the product is coded as the framed pair of the coins and the tape, one machine does it within `P` plus 16 units of control and `X + 1` steps (Lean, `StageProduct.parent_run_plus`). So the blocker is the free encoding, and a framed code removes it at a fixed overhead.
- **Blocker 2, the time of the composition.** `MachineProfile.then` is over `P.plus c 1` in time whenever `P`'s time is at least half of `c`'s, and so at every profile that already holds one overhead (Lean, `MachineProfile.plus_time_lt_then`, `MachineProfile.plus_time_lt_then_succ`). This is a fact about the general lemma's profile and not a lower bound on machines.
- **What the next stage's machine costs.** The general lemma pays two passes over the first machine's longest output, `control * time` bits. When the first machine prints at most `m` bits on every input, the composition is within `P.thenShort Q m`, whose time is `P.time` plus a constant (Lean, `MachineProfile.Admits.thenShort`). On framed tapes this gives the next stage within `P.plus (framedOverhead m) 1`: scan the pair, run the stage's machine, look the record up in a table over the strings of at most `m` bits (Lean, `StageProduct.framed_next`, and `StageProduct.framed_report` for the extractor that writes one break). The overhead is fixed in `P`. Its time is `X + 3 m + 6` and its control is exponential in `m`. The premises hold for a hardwired stage (Lean, `StageProduct.framed_report_hardwired`).
- **The shape of the overhead.** Constant in `P` when the records have a fixed bound `m`. Under a real extractor the pending record grows by one witness per stage, so `m` grows along a chain and the table with it. A machine that rewrites the record in place instead of looking it up would cost time linear in the record. Neither is `P.plus c 1` for one `c` along a chain of growing records (Argued).
- **No lower bound.** A hardwired stage has a next stage at an additive overhead, so no lower bound holds for every stage. For a stage whose machine prints long records, a lower bound on every machine for the next stage is a statement about the time of Turing machines with an additive constant, and nothing here proves one (Argued).
- **Why the class changed.** A class of profiles bounds neither the tapes nor the records of the stages that a profile admits: the constant machine computes a stage on any tape. Both instances above need such a bound. `AdditiveStep` and `two_slot_additive_fold_knowledge` now take a class of profiles and stages, and conclude that the next stage is in the class at `P.plus c 1`. The premise `∀ k < n, inClass (P.plus c k)` of `knowledgeSound_of_additive_fold` became `inClass P` of the first stage, and its conclusion gained the class of the last stage. The earlier form at a class of profiles that is closed under `plus c 1` gives the new one (Lean, `additiveStep_of_profiles`).
- **`opening_of_additive`.** It took the control and the time of the constant machine. It now takes one machine within `P` that computes the hardwired stage, which the constant machine gives (Lean, `hardwired_admitted`). The table class has time `X + 1`, below the constant machine's `n + 2`, so the earlier premises could not hold there.
- **The instance.** At `tableClass`, the profile `boundedProfile bits width` with the stages of `stageBounded`, on tapes encoded by their index, a break of the relations gives `AdditiveStep` with no error and overhead zero (Lean, `additiveStep_of_break`). For the two-slot scheme with a key with more Boolean inputs than commitments and a Module-SIS bound `β ≥ 1`, every stage is in such a class (Lean, `LaneTwoSlotIVC.additive_fold_classes`, `TwoAccumulator.additive_fold_classes`). At v1 with 9 and 10 children the three consumers hold at that class for every adversary (Lean, `v1TwoSlotStepsAdditiveClasses`).
- **Stage encodings exist.** The instance is for every `base : StageWire X.types`. The scheme's types are countable, so such encodings exist (Lean, `exists_stageWire`, `LaneTwoSlotIVC.exists_stageWire`). They are chosen and not computed.
- **What the instance is.** The extractor writes one hardwired kernel vector and the machine is a table over every record the stage reaches. It shows that the assumption and its three consumers are satisfiable together at a class with stages. It is not a security statement, as for `tree_coverage_classes`.
- **Both directions of the open proposition.** `AdditiveStep` holds at the empty class (Lean, `additiveStep_empty`, `unopened_additiveStep_empty`). It is false at every error below one, at the class of all stages, for a scheme with an accepted fold claim, no fresh witness and no break (Lean, `not_additiveStep_of_unopened`, `unopened_not_additiveStep`).

## What stays open

- **A machine for the view.** Missing lemma: for a reference encoding `ref` of event lists of `g` and node codes `K` within `w` and `d`, a profile `P` and a run within it with `run (ref es) = BitCodes.view K cF es` for every list of sized events. It needs `ref` defined first. A choice that makes the lemma the identity proves nothing, so `ref` has to come from the experiment: the bits that the oracle and the verifier's coins put on the prover's input.
- **An extractor for the additive-fold assumption that finds its output.** Section 6 proves the assumption at a class with stages through a hardwired kernel vector. Not built:
  - an instance at a Module-SIS bound or a class where no machine of the class holds a break;
  - an instance on framed tapes inside `two_slot_additive_fold_knowledge`. The assumption still takes `StageWire.tape`, an encoding per type. `StageProduct.framed_next` is stated for stages that carry their tape's code and is not a consumer of the assumption;
  - a machine that rewrites a record of any length on a break. The framed machine is a table, so it needs a bound on the records;
  - a lower bound on the next stage's machine.
- **The honest prover of the v1 table game within an explicit profile.** `DirectCloseCompressedHonest` at v1 asks for one machine that prints an accepted family. One exists at the reference block; one within a stated profile is not built. It needs, each as a machine with no coins on the seed, the tape and the view so far:
  - the first message: the depth, the two roots, the accumulator entry of each kind and the cube table of each kind, `2^34 + 2^31 + 32322` bits, from the run that the tape names;
  - the main message: the two depths and the table of `2^29` base-field cells, `2^35 + 128` bits;
  - one round message of 8 extension elements (1024 bits) for each of the at most 33 rounds of each batch and the 29 rounds of the compact claim, each a pass over the table;
  - the named claims after the shared sum-check;
  - the position of each move, written in full: up to `137 (2^35 + 130) + 1` bits, so the time is at least that per move.
  It also needs field arithmetic modulo `q` as machines within profiles. An accepted transcript of the deployed game exists: `V1RDirectCloseAccSetupNonVacuous` gives, at the reference block, a run on the schedule whose claim the game accepts with probability 1. Two things were missing for `DirectCloseCompressedHonest` and are now proved (Lean, `honest_sized`, `V1RDirectCloseCompressedHonest`): that the accepted messages are sized, which holds for the first message and for the main message with its table cut at `2^29`, and that the accepted claim has a valid run of the application, the negation of `NoValidRun`. So `DirectCloseCompressedHonest` holds at v1 at the reference block at an existential profile, the one of `BitCodes.exists_prints_of_sized`, whose machine is a table with no explicit size. What stays open is the explicit profile, by the machines listed above. No theorem says that the uncut honest table is zero from cell `2^29` on.
- **Canonical codes of a committed table protocol.** Section 4 covers protocols whose first message is finite. A protocol whose first message holds a table (`tabled`, the direct close's `committedFirst`) needs: a declared size for the table and `BitCode.table` at the message; a code of the commitment (for the rank-17 Ajtai map, 17 ring elements of 64 coefficients of 64 bits); node codes of the opening argument's game, which is a parameter with no deployed definition; and the class restricted to sized provers, since `tabled_class_none` holds at every codes.

## References

- DR-048 section 4, the proposition and the limits of free codes.
- DR-047, the assumption on the opening argument.
- DR-045 section 10, the game with drawn positions.
