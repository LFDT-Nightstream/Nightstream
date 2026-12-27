# DR-037. Whole-run memory check without segments

**Status.** Accepted by the owner, 2026-12-06 ("Yes, start Lean"). It supersedes the touched-address experiment of [PR 90](https://github.com/dcSpark/ProtogaLattice/pull/90), which was closed unmerged.

**Superseded in Rust by [DR-038](DR-038-incremental-memory.md).** Each step now checks its own memory, so the Rust prover and verifier for this check, their vectors and their checkers were removed. The text below describes them as they were. The Lean modules stay. SPEC.md pins theorems built on `Nebula.Memory.WholeRun`, later work on the create's security builds on them too, and `Implementation.lean` and the audit in `formal/tests/Exec/ExecMemoryClose.lean` import the exporter of `pgl-memory-run`.

## Goal

Replace the per-segment memory check with one check per run, as Section 4 of the Nightstream reference architecture draft (November 2026) describes, and remove segments from the memory statement.

## The current fingerprint already works over a whole run

Section 4 of the draft carries running multiset hashes of the read and write lists through the run (Def. 4.3). It compares them with the initial and final lists once, after the last cycle (Prop. 4.2). The draft does not construct the hash (Def. 4.2).

The v1 check already has a running hash that fits. When a segment opens, the prover proposes the digests of the segment's operations and of its final memory scan. The challenge `η` is derived from those two proposals, the plan digest, the opening timestamp and the memory root (`openedCarry`). In v1 `η` is three independent copies over `F` (DR-033, item 2). Each step extends three Poseidon2 chains and multiplies its tuples into the running products under `η` (`advance`). The close accepts only if the chains equal the proposals and the products balance (`closeSegment`).

The challenge never waits for the lists, because the proposals bind them in advance. One proposal at the start of the run and one close at its end give the draft's whole-run check. No new hash is needed.

The construction is a fingerprint, not the collision-resistant hash that Def. 4.2 assumes. Prop. 4.2's soundness argument therefore ends in a chain collision or a bad challenge, the two failure alternatives of `Claims.Nebula.sound`.

The fingerprint has one cost that the draft's hash would not have. The proposals must exist before the first step, so the prover executes the whole run before folding starts. The draft's hash needs no challenge, so it can be extended one cycle at a time. Nebula (ePrint 2024/1605, §4.3) faces the same constraint for each finalized segment. Its second layer folds finalized segments so that a paused proof can be extended. This design drops that layer, and a finished run cannot be extended. The Starstream adapter already captures each transaction's trace before proving (`crates/pgl-starstream/live/README.md`), so it loses nothing.

## The error stays above the target

A maximal Small run has 19 segments of 4,096 operation slots and 9,216 memory cells. Its whole-run lists have 87,040 tuples on each side. Three copies give 142.8 bits for the fingerprint term. The current schedule gives 146.7 bits, a union over 19 segments of 13,312 tuples each. Both are above DR-012's 120-bit target. Each figure is −3·log₂(tuples / q), and the segment figure also subtracts log₂ 19 for the union.

`Claims.Nebula.wholeRun_round` assumes a valid plan whose words fit the field (`Plan.FitsWord`) and a prover that asks for at most Q challenges. It bounds the probability that the prover names a run view and a challenge with unbalanced multisets that pass the product test by Q · (`Geometry.runMaxTuples` / |K|)^copies. `Params.WasmSize.small_runMaxTuples` proves the Small count of 87,040 and the 2⁻¹⁴² bound per query. The other maximal runs give 139.3 bits on Micro, 140.8 on Medium, 140.5 on Large and 146.6 on the interleaving, computed from `Geometry.runMaxTuples`.

## What segments cost

A close needs complete initial and final lists. Each step's `StepRecords` therefore carries an initial and a final scan, and each segment scans every cell. A Small segment is one step. A Small run of several steps rescans all 9,216 cells in every step and checks the initial chain against the previous segment's root.

## Layout

The scan moves out of the step block into one close block that runs once, after the last step.

The step block carries the 23 words of `WholeRun.Carry` under its own state tag. It keeps the operation slots, the operation chain and the products. It opens the run when the carry's index is 0, and the run starts from a fixed public carry.

The close block reads the final carry and the application's final words through their state digest. It holds the initial and final scans, the two scan chains and the product comparison. Its output is a claim digest of the final application words, timestamp and memory root and of the initial scan's chain root. The verifier recomputes the claim from the statement and the plan's `D_init`, which it already computes for the public start carry. Through the claim, the verifier compares the initial root with `D_init` as `WholeRun.close` does, and the block holds no constant of the program's images.

Both blocks therefore depend only on the geometry, the application and, for the step block, the step count. The close block reads only the application's width. The prover needs one setup and its keys for each geometry and state width, not one for each program.

A uniform step that spreads the scan over the run with pad slots was rejected. A one-step run must scan every cell in its only step, so every step would keep the full scan width. Multi-step runs would save nothing.

On Small with 47 state words and one step per block, the counts are:

| Block | Columns | Rows | Source |
|---|---|---|---|
| Segment block (DR-029, deleted) | 1,723,175 | 1,751,730 | `scripts/memory_census.lean` at f109ae0 |
| Step block | 583,442 | 611,998 | `Exec.Memory.WholeRun.RunBlock.small_sized` |
| Close block | 1,141,998 | 1,141,947 | `Exec.Memory.WholeRun.CloseBlock.small_sized` |

A one-step run grows by 2,265 columns and one close instance. A 19-step run drops from 32,740,325 to 12,227,396 columns, 2.7 times fewer. These are circuit sizes. The Benchmark section measures prover time.

Rust attaches each block to `F'` on v1's lane cube on its spans. A lane span covers each step's operation slots and timestamp bits and every word of the close's two scans, each a bit in every valid witness (`Exec.Memory.WholeRun.RunBlock.spans_fit`, `Exec.Memory.WholeRun.CloseBlock.spans_fit`). Every other column is a field span. A block fits when its rows and columns fit beside `F'`'s and its spans and `F'`'s 4,002,994 lanes take at most `2^19` ring elements (`Exec.Memory.WholeRun.RunBlock.v1LaneFits_joined`, `Exec.Memory.WholeRun.CloseBlock.v1LaneFits_spans`). The step block also carries a copy of the application's cells for each step. Lean does not see those cells. The joined column below therefore adds the application's elements per step from the segment fits that Rust pinned before this record, the joined count minus the block's alone (`fits` in `crates/pgl-starstream/tests/segments.rs` at f109ae0): 188,128 on Micro, 158,029 on Small, 156,148 on Medium and Large, and 112,282 for the interleaving's eight steps. The emitter computes each block's elements alone (`vectors/memory_package/blocks.json` records the blocks), and Lean proves Small's (`Exec.Memory.WholeRun.RunBlock.small_fits`, `Exec.Memory.WholeRun.CloseBlock.small_fits`). The margins are what remains of 524,288.

| Size | Steps per block (`N`) | Step block columns / rows | Step elements alone | Joined, about | Margin | Close block columns / rows | Close elements | Margin |
|---|---|---|---|---|---|---|---|---|
| Micro | 1 (1) | 907,581 / 952,265 | 187,955 | 376,083 | 148,205 | 294,258 / 294,207 | 107,056 | 417,232 |
| Small | 1 (1) | 583,442 / 611,998 | 144,464 | 302,493 | 221,795 | 1,141,998 / 1,141,947 | 229,660 | 294,628 |
| Medium | 1 (2) | 755,194 / 786,950 | 167,853 | 324,001 | 200,287 | 1,269,502 / 1,269,451 | 248,622 | 275,666 |
| Large | 1 (4) | 761,556 / 793,312 | 168,608 | 324,756 | 199,532 | 2,536,078 / 2,536,027 | 432,822 | 91,466 |
| Interleaving | 8 (8) | 557,455 / 588,840 | 149,272 | 261,554 | 262,734 | 529,075 / 529,039 | 145,806 | 378,482 |

Medium's and Large's segments do not fit one block. A step block of two steps takes 271,384 elements alone on Medium and about 583,680 joined, and 272,895 and about 585,191 on Large, both over 524,288. At Large's `N` of 4, the application's four copies alone take 624,592. Each WASM size therefore runs one step per block, as its segment block already does (DR-033, item 7). `Exec.Memory.WholeRun.CloseBlock.v1Lane_sound` takes any step count `n ≥ 1` per block, with `runs · n ≤ sMax · N`. The close carries no application cells, and every close fits alone. Large's close has the least room.

The Rust compressed verifier takes a list of run statements (`crates/protogalattice/src/lifecycle/compressed/verify.rs`). The Lean frame takes any number of registered runs (`Proofs/Compression/Heterogeneous/Frame.lean`), PR 90's generalization of the three-run frame.

## What Lean establishes

`Spec/Nebula/Memory/WholeRun.lean` states the check. The run opens once with one proposal (`WholeRun.openCarry`). Each step checks and multiplies only its operation slots (`WholeRun.step`). One close takes the scan (`WholeRun.close`). The close also checks the scan's chunk count and shape (`WholeRun.Scan.Shaped`), because the steps no longer carry the scan.

`Claims.Nebula.wholeRun_sound` covers a valid plan and a run that `WholeRun.Accepts`. The run then executes from the initial state and the plan images to the statement's final state, timestamp and memory root. Otherwise two inputs of its hash chains collide (`WholeRun.RunCollision`), or its multisets are unbalanced and still pass the product test at the run's challenge (`WholeRun.BadChallenge`).

`Claims.Nebula.wholeRun_complete` covers a valid plan and a reference execution of 1 to `sMax · n` steps, each with `bOps` ports. That execution admits a proposal, a run with the same ports and a scan that the check accepts, for any hash and challenge function.

`Claims.Nebula.wholeRun_bad_frequency` follows the protocol order. The coins fix the challenge input, the challenge is drawn, and only then does the prover supply the records. It bounds the frequency of an accepted bad run by (`Geometry.runMaxTuples` / |K|)^copies plus one retry term. Each retry disagreement is a collision among the run's chain inputs. `Claims.Nebula.wholeRun_poseidon2_sound` turns the collision alternative of `Claims.Nebula.wholeRun_sound` into a Poseidon2 transcript collision. Its framing covers chain indices up to `sMax · n` (`Exec.Memory.runIndices_lt`).

The circuits refine the check:
- **Step block.** `Exec.Memory.WholeRun.RunBlock.block_refines` shows that a valid step block runs `WholeRun.step` on its slots, after opening the run when the carry's index is 0. `Protocols.Memory.WholeRun.final_or_collision` chains step blocks from the public start carry to `WholeRun.finalCarry`, unless a state digest collides.
- **Close block.** `Exec.Memory.WholeRun.CloseBlock.block_refines` shows that a valid close block whose output is the claim digest of a final state, timestamp and root and the plan's `D_init` computes `WholeRun.close` on its decoded scan to that timestamp and root, unless a state or claim digest collides.
- **The run on v1's IVC.** `Exec.Memory.WholeRun.CloseBlock.v1Lane_sound` composes the two. Take a valid run of joined step blocks of `n ≥ 1` steps each from the start carry, at least one block and at most `sMax · N` steps, followed by a valid close whose output is the claim computed with the plan's `D_init`. It attests to the claimed statement, or a chain collision, a bad challenge, or a state or claim digest collision occurs.
- **Honest runs.** `Exec.Memory.WholeRun.RunApp.complete`, `Exec.Memory.WholeRun.RunBlock.block_complete` and `Exec.Memory.WholeRun.CloseBlock.block_complete` build accepted witnesses as computable definitions. `Exec.Memory.WholeRun.RunBlock.run_complete` turns every reference execution into an accepted chain of step blocks.
- **Rust's joined cells.** `Exec.Memory.WholeRun.RunBlock.joinCells_padCells` shows that the step block's cells joined to a copy a step of one row on operation slot 0's pad meet Rust's assembler's invariants. `Exec.Memory.WholeRun.RunBlock.padCells_holds` shows that every valid step block witness, extended by zeros, is valid on the joined block. Lean emits those cells for the first test plan into `vectors/memory_run/joined_pad.json`.

One gap remains. No theorem shows that the challenge game models the Fiat–Shamir verifier. The game's v1 instance is proved. `Claims.Nebula.wholeRun_bad_frequency_v1` takes three copies over `F` with the Poseidon2 chains, a valid plan whose words and lanes fit the field, and at most 87,040 tuples a side. It bounds the frequency of an accepted bad run by 2⁻¹⁴² plus the retry term, and each retry disagreement is a Poseidon2 transcript collision between the chain inputs of two accepted runs.

The whole-run proofs share the step's word layout, its row lemmas and the scan memory with DR-029's segmented check. Those shared declarations moved into their own modules with their statements unchanged. The segmented check, its blocks, its targets and its vectors are deleted, and each of its guarantees has a whole-run target:

| Segmented target | Whole-run target |
|---|---|
| `MemorySound`, `MemoryComplete` | `WholeRunMemorySound`, `WholeRunMemoryComplete` |
| `MemoryGame`, `V1MemoryRetry` | `WholeRunMemoryGame`, `V1WholeRunMemoryGame` |
| `MemoryRoundSound`, `V1MemoryRound` | `WholeRunMemoryRound`, `V1WholeRunMemoryRound` |
| `MemoryFraming`, `MemoryRunLink` | `WholeRunMemoryFraming`, `WholeRunLink` |
| `MemoryCarryWords`, `MemoryRowMeaning`, `MemoryStepInvoke` | `RunCarryWords`, `RunRowMeaning`, `RunStepInvoke` |
| `MemoryBlockSound`, `MemoryBlockRefines` | `RunBlockRefines`, `CloseBlockRefines` |
| `MemoryRelationComplete`, `MemoryBlockComplete` | `RunRelationComplete`, `RunBlockComplete` |
| `MemoryBlockNext`, `MemoryFirstPlan` | `RunBlockNext`, `RunFirstPlan` |
| `V1LaneMemory`, `V1LaneMemoryBlock`, `V1LaneMemoryJoined` | `V1LaneRunMemory`, `V1LaneRunMemoryBlock`, `V1LaneRunMemoryJoined` |

`RunFirstPlan` drops the segment gate that `MemoryFirstPlan` stated. In its place it states that the first test plan's whole run has at most 87,040 tuples a side, the premise of `V1WholeRunMemoryGame`'s `2^−142`. SPEC.md's pins moved with the targets: `V1LaneRunMemory`, `V1LaneRunMemoryBlock` and `V1LaneRunMemoryJoined` replace the three segmented memory targets. `WholeRunCreateRealSound`, `LinkedRunCreateRealSound` and `LinkedRunCreateWireSound` replace the five-claim create's `LinkedCreateRealSound`, and `CompactRegisteredWholeRunSound` replaces the 512-row Small target `CompactRegisteredSmall512Sound`. That target holds for any layout whose batches cost at most 32 draws. `CompactRegisteredSmallCreateSound` states it at the six-lane layout that Rust computes for the Small create, whose batches cost 32, 32 and 29 draws (DR-034, Security). `RegisteredWholeRunSound` and `WholeRunCheckpointSound` replace the unpinned `RegisteredSmall512Sound` and `Small512CheckpointSound`.

## Plan

1. **Circuits.** Done: the step and close blocks, their refinements, completeness and sizes, and the challenge game's v1 instance. Lean emits both blocks of the first test plan with an honest run of four steps into `vectors/memory_run/`, and `vectors/memory_run_check.py` checks them independently. `vectors/memory_package/blocks.json` records the step and close blocks of every WASM size and of the interleaving.
2. **Rust.** Done in this PR, in units that each ended in a check.
   - **R0, Lean prerequisites.** Spans for the step and close blocks, with proofs that they fit, an `automatic` emitter mode, separate step and close package directories, and named blocks for every size.
   - **R1, Rust memory core.** A 23-word carry, a whole-run honest run that computes both proposals before the first step, and the close witness and claim digest, tested against `vectors/memory_run/`.
   - **R2, Lean verifier.** A frame for any number of runs in place of `ThreeRunCreate.Frame`, the whole-run claim on the wire, extraction for the close as a one-step IVC run (the whole-run counterpart of `V1LaneMemory`), and end-to-end completeness.
   - **R3, Rust loading and verifier.** Both blocks load, the close runs as its own run, and the wire format and the Starstream adapter change.
   - **R4, deletion.** The segmented spec, blocks, vectors, Rust code and documents go, and the SPEC.md pins move to the whole-run targets.
3. **Benchmark.** Done. The Benchmark section compares this PR with main and with SuperNeo on the live Small create, and with main on runs of several steps.

The switch makes three decisions:
- **The close is its own one-step run** with its own key. Its input is the step run's output, and the verifier recomputes its output from the statement and `D_init`, as the linked create already links pieces through midpoints. A create grows from 3 runs to 6, and the linked create from 5 statements to 8.
- **The prover captures the whole trace first.** It computes the operation and final-scan digests, derives `η` once and then folds. The SuperNeo export's segments are concatenated into one run, pad steps stay as steps without operations, and `s_max` bounds the run at `sMax · n` steps.
- **The wire claim drops the segment count and the 42 final carry words.** It carries the final timestamp and the final root instead, and the start carry is 23 words.

## Benchmark

Measured on 2026-12-07 on an Apple M5 Ultra (30 cores, 96 GiB, macOS 27.2) shared with other work. Main is at f109ae0 and the measured DR-037 branch at c61204c. Starstream is at dd77197 with each side's `starstream-live.patch`, and SuperNeo at 730c07e.

**Live Small create.** `compare.py --compare --key-cache-mib 896` ran the automatic profile with two warm samples a backend. Main's two samples differed by more than 10%, so it got a third pair from a fresh process (`--runs 1`). Times run from before trace capture to after first verification. Peaks cover each process's lifetime.

| | Warm samples (s) | Median | Peak | Proof / transaction |
|---|---|---|---|---|
| Main | 0.356, 0.372, 0.840 | 0.372 | 9.50 GiB | 76,173 / 76,422 B |
| This PR | 0.357, 0.360 | 0.358 | 9.41 GiB | 77,698 / 77,947 B |
| SuperNeo, in this PR's run | 1.743, 1.750 | 1.747 | 10.77 GiB | 313,339 B |

Main's 0.840 s sample ran right after `compare.py` rebuilt, at a 1-minute load of 8 to 10. Both backends agreed on the transaction commitment, the roots and the statement, and a fresh ledger process verified each exported transaction. Each run of the create has one step, so the scan work does not change. Time and memory are equal within noise. The three closes add 1,525 bytes, because every run still has one step and the compressor keeps its fresh-only path (`lifecycle/compressed/prove.rs`).

**Runs of several steps.** H7a's counter transaction has runs of 3, 3 and 2 IVC steps. Its export uses the older Small geometry (`r = 12`, `μ = 10`, 672 rows a step, `S_max = 24`), so both sides' blocks were emitted at that geometry with the automatic emitter. Main's segment block has 1,391,725 own columns. This PR's step block has 757,776 and its close block 636,214. Main's pinned fit assertions were turned into prints in a scratch tree. Two alternating samples ran per side under `/usr/bin/time -l`.

| Counter transaction | Main | This PR |
|---|---|---|
| Folds, every run (PR: closes included) | 1.911, 1.913 s | 1.575, 1.570 s |
| Compression | 2.5 s (3 runs) | 2.9 s (6 runs) |
| Setups | 15.9, 15.7 s | 17.5 s |
| Proof | 195,711 B | 248,109 B |
| First verification | 43, 46 ms | 50, 51 ms |
| Peak RSS | 29.7 GB | 32.5, 32.8 GB |

Folding is 18% faster, and fold plus compression is even, 4.41 s against 4.47 s. The WASM step's own 2.2 million columns dominate the joined step, so a 45% smaller memory block gives 18% faster folds (inferred). Runs of several steps take the general compression path, which costs about 17.5 KB a run, so the three closes add 52,398 bytes. At today's Small geometry the memory block shrinks from 1,723,175 to 583,442 columns, so the per-step saving should be larger (inferred, not measured: no long trace exists at that geometry).
