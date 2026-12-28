# DR-038. Fold computation and memory together

**Decision, 2026-12-11.** One application step checks its own ROM reads and RAM reads
and writes. A single v1 lane carries a four-field digest of the joint state. The prover
can compress the current prefix and keep stepping without knowing future operations.
The limit is 64 steps, or 65 boundaries counting the initial state. The 65th step
returns Rust’s `IvcError::Full`. Lifting the folding limit is a separate protocol decision.

[DR-041](DR-041-ordered-executions.md) keeps this memory check and
replaces the full-RAM boundary and the historical scheduler. The original
[block and scheduler proofs](https://github.com/LFDT-Nightstream/Nightstream/blob/a12aa8d90b9ad1f263522ab091e585e5fc9fc83d571f537890d5419c408daaff/formal/tests/Exec/ExecJointBlock.lean)
are available with the implementation that used them.

## What a step proves

The verifier fixes the circuit, key, count and initial image. A step opens the incoming
digest, then applies the application relation and the memory rules to the **same ordered
ports**. An address can depend on an earlier read. Reads preserve the value. Stores
target RAM. Padding contributes a zero record on each side and consumes no timestamp.

Each cell starts the step at local stamp zero. Number active accesses from one. An
access consumes a record with a strictly earlier stamp and produces a record stamped
with its ordinal. A Waksman network permutes the initial cells and produced records
and checks all consumed records and all final RAM cells. The remaining outputs
are unconstrained. At a switch with inputs `a,b`, the first
output `x` satisfies `(x−a)(x−b) = 0` and the other is `a+b−x`. This preserves the
exact multiplicity of every field element, including zero. With injective packing,
every read must consume an available version of its own cell. The next digest binds the new
application state and all memory values. Timestamps have served their purpose and
start over on the next step.

This scans the whole image every step. For C cells and P ports it routes C+P records
through O((C+P) log(C+P)) switches. The circuit and its spans must fit the v1 key.
The live Starstream create now uses a joint lane for the coordinator, one for the
UTXO and one for interleaving. A single v1 proof compresses all three.
The adapter has no memory close or alternate memory path. The live test covers
one create. Every new program and geometry must still fit the key.

## Specialize the circuit to immutable ROM

Register every 32-bit ROM word, including padding. The compiler uses these words
in the initial records and derives the ROM digest once for both
boundaries. RAM, timestamps, access constraints and the permutation stay in the
same step. A different ROM requires a new circuit and matching verifier key.
This favors repeated execution of the same programs.

For R ROM words, the Rust builder omits 32R bit checks and ⌈R/12⌉ Poseidon2
permutations of 150 rows each. At R = 8,192 that removes 364,594 logical rows
per step. This count excludes routing savings. Actual savings depend on the
compiled layout and the cost of registering new images.

In Lean, `Layout.compactRows_iff` equates the compact constraints with the
pruned equations on the expanded witness. `Layout.expand_opens` derives the
digest from the same words. `Layout.expand_project` recovers a witness with
valid bits, matching ROM and digest, and zeroed terminal ROM stamp columns.
For a successful execution, `Unified.rom_unchanged` preserves the initial ROM
values across steps.

## Omit terminal ROM outputs

The next step needs ROM values, which registration already fixes. It never
needs the previous step’s ROM stamps. Keep all initial ROM records and all
produced records, including those from repeated ROM reads. Check the P consumed
records followed, after a gap of R outputs, by every terminal RAM record.
Remove the R terminal ROM stamp witnesses, their bit checks, the R output
equalities and switches whose outputs cannot reach a checked position.

- For equal source and target lengths, `prunedRows_sound` turns satisfying
  rows into multiset inclusion of the checked targets in the sources.
  `Waksman.select_sound` preserves a single permutation under the switch
  constraints. Omitted switches can act as identities.
- `Unified.covered_step_sound` needs `Unified.Covered`, matching initial
  values and packing that fits the field. Cancel one zero per pad on each side.
  With valid accesses and increasing write stamps, `Unified.partial_run` shows
  that the earliest remaining read cannot consume any remaining write. Consume
  its version from the current snapshot, insert its successor and repeat.
  The remaining RAM targets must therefore agree with the final snapshot.
- For completeness, a sequential execution supplies a full routing via
  `Unified.step_complete` under its range and length conditions. Given that
  network, `prunedRows_complete` constructs choices for just the retained
  switches, with the same sources and required targets. The dropped stamps
  can be set to zero in the expanded assignment.

For the live automatic WASM shape (4,096 ROM words, 128 RAM words and 1,632
slots), this reduces the switch count from 67,937 to 47,457. For Small
(8,192, 1,024 and 4,096), it falls from 169,985 to 121,857. This is still one
exact memory argument. It adds no lookup challenge or second verifier.

## Large WASM traces

The old Large batch of 664 rows required 539,508 key elements for the
8,640-word regression program. The v1 key holds 524,288. Large now groups
498 rows per fold under the same key, with eight operation slots per row.
The source program retains its registered Large profile. Both prover and
verifier derive the circuit from that profile before processing the proof.

For nonempty traces of at most 15,936 rows, `v1LargeWasmSchedule` proves
that each row keeps its position in order, only the last fold can need
padding, and at most 32 folds suffice. `Unified.automaticWasmBounds` proves
joint packing for up to 14 ROM address bits, 12 RAM address bits and
1 to 4,096 slots per fold, using local timestamps.

Given the compiled regression block's 3,310,115 rows and 2,775,436 own
columns, one span per column with 2,187,148 lane spans and 588,288 field
spans, the original key fit calculation placed it within the 22-bit column domain and uses
473,593 key elements. These counts come from Rust assembly. The ledger
test checks the actual circuit by proving and verifying the transaction.

## Keeping eight running WASM claims

The pinned general compression rows admit at most eight running claims.
Every lane contributes a fresh claim, and each lane with more than one
step contributes one running claim. The prover counts WASM traces longer
than one step. The verifier counts registered WASM lanes with more than
one step after checking the submitted schedule. Given positive widths and minimal final padding,
`v1RunningWasmCount` proves the counts agree.

For creates with eight such lanes, the interleaving step holds 64 rows. Otherwise
it holds 16. This choice precedes key selection and compression. For
one to 64 occupied rows and at most eight running WASM claims,
the original scheduler proof established ordered placement, local memory packing
bounds and at most eight running claims in total. A ninth running claim
still fails the existing layout check. The limit on total claims and key
fit also still apply.

Medium previously padded every run to a multiple of two steps. A short
coordinator could therefore use a running claim for padding alone.
Medium now shares Large's 32 steps of 498 rows while retaining the
Medium source image and memory widths. For the measured 338-row
coordinator, eight 1,260-row constructors and 61 interleaving rows,
the eight-UTXO regression established the step counts and claim budget for
WASM widths from 498 to 512. The release test checks the compiled circuit
and verifies the resulting joint proof with a fresh ledger.

## Compression at the first step

The live adapter originally padded interleaving to pairs of batches. A create
with 14 active rows filled one 16-row batch. The second batch used a fold solely
for padding. Its noninitial accumulator required opening the general argument
for every lane. We removed that batch. A partial final batch still pads its rows.

The ledger registers the lane order, profiles, automatic geometry when used,
step counts and complete ordered method dictionary independently of the proof.
The dictionary determines the interleaving ROM. Registration fixes its words
even for methods the execution never reads.

The count vector determines the encoding before verification. When every count
is one, the running accumulator is fixed and DR-034 opens only the packed fresh
assignments (kind 17). Otherwise at least one lane has a folded accumulator and
the transaction uses kind 15. Both use the same joint memory circuit and key.
Verification rejects a different kind and never retries another encoding.

## What Lean establishes

- For the full routing used to construct witnesses, `Unified.network_sound` and `Unified.network_complete` characterize routing for
  lists over a field, including repeated values. `Unified.wire_perm` cancels matching
  padding. For bounded geometry, `Unified.holds_iff_rows` equates the joint relation
  with the fixed slot count, endpoint ranges, decoded slot constraints, routing and
  the application relation.
- `Unified.step_sound` needs the joint constraints, matching input values and
  `Geometry.FitsWord` at the field characteristic. `Unified.step_complete` needs
  a sequential step with the right port count, 32-bit initial cells and timestamp room.
- `Unified.Covered.deterministic` compares two covered steps with equal initial
  cell values and packing that fits the field. An ordered request specifies the
  address space, address and optional write payload. Equal requests force equal
  reads and final cell values. `v1JointMemoryDeterministic` extends this to two
  sequential runs starting from the same machine with the same requests per
  step. Padding positions and application states can differ. The circuit need
  not force a unique switch assignment.
- `v1JointMemorySound` starts with a valid v1 witness run for a block satisfying
  `Unified.RefinesStep` and packing that fits. It yields sequential execution to the
  claimed digest or two distinct openings at an actual boundary.
  `v1JointMemoryComplete` uses `v1Lane_complete` for a fitting block and spans,
  `Unified.RealizesStep`, a well-sized sequential trace and the 64-step bound.
  Both results now quantify over the boundary function. The compiled
  [ordered block](DR-041-ordered-executions.md#formal-specification-and-interoperability)
  uses committed RAM and recovers each execution at its claimed length.
- Under the lane and compression bounds, `v1JointRegistration` registers the
  compiled programs and both endpoints. With folding Assumption 1, closure and
  admission, `v1JointCompiledSound` bounds false execution claims accepted by
  the compressed verifier. `v1JointSelectedSound` sums over possible selections
  under the same assumptions for each restricted submission. The bound in
  [TRUST.md](../../TRUST.md#joint-application-and-memory-steps-dr-038) retains
  the opening, replay, hash and Module-SIS terms. Rust correspondence is tested.
- `v1JointPrefixBinding` compares certified reverse extractions of two accepted
  kind-15 files for the same registered frame. Each file needs matching openings
  and good replay draws. When the lane prefixes agree, the full sequences of
  witness pairs and the terminal results agree or `firstDifference` yields a
  Module-SIS solution. This comparison includes the split decider's pair.
- For the one-step base case, `v1JointDirectExecution` derives execution or
  collision evidence from cleared registered rows. `v1JointDirectFile` checks
  the encoding and replay at the native W23 layout given the terminal check.
  `v1JointDirectCheckpoint` assumes a coupling to the Akita opening game.
  `v1JointLiveSound` combines the checkpoint and reverse extraction bounds for
  a submission that selects the counts and bytes on the same tape. It assumes
  the checkpoint covers the accepted base registration.

## Alternatives considered on 2026-12-08

The original comparison below asked how to extend a run indefinitely. Route A would
let a prover extend only at segment boundaries. Route B adds a second accumulator.
Route C needs a cheap challenge-free multiset hash. The bounded design pays for a
per-step permutation instead. It uses neither a random memory fingerprint nor an
incremental multiset hash. The estimates below apply only to those earlier proposals.

The record marks where its claims come from. "Read" means the cited file says it. "Computed" means arithmetic on figures this record cites, which nothing checks yet. "Lean" means a target proves it. "Inferred" means this record derives it. "Guess" means an estimate with no derivation.

### Starting point under DR-037

- **The folding is IVC.** Each step is HyperNova's augmented function on one circuit (ePrint 2023/573, §6.3). A fold reads the latest state, the accumulator and the previous step's fresh instance, and nothing else from earlier steps (read, `crates/protogalattice/src/lifecycle/run.rs`).
- **An accumulator takes at most 64 folds.** A run therefore has at most 64 steps (DR-002, read). DR-020's refresh fold lifted the cap, and the owner dropped it on 2026-11-17: "no, 65 steps is enough, drop the refresh" (DR-027, read).
- **The memory check needs the whole run first.** DR-037 derives `η` once per run from Poseidon2 hashes of the run's operations and final memory (`etaInput`). The prover computes both before the first fold. `WholeRun.close` accepts only if the operation chain equals the proposal, so a closed run cannot be extended (Lean).
- **Nothing chains closed runs.** The close is a separate one-step run, and the verifier links it to its step run by a claim digest. A Starstream create links its runs the same way, a fixed set per transaction. Main never had Nebula's second layer (read, the decision records at f109ae0).

So three things block incrementality: the 64-fold cap, a challenge that depends on the whole run, and no way to chain closed runs.

### Route A. Segments as NIVC steps in one chain

Split the execution into segments of at most `S` steps. Each segment has its own proposal and its own `η`. Its close runs as a step of a second circuit inside the same chain, as HyperNova's non-uniform IVC does (§6). DR-020's slots, one accumulator per circuit, are that structure.

- **Open.** A segment opens as a DR-037 run does, with its proposal and timestamps from 0. Its `η` input takes the segment's index and the previous segment's handoff root in place of `etaInput`'s index 0 and `D_init`. Timestamps cannot run on across segments. A tuple's word must stay below `q` (Lean `Geometry.FitsWord`), which caps one timestamp range at 63 steps on Small, 49 on Medium and 24 on Large, and the fold cap holds Micro to 64 (computed). A timestamp that ran on would cap the whole execution there. The segmented check that PR 113 deleted ran it on (its open carried the timestamp, read in Lifecycle.lean at f109ae0).
- **Handoff root.** The final root cannot open the next segment. A scan slot hashes its value with its stamp (Lean `ScanSlot.bits`), so the final root carries the old segment's stamps. An honest read needs `rt < wt` (Lean `OpsRows`), and a segment that restarts at 0 would reject a read of a cell stamped late in the old one. The close therefore also outputs a root of the final values with zero stamps, and the next segment's initial scan must match it (inferred).
- **Step circuit.** DR-037's step block, unchanged.
- **Close circuit.** DR-037's close block, with two changes. After the first segment, it checks the initial scan's chain against the previous segment's handoff root instead of the plan's `D_init`. It outputs the handoff root, and its output starts the next segment's carry instead of a claim digest.
- **Refresh.** DR-020's refresh fold, run on a slot when it reaches depth 64.

**What the prover gains.** It buffers one segment's trace, at most `S` steps, then proves and closes it. A proof exists at every segment boundary, and appending segments extends it. Proving lags execution by at most one segment (inferred). The proof is incremental per segment, not per VM step. A segment's first fold needs that segment's whole trace, because its `η` depends on its operations, and a proof between closes attests a carry, not consistent memory (inferred).

**Cost.**
- **Per segment.** On Small with `S = 19`, a segment is DR-037's 19-step run: 19 step blocks of 583,442 columns and one close of 1,141,998, 12,227,396 in all (computed from DR-037's table).
- **Per slot.** Each slot adds one accumulator to `F'`'s input (inferred). The accumulator is 1,978 of the input's columns at v1 (Lean `laneInSlot_width_v1`). DR-020 found 1,223 more rows for a second slot at `2^18` (read).
- **Refresh.** One step in 65 is a refresh. DR-020 measured a refresh step at 5.4 light steps on its package, so the refresh adds about 7% to proving time (inferred from that measurement, on parameters since changed by DR-027 and DR-030).
- **Compression.** One accumulator per circuit, as DR-037's step and close runs already need.

**Security.**
- **The memory term per query.** Each segment keeps DR-037's bound, 142.8 bits on Small at 19 steps (`Claims.Nebula.wholeRun_round`), and 137.9 at 63 (computed). A union over `N` segments subtracts `log₂ N`. The 120-bit target of DR-012 holds up to `2^22.8` segments on Small and `2^19.3` on Micro (computed).
- **The refresh raises the chain's Module-SIS bound 1.5 times, and `κ = 17` still holds.** At today's `T = 128` a refresh splits the accumulator into 14 children, since `(14 + 1 + 64) · 128 = 10,112 < 2^14`. Its node then needs `8T(2^14 − 1 + 64T) = 25,164,800`, against today's 16,777,216 (computed; DR-024 recorded the same figure). DR-020's 145,880,448 was at `T = 336`. With `paper/checks/msis_cost.py`, the bits at `κ = 17` are as follows (computed, and reproduced by a second, independent run).

  | Key, ring elements | ADPS16 quantum | ADPS16 classical | Estimator default |
  |---|---|---|---|
  | `2^19`, today's | 131.18 | 144.54 | 170.98 |
  | `2^20` | 126.41 | 139.28 | 165.96 |
  | `2^21` | 121.64 | 134.03 | 160.93 |
  | `2^22` | 117.39 | 129.36 | 156.47 |

  Today's chain gives 137.27 in ADPS16 quantum on `2^19`, so the refresh costs about 6 bits. `κ = 17` meets DR-012's 120 bits up to a key of `2^21`. A key of `2^22` would need `κ = 18`.
- **The refresh's knowledge error leaves almost no room.** Today's step spends 236 of the 255 units that the binding arithmetic allows, for an error of `2^−120.12` (computed, `paper/checks/v1_security.py`). DR-027's figures at `2^22` put the refresh at 14 units more than the light step, 253 against 239 (read). The refresh step would then spend about 250 units, an error of about `2^−120.03` (inferred). DR-027's table adds 9 units for each doubling of the size (read), so a refresh on a key of `2^20` would miss 120 bits (inferred). The 14 units are DR-020's batching of the 15 inputs' range checks by powers of one `θ`, an identity of degree 14 (DR-020, read). Weighting input `i` by `eq(θ⃗, bits(i))` with `θ⃗ ∈ E^4`, as DR-027's `λ⃗` weights stacked claims, gives an identity of degree 4 instead. The refresh would then spend 240 units at `2^19`, `2^−120.09`, and 249 at `2^20`, `2^−120.04` (inferred). The refresh circuit has to fit today's key, or `2^20` with `θ⃗`. Nobody has sized it on the lane encoding.

**What Lean must prove.**
1. The refresh fold, its error and its extraction chain. DR-027's units A1 and F4 deleted this Lean, and commit `9425161` holds DR-020's paper checks.
2. Soundness of a chain with one slot per circuit.
3. Per-segment soundness with handoff roots chained between segments and timestamps restarting at 0, with `wholeRun_round` generalized from the plan's initial root to any chained root. The segmented check that PR 113 deleted proved chaining with the timestamp run on, at f109ae0, so the reset needs a new proof.
4. Knowledge soundness at unbounded depth. TRUST.md states the IVC's extraction for runs of at most 64 folds, and HyperNova proves its knowledge soundness for a constant number of steps (ePrint 2023/573, Definition 11, read). With the refresh the depth has no bound, so DR-018's Assumption 1 has to cover every node of an unbounded chain (inferred).
5. The union over segments, the close circuit's refinement, and completeness.

### Route B. Nebula's second layer over closed runs

Keep DR-037's runs and add a second IVC. Its step folds one closed run and checks that the run's initial root equals the running final root (Nebula, ePrint 2024/1605, §4.3, item 3, its step function F_final).

**What the prover gains.** The same as Route A.

**Cost.** Everything in Route A, plus folding a closed run's accumulator into the second layer's accumulator. v1 folds one fresh instance into one accumulator (DR-002, "k = 1"). Folding an accumulator needs several inputs per fold with a decomposition. That is what DR-020's refresh fold does: it splits an accumulator into 15 children and folds 16 inputs (inferred). At today's `T = 128` a closed run would enter as 14 children, adding `14 · 128 = 1,792` to the second layer's norm, so that layer would need its own refresh after 4 runs (inferred).

**Why not.** Route A gets the same result with one chain. Nebula needs a second layer because its VM proof and its memory proofs are separate IVC runs, and its challenges come after the VM's commitments (Nebula §4.3). Ours fold the VM and the memory check in one step (inferred).

### Route C. A challenge-free multiset hash

Replace DR-037's fingerprint with a collision-resistant incremental multiset hash, as the Nightstream draft's Definition 4.2 assumes. There is no challenge. The running hashes extend one step at a time, the prover needs no trace ahead, and a proof extends from any step. Finalizing still needs the scan of the initial and final memory.

**Cost.** The draft names no construction (Definition 4.2 and section 1.2, read). LTHash over `F_q` keeps a vector of `n` words and adds a Poseidon2 squeeze of `n` words per tuple, `⌈n/12⌉` calls at Poseidon2's rate of 12 (`crates/pgl-hash/src/duplex.rs`, read). Generalized-birthday attacks put `n` at about 144 to 256 words for 120 bits (guess, from ePrint 2025/1351 and 2019/501, unchecked).
- **Per step.** A Small step's 4,096 slots hash 8,192 tuples, 98,304 to 180,224 calls. A call takes 150 rows, one per S-box (Lean `sboxCount_v1`, and DR-030's 24,900 rows for 166 calls). A step then needs 15 to 27 million rows, 24 to 44 times DR-037's memory step block of 611,998 rows, and far beyond today's key (computed from the guess).
- **Per finalization.** The scan hashes 18,432 tuples, 33 to 61 million rows (computed from the guess).

**Security.** Collision resistance of the hash replaces the challenge game, so the memory check no longer depends on Fiat–Shamir. For LTHash that is a Short Integer Solution assumption (inferred).

**Status.** No known construction is cheap enough. A Poseidon2 Merkle tree over memory needs no challenge either, at about 6 to 16 calls per operation, which is still 6 to 16 times the memory step block (guess). Hashes over discrete-log or hidden-order groups are small, but a quantum computer breaks them. Only a cheaper challenge-free hash would make this route practical, and that is a question for the draft's author.

### Outside that comparison

Two unmerged drafts numbered DR-036 handle RV64 memory: Twist and Shout on branch `rv64-twist-shout-lean`, and recursive composition of bounded runs on branch `nico/rv64-execution-soundness` (read). They target another machine and verify child proofs rather than fold them.
