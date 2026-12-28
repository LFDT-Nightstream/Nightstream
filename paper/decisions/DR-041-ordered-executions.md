# DR-041. Prove ordered executions of one or more circuits

**Implemented, 2026-12-28.** The Rust prover and
verifier use DR-041 for every joint memory circuit. This supersedes the
loader choices in [DR-038](DR-038-incremental-memory.md),
[DR-039](DR-039-starstream-change.md) and
[DR-040](DR-040-committed-boundary.md). The compressed proof encoding
and low-level lane checkpoint format stay the same.

## Decision

Give Nightstream one way to prove an ordered sequence of executions over
a fixed list of circuits. A run collects those executions into one joint
proof. The same lifecycle handles a single circuit, a single execution or both.
Callers can advance a complete execution or pause between segments
without changing the statement.

The [joint memory API](../../crates/protogalattice/src/circuit/memory/joint.rs)
uses one transition. Carry the history of completed executions and commit
to RAM at each boundary. A fixture can supply RAM separately and check its
commitment.

This separation applies to the prover and verifier. A frontend in the
Nightstream repository can translate a specific language's programs,
order its circuit instances and interpret the resulting claims. The
caller authenticates the inputs and enforces application policy. The
prover depends on neither the frontend nor the application.

| Quantity | Who chooses it | What it changes |
| --- | --- | --- |
| Circuits per execution | The caller registers circuits once and selects their indices at the start of a run. | Each position is a lane with its own circuit, state and memory. No position has a special role. |
| Steps per lane | Each captured trace supplies one or more steps. | Within an execution, each step continues the lane's state and RAM. Lanes may finish at different times. |
| Executions per run | The caller supplies successive complete inputs or their segments. | Each execution supplies fresh starts. The run carries the ordered history and accumulates the steps for compression. |

For example, a caller registers two circuits in lanes 1 and 2. It proves
an execution with lane lengths `[4, 2]` and a second with lengths `[1, 2]`.
One compression covers five steps in lane 1 and four in lane 2. The
verifier expects two ordered groups of two claims each. The caller could
also stop after the first group and compress that prefix.

The application chooses what its circuits mean, how to construct trusted
starts, which outputs it accepts and what relationships must hold across
lanes or executions. Joint compression alone establishes no application
relationship between two lanes. A required relation must be constrained
by a circuit or checked by the caller against verified claims.

## Public Rust lifecycle

[`protogalattice::joint`](../../crates/protogalattice/src/joint.rs) provides
the verifier with the `compress` feature. The default features also include
the [prover](../../crates/protogalattice/src/joint/prove.rs). Frontends use
this API for registration, execution, recovery, compression and verification.

```rust
use protogalattice::joint::{Execution, Prover, Verifier};

let prover = Prover::load(&proving_setup, circuits)?;
let verifier = Verifier::load(&verification_setup, trusted_circuits)?;
let order = [0, 1];
let mut run = prover.start(&order)?;
let first = Execution::new(&traces_a)?;
run.push(&first)?;

let proof = run.compress()?;
verifier.verify(&order, &[&starts_a], &proof)?;
let claims = &proof.claims;
```

A circuit registration supplies the relation, witness layout, memory
geometry and fixed ROM. A trace supplies an initial state, starting RAM
and ordered step inputs, including memory operations. Each slice is in lane order.
The caller selects the order independently of the proof. For example,
`[0, 0, 1]` uses two registrations for three positions. The first two
positions share a key and have independent histories. The verifier checks
the step count, terminal state and RAM commitment in each claim. After
verification the caller applies its own rules to those claims.

Compression borrows the run. Skip the first compression if only the final
proof is needed. The same `push` accepts a whole execution or a borrowed
segment of one.

```rust
let second = Execution::new(&traces_b)?;
for segment in second.segments(&run)? {
    run.push(&segment)?;
}

let proof = run.compress()?;
verifier.verify(&order, &[&starts_a, &starts_b], &proof)?;
```

Here is the same run with a pause after the first segment of the second
execution. The checkpoint records how far each lane advanced.

```rust
let mut run = prover.start(&order)?;
run.push(&first)?;
for segment in second.segments(&run)?.take(1) {
    run.push(&segment)?;
}
let checkpoint = run.checkpoint()?;

let mut resumed = prover.resume(&checkpoint)?;
for segment in second.segments(&resumed)? {
    resumed.push(&segment)?;
}
let proof = resumed.compress()?;
verifier.verify(&order, &[&starts_a, &starts_b], &proof)?;
```

There is no mode, application identifier, end flag, offset, manual step
count or separate append operation. The run derives progress from the
capture. The first version requires known lengths. Incremental proving
of an open-ended trace would need a way to signal its boundary.

## What a push means

`Execution::new` borrows a nonempty list of complete lane traces.
`segments(&run)` reads the position once and returns views into those
traces. The iterator holds no borrow of the run. Each view carries its expected
execution number and round. Only `push` changes progress.
For `Execution<'a>` a lazy iterator can return
`impl Iterator<Item = Execution<'a>> + use<'a>` inside the result. It
borrows the capture for `'a` and owns the copied offsets. It must release
the borrow of the run before the first call to `push`.

| Run state | Accepted input | Effect |
| --- | --- | --- |
| Between executions | Whole execution | Start from the supplied images, process every step and record one group of claims. |
| Between executions | First segment | Start from the supplied images and advance each lane once. Record the group if all lanes finish. |
| Inside an execution | Next segment | Continue from saved state and RAM. Record the group when all lanes finish. |

For `[4, 2]`, the accepted counts progress through `[1, 1]`, `[2, 2]`,
`[3, 2]` and `[4, 2]`. Lane 2 contributes no padding steps. A whole push
uses the same checks and step order as all four segments together.
An execution ends exactly when every accepted count reaches the length
of its original trace, even if that happens on the first push.

Before advancing, check the full lengths against the registered circuits,
per-lane limits and cumulative compression layout. Validate every supplied
lane before mutating any lane. Reject a whole input during a partial
execution, gaps, overlaps, stale views, changed starts or lengths, empty
inputs and wrong lane counts. An input rejected at preflight leaves the
prefix usable. A failure after advancement begins invalidates the run.

`compress(&self)` requires a nonempty prefix of complete executions. A new
whole input after completion deliberately starts another execution, even
if its bytes equal the previous input. To continue one stateful computation
across pauses, use segments of the same execution.

The joint run has one proof operation, `compress()`. Low-level callers
can use `compress_lane_ivc(&key, &runs)` for borrowed lanes or `LaneIvc::finish()`
for an uncompressed lane proof.

## Checkpoint and resume

The opaque checkpoint holds the lane order, completed claims, boundary
roots, accumulated histories and fold state. For an unfinished execution
it also saves the original starts, full lengths, accepted counts, working
RAM and current states.
Each lane uses its existing checkpoint bytes. On resume, validate the lane
version, setup, fold counts and saved boundaries before accepting another
step. The enclosing Rust value stays in memory and has no byte encoding.

Checkpoints contain private witness material. Any future persistent
format would require authenticated, encrypted storage and a separate
record of where to obtain the next input. Inside an execution, provide the
same immutable capture. Between executions, provide the next occurrence. Save the input position and
checkpoint together so a retry can distinguish two identical occurrences.
Checking starts and lengths alone cannot identify a capture. The caller's
storage reference stays outside the proof and checkpoint formats.

## Circuit and verification

Use one transition for every real step of each registered joint circuit.
Keep the existing [committed boundary](../../crates/protogalattice/src/circuit/memory/joint.rs)
and the packing bounds of DR-038. Each lane begins with four zero words.
Let `P` be the previous completed history, `A` the initial boundary of the
current execution and `j` its one-based step index in this lane. Hold
`P` and `A` fixed for this execution. Compute `B_in` and `B_out` from the
actual checked state and memory of each step.

```text
M = H(0x50474c52414d05, RAM in address order)
B = H(0x50474c52414d06, geometry || ROM digest || M || application state)
L(P, A, j, B) = H(0x50474c52414d07, P || A || j || B)
```

Use the four-word hash with the domain and input length in the capacity.
Follow the [DR-038 encoding](../../SPEC.md#joint-memory-in-a-v1-lane-dr-038)
for the five geometry words and four ROM digest words. The link domain
is new. Both cases below use the same circuit.

| Step | Required input | Output |
| --- | --- | --- |
| First | `P`, and require `B_in = A` | `L(P, A, 1, B_out)` |
| Later | `L(P, A, j − 1, B_in)`, with `2 ≤ j ≤ 64` | `L(P, A, j, B_out)` |

The verifier requires one complete set of claims per expected execution.
For each lane it derives `A` from the trusted start, reconstructs the
terminal boundary from the claim, checks the positive step count `n`
against the registration and updates `P = L(P, A, n, B_terminal)`.
It checks the compressed proof against zero initial histories, the final
histories and the cumulative counts. The step index resets at the next
execution. The cumulative lane count continues. There is no closing step.

The intended statement covers the ordered starts, counts and terminal
values under the registered circuits. The caller must check any required
step count against the verified claims. Two external events with identical
public values are indistinguishable to Nightstream. A RAM commitment
alone provides no confidentiality.

## Scope and limits

- Keep each position's circuit, ROM and geometry fixed within a run.
  A different registration starts another run. Different positions may
  use the same circuit. Match lanes by position, never by program name.
- Every execution uses every selected lane at least once. A lane can
  finish early. A workload with a different set of active circuits uses
  a new run. This keeps the first version free of absent lanes
  and artificial steps.
- Apply the current 64-step cumulative limit per lane or its lower key
  limit. Reuse [`ProverKey::check_lane_layout`](../../crates/protogalattice/src/lifecycle/compressed/prove.rs#L21)
  for the full layout. The [current schedule](../../crates/protogalattice/src/compress/layout.rs#L127)
  allows at most eight running claims. After two complete executions every
  lane has at least two steps, so at most eight lanes fit that case.
  Single-execution capacity depends on actual steps and packing.
- Never silently split a run. The caller can compress a completed prefix
  and start a separate run at an execution boundary. Reject an input
  that cannot fit alone.

## Implementation boundary

The generic lifecycle builds on [LaneIvc](../../crates/protogalattice/src/lifecycle/run.rs),
[lane checkpoints](../../crates/protogalattice/src/lifecycle/run/checkpoint.rs)
and [joint compression](../../crates/protogalattice/src/lifecycle/compressed/mod.rs).
The [generator](../../formal/scripts/joint_rust.lean) emits the same ordered
step for every frontend. Its witness includes the previous history,
initial boundary and step index. The core owns witness construction, the shared commitment key,
lane scheduling and the proof encoding. A frontend owns package loading,
application rows and role mapping.

### Starstream adapter

The [Starstream frontend](../../crates/pgl-starstream/src/live/mod.rs)
translates native executions into generic traces. It maps coroutine identities to lane positions and puts interleaving last.

```rust
let prover = TransactionProver::load(package, templates, interleaving)?;
let verifier = TransactionVerifier::load(package, templates, interleaving)?;
let mut run = prover.start();
run.push(&Transaction::new(&wasm, &il))?;
let proof = run.compress()?;
verifier.verify(&[Statement::new(&trusted_wasm, &trusted_il)], &proof)?;
```

Each push supplies one complete execution. More pushes start fresh images
and keep the same programs and positions. The in-memory proof groups the
existing run claims in execution order. Supply one independently authenticated
statement per group. The frontend has no persistent checkpoint API.

The single-execution Starstream codec already carries the counts, terminal
states, RAM commitments and compressed argument. The circuit and keys change,
so both sides must upgrade together. The verifier accepts only DR-041.
The proof contains no transition tag. Multi-execution submission would
also need a source for each group's claims and authenticated starts.

### Migrating callers

- Register the templates with `TransactionProver::load` and
  `TransactionVerifier::load`. Each push finishes an execution. Supply the
  full trace in that push, including all steps that share memory.
- Use `Transaction::new` and `Statement::new` for native executions.
  Starstream authenticates programs, starts, identities, terminal words and
  commitments. Only the trusted circuit template belongs in `Run`.
- Read `RunClaim.memory` as a four-word commitment. To compare a known
  image, recompute its commitment. The frontend no longer opens raw RAM,
  accepts transaction IDs as history inputs or resumes transaction checkpoints.
- For a new frontend, supply the relation through `Circuit::new` and convert
  each lane into a `Trace`. The generic run appends both roots and all six
  index bits. The generic verifier reconstructs the history with
  `JointMemoryShape::ordered_link` starting from zero.

## Reproducing the checks

Run these from the Nightstream root. The [release cases](../../crates/protogalattice/src/joint/tests.rs)
exercise one, two and three positions. They include a shared circuit
in several positions, unequal lengths, compression of a prefix and recovery after
each segment. The three-position example uses small test circuits.

```sh
cargo test --locked --release -p pgl-starstream --lib ordered_ -- --ignored --test-threads=1
cargo test --locked --release -p protogalattice --lib joint::tests::ordered_ -- --include-ignored --test-threads=1
python3 -B tools/joint/ordered.py
python3 -B vectors/joint_memory_check.py
```

## Checks for the full lifecycle and further assurance

### Execution and recovery

1. Prove a single circuit and the two-lane example above without a
   language runtime or benchmark fixtures. Repeat with the same circuit
   registered in both positions. Test unequal lengths, a step with no
   memory accesses and a fresh start equal to the preceding end.
   Separately prove one execution with lengths `[1, 1]` on direct-eligible
   circuits. Require kind 17 there and kind 15 for the `[5, 4]` totals.
2. Require identical claims and proof bytes for whole inputs, segments
   and in-memory recovery at every cut. Test both a partial
   execution and a completed prefix followed by an identical execution.
   Discarding an iterator must leave progress unchanged.
3. Reject gaps, overlaps, stale segments, invalid registrations and
   excess capacity before advancing any lane. Exercise the cumulative
   limit and the ninth running claim. Reject compression of an empty
   run or a partial execution. Reject incompatible checkpoint versions.
4. Verify against independently derived starts. Require the verifier
   to reject changed starts, counts, terminal claims or the order of
   distinct executions, even after recomputing caller-controlled hashes.
   Reject a missing or unfinished execution against the full expected
   sequence. With the proof fixed, change the count split in one lane from
   `4 + 1` to `3 + 2` and recompute every caller-controlled digest. Reject
   the changed claims even though the cumulative count is still five.
   A proof of a complete prefix remains valid for that prefix alone.

### Formal specification and interoperability

The [Lean audit](../../formal/tests/Exec/ExecJointEndpoints.lean)
covers the step and the lane in both directions.

- `v1OrderedStep` assumes bounded geometry and a valid witness. It checks
  the memory step with the registered ROM and links the actual boundaries
  at a local index from one to 64.
- `v1OrderedSound` assumes bounded geometry, injective packing, bounded
  starts matching the ROM, positive counts at most 64, a valid lane from
  zero and matching total length and final history. It recovers the
  executions in order, with each count and endpoint, subject to link,
  RAM or outer boundary collisions. The [decomposition](../../formal/ProtogaLattice/Proofs/Nebula/Circuit/JointOrderedHistory.lean)
  restricts the link alternative to messages in the witnesses and claims.
- `v1OrderedComplete` assumes bounded geometry, injective packing, fitting
  layout and spans, and valid executions from those starts totaling at
  most 64 steps. It constructs an accepted lane proof in the given order.

The [sparse equivalence theorem](../../formal/scripts/Create/JointOrderedEquivalence.lean#L56)
connects one step of this logical block to the interpreted generated Rust.
For any input root, output root and ordered list of memory ports, the
block admits a witness exactly when the sparse equations admit a field
assignment with those values and column zero equal to one. The theorem
requires successful ordered registration, matching ROM words, checked
routing, topology and auxiliary definitions, and a sound and complete
application callback. The [trust boundary](../../TRUST.md#ordered-executions-dr-041)
covers native primitives, witness encoding and extraction.

The [ordered create vectors](../../vectors/README.md#dr-041-ordered-create-proofs)
compare complete proofs produced independently by Lean and Rust on the
same three registered circuits. They cover one create in kind 17 and three
creates in kind 15 with two folds per lane. The comparison includes both
Akita openings. This is evidence for the recorded workload. The theorem
above concerns one step and its field assignments. The [counter vectors](../../vectors/joint_ordered.json)
also exercise links for executions of different lengths.

For a one-step native Small batch, [DirectCheck.direct_iff](../../formal/scripts/Create/DirectProof.lean#L816)
equates the kind-17 checker with registered acceptance for every byte
string under [the registration hypotheses](../../TRUST.md#submitted-proofs). [DirectCheck.submitted](../../formal/scripts/Create/DirectProof.lean#L824)
recovers the canonical bytes and replay and shows that the W23 verifier
consumed the entire opening whenever the checker succeeds.
The folded case uses [Folded.verify_iff](../../formal/scripts/Create/FoldedProof.lean#L582)
under its own registration hypotheses. Starstream authenticates the inputs
to both checkers.

The [direct](../../formal/scripts/Create/DirectProof.lean) and
[folded](../../formal/scripts/Create/FoldedProof.lean) ordered equivalences
identify these checks with the registrations used by the
[combined submission bound](../../formal/tests/Exec/ExecJointLive.lean).
The ordered [extraction proof](../../formal/ProtogaLattice/Proofs/Compression/History/Joint.lean)
uses the actual witness list. It recovers each execution at its claimed
count or identifies a link or committed boundary collision. The combined
bound retains the direct checkpoint coupling, the per-file opening and
replay terms, and each lane's reverse extraction loss and evidence.
See the [assumptions on submissions](../../TRUST.md#submitted-proofs).
The archived transaction model, automatic scheduler and public-RAM
fixture are outside this registration.

## Estimated cost per step

Compare one real step with the committed boundary in DR-040. The estimate
uses Nightstream `04d19f7c`. The number of calls to `push` has no effect
on the calculation.

Each link has 13 field elements, four each for `P`, `A` and `B`, plus
one for the count. At rate 12 the first chunk includes the count and
three words of `B`. The second chunk contains the final word of `B`.
The incoming and outgoing links use different counts, so they need separate
first permutations. The circuit computes both links even on the first step,
when it selects `P` as its input. With the current
[Poseidon2 rounds](../../crates/pgl-hash/src/poseidon2.rs),
[rate](../../crates/pgl-hash/src/duplex.rs) and
[row builder](../../crates/protogalattice/src/circuit/ccs/builder.rs),
one permutation uses `8 × 16 + 22 = 150` power-seven rows.

| Change per step | Logical rows |
| --- | ---: |
| Two permutations for each of two links | 600 |
| Six Boolean bits for `j−1` and five products for `first = ∏(1−bit)` | 11 |
| Four selections between prior history and continuation, plus four checks of `first × (B_in − A) = 0` | 8 |
| Remove the native four input equalities | −4 |
| **Net** | **615** |

The [Rust circuit test](../../crates/protogalattice/src/circuit/memory/joint/tests.rs)
checks the 615-row and 619-column differences against the compiled
committed circuit on a one-slot example. The four output equalities stay.
Each selection uses one product equality
`first × (P − continuation) = input − continuation` per word. The model
adds 14 private inputs per step (four words each for `P` and `A`, plus
six bits for `j−1`) and 605 computed columns (600 powers and five products).
The bit checks and selection assertions add no columns.

For `k` lanes with cumulative counts `n₁, …, nₖ`, the model adds
`615 × (n₁ + … + nₖ)` logical rows. Each lane's first step needs no fold.
Each subsequent step folds its predecessor, for a total of
`(n₁ + … + nₖ) − k` recursive folds before compression. The verifier
computes one link per lane per completed execution.

## Benchmark application

Starstream is a programming language for UTXO smart contracts. Its runtime
decides which circuits to use and how their claims relate to a program.
The current `authorized_amount.create()` benchmark uses coordinator WASM,
UTXO WASM and interleaving. These are three ordinary positions in this
workload. Neither their number nor their roles define Nightstream's API.

The [frontend](../../crates/pgl-starstream/src/live/mod.rs) places interleaving last. It translates each
instance into one lane position, including multiple instances of the
same circuit. Compiled keys can be shared. Progress and claims remain
separate. Starstream IDs have no dedicated field in the core prover
API, witness, history, public claims or checkpoint.

With the [current integration](https://github.com/LFDT-Nightstream/Starstream/blob/832761aa608825d3e02ed5779dc8f3564af10679/starstream-interleaving-prover/src/memory.rs#L266),
signer tables and the method dictionary occupy ROM. A different padded
ROM requires a separate registration and run. Input token ownership
preloads occupy RAM. Such a change alone does not require a new key.
Check the complete ordered registration before sharing a proof. Repeated
creates measure one compatible workload. They do not establish how often
different contracts or calls can share a proof.

DR-039 includes external transaction IDs in its history. This proposal
intentionally drops that binding. For any batch, Starstream must authenticate
membership and order, resolve each actual parent digest and output index,
check authorization and duplicate spends, and associate each member with
one group of verified claims. The frontend may assist with these checks.
The ledger makes the acceptance decision. No new submission format is
part of this proposal.

### Historical cost estimate for the Automatic fixture

The pinned Automatic capture has one step per lane, zero recursive
folds and one joint compression. The model adds **1,845 logical rows**
relative to the native committed boundary. Three successive executions
of the same shape use nine steps, six recursive folds and one compression.
The corresponding increase is 5,535 logical rows.

For the [pinned capture](https://github.com/LFDT-Nightstream/Nightstream/blob/a12aa8d90b9ad1f263522ab091e585e5fc9fc83d571f537890d5419c408daaff/vectors/starstream/create_history/input.json.xz)
at `04d19f7c`, the release build of the current committed circuit gives
the following unpadded counts. Add the [occupied package rows](../../crates/protogalattice/src/circuit/fprime/package/mod.rs#L189)
to the step's rows as [assembly](../../crates/protogalattice/src/circuit/fprime/assembly.rs#L209)
does. The package occupies 93,862 rows including eight link rows. Each
lane has room for 33,554,432 rows.

| Lane | Measured step rows | Measured assembled rows | Projected assembled rows | Increase |
| --- | ---: | ---: | ---: | ---: |
| Each WASM lane | 1,132,258 | 1,226,120 | 1,226,735 | 0.050% |
| Interleaving | 607,048 | 700,910 | 701,525 | 0.088% |

The projected increase is 615 rows per lane for this one-step capture.
Row counts do not predict latency. Compare the same workload on both
circuits. Separately measure the switch from direct compression to the
general folded layout when another execution follows.

### Direct compression

The static count predicts **83 chunks before and after**, with the same
22-variable witness table. Each lane stays below 2²⁰ assignment columns.
The estimate assumes unchanged application inputs, routing and the
shipped v1 package. The table describes the archived Automatic capture.

| Lane | Native columns | Proposed columns | 32,768-column chunks | Free columns in last chunk after change |
| --- | ---: | ---: | ---: | ---: |
| Each WASM lane | 1,012,436 | 1,013,055 | 31 | 2,753 |
| Interleaving | 682,838 | 683,457 | 21 | 4,671 |

To reproduce the estimate, start at [column 97,635](../../vectors/lane_package/fprime_v1.json).
Add memory bits, application state, [application inputs](https://github.com/LFDT-Nightstream/Nightstream/blob/a12aa8d90b9ad1f263522ab091e585e5fc9fc83d571f537890d5419c408daaff/vectors/starstream/create_history/parameters.json),
one input per switch, one column per source wire, materialized routing
sums, `S−1` running access counts and both boundary hashes. The
[pruned network](../../crates/protogalattice/src/circuit/memory/joint/waksman.rs)
uses 47,457 switches and 5,178 materialized sums per WASM lane, and 54,049
and 7,336 for interleaving, using the current nine-term limit. Add 619
columns per lane for the proposal. The [direct layout](../../crates/protogalattice/src/compress/layout.rs)
rounds each lane up separately. Confirm the independent
[span limits](../../crates/protogalattice/src/circuit/fprime/assembly.rs)
and [direct eligibility](../../crates/protogalattice/src/folding/setup.rs)
on the compiled circuits.

### Native create conformance

The [release test](../../crates/pgl-starstream/tests/unit/create_history.rs)
checks the native [ordered capture](../../vectors/starstream/ordered_create/).
Each Small WASM lane has 2,486,475 assignment columns and interleaving
has 1,221,907. They occupy 76, 76 and 38 chunks of 32,768 columns.
The direct proof uses a 23-variable table and two fresh batches with 22
and 21 rounds. The folded case uses the same registered circuits, with
three independent starts and two folds per lane.

### Comparison with the public benchmark

The earlier full-RAM benchmark used a different baseline. For application
width `w` the committed boundary takes `ceil(R/12) + ceil((13+w)/12)`
permutations versus `ceil((9+R+w)/12)` per public boundary. The two WASM
lanes (`w = 47`) tie. Interleaving (`w = 32`) adds one permutation at each
end. That gives **2,145 extra logical rows** per create against the public
benchmark. Replacing the three raw RAM images with three 32-byte commitments
removes 17,312 bytes of terminal RAM payload before framing. Native callers
already use commitments.

### Live comparison with DR-040

On 2026-12-27 we proved the same live `authorized_amount.create()` with
two Small WASM instances and one interleaving circuit. Each took one step.
Both builds used direct compression (kind 17). The public statement,
transaction commitment, trace roots, terminal states and RAM commitments
matched on all six captures. Each distinct export verified in a fresh
ledger process. In a separate check, the DR-041 ledger verifier accepted
its own export and rejected the DR-040 export during proof verification.

| Metric | DR-040 | DR-041 |
| --- | ---: | ---: |
| Warm capture through first verification | 345.69 ms (337.60–353.79) | 351.96 ms (347.00–356.91) |
| Warm push and compression | 284.33 ms (279.34–289.32) | 290.29 ms (287.12–293.47) |
| Warm first verification | 23.52 ms (23.49–23.54) | 23.51 ms (23.32–23.71) |
| Cold capture through first verification | 14.674 s | 14.815 s |
| Peak physical memory including setup | 9.22 GiB | 9.33 GiB |
| Compressed argument | 76,620 bytes | 76,624 bytes |
| Submitted proof | 77,401 bytes | 77,405 bytes |

The 6.27 ms difference in warm medians falls within the observed
variation. These samples do not establish a latency change. Compression
took about 69% of the warm time in both builds. Separate profiles showed
the direct sum-check prover evaluating lane chunks.

The [measurements](../../crates/pgl-starstream/live/ordered-create/measurements.json)
record the raw samples, phase times, revisions and hashes. Two temporary
native thin-LTO release builds used Starstream `b5f45b2b` and Nightstream
`6bd94679`. Each called one loader directly, with identical instrumentation
and an explicit 896 MiB key cache. The [current benchmark](../../crates/pgl-starstream/live/README.md) uses runtime defaults. Starstream normally leaves cache preparation to the
runtime. The timer starts before live capture and includes CBOR encoding,
decoding and the first ledger verification. It excludes contract compilation
and the separate process replay.

The host was a 30-core Apple M5 Ultra with 96 GiB of RAM. Other Lean jobs
were running. Each process verified one cold capture, then reused setup
for two fresh warm captures. The starting side alternated between pairs.
The table gives the median and range of all warm samples. Neither spread
exceeded the 10% threshold for a third pair. Automatic sizing, other
profiles and folding across executions remain unmeasured. The ordered
frontend has no partial checkpoint format.

### Ledger obligations

Starstream must independently check its program roles, execution outputs
and spending rules. Keep the
execution proof fixed and substitute an unauthorized outpoint with the
same application values. Recompute all caller-controlled hashes. Require
Starstream to reject the substitution, a duplicate spend or an invalid
handoff between executions.
