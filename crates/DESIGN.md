# Using ProtogaLattice in Rust

The [counter](protogalattice/examples/full_step.rs) proves and verifies a complete run. A separate [usage test](protogalattice/tests/usage.rs) shows private inputs and error handling. It type-checks but uses a placeholder for the circuit package.

## Usage

1. **Define a transition.** Use [`StepBuilder`](protogalattice/src/circuit/builder.rs) with `Row` and four state elements for the v1 package. Read the input state and private inputs from that builder. Constrain the next state with `finish`. A variable is a column index. A variable from another builder can silently alias a column in this one.
2. **Attach the application.** Load the trusted [circuit package](../vectors/lane_package/) with `Package::from_bytes`. Pass it, your application and its column spans to `LaneAssembly::new`. Use `block.fields()` for field values. Only use `Span::Lane` for a column your constraints restrict to −1, 0 or 1. A narrower span can exclude a valid witness. See the [v1 layout hypotheses](../formal/ProtogaLattice/Claims/FPrime/V1.lean).
3. **Prepare the key.** Both parties build `LaneIvcKey::new` from the agreed assembly and seed. The prover calls `prover_setup`. The verifier must obtain the intended application, setup and public statement independently of the submitted proof.
4. **Prove.** Call [`LaneIvc::start`](protogalattice/src/lifecycle/run.rs) with the assembly, setup, backend and initial state. Supply the private inputs for one step at a time with `step`. A rejected application input leaves the run unchanged. A package error is fatal. After 64 steps, `IvcError::Full` leaves the completed prefix available.
5. **Choose the proof before calling `finish`.** For a single uncompressed run, `finish` consumes the run. It returns no proof for zero steps. [`verify_lane_ivc`](protogalattice/src/lifecycle/final_proof.rs) takes the key, expected step count, endpoints and optional proof bytes. For [compression](#compression), pass the unfinished runs instead.

The verifier can build the application without executing it. The [verifier-only builds](../VERIFY.md#rust) omit witness generation. Both WebAssembly targets verify uncompressed proofs on public data. Compression needs `std` and Rayon. Cargo unifies features across dependencies, so check the final application's dependency graph for anything enabling `prover`.

## Circuit and transcript invariants

The recursive circuit `F'` checks the preceding fold. On its own it leaves the next application state free. The package hides the bare constraint system so a caller must attach the application that constrains this state. The [assembly tests](protogalattice/src/tests/assembly.rs) exercise invalid layouts. [Algorithm 5](../SPEC.md#algorithm-5-ivc-verifier) specifies the row and column offsets and the hypotheses on the application's cells.

### The data

The builder sums coefficients for each column, drops zeros and emits cells in column order within each row. The public parameter digest hashes cells in this order. See [Lean's assembly proof](../formal/ProtogaLattice/Proofs/Circuits/Assembly/Bridge.lean).

Column zero holds one. The next two groups of columns hold the input and output states. The verifier uses the public cells to reconstruct their contribution to each claim. The prover keeps the remaining cells in the setup. The parameter digest binds the assembled constraint system and its layout, including the column exponent. One trusted package can therefore serve applications of different widths, each with its own key.

The builder uses the same matrix cells for witness generation and satisfaction checks. Each defining row reads only columns already available. This avoids maintaining a second description of the computation. The builder design adapts SuperNeo's variables, affine forms and gate construction. See [NOTICE](../NOTICE).

### One transcript schedule

The [schedule](protogalattice/src/folding/transcript/schedule.rs) fixes the order of messages and challenges. Each phase consumes the previous phase. One traversal records the I/O pattern for the tag, one writes the prover's tape, and one reads the verifier's proof. The same validated shape supplies message lengths to all three. A length mismatch must fail even if processing continues to the end of the tape. See [the transcript](../SPEC.md#5-transcript) and [the tag fixtures](../vectors/lane_fs/tags.json).

The prover verifies its own bundle before advancing the running witness. The first step leaves one fresh assignment pending. Each later step folds the preceding assignment. This is why the uncompressed final proof needs one more fold.

## Compression

[`ProverKey::check_lane_layout`](protogalattice/src/lifecycle/compressed/prove.rs) checks the ordered keys and step counts before witness generation. Use the same order for `compress_lane_ivc` and the public `RunStatement` values passed to [`verify_lane_ivc_compressed`](protogalattice/src/lifecycle/compressed/verify.rs). Every run must be nonempty and use the same lane protocol.

A general opening can hold 32 fresh claims alone or 31 claims with at most eight running claims. A run longer than one step contributes both a fresh and a running claim. The pinned schedules can therefore limit a batch before the protocol's run bound does. The verifier uses the registered key and schedule. See [the wire formats](protogalattice/src/support/wire.rs) and [Algorithm 6](../SPEC.md#algorithm-6-compressed-ivc-verifier).

For the registered seed and schedule, the live prover loads the pinned verification key and checks the Akita setup prefixes for general openings. A direct argument binds the pinned key bytes in its statement and opens only `W`. The prover retains the seed until an operation needs the Ajtai key words. Before a general opening, it commits the derived words under the registered schedule and checks that commitment against the pin. Lane provers share those words and can request an NTT prefix up to a byte budget. Eager preparation remains available to applications that prewarm their general prover.

### Direct proofs for one-step runs

When every run has one step, each running accumulator is the public initial one, and the prover opens
the packed assignments directly. At most 64 such runs fit, if their packed width fits a pinned row.

**Direct-assignment final proofs (DR-034).** The prover emits wire kind 17 for a single-group proof over the packed private assignments. Kind 16 reads previously issued direct proofs with full round coefficients. The decoder dispatches on the kind before reading the run parts, checks one-step eligibility for every direct run and derives the Akita row from the registered layouts. Kind 15 still requires a full fresh commitment for every run, including previously issued one-step proofs.

The direct prover declassifies the evaluations of the scaled quotient at `batched_sumcheck`. The prior public claim and the transmitted tail recover its constant term. Multiplication by the public equality polynomial is injective over the field, including when its slope vanishes. The quotient evaluations therefore reveal the same round polynomial that the verifier absorbs. [DR-034](../paper/decisions/DR-034-direct-fresh-compression.md)

### GPU engines and concurrent final checks

Keys and verifiers use one shared pool for Akita and the direct one-step batch. The pool has at most 16 workers.

The default build runs on the CPU. The `metal` feature enables GPU compression on Apple Silicon macOS. The `cuda` feature enables GPU folding and compression on x86-64 Linux with glibc. CUDA requires at least 10 GiB of memory on the first NVIDIA device.

`joint::Prover::load` uses `Engine::Auto`. Pass `Engine::Cpu`, `Engine::Metal` or `Engine::Cuda` to `joint::Prover::load_with_engine` to select an engine for one prover. A CPU request skips GPU detection. Metal folds on the CPU. An explicit GPU request fails if the build or device cannot provide that engine.

A private `ExecutionPlan` opens the masked commitment device, Akita kernels and, for CUDA, the folding backend before the prover builds the compression key. If any of those resources fail to open, `Auto` uses the CPU for both stages. This order lets the prover build the key once. The prover and key take ownership of their resources for new and resumed runs. Standalone compression keys still select their own devices.

The GPU handles supported sizes of masked commitments, key folds and openings. A GPU failure during proving ends the operation. The CPU never retries it.

The CUDA folding backend keeps the running witness and the last fresh instance on the device. For eligible witnesses, `compress/gpu_witness.rs` gathers the cells of `W` there. Akita uses that copy for the commitment and opening. The CPU reads the cells for the compression sum-checks.

`pgl_metal::ProductSumcheck` gives the CPU's messages, is slower and does not detect a failed command buffer. On a 30-core M5 Ultra that other work shared, the direct batch's sum-check took 20 ms on the CPU and 2,232 ms on the GPU at `2^25` cells, and the key's took 3.8 ms and 13.3 ms at `2^19` (medians of nine).

On Metal, masked operands and their masks reach the same device. Treat the device and driver as trusted. A finished command buffer alone does not establish completion of every kernel. The final dispatch counts completed tiles and the host checks the count before using the results.

Compression sum-checks stay on the CPU. After replay, matrix evaluation and the Akita opening check can run concurrently. The verifier examines the results in protocol order to preserve the rejection reason.

**Three folded transactions with the retired DR-039 adapter.** The [archived benchmark](https://github.com/LFDT-Nightstream/Nightstream/blob/af34feaa153c04d8eca5da4028e5dd99d800260021e8afea6732f5ac22b2a97e/crates/pgl-starstream/live/README.md#time-three-folded-transactions) folded three transactions into four lanes and compressed them into one kind 15 proof. All three builds produced the same 234,176 bytes and verified the proof. The table gives warm medians in milliseconds. These results predate the native DR-041 adapter.

| Engine and host | Samples | Folds 1, 2 and 3 | Compression | Total (range) | Cold total | Peak memory |
|---|---|---|---|---|---|---|
| CPU, Ryzen 7 7700X | 5 | 35, 1,280, 1,720 | 5,004 | 8,218 (8,206 to 8,250) | 10,026 | 16.0 GiB |
| CUDA, RTX 4090, same host | 9 | 32, 182, 211 | 1,918 | 2,527 (2,505 to 2,570) | 3,659 | 15.6 GiB, and 7.2 GiB on the GPU |
| Metal, 30-core M5 Ultra | 9 | 20, 314, 453 | 1,578 | 2,419 (2,391 to 2,464) | 3,160 | 17.0 GiB |

The builds used thin LTO, `target-cpu=native`, an 896 MiB cache budget, Akita at `815db1f6` and Starstream at `dd771974`. The Ryzen build disabled AVX-512 because Rust 1.99.1 crashed while compiling SuperNeo. The Metal build folded on the CPU. Peak memory includes cold setup and reports resident memory on Linux and physical footprint on macOS.

## Compact lane packages (DR-035)

Use `Package::from_protocol_bytes` with `LaneProtocol::CompactV2` and the trusted v2 CCS and witness program. The ordinary constructor selects v1. The prover, verifier, state hash and wire decoder derive their protocol from the package or verifier key. Version 2 encodes c₀ once and recovers the canonical representative for Akita. Each package's public-parameter digest binds the regenerated circuit and layout.

The compact witness recipe and sparse CCS use the Karatsuba basis emitted by Lean. Applications verifying an earlier compact proof load its original trusted package.

## Joint application and memory circuits (DR-038)

For the public API, see the [ordered prover and verifier](../paper/decisions/DR-041-ordered-executions.md#public-rust-lifecycle).

`JointMemoryShape` owns the padded ROM and derives its digest at construction.
The constructor accepts 32-bit words. The circuit uses these constants in the
record expressions and both state hashes. Neither `committed_root` nor `public_witness`
takes a second ROM. A changed image requires a newly assembled circuit.

`JointMemoryShape::circuit` compiles the application callback and the memory constraints
into one `StepCircuit`. The callback receives the authenticated application state, its
private inputs and the same ordered `MemoryPort` variables the memory rows constrain.
It must constrain the operation pattern, addresses, data and next application state.
Callers choose the circuit and key before proving. Assembly rejects layouts that do
not fit. The circuit adds no proof format, verifier mode or fallback.

### Ordered executions (DR-041)

The [joint memory shape](protogalattice/src/circuit/memory/joint.rs)
builds the ordered step with `circuit`. Its witness ends with the prior
history, the initial committed boundary and six little-endian index bits.
The verifier uses `ordered_link` to compute the expected history.

The [public lifecycle](protogalattice/src/joint.rs) registers circuits
once. A run selects a fixed sequence of circuit indices. Repeated indices
share keys and retain independent lane state. Every execution supplies a
fresh start for each position. A segment advances each unfinished lane by
one step. The [prover](protogalattice/src/joint/prove.rs) checks the full
layout before advancing, distributes workers across lanes and compresses
only complete prefixes. The verifier reconstructs the histories from
trusted order, independent starts and the ordered claims.

[Recovery](protogalattice/src/joint/prove/checkpoint.rs) uses the lane
checkpoint codec. The enclosing value stays in memory. It holds the lane
order, boundary roots, claims and any unfinished execution. Completed
executions need no retained RAM images.

The [Starstream adapter](pgl-starstream/src/live/mod.rs) converts templates
and native captures, resolves program and role order and checks witness
layout. Starstream authenticates application boundaries and ledger state.
Only public traces, inputs and images are supported. Starstream measures
setup, proving and compression in its own runtime. The frontend delegates
key management to the generic prover.
[DR-041](../paper/decisions/DR-041-ordered-executions.md) records the
statement, capacity limits and caller obligations.

### Generating the joint step

The [Lean reference](../formal/scripts/Create/JointOrdered.lean) registers
a circuit from geometry, an application fragment and padded ROM. Routing
depends on dimensions. The captured accesses supply witnesses after
registration. A zero ROM constant can remove a sparse cell.

[JointProgram](../formal/scripts/Create/JointProgram.lean) supplies the slot
equations, record expressions, switch equations, digest tags and history order.
[The generator](../formal/scripts/joint_rust.lean) renders these into a private
[native module](protogalattice/src/circuit/memory/joint/generated.rs).
Run `python3 tools/joint/generate.py` after changing it. The module uses the
existing Rust builder, Waksman traversal and hash gadgets. It calls the
application once between memory routing and the final digest. The closure may
allocate intermediates or return affine forms. The Rust package needs no Lean
installation, new artifact or runtime dispatch. Geometry selection, setup
reuse, F′ and the verifier's registration rules are unchanged.

The [source proof](../formal/scripts/Create/JointRust.lean) checks the
formatted Rust file against the ordered reference for each admitted geometry.
It interprets the generated subset using builder and hash operations as
primitives. The callback receives the same state, auxiliary variables and port
fields on both paths. The registration theorem specializes this comparison to
application fragments with assertion rows and affine outputs. See the
[host contracts](../TRUST.md#generated-rust-and-native-registrations).

[Local comparisons](../tools/joint/README.md) export each native
registration. Rust checks private input counts, the column defined by each
row, assignments and zero padding. Lean compares the matrices and traces
with its own registration and checks every sparse equation with
[Native.checkAssignment](../formal/scripts/Create/JointAssignment.lean).
See [TRUST.md](../TRUST.md) for the application and registration assumptions.

### Routing

The joint circuit orders targets by slot, terminal ROM cell, then terminal RAM
cell. `waksman::OutputMask` tracks one omitted interval. A merge needs both
inputs if either output matters. The child intervals omit pairs entirely inside
the gap and account for unpaired bypass wires (`Waksman.pair_interval` and
`Waksman.child_interval` in Lean). The same mask determines the circuit size,
switch order and public witness. The host computes a complete matching to find
switch settings, then emits only retained choices and RAM terminal stamps.
The verifier never takes a full matching as input.

Use `bit_inputs()` for the leading bit columns eligible for `Span::Lane`. The first
output of each Waksman switch needs a field span. Application inputs use the spans
justified by the application's own constraints.
`public_witness` routes public traces using data-dependent indexing and sorting. It
returns the memory and application inputs and updated RAM. Append the two
roots and index bits before stepping. Keep the same `LaneIvc` after compression.
The verifier uses `committed_root`, `root_from_commitment` and `ordered_link`
to reconstruct the statement and checks the expected step count. The counter example and negative cases are in
`crates/protogalattice/src/tests/lane_ivc/ivc_joint_memory.rs`.

**Runs are linked only through one value.** Each WASM run's final `comm_chain` enters the ledger's
transaction commitment, which the interleaving's final words must equal. No state, memory root or
timestamp passes between runs. These checks are the application's and stay in Rust.

### Live Starstream adapter

Starstream supplies the application relation, memory geometry and padded
ROM through [trusted templates](pgl-starstream/src/live/application.rs).
A template contains no trace. Native executions carry the initial state,
starting RAM and steps separately. The [adapter](pgl-starstream/src/live/prove.rs)
converts those steps into generic traces, checks the registered program and
maps each distinct coroutine to one lane position. Interleaving comes last.
Instances can share a circuit and still have independent starts and claims.

The [native benchmark](pgl-starstream/live/README.md) exercises the ledger's
normal capture, submission and verification path. The ledger resolves
contract images and previous outputs, checks the method dictionary and
terminal words, and authenticates the transaction commitment. The adapter
has no transaction digest input or separate ledger implementation.

### Joint transactions

[`TransactionProver::start`](pgl-starstream/src/live/prove.rs) creates an empty run.
The first `push` establishes the ordered WASM roles and programs, followed by
interleaving. Every append checks all lane capacities, layouts and memory
operations before advancing any lane. Rejected input leaves the prefix usable.
An error during folding invalidates the run because some lanes may have advanced.
`compress` borrows a complete prefix. The run keeps its witnesses in memory
during compression so the caller can push more executions afterward.

The [scheduler](protogalattice/src/joint/prove.rs) counts the folds due on
each push. The first step of an empty lane leaves a pending assignment.
Every later step folds the previous assignment, including across execution boundaries.
The prover runs lanes with no folds first, in concurrent batches bounded
by the available CPU threads. These lanes do not use the folding backend.

Each folding lane gets one thread, then the lanes divide the remaining
threads in proportion to their fold counts. Each batch fits the host's CPU
budget. A lone lane and compression can use the whole CPU. Scheduling
changes execution order only. The proof keeps the original lane order.

Construct `Transaction::new` from native executions. For [verification](pgl-starstream/src/live/verify.rs),
construct `Statement::new` from the trusted starts, in the same order.
The caller must authenticate each execution and its ledger context.

The batch pads every circuit to the widest one, so both sides must load the same
set of circuits. The prover holds the witnesses of all runs in memory. One
argument admits at most eight lanes with more than one step, including interleaving.

The frontend has no transaction checkpoint API. The low-level
[lane checkpoint](protogalattice/src/lifecycle/run/checkpoint.rs)
contains private witness data. Callers must authenticate storage and
protect confidentiality. A checkpoint cannot replace proof verification.

### Live change spends and create vectors

The [live change workload](pgl-starstream/live/README.md#prove-three-spends-of-change)
uses three separate ledger submissions. Starstream verifies the proof for
each spend against its predecessor. The ledger checks the outpoints and
authorization for each submission.

The [create test](pgl-starstream/tests/unit/create_history.rs) compares
the [Lean vectors](../vectors/README.md#dr-041-ordered-create-proofs) with
the complete direct proof after one push and folded proof after three.
It uses lane checkpoints to inspect all six folds.

Joint memory routes equal words in original index order on both sides of
the permutation. Padding and a real zero record can have the same value.
A stable order gives both provers the same routing bits and commitments.
The circuit checks the permutation without prescribing the tie order.

## The Starstream front end without the old Nightstream crates

The [frontend](../frontend/) builds WASM circuits and witnesses in a separate Cargo workspace. Its execution tools use Wasmtime, whose dependency tree falls outside the core workspace's [dependency policy](../deny.toml). The core adapter depends on `pgl-application` without bringing in Wasmtime. [NOTICE](../NOTICE) credits the code ported from SuperNeo.

[`live::application`](pgl-starstream/src/live/application.rs) is the only conversion between the two. `template` builds the trusted relation that `TransactionProver::load` and `TransactionVerifier::load` take. `run_start` builds the public start. Both read the memory geometry from the `Program`, so a circuit and its images cannot disagree. State words at or above `q`, columns above 32 bits and operation flags other than 0 and 1 are errors.

`WasmSize::segments_into` packs shared columns straight into each step witness and builds a padding row once per segment. The caller owns the temporary batch and can lend the first witness allocation to the next run. `R1csApplication::step_owned` checks the same input as the borrowed step and moves the witness into the transition. `live::Run::steps_with` writes the result in the existing field order and returns the final witness allocation on success. The Starstream prover clears its two buffers after each instance and retains at most 128 MiB of combined capacity. This limit applies between captures, excluding the live executions and setup.

## Secrets and constant time

Proofs are not zero-knowledge. Timing precautions in the step prover and final check aim to limit additional disclosure. The compression prover exports witnesses into ordinary buffers. It does not wipe those buffers, and Akita's commitment and opening are not constant time.

### Where a secret can become public

[`Secret`](protogalattice/src/backend/inputs/secret.rs) has no value-printing debug output, ordering or ordinary equality. The prover's arithmetic lives outside the backend, where it cannot expose raw values. Keeping the prover and verifier in the same crate lets Rust restrict this access to the backend module. The [boundary test](protogalattice/tests/ct_boundary.rs) checks exposure sites and the declared reasons for declassification.

`SecretVec` wipes its allocation on drop, including spare capacity. Decoding a malformed witness wipes the partially filled destination. The caller must wipe the original bytes. Register and stack temporaries remain outside this guarantee. The [buffer tests](protogalattice/tests/secret.rs) check reuse of caller allocations on the pinned toolchain. Rust does not guarantee that reuse.

### Data-independent timing and blinding

- **Data-independent timing.** The step prover and the prover's final check run under `with_dit`, on
  aarch64 CPUs that have it. DIT is per thread, so the CPU backend sets it on each thread it starts.
  On x86_64 the kernels assume that `mul` and `adc` take the same time for any operands.
  On Intel processors that expose DOITM, [Intel's timing guarantee](https://www.intel.com/content/www/us/en/developer/articles/technical/software-security-guidance/best-practices/data-operand-independent-timing-isa-guidance.html)
  covers listed instructions with DOITM enabled. The prover neither enables nor checks that mode.
  The assembly review checked branches. It did not establish operand-independent timing on Intel or AMD.
- **Blinded commitments.** `commit_blinded` computes `A(w + r) − A·r` for an `r` derived from a fresh seed of
  the operating system. Each key element is derived once for both sums. The encoding cannot be blinded
  this way, since balanced ternary digits do not add.
- **The CUDA backend does not blind.** The CPU blinds because an Apple M5 multiplies zeros at another speed.
  On an RTX 4090, commitments to 4,096 zero rings and to random ternary ones take the same time: 487 µs,
  `|t| ≤ 1.13` in every crop, at 20,000 of each, which resolves 0.37 µs (`ct_timing_cuda`, 2026-12-23).

## Compute backends

[`Backend`](protogalattice/src/backend/mod.rs) keeps witnesses resident between calls to avoid uploading them for every kernel. The CPU defines the reference bytes. Check an implementation with `pgl_conformance::all`. A backend must reject foreign witnesses and return an error when it cannot execute a job. The host checks round sums, lengths and the completed bundle.

The [CPU backend](protogalattice/src/backend/arithmetic.rs) selects the field kernels for public values. [Direct compression](protogalattice/src/backend/direct.rs) works on typed witnesses. The unexported [ARM64](../arm64/) and [x86-64](../x86/) crates isolate assembly from the safe workspace. The prover checks optional CPU instructions at runtime and keeps Rust paths for unsupported machines. Verifier-only builds do not link these crates.

Fresh column weights belong to the prover. After sum-check, the prover returns their buffers to its key. The verifier recomputes the evaluation from the circuit and transcript challenges, including when both calls share a setup.

The prover and CUDA engine use the same revision of the [Akita fork](https://github.com/nicarq/akita). The independent verifier continues to use [upstream Akita](https://github.com/LayerZero-Labs/akita). [Cargo.toml](../Cargo.toml) pins both revisions.

The CPU and CUDA backends both live in this crate, so `SPI_VERSION` remains 1 even though the kernel methods now return `Result` and `stage_assignment` takes a slice. Once a backend lives outside the crate, breaking changes increment both `SPI_VERSION` and the crate’s major version. Additive changes leave both unchanged.

`backend/cuda.rs` implements `Backend` on `akita-cuda`, behind the `cuda` feature.
The joint prover shares one CUDA folding backend across all its lanes.
New and resumed lanes use that backend. The prover keeps the circuit tables and key on the GPU
between steps. Each step uploads its assignment and challenges. Scoped threads advance
independent lanes. Only CPU lanes switch worker counts. The `cuda_conformance` test runs the
same vectors as the CPU tests on an NVIDIA host.

Metal accelerates compression only. For CPU-folded runs, the compression prover can call the masked commitment kernels of either GPU directly through [`backend/masked.rs`](protogalattice/src/backend/masked.rs).

## Size limits, threads and the key

The prover derives the commitment key from a seed as needed. A shared prepared prefix trades memory for reuse. `Cpu::with_memory_limit` bounds the size of a job before allocation. It does not cap the whole process. The [profile limits](protogalattice/src/ccs/shape.rs) apply when decoding a key, since even a short header can request a large allocation. See the [CPU limits](pgl-conformance/tests/cpu.rs) and [wire tests](pgl-conformance/tests/wire.rs).

### Threads

`support::par::split` runs a sum over scoped threads and `par::chunks` writes a table in
pieces on them, with the `std` feature, on every core by default. Without `std` both run on the
calling thread. The bytes are the same for any number of threads. `Cpu::with_threads(1)` runs on
the calling thread. Akita and the direct one-step batch run on the shared pool in `support::par`.
Each worker has a 64 MiB stack for Akita's NTT loops under fat LTO.
Compression runs the general path's sum-checks, fold and weights on the caller's rayon pool. A
proof may start on any thread, a rayon worker included. The threads a proof starts itself use the
shared pool, because the thread that waits for them can be the last free worker of the global one.
A rayon worker that waits takes other tasks, and one of them can need the lock the worker holds. So a
plain thread fills the key's lazy values and holds the GPU when the caller is a rayon worker.
`pgl-starstream/tests/only_global_worker.rs`, `proofs_that_share_a_fresh_key_finish` and
`one_rayon_worker_finishes_two_gpu_commitments` check these rules.

## Stability

The kind and version bytes identify the [wire format](protogalattice/src/support/wire.rs). A version match alone does not authenticate the circuit package, seed or public statement. Use an independently registered key. See [compact packages](#compact-lane-packages-dr-035) for version selection.

### Dependencies

The workspace lints forbid `unsafe_code` in each member. The separate
`timing/` workspace uses `unsafe` for its DIT probes. The browser verifier
can omit `prover`, which enables blinding and secret handling. See the
[feature declarations](protogalattice/Cargo.toml) for the dependency split.

The workspace [manifest](../Cargo.toml) pins Git revisions because cargo-deny matches Git sources by URL. [Cargo.lock](../Cargo.lock) fixes the dependency graph. The prover and verifier use separate Akita revisions. The prover fork batches recursive openings and uses signed witness digits.

The `cuda` feature uses the prover fork’s `akita-cuda` crate on x86-64 Linux with glibc. The fork ships PTX compiled from Rust with `cuda-oxide`. The NVIDIA driver compiles the PTX for the device. The crate loads `libcuda.so.1` at runtime through `libloading`, so the build needs neither the CUDA toolkit nor a GPU. All unsafe driver calls stay in the dependency.

## Open questions and risks

Source files and tests cite the original question numbers.

- **2. Persistence.** [DR-017](../paper/decisions/DR-017-wire-formats.md) predates wire kinds 11 through 17 and compact v2. Which encodings will the ledger persist? How will it authenticate the verifier key and distribute the seed?
- **5. Privacy.** Which applications can accept the information in a proof? The uncompressed final proof includes a witness. Compression makes no zero-knowledge claim.
- **7. Feature selection.** Should CI also inspect the browser dependency graph for accidental unification with `prover`?
- **8. Constant time after compilation.** LLVM has turned mask selections into data-dependent branches. `select_unpredictable` is a hint. Inspect release assembly with the deployment compiler and profile. The [timing test](protogalattice/src/tests/ct_timing.rs) has shown an intermittent AArch64 difference in `Secret::<Scaled>::add` even with DIT. A full quiet-machine run remains outstanding. The [timing probes](../timing/) help isolate the source. See [the historical evidence](DESIGN-HISTORY.md) for the tested builds.
- **10. Diagnostics.** Reporting the first unsatisfied row could help authors debug a circuit. It would also disclose more than the single bit returned today.
- **11. Linear forms.** Would materializing an affine expression in a new column justify the cost for long expressions?

The Rust verifier has no Lean extraction. The [trust guide](../TRUST.md#6-rust) distinguishes the assembly theorems from tests of the Rust implementation.
