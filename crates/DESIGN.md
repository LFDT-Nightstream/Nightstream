# Rust design

## Usage

Start with the [counter](protogalattice/examples/full_step.rs). It builds a
transition on four field elements, proves three steps and verifies the result.
For a transition that requires a nonzero private input, see the
[usage test](protogalattice/tests/usage.rs). Its package loader is a stub.

**An uncompressed proof includes the final accumulator witness.**
Compression makes no zero-knowledge guarantee. Use only public traces,
inputs and memory images with the ordered prover.

Build the verifier's key from your own application, trusted circuit
package, layout and agreed seed. Supply the expected step count and both
endpoint states independently of the proof. Keep the original trusted
package for [older compact proofs](../paper/decisions/DR-035-compact-lane.md).
The wire version alone cannot identify the circuit.

### Choosing a proof

- For an uncompressed proof, [`LaneIvc::finish`](protogalattice/src/lifecycle/run.rs)
  consumes the run. At zero steps it returns `None`, which
  [`verify_lane_ivc`](protogalattice/src/lifecycle/final_proof.rs)
  accepts only for identical endpoints of the expected width.
- To combine runs or keep proving after a prefix, call
  [`compress_lane_ivc`](protogalattice/src/lifecycle/compressed/prove.rs)
  before `finish`. It borrows the runs. Call `ProverKey::check_lane_layout`
  before generating witnesses. Capacity depends on the layout and step
  counts. Use nonempty runs of the same lane protocol. Pass their
  `RunStatement` values to the [verifier](protogalattice/src/lifecycle/compressed/verify.rs)
  in the same order.
- For ordered executions, follow [DR-041](../paper/decisions/DR-041-ordered-executions.md#public-rust-lifecycle).
  Sharing a proof does not link the lanes' application states. Enforce
  any required relationship in the circuit or check the verified claims.
  [Starstream](../paper/decisions/DR-041-ordered-executions.md#starstream-adapter)
  leaves transaction authentication to the ledger.

If the application rejects an input, retry the step on the same `LaneIvc`.
The [`ivc_lane_small_application` test](protogalattice/src/tests/lane_ivc.rs)
does this with a bad inverse. At the v1 limit of 64 steps, `IvcError::Full`
still lets you finish. Discard the run after `IvcError::Package`.

## Circuit invariants

The recursive circuit `F′` checks the previous fold and leaves the next
state free. Attach your application with `LaneAssembly::new` to constrain it.
[Algorithm 5](../SPEC.md#algorithm-5-ivc-verifier) specifies the layout.

`StepBuilder` adapts [SuperNeo's variables, affine forms and gates](../NOTICE).
Never mix variables from different builders. A `Var` holds only a column
number. If both builders have issued column 12, Rust cannot tell one from
the other.

Use `block.fields()` for the default layout. Reserve `Span::Lane` for
columns the circuit restricts to −1, 0 or 1. A bit needs its own Boolean
constraint because −1 fits in a lane. A span that's too narrow can exclude
a valid witness. Lean's [`v1_encodes`](../formal/ProtogaLattice/Claims/FPrime/V1.lean)
requires both `V1LaneFits` and `B.FitsSpans`.

For [joint memory](protogalattice/src/circuit/memory/joint.rs), the application
must constrain which ports are active, the operations, addresses and values,
and how they affect the next state. The ROM is part of the circuit. Changing
the image requires a new assembly.

### The data

The public parameter digest depends on cell order. To match
[Lean](../formal/ProtogaLattice/Proofs/Circuits/Assembly/Bridge.lean),
sum the coefficients of each column within a row, drop zeros and emit the
remaining cells in column order.

A real zero record can equal a padding record. [Routing](protogalattice/src/circuit/memory/joint/public_trace.rs)
preserves the original order of ties on both sides of the permutation.
A different pairing could satisfy the circuit but give Rust and Lean
different switch bits and commitments.

For changes to the joint step, [regenerate the Rust module from Lean](../tools/joint/README.md)
and compare the registrations. The [source proof](../TRUST.md#generated-rust-and-native-registrations)
assumes the Rust builder and hash operations meet their contracts.

## Memory and concurrency

`Cpu::with_memory_limit` applies per job. Budget separately for concurrent
jobs, cached key material and retained witnesses.

[Lane checkpoints](protogalattice/src/lifecycle/run/checkpoint.rs) contain
private witness data. Protect stored checkpoints against disclosure and
tampering. Resuming a checkpoint does not verify a proof.

[`SecretVec`](protogalattice/src/backend/inputs/secret.rs) wipes its
allocation on drop. You must wipe the original input bytes. Compression
copies witnesses into [buffers it leaves unwiped](../TRUST.md#6-rust).

### GPU engines and concurrent final checks

The [joint prover](protogalattice/src/joint/prove.rs) chooses where to fold
and compress up front so it only builds the compression key once.
[`Engine::Auto`](protogalattice/src/lib.rs) falls back to the CPU if GPU
initialization fails. An explicit GPU request fails instead. Once proving
starts, a GPU error ends the operation.

CUDA keeps unmasked witnesses on the GPU between folds. With Metal, the
CPU handles folding. Both accelerate compression. The [device and driver
must be trusted](../TRUST.md#6-rust) because the GPU receives both the
masked operands and their masks.

Compression sum-checks stay on the CPU. The [Metal implementation](pgl-metal/src/product.rs)
produced the same messages but took [2,232 ms versus 20 ms on the CPU](https://github.com/LFDT-Nightstream/Nightstream/blob/efa3bfcf89b99a1e73932425634da4313e22b359e6b56c851570db1e1f4f3c8a/crates/DESIGN.md?plain=1#L64)
for a direct batch of `2^25` cells on a shared M5 Ultra.

The [live-create CPU kernels](https://github.com/dcSpark/ProtogaLattice/pull/80) share
streamed key columns across commitments. Each witness still gets its own mask.

After sum-check the prover can reuse its [column weight buffers](protogalattice/src/compress/key.rs).
Even when they share setup, the [verifier](protogalattice/src/compress/verifier.rs)
recomputes the evaluation from the circuit and transcript challenges.

Check that the [native Poseidon2 loop](pgl-hash/src/poseidon2/native.rs)
unrolls in release builds. In [an earlier implementation](https://github.com/LFDT-Nightstream/Nightstream/blob/1176b3104c7314fec9dcf7ea6399e9f09c356846b27697fc4a8be32fe34e4b4f/crates/DESIGN-HISTORY.md?plain=1#L3054-L3058),
switching to a signed multiply prevented unrolling and raised the time
per permutation from 1,822 to 2,535 ns. The current Montgomery loop
already uses signed coefficients.

### Threads

A waiting Rayon worker can pick up a task that needs a lock the worker
already holds. To avoid deadlock when proving from Rayon, a plain thread
initializes the key on demand and takes the GPU lock. Akita uses a
separate pool so a proof can finish even when it starts on the
[only global worker](pgl-starstream/tests/only_global_worker.rs).
Each worker gets a 64 MiB stack for the NTT loops under fat LTO.

## Dependencies

Cargo unifies features. Check the final [verifier build](../VERIFY.md#rust)
for dependencies that enable `prover`. The workspace ban on unsafe Rust
covers only our own crates.

The [ARM64](../arm64/) and [x86-64](../x86/) crates keep assembly outside
the safe Rust workspace. The prover checks for optional instructions at
runtime and falls back to Rust. Verifier-only builds omit both crates.

[Cargo](../Cargo.toml) pins the prover and CUDA engine to the same
[Akita fork](https://github.com/nicarq/akita). The independent verifier
uses [upstream Akita](https://github.com/LayerZero-Labs/akita).

### The Starstream front end without the old Nightstream crates

The [frontend](../frontend/) uses application and WASM circuits
[ported from SuperNeo](../NOTICE). Its separate workspace keeps Wasmtime's
dependency tree outside the core [dependency policy](../deny.toml).
The adapter uses `pgl-application` without linking the execution engine.

The [WASM frontend](../frontend/pgl-wasm/src/nebula.rs) can move a witness
into a step and [return its allocation](../frontend/pgl-application/src/nebula/live.rs)
for the next run. [Starstream](https://github.com/LFDT-Nightstream/Starstream/blob/abb5f58f2f8c9f9c4ca9a181c56c8908b28f137a/starstream-proving-runtime/src/prover/prove.rs#L119-L144)
clears the batch and witness buffers after each instance. Its 128 MiB
limit covers their combined capacity between captures, excluding setup and
live executions.

## Open questions and risks

### Constant time after compilation (open question 8)

The [timing test](protogalattice/src/tests/ct_timing.rs) has shown an
intermittent difference in `Secret::<Scaled>::add` on AArch64 even with
data-independent timing enabled. A full run on a quiet machine remains
outstanding. See the [original measurements](DESIGN-HISTORY.md).

LLVM has turned mask selections into data-dependent branches. Inspect the
release assembly for the compiler and profile you ship.

On x86-64 the kernels assume operand-independent timing for `mul` and `adc`.
The prover neither enables nor checks [Intel's DOITM](https://www.intel.com/content/www/us/en/developer/articles/technical/software-security-guidance/best-practices/data-operand-independent-timing-isa-guidance.html).
Branch inspection alone cannot establish that assumption.

### Other open questions

- Which proof encodings will the ledger retain? How will it authenticate
  verifier keys and distribute seeds?
- Should CI check the browser's resolved features for `prover`?
- Could we report the first unsatisfied row without disclosing more than
  the caller intended? Today the caller learns only that a constraint failed.
- When does reusing a long affine expression justify an extra column?
