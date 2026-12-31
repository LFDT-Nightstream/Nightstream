# Rust design

[Lean](../formal/) specifies v1. [Test vectors](../vectors/README.md)
compare Rust with Lean byte for byte on specific inputs. The [source proof](../TRUST.md#generated-rust-and-native-registrations)
covers the generated joint step under assumptions about the Rust builder
and hash operations.

## The data

Lean's recursive circuit `F′` checks the preceding fold but leaves the
next application state free. Rust [attaches the application](protogalattice/src/circuit/fprime/assembly.rs)
to constrain that state. Applications can share one trusted circuit
package. Each verifier derives the key from its own assembly and the
agreed seed.

`StepBuilder` adapts [SuperNeo's variables, affine forms and gates](../NOTICE).
Each gate reads only earlier values, so the same rows can compute the
witness and check it. A variable holds only a column number. Mixing
builders can silently constrain the wrong column.

The parameter digest binds cell order and [layout](../SPEC.md#algorithm-5-ivc-verifier).
To match [Lean](../formal/ProtogaLattice/Proofs/Circuits/Assembly/Bridge.lean),
Rust combines terms by column within each row, drops zeros and emits the
rest in column order.

A span that's too narrow can exclude a valid witness. A single lane
admits −1, 0 and 1, so a bit still needs a Boolean constraint.
Lean's [`v1_encodes`](../formal/ProtogaLattice/Claims/FPrime/V1.lean)
requires both `V1LaneFits` and `B.FitsSpans`.

## Folding

Starstream chooses batch sizes at runtime. The validated [step shape](protogalattice/src/ccs/shape.rs)
determines message lengths. The prover, verifier and transcript tag
generator share [one schedule](protogalattice/src/folding/transcript/schedule.rs).
Each phase consumes the previous one, making a skipped phase a type error.

The backend keeps the witness between steps to avoid repeated transfers.
The prover [verifies each fold](protogalattice/src/prover/step.rs) before
updating the witness. Replaying the transcript costs a second pass but
lets both sides use the same code to compute the next public accumulator.

### Reuse within an F′ witness batch

A [recipe](protogalattice/src/circuit/fprime/package/recipe.rs) can only
read columns completed before its batch. At load time, identical encoded
affine forms get the same slot. Wide integer operations share a slot when
the encoded limbs and every division or remainder through that step match.
The slot holds the full integer because later steps can still use its high
limbs.

Each evaluation starts with empty slots. A batch can use up to 65,536 slots
across both kinds of results. The remaining operations evaluate directly.
Trace batches and the cached first step’s dynamic expressions also evaluate
directly. The existing row checks still run on the resulting assignment.

### Usage

In the [three-step counter](protogalattice/examples/full_step.rs), step
two folds the first assignment and step three folds the second. The third
assignment stays pending. [`finish`](protogalattice/src/lifecycle/run.rs)
consumes the run, folds that assignment and publishes the accumulator
witness. The [usage test](protogalattice/tests/usage.rs) shows how the
verifier checks the step count and endpoints without executing the application.

[Compression](protogalattice/src/lifecycle/compressed/prove.rs) proves the
pending assignment alongside the running claims. It borrows the run, so
the prover can continue after proving a prefix. Neither format guarantees
zero knowledge.

## Ordered execution

In [DR-041](../paper/decisions/DR-041-ordered-executions.md), two lanes can
share a circuit key while keeping independent state and memory. Joint
compression alone establishes no relationship between their outputs.
Starstream's ledger authenticates the starts and checks the spending rules.

Routing depends on memory values, so the ordered prover requires public
traces, inputs and memory images. A real zero record can equal padding.
[Stable sorting](protogalattice/src/circuit/memory/joint/public_trace.rs)
keeps Rust and Lean from choosing different valid pairings that would
change the routing bits and commitments.

## CPU and GPU proving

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

The prover reuses [buffers for column weights](protogalattice/src/compress/key.rs)
after sum-check. The [verifier](protogalattice/src/compress/verifier.rs)
recomputes the evaluation from the circuit and transcript challenges,
even when it shares setup with the prover.

Check that the [native Poseidon2 loop](pgl-hash/src/poseidon2/native.rs)
unrolls in release builds. In [an earlier implementation](https://github.com/LFDT-Nightstream/Nightstream/blob/1176b3104c7314fec9dcf7ea6399e9f09c356846b27697fc4a8be32fe34e4b4f/crates/DESIGN-HISTORY.md?plain=1#L3054-L3058),
switching to a signed multiply prevented unrolling and raised the time
per permutation from 1,822 to 2,535 ns. The current Montgomery loop
already uses signed coefficients.

## Dependencies

Keeping the prover and verifier in one crate lets Rust confine
[raw secret access](protogalattice/src/backend/inputs/secret.rs) to the
backend's input module. Moving `Secret` to a shared library would require
exposing that operation across a crate boundary. The [boundary test](protogalattice/tests/ct_boundary.rs)
checks where secret values become public.

The [verifier-only build](../VERIFY.md#rust) relies on feature selection.
Cargo unifies features, so a dependency can bring `prover` into a browser build.

The [ARM64](../arm64/) and [x86-64](../x86/) crates keep assembly outside
the safe Rust workspace. The prover checks for optional instructions at
runtime and falls back to Rust. Verifier-only builds omit both crates.

[Cargo](../Cargo.toml) pins the prover and CUDA engine to the same
[Akita fork](https://github.com/nicarq/akita). The independent verifier
uses [upstream Akita](https://github.com/LayerZero-Labs/akita).
The two revisions use different versions of Jolt. Each side converts
Nightstream field elements into its own Akita field types. A
[compatibility test](protogalattice/src/compress/akita/prover.rs)
compares their serialized base and extension field elements.

### Threads

A waiting Rayon worker can pick up a task that needs a lock it already
holds. When proving from Rayon, a plain thread handles lazy key
initialization and the GPU lock. Akita uses a separate pool so proofs
can finish even when started on the [only global worker](pgl-starstream/tests/only_global_worker.rs).
Each Akita worker gets a 64 MiB stack for the NTT loops under fat LTO.

### The Starstream front end without the old Nightstream crates

The [frontend](../frontend/) builds circuits [ported from SuperNeo](../NOTICE).
Its separate workspace keeps Wasmtime outside the core [dependency policy](../deny.toml).
The adapter uses `pgl-application` without linking the execution engine.

The [WASM frontend](../frontend/pgl-wasm/src/nebula.rs) can reuse the
[last step’s witness allocation](../frontend/pgl-application/src/nebula/live.rs)
on the next run. [Starstream’s caller](https://github.com/LFDT-Nightstream/Starstream/blob/abb5f58f2f8c9f9c4ca9a181c56c8908b28f137a/starstream-proving-runtime/src/prover/prove.rs#L119-L144)
clears the batch and witness buffers after each instance. The 128 MiB
cap applies only to their combined capacity between captures.

## Open questions and risks

### Constant time after compilation (open question 8)

Inspect release assembly with the deployment compiler and profile.
On AArch64 the [timing test](protogalattice/src/tests/ct_timing.rs) found a
[difference](https://github.com/LFDT-Nightstream/Nightstream/blob/1176b3104c7314fec9dcf7ea6399e9f09c356846b27697fc4a8be32fe34e4b4f/crates/DESIGN-HISTORY.md?plain=1#L3164-L3167) in `Secret::<Scaled>::add` even with
data-independent timing enabled. A full run on a quiet machine remains
outstanding. See the [timing assumptions](../TRUST.md#6-rust).

On x86-64 the kernels assume operand-independent timing for `mul` and `adc`.
Branch inspection cannot establish this. The prover neither enables nor
checks [Intel's DOITM](https://www.intel.com/content/www/us/en/developer/articles/technical/software-security-guidance/best-practices/data-operand-independent-timing-isa-guidance.html).

### Open decisions

- Which proof formats will the ledger retain, and how will it authenticate
  verifier keys and distribute seeds?
- Should CI check the browser's resolved features for `prover`?
- Would identifying the first unsatisfied row disclose too much?
- When does reusing a long affine expression justify an extra column?
