# Starstream application and registration proofs

The two local checks answer different questions. One connects the current joint prover to Starstream’s own Lean specification. The other reconstructs the registered circuits for the saved create transactions and verifies the proof bytes. They share the same checked application translation. Neither adds a default build target or a CI job.

## Reproduce

From the Nightstream root, use the pinned Rust and Lean toolchains, Python 3.10 or later, and a prepared `formal/.lake` with the Mathlib cache. Give each command a fresh directory with several GiB free. The live check also needs the usual Starstream build dependencies and a clone containing [Starstream #446 at fc127d2c](https://github.com/LFDT-Nightstream/Starstream/tree/fc127d2c86c5d8f4ce7b08ccae083254a4d2e8a3).

```sh
(cd formal && lake build --wfail scripts.Create.RegisteredReplay)
tools/starstream-bridge/check.sh ../Starstream /tmp/bridge-live
python3 -B tools/starstream-bridge/replay.py /tmp/bridge-files
```

[check.sh](check.sh) unpacks the pinned revision in scratch space and redirects its Nightstream dependency to this checkout. It shares Nightstream’s Lean packages, regenerates Starstream’s own single-step circuit, builds both upstream Lean projects, then checks the bridge with warnings as errors. The upstream refinement project uses its normal warning policy. The supplied Starstream checkout stays untouched. The output includes the public test program’s **full witness**. Keep it local.

[replay.py](replay.py) checks both proofs by default. Use `--mode direct` or `--mode history` to select one. [build.sh](build.sh) adds the replay executable to a scratch copy of the Lake configuration. The smaller [kernel controls](ReplayFiles.lean) check sparse row order, canonical coefficients, span widths and missing bit constraints.

## Application equivalence

[StarstreamSource.namedStep](../../formal/scripts/Create/StarstreamSource.lean) evaluates each original R1CS product on its named input, output, private and shared operation columns. It quantifies over the source private words. It does not expose memory timestamps or switches. The shape and column ranges come from the trusted template. The existing [application reader](../../formal/scripts/Create/JointRows.lean) checks dimensions, ranges and canonical sparse forms.

* [Starstream.implements and complete_app](../../formal/scripts/Create/Starstream.lean) prove projection and reconstruction of the witnesses. The plan accounts for affine and product rows, repeated Boolean tests and four-row seventh powers. Reconstruction fills the eliminated square, fourth and sixth powers. The number of retained inputs in the boundary header stays distinct from the logical witness width.
* [named_iff and compiled_iff](../../formal/scripts/Create/StarstreamSource.lean) require successful checked translation. Each referenced column must land in its assigned range, with an inverse for private words. [The equation check](../../formal/scripts/Create/SourceEquations.lean) accounts for every source and logical equation. Given successful registration, fitting layout and accepted physical cells, the registered ROM is derived and both directions hold for the generated Rust denotation and the finite cell block. Both preserve the input and output links and the ordered list of ports.
* [Physical.accepted](../../formal/scripts/Create/JointCells.lean) gives ordered, bounded matrices, row and digit budgets, matching span counts and a Booleanity proof for every one-digit span. [finite_iff_executes](../../formal/scripts/Create/JointFinite.lean) restricts a solution to the actual witness width and checks all reads fit. [certified_iff](../../formal/scripts/Create/StarstreamSource.lean) obtains the same correspondence from a successful native certificate with the layout and cell checks.

## Current joint prover

The live check captures one `authorized_amount.create()` in a batch of 16 and again as two batches of eight. It compares the carried state, program images, slot records, assignments and transaction data. For the batch of 16, it compares each WASM lane’s input and output columns with the captured initial and terminal states. It also checks that each lane’s final event commitment matches the interleaving root for that coroutine.

[The template check](template.py) validates padding and timestamps, then compares all three lanes and both sets of circuit rows with the [ordered create fixture](../../vectors/starstream/ordered_create). The [Rust probe](../joint/registration.rs) and [Lean driver](../../formal/scripts/joint_registration.lean) compare the ordered links, four matrices, spans, definitions, assignments and padding for those same inputs. Lean decodes the native registration and evaluates the assignment again.

| Captured lane | Source rows | Ordered rows | Spans |
| --- | ---: | ---: | ---: |
| Coordinator | 2,260,156 | 2,935,369 | 2,388,840 |
| UTXO | 2,260,156 | 2,935,369 | 2,388,840 |
| Interleaving | 115,509 | 1,157,404 | 1,124,272 |

[Certificate](Certificate.lean) and [Batch.sat](Batch.lean) recover every one of Starstream’s 6,805 constraints on each step. The first 15 steps each omit 351 range equations. Their 338 private bits come from the next step’s input decompositions. The proof checks that retained rows do not read those replaced bits and uses the carried values for the 13 recompositions. The final step retains every range equation. The mapped prefix consists of 103,615 source equations, 555 links and 75 pins. The full translation checks all 115,509 application equations.

## Memory-event binding

[traceOfAuthenticatedAssignment](CertifiedTrace.lean) covers every satisfying assignment of the checked Small create registration whose public links pass [checkBoundary](Boundaries.lean) with the submitted opening. [certifiedCreateTrace](CertifiedTrace.lean) applies it to a successful native certificate. Both use the same program, ROM, column map and assignment from the physical cells through the restored Starstream rows.

| Obligation | Before this change | Now |
| --- | --- | --- |
| Registration and assignment | Successful `Native.certify` | Ordered registration, checked routing, column zero equal to one and satisfaction |
| Application | `validateTemplate` | Same check of all equations, endpoints, shared port columns and the slot plan |
| Initial memory and carried input | Caller supplies `startsAt` and input equality | Derived from the registered ROM and the checked one-batch link |
| Terminal state | Caller proves equality to the 37 captured output words | Check the submitted opening against the public link, terminal conditions and transaction digest |
| Trace result | Accepted trace with matching owned events, or an I/O hash break | Also returns `RootsMatch` on success and identifies boundary collisions separately |

### How the public link authenticates the trace

[checkBoundary](Boundaries.lean) takes the two public four-word links, the terminal RAM commitment and the terminal carried words. The ordered registration fixes the dimensions and ROM. The checker compares the ROM with [createPlan](Preload.lean), starts with zero RAM and `initialCarried`, and recomputes [Ordered.link](../../formal/ProtogaLattice/Implementation/Nebula/Circuit/JointOrdered.lean) from zero for **one batch of 16 steps**. Both [openings](../../formal/ProtogaLattice/Implementation/Nebula/Circuit/JointCommitted.lean) include the registration header, RAM commitment and all carried words. [linkDigest_eq](Boundaries.lean) proves the executable calculation equals that link.

[registeredStep](Registered.lean) recovers the link equations and memory execution from the same satisfying assignment. [authenticatedBoundaries](Boundaries.lean) compares the decoded link to the checked one. The six-bit offset is below 64, so the encoded count fixes the offset to zero. The first transition must therefore open the initial root. Matching the two outer openings fixes both carried states and RAM commitments. The initial RAM words are below 2³² on both sides, so equal field words give equal memory values.

If a comparison fails despite equal hashes, `BoundaryBreak` records a collision for the two link messages, either pair of outer openings or the two initial RAM images. The theorem requires no global hash injectivity. [ExecutedRam](CertifiedTrace.lean) shows that running the decoded accesses from the pinned initial machine produces a final RAM image with the submitted commitment. The caller supplies no final RAM image.

[finished_iff](Boundaries.lean) identifies the [transaction end checks](https://github.com/LFDT-Nightstream/Starstream/blob/fc127d2c86c5d8f4ce7b08ccae083254a4d2e8a3/starstream-interleaving-prover/src/terminal.rs#L15-L47) on the exported columns. The phase is finished, the current coroutine is the transaction context, the call stack pointer is one and the instance stack is empty. The trace argument uses only the four I/O words of the authenticated output.

[CreateTrace](CertifiedTrace.lean) identifies the first and last carried states of the restored rows. On success [Starstream's trace refinement](https://github.com/LFDT-Nightstream/Starstream/blob/fc127d2c86c5d8f4ce7b08ccae083254a4d2e8a3/starstream-interleaving-prover/refinement/TraceRefinement.lean#L90-L134) gives an accepted trace with matching owned events. [RootsMatch](https://github.com/LFDT-Nightstream/Starstream/blob/fc127d2c86c5d8f4ce7b08ccae083254a4d2e8a3/starstream-interleaving-prover/refinement/TraceRefinement/Bridge/TraceCommitments.lean#L41-L51) equates each supplied root to the corresponding interleaving event fold. The [I/O hash break](https://github.com/LFDT-Nightstream/Starstream/blob/fc127d2c86c5d8f4ce7b08ccae083254a4d2e8a3/starstream-interleaving-prover/refinement/TraceRefinement/Bridge/IoCommitment.lean#L279-L289) alternative includes a compression collision or a zero-IV preimage among the evaluated calls.

[BoundaryControls](BoundaryControls.lean) reads the public links from the Rust registration and computes the terminal RAM commitment by replaying captured accesses. It checks the original opening, changes each terminal condition and I/O word with a recomputed link, and checks changes to the prior, batch count, ROM, initial RAM and carried input. Changing the terminal RAM commitment or another carried word fails against the original link. Changing that carried word passes the boundary check with a fresh link. This control tests the opening in isolation and makes no claim that the altered state satisfies the circuit.

### Which WASM events belong to the trace

[createWithWasm](WasmAgreement.lean) requires the three Small registrations, checked routing, column zero equal to one and satisfying assignments. The interleaving lane must pass [validateTemplate](RegisteredBinding.lean) and [checkBoundary](Boundaries.lean). [certifiedCreateWithWasm](WasmAgreement.lean) specializes it to three native certificates. The first guest proof in [commit `70d3bea0`](https://github.com/LFDT-Nightstream/Nightstream/blob/70d3bea0761d318e6d1ddc8f7b0c2561b5559e67d0ad7431da42ca9e04c9c918/tools/starstream-bridge/WasmAgreement.lean#L44-L48) required callers to supply a successful `checkGuest` result for each lane.

| Obligation | First guest proof (`70d3bea0`) | Current proof |
| --- | --- | --- |
| Registration and boot | Source placement, ROM, RAM, carried state, zero prior and offset | Same checks on each assignment |
| Host transitions | Supply successful replay of 512 rows | Check the template and state mapping once, then derive replay from the source equations |
| Terminal digest | Compare the witness output with the supplied root | Authenticate the approved endpoint opening against the guest's first public link |
| Framing | Require the decoded guest stream to re-encode exactly | Derive the block equality from the two authenticated folds, or report a hash break |

**From the template to the host rows.** [execution](WasmExecution.lean) recovers every source product, the named step, memory execution and ordered link for the same restored assignment. [checkTemplate](WasmTemplate.lean) matches 76,553 indexed products in each 2,260,156-row source template. It normalizes the expected linear forms, including repeated terms. [found_sound](WasmTemplate.lean) transfers satisfaction from each matched product. [checkPins](WasmTemplate.lean) checks both 47-word column maps. Neither static check takes witness values.

| Matched products per lane | Count |
| --- | ---: |
| Flag and selector rules across 512 steps | 7,680 |
| Four chain limbs per step | 14,336 |
| Eight block words per step | 4,096 |
| 64 shared Poseidon2 gadgets | 45,824 |
| Nine continuity equations across each of 511 boundaries | 4,599 |
| Input and output pins | 18 |

[project](WasmProjection.lean) reads the [Small layout](../../frontend/pgl-wasm/src/nebula.rs#L544-L586) starting at column 467038 with stride 3646. Each group of eight rows shares a [728-column compression gadget](../../frontend/pgl-wasm/src/nebula/shared_host.rs#L15-L38). The final step has extra bit constraints. The checker accounts for them separately. A change in row order or layout may require updating the static indices.

**From the rows to a fold.** [stepValues](WasmGates.lean) derives the [host flags and chain update](../../frontend/pgl-wasm/src/ccs/host_event_chain.rs#L677-L810). The Boolean selectors constrain entry and exit. For an absorption, the equations select the previous digest and eight block words and [compression_sound](EventCompression.lean) determines the shared result. [replayRows](WasmReplay.lean) proves the executable row checks and all links between steps, from the input pins through the output pins. An opaque entry saves the outer chain. The inner absorptions evolve a separate chain. Exit restores the outer chain even when that row absorbs no block.

**From the public link to the root.** [initial_data.py](initial_data.py) takes each guest's start from the approved capture and its output and first link from the [ordered history](../../vectors/starstream/ordered_create/history.json.xz). The kernel checks [fixedEnds](WasmAgreement.lean) for both roles, including the zero start, [terminal conditions](../../frontend/pgl-wasm/src/ir.rs#L322-L332), trap flag and [digest fields](../../frontend/pgl-wasm/src/ivc_state.rs#L32-L162). [checkOpening](WasmOpening.lean) recomputes the one-batch link with the registered ROM, initial image, fixed states and a terminal RAM commitment. [authenticatedEnds](WasmEndpoints.lean) transfers the checks to the actual output or identifies a collision in the link or terminal opening.

**From the fold to events.** [rawFold](WasmEvents.lean) identifies the guest root before decoding. Given the interleaving root equalities, [agreement](WasmAgreement.lean) applies Starstream’s [foldBlocks_eq_or_break](https://github.com/LFDT-Nightstream/Starstream/blob/fc127d2c86c5d8f4ce7b08ccae083254a4d2e8a3/starstream-interleaving-prover/refinement/TraceRefinement/Bridge/IoCommitment.lean#L52-L57) directly to those raw blocks and the canonical interleaving blocks. Equal blocks give the exact decoded events and canonical framing. Together with the authenticated link and row checks, these establish `checkGuest`. The remaining alternative is a compression collision or a zero-IV preimage among the compared calls. The original boundary and I/O hash-break alternatives remain explicit.

The live check runs [WasmFiles](WasmFiles.lean) with a scratch Lake configuration and passes local endpoint and projection files to [WasmControls](WasmControls.lean). The files support the example. The proof uses the assignment directly. The coordinator emits four events in seven blocks and the UTXO emits five in eight blocks. Three inner absorptions stay out of the UTXO's outer stream. Controls alter individual source products, state mapping, terminal RAM commitment, roles, links, roots, terminal conditions, host rows and framing.

The approved templates, column meanings, program images, starts and public statement remain trusted. The proof covers the registered circuits. It leaves WebAssembly instruction semantics, the compiler and host ABI open. Proof-file verification does not recover witnesses.

### Event compression and transaction commitment

[EventCompression](EventCompression.lean) uses Nightstream’s [Poseidon2 round definitions](../../formal/ProtogaLattice/Implementation/Transcript/Hash/Poseidon2Rounds.lean) and [circuit lemmas](../../formal/ProtogaLattice/Implementation/Circuits/Gadgets/Poseidon2.lean). The four prior digest words precede the eight block words. The [Starstream gadget](../../frontend/pgl-application/src/poseidon2.rs) uses four product rows per seventh power and stores the state after each full round and each pair of partial rounds. `permutation_sound` proves that these rows compute the initial linear layer and all 30 rounds. `compression_sound` then adds the four prior words to the first four permutation outputs as in [commit_block](../../frontend/pgl-application/src/event_commitment.rs#L40-L49).

[event_params.py](event_params.py) reads the width-12 [Rust parameters](../../frontend/pgl-application/src/ccs/crypto/poseidon2_constants.rs#L37). A separate executable check compares the round constants with Lean’s Grain generator. The kernel checks [slot_checked](Compression.lean) against all three 716-row slices of the normalized single-step export. The 2,148 rows are already in the prefix count below. [Batch.sat](Batch.lean) supplies each restored step’s equations, so the result covers all 48 slots without reading captured values. A change to the exported slot layout requires rechecking the slice positions and column map.

[createCommitment](Commitment.lean) reduces Starstream’s own `transactionCommitment` on the [captured fixture](initial_data.py). The kernel checks all four words after the 11 ordered blocks starting at the zero digest. [createIO](Preload.lean) links that digest to the carried output. This proves a concrete equality for this create. The caller still chooses the approved statement and roots and authenticates the public link against the verified statement. The proof establishes the behavior of the exported equations and the Lean fold. It does not verify compiled Rust or rule out the I/O hash break.

### What the validator checks

[R1csApplication::rows](../../frontend/pgl-application/src/nebula/r1cs.rs#L505-L533) appends [CatalogBinding::rows](../../frontend/pgl-application/src/nebula/catalog.rs#L375-L443) after the carry links and pins. [extract.py](extract.py) finds the one pin in the export. [NativeCheck](NativeCheck.lean) matches the prefix against the original products. [TypedCheck](TypedCheck.lean) uses its computed length and constructs the remaining products from the 16-step catalog, Small regions and exported slots. It clears assignment and operation values before parsing. The static validator takes a typed program plan, column map, slot ranks and equation indices. It never reads a transaction witness. The separate boundary controls use the original capture after static validation.

| Checked group | How Lean obtains the rows | Rows |
| --- | --- | ---: |
| [Prefix](Mapped.lean) | Restored step templates with the specified omissions, links and pins | 104,245 |
| [Activation](Headers.lean) | One Boolean test per distinct gate column | 768 |
| [Flags](Headers.lean) | Padding, write and RAM flags for each of 896 slots | 2,688 |
| [Address and value](Payload.lean) | Each part, high address bits, read or written value and any required prior word for 2,176 ports | 7,376 |
| [Ordering](Inversions.lean) | Exclude active inversions of dependent ports | 432 |
| **Total** | **104,245 prefix and 11,264 binding equations** | **115,509** |

[verifyEquations_iff](BindingEquations.lean) checks a candidate index for every expected product, equal lengths and coverage of all logical equations. The lookup table only proposes indices. The checker handles repeated rows and swapped factors. It sorts and combines coefficients and substitutes the pinned one at source column 100426. [prefix_one](RegisteredBinding.lean) derives that value. Source column zero is the first padding flag. The separate physical registration has its own constant at column zero.

[bound_of_satisfaction](RegisteredBinding.lean) takes a successful static check, ordered registration, routing check and **any** satisfying assignment with physical column zero equal to one. [ports_encoded](PortEncoding.lean) connects all 80 shared words of each 112-column slot to the decoded ports of that assignment. [binding_iff](Binding.lean) applies to that same column map and proves the following facts.

* [plan_ok](BindingPlan.lean) proves that the slot ranks form a permutation of the catalog. This translation supports `.when` activations, aligned regions inside the 13-bit address space and part widths that leave high bits for the region. Activation rows force each gate to zero or one. The total rank count is below the field modulus, so every selected count and inversion sum is below it too.
* [slot_iff](BindingPlan.lean) equates the active count to zero for padding and one for an access. The active port fixes the write and namespace flags. [payload_iff](Payload.lean) recovers each part from its bit slice, the region base from the high bits, and the required values from the 32-bit words. All decoded chunks fit below the field modulus. Writes without a declared prior leave the old word to memory execution.
* [inversions_iff](Inversions.lean) rules out earlier active ports of greater rank in the same memory when either operation writes. [aligned_events](BindingPlan.lean) derives address ranges and pairs the ordered logical events with the non-padding accesses. [traceOfSatisfyingAssignment](CertifiedTrace.lean) uses the decoded ports and initial image for that same assignment. [certifiedTraceFromImages](CertifiedTrace.lean) recovers the earlier result for callers that supply the full captured endpoints. [createTraceAccepted](Bridge.lean) applies [Batch.validRun](Batch.lean) with the [Small region and preload proofs](Preload.lean).

### Completeness and scope

[template_iff](RegisteredBinding.lean) proves both directions between the typed application equations and the prefix plus binding semantics for an encoding of the ports. [honest_extension](HonestBinding.lean) separately constructs such port words for the binding rows. It preserves all logical events and every column outside the shared words. It requires a supported plan, Boolean gates, in-range active addresses, 32-bit values and explicit prior words, and a successful check that the catalog columns lie outside the shared words. For a write without an explicit prior it takes a 32-bit word supplied by the memory execution.

For completeness the planner must ensure at most one active port per slot and preserve the rank order of dependent active operations on the intended inputs. Starstream [infers sharing from selector support and complementary gates](https://github.com/LFDT-Nightstream/Starstream/blob/fc127d2c86c5d8f4ce7b08ccae083254a4d2e8a3/starstream-interleaving-prover/src/memory.rs#L72-L198). This proof does not establish that the planner always succeeds or that arbitrary supplied old words give a valid machine execution. Soundness derives both ordering properties directly from the rows.

[BindingControls](BindingControls.lean) exercises gate sums, sharing, padding, flags, region packing, read and write values, prior words, ordering and certificate coverage. [TypedCheck](TypedCheck.lean) checks changed constants at each binding position, rejects altered indices and column maps, and reparses the reversed binding suffix. [Replay](Replay.lean) independently checks 154 active accesses and runs Starstream’s verifier on 14 events. [controls.py](controls.py) checks the theorem axiom reports and rejects changes to an input pin, a restored bit, a compression slot and a timestamp. [CommitmentControls](CommitmentControls.lean) proves two digest inequalities in the kernel. One changes the digest and carried output together. The other swaps the UTXO and coordinator roots while keeping the original digest. These runs check the export and the example. Lean proves the general implications conditional on successful checks.

### Choosing how to match rows

Both prototypes generated constraints in Lean from the same catalog, regions and plan. The positional version reproduced Rust’s nested loop, including each inversion immediately after its port. The selected version groups the inversion proof separately and checks an index per product. Both use the same trusted inputs. The locator can fail to find a certificate, but [verifyEquations_iff](BindingEquations.lean) requires a match for every row and full coverage even if the locator is wrong. Only the indexed version accepted a fresh parse after reversing all binding rows.

The following measurements used Lean 4.36.0 on an Apple M5 Ultra with 96 GiB, Nightstream `527078ad` plus the bridge changes and Starstream `fc127d2c`. Five pairs of fresh processes alternated which prototype went first. Each cell gives the median and range. Other builds ran concurrently.

| Full export, 115,509 products | Positional | Indexed |
| --- | ---: | ---: |
| Generate and validate after parsing | 4.70 s (4.23 to 5.22) | 5.44 s (5.18 to 6.32) |
| Process wall time including imports and parsing | 21.07 s (16.90 to 24.33) | 18.91 s (17.02 to 20.50) |
| Peak process RSS | 3,449 MiB (3,449 to 3,451) | 3,455 MiB (3,453 to 3,456) |

The indexed path spent a median 2.82 s constructing the certificate and 2.51 s checking it, including regenerating the binding equations. [TypedCheck](TypedCheck.lean) prints these two times before running its controls. The process times overlap. We chose the indexed path for reorder tolerance and simpler maintenance when Rust changes emission order. These are local Lean costs. The experiment did not time the Rust prover or verifier.

A smaller trial isolated the matching lemma on all 768 exported activation products. Positional matching proves permutation by equality. Indexed matching also proves that sorting the indices gives the full range and that indexing by this permutation preserves the list up to permutation. Each prototype rejected a missing row and a changed product. Each process checked predecoded rows 50 times, alternating traversal direction.

| Activation trial | Positional | Indexed |
| --- | ---: | ---: |
| Elaboration of the prototype module, Lean `--profile` | 3.62 ms (3.31 to 3.80) | 4.25 ms (3.83 to 4.78) |
| Kernel replay of its declarations, excluding imports | 0.31 ms (0.29 to 0.37) | 1.53 ms (1.25 to 1.76) |
| Time per validation | 0.342 ms (0.325 to 0.412) | 0.533 ms (0.481 to 0.589) |
| Peak validation process RSS | 639 MiB (639 to 640) | 639 MiB (639 to 640) |

The small trial measures the matching proof in isolation. In a separate single pass over the ten new proof modules and `CertifiedTrace`, Lean reported 330 ms in its elaboration category. Compiling those modules sequentially took 44.8 s including imports, tactics and serialization, with peak RSS of 3,202 MiB. Replaying the declarations in the kernel took 2.47 s in total, excluding imports. The live run evaluates the validator on the export separately.

## Submitted files

[RegisteredReplay](../../formal/scripts/Create/RegisteredReplay.lean) reads the ordered create fixture in coordinator, UTXO and interleaving order, checks the SHA-256 digest of `authorized-amount.wasm`, executes the memory operations and computes the committed endpoints. It builds the lanes from source rows, geometry and ROM independently of the proof. Its `direct_applications` and `history_applications` theorems combine successful reconstruction and verifier acceptance to give application correspondence for every lane.

* [verify_registered_iff](../../formal/scripts/Create/DirectRegistration.lean) covers arbitrary bytes for the checked three-lane W23 dimensions. It derives parameter words, supported packing, selectors and header wiring from physical cells. The direct verifier checks the algebra and W23 opening. The saved one-create proof is 76,624 bytes.
* [verify_registered_runs_iff and verify_history_runs_iff](../../formal/scripts/Create/FoldedRegistration.lean) derive the folded verifier inputs and identify the decoded runs. The three-create specialization derives a shared column exponent of 22. Each lane starts at zero and advances with the initial root, step count and terminal root of each execution. The saved proof is 195,695 bytes.

The [Rust release test](../../crates/pgl-starstream/tests/unit/create_history.rs) regenerates both proofs using the fixture’s coroutine IDs and checks rejection of reordered claims.

```sh
cargo test --locked --release -p pgl-starstream --lib ordered_create_matches_lean_direct_and_folded_proofs -- --ignored
```

The trusted inputs include the approved program images, template provenance and choice of public statement. The compiler, capture and serialization, guest WASM semantics, host ABI and ledger admission remain outside the proof. Verifier correspondence does not extract a witness from proof bytes. See [TRUST.md](../../TRUST.md#generated-rust-and-native-registrations) for the security assumptions and [the ordered comparison](../joint/README.md) for the three saved registrations.
