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

[certifiedBatch and certifiedAccesses](Registered.lean) start from a successful native certificate. The first requires the checked equation and endpoint map. The second requires the ROM and RAM address widths and all initial ROM and RAM contents to match the memory plan. They derive single-step satisfaction and execution of the decoded accesses. [certifiedCreateTrace](CertifiedTrace.lean) applies [Starstream’s verifiedTraceAccepted](https://github.com/LFDT-Nightstream/Starstream/blob/fc127d2c86c5d8f4ce7b08ccae083254a4d2e8a3/starstream-interleaving-prover/refinement/TraceRefinement.lean#L116-L134) for this create. Its other premises are the carried endpoints, transaction commitment equality, compression correctness, slot order, address ranges and event-to-access binding. The conclusion is an I/O hash collision witness or an accepted trace with matching per-coroutine events.

[Replay](Replay.lean) separately evaluates the constraints, checks 154 active accesses in 896 slots and runs Starstream’s own trace verifier on 14 events. [TypedCheck](TypedCheck.lean) and [controls.py](controls.py) change an output mapping, equation index, input pin, restored bit and timestamp and require rejection. These are executable fixture checks. They do not turn the capture, export or every premise of the trace theorem into a kernel proof.

## Submitted files

[RegisteredReplay](../../formal/scripts/Create/RegisteredReplay.lean) reads the ordered create fixture in coordinator, UTXO and interleaving order, checks the SHA-256 digest of `authorized-amount.wasm`, executes the memory operations and computes the committed endpoints. It builds the lanes from source rows, geometry and ROM independently of the proof. Its `direct_applications` and `history_applications` theorems combine successful reconstruction and verifier acceptance to give application correspondence for every lane.

* [verify_registered_iff](../../formal/scripts/Create/DirectRegistration.lean) covers arbitrary bytes for the checked three-lane W23 dimensions. It derives parameter words, supported packing, selectors and header wiring from physical cells. The direct verifier checks the algebra and W23 opening. The saved one-create proof is 76,624 bytes.
* [verify_registered_runs_iff and verify_history_runs_iff](../../formal/scripts/Create/FoldedRegistration.lean) derive the folded verifier inputs and identify the decoded runs. The three-create specialization derives a shared column exponent of 22. Each lane starts at zero and advances with the initial root, step count and terminal root of each execution. The saved proof is 195,695 bytes.

The [Rust release test](../../crates/pgl-starstream/tests/unit/create_history.rs) regenerates both proofs using the fixture’s coroutine IDs and checks rejection of reordered claims.

```sh
cargo test --locked --release -p pgl-starstream --lib ordered_create_matches_lean_direct_and_folded_proofs -- --ignored
```

The trusted inputs include the approved program images, template provenance and choice of public statement. The compiler, capture and serialization, guest WASM semantics, host ABI and ledger admission remain outside the proof. Verifier correspondence does not extract a witness from proof bytes. See [TRUST.md](../../TRUST.md#generated-rust-and-native-registrations) for the security assumptions and [the ordered comparison](../joint/README.md) for the three saved registrations.
