# Checking a joint memory registration locally

Run these commands at the repository root with the pinned Rust and Lean
toolchains and the existing vector packages. The Lean workflow checks the source
proof and runs `scripts/joint_checks.lean`. The Python comparisons run locally.
Downstream Rust builds use the checked-in module directly. Regenerate it with
`python3 tools/joint/generate.py`.

```sh
scratch=$(mktemp -d)
python3 tools/joint/generate.py --check
(cd formal && lake build --wfail scripts.Create.JointOrderedEquivalence scripts.Create.JointAssignment scripts.Create.DirectProof scripts.Create.FoldedProof)
(cd formal && lake env lean -DwarningAsError=true --run scripts/joint_checks.lean)
python3 -B tools/joint/ordered.py
python3 -B tools/joint/compare.py "$scratch/circuits"
python3 -B tools/joint/verify.py "$scratch/public" --capture "$scratch/circuits/lean"
```

Use a fresh directory for each run. Allow several GiB for public circuit data
and room for the release builds. The probes copy tracked Rust sources and local
changes into temporary directories. They append test functions there, including
a column comparison restricted to public fixture data. The host checkout and
the packaged API stay unchanged. Run the probes only on public fixtures.
Each copy uses its own Cargo target directory to keep the test executables
isolated. Only the scratch directory remains after the run.

## Checking the proofs against the source

[JointRust](../../formal/scripts/Create/JointRust.lean) imports the checked-in
Rust module through [a restricted grammar](../../formal/scripts/Create/JointRustSyntax.lean).
Lake tracks the exact bytes of `generated.rs` as an input to `JointRustSyntax`.
When those bytes change, the proof build above rechecks the formatted file.
The generator can still run when the Rust file is missing. The local
[controls](../../formal/scripts/joint_checks.lean) read the file again and
compare its bytes to the input of the proof. They distinguish edits to the
loop bounds, bit inputs, clock, switch, digest domain and history order.
They also reject altered routing and cyclic, duplicate or misplaced definitions.

[JointOrderedEquivalence](../../formal/scripts/Create/JointOrderedEquivalence.lean)
relates sparse rows to ordered block admission. The comparison checks the
layout on both passes. Its second pass checks the [Starstream application
translation](../../formal/scripts/Create/StarstreamSource.lean) and physical
cells for all three lanes. The [cross-project checks](../starstream-bridge/README.md)
connect a live create to Starstream’s Lean specification and reconstruct
the saved ordered registrations for the direct and folded file verifiers.
Other callbacks must supply their own correctness and completeness proofs.
See [the trust boundary](../../TRUST.md#generated-rust-and-native-registrations)
before applying the theorem to a new callback.

## Checking the ordered execution circuit

Run `python3 -B tools/joint/ordered.py` from the repository root.
The script checks the [DR-041](../../paper/decisions/DR-041-ordered-executions.md)
circuit without a Starstream checkout. Lean checks the generated
source against [the ordered registration](../../formal/scripts/Create/JointOrdered.lean)
and rejects changes to the link inputs, count and selection rules.
[The equivalence proof](../../formal/scripts/Create/JointOrderedEquivalence.lean#L56)
preserves both roots and the port list in both directions under the
[ordered layout and callback assumptions](../../TRUST.md#ordered-executions-dr-041).
The checks run the layout predicate on the empty callback and on the
one-word fixture and reject an auxiliary definition inside the index bits.

The script then builds a Rust test in a temporary directory. It compares all
four sparse matrices and the column defined by each row with Lean. It checks
every assignment column at local steps 1, 2, and 64, including zero padding.
The fixture has one RAM word, one padded slot, and an application that adds
a private input to its state. The probe covers the step circuit only.

## Comparing the three create lanes

`compare.py` loads the native Small create and checks the coordinator,
UTXO and interleaving registrations against the Lean DR-041 emitter.
It compares both links, matrix entries, spans and row counts. Rust checks
the input count, column definitions, assignments and zero padding. Lean
checks the layout and sparse equations and rejects an altered output.
A downstream Rust test also exercises the public callback API.

For the 64-step counter, run the following from the repository root.
The first Lean checker executes the ordered physical registration.
The second checks the links and the logical committed memory rows.
Both run on two ROM sizes.

```sh
cargo test --locked --release -p protogalattice --lib tests::lane_ivc::ivc_joint_memory::public_counter_witnesses -- --ignored --exact --nocapture > "$scratch/counter"
(cd formal && lake exe pgl-joint-counter < "$scratch/counter")
(cd formal && lake env lean --run scripts/check_joint_witness.lean < "$scratch/counter")
```

## Checking submitted files

The [DR-041 vector check](../../vectors/README.md#dr-041-ordered-create-proofs)
compares complete proof bytes for one and three creates. The command above
runs the Lean file verifiers on those same native proofs.

With `--capture`, `verify.py` registers the ordered circuits from the public
native capture. It takes the parameters and ordered endpoints from the
[reference vectors](../../vectors/starstream/ordered_create). Both verifiers
recompute parameter digests at the shared batch width. The direct verifier
checks the two fresh batches, the main equation and the full W23 opening.
It also checks malformed files, changed statements and altered opening
inputs. The folded verifier checks the three-create proof with two folds
per lane. The script also checks the 64-step reference.

Retain the registration directory separately from the submitted proof.
To verify other files against these trusted inputs, run the following from
the repository root.

```sh
(cd formal && lake exe pgl-check-direct-terminal "$scratch/public" "$scratch/public/registration.json" /path/to/direct.bin)
(cd formal && lake exe pgl-verify-create-file "$scratch/public" /path/to/joint.bin)
```

An optional final `request.json` argument to `pgl-check-direct-terminal`
exports the opening inputs after acceptance. See [TRUST.md](../../TRUST.md#submitted-proofs)
for the theorem hypotheses and the caller's obligations.

## Three linked Coin spends

Run the [live DR-041 workload](../../crates/pgl-starstream/live/README.md#prove-three-spends-of-change)
to prove and verify each spend against the previous change.
