# Checking a joint memory registration locally

Run these commands at the repository root with the pinned Rust and Lean
toolchains and the existing vector packages. The Lean workflow checks the source
proof and runs `scripts/joint_checks.lean`. The Python comparisons run locally.
Downstream Rust builds use the checked-in module directly. Regenerate it with
`python3 tools/joint/generate.py`.

```sh
scratch=$(mktemp -d)
git worktree add --detach "$scratch/base" 08a86722845424596e0d81dc31f2e00c6eeae4ecc9eafb33837311592c61830d
python3 tools/joint/generate.py --check
(cd formal && lake build --wfail scripts.Create.JointOrderedEquivalence scripts.Create.JointAssignment scripts.Create.DirectProof scripts.Create.FoldedProof)
(cd formal && lake env lean -DwarningAsError=true --run scripts/joint_checks.lean)
python3 -B tools/joint/compare.py "$scratch/base" "$scratch/circuits"
python3 -B tools/joint/mixed.py "$scratch/base" "$scratch/mixed"
python3 -B tools/joint/verify.py "$scratch/public" --capture "$scratch/circuits/lean"
git worktree remove "$scratch/base"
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

[JointEquivalence](../../formal/scripts/Create/JointEquivalence.lean) relates
sparse rows to logical admission and execution. Its layout checks run on
every registration in both passes of the comparison. The application
correctness and completeness hypotheses are separate proof obligations.
See [the trust boundary](../../TRUST.md#generated-rust-and-native-registrations)
before applying the theorem to a new callback.

## Checking the ordered execution circuit

Run `python3 -B tools/joint/ordered.py` from the repository root.
The script checks the [DR-041](../../paper/decisions/DR-041-ordered-executions.md)
circuit without a Starstream checkout. Lean checks the generated
source against [the ordered registration](../../formal/scripts/Create/JointOrdered.lean)
and rejects changes to the link inputs, count and selection rules.
[The equivalence proof](../../formal/scripts/Create/JointOrderedEquivalence.lean#L54)
preserves both roots and the port list in both directions under the
[ordered layout and callback assumptions](../../TRUST.md#ordered-executions-dr-041).
The checks run the layout predicate on the empty callback and on the
one-word fixture and reject an auxiliary definition inside the index bits.

The script then builds a Rust test in a temporary directory. It compares all
four sparse matrices and the column defined by each row with Lean. It checks
every assignment column at local steps 1, 2, and 64, including zero padding.
The fixture has one RAM word, one padded slot, and an application that adds
a private input to its state. The probe covers the step circuit only.

## Comparing the three builders

[The reference](../../formal/scripts/Create/Joint.lean) computes the layout
and routing plan before it supplies RAM contents, application inputs, port
values, switches or a transaction ID. The registration script checks the
digest against the canonical transaction bytes. Each lane uses its captured
application constraints. It runs full RAM, committed RAM and ordered history.

`compare.py` runs the original and generated constructors and compares each
execution with Lean. For each lane and mode it checks both public states,
row count, spans, the ordered triples in all four matrices, the column defined
by each row, the entire assignment and zero padding. Before the probes are added, an unchanged external caller
checks a custom geometry, a consuming callback, an intermediate column, an
affine output, the public input sizes and a wrong-width error.

Lean then reads the generated matrices with `pgl-joint-registration --check`.
It checks the wiring, rebuilds the registration, executes it and evaluates the
sparse equations independently on the assignment. It also changes the first
output word and requires the sparse equations to reject it for every case.
The files ending in `.trace`
contain the private input count, one word per row (zero for no definition,
otherwise the defined column plus one), then the unpadded assignment. The other binary files contain eight state words, row and span
counts, the spans and each counted matrix. All words are little-endian u64.
These files are temporary test inputs and have no protocol role.

To compare the two counter geometries, run the existing Rust exporter and
pipe its public assignments to the reference. This also checks zero ROM
specialization and the committed boundary vector.

```sh
cargo test --locked --release -p protogalattice --lib public_counter_witnesses -- --ignored --nocapture > "$scratch/counter"
(cd formal && lake exe pgl-joint-counter < "$scratch/counter")
python3 -B vectors/create_history_check.py
cargo test --locked --release -p pgl-starstream --lib create_history_matches_lean -- --ignored
```

## Checking submitted files

`mixed.py` uses three prefixes of a counter with distinct synthetic transaction
IDs. The lanes have one, two and three steps. Both Rust builds prove the
batch and compare bytes. The Rust verifiers and the Lean reader also check
a changed count, swapped IDs and a different final RAM word with the history
recomputed. A separate two-step proof checks committed RAM with the same
public counter. All three verifiers reject a changed terminal RAM word after
both the RAM commitment and the outer root have been recomputed. These
application fixtures are independent of ledger admission.

`verify.py` first builds trusted registrations from the public fixture. It
checks the folded three-create file and the 64-step reference through the
registered Lean Akita verifier. The direct check covers the automatic W22
profile. Lean recomputes the lane parameter digests, reconstructs the session,
checks the fresh and main equations and verifies the single-group Akita
opening, including the terminal norm, digests and trace. The direct test
rejects 16 framing and terminal changes and nine changes to the opening or
its inputs. The replay driver needs no Rust opening verifier.

Repeat verification without the capture or a prover by omitting `--capture`.
To check a different submission against those same trusted inputs, invoke
the corresponding Lean executable with its file argument. Keep the public
registration separate from the submitted bytes. The optional final `request.json` argument to
`pgl-check-direct-terminal` exports the opening inputs after acceptance. See [TRUST.md](../../TRUST.md) for assumptions,
proof scope and remaining implementation checks.

## Three linked Coin spends

Prepare the [patched Starstream checkout](../../crates/pgl-starstream/live/README.md).
The local driver needs space for a separate Starstream release build.

```sh
python3 -B tools/joint/change.py ../Starstream "$scratch/change"
```

The driver runs the existing transaction, boundary and history checker. It
exports the two public circuits while the ledger test registers the Coin
program in a temporary copy. Lean checks the complete parameter digest of
each circuit against `change/pp.json`. It uses the final states from the
checked histories for three WASM lanes and one interleaving lane.

To check another submission against those same public inputs, run the
following from the repository root with an absolute proof path.

```sh
(cd formal && lake exe pgl-verify-create-file --change "$scratch/change" "$proof")
```

The Lean verdict covers the folded proof and its Akita opening. The ledger
still authenticates the issuance, resolves each spend and checks admission.
