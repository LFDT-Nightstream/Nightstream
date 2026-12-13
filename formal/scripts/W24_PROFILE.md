# Reproduce the DR-034 W24 registrations

Run from the repository root with Python 3.11 or later, Rust 1.99.1 and cached Cargo dependencies. The checked-in dimensions can be tested with `python3 formal/scripts/check_w24_profile.py` alone.

The checker also pins the order of the 47 WASM and 32 interleaving
[create columns](../akita296/W24CreateColumns.lean). With `--templates`
it checks every name in the three circuit headers. From `formal/`, run
`lake build --wfail +W24CreateVerifier` and
`lake env lean -DwarningAsError=true --run scripts/check_w24_create.lean`
to check Starstream tx0 and altered endpoints. The test uses the statement,
roots and IO from [Rust's create vector](../../crates/pgl-starstream/src/transaction.rs)
with synthetic rows for the other cells. It exercises the application
check in isolation.

## Submitted Small create

From `formal/` the following checks need only the files in this repository.

```sh
python3 scripts/emit_w24_submission.py --check
python3 scripts/emit_w24_matrices.py --check
lake build --wfail +W24MediumMatrixRows +W24CreateTargets +W24Plan w24-matrices
lake env lean -DwarningAsError=true --run scripts/check_w24_submission.lean
```

[The fixture](../akita296/fixtures/w24_create.cbor) is the 82,534-byte
`SubmittedProof` exported by the [live adapter](../../crates/pgl-starstream/live/README.md)
at Starstream `dd771974fe9b426eacb594e5179f4c36a6775d6d` with the fixed
Small profile, the CompactV2 registrations and a key cache of 896 MiB.
The cold call and two warm calls produced identical bytes. A fresh Rust
ledger process accepted the exported transaction. The Lean test checks
all seven memory parameters per run, all three claims, the twelve proof inputs, the 80,543 original joint
bytes, both communication roots and the transaction commitment. It
rejects altered headers, starts, carries, trailing bytes and a changed
root even after the final run digest is recomputed.

[The opening replay](../akita296/W24CreateReplay.lean) builds the 45
public words from that ledger and submission. It derives the Fresh
challenges, point and session with Poseidon2. Only the schedule and
descriptor come from the [opening fixture](../akita296/native/forks/input).
Lean verifies the original 74,107-byte Akita opening with its Keccak
duplex and SHA3-256. A second case changes the coordinator root and
recomputes both affected run digests and the transaction commitment.
The transaction checks pass. The first Fresh batch and the Akita opening
each reject the unchanged proof.

The [matrix fixture](../akita296/fixtures/w24_matrices.json) supplies
the lane mask, nine constant and public column evaluations per matrix,
and five private weights per run. Lean checks both sets of evaluation
points against the submissions, checks each public parameter digest
against the ledger and derives the public terms from the checked state
words. It runs [both Fresh equations and the weighted scalar equation](../akita296/W24CreateEvaluate.lean).
Changing a public column contribution or the lane weight of any of the
three runs must cause rejection. No verifier verdict or sum-check
terminal value comes from the fixture.

To compare with a saved capture, set `CAPTURE` to a directory containing
`artifact/submitted-proof.cbor`, the native benchmark's `prove.log` and
the independent verifier's `start-check.log`. Run
`python3 scripts/emit_w24_submission.py --check "$CAPTURE"`. Omit
`--check` to regenerate both fixture files. The emitter pins the submitted
bytes, public statement and all three initial states. The normal benchmark
does not log these starts. In a disposable copy of the adapter, record
the following data in `PglTransactionProver::verify_with_application`
after resolving both WASM starts and the interleaving start. Redirect the
fresh verifier's output to `start-check.log`.

```rust
for start in wasm.iter().map(|(_, x)| x).chain(std::iter::once(&interleaving)) {
    let g = start.plan.geometry();
    eprintln!("PGL_AUTH_START [{:?}, {:?}, {:?}]",
        start.initial.iter().map(|v| v.get()).collect::<Vec<_>>(),
        start.plan.start_words().map(|v| v.get()),
        [g.r, g.mu, g.w_ts, g.b_ops, g.b_scan, g.n, g.s_max]);
}
```

## Linked Medium create

The [linked fixture](../akita296/fixtures/w24_medium_create.cbor) is an
82,942-byte submission. Its 80,874-byte joint proof covers two coordinator
pieces, two UTXO pieces and one interleaving piece. The two submitted
midpoints must be shared by the adjacent pieces. Run the same build as
for Small, followed by this command from `formal/`.

```sh
lake env lean -DwarningAsError=true --run scripts/check_w24_submission.lean --medium
```

The test checks the three ledger starts, the expected transaction, the
20 proof input words and both midpoints. It recomputes both Fresh equations,
the scalar equation and the Akita opening. Changing either midpoint with
the joint proof fixed must fail Fresh and the opening independently. The
test also changes one public column contribution and one scalar weight on
each of the five pieces and checks rejection.

For a fresh capture, prepare the [patched adapter](../../crates/pgl-starstream/live/README.md)
and the Medium and interleaving packages below. Use the same start logging
as Small. Set `CAPTURE` to a new absolute directory, `NIGHTSTREAM` to this
checkout, and run from the patched Starstream root.

```sh
export PGL_LIVE_FPRIME="$NIGHTSTREAM/vectors/lane_package_v2"
export PGL_LIVE_MEDIUM="$MEMORY/medium" PGL_LIVE_INTERLEAVING="$MEMORY/interleaving"
export PGL_PROFILE_REPEATS=2 PGL_TEST_KEY_BUDGET_BYTES=939515472
export PGL_TEST_EXPORT_WIRE="$CAPTURE/artifact"
export PGL_TEST_TRANSACTION="$PGL_TEST_EXPORT_WIRE/create-transaction.cbor"
mkdir -p "$PGL_TEST_EXPORT_WIRE"
cargo test --locked --release -p starstream-ledger --features pgl-proving --test proving -- \
  live_create::piecewise_live_create_rejects_changed_boundaries_and_pieces \
  --ignored --exact --nocapture > "$CAPTURE/prove.log" 2>&1
cargo test --locked --release -p starstream-ledger --features pgl-proving --test proving -- \
  live_create::verify_exported_linked_create \
  --ignored --exact --nocapture > "$CAPTURE/check.log" 2>&1
python3 "$NIGHTSTREAM/formal/scripts/emit_w24_submission.py" --medium --check "$CAPTURE"
```

The emitter checks the digest of the 83,191-byte transaction and locates
the submitted proof exactly once. It also compares the two sets of
initial states from the independent verifier. Omit `--check` to regenerate
the Medium files. The pinned run reproduced both wire objects byte for
byte with logging disabled.

## Assemble from portable templates

Set `TEMPLATES` to the directory containing `small.w24`, `medium.w24` and `interleaving.w24`. Their byte lengths and SHA-256 digests are pinned in `check_w24_profile.py`. Keep these 542 MB of static circuit data outside the repository.

Set `MEMORY` to an absolute directory containing the three corresponding memory packages. To generate them, follow the [memory package guide](../../vectors/README.md) with these arguments.

```sh
mkdir -p "$MEMORY/small" "$MEMORY/medium" "$MEMORY/interleaving"
(cd formal && lake exe pgl-memory-package small 47 "$MEMORY/small")
(cd formal && lake exe pgl-memory-package medium 47 "$MEMORY/medium" 1)
(cd formal && lake exe pgl-memory-package interleaving 32 "$MEMORY/interleaving")
```

```sh
python3 formal/scripts/check_w24_profile.py --templates "$TEMPLATES"
python3 formal/scripts/emit_w24_profile.py --templates "$TEMPLATES" --memory "$MEMORY"
```

The checker validates the input hashes and compares the circuit headers to the memory and registration records. The emitter verifies private template copies and the [memory manifest](../../vectors/memory_package/blocks.json). It builds a temporary PGL reader with this workspace’s frozen Cargo.lock. The native loader and LaneSetup rebuild both V1 and CompactV2 for all three circuits, including the public-parameter digests. The command compares both JSON registrations and all three memory metadata files byte for byte. Use `--write` only to regenerate those files.

## Recompute the matrix evaluations

After preparing the templates and memory packages above, run from the
repository root. Choose a new directory for `MATRICES` with at least 2.5 GB free.

```sh
python3 formal/scripts/emit_w24_profile.py --templates "$TEMPLATES" --memory "$MEMORY" --matrix-dir "$MATRICES"
python3 formal/scripts/emit_w24_matrices.py --check "$MATRICES"
```

The first command writes the CompactV2 Small, Medium and interleaving metadata
and nonzero cells. The binary stores each row and column as little-endian
32-bit words and each coefficient as a little-endian 64-bit word.
Repeated entries contribute separately. The second command checks
the six file hashes and reconstructs the evaluation points for both
original submissions, the rebound Small root and both changed Medium
midpoints. [The sparse evaluator](W24Matrices.lean) reads 84,395,922
entries per Small case and 81,277,437 per Medium case. Omit `--check`
from the second command to regenerate both fixtures. With no directory,
`--check` verifies their digests alone. The raw matrices stay outside the repository.

## Capture the original static circuits

This optional step requires a Starstream Git checkout containing `dd771974fe9b426eacb594e5179f4c36a6775d6d` and cached dependencies including LFDT-Nightstream/Nightstream.git at `730c07e9b15a3598a651f6dd54f21f1b6101a76c`. Choose a new output directory.

```sh
python3 formal/scripts/emit_w24_profile.py --starstream "$STARSTREAM" --capture "$TEMPLATES"
```

The producer builds the historical Small and Medium WASM applications and the interleaving application with batch size 16 in a temporary Git archive. It follows the circuit selection in [PglTransactionProver::templates and LiveInterleaving::circuit](../../crates/pgl-starstream/live/starstream-live.patch). The benchmark patch is never applied. The producer exports the files only after all three match the pins.

Each file starts with ASCII `PGL-W24-1`. Integers are little-endian u32 except for canonical u64 field elements. The header records geometry in order `r, mu, w_ts, b_ops, b_scan, n, s_max`, operation word count, eight operation field offsets, and four half-open ranges `app_in, app_out, app_aux, op_slots`. Next come a state count and byte-length-prefixed UTF-8 names, a variable count and one boolean byte per variable, then a row count and three affine forms per row in A, B, C order. A form stores its field constant, term count and ordered pairs of variable index and field coefficient. The reader reconstructs each form with `Form::new` and requires the file to end after the last row.
