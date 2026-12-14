# Reproduce the historical DR-034 W24 registrations

These Small and linked Medium certificates use a 42-word memory carry.
They predate the whole-run and joint memory packages. Their checks cover
the earlier registrations only. The [W24 memory manifest](../akita296/fixtures/w24_memory_blocks.json)
is a byte-for-byte copy of `vectors/memory_package/blocks.json` at the
Nightstream revision pinned below. Both the checker and the emitter
verify its SHA-256 before reading the package hashes.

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
lake build --wfail w24-matrices +W24MediumMatrixRows:olean +W24CreateTargets:olean \
  +W24CreateLedgers:olean +W24RegisteredSchedule:olean +W24CreateRoute:olean +W24MediumSelection:olean
lake env lean -DwarningAsError=true --run scripts/check_w24_ledgers.lean
lake env lean -DwarningAsError=true --run scripts/check_w24_registered_schedule.lean
lake env lean -DwarningAsError=true --run scripts/check_w24_submission.lean
```

[The fixture](../akita296/fixtures/w24_create.cbor) is the 82,534-byte
`SubmittedProof` exported by the [Nightstream frontend](#pinned-frontend)
with the fixed Small profile, CompactV2 registrations and a key cache of
896 MiB. The cold call and two warm calls produced identical bytes. A fresh Rust
ledger process accepted the exported transaction. The Lean test checks
all seven memory parameters per run, all three claims, the twelve proof inputs, the 80,543 original joint
bytes, both communication roots and the transaction commitment. It
rejects altered headers, starts, carries, trailing bytes and a changed
root even after the final run digest is recomputed.

[The opening replay](../akita296/W24CreateReplay.lean) builds the 45
public words from that ledger and submission. It derives the Fresh
challenges, point and session with Poseidon2. The [Lean schedule](../akita296/W24RegisteredSchedule.lean)
constructs the plan and descriptor. An independent check compares both
with the [opening fixture](../akita296/native/forks/input). The
[ledger check](check_w24_ledgers.lean) compares the pinned inputs with
the JSON exports before running the two CBOR readers.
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

[Rebuild the live captures](#rebuild-both-live-create-submissions) to check the entire
82,783-byte ledger transaction, the proof bytes, the transaction identity and
the initial states that the ledger independently reconstructed.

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

[Rebuild the live captures](#rebuild-both-live-create-submissions) to check the entire
83,191-byte ledger transaction. The independent verifier reconstructs
each starting state twice, once cold and once warm.

## Pinned frontend

To regenerate circuits or submissions, use the [32-word Nightstream frontend](https://github.com/LFDT-Nightstream/Nightstream/tree/f0f6bc97debda73cc6fc69e878aebd662748a4fd81ad48f047b78d3a4375ba72/frontend)
and the matching [Starstream adapter](https://github.com/LFDT-Nightstream/Starstream/blob/d29dcf367ffb0ab60ccd5a2f8f57c4c0596b9cf8/starstream-proving-runtime/src/prove/pgl.rs).
The adapter uses `pgl-wasm`, `pgl-application` and `pgl-runs`. Its fixed
interleaving width is part of the W24 registration. Git archives isolate
both revisions from edits in the working directories.

From the Nightstream root, point `STARSTREAM` to a local Starstream Git
repository. If either revision is missing, fetch it with the corresponding
command below. Both capture tools also accept `--frontend PATH` to read
the frontend commit from a separate local Nightstream Git repository.

```sh
git fetch --no-tags https://github.com/LFDT-Nightstream/Nightstream.git f0f6bc97debda73cc6fc69e878aebd662748a4fd81ad48f047b78d3a4375ba72
git -C "$STARSTREAM" fetch --no-tags https://github.com/LFDT-Nightstream/Starstream.git d29dcf367ffb0ab60ccd5a2f8f57c4c0596b9cf8
```

## Rebuild both live create submissions

Prepare the [memory packages](#assemble-from-portable-templates) and the
[pinned frontend](#pinned-frontend). Set `CAPTURES` to a new directory.
The [capture tool](capture_w24_creates.py) builds the release ledger offline
in temporary storage with its locked dependencies. It sets the linked test
to Medium and logs the three starts in `verify_with_application`.
The Small test selects the fixed Small profile. Each test proves one cold
call and two warm calls. A separate ledger process verifies each saved
transaction.

```sh
python3 formal/scripts/capture_w24_creates.py --starstream "$STARSTREAM" --memory "$MEMORY" "$CAPTURES"
```

Each subdirectory contains `artifact/create-transaction.cbor`,
`artifact/submitted-proof.cbor`, `prove.log` and either `start-check.log`
(Small) or `check.log` (Medium). The capture tool runs both checks below.
To regenerate the corresponding Lean fixtures from an existing capture,
omit `--check`. The emitter verifies all pins first.

```sh
python3 formal/scripts/emit_w24_submission.py --check "$CAPTURES/small"
python3 formal/scripts/emit_w24_submission.py --check --medium "$CAPTURES/medium"
```

## Assemble from portable templates

Set `TEMPLATES` to the directory containing `small.w24`, `medium.w24` and `interleaving.w24`. Their byte lengths and SHA-256 digests are pinned in `check_w24_profile.py`. Keep these 542 MB of static circuit data outside the repository.

Set `MEMORY` to an absolute directory for the three historical memory
packages. Both the Lean package generator and the Rust registration reader
require the following commit in the local Nightstream repository. For a
shallow checkout missing it, fetch the commit first.

```sh
W24=d589af7da4f7f4bf1cb3fc7c76ce6235f95a81188704001fb8eba4d5c46991e3
git cat-file -e "$W24^{commit}" || git fetch --no-tags https://github.com/LFDT-Nightstream/Nightstream.git "$W24"
```

Generate the packages in a temporary copy of the pinned Lean sources.
If you already have the matching packages, skip this step.

```sh
W24_SOURCE=$(mktemp -d)
git archive "$W24" formal | tar -x -C "$W24_SOURCE"
mkdir -p "$MEMORY/small" "$MEMORY/medium" "$MEMORY/interleaving"
(cd "$W24_SOURCE/formal" && lake exe pgl-memory-package small 47 "$MEMORY/small")
(cd "$W24_SOURCE/formal" && lake exe pgl-memory-package medium 47 "$MEMORY/medium" 1)
(cd "$W24_SOURCE/formal" && lake exe pgl-memory-package interleaving 32 "$MEMORY/interleaving")
```

```sh
python3 formal/scripts/check_w24_profile.py --templates "$TEMPLATES"
python3 formal/scripts/emit_w24_profile.py --templates "$TEMPLATES" --memory "$MEMORY"
```

The checker validates the input hashes and compares the circuit headers to the memory and registration records. The emitter verifies private template copies and checks each memory file against the W24 manifest. It uses `git archive` to build a temporary PGL reader from the pinned revision’s crates and frozen Cargo.lock. The native loader and LaneSetup rebuild both V1 and CompactV2 for all three circuits, including the public-parameter digests. The command compares both JSON registrations and all three memory metadata files byte for byte. Use `--write` only to regenerate those files.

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

Prepare the [pinned frontend](#pinned-frontend) and choose a new directory
for `TEMPLATES`. This step needs no witness or ledger capture.

```sh
python3 formal/scripts/emit_w24_profile.py --starstream "$STARSTREAM" --capture "$TEMPLATES"
```

The producer follows `PglTransactionProver::templates`. It builds the
Small and Medium WASM circuits and calls `LiveInterleaving::circuit` with
batch size 16. It exports the files only after all three match the pins.
Supplying `--memory "$MEMORY"` also checks all six registrations against
the historical Rust reader from the [pinned revision](#assemble-from-portable-templates).

Each file starts with ASCII `PGL-W24-1`. Integers are little-endian u32 except for canonical u64 field elements. The header records geometry in order `r, mu, w_ts, b_ops, b_scan, n, s_max`, operation word count, eight operation field offsets, and four half-open ranges `app_in, app_out, app_aux, op_slots`. Next come a state count and byte-length-prefixed UTF-8 names, a variable count and one boolean byte per variable, then a row count and three affine forms per row in A, B, C order. A form stores its field constant, term count and ordered pairs of variable index and field coefficient. The reader reconstructs each form with `Form::new` and requires the file to end after the last row.
