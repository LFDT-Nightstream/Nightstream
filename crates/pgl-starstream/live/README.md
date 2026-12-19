# Prove a Starstream create from its live trace

The live adapter compresses the coordinator, UTXO and interleaving into one
v1 proof. Each step checks the application and its memory accesses on
the same ports ([DR-038](../../../paper/decisions/DR-038-incremental-memory.md)).
The measured create takes one step in each of three lanes.
The 14 active interleaving rows fit in one 16-row batch. Automatic WASM and
interleaving lanes admit up to 64 steps each when the circuit fits the key.
A partial batch gets padding rows only within that batch.

For creates the adapter selects the interleaving width once. With eight multi-step WASM
lanes, it packs up to 64 interleaving rows into one step. Otherwise it uses
16 rows per step. This preserves the eight running claims for the constructors
in the eight-UTXO regression. More than 64 occupied interleaving rows in
that case still require a ninth running claim and exceed the pinned limit.
The verifier derives this width from the registered WASM counts. The
DR-039 change chain keeps its registered 32-row interleaving step.

The ledger supplies one trusted `PglSchedule` for the transaction. Register
the ordered coroutine IDs, source sizes, automatic widths and rows when
applicable, all step counts including interleaving, and the exact sorted
interleaving method dictionary. Select them independently of the submitted
proof. The benchmark pins these values in `create_schedule`.
The verifier checks them before preparing programs or keys. It also rejects
noncanonical submitted proof encodings. Standalone diagnostics stay local.

When every lane has one step, the initial accumulator is fixed and kind 17
opens the packed assignments directly. Any additional step requires kind 15
for the whole transaction. A format mismatch fails immediately.

The [IVC prover](../../protogalattice/src/lifecycle/run.rs) keeps the latest
assignment fresh. A continuous three-step lane has two folds before
compression. Each benchmark capture starts a new transaction and new lanes.
The cold create and two warm creates check the same [golden transaction](../../../vectors/README.md#starstream-create-golden-transcript-dr-038)
independently.

Use public traces and images only. The proof includes final RAM. The ledger
rebuilds WASM programs and entry states from trusted inputs. The benchmark derives
the interleaving dictionary from the registered contract's `create` identity
and the ABI names `amount` and `spend`. The verifier checks every submitted
word against the registration and builds the ROM from that registration. See [TRUST.md](../../../TRUST.md#joint-application-and-memory-steps-dr-038).

The earlier 42-word carry adapter has separate
[W24 Lean fixtures](../../../formal/scripts/W24_PROFILE.md#rebuild-both-live-create-submissions).

## Build the integration

Put the two checkouts side by side. These commands use `ProtogaLattice` as the
name of the Nightstream directory. Adjust that name for your checkout.
Run from their parent directory with a clean Starstream checkout.

```sh
git -C Starstream checkout dd771974fe9b426eacb594e5179f4c36a6775d6d
git -C Starstream apply ../ProtogaLattice/crates/pgl-starstream/live/starstream-live.patch
export PGL_LIVE_FPRIME="$PWD/ProtogaLattice/vectors/lane_package"
python3 ProtogaLattice/crates/pgl-starstream/live/compare.py /tmp/create-auto --runs 2 --key-cache-mib 896
```

The full v1 lane package ships with this checkout. The adapter builds the joint
circuits in Rust. It needs no external memory packages. Keep a matching adapter
and package to verify older proofs.

The circuit keys depend on the exact padded ROM of each program and the
interleaving dictionary. Changing an image requires fresh setup even at the
same sizes. Warm timings measure reuse with the same registered images.

## Automatic WASM memory sizing

Automatic sizing uses program preloads and the captured accesses. The verifier
checks the supplied dimensions against its limits and checks the maximum step
count against the longest WASM run. Each automatic step covers up to 512
normalized trace rows, for a maximum of 32,768 per WASM lane. The named
profile in the header identifies the authenticated source program. Its row
limit only applies when proving with a fixed circuit. The benchmark selects
`WasmProfile::Automatic` by default. When calling the runtime directly, use
`set_wasm_profile(WasmProfile::Automatic)` for this mode. The runtime's
`Smallest` default chooses among fixed profiles. Use `--profile small` to
measure a fixed geometry or `--against-small` to alternate both profiles.
They use the same joint memory protocol.

Medium and Large keep their 15,936-row trace limits with 32 steps of 498
rows. The original source profile still authenticates each program. A short
coordinator can occupy one step even when Medium is explicitly selected.
Automatic admits memory dimensions up to 16,384 ROM words and 4,096 RAM
words. The compiled circuit must also fit the key. The `large_rom_create`
regression proves the same 8,640-word program under Smallest, Large and
Automatic, each with a fresh ledger verifier.

The eight-UTXO regression verifies a fresh ledger proof for each of Smallest,
Automatic, Small, Medium and Large. It registers the coordinator, eight
three-step constructors, one interleaving step and the contract methods
independently of the proof.

To check the automatic boundary in the patched Starstream checkout, set
`PGL_LIVE_FPRIME` as above and run the geometry tests and the 64-step ledger
test. The ledger test compiles a program with 8,192 ROM words, proves it
with 4,096 slots per step and checks it with a fresh verifier. The geometry
tests cover the maximum memory dimensions and reject a 65th step.

```sh
cargo test --locked --release -p starstream-proving-runtime --features pgl-proving --lib prove::pgl::automatic::tests
cargo test --locked --release -p starstream-ledger --features pgl-proving --test proving live_create::automatic_wasm_reaches_the_lane_limit -- --exact --ignored
cargo test --locked --release -p starstream-ledger --features pgl-proving --test proving live_create::large_rom_create -- --exact --ignored
cargo test --locked --release -p starstream-ledger --features pgl-proving --test proving live_create::eight_multistep_utxos -- --exact --ignored
```

## Run the comparison

The command above uses the default CPU preset and a native thin-LTO release
executable. Choose a new output directory for every invocation. The runner
verifies a cold create and reuses setup for fresh warm captures. It records
the actual prepared key payload and budget. Use `--binary` with a matching
prebuilt test executable or `--pgl-preset m5-ultra` for Apple Silicon tuning.
The optional `--compare` flag runs SuperNeo. To compare Nightstream revisions,
run each revision's adapter and executable on the same pinned Starstream source.

Time one call from before trace capture through first verification
(`through_first_verify_ns`). Alternate the starting revision between pairs.
If the slower of the two warm times exceeds the faster by more than 10% on
either revision, collect another pair with `--runs 1` in a new directory.
Report the median and range of all warm times and the largest lifetime peak
including cold setup. macOS reports physical footprint and Linux reports RSS.

## Verification

The runner checks the commitment, roots, public statement, proof and transaction
digests and writes `measurements.json`. It exports `create-transaction.cbor`
and verifies it in a fresh ledger process. See `public-verification.log`.
The automatic test also rejects thirteen altered envelopes and the fresh process
checks three more changes to the circuit and source, including a substituted
ROM word with a recomputed program digest. It also checks rejection at
registration for an empty dictionary, a prepended method and a change to
each of the 24 words in the three registered entries.

### Reproduce the public create registration

Use the pinned, patched Starstream checkout above. From the Nightstream root,
run this in a clean checkout. The temporary patch exports public inputs and
dimensions after joint verification. It checks the native circuit digests
(`pp`) and both endpoints against `vectors/starstream/registration.json`.
The comparison below leaves the pinned fixture unchanged.

```sh
(
  set -eu
  patch=crates/pgl-starstream/live/capture-create.patch
  git apply "$patch"
  trap 'git apply -R "$patch"' EXIT
  export PGL_LIVE_FPRIME="$PWD/vectors/lane_package" PGL_LIVE_WASM_PROFILE=automatic
  export PGL_TEST_TRANSACTION="$PWD/vectors/starstream/create.bin"
  export PGL_PIN_CAPTURE="$(mktemp -d)"
  (cd ../Starstream && cargo test --locked --release -p starstream-ledger \
    --features pgl-proving --test proving live_create::verify_exported_joint_create \
    -- --exact --ignored --nocapture)
  cmp "$PGL_PIN_CAPTURE/start.json" vectors/starstream/start.json
  python3 -B vectors/manifest.py
  python3 -B vectors/starstream_check.py
)
```

The runs are coordinator, UTXO and interleaving. `block.columns` counts the
block's own columns. `local_columns` includes the constant and both four-word
states. Half-open `lane_spans` start at zero relative to `first_column`.
`lane_ranges` use absolute column indices after Boolean row elimination.
Each schedule slice gives the starting cell and the number of chunks.
`stamp_bits` comes from the joint memory circuit and `geometry.w_ts` from
the source geometry.

Recompute all six endpoints independently with the public claims in the wire
transaction and the starts in the fixture.

```sh
PYTHONPATH=vectors python3 -B - <<'PY'
import json
from joint_memory_check import digest
from starstream_check import FIXTURE, decode

capture = json.loads((FIXTURE / 'start.json').read_text())
pins = json.loads((FIXTURE / 'registration.json').read_text())
headers, _, claims, *_ = decode(decode((FIXTURE / 'create.bin').read_bytes())[3])[4]
assert capture['entries'] == [header[2] for header in headers]
for i, (run, (steps, final, ram)) in enumerate(zip(capture['runs'], claims, strict=True)):
    assert run['pp'] == pins['pp'][i] and run['steps'] == steps == 1
    assert run['root'] == [final[k] for k in run['root_indices']]
    assert run['rom_root'] == digest(0x50474C52414D02, run['rom'])
    shape = [len(run['rom']), len(ram), run['geometry']['b_ops'], len(final), run['input_width']]
    ends = [run['ram'] + run['initial'], ram + final]
    roots = [digest(0x50474C52414D03, shape + run['rom_root'] + end) for end in ends]
    assert roots == run['endpoints'] == pins['endpoints'][i]
assert capture['runs'][-1]['root'] == capture['commitment']
PY
```

### Reproduce the public create rows

Use the same patched Starstream checkout and a clean Nightstream tree.
Apply this temporary patch by itself. It exports the local circuit from
`JointBlock::new` before lane assembly and replays the same optimized
`Plan::constrain` on logical variables with no output gates. It checks the
column substitution against all four native matrices, including empty
forms and cancellations. The verifier checks the ordered coroutine IDs,
key digests and endpoints. Use the files only after the test and manifest
comparison both pass. These are public coefficients and column indices.
No assignment values are exported.

```sh
(
  set -eu
  live=crates/pgl-starstream/live
  patch="$live/capture-rows.patch"
  git apply "$patch"
  trap 'git apply -R "$patch"' EXIT
  export PGL_LIVE_FPRIME="$PWD/vectors/lane_package" PGL_LIVE_WASM_PROFILE=automatic
  export PGL_TEST_TRANSACTION="$PWD/vectors/starstream/create.bin"
  PGL_PIN_CAPTURE=$(mktemp -d)
  export PGL_PIN_CAPTURE
  (cd ../Starstream && cargo test --locked --release -p starstream-ledger \
    --features pgl-proving --test proving live_create::verify_exported_joint_create \
    -- --exact --ignored --nocapture)
  python3 -B "$live/row_manifest.py" "$PGL_PIN_CAPTURE" > "$PGL_PIN_CAPTURE/rows.json"
  cmp "$PGL_PIN_CAPTURE/rows.json" "$live/rows.json"
  echo "$PGL_PIN_CAPTURE"
)
```

The coordinator and UTXO use `wasm`. The third run uses `interleaving`.
Each `.native.bin` and `.app.bin` contains only the unpadded rows. Read
four forms per row in A, B, C, S order for `A·B + S^7 = C`. Each form
begins with a little-endian u32 count followed by that many pairs of
little-endian u32 column and u64 canonical nonzero coefficient, in
strictly increasing column order. Column zero always denotes one.
The last row ends at EOF. The native phase cursors in `rows.json` are
zero-based. Each gives the next row and next free column before the
phase. The last four rows define the reserved outputs in columns 5–8.

Logical column `i + 1` denotes `AppView.env i` in
[PortApp.lean](../../../formal/ProtogaLattice/Implementation/Nebula/Circuit/PortApp.lean).
Input state, output state and optimized auxiliaries precede the slots.
Each slot reserves `slot_words` columns. Only the first `public_words`
may occur. They encode pad (one minus native active), store, RAM,
address, read and write. The logical stride includes two source
timestamp widths. The native stride uses two local stamp widths.
For interleaving these strides differ.

From `formal/`, use the directory printed by the capture command in place of
`$capture`. Check the manifest before using either pair of public matrices.

```sh
lake build --wfail +W22AuthorizedSetup +W22AuthorizedParams
lake env lean -s 262144 --run scripts/check_authorized_rows.lean "$capture"
lake env lean -s 262144 --run scripts/check_authorized_params.lean "$capture"
```

The first script runs [the row and extent checks](../../../formal/akita296/W22AuthorizedSetup.lean)
on both pairs. The second recomputes the two public parameter digests.
Hashing the full matrices in the Lean interpreter is expensive. To export
the assembled CCS and layout bytes for a separate digest calculation, pass
a second argument naming an existing output directory to the second script.

## Earlier adapters

The following results predate joint application and memory folding. Their
packages, proof sizes and setup instructions apply only to those revisions.

### Whole-run smoke sample

One automatic create ran with `--runs 1 --key-cache-mib 896` and the default preset on the shared 30-core Apple M5 Ultra with 96 GiB, at ProtogaLattice `daab0a66`. It is a single sample, not a benchmark. Automatic sizing chose 4,096 ROM words, 128 RAM words and 204 trace rows per step. The cold create took 14.94 s with the package already on disk. The warm create took 367 ms from before capture through first verification. The lifetime peak physical footprint was 9.38 GiB. The submitted proof was 77,698 bytes and the transaction 77,947 bytes. A fresh ledger process verified the exported transaction.

### Automatic versus Small on a live create

These measurements predate the whole-run switch.

On a shared 30-core Apple M5 Ultra with 96 GiB and a 896 MiB prepared-key budget, automatic chose 4,096 ROM words, 128 RAM words and 204 trace rows per step. Small used 8,192 words, 1,024 words and 512 rows, respectively. Each backend captured a fresh `authorized_amount.create()` for each sample. Times run from before capture through first verification. The peak is the largest process-lifetime physical footprint across the sampled processes, including cold setup.

| Preset | Backend | Warm samples | Median | Range | Peak |
| --- | --- | ---: | ---: | ---: | ---: |
| Default | PGL automatic | 2 | 527 ms | 502–553 ms | 10.11 GiB |
| Default | PGL Small | 2 | 768 ms | 742–794 ms | 10.95 GiB |
| M5 Ultra | PGL automatic | 3 | 551 ms | 548–667 ms | 10.02 GiB |
| M5 Ultra | PGL Small | 3 | 956 ms | 596–2,121 ms | 11.92 GiB |
| M5 Ultra | SuperNeo Small, Metal | 3 | 3,494 ms | 1,628–3,854 ms | 12.08 GiB |

With the default preset, sizing took 8.6 ms median for automatic and 8.9 ms for Small. Joint compression took 406 ms and 615 ms respectively. The submitted proofs were 77,173 and 84,259 bytes with v1's lane package. The compact package gives 76,173 and 82,534 bytes. Both PGL modes and SuperNeo produced the same transaction commitment, roots and public statement. A fresh ledger process verified each exported PGL transaction.

On the M5 Ultra preset, the first automatic create with an empty disk cache took 49.1 s, including about 32 s to emit the package. In a fresh process with the package on disk it took 15.9 s. Small started with its installed package and took 24.9–25.7 s across the two cold starts. The host was shared and Small's warm times varied substantially. The [measurements](automatic-create/measurements.json) include every timed sample, the dispatch order, host, revisions and executable digest.

### Historical Medium results

On a shared 30-core Apple M5 Ultra with 96 GiB, eight alternating pairs at ProtogaLattice `33a998e`, Starstream `21e9845` and SuperNeo `ef07bd4ab` gave the following results. ProtogaLattice used its default CPU public-key fold. The warm timings include capture and first verification, and the peak includes cold setup.

| Backend | Median | Range | Lifetime peak physical footprint |
| --- | ---: | ---: | ---: |
| ProtogaLattice | 1.849 s | 1.821–1.982 s | 23.201 GiB |
| SuperNeo | 3.723 s | 3.648–4.353 s | 16.613 GiB |

With the smaller cache at ProtogaLattice `79cbc8c`, eight alternating pairs on the same host measured 2.092 s median (1.876–2.505 s) and 19.678 GiB peak for ProtogaLattice. SuperNeo measured 3.716 s (3.642–4.779 s) and 16.467 GiB. This reduced the ProtogaLattice peak by 3.523 GiB. Three of the eight ProtogaLattice samples finished under two seconds. Two of its slowest captures overlapped other builds on the shared host.

At ProtogaLattice `4a92bb8a` on the same host, with the same Starstream and SuperNeo revisions, a 3,584 MiB prepared-key budget gave these results across eight alternating pairs. Six ProtogaLattice creates finished under two seconds. Every timed sample is included.

| Backend | Capture through first verification, median | Range | Lifetime peak physical footprint |
| --- | ---: | ---: | ---: |
| ProtogaLattice | 1.934 s | 1.850–2.739 s | 18.836 GiB |
| SuperNeo | 3.772 s | 3.622–4.509 s | 17.222 GiB |

The measured run waited briefly for competing work before dispatching each sample on the shared host.

At ProtogaLattice `1982a5b5`, the default 896 MiB cache and 1 MiB main sum-check tiles gave the following results on the same host and pinned dependencies. Each backend warmed its setup with one cold create and completed eight measured captures. The macOS peak covers the full process lifetime.

| Backend | Capture through first verification, median | Range | Under 2 s | Lifetime peak physical footprint |
| --- | ---: | ---: | ---: | ---: |
| ProtogaLattice | 1.964 s | 1.883–2.186 s | 6/8 | 15.854 GiB |
| SuperNeo | 3.672 s | 3.645–3.765 s | 0/8 | 16.534 GiB |

## Prove three spends of change

The [DR-039 fixture](../../../paper/decisions/DR-039-starstream-change.md)
starts with a trusted output of 100. Each spend pays 10 and consumes the
preceding change. The three WASM roles and interleaving each take three
steps. The single joint proof stays outside the transaction bodies because
Starstream hashes the proof field into each outpoint.

After applying the patch and setting `PGL_LIVE_FPRIME` above, run from
the parent of both checkouts. The separate verifier test needs only the
trusted lane package and seven public files. It derives the initial states
from the registered Coin program and resolved input snapshots without
executing WASM. It rejects a modified snapshot even after the next input
is relinked, a stale initial balance, changed output storage, altered RAM,
a substituted transaction ID, trailing opening bytes and a kind-17 header.

```sh
export PGL_CHANGE_VECTOR="$PWD/ProtogaLattice/vectors/starstream/change"
public=$(mktemp -d)
cp "$PGL_CHANGE_VECTOR"/{tx0.bin,tx1.bin,tx2.bin,tx3.bin,coin.wasm,openings.cbor,joint.bin} "$public"
cd Starstream
PGL_CHANGE_VECTOR="$public" cargo test --locked --release -p starstream-ledger --features pgl-proving --test change_verify verify_change_golden -- --exact --ignored
```

The prover tests execute the three spends, check ledger mutations and
regenerate the proof. Run them from Starstream. The Lean emitter generates
`histories.json` separately as described in the [vector guide](../../../vectors/README.md#three-starstream-change-spends-dr-039).

```sh
export PGL_CHANGE_OUT="$(mktemp -d)/change"
cargo test --locked --release -p starstream-ledger --features pgl-proving --test proving live_create::change::spends_change -- --exact
cargo test --locked --release -p starstream-ledger --features pgl-proving --test proving live_create::change::emit_change_golden -- --exact --ignored --nocapture
diff -r -x histories.json "$PGL_CHANGE_OUT" "$PGL_CHANGE_VECTOR"
```

### Reproduce the DR-039 registration

Start in the Nightstream root with a sibling Starstream clone. Use isolated
copies because capture changes the circuit builder. The change patch runs
after the create patch and selects the history transition. The ledger test
checks the existing public proof. The export contains public rows, layouts,
setup words and parameter digests. It contains no private assignment.

```sh
(
  set -eu
  root=$PWD
  scratch=$(mktemp -d)
  mkdir "$scratch/ProtogaLattice" "$scratch/Starstream"
  git archive HEAD Cargo.toml Cargo.lock crates vectors | tar -x -C "$scratch/ProtogaLattice"
  git -C ../Starstream archive dd771974fe9b426eacb594e5179f4c36a6775d6d | tar -x -C "$scratch/Starstream"
  live="$scratch/ProtogaLattice/crates/pgl-starstream/live"
  git -C "$scratch/Starstream" apply "$live/starstream-live.patch"
  git -C "$scratch/ProtogaLattice" apply "$live/capture-rows.patch"
  git -C "$scratch/ProtogaLattice" apply "$live/capture-change.patch"
  export PGL_LIVE_FPRIME="$root/vectors/lane_package"
  export PGL_CHANGE_VECTOR="$root/vectors/starstream/change"
  export PGL_PIN_CAPTURE="$scratch/capture"
  mkdir "$PGL_PIN_CAPTURE"
  (cd "$scratch/Starstream" &&
    cargo test --locked --release -p starstream-ledger --features pgl-proving \
      --test change_verify verify_change_golden -- --exact --ignored)
  python3 -B "$live/change_manifest.py" "$PGL_PIN_CAPTURE" | cmp - "$live/change-rows.json"
  cd "$root/formal"
  lake build --wfail +K30ChangeRegisterWire +K30ChangeNativeParams
  for script in check_change_register change_file change_wire; do
    lake env lean -DwarningAsError=true -s 262144 --run "scripts/$script.lean"
  done
  for script in rows params; do
    lake env lean -DwarningAsError=true -s 262144 --run "scripts/check_change_$script.lean" "$PGL_PIN_CAPTURE"
  done
  echo "$scratch"
)
```

The row checker compares the registered equations for WASM and interleaving.
The parameter checker compares the byte encodings of the matrices, layouts
and setup before checking the digest words. Both accept an optional final
argument, `wasm` or `interleaving`, to run one circuit at a time. The
[Lean claim](../../../formal/ProtogaLattice/Claims/Compression/Nightstream/JointChange.lean)
still requires the [registration and security assumptions](../../../TRUST.md#three-registered-change-spends).
