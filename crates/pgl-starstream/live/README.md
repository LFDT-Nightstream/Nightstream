# Native Starstream benchmark

Use the [Starstream ledger](https://github.com/LFDT-Nightstream/Starstream/pull/446)
to time a live `authorized_amount.create()`. The coordinator and the new
UTXO each run one WASM coroutine. Interleaving supplies the third lane.
The three lanes share one joint proof. Other programs can use different
circuits, numbers of instances and execution lengths.

From that Starstream checkout on macOS or Linux, with Python 3, Cargo and
`/usr/bin/time` installed, choose an unused output directory.

```sh
scripts/benchmark-create /tmp/create
```

The runner fetches the pin in `nightstream.rev` and builds the release
ledger test. Check the pin when testing a new Nightstream revision.
The test uses the runtime's optimized prover with its default key handling.
It compiles the contract once and makes a fresh capture for every sample.
The cold create includes circuit setup. Two warm creates reuse that setup.
If the slower warm time exceeds the faster by more than 10%, the same
process takes a third warm sample.

`through_first_verify_ns` starts just before the ledger calls the coordination
script. It includes proving, encoding, decoding and the first ledger verification.
All submissions must match byte for byte. A separate process verifies
`create.cbor` against `authorized-amount.wasm` before the runner writes
`measurements.json`. Report the warm median and range with the revisions,
host, sample count and proof sizes. Peak RSS covers the measured process,
including setup. It excludes the build and separate replay.

## Prove three spends of change

Run this regression from the same Starstream checkout.

```sh
scripts/fetch-nightstream
cargo test --locked --release -p starstream-ledger --test proving coin::three_spends_of_change -- --ignored --exact
```

Starting with a trusted issuance of 100, each spend pays 10 and consumes
the previous change. The ledger checks the chain with one proof per
submission, replays it in a fresh process and rejects a stale snapshot.
The [ordered create vectors](../../../vectors/README.md#dr-041-ordered-create-proofs)
exercise three executions in **one** proof, with two folds per lane.

## Historical measurements

The [DR-040 and DR-041 measurements](ordered-create/measurements.json)
used instrumented builds with an explicit 896 MiB key cache. See
[the original methodology](../../../paper/decisions/DR-041-ordered-executions.md#live-comparison-with-dr-040).
The [archived integration guide](https://github.com/LFDT-Nightstream/Nightstream/blob/b25ecf4747a047b8c0e597a1b2ba7291ac46e8e4bfee2ce54b956051f0f9f24b/crates/pgl-starstream/live/README.md)
records how the old captures and aggregate Coin proof were produced.
The measurements below belong to earlier adapters and build configurations.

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
