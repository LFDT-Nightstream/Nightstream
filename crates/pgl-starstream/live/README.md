# Native Starstream benchmark

Use the [Starstream checkout in the README](../../../README.md#benchmark-a-starstream-transaction)
to time a live `authorized_amount.create()`. The coordinator and the new
UTXO each run one WASM coroutine. Interleaving supplies the third lane.
The three lanes share one joint proof. Other programs can use different
circuits, numbers of instances and execution lengths.

From that Starstream checkout on macOS or Linux, with Python 3, Cargo and
`/usr/bin/time` installed, choose an unused output directory.

```sh
scripts/benchmark-create /tmp/create
```

The runner fetches the revision in `nightstream.rev` and builds the ledger
benchmark in release mode. Check the pin when testing a new Nightstream
revision. The benchmark uses the optimized prover with its default key handling.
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

The [CPU, CUDA and Metal timings](https://github.com/LFDT-Nightstream/Nightstream/blob/efa3bfcf89b99a1e73932425634da4313e22b359e6b56c851570db1e1f4f3c8a/crates/DESIGN.md?plain=1#L70-L78)
for three folded transactions used the retired DR-039 adapter. The
[archived instructions](https://github.com/LFDT-Nightstream/Nightstream/blob/af34feaa153c04d8eca5da4028e5dd99d800260021e8afea6732f5ac22b2a97e/crates/pgl-starstream/live/README.md#time-three-folded-transactions)
use the Starstream patch from that revision.

The [DR-040 and DR-041 measurements](ordered-create/measurements.json)
used instrumented builds with an explicit 896 MiB key cache. See
[the original methodology](../../../paper/decisions/DR-041-ordered-executions.md#live-comparison-with-dr-040).
The [archived integration guide](https://github.com/LFDT-Nightstream/Nightstream/blob/b25ecf4747a047b8c0e597a1b2ba7291ac46e8e4bfee2ce54b956051f0f9f24b/crates/pgl-starstream/live/README.md)
records how the old captures and aggregate Coin proof were produced.
