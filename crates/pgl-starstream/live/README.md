# Prove a Starstream create from its live trace

The Starstream ledger can pass a captured create directly to ProtogaLattice. The adapter uses the coordinator, UTXO and interleaving runs from one transaction. It builds the selected WASM and interleaving circuits from trusted application definitions and reuses their setup across transactions. The verifier rebuilds the WASM programs, initial states and public statement from the ledger. Both backends use the interleaving method dictionary carried in the proof. ProtogaLattice checks each run's memory as one whole run ([DR-037](../../../paper/decisions/DR-037-whole-run-memory.md)): a step run, then a one-step close run. It compresses the six IVC runs of a create into one joint proof.

## Build the integration

Place the ProtogaLattice and Starstream checkouts side by side. Cargo fetches SuperNeo at the revision pinned by the Starstream adapter.

| Directory | Revision | Patch |
|---|---|---|
| `ProtogaLattice` | This checkout | |
| `Starstream` | `dd771974fe9b426eacb594e5179f4c36a6775d6d` | `starstream-live.patch` |

The adapter pins SuperNeo to `730c07e9b15a3598a651f6dd54f21f1b6101a76c`. From the parent directory, apply the adapter to a clean Starstream checkout.

```sh
git -C Starstream apply ../ProtogaLattice/crates/pgl-starstream/live/starstream-live.patch
```

The compact lane package ships with ProtogaLattice. Both modes use the interleaving memory package. The runner sizes the WASM circuit automatically by default and generates that package itself. The fixed Small benchmark, selected with `--profile small`, also uses the Small WASM memory package. Each package holds a step block and a close block. Generate them from the parent directory.

```sh
export PGL_LIVE_FPRIME="$PWD/ProtogaLattice/vectors/lane_package_v2"
export PGL_LIVE_SMALL="$PWD/live-packages/small"
export PGL_LIVE_INTERLEAVING="$PWD/live-packages/interleaving"
(cd ProtogaLattice/formal && lake exe pgl-memory-run step small 47 "$PGL_LIVE_SMALL" 1)
(cd ProtogaLattice/formal && lake exe pgl-memory-run close small 47 "$PGL_LIVE_SMALL")
(cd ProtogaLattice/formal && lake exe pgl-memory-run step interleaving 32 "$PGL_LIVE_INTERLEAVING" 8)
(cd ProtogaLattice/formal && lake exe pgl-memory-run close interleaving 32 "$PGL_LIVE_INTERLEAVING")
```

Small has room for 128 entries in the WASM program’s host event table. Each WASM step holds 512 trace rows. Small's step block holds one step, and a Small run admits up to 19 steps, or 9,728 trace rows per WASM run. Each WASM run in this create is one step. The interleaving's step block holds eight steps. Both backends capture a fresh transaction for each measured proof. The package hashes are in [the circuit manifest](../../../vectors/memory_package/blocks.json), under the `-step` and `-close` records.

Small and automatic proofs keep their wire tags, but each run's claim changed with the whole run. Provers and verifiers must use matching software, circuit packages and SuperNeo parameters. Keep the matching software and package to verify proofs made before the switch.

## Automatic WASM memory sizing

By default the runner sizes the WASM circuit from the program preloads and the active memory accesses of the captured transaction. Pass `--profile small` for the fixed Small circuit. Build the trusted package emitter once with `lake build pgl-memory-run` in `formal/`. Set `PGL_LIVE_FPRIME` and `PGL_LIVE_INTERLEAVING` as above. Automatic can generate its own WASM packages.

```sh
python3 crates/pgl-starstream/live/compare.py /tmp/create-auto
```

The runner defaults to the emitter in `formal/.lake/build/bin` and an `automatic` cache beside the interleaving package. Set `PGL_LIVE_MEMORY_EMITTER` or `PGL_LIVE_AUTOMATIC_DIR` to override those locations. Keep the emitter and cache under operator control. The first create for a new geometry includes package generation. Subsequent creates can load that package from disk. Consecutive creates with the same circuit also reuse its prepared setup in memory.

Rust callers select a profile on the prover. Configure the trusted package locations once when using automatic sizing.

```rust
use starstream_ledger::client::runtime::WasmProfile;

prover.configure_wasm_packages(cache, emitter);
prover.set_wasm_profile(WasmProfile::Automatic)?;
```

Use `prover.set_wasm_profile(WasmProfile::Small)?` to switch the same prover to Small. A named profile must fit every captured WASM run. The default, `WasmProfile::Smallest`, selects the smallest fitting named circuit for each run. With `WasmProfile::Automatic`, both WASM runs share one set of region widths, large enough for both programs and their accesses. The longer trace determines the row capacity, up to 512 rows per step, and the step capacity. The specialized step block holds one step. A run outside the supported specialized geometry uses its fitting named profile. The interleaving circuit keeps its configured geometry. The proof discloses the selected widths and the row and step capacities.

To verify automatic proofs, configure the verifier’s trusted package locations with `configure_wasm_packages`. The proof identifies the circuit to verify. The verifier reconstructs the programs from the ledger and checks the proof against its local circuit. On a package miss it can run its trusted emitter in temporary storage. To restrict a verifier to provisioned packages, call `require_installed_verifier_packages()` after configuring the package locations.

To time automatic against Small, set `PGL_LIVE_SMALL` and add `--against-small`. Add `--compare` to include SuperNeo. The runner alternates the order of warm creates, compares their public statements, roots and transaction commitments, and verifies each exported PGL transaction in a fresh ledger process. The timing records include the cold create and the time spent selecting the geometry.

## Run the comparison

From the parent directory, run the ProtogaLattice screen. Use Python 3.9 or newer and an unused output directory.

```sh
python3 ProtogaLattice/crates/pgl-starstream/live/compare.py /tmp/create-pgl --runs 2
```

The runner gives ProtogaLattice 896 MiB for prepared public-key columns. Beyond that prefix, each worker reads eight columns of a public row at a time and uses them for the independently masked WASM commitments. Use `--key-cache-mib 8192` to reproduce the previous full-cache configuration, or `--key-cache-mib 0` to retain no prepared columns between creates. The runner records the requested budget and actual prepared payload in `measurements.json`. Applications can set the budget with `CreateContext::prepare_commitment_key` in bytes.

On Apple Silicon, use the M5 Ultra preset to reproduce the native benchmark. The runner checks that each capture opens one witness commitment for the six one-step runs. It loads the [M5 Ultra settings](m5-ultra.json) and selects SuperNeo’s Metal engine for paired comparisons. The fresh ledger verifier runs on the CPU.

```sh
python3 ProtogaLattice/crates/pgl-starstream/live/compare.py /tmp/create-pgl-m5 --pgl-preset m5-ultra
python3 ProtogaLattice/crates/pgl-starstream/live/compare.py /tmp/create-final-m5 --pgl-preset m5-ultra --compare
```

Both backends use the same native thin-LTO Starstream executable. Cargo caches it between the screen and final comparison. For a CPU comparison, omit the preset and pass `--compare`. Use `--superneo-engine cpu` or `--superneo-engine metal` to select SuperNeo's engine explicitly. Use `--binary` to supply an existing test executable built with the corresponding features.

Set `PGL_OVERLAP_FRESH_CLAIMS=1` to compute each CPU run's final claims while the next run proves its fresh sum-check. Compare both elapsed time and peak memory when enabling this option.

The default preset accepts individual tuning variables, including `PGL_METAL_KEY_FOLD=1` for public-key folding on a supported Apple GPU. The M5 Ultra preset supplies its own tuning variables. The runner records the preset and its settings in `measurements.json`.

The runner starts each backend once, verifies its cold create and retains its setup. It then alternates which backend goes first and runs one warm transaction at a time. Each `through_first_verify_ns` sample starts before live trace capture and ends after the first verification, including verifier-input preparation. Full ledger verification and the serialization checks follow that interval. The output directory contains both raw logs and `measurements.json` with the median, range, individual warm timings, measurement order and executable SHA-256. On macOS, peak physical footprint includes setup and every transaction in that process. On Linux, GNU time reports lifetime peak RSS. Compare peaks on the same OS using the same metric.

The M5 preset checks external CPU use before releasing each backend to capture. It waits for two consecutive samples at or below three cores, up to 15 seconds, then records the wait and CPU use in `measurements.json`. This wait is outside the timed interval.

If the slower of two warm samples exceeds the faster by more than 10% for either backend, run one more pair with `--runs 1` in a new directory. Report all three samples and the larger lifetime peak.

## Whole-run smoke sample

One automatic create ran with `--runs 1 --key-cache-mib 896` and the default preset on the shared 30-core Apple M5 Ultra with 96 GiB, at ProtogaLattice `daab0a66`. It is a single sample, not a benchmark. Automatic sizing chose 4,096 ROM words, 128 RAM words and 204 trace rows per step. The cold create took 14.94 s with the package already on disk. The warm create took 367 ms from before capture through first verification. The lifetime peak physical footprint was 9.38 GiB. The submitted proof was 77,698 bytes and the transaction 77,947 bytes. A fresh ledger process verified the exported transaction.

DR-038's 28-word run carry changed the proof's bytes, so the runner pins them again. At ProtogaLattice `aea2997e`, `compare.py --runs 2 --key-cache-mib 896` ran the automatic profile on the same machine, with the same geometry. Its warm creates took 358 and 349 ms, median 353 ms. The cold create took 14.92 s, 14.28 s of it setup, and the lifetime peak was 9.36 GiB. The submitted proof was 77,749 bytes and the transaction 77,998, 51 bytes more than before. A fresh ledger process verified the exported transaction (measured 2026-12-08). One Small-profile create gave a proof of 84,084 bytes and a transaction of 84,333, 17 bytes more.

## Automatic versus Small on a live create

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

## Historical Medium results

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

## Verification

The runner checks the transaction commitment, roots and public statement across all captures. ProtogaLattice returns one jointly compressed proof. The pinned SuperNeo adapter bundles two WASM proofs and one interleaving proof in one transaction call.

The runner saves the public ProtogaLattice transaction as `create-transaction.cbor`. A fresh ledger process verifies those bytes without a prepared prover key and writes its receipt to `public-verification.log`. The Small integration test also checks that the ledger rejects altered claims.

```sh
cargo test --locked --release -p starstream-ledger --features pgl-proving --test proving \
  live_create::benchmark_live_pgl_create -- --ignored --exact --nocapture
```
