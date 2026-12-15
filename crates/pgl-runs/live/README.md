# Prove a Starstream create from its live trace

The Starstream ledger can pass a captured create directly to ProtogaLattice. The ledger uses the coordinator, UTXO and interleaving runs from one transaction. It builds the selected WASM and interleaving circuits from trusted application definitions and reuses their setup across transactions. The verifier rebuilds the WASM programs, initial states and public statement from the ledger. The proof carries the interleaving method dictionary. The Small profile fits each of the two WASM runs in one segment. ProtogaLattice compresses those runs and the interleaving run into one joint proof.

## How the runner gets Starstream

Starstream pins an official Nightstream commit in `nightstream.rev`. For a standalone Starstream checkout, run `./scripts/fetch-nightstream` to install that revision in `.deps/nightstream` before building.

The benchmark runner checks out its pinned Starstream commit in `target/live-starstream/Starstream` and links that checkout’s `.deps/nightstream` to the Nightstream tree under test. This lets the runner measure local Nightstream changes. It refuses a fetched Starstream checkout with local modifications.

- Pass `--starstream-repo` to fetch from another repository or a local clone.
- Pass `--starstream-rev` to check out another commit.
- Pass `--starstream DIR` to measure an existing checkout as it is. Run the benchmark from the Nightstream checkout at `DIR/.deps/nightstream`, or link that path to the Nightstream checkout under test.

`measurements.json` records the Starstream repository and commit, the ProtogaLattice commit, and whether either checkout had local modifications.

## Prepare the circuit packages

The compact lane package ships with ProtogaLattice. Both modes use the interleaving memory package. The runner sizes the WASM circuit automatically by default and generates that package itself. The fixed Small benchmark, selected with `--profile small`, also uses the Small WASM memory package. Use the [segmented emitter](https://github.com/LFDT-Nightstream/Nightstream/blob/b7ebe191b4124cd31d50e1cf1eea7e88e7d42e47c87100631255f744a3a5de7d/formal/) at `b7ebe191`. The current whole-run packages have a different memory layout. From a full checkout, extract the emitter into a separate directory and build it once.

```sh
emitter_dir="$PWD/target/segmented-emitter"
mkdir -p "$emitter_dir"
git archive b7ebe191b4124cd31d50e1cf1eea7e88e7d42e47c87100631255f744a3a5de7d formal | tar -x -C "$emitter_dir"
(cd "$emitter_dir/formal" && lake build pgl-memory-package)
export PGL_LIVE_MEMORY_EMITTER="$emitter_dir/formal/.lake/build/bin/pgl-memory-package"
export PGL_LIVE_FPRIME="$PWD/vectors/lane_package_v2"
export PGL_LIVE_SMALL="$PWD/target/live-packages/small"
export PGL_LIVE_INTERLEAVING="$PWD/target/live-packages/interleaving"
mkdir -p "$PGL_LIVE_SMALL" "$PGL_LIVE_INTERLEAVING"
"$PGL_LIVE_MEMORY_EMITTER" small 47 "$PGL_LIVE_SMALL" 1
"$PGL_LIVE_MEMORY_EMITTER" interleaving 37 "$PGL_LIVE_INTERLEAVING"
```

Small has room for 128 entries in the WASM program’s host event table. Each WASM step holds 512 trace rows. Small uses one step per segment and admits up to 19 segments, or 9,728 trace rows per WASM run. Each WASM run in this create uses one segment and one IVC step. Each measured proof captures a fresh transaction. The package hashes are in [the circuit manifest](https://github.com/LFDT-Nightstream/Nightstream/blob/b7ebe191b4124cd31d50e1cf1eea7e88e7d42e47c87100631255f744a3a5de7d/vectors/memory_package/blocks.json).

Small retains its existing wire tag. Provers and verifiers must use matching circuit packages. Keep the matching software and package when verifying proofs produced with the previous Small geometry.

## Automatic WASM memory sizing

By default the runner sizes the WASM circuit from the program preloads and the active memory accesses of the captured transaction. Pass `--profile small` for the fixed Small circuit. Build the pinned emitter as shown above. Set `PGL_LIVE_FPRIME` and `PGL_LIVE_INTERLEAVING` as above. Automatic can generate its own WASM packages.

```sh
python3 crates/pgl-runs/live/compare.py /tmp/create-auto
```

The runner defaults to the emitter in `target/segmented-emitter/formal/.lake/build/bin` and an `automatic` cache beside the interleaving package. Set `PGL_LIVE_MEMORY_EMITTER` or `PGL_LIVE_AUTOMATIC_DIR` to override those locations. Keep the emitter and cache under operator control. The first create for a new geometry includes package generation. Subsequent creates can load that package from disk. Consecutive creates with the same circuit also reuse its prepared setup in memory.

Rust provers default to Automatic. The default cache is the `automatic` directory beside the interleaving package. A prover can populate it with the pinned `pgl-memory-package` emitter on its trusted `PATH`. To override those locations:

```rust
prover.configure_wasm_packages(cache, emitter);
```

Use `prover.set_wasm_profile(WasmProfile::Small)?` to switch the same prover to Small. A named profile must fit every captured WASM run. `WasmProfile::Smallest` explicitly selects the smallest fitting named circuit for each run. With `WasmProfile::Automatic`, the transaction’s WASM runs share one set of region widths, large enough for all their programs and accesses. The longest trace determines the row capacity up to 512 rows per step. Each specialized segment has one step. If the transaction exceeds the supported specialized geometry, each WASM run uses its fitting named profile. The interleaving circuit keeps its configured geometry. The proof discloses the selected widths and row and segment capacities.

By default, the verifier requires packages installed in the trusted cache. Calling `configure_wasm_packages` explicitly allows generation on a verifier cache miss. The proof identifies the circuit to verify. The verifier reconstructs the programs from the ledger and checks the proof against its local circuit. On a package miss it can run its trusted emitter in temporary storage. To restrict a verifier to provisioned packages, call `require_installed_verifier_packages()` after configuring the package locations.

To time automatic against Small, set `PGL_LIVE_SMALL` and add `--against-small`. The runner starts a second process for Small and alternates which process takes each warm create first. It compares their public statements, roots and transaction commitments, and verifies each exported transaction in a fresh ledger process. The timing records include the cold create and the time spent selecting the geometry.

## Run the benchmark

From the ProtogaLattice root, run the benchmark. Use Python 3.9 or newer and an unused output directory.

```sh
python3 crates/pgl-runs/live/compare.py /tmp/create-pgl --runs 2
```

The runner gives ProtogaLattice 896 MiB for prepared public-key columns. Beyond that prefix, each worker reads eight columns of a public row at a time and uses them for the independently masked WASM commitments. Use `--key-cache-mib 8192` to reproduce the previous full-cache configuration, or `--key-cache-mib 0` to retain no prepared columns between creates. The runner records the requested budget and actual prepared payload in `measurements.json`. Applications can set the budget with `CreateContext::prepare_commitment_key` in bytes.

On Apple Silicon, use the M5 Ultra preset to reproduce the native benchmark. The runner checks that each capture opens one witness commitment for the three one-step runs. It loads the [M5 Ultra settings](m5-ultra.json). The fresh ledger verifier runs on the CPU.

```sh
python3 crates/pgl-runs/live/compare.py /tmp/create-pgl-m5 --pgl-preset m5-ultra
```

The runner builds Starstream's `proving` integration test as a native thin-LTO release executable. Cargo keeps the build in the Starstream checkout's `target/` between runs. Use `--binary` to supply an existing test executable built with the `proving` feature.

Set `PGL_OVERLAP_FRESH_CLAIMS=1` to compute each CPU run's final claims while the next run proves its fresh sum-check. Compare both elapsed time and peak memory when enabling this option.

The default preset accepts individual tuning variables, including `PGL_METAL_KEY_FOLD=1` for public-key folding on a supported Apple GPU. The M5 Ultra preset supplies its own tuning variables. The runner records the preset and its settings in `measurements.json`.

The runner starts the prover once, verifies its cold create and retains its setup. It then runs one warm transaction at a time. Each `through_first_verify_ns` sample starts before live trace capture and ends after the first verification, including verifier-input preparation. Full ledger verification and the serialization checks follow that interval. The output directory contains the raw logs and `measurements.json` with the median, range, individual warm timings, measurement order, executable SHA-256, host, revisions, key budget and sample count. On macOS, peak physical footprint includes setup and every transaction in that process. On Linux, GNU time reports lifetime peak RSS. Compare peaks on the same OS using the same metric.

The M5 preset checks external CPU use before releasing each capture. It waits for two consecutive samples at or below three cores, up to 15 seconds, then records the wait and CPU use in `measurements.json`. This wait is outside the timed interval.

If the slower of two warm samples exceeds the faster by more than 10%, run one more sample with `--runs 1` in a new directory. Report all three samples and the larger lifetime peak.

## Automatic create with the compact package

On the same host, the code of this repository's first commit gave the following result with Starstream `dd77197`, the default preset, the compact lane package and an 896 MiB prepared-key budget. The record names its development revision, `6d35887a`. Automatic chose 4,096 ROM words and 128 RAM words, as in the comparison below.

| Preset | Backend | Warm samples | Median | Range | Peak |
| --- | --- | ---: | ---: | ---: | ---: |
| Default | PGL automatic | 2 | 341 ms | 338–345 ms | 9.50 GiB |

Joint compression took 250 ms and 254 ms, against 378 ms and 435 ms in the comparison below, which ran at `2f7a0828` with v1's lane package. The submitted proof was 76,173 bytes and the transaction 76,422 bytes. A fresh ledger process verified the exported transaction. The cold create took 41.3 s. The [measurements](automatic-create/compact/measurements.json) include every timed sample, the host, the revisions and the executable digest.

## Automatic versus Small on a live create

On a shared 30-core Apple M5 Ultra with 96 GiB and a 896 MiB prepared-key budget, automatic chose 4,096 ROM words, 128 RAM words and 204 trace rows per step. Small used 8,192 words, 1,024 words and 512 rows, respectively. Each sample captured a fresh `authorized_amount.create()`. Times run from before capture through first verification. The peak is the largest process-lifetime physical footprint across the sampled processes, including cold setup.

| Preset | Mode | Warm samples | Median | Range | Peak |
| --- | --- | ---: | ---: | ---: | ---: |
| Default | Automatic | 2 | 527 ms | 502–553 ms | 10.11 GiB |
| Default | Small | 2 | 768 ms | 742–794 ms | 10.95 GiB |
| M5 Ultra | Automatic | 3 | 551 ms | 548–667 ms | 10.02 GiB |
| M5 Ultra | Small | 3 | 956 ms | 596–2,121 ms | 11.92 GiB |

With the default preset, sizing took 8.6 ms median for automatic and 8.9 ms for Small. Joint compression took 406 ms and 615 ms respectively. The submitted proofs were 77,173 and 84,259 bytes with v1's lane package. The compact package gives 76,173 and 82,534 bytes. A fresh ledger process verified each exported transaction.

On the M5 Ultra preset, the first automatic create with an empty disk cache took 49.1 s, including about 32 s to emit the package. In a fresh process with the package on disk it took 15.9 s. Small started with its installed package and took 24.9–25.7 s across the two cold starts. The host was shared and Small's warm times varied substantially. The [measurements](automatic-create/measurements.json) include every timed sample, the dispatch order, host, revisions and executable digest.

These runs used the Starstream adapter patch that this repository no longer holds, so they also timed the Nightstream backend that Starstream has since deleted. On the M5 Ultra preset, Nightstream Small on Metal measured 3,494 ms median (1,628–3,854 ms) and 12.08 GiB peak over 3 warm samples. Both ProtogaLattice modes and Nightstream produced the same transaction commitment, roots and public statement.

## Historical Medium results

These results come from the comparison with Nightstream that the runner no longer makes.

On a shared 30-core Apple M5 Ultra with 96 GiB, eight alternating pairs at ProtogaLattice `33a998e`, Starstream `21e9845` and Nightstream `ef07bd4ab` gave the following results. ProtogaLattice used its default CPU public-key fold. The warm timings include capture and first verification, and the peak includes cold setup.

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

The runner checks the transaction commitment, roots and public statement across all captures. ProtogaLattice returns one jointly compressed proof.

The runner saves the public ProtogaLattice transaction as `create-transaction.cbor`. A fresh ledger process verifies those bytes without a prepared prover key and writes its receipt to `public-verification.log`. The Small integration test also checks that the ledger rejects altered claims. Run it in the Starstream checkout, `target/live-starstream/Starstream`, with the package variables set.

```sh
cargo test --locked --release -p starstream-ledger --features proving --test proving \
  live_create::benchmark_live_pgl_create -- --ignored --exact --nocapture
```
