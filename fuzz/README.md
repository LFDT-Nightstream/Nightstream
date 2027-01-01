# How to fuzz the verifier's decoders

This crate holds one [cargo-fuzz](https://github.com/rust-fuzz/cargo-fuzz) target for each function that reads untrusted bytes on the verifier path. Each target builds `protogalattice` without default features and with `compress`, which is a node's verifier build (`--no-default-features --features compress`): no prover, no backend, no secret types. `compress` brings `std`, so the verifier's sums run on threads, as a node's do.

| Target | Entry point | After a successful decode |
|---|---|---|
| `verifier_key` | `LaneKey::from_bytes`, wire kind 11 | asserts that `to_bytes` gives the input back, then runs `LaneAccumulator::initial` and `verify_lane` on an all-zero bundle of the key's sizes |
| `accumulator` | `LaneAccumulator::from_bytes` under the fixture key, wire kind 12 | asserts the round trip, then runs `verify_lane` on the fixture bundle at the decoded index |
| `commitment` | `Commitment::from_bytes` under the fixture key | asserts the round trip |
| `step_bundle` | `LaneBundle::from_bytes` under the fixture key, wire kind 13 | asserts the round trip, then runs `verify_lane` from the fixture's first accumulator and first input state |
| `package` | `Package::from_bytes`, Lean's package for the step circuit on the lane cube (DR-018, DR-030) | asserts that the CCS re-encodes to its bytes, then runs `Package::assignment` on zero inputs. The input is the input column count (LE2), the CCS's length (LE4), the CCS, then the witness program. |
| `assembly` | `Package::from_bytes`, then `LaneAssembly::new` with a small block of the package's state width (DR-018, DR-030) | asserts that the assembled CCS has the package's words and three per block cell and reads back from them. The input is `package`'s. |
| `final_proof` | `LaneFinalProof::from_bytes` under the IVC fixture's key, wire kind 14 | asserts the round trip, then runs `verify_lane_ivc` for `n` steps from the IVC fixture's `z0` back to `z0`. No final proof of the fixture's run shows that, so `verify_lane_ivc` stops at the output hash unless an input finds a preimage. The final check on the run's own statement is not reached: on the vector's final proof it timed out at 12 s in this build, past CI's 10 s an input (measured). The target covers the decoding, the step count and the state hash. The lane step verifier at v1 is fuzzed by `compressed_final_proof`, and on the small run by `accumulator` and `step_bundle`. The input is `n` (LE4), then the final proof's first bytes. The fixture's final proof is 32,657,525 bytes, and libFuzzer's inputs stay under 1 MiB, so the target completes a shorter input from the fixture's final proof, past the input's end. An input therefore reaches the decoder at the vector's length or longer. |
| `compressed_final_proof` | `CompressedFinalProof::from_bytes` for `k` runs under the IVC fixture's key, wire kind 15 (DR-028, DR-030's unit H6d) | asserts the round trip, then runs `verify_lane_ivc_compressed` under v1's pinned verification key. Each run is the IVC fixture's statement with `n` steps. The seed is the compressed final proof of the fixture's run, and it verifies, so a mutation reaches any check: the decoding of the last folds, of the named values and of Akita's commitments, which must be canonical; each run's output hash and lane step verifier; and the argument, its rounds and Akita's opening. The input is `k` (one byte), `n` (LE4), then the proof. |

The fixture is the run `state_three_steps` in `vectors/lane_run/run.json` (κ = 2, m = 4, w = 1, three steps), with its key from its application's summary, its profile and its pp. `src/lib.rs` builds the fixture through `pgl-testvec`, so a vector file that does not match `vectors/MANIFEST.sha256` stops the target.

The IVC fixture is v1's: Lean's `F'` on the lane cube (`vectors/lane_package/`, `2^25` rows and `2^17` columns, κ = 17), with the reference block (`circuits::chain`) attached, under the seed of `vectors/ivc/ivc_v1.json`. Its statement and final proof are that vector's run of 64 steps, `final_v1.bin`, whose SHA-256 the JSON pins. It is the key of an assembly, since `verify_lane_ivc` and `LaneFinalProof::from_bytes` take no other key. In this build (`--no-default-features --features compress`, address sanitizer) it takes 27 s and a peak resident set of 920 MB (measured, 2026-11-22). The two IVC targets build it in libFuzzer's initialization, before the 10 s timeout starts. Its peak counts toward the 2 GiB RSS limit.

The crate has its own empty `[workspace]` table. It is not a member of the root workspace, and it does not change the root `Cargo.lock`.

## What CI runs

The `fuzz` job in `.github/workflows/rust.yml` runs on every push, and nightly on the default branch. It checks that this crate's `Cargo.lock` is current, replays every directory of `regressions/`, writes the seed corpus, and fuzzes each target from it: 60 seconds a target on a push, 10 minutes nightly. Each target runs as one process, not in fork mode, so the first crash, out-of-memory input or timeout stops the job and fails it. The job then uploads `artifacts/` as `fuzz-artifacts-<shard>`, and the steps under "Reproduce and minimize a failing input" apply to it. Every run starts from the seeds: no corpus carries over between runs.

Run every command below from the `fuzz/` directory.

## Install the tools

1. Install the nightly toolchain that the commands use:

	```sh
	rustup toolchain install nightly-2026-09-17
	```

2. Install cargo-fuzz:

	```sh
	cargo install cargo-fuzz --locked
	```

## Build the seed corpus

The seed corpus gives libFuzzer valid encodings to mutate, so mutations reach past the header and the length checks. Write the corpus from the vectors:

```sh
cargo run --release --example seed_corpus
```

The command writes `corpus/<target>/seed-<name>` for every target and prints each file's size. It asserts that every seed decodes and round-trips, and that the two IVC seeds verify for the fixture's run. The seeds are:

- `verifier_key`: the verifier keys of `bits_three_steps`, `cube_two_steps`, `state_three_steps`, the golden `poseidon2_three_steps` of `lane_golden/`, and v1's, the IVC fixture's.
- `accumulator`: the fixture's accumulator before each step, and after the last step.
- `commitment` and `step_bundle`: each step's fresh commitment and bundle.
- `package`: an empty program, one using every expression tag, and a Poseidon2 trace, each on a small CCS on the lane cube.
- `assembly`: `package`'s seeds, and a package on the lane cube of state width 2 whose slot holds the state, to which the block attaches.
- `final_proof`: `n = 64`, then `vectors/ivc/final_v1.bin` up to its witness, 30,837 bytes. The target completes it to the vector's final proof.
- `compressed_final_proof`: one run of 64 steps, then `vectors/compressed/final_v1.bin`, the compressed final proof of the same run.

The command is safe to run again. It overwrites its own files and keeps the inputs that libFuzzer added.

## Run one target

To run a target for 10 minutes with a 1 GiB allocation limit, in fork mode with three workers, enter:

```sh
cargo +nightly-2026-09-17 fuzz run verifier_key -- \
	-fork=3 -ignore_crashes=1 -ignore_ooms=1 -ignore_timeouts=1 \
	-malloc_limit_mb=1024 -rss_limit_mb=2048 -timeout=10 -max_total_time=600
```

Replace `verifier_key` with any target name from the table. To stop after 10^6 executions instead, add `-runs=1000000`.

- `-malloc_limit_mb=1024` turns any single allocation above 1 GiB into a saved `oom-*` input. An allocation above the address sanitizer's 1 TiB maximum is saved as a `crash-*` input instead.
- Fork mode with the `-ignore_*` flags keeps fuzzing after a crash, an out-of-memory error or a timeout. `verifier_key` skips the step verifier for keys whose state width exceeds 2^16 or whose proof exceeds 16 MiB, because the state and bundle it builds for them are its own allocations, not the product's.
- cargo-fuzz builds with the address sanitizer and with debug assertions, so integer overflow panics.

libFuzzer adds the new inputs it finds to `corpus/<target>/`. It saves each failing input to `artifacts/<target>/`, named `crash-*`, `oom-*`, `timeout-*` or `slow-unit-*`. Git ignores `target/`, `corpus/`, `artifacts/` and `coverage/` (see `.gitignore`).

## Reproduce and minimize a failing input

1. To see the panic message or the allocation's stack trace, run the target on the input alone:

	```sh
	cargo +nightly-2026-09-17 fuzz run verifier_key artifacts/verifier_key/<file> -- -malloc_limit_mb=1024 -rss_limit_mb=2048
	```

2. To shrink the input, enter:

	```sh
	cargo +nightly-2026-09-17 fuzz tmin verifier_key artifacts/verifier_key/<file> -- -malloc_limit_mb=1024 -rss_limit_mb=2048 -runs=1000
	```

	cargo-fuzz writes the result to `artifacts/verifier_key/minimized-from-<hash>`.

3. To print an input as hex, enter `xxd -p <file> | tr -d '\n'`.

## Group failing inputs by root cause

A long `verifier_key` run saves many inputs with one cause. To replay every saved input of a target and print its error and innermost frame, enter:

```sh
./triage.sh verifier_key
```

Each output line holds the file name, the libFuzzer or sanitizer error, and the innermost frame in `protogalattice`, a `pgl_*` crate or the target itself. The script skips `alloc` frames. A frame of `verifier_key::_::__libfuzzer_sys_run` is an allocation that the target made. An input that timed out under fork-mode load replays as `ok` when it finishes in under 10 seconds alone. To triage another directory, pass it as the second argument, for example `./triage.sh verifier_key regressions/verifier_key`.

## Replay the regression inputs

`regressions/<target>/` holds the minimized inputs of past findings. Every input in it passes now, and a change that makes one fail again has brought its finding back.

The three inputs in `regressions/verifier_key/` are the smallest valid lane key (89 bytes: ℓ₁ = 1, ℓz = 1, one matrix, one term, w = 0), wire kind 11, with one profile field changed. They carry over three findings of the step key's decoder before the lane step, whose inputs were the 85-byte stacked key, kind 1, with the same fields changed. Until `StepShape::new` bounded κ and b by v1's profile on 2026-10-31, each made the decoder allocate:

- `kappa-max` sets κ = 2^32 − 1. `VerifierKey::from_bytes` requested 1,443,109,011,120 bytes in `AccInstance::zero`.
- `b-max` sets b = 2^32 − 1. `VerifierKey::from_bytes` requested 137,438,953,440 bytes in `record_step`.
- `kappa-2p21` sets κ = 2^21. `VerifierKey::from_bytes` succeeded, and `Accumulator::initial` then requested 1,409,286,144 bytes in `AccInstance::words`.

The input in `regressions/assembly/` is the `assembly` target's `state` seed with its CCS's first two words set to `2^30` rows and `2^24` columns, found on 2026-11-22 when the targets moved to the lane cube. `LaneAssembly::new` took it as a lane cube of `2^24` ring elements, and v1's layout requested 1,375,731,712 bytes in `Layout::by_element`, since replaced by `Layout::from_spans` (measured). `LaneAssembly::new` now refuses a lane cube above v1's elements, `2^19` since DR-033's item 5 (`AssemblyError::Cube`).

`LaneKey::from_bytes` refuses all three, since `StepShape::new` bounds κ by v1's 17 and b by v1's profile.

To replay the inputs, enter:

```sh
cargo +nightly-2026-09-17 fuzz run verifier_key regressions/verifier_key -- -runs=0 -malloc_limit_mb=1024 -rss_limit_mb=2048 -timeout=10
```

libFuzzer stops at the first failing input. To check the inputs one by one, pass a single file instead of the directory.
