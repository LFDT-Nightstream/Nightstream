# Verify Nightstream

Run the checks for the part you changed. Start in the repository root. The [Rust](.github/workflows/rust.yml), [Lean](.github/workflows/lean.yml) and [paper](.github/workflows/paper.yml) workflows give the complete CI commands, including platform-specific jobs.

## Rust

Install rustup and a C compiler and linker. [rust-toolchain.toml](rust-toolchain.toml) selects Rust, Clippy and both WebAssembly targets. The first build fetches Git dependencies pinned in [Cargo.lock](Cargo.lock).

```sh
cargo test --locked --workspace
cargo clippy --locked --workspace --all-targets -- -D warnings
```

For code shared by the prover and verifier, also build the verifier alone. The WebAssembly targets omit compression. The native build below includes it.

```sh
cargo check --locked -p protogalattice --no-default-features --target wasm32-unknown-unknown
cargo check --locked -p protogalattice --no-default-features --target wasm32v1-none
cargo check --locked -p protogalattice --no-default-features --features compress
```

The workspace tests skip the expensive prover cases. Run the relevant cases in release mode. Serialize large proofs to limit peak memory.

```sh
cargo test --locked --release -p protogalattice --lib the_production_pinned_key -- --ignored
cargo test --locked --release -p protogalattice --lib compress_final_v1 -- --ignored --test-threads=1
```

The [Rust workflow](.github/workflows/rust.yml) also covers checkpoint recovery, the separate frontend workspace and dependencies. See the [fuzzing guide](fuzz/README.md) for decoder tests.

### Timing tests

Nightly and manual runs of `ct-timing` build the [timing tests](crates/protogalattice/src/tests/ct_timing.rs) in release mode and run them one at a time. Each job gets a fresh GitHub-hosted ARM64 VM. The physical host can still be shared. Use a quiet machine for local runs.

The push `release` job runs only `identical_sort_control` from this suite. The control also runs in `ct-timing`. Both groups sort the same fixed array of 256 integers. The control reports its result separately. It cannot pass or fail the kernel tests. Each kernel test still requires a finite `|t| < 4.5` for every sample group, including the full set.

Check the job log for [host snapshots](.github/timing-host.sh) before and after the test command, even when it fails. They show the OS, CPU, load, idle percentage, frequency and temperature where available. The median in each test report covers warm-up calls only.

## Lean statements and proofs

Install [elan](https://github.com/leanprover/elan) and Python 3.12 or later. The static checks include the specification pins and generated module index. The build checks the Lean development and its tests.

```sh
cd formal
bash scripts/check.sh
lake exe cache get
lake build --wfail
lake env lean tests/Meta/PremiseCensus.lean
python3 scripts/status.py --self-test
python3 scripts/status.py --check
python3 scripts/doc_names.py
```

For the ordered circuit, run the [generated source and proof checks](tools/joint/README.md). The [Starstream bridge checks](tools/starstream-bridge/README.md) cover the frontend.

The cache supplies compiled Mathlib files. See [what the build trusts](TRUST.md#2-mathlib-and-the-build-cache). If a target changes, inspect its statement and hypotheses before regenerating [the status report](formal/STATUS.md). A matching fingerprint tracks the definitions behind the statement. It cannot tell you whether the statement captures the intended behavior.

## Test vectors

With Python 3.12 or later, check the files against the manifest and replay a family with its independent checker. For example, from the repository root run

```sh
python3 vectors/manifest.py
python3 vectors/lane_fs_check.py
```

The [vector guide](vectors/README.md#regenerate-the-files) pairs each emitter with its checker. Generate the uncompressed proof locally and [move it out of the vector tree](vectors/README.md#regenerate-the-files) before checking the manifest again. The compressed proof is committed, so checking it does not require running the compression prover.

## What this repository cannot reproduce

- **Paper text.** [The errata source](paper/errata.py) pins a local Markdown copy of ePrint 2026/1317 at `docs/ProtogaLattice-Lattice-based-Algebraic-Folding_2026-1317.md`. Paper line numbers refer to that copy. Without it, `python3 paper/checks/build_errata.py --check` checks [the errata](paper/errata.md) only. With it, run the command without `--check` to generate the corrected copy and patch, then check them.
- **External estimates.** The original estimator run needs Sage and the software revisions recorded with [the results](paper/checks/msis_estimates.json). The [paper workflow](.github/workflows/paper.yml) checks the recorded data. [TRUST.md](TRUST.md#5-numbers-computed-outside-lean) distinguishes these calculations from kernel-checked results.
