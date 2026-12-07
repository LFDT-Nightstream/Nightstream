# Check every claim

CI runs each command below (`.github/workflows/`). You need these tools:

- Python 3.12 or later. The checkers use only the standard library.
- Rust 1.99.1 with clippy and the `wasm32-unknown-unknown` and `wasm32v1-none` targets. It is
  also the workspace's minimum, Akita's (DR-028). The first build fetches Akita and Jolt from
  GitHub at the revisions `Cargo.lock` holds.
- A C compiler and linker, `cc`, which Rust's build scripts link with.
- elan, which installs the Lean toolchain that `formal/lean-toolchain` names.

The times below were measured on one Apple M5 Pro, on 2026-10-31 unless a time gives its own
date.

1. Check the committed vectors against the Python implementations. From `formal/`:

   ```bash
   python3 ../vectors/manifest.py
   python3 ../vectors/rq_check.py
   python3 ../vectors/golden_check.py
   python3 ../vectors/lane_fs_check.py
   python3 ../vectors/lane_run_check.py
   python3 ../vectors/lane_golden_check.py
   python3 ../vectors/circuit_check.py
   python3 ../vectors/lane_package_check.py
   cargo run --release -p protogalattice --example ivc_vectors
   python3 ../vectors/ivc_check.py
   cargo run --release -p protogalattice --example compressed_vectors
   python3 ../vectors/compressed_check.py
   ```

   The repository holds no final proof for `ivc_check.py`. The cargo command writes it to
   `vectors/ivc/final_v1.bin`, which git ignores, and `ivc_check.py` first checks it against the
   length and SHA-256 that `vectors/ivc/ivc_v1.json` records. The cargo command proves a run of 64
   steps in one slot on the lane cube, and `ivc_check.py`, the second IVC verifier, recomputes the
   final check at `2^19`. The cargo command took 14 seconds and `ivc_check.py` 40 (measured
   2026-11-23, one run each, at DR-033's `2^19`).

   CI runs `compressed_check.py` on the committed `vectors/compressed/` and does not run their
   emitter, `examples/compressed_vectors.rs`, which commits v1's key polynomial. The emitter took
   56.2 s at a peak footprint of 43.4 GB (measured 2026-11-23, once, at a load average of 16 to
   21).

2. Run the paper's numeric checks. From the repository root:

   ```bash
   python3 paper/checks/build_errata.py --check
   python3 paper/checks/errata_examples.py
   python3 paper/checks/table5_fit.py
   python3 paper/checks/author_points.py
   python3 paper/checks/range_options.py
   python3 paper/checks/poseidon2_params.py
   python3 paper/checks/recursion_costs.py
   python3 paper/checks/field_embedding.py
   python3 paper/checks/msis_cost.py
   python3 paper/checks/v1_security.py
   python3 paper/checks/merged_costs.py
   python3 paper/checks/step_security.py
   python3 paper/checks/hybrid_costs.py
   ```

   The first twelve commands take about 27 seconds together, and `hybrid_costs.py` takes 0.04 s
   (measured 2026-11-22). They check v1's step, DR-030's step on the lane cube at κ = 17 and
   `2^19`, against Lean's `vectors/params/v1.json` (`SPEC.md` section 3). Without the pinned paper,
   `build_errata.py --check` checks `paper/errata.md` only. See "What this repository cannot
   reproduce" below.

3. Run the static Lean gates, which need no build. From `formal/`:

   ```bash
   bash scripts/check.sh
   ```

4. Build the Lean development and check every target. From `formal/`:

   ```bash
   lake exe cache get
   lake build --wfail
   python3 scripts/status.py --self-test
   python3 scripts/status.py --check
   python3 scripts/doc_names.py
   ```

   `lake exe cache get` downloads Mathlib's compiled files, and `lake build` does not check them
   again (`TRUST.md` section 2). From an empty `formal/.lake`, with Mathlib's archives already
   downloaded, the first two commands took about 3.5 minutes. `doc_names.py` took 6 minutes.

5. Regenerate the vectors from Lean, and check that they equal the committed files. From
   `formal/`, run the commands under "Regenerate the files" in `vectors/README.md`. The last
   one, `python3 ../vectors/manifest.py`, fails if any file changed.

6. Build and test the Rust. From the repository root:

   ```bash
   cargo fetch --locked
   cargo test --offline --workspace
   cargo clippy --offline --workspace --all-targets -- -D warnings
   cargo check --offline -p protogalattice --no-default-features --target wasm32-unknown-unknown
   cargo check --offline -p protogalattice --no-default-features --target wasm32v1-none
   cargo check --offline -p protogalattice --no-default-features --features compress
   ```

   The last command builds a node's verifier, with the compression and without the prover.
   On 2026-11-23, after DR-033 and Starstream's feature units F1 to F5, `cargo test` gave 159
   passed, 0 failed and 29 ignored (measured). One of the ignored tests rebuilds the pinned
   verification key of v1's compression, which commits the key polynomial of 30 variables at
   v1's key of `2^19` ring elements, and verifies one opening under it, in 2.75 s (measured
   2026-11-23, `crates/DESIGN.md`):

   ```bash
   cargo test --offline --release -p protogalattice --lib the_production_pinned_key -- --ignored
   ```

   Two more ignored tests prove runs of `F'` at `2^19`, one run of the reference application and
   then three runs of three applications, compress them with v1's key into one compressed final
   proof, write its bytes, read them back and verify them as a node does:

   ```bash
   cargo test --offline --release -p protogalattice --lib compress_final_v1 -- --ignored --nocapture
   ```

   On 2026-11-23, at DR-033's `2^19` (item 5) and without the last fold (item 6), one run of the
   reference application compressed in 3.16 s to 118,124 bytes and the three runs in 4.83 s to
   174,746 bytes (174,734 since the Akita rows that PR #74's review added, measured with the example), verified in 0.03 to 0.07 s, the three tests in 24 s at a 1-minute load of 7 to 8
   (measured once). The transaction example below runs the same flow at v1.

   The transaction example runs DR-029's flow as two processes. The client proves three runs of
   three applications at `2^19`, compresses each run alone and the three together, and writes the
   bytes, the verification key and the runs' statements to a directory. The node reads them in a
   fresh process, builds each run's key from Lean's package and its own copy of the circuit, and
   verifies each proof. `check.py` runs both, then flips one byte of the shared proof in a copy of
   the directory and checks that the node rejects that proof alone:

   ```bash
   cargo run --release -p protogalattice --example transaction -- prove <dir>
   cargo run --release -p protogalattice --example transaction -- verify <dir>
   python3 crates/protogalattice/examples/transaction/check.py
   ```

   On 2026-11-23 at 3dfcc66's configuration, `2^19` and no last fold (DR-033's items 5 and 6),
   measured three times on an Apple M5 Pro at 1-minute loads of 1.8 to 8.1, the client took 25.5
   to 26.8 s at a peak footprint of 20.0 to 20.1 GB and a maximum resident set of 16.5 to
   17.4 GB. The prover key took 1.4 to 2.2 s, each run's setup 2.3 to 2.4 s, its proving 0.04 to
   0.41 s for one to three steps, and its compression alone 1.8 to 4.0 s, to 97,129 bytes for the
   run of one step, which has no running claim, and 118,073 and 118,152 for the others. The three
   runs compressed together in 6.4 to 7.0 s, to 174,734 bytes against 333,354 for the three
   alone. The node built the three runs' keys in 6.8 to 7.3 s and verified the shared proof in 77
   to 84 ms and each run's own proof in 22 to 40 ms, at a peak footprint of 0.96 GB
   (`crates/DESIGN.md`).

   CI also checks that the workspace builds with its minimum Rust version:

   ```bash
   RUSTUP_TOOLCHAIN=1.99.1 cargo check --locked --workspace --all-targets
   ```

7. Check the dependency list, and run the timing test on a quiet machine. From the repository
   root:

   ```bash
   cargo deny check
   cargo test --offline -p protogalattice --release -- --ignored --nocapture ct_timing
   ```

   `cargo deny check` needs cargo-deny 0.20.2. The timing test times the lane prover's kernels
   (`tests::ct_timing::ct_timing_lane_prover`). It has run only as two smoke runs on a loaded machine, and a full
   run takes about 6.2 minutes after its build (computed, `crates/DESIGN.md`). Before DR-030 it
   took 5 minutes 9 seconds and failed in some runs even with DIT on (`AUDIT.md`, known issue 4).
   The probes that located that failure are in `timing/`. From there, `cargo run --release -- all`
   reruns them in about 10 minutes.

CI fuzzes each target for 60 seconds on every push and for 10 minutes nightly (`fuzz/README.md`,
"What CI runs"). That README gives the commands for longer runs, which need nightly Rust and
cargo-fuzz.

## What this repository cannot reproduce

- **The pinned paper.** `paper/errata.py` pins the SHA-256 of a Markdown copy of ePrint 2026/1317
  at `docs/ProtogaLattice-Lattice-based-Algebraic-Folding_2026-1317.md`, and git does not track
  `docs/`. The line numbers in `paper/errata.md`, `SPEC.md` section 7 and the decision records
  refer to that copy. CI has no copy, so CI never checks the pin or that the errata's edits apply.
  `AUDIT.md` lists how an auditor gets the copy as an open decision. With the copy in `docs/`, run
  `python3 paper/checks/build_errata.py` once, which writes the corrected copy and the patch that
  git ignores, and then run it with `--check`.
- **The lattice estimator's run.** `paper/checks/msis_estimates.py` needs Sage and the estimator,
  at the versions that `paper/checks/msis_estimates.json` records. CI checks the same figures
  through `msis_cost.py`, which agrees with that run to 0.01 bit.
