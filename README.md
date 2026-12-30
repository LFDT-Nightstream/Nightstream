# Nightstream

Nightstream is a lattice-based proof system for virtual machines. Its Rust prover [folds successive steps](SPEC.md#how-a-run-becomes-a-proof) into a running claim so a verifier can check the result without replaying the program.

In the [Starstream benchmark](#benchmark-a-starstream-transaction), one smart contract call runs two WebAssembly coroutines. Nightstream gives the ledger **one compressed proof** covering both executions and the order of their interactions.

> [!WARNING]
> Research software. Do not use in production. Nightstream has had no independent audit. The deployed verifier’s [100-bit soundness target](SPEC.md#1-status-and-authority) remains open. Proofs are not zero-knowledge. Use only public traces, inputs and memory images with the ordered prover.

## Prove a counter

Install [rustup](https://rustup.rs/) for the [pinned toolchain](rust-toolchain.toml), a C compiler and a linker. From the Nightstream root, run the [counter example](crates/protogalattice/examples/full_step.rs). The circuit ships with the repository, so you can try it without Lean or a ledger.

```sh
cargo run --locked --release -p protogalattice --example full_step -- toy
```

The counter increments four values three times. After `finish, fold 3`, the verifier checks the uncompressed proof. The last line ends in `accepted`.

## Benchmark a Starstream transaction

[Starstream](https://github.com/LFDT-Nightstream/Starstream) is a language for smart contracts built around unspent transaction outputs (UTXOs). The [`authorized_amount.create()` benchmark](https://github.com/LFDT-Nightstream/Starstream/blob/fc127d2c86c5d8f4ce7b08ccae083254a4d2e8a3/starstream-ledger/tests/proving/authorized_amount.star#L8-L33) creates a UTXO with a balance of 100 for owner 42.

- The **coordinator** calls `StoredAmount::new(100, 42)`.
- The **UTXO** stores the balance and owner, then yields control.
- The **interleaving circuit** checks the order of the call and yield.

The [ledger](TRUST.md#committed-memory-in-ordered-lanes) authenticates the contract and enforces the spending rules.

Run this on macOS or Linux with the Rust tools above, Python 3, `/usr/bin/time` and Git with `--revision` support. Start outside the Nightstream checkout. The script fetches the Nightstream revision pinned by Starstream.

```sh
git clone --depth 1 --revision=fc127d2c86c5d8f4ce7b08ccae083254a4d2e8a3 \
  https://github.com/LFDT-Nightstream/Starstream.git
cd Starstream
scripts/benchmark-create ../create-benchmark
```

Use a new output directory for each run. A fresh ledger process verifies `../create-benchmark/create.cbor` against the compiled contract. On success, `../create-benchmark/measurements.json` contains `"fresh_ledger_verified": true`, proof sizes and [timings](crates/pgl-starstream/live/README.md) from capture through first verification.

## Protocol and verification

Nightstream builds on [ProtogaLattice](paper/decisions/README.md#research-background) to explore post-quantum security with lattice commitments. A v1 run can have at most 64 steps.

[Lean](formal/README.md) specifies v1 and generates the recursive circuit. See the [audited theorems](formal/STATUS.md) and the [limits of the generated Rust checks](TRUST.md#generated-rust-and-native-registrations). We compare Rust with Lean on shared [test vectors](vectors/README.md).

- [Read the Rust design](crates/DESIGN.md) or [prove ordered executions](paper/decisions/DR-041-ordered-executions.md#public-rust-lifecycle).
- [Implement the v1 protocol](SPEC.md) or [read the design decisions](paper/decisions/README.md).
- [Plan an audit](AUDIT.md), [inspect the trust assumptions](TRUST.md) or [reproduce the checks](VERIFY.md).

Nightstream is a project of [LF Decentralized Trust](https://www.lfdecentralizedtrust.org/).

[Contributing](CONTRIBUTING.md) · [Code of conduct](CODE_OF_CONDUCT.md) · [Report a vulnerability privately](SECURITY.md) · [Apache 2.0](LICENSE) · [Attribution](NOTICE)
