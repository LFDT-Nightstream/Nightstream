# Nightstream

Nightstream is a proof system for virtual machines. A verifier can check a program's result without replaying its instructions. Nightstream uses lattice commitments to target post-quantum security.

The [counter example](#prove-a-counter) produces an uncompressed proof of three steps. In the [Starstream benchmark](#benchmark-a-starstream-transaction), one compressed proof covers two WebAssembly coroutines and the order in which they pass control.

> [!WARNING]
> Nightstream is research software. Do not use it in production. It has had no independent audit. The deployed verifier's [100-bit soundness target](SPEC.md#1-status-and-authority) remains open. Proofs are not zero-knowledge. Use only public traces, inputs and memory images with the ordered prover.

## Folding and compression

In the Starstream benchmark, the coordinator, the new output and the interleaving circuit each have their own lane. Each lane takes one step, so Nightstream compresses all three steps directly.

The [replay test](vectors/README.md#dr-041-ordered-create-proofs) runs the same recorded call three times. In each lane, the prover [folds the first two steps](SPEC.md#how-a-run-becomes-a-proof) into a running claim. Joint compression covers all three claims and all three final steps in one proof. The prover can continue after compression, up to 64 steps per lane.

![Nightstream's compressed proof for ordered executions. A Waksman network checks memory records inside each step. The last step bypasses folding and joins any running claims in one compressed proof. The verifier checks the proof against the ordered execution history.](paper/figures/proof-flow.svg)

## Prove a counter

Install [rustup](https://rustup.rs/), a C compiler and a linker. Rustup selects the [pinned toolchain](rust-toolchain.toml). The [counter](crates/protogalattice/examples/full_step.rs) uses a circuit included in the repository, so you can run it without Lean or a ledger. Run this command from the Nightstream root.

```sh
cargo run --locked --release -p protogalattice --example full_step -- toy
```

The counter increments four values three times. After `finish, fold 3`, the verifier checks the uncompressed proof. The last line ends in `accepted`.

## Benchmark a Starstream transaction

[Starstream](https://github.com/LFDT-Nightstream/Starstream) is a language for smart contracts based on unspent transaction outputs. In [`authorized_amount.create()`](https://github.com/LFDT-Nightstream/Starstream/blob/abb5f58f2f8c9f9c4ca9a181c56c8908b28f137a/starstream-ledger/tests/proving/authorized_amount.star#L8-L33), the coordinator calls `StoredAmount::new(100, 42)`. The new output stores a balance of 100 for owner 42 and yields control.

The interleaving circuit checks the order of the call and yield. The [ledger](TRUST.md#committed-memory-in-ordered-lanes) authenticates the contract and enforces the spending rules.

Run the benchmark on macOS or Linux with the Rust tools above, Python 3, `/usr/bin/time` and Git with `clone --revision` support. Start outside the Nightstream checkout. Starstream fetches its own pinned copy of Nightstream.

```sh
git clone --depth 1 --revision=abb5f58f2f8c9f9c4ca9a181c56c8908b28f137a \
  https://github.com/LFDT-Nightstream/Starstream.git
cd Starstream
scripts/benchmark-create ../create-benchmark
```

Use a new output directory for each run. A fresh ledger process verifies `../create-benchmark/create.cbor` against the compiled contract. Look for `"fresh_ledger_verified": true` in `../create-benchmark/measurements.json`. The [benchmark guide](crates/pgl-starstream/live/README.md) explains the timings and proof sizes.

## Papers behind the design

The step circuit uses the constraint system from [HyperNova](https://eprint.iacr.org/2023/573) to check the state transition and the previous fold. Nightstream adapts [Nebula](https://eprint.iacr.org/2024/1605)'s memory model by checking an [exact permutation of memory records](paper/decisions/DR-038-incremental-memory.md) at each step.

The prover encodes field constraints over a polynomial ring as in [Cyclo](https://eprint.iacr.org/2026/359). Each [ProtogaLattice](https://eprint.iacr.org/2026/1317) fold combines a step with the running claim after one sum-check. With [Akita](https://eprint.iacr.org/2026/1983), the prover can open polynomial commitments for several runs together in one compressed proof.

## Protocol and verification

[Lean](formal/README.md) defines the protocol and generates the recursive circuit. We compare Rust with Lean on [test vectors](vectors/README.md). See the [audited theorems](formal/STATUS.md) and the [limits of the generated Rust checks](TRUST.md#generated-rust-and-native-registrations).

- [Rust design](crates/DESIGN.md) and [ordered executions](paper/decisions/DR-041-ordered-executions.md#public-rust-lifecycle)
- [Protocol specification](SPEC.md), [research references](paper/decisions/README.md#research-background) and [design decisions](paper/decisions/README.md#decision-history)
- [Audit guide](AUDIT.md), [trust assumptions](TRUST.md) and [verification commands](VERIFY.md)

Nightstream is a project of [LF Decentralized Trust](https://www.lfdecentralizedtrust.org/).

[Contributing](CONTRIBUTING.md) · [Code of conduct](CODE_OF_CONDUCT.md) · [Report a vulnerability privately](SECURITY.md) · [Apache 2.0](LICENSE) · [Attribution](NOTICE)
