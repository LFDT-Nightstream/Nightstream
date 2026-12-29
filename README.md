# Nightstream

Nightstream is a lattice-based proof system for virtual machine execution. The Rust prover folds each step into a running claim, so the verifier can check the result without replaying the program. The prover can also compress multiple runs into one proof. For a Starstream transaction, that proof covers each WebAssembly execution and the order in which they interact.

Nightstream builds on [ProtogaLattice](paper/decisions/README.md#research-background). Its lattice commitments are part of a research effort toward post-quantum security. [Lean](formal/README.md) defines the protocol and generates the recursive circuit. See the [audited theorems](formal/STATUS.md) and the [limits of the generated Rust checks](TRUST.md#generated-rust-and-native-registrations). We test the Rust implementation against [vectors](vectors/README.md).

> [!WARNING]
> Research software. Do not use in production. Nightstream has had no independent audit. The deployed verifier’s [100-bit soundness target](SPEC.md#1-status-and-authority) remains open. Proofs are not zero-knowledge. Use only public traces, inputs and memory images with the ordered prover.

## Prove a counter

Install [rustup](https://rustup.rs/) and a C compiler and linker. From the repository root, run the [counter example](crates/protogalattice/examples/full_step.rs). Rustup selects the [pinned toolchain](rust-toolchain.toml). The circuit ships with the repository, so you can run this example without Lean or a ledger.

```sh
cargo run --locked --release -p protogalattice --example full_step -- toy
```

The counter increments four values three times. The example proves the run and verifies the uncompressed proof. The last line ends in `accepted`. A v1 run can have at most 64 steps.

## Where to go next

- [Build a Rust application](crates/DESIGN.md), [prove ordered executions](paper/decisions/DR-041-ordered-executions.md#public-rust-lifecycle) or [prove a live Starstream transaction](crates/pgl-starstream/live/README.md).
- [Implement the v1 protocol](SPEC.md) or [read the design decisions](paper/decisions/README.md).
- [Plan an audit](AUDIT.md), [inspect the trust assumptions](TRUST.md) or [reproduce the checks](VERIFY.md).

Nightstream is a project of [LF Decentralized Trust](https://www.lfdecentralizedtrust.org/).

[Contributing](CONTRIBUTING.md) · [Code of conduct](CODE_OF_CONDUCT.md) · [Report a vulnerability privately](SECURITY.md) · [Apache 2.0](LICENSE) · [Attribution](NOTICE)
