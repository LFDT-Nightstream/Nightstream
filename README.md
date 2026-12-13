# Nightstream

Nightstream is a lattice-based proving system for virtual machine execution. It proves a program's run one step at a time with folding, then compresses the whole run into one short proof. Its commitments rest on Module-SIS, a lattice problem, with the goal of post-quantum security.

Lean 4 specifies the protocol. Lean proves its security properties under named assumptions, generates the recursion circuit, and emits test vectors that the Rust prover and verifier must reproduce byte for byte.

Nightstream is a project of [LF Decentralized Trust](https://www.lfdecentralizedtrust.org/).

> [!WARNING]
> Nightstream is research code. It has had no independent audit, and the 100-bit soundness target for the deployed verifier is still open ([SPEC.md](SPEC.md#1-status-and-authority)). Do not use it in production.

## Architecture

Nightstream has three layers. Each one reduces the claim about a program's run to a simpler claim. In the figure, the solid boxes are these layers and the dashed boxes are the components they use. [Built on](#built-on) lists the protocols that v1 uses for them.

![Nightstream's architecture. A virtual machine model reduces to uniform IVC through offline memory checking with an incremental multiset hash. A folding-based IVC compiler, built from an arithmetization, a folding scheme, a decider, a hash function and a homomorphic commitment, produces a succinct post-quantum proof that the final verification checks with the multiset-hash consistency equations.](paper/figures/architecture.png)

1. **Virtual machine.** A program runs on a virtual machine, such as Starstream's WebAssembly machine. Its run is a sequence of local steps and a log of memory reads and writes.
2. **Reduction to uniform IVC.** Nebula's offline memory checking replaces the memory log with running fingerprints of the reads and the writes. Every step then proves the same relation, at the same size, which is what incremental verifiable computation (IVC) needs.
3. **Folding-based IVC.** Each step is a CCS instance. ProtogaLattice folds it into one running accumulator, and the step circuit also verifies the previous fold, following HyperNova's construction. At the end, Akita proves the last accumulator, and one compressed final proof can cover several runs.

## Built on

| Paper | What Nightstream uses |
| --- | --- |
| [ProtogaLattice](https://eprint.iacr.org/2026/1317), Balbás, Nitulescu and Plançon | The folding scheme: one sum-check per step, then an algebraic fold |
| [Cyclo](https://eprint.iacr.org/2026/359), Garreta, Lipmaa, Luhaäär and Osadnik | The encoding of field constraints in the ring, the CCS linearization, and the fold's challenge |
| [HyperNova](https://eprint.iacr.org/2023/573), Kothapalli and Setty | CCS and the IVC construction around the fold |
| [Nebula](https://eprint.iacr.org/2024/1605), Arun and Setty | Offline memory checking for machine execution |
| [Akita](https://eprint.iacr.org/2026/1983), Dao et al. | The polynomial commitment scheme behind the compressed final proof |

The security proofs also use Attema, Fehr and Klooß's knowledge soundness from special soundness, Cramer and Kohl's [compressed Σ-protocols for lattices](https://eprint.iacr.org/2021/307), and Chiesa and Orrù's [Fiat-Shamir transformation from duplex sponges](https://eprint.iacr.org/2025/536).

Where Nightstream departs from a paper, a record in [paper/decisions/](paper/decisions/) explains why. [paper/errata.md](paper/errata.md) lists the errors we found in the ProtogaLattice paper.

## Applications

Nightstream proves [Starstream](https://github.com/LFDT-Nightstream/Starstream) transactions. A transaction has one WebAssembly run for each coroutine and one interleaving run that links them, and Nightstream compresses all of them into one proof. The [live integration guide](crates/pgl-starstream/live/README.md) proves a create transaction captured from a running Starstream ledger, with the memory circuit sized automatically to the transaction. On a 30-core Apple M5 Ultra, the proof is 76 KB, and the median warm create takes 0.34 s from capture through first verification.

You can also write your own application in Rust, as a block of constraint rows that attaches to the recursion circuit. Lean generates that circuit ahead of time, so you never need to run Lean to build an application. [crates/protogalattice/src/circuit/apps/](crates/protogalattice/src/circuit/apps/) has the applications that ship with the library.

## Status and limits

- Lean proves the interactive folding step complete and knowledge sound. The non-interactive step that Fiat-Shamir produces rests on an assumption ([TRUST.md](TRUST.md) section 4).
- Lean proves the IVC complete and knowledge sound at v1's parameters, for runs of up to 64 steps. Knowledge soundness takes Assumption 1 of [DR-018](paper/decisions/DR-018-recursive-verifier.md) as a hypothesis.
- The general kind-15 compressed final proof uses Assumption 1 and a knowledge assumption for Akita.
- For [direct W24 compression](formal/akita296/README.md), Lean proves Akita extraction for [the Small and linked proofs and registered histories](formal/ProtogaLattice/Claims/Compression/AkitaBytes.lean). The [create theorems](formal/ProtogaLattice/Claims/Compression/AkitaCreate.lean) also check the ledger statement against the recovered runs. The Small history covers one to eight packets. Its bound below 2⁻¹⁰ uses ideal challenge and digest tables, [fixed-setup MSIS and application games](TRUST.md#registered-w24-histories), and a prover budget below 1,024 declared work units.
- No proof covers the Rust code. It must reproduce every test vector, and a Python checker reimplements each vector family independently of Lean.
- A run has at most 64 steps. Each fold raises the norm bound on the accumulator, and v1 has no protocol that lowers it.
- Proofs are not zero-knowledge.

[TRUST.md](TRUST.md) states every assumption. [formal/STATUS.md](formal/STATUS.md) lists each proved target with the axioms it uses.

## Repository layout

| Path | Contents |
| --- | --- |
| [`formal/`](formal/) | The Lean 4 specification and proofs. It also generates the recursion circuit and emits the test vectors. |
| [`crates/`](crates/) | The Rust prover and verifier, `protogalattice`, and its supporting crates. `pgl-starstream` connects Nightstream to Starstream. |
| [`vectors/`](vectors/) | Test vectors. Each family has a Python checker that implements v1 a second time, independently of Lean. |
| [`paper/`](paper/) | Decision records, errata, and the numeric checks behind the parameters. |
| [`fuzz/`](fuzz/) | Fuzz targets for the verifier's decoders. |
| [`timing/`](timing/) | Probes for constant-time behavior. |

## Get started

You need the following tools:

- Rust 1.99.1 with the `wasm32-unknown-unknown` and `wasm32v1-none` targets. With rustup, `rust-toolchain.toml` installs them for you.
- A C compiler and linker, `cc`.
- [elan](https://github.com/leanprover/elan) for Lean.
- Python 3.12 or newer.

Clone this repository into a folder named `ProtogaLattice`, the name the Starstream adapter expects:

```sh
git clone https://github.com/LFDT-Nightstream/Nightstream ProtogaLattice
```

Build and test the Rust code from that folder:

```sh
cargo test --locked --workspace
```

Build the Lean development:

```sh
cd formal
lake exe cache get
lake build --wfail
```

[VERIFY.md](VERIFY.md) lists every check that CI runs, with measured times.

### Prove a Starstream transaction

This benchmark produces the 76 KB proof in [Applications](#applications). It captures a create transaction from a live Starstream ledger, proves its three runs in one proof, and verifies the exported transaction in a fresh ledger process. It needs about 10 GB of memory. Run these commands from the folder that holds `ProtogaLattice`.

Clone Starstream at the pinned revision and apply the adapter:

```sh
git clone https://github.com/LFDT-Nightstream/Starstream
git -C Starstream checkout dd771974fe9b426eacb594e5179f4c36a6775d6d
git -C Starstream apply ../ProtogaLattice/crates/pgl-starstream/live/starstream-live.patch
```

Generate the interleaving memory package:

```sh
export PGL_LIVE_FPRIME="$PWD/ProtogaLattice/vectors/lane_package_v2"
export PGL_LIVE_INTERLEAVING="$PWD/live-packages/interleaving"
(cd ProtogaLattice/formal && lake build pgl-memory-package && lake exe pgl-memory-package interleaving 32 "$PGL_LIVE_INTERLEAVING")
```

Run the benchmark:

```sh
python3 ProtogaLattice/crates/pgl-starstream/live/compare.py /tmp/create-auto --runs 2 --key-cache-mib 896
```

The runner writes the proof size, the timings and the peak memory to `measurements.json` in the output folder. The [live integration guide](crates/pgl-starstream/live/README.md) explains each step and the runner's options.

## Documentation

Read the documents in this order:

1. [AUDIT.md](AUDIT.md) covers what to audit, the threat model, and the known issues.
2. [SPEC.md](SPEC.md) gives v1's parameters, encodings, transcript, and algorithms.
3. [TRUST.md](TRUST.md) says what each claim rests on, including the assumptions that Lean does not prove.
4. [formal/README.md](formal/README.md) describes the Lean layout.
5. [crates/DESIGN.md](crates/DESIGN.md) describes the Rust design and its measurements.
6. [vectors/README.md](vectors/README.md) describes the vector families and their checkers.
7. [paper/errata.md](paper/errata.md) and [paper/decisions/](paper/decisions/) record the errata and the decisions.

## SuperNeo

This repository used to hold a different proving system. That code base is now called SuperNeo and lives in `LFDT-Nightstream/SuperNeo-deprecated`. In this repository's documents, SuperNeo means that code base. Nightstream uses some of SuperNeo's parameters and adapts some of its code. [NOTICE](NOTICE) credits each adapted file. The Starstream integration and some checks fetch SuperNeo from that repository at pinned commits.

## Contributing

Read [CONTRIBUTING.md](CONTRIBUTING.md) before you open a pull request. Every commit needs a DCO sign-off, which `git commit -s` adds. Everyone who takes part follows the [Code of Conduct](CODE_OF_CONDUCT.md).

To report a vulnerability, follow [SECURITY.md](SECURITY.md). Do not open a public issue.

## License

Nightstream is licensed under the [Apache License 2.0](LICENSE). [NOTICE](NOTICE) lists the code adapted from other projects.
