# Audit scope and threat model

Nightstream has had no independent audit. This guide identifies what to inspect for a particular deployment.

## Define the claim

Record the exact commit, build features, target, circuit package, key and application. Start with the public statement that the caller expects the verifier to accept. Identify who authenticates each input and what the caller will do after acceptance.

- **One run.** Fix the initial and final state, application, setup and step count. Compare [the uncompressed verifier](crates/protogalattice/src/lifecycle/final_proof.rs) with [Algorithm 5](SPEC.md#algorithm-5-ivc-verifier). Check the empty run separately.
- **Compressed runs.** Fix the ordered list of statements and the trusted compression key. Check the [compressed verifier](crates/protogalattice/src/lifecycle/compressed/) against [Algorithm 6](SPEC.md#algorithm-6-compressed-ivc-verifier) and the [direct one-step case](SPEC.md#live-one-step-compression). The caller selects the protocol version and circuit package.
- **Starstream.** Include the [transaction verifier](crates/pgl-starstream/src/live/verify.rs), the ledger adapter and the registered programs. Trace the public inputs back to the ledger. A valid proof alone cannot establish that an output remains unspent or that a spend is authorized. See [the ledger obligations](TRUST.md#ordered-executions-dr-041).

## What the verifier must do with attacker bytes

Treat proofs, encoded keys, claimed digests and submitted transaction fields as untrusted. A caller who supplies a value can recompute a checksum over it.

1. Establish the trusted setup independently. Check how the verifier binds the application constraints, public cells, span layout and seed to the statement. A well-formed key can still describe the wrong application.
2. Follow each digest to its trusted inputs or to a binding checked against the expected statement. For Starstream, include the order of runs, program images, initial states, memory boundaries and interleaving schedule.
3. Check the [wire decoder](crates/protogalattice/src/support/wire.rs) for canonical encodings, exact input consumption and resource limits before allocation. Exercise both WebAssembly builds and the native verifier. A successful build says nothing about peak memory on a large input.
4. Change one public input, recompute all hashes the submitter controls and require the public verifier to reject the result. Inspect [statement tests](crates/protogalattice/src/tests/compress_argument/), [joint execution tests](crates/protogalattice/src/joint/tests.rs) and [ledger tests](crates/pgl-starstream/live/README.md#prove-three-spends-of-change). [Fuzzing](fuzz/README.md) complements these checks on small inputs.

## Check the evidence

The [v1 specification](SPEC.md#1-status-and-authority) states the open end-to-end soundness requirement. For each claimed result, read the Lean statement and its hypotheses. Use [the audited targets](formal/STATUS.md) to distinguish closed results, conditional results and open claims. Compare the theorem's parameters, verifier and resource model with the deployment using [the coverage notes](formal/DEVIATIONS.md).

Trace the implementation separately. [TRUST.md](TRUST.md#6-rust) identifies what the Rust tests cover. The [vector guide](vectors/README.md) identifies which program produced each expected result, what the independent checker repeats and what it treats as opaque. [Reproduce the checks](VERIFY.md) and record which dependencies came from a build cache.

## Known issues

- **Soundness and setup.** The [assumptions](TRUST.md#4-assumptions-and-cited-theorems) include the non-interactive fold and compression openings. Deployment seed selection and the distribution of trusted verifier keys require an explicit policy. [DR-017](paper/decisions/DR-017-wire-formats.md) is a proposal for earlier formats. It does not settle persistence of current wire formats.
- **Disclosure.** Proofs are not zero-knowledge. The uncompressed proof includes a witness. The [ordered prover](crates/protogalattice/src/joint.rs) uses data-dependent memory access. Supply only public traces, inputs and images. Treat [prover checkpoints](TRUST.md#prover-checkpoints) as confidential and authenticate them before use.
- **Side channels.** Review the shipping binary and hardware. The [Rust timing evidence](crates/DESIGN.md#open-questions-and-risks) includes an unresolved AArch64 result. Check the caller's copies of secret data and the handling of intermediates in compression and on the GPU.

Historical references to numbered issues and decisions refer to the snapshot available with `git show 0dcf2d5c:AUDIT.md`. Its pre-import revisions belong to `dcSpark/ProtogaLattice`.
