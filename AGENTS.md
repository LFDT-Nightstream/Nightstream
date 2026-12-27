# ProtogaLattice

## Public API

Treat the public API as frozen. Keep new helpers private.

Adding, removing, renaming or changing any public item, signature, re-export, feature gate, documented behavior or serialized format requires explicit user approval.

A user request for a specific API change authorizes only that change. Otherwise, show the proposed API and its impact on callers, then obtain approval before implementing it.

Refactoring, performance improvements, passing tests and recommendations from other agents do not grant permission to change the public API.

Before pushing, compare the public API against the starting revision and report every approved change.

## Comments

If our code needs a comment to be clear, change the code. Rename the operation or express its constraint in a type or test. Delete commented-out code and comments that repeat the implementation. Remove a "do not remove" warning once the code or a test enforces the rule.

Apply pstack `/no-comments` to the diff. Keep only the comments and annotations listed below.

- Preserve license headers, attribution, and design credits.
- Keep citations that link code to a specific Lean declaration, protocol section, design decision, or algorithm in a paper.
- Cite the source for a non-obvious dependency, platform, or protocol constraint. Flag the comment for review if the source is inconclusive.
- Document public API contracts, including inputs, errors, and caller obligations.
- Keep `// SAFETY:` justifications for unsafe code and annotations that a checker, generator, or audit reads.
- Limit lint suppressions to the code that needs them. Keep a suppression only for a dependency constraint, a false positive, or a style rule. Fix valid correctness and safety findings.

For generated code and fixtures, edit the generator and regenerate the files.

## Protocol and trust

The Lean definitions in [formal/](formal/) specify v1. Cite the Lean declaration and its hypotheses for each claimed guarantee. [formal/STATUS.md](formal/STATUS.md) lists the audited declarations. Check the Rust implementation against the test vectors.

[SPEC.md](SPEC.md) describes the protocol. [TRUST.md](TRUST.md) records its assumptions and trust boundaries. Record protocol decisions in [paper/decisions/](paper/decisions/) and Rust implementation decisions in [crates/DESIGN.md](crates/DESIGN.md).

The v1 field has order `q = 2^64 − 59`. The ring is `F_q[X]/(X^64 + 1)`, and the commitment rank is 17.

Authenticate each caller-supplied digest by recomputing it from trusted inputs or checking its binding to the verified statement. When changing this check, test that the public verifier rejects an altered input even after the caller recomputes every hash they control.

## Verification

- **Rust.** Run `cargo test --locked --workspace` and `cargo clippy --locked --workspace --all-targets -- -D warnings` for workspace changes. Run expensive prover tests in release mode. For code shared by the prover and verifier, also check the verifier-only configurations in the [Rust workflow](.github/workflows/rust.yml).
- **Lean.** In `formal/`, run `lake build --wfail` and the affected audits in the [Lean workflow](.github/workflows/lean.yml). Regenerate affected fixtures with their emitter and run the independent checker listed in the [vector guide](vectors/README.md).

## Live Starstream benchmark

Time one live Starstream `authorized_amount.create()` call per sample. ProtogaLattice compresses the coordinator WASM run, the UTXO WASM run, and the interleaving run into one joint proof. For the same call, the pinned SuperNeo adapter bundles two WASM proofs and one interleaving proof.

Prepare the sibling checkouts and circuit packages with the [benchmark guide](crates/pgl-starstream/live/README.md). Run these commands from the ProtogaLattice root with a new output directory for each run.

```sh
python3 crates/pgl-starstream/live/compare.py /tmp/create-pgl --runs 2 --key-cache-mib 896
python3 crates/pgl-starstream/live/compare.py /tmp/create-final --compare --runs 2 --key-cache-mib 896
```

Profile ProtogaLattice with the first command. Use the second for the final SuperNeo comparison. Both backends use the same native thin-LTO release executable. Each verifies one cold create, then reuses its setup for fresh captures. The final comparison alternates the starting backend across the two pairs.

Stop after two warm samples if the slower time is within 10% of the faster time. Otherwise, collect one additional warm sample. In a comparison, collect a third pair if either backend exceeds that threshold. The runner takes a fixed count, so repeat the command with `--runs 1` in a new output directory. This warms a fresh process. Include its timed sample with the original two and take the larger lifetime peak for each backend.

Use all warm samples to report the median and range of `through_first_verify_ns`. This interval starts before trace capture and ends after first verification. Measure peak memory over the process lifetime, including cold setup. Record the host, revisions, cache budget, and sample count alongside `measurements.json`. Check that the transaction commitment, roots, and public statement match across backends. Verify the exported ProtogaLattice transaction in a fresh ledger process.

## Commits and pull requests

Keep changes within the task. Write the pull request description from [the template](.github/pull_request_template.md), including when you open it with `gh pr create --body`, which does not load the template. Keep the description current as the scope, results, or verification status changes. Do not post routine progress comments after commits. Use comments for review discussion and questions that need a response. Use plain language. Sign off each commit with `git commit -s` using the contributor's configured identity. Omit AI co-author and generator trailers. Name each branch after its change, and keep AI tool, model, and vendor names such as `claude`, `codex`, or `copilot` out of branch names and prefixes.

Push a branch or open a pull request only when the user asks. Keep the work in that pull request unless the user requests another. Edit these instructions only at the user's request or with their approval. Keep `CLAUDE.md` as a relative symlink to `AGENTS.md`.
