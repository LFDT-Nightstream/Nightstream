<!-- SPDX-License-Identifier: Apache-2.0 -->

# Contributing to Nightstream

Nightstream welcomes bug reports, fixes, tests, and documentation. Everyone who takes part follows the [Code of Conduct](CODE_OF_CONDUCT.md).

## Sign off every commit

Each commit needs a Developer Certificate of Origin sign-off. Add it with `git commit -s`. The sign-off certifies the terms at <https://developercertificate.org>. The DCO check fails a pull request that contains an unsigned commit.

## Set up your tools

You need the following tools:

- Rust 1.99.1. With rustup, `rust-toolchain.toml` selects it for you.
- Lean 4.36.0 through [elan](https://github.com/leanprover/elan), for changes in `formal/`.
- Python 3.12 or newer, for the vector checkers and the scripts.

## Check your change

Run the Rust checks from the repository root:

```sh
cargo test --locked --workspace
cargo clippy --locked --workspace --all-targets -- -D warnings
```

Run the slow prover tests with `--release`.

For a change in `formal/`, build the Lean development with warnings as errors:

```sh
cd formal
lake exe cache get
lake build --wfail
```

If your change alters what Lean emits, regenerate the affected test vectors with their emitter. Then run the checker that [vectors/README.md](vectors/README.md) names for that family.

## Record your decisions

Protocol decisions go in [paper/decisions/](paper/decisions/). Rust implementation decisions go in [crates/DESIGN.md](crates/DESIGN.md). [SPEC.md](SPEC.md) describes the protocol, and [TRUST.md](TRUST.md) records what it assumes.

## Open a pull request

- Fill in the [pull request template](.github/pull_request_template.md).
- Keep each pull request to one change. Talk to the maintainers before a large refactor.
- Add a test for each change in behavior.
- Update the documentation when a public API changes.

## Report a bug or request a feature

Open an issue. For a bug, give the steps to reproduce it, what you expected, what happened, and your operating system and Rust version.

Do not report a security problem in a public issue. Follow [SECURITY.md](SECURITY.md) instead.

## Talk to us

Join the project on [Discord](https://discord.gg/9eZaheySZE).
