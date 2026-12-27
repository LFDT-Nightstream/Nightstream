# Reproduce the Whiteout create checks

The [create decision](../../../paper/decisions/DR-041-whiteout-create.md) and [replay decision](../../../paper/decisions/DR-042-whiteout-fork.md) list the guarantees and assumptions. The scripts here use the experimental adapter in the accompanying Whiteout evidence directory. The production verifier never dispatches to it.

## Lean checks

From the Nightstream root on the Whiteout branch, set `evidence` to the extracted evidence directory. The experiment used Lean 4.36.0, the pinned Lake dependencies and a Mac with Apple silicon. The Lean artifacts share the repository toolchain.

```sh
evidence=/path/to/whiteout-full
(cd formal && lake build --wfail)
bash formal/scripts/whiteout/check.sh "$evidence"
```

The script audits all declarations in the imported Whiteout modules, replays each kernel declaration against the listed upstream roots, and restricts the excluded compiler helpers by name. It runs the synthetic v1 row tests and replays 16 public joint packets. Each sample has three files.

| File | Content |
|---|---|
| `samples/*.bin` | The public joint proof extracted from a ledger transaction |
| `samples/*.trace` | The native public key and three ordered runs, two digests, 110 extension-field challenges and 18 public coefficients |
| `reductions/*.bin` | 241 extension-field values recorded at the two native completion checks. The [capture order](../../tests/Whiteout/Gate.lean) includes the challenges and expected intermediate values. |

[ForkTest.lean](ForkTest.lean) checks the search on all 768 combinations of an accepted original label and four replies over three labels plus rejection. It also checks zero and one rerun, repeated adaptive lookup, both cache overrides and two vectors from Akita’s `challenge_lift.rs`. The replay experiment in the security proof reuses the same prover tape with new challenge replies. Rechecking recorded transactions exercises only the public verifier path.

The first ten packets came from the original experimental verifier. The next three used a Lean check on both paths for application rows. The last three also checked the two completion reductions during verification. Each saved transaction used a fresh capture. The samples are public and contain no clear witness or private pad vector.

## Live test

Use a new output directory. Keep a checkout of Starstream containing revision `dd771974fe9b426eacb594e5179f4c36a6775d6d` and a Nightstream clone containing `02ebe4c7528eb8afaa7d23ebe5c259755c012a297fb90b0ae0e21ea340936ad5`. The test requires Git with SHA-256 support, Python 3, rustup, Rust 1.99.1 and the normal [live benchmark prerequisites](../../../crates/pgl-starstream/live/README.md). The runner fetches the pinned Akita source or accepts a local repository in `AKITA_SOURCE`.

```sh
bash formal/scripts/whiteout/run-live.sh "$evidence" /path/to/Starstream /tmp/new-whiteout-run
```

The runner copies the adapter and patches disposable checkouts. Akita is pinned to `5658dae258a29b1d407a54559b15ae7ae068dc04` and Jolt to `b30f2fe485b0fa5a581363569b4272229729a257`. A separate Akita checkout records public values at the product and fused terminal checks. The runner compiles a release ledger with thin LTO and native CPU instructions. It runs one cold and two warm creates with eight workers and a 896 MiB key cache. Each result must show a prover check and two verifier checks. A separate process verifies each exported transaction, confirms its SHA-256 and tests changes to circuit and source inputs. A final negative test flips one byte of the Lean output and requires the ledger to reject the changed result. An expected failing ledger invocation appears in the negative log. The driver itself exits successfully only when rejection is observed.

After a successful live run, replay the warm transaction and 12 modified versions with the same ledger. The last case changes both copies of the final evaluation consistently. Run once per new output directory.

```sh
bash formal/scripts/whiteout/check-ledger.sh "$evidence" /tmp/new-whiteout-run
```

The executable proof comparison uses a subprocess. Process startup and Lean evaluation dominate these test timings. Use the logs to assess correctness only.

## Boundary between Lean and Rust

On both paths the adapter sends 9,771 public bytes after a direction tag. The input contains the key, runs, 18 public coefficients, witness and pad commitments, and 359 masked slots. The [Lean adapter](../../tests/Whiteout/Adapter.lean) recomputes the statement hash, application challenges, final digest, two equality factors and the sparse rows. Rust computes the offsets, lane selectors and combined matrix evaluation. The [registered theorem](../../tests/Whiteout/Execution.lean) uses values derived from the actual registered matrices. Proof of equality between the Rust coefficient routine and this derivation is open.

The verifier adds its 241 public completion values and the opening bytes. Lean parses the inner payload, checks the projected response bounds, compares the copied evaluation, auxiliary products and pad commitment, and evaluates the five product and 21 fused sumcheck rounds. [Receipt.lean](../../tests/Whiteout/Receipt.lean) specifies successful responses. Both paths require byte equality on the full 12,504-byte output. Missing Lean, parse failure, disagreement or a native rejection aborts the call.

The live bridge receives fields after the native outer decoder. Offline replay also loads the serialized outer proof and checks its framing and ordered starting inputs against the saved registration. Neither test proves that the Rust decoder, challenge generator or PCS implements the Lean specification for every input. The native verifier remains responsible for setup, proof of work, the transcript after application replay, lift checks, prefix proof and terminal openings.
