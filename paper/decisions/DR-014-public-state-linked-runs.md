# DR-014: Public state, linked runs and a run verifier

Status: **Accepted** 2026-10-27. DR-015 merged the checks on 2026-10-28.
DR-018 deleted the package and run verifier on 2026-11-06 and relaxed
decision 2 on 2026-11-09. The public state, bundle, step verifier,
decider key and final check remain. DR-022, DR-025 and DR-026 amended
the parameters.

## Decision

1. **Scope.** A caller must be able to name both endpoints and the step count. An accumulator alone says nothing about which computation linked those states. Follow CCS and HyperNova's public input split. Keep the state outside the folded relation as SuperNeo does.
2. **Public state.** A CCS of width `w ≥ 0` requires `2w < M`. Columns 1 through `w` hold the input and the next `w` the output. An unread input is free in the application. DR-018 allows it because the augmented circuit hashes the entire state. Each output has a defining row.
3. **Π_CCS.** Evaluate the application on the full assignment. Omit public cells from the claim rows and final check so witness entries cannot cancel the verifier's public input. For each matrix the verifier adds `P_l(u) = Σ_{public cells (r,c,v)} eq(u,r) v x_c` to the private evaluation. The honest witness still encodes the full assignment. DR-015 evaluates at the merged point.
4. **Transcript.** If `w > 0`, absorb `pgl/state` after `fresh/cm` and before the first challenge. Encode input then output as canonical field elements.
5. **Setup.** Append the width to the CCS words only for `w > 0`. The decoder can distinguish one trailing word from none. Both rules preserve the old bytes for width zero.
6. **Linked run.** Start at `z₀` with the zero accumulator. Each bundle carries the output state, fresh commitment and proof. Take the input from the previous output or the caller's `z₀`.
7. **Former verifier.** The caller supplied `n ≤ 64` and the final state. Replay exactly `n` bundles, compare the endpoint and check the final witness at bound `n T (b − 1)`. Without the count an empty run could stand in for a run returning to its start.
8. **Former package.** An eight-byte count preceded the bundles and final witness. This revealed a combination of private inputs. DR-018 replaced the package with a final proof.
9. **Golden vector.** DR-009 chains three width-16 Poseidon2 steps. Output rows bind the second block of 16 columns. S-box columns start at 33.
10. **Rust.** Model the step builder on SuperNeo's `ApplicationBuilder`, with public endpoints and assignment generation. DR-018 Phase 9 attaches this application to the augmented circuit.

## What Lean proves before Rust uses it

1. For `z₀ = 1`, the private and public contributions recover the matrix evaluations (`CCSPublicBridge`).
2. The front end checks the fresh relation with public coordinates fixed.
3. The step proof includes public inputs in its completeness and tree statements.
4. The executable prover and verifier agree with that step.
5. The former run theorem covered honestly linked packages and the replay checks in decision 7. DR-018 retired it.
6. With the chosen positive exponent and width 16, `Poseidon2CCS` and `Poseidon2CircuitV1` relate the golden circuit to the permutation.

## Open

A light verifier without the full CCS must trust its key's public cells
and `pgl/pp`. It cannot establish their consistency. Separate digests
for public and private cells would change setup. DR-017 leaves key framing
open. Multiple fresh inputs would also need a rule for distinct public
states. This decision assumes `k = 1`.
