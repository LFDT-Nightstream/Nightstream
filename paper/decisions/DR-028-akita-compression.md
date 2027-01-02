# DR-028: Compressing the final proof with Akita

**Accepted 2026-11-18.** Use Akita for the final check at `2^20`,
keep SuperNeo's configuration and port its Lean model above the opening
scheme. Opening knowledge remains an assumption. The original choice
left the exact norm argument and batching strategy to the implementation.
DR-031, DR-030 and DR-033 changed the parameters. DR-034 adds a direct
path for eligible one-step runs.

## 1. One claim per run

At `2^20` the reference run spent 50,008,576 of its 50,035,877 proof
bytes on the witness. Only the final check read it. The original
verifier performed the last fold and compressed its output into one
claim per run. Each claim checked the commitment opening, the weighted
row equation and the exact norm bound. Applications could have different
CCS matrices and bounds while sharing an Ajtai key and a batched
opening. Each witness occupied its own slice of `W`.

[DR-033 item 6](DR-033-superneo-configuration.md) removed the last fold
from the compressed proof. A run now contributes its last fresh instance
and, after the first step, its running claim. A one-step run has no
running table. The general argument precommits the key and `W`, then
uses `V` as its final group. The [schedule catalog](../../crates/protogalattice/src/compress/akita.rs)
can impose tighter limits than the theorem in §7.

## 2. Why the original size was `2^20`

At rank 18 the key had 64 lanes per block and 32 padded rows.
A `2^20`-block key yielded 31 variables. One trial opening on random
inputs peaked at 18.1 GB including duplicate polynomial buffers.
The `2^19` alternative peaked at 12.1 GB but halved application room.
The planner could schedule `2^22`, yet projected proving memory of
50 to 80 GB risked exceeding 64 GiB. DR-030 switched to the lane cube
and DR-033 set `2^19` at rank 17.

## 3. Akita's configuration is SuperNeo's

Use `RecursiveCommitmentConfig<fp64::Dense>` over DR-022's field
and extension. Sharing the planner's Quantum169BitADPS16 policy avoids
maintaining separate schedules. The smaller setting would have saved
about 10 KB per opening (Dao et al., ePrint 2026/1983, Tables 6 and 16).

The [workspace pins](../../Cargo.toml) use upstream Akita `d50f700`
for the independent verifier and schedules. Live Starstream proving
uses `nicarq/akita` at `7f3bb749` for batched recursive openings.
The comparison uses SuperNeo's own prover at `5a2a2db`.

## 4. The key is committed once

Preprocessing commits the key polynomial. The verifier uses that
trusted commitment and a sum-check reduction to one opening.
Reconstructing the polynomial at a random point would read about
1.2 billion field elements at the original size. This follows
SuperNeo's `ns-compress/src/key.rs`.

## 5. The norm argument proves the bound exactly

The original bound was `128n` after `n` folds. Relaxing it would
invalidate the final-check premise. Under DR-033 the running witness
has bound `128(n − 1)`. The general argument uses SuperNeo's LogUp
with four field challenges and inverse columns in `V`. Three missed
the original error target (`CompressStackError`). Akita's digit
checks would have put the norm proof inside the opening assumption.

## 6. The transcript

DR-008's sponge binds the registered statement, then `W`, before
the fresh checks draw their challenges. Akita uses its own Keccak
transcript. The recursive circuit never replays those internal draws.

## 7. Lean

Fix the registered runs, keys, steps and endpoints before submission.
The real-opening event concerns acceptance when no witness passes
the corresponding clear check, or a false history. `AkitaKnowledge`
requires a prover with ideal openings and the same query budget `Q`
whose event probability is at most `εAkita` lower than the real
prover's. Lean supplies no numeric bound on `εAkita`.

For the modeled verifier with `CompressSetup.Fits` and ideal openings,
`LaneFinalSound` gives `Q · error`. Under `AkitaKnowledge`,
`LaneFinalRealSound` adds `εAkita`. `CompressLaneError` bounds the
per-query term at `2^−120` for the v1 shapes up to 64 runs and 128
claims. The recursive result (`LaneFinalKnowledge`, `LaneFinalRealKnowledge`)
also needs DR-018's Assumption 1, admission and closure. It counts
`(L − 1) ε` for recursion and retains the state-hash collision and
Module-SIS alternatives. See [TRUST.md](../../TRUST.md) for the
concrete verifier obligations and [DR-034](DR-034-direct-fresh-compression.md#security)
for direct openings.

The proof of `AkitaRingUnits` covers nonzero differences within the
norm bound for power-of-two degrees 64 through 2048 (unit C1, Akita
Lemma 10.23 and Theorem 10.31). Unit C2 ported SuperNeo's compression
game and algebra from `b4e170d` under Apache-2.0. C4 integrated the
decider error into Lemma 17. C4b discharged the modeled matrix pass
using `matrixPass_spec`. These results leave the Rust layout and real
opening transfer as separate obligations.

## Measured

On 2026-11-19, a single release trial at the original size gave a
113,023-byte compressed proof for one run and 178,142 bytes for three
applications together. Compression took 5.7 s and 18.2 s respectively,
with paging in the latter. See the [original measurements](README.md#decision-history).
Unit C7a denotes schedule and key checks, C7b the argument and C8 the
wire format and [compressed vectors](../../vectors/compressed/). The
original wire kinds 9 and 10 have since retired.

## Constraints and open questions

1. The dependency exception was approved 2026-11-18. Compression adds
   Akita, Jolt's field crate and Rayon. Akita sets Rust 1.99.1.
2. Akita's Fiat-Shamir proof covers the classical random-oracle model.
   The quantum case remains open (ePrint 2026/1983, revision of 2026-11-23:
   Theorem 10.46 for the scheme, Theorem 10.45 for the composition, Theorem 3.10
   for the generic special-soundness lemma, and §14).
3. Akita 0.1.0 was unaudited at the pinned revision.
4. Concrete opening knowledge for the shipped verifier remains open.
5. The 2026-11-19 wasm32 build failed because `1usize << 52` in
   `akita-params` overflows a 32-bit `usize`. The wasm32 checks exclude
   compression.
