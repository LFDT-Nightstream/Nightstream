# DR-037. Whole-run memory check without segments

**Accepted 2026-12-06. Superseded in Rust by [DR-038](DR-038-incremental-memory.md).**
This replaced DR-029's segmented check and the unmerged touched-address
experiment in [PR 90](https://github.com/dcSpark/ProtogaLattice/pull/90).
[DR-056](DR-056-local-proof-replay.md) moved the Lean results and exporters
to a frozen replay. The links below point to that revision.

## Why one close per run

The November 2026 Nightstream reference architecture draft (§4,
Definitions 4.2 and 4.3, Proposition 4.2) compares the read and write
multisets with the initial and final scans once per run. DR-029 rescanned
all 9,216 Small cells each step. Spreading scans across uniform steps
would still require enough room for both scans in a one-step run.

Use DR-033's three independent base-field fingerprints. The prover
proposes the operation and final scan digests before the first step.
Those proposals, the plan digest, opening timestamp and memory root
determine the challenge. The close verifies the chains and product
balance. Replacing the draft's assumed collision-resistant multiset hash
with a fingerprint introduces a bad-challenge alternative.

The prover must capture the entire trace before folding. Nebula
(ePrint 2024/1605 §4.3) uses a second layer to extend finalized
segments. This design omitted that layer, so a closed run cannot grow.

## Layout

The step block carries 23 words, including the operation chain and
products. It opens at index zero from a fixed public carry. The close
is a separate one-step run with its own key. It reads the final carry
and application state through the step output digest, checks scan shape
and balance, and returns a claim digest. The verifier reconstructs the
claim from final application words, timestamp, memory root and the
plan's initial scan root `D_init`. This lets programs with the same
geometry and state width reuse the close key.

The wire claim replaced the segment count and 42 final carry words
with the final timestamp and root. A create needed six lanes instead
of three. WASM used one step per block because joined Medium and Large
segments exceeded the key. Interleaving used eight steps per block.

## What Lean establishes

The [whole-run relation](https://github.com/LFDT-Nightstream/Nightstream/blob/72b62bf9d08a4b2915975bc870341a765b5dd119116b8eaee48228dfdd98970e/formal/ProtogaLattice/Spec/Nebula/Memory/WholeRun.lean)
and [memory claims](https://github.com/LFDT-Nightstream/Nightstream/blob/72b62bf9d08a4b2915975bc870341a765b5dd119116b8eaee48228dfdd98970e/formal/ProtogaLattice/Claims/Nebula/Memory.lean)
distinguish the following results.

- Given a valid plan and acceptance, `wholeRun_sound` yields the claimed
  execution, a chain collision or a bad challenge. `wholeRun_complete`
  takes a reference execution of 1 through `sMax·n` steps with `bOps`
  ports each, for any hash and challenge function.
- With a valid plan, fitting words and at most `Q` queries,
  `wholeRun_round` bounds unbalanced acceptance by
  `Q·(runMaxTuples/|K|)^copies`. For three copies, a valid plan, fitting
  words and lanes and at most 87,040 tuples per side, `wholeRun_bad_frequency_v1`
  gives `2^−142` plus a retry term. Retry disagreement yields a
  Poseidon2 chain collision. Applying the game to Fiat-Shamir remains open.
- `CloseBlock.v1Lane_sound` requires at least one valid joined block
  from the public start, `n ≥ 1` steps per block, at most `sMax·N`
  total steps and a valid close matched to `D_init`. It retains bad
  challenges and collisions in chains, state digests or claim digests
  as alternatives.

## Plan

1. The circuit references cover [step and close refinement](https://github.com/LFDT-Nightstream/Nightstream/tree/72b62bf9d08a4b2915975bc870341a765b5dd119116b8eaee48228dfdd98970e/formal/ProtogaLattice/Implementation/Nebula/Circuit/WholeRun/),
   completeness, sizes and the challenge game.
2. Unit R0 covers span fit. R2 covers the frame of registered runs,
   the wire claim and one-step extraction for the close. See
   [DR-034](DR-034-direct-fresh-compression.md#security) for the
   six-lane checkpoint assumptions.

## Benchmark

At Small with 47 state words, a 19-step run fell from 32,740,325 to
12,227,396 columns. A one-step run gained 2,265 columns and a close.
The [M5 Ultra comparison](README.md#decision-history) on 2026-12-07 measured
`f109ae0` against `c61204c`. Warm create medians were 0.372 s and
0.358 s, within noise. Both backends agreed on the statement, roots
and commitment, and a fresh ledger verified the export. The three
closes added 1,525 bytes. On the older counter geometry, folds fell
from about 1.91 to 1.57 s, but compression offset the gain and added
52,398 proof bytes.
