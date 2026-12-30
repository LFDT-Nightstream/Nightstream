# DR-056. Archive the DR-037 memory model and the W24 Akita proofs

Implemented 2026-12-28 following [DR-041](DR-041-ordered-executions.md).

Nightstream checks ordered executions on every code push. The Lean build and CI no longer
load the DR-037 whole-run circuit or the W24 opening model. Both remain reproducible
from Git. Rust still supports the W24 [compression profile](../../crates/protogalattice/src/compress/akita.rs).
The prover, verifier, parameters and wire formats are unchanged.

## What remains in the current build

The [audit](../../formal/STATUS.md) retains 441 of 480 indexed targets. The archived
[comparison][check] verifies their names, theorem fingerprints, axiom sets, named
assumptions, helper coverage and claim premises. It accounts for the 39 historical
results and one open proposition separately.

| Obligation | Lean declaration and conditions |
| --- | --- |
| Step and memory boundaries | [Ordered block](../../formal/ProtogaLattice/Implementation/Nebula/Circuit/JointOrderedLink.lean) proves block soundness for a valid witness. Completeness takes the committed block witness, a step index below 64 and agreement with the start at index zero. |
| Order, count and endpoints | [Ordered decomposition](../../formal/ProtogaLattice/Proofs/Nebula/Circuit/JointOrderedHistory.lean) takes coverage of the claimed messages, a valid linked path, lengths from 1 through 64 and their exact sum. It returns consecutive paths with the specified endpoints and lengths or a link collision. |
| Traces and ports | [Ordered lane soundness and completeness](../../formal/ProtogaLattice/Proofs/Nebula/Circuit/JointOrderedLane.lean) use the program, ROM, bounded geometry, word fit and ready executions. Soundness takes a valid run of the claimed length ending at the claimed history and retains the collision alternative. Completeness also needs fitting layout and spans, matching execution traces and at most 64 total steps. The witness ports reproduce the flattened traces. |
| Registration | [Instance soundness](../../formal/ProtogaLattice/Proofs/Compression/History/Joint.lean) uses the identified circuit, geometry and packing assumptions, a valid run, the step count and final state. Recovery includes the collision alternative. [Batch registration](../../formal/ProtogaLattice/Proofs/Compression/History/JointRegistration.lean) requires the batch fit proof. |
| Submitted bytes | The [direct equivalence](../../formal/scripts/Create/DirectProof.lean) needs a linked, packed and supported one-step W23 registration. The [folded equivalence](../../formal/scripts/Create/FoldedProof.lean) needs the pinned key bytes, registered lanes and aligned claims. Both compare acceptance with the respective ordered verifier. |

The retained joint checkpoint and live soundness results take checkpoint coupling. The live and
file soundness results take DR-018's Assumption 1. The prefix binding result has neither named
assumption. The [trust statement](../../TRUST.md) and the individual audit entries give their scope.

The [native Starstream vectors](../../vectors/README.md#dr-041-ordered-create-proofs)
compare complete Lean and Rust arguments for three circuits. One create uses direct W23
(kind 17, 76,624 bytes). Three creates use two folds per lane (kind 15, 195,695 bytes).
Neither case imports the archived model.

## Archived proofs

- [DR-037][memory] preserves the 39 results, six underlying Nebula claims, the open
  proposition, the six-lane specialization and eight step and close exporter hashes.
- [W24][opening] preserves 123 separate audit targets, including setup generation,
  opening replay and conditional extraction. [CertifiedCreate.extraction][extraction]
  requires a certified checkpoint and suffix, a finite wire type, a prover query bound
  and a positive retry budget. Applying its result to Rust still requires native
  transcript and query correspondence. The 441 current targets do not rely on it.

## Replay

Run either replay from the repository root with Git, elan, Python 3 and `sha256sum`.
If your clone lacks the pinned commits, fetch the original branch history with
`git fetch origin refs/pull/34/head`. The last command uses both checkouts to compare
the DR-037 inventory with the active audit. No scheduled job builds these snapshots.

```sh
git worktree add --detach ../dr037-replay 72b62bf9d08a4b2915975bc870341a765b5dd119116b8eaee48228dfdd98970e
(cd ../dr037-replay/formal && lake exe cache get && bash scripts/replay_dr037.sh)

git worktree add --detach ../w24-replay b0f7381d41e4333c81b27554b1bdce9499c81140a2c7a7d3131a7ed9b733be11
(cd ../w24-replay/formal && lake exe cache get && bash scripts/check_fresh_akita.sh)

python3 ../w24-replay/formal/scripts/check_retirement.py ../dr037-replay/formal formal
```

[memory]: https://github.com/LFDT-Nightstream/Nightstream/blob/72b62bf9d08a4b2915975bc870341a765b5dd119116b8eaee48228dfdd98970e/formal/scripts/replay_dr037.sh
[opening]: https://github.com/LFDT-Nightstream/Nightstream/blob/b0f7381d41e4333c81b27554b1bdce9499c81140a2c7a7d3131a7ed9b733be11/formal/akita296/README.md
[extraction]: https://github.com/LFDT-Nightstream/Nightstream/blob/b0f7381d41e4333c81b27554b1bdce9499c81140a2c7a7d3131a7ed9b733be11/formal/akita296/CreateExtraction.lean#L43
[check]: https://github.com/LFDT-Nightstream/Nightstream/blob/b0f7381d41e4333c81b27554b1bdce9499c81140a2c7a7d3131a7ed9b733be11/formal/scripts/check_retirement.py
