# DR-056. Build W24 locally and retire the DR-037 memory model

Implemented 2026-12-28 on the merge of [DR-041](DR-041-ordered-executions.md).

Nightstream now owns the Lean sources for the W24 opening check. The supported joint prover uses
ordered executions. The original whole-run claims still have their original domains, proofs and
exporter in a separate [Nightstream revision][frozen]. No Rust call, encoding, parameter or proof
fixture changes.

## What remains in the current build

The [audit](../../formal/STATUS.md) retains 441 of 480 indexed targets. The
[comparison](../../formal/scripts/check_retirement.py) checks target names, theorem names,
fingerprints, axiom sets, named assumptions, audited helper coverage and the premises of the
retained claims. Its negative controls drop a target, add an axiom, change an assumption and
change a fingerprint. The 39 retired targets and one open proposition are listed separately.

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

The independent [submitted-proof checks](../../tools/joint/README.md) exercise the native three-circuit
Starstream benchmark. One create uses 76,624 direct proof bytes. Three creates use 195,695 folded
proof bytes with two folds per lane. These are regression cases for the general API. The comparison
is between Lean and Rust for each ordered proof, with no claim that different circuit layouts
serialize identically.

## Local W24 proofs

Run `bash formal/scripts/check_fresh_akita.sh` after fetching the usual Lake dependencies.
The [local model](../../formal/akita296/model) supplies the replay, extraction and schedule
lemmas in the [compression library](../../formal/akita296/model/ProtogaLattice/Compression.lean). It uses the same field, compression games,
polynomial lemmas and oracle programs as the core proofs. The [query trace results](../../formal/akita296/model/ProtogaLattice/RoK/Queries.lean)
extend `ProtogaLattice.RoK.OracleComp` with ordered queries. The [full model build](../../formal/scripts/check_fresh_akita.sh)
also checks the independent recording, range, honest prover and extraction cost proofs.
The [import check](../../formal/scripts/check_current_imports.sh) keeps them outside the W24
verification path. The [shared audit](../../formal/tests/Meta/AxiomAudit.lean) resolves each
target by its full name and checks its axiom dependencies and compiled overrides.
[NOTICE](../../NOTICE) credits the adapted sources. The script checks both schedule files,
the bounded W20 predicates, the native projections and the generated W24 setup certificate.
The [native diagnostics](../../formal/akita296/README.md) identify the additional pinned inputs
used only for independent re-extraction.

[Opening acceptance](../../formal/akita296/Fresh24Accepted.lean) requires the W24 layout, an
accepting modeled verifier and successful terminal setup. [Registration](../../formal/akita296/PrefixRegistration.lean)
fixes aligned endpoints, a witness property implied by valid lane evidence, supported packing,
grouping and degree, arity and size bounds. A registered joint frame at degree 32 supplies these data.
[Extraction and indexed miss](../../formal/akita296/CreateExtraction.lean) require the certified
checkpoint and suffix, a finite wire type, a prover query bound Q and a positive budget b.
Extraction outputs imply acceptance and either a registered witness or a checkpoint break.
The miss bound remains `(Q + 1) * (draws * 32 / |E| + error) + (Q + 1) * 268 / b`.
Transferring this result to Rust requires native transcript and query correspondence.
The W23 submitted-proof checks do not discharge those W24 hypotheses.

## Which claims move to the frozen revision

The [full inventory][status] and [premise census][premises] preserve the statements and their
dependencies. The comparison script enumerates all 39 target names by test module.

| Historical group | Reason to replay it separately |
| --- | --- |
| 32 memory targets and six underlying Nebula claims | These refer to the whole-run challenge, carry, row and span layouts, step and close witnesses, dimensions or joined IVC. The open lane-memory proposition remains open. |
| Four registered opening targets | The checkpoint, ordinary registered, compact registered and compact Small results use the old lane frame. The replay keeps their checkpoint coupling, packing, query limits and miss and collision terms. Compact lane v2 remains available independently. |
| Three create targets | The six-lane real result and the eight-lane linked real and wire results use the pre-DR-041 statements, opening knowledge and, where applicable, linked midpoints and byte consumption. |

The [specialization][comparison] instantiates the general W24 registration at the original six lanes.
It checks the original headers, transcript and checkpoint conclusions with 21 audited results.
The historical audit also runs the step and close exporter and checks eight file hashes.
The active build omits the exporter, whole-run memory relation, block implementations and
six- and eight-lane assembly proofs. It retains the independent
[version 2 envelope checks](../../formal/tests/Exec/ExecPieceWire.lean) and
[parameter bounds](../../formal/ProtogaLattice/Spec/Parameters/Memory.lean).
These require neither the retired memory relation nor a second runtime path.
The lemma connecting envelope midpoints to the retired carry lives in the frozen audit.

## Replay

Use a separate checkout for the historical source and its locked Lean dependencies. From the current
repository root, with Git, elan and Python available, run the following commands.

```sh
frozen=72b62bf9d08a4b2915975bc870341a765b5dd119116b8eaee48228dfdd98970e
git worktree add --detach ../dr037-replay "$frozen"
(cd ../dr037-replay/formal && lake exe cache get && bash scripts/replay_dr037.sh)
python3 formal/scripts/check_retirement.py ../dr037-replay/formal formal
```

Keep this revision reachable when merging. The [weekly and manual job](../../.github/workflows/dr037.yml)
checks it independently. The [current Lean job](../../.github/workflows/lean.yml) checks the compiled
import graph, runs the active audit on pushes and runs W24 nightly or on demand.

[frozen]: https://github.com/LFDT-Nightstream/Nightstream/tree/72b62bf9d08a4b2915975bc870341a765b5dd119116b8eaee48228dfdd98970e
[status]: https://github.com/LFDT-Nightstream/Nightstream/blob/72b62bf9d08a4b2915975bc870341a765b5dd119116b8eaee48228dfdd98970e/formal/STATUS.md
[premises]: https://github.com/LFDT-Nightstream/Nightstream/blob/72b62bf9d08a4b2915975bc870341a765b5dd119116b8eaee48228dfdd98970e/formal/artifacts/claims-premises.tsv
[comparison]: https://github.com/LFDT-Nightstream/Nightstream/blob/72b62bf9d08a4b2915975bc870341a765b5dd119116b8eaee48228dfdd98970e/formal/akita296/PrefixComparison.lean
