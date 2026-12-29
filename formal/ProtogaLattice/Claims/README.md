# Public protocol claims and their assumptions

Public names below omit the `ProtogaLattice.Claims` prefix.
Each theorem's signature gives its hypotheses.
[DEVIATIONS.md](../../DEVIATIONS.md) tracks the gaps between the formal experiments
and the deployed verifier.

| Question | Public statements |
| --- | --- |
| What changed in the fold? | [Paper construction](Fold/Paper.lean) and [repaired fold](Fold/Repaired.lean) |
| When does an augmented step encode a valid transition? | [General F′](FPrime/Transition.lean) and [v1 layout](FPrime/V1.lean) |
| How do constraints represent an execution? | [Compiler](Compiler/Compatibility.lean), [CCS encoding](CCS/Encoding.lean) and [linearization](CCS/Linearization.lean) |
| How do memory events bind to the execution? | [Nebula memory](Nebula/Memory.lean) and [event binding](Nebula/EventBinding.lean) |
| Which recursive proofs should pass? | [v1 completeness](IVC/Completeness.lean) and [verifier checks](Security/Deployed/Verifier.lean) |
| What can an extractor recover? | [General knowledge soundness](IVC/KnowledgeSoundness.lean), [clear proofs](#kind-14-history-extraction) and [compressed proofs](#terminal-compression) |
| Which resources does a claim charge? | [Machine costs](Cost/Bounds.lean), [recursive updates](IVC/RecursiveUpdate.lean) and [primitive games](Security/Primitives.lean) |

## Kind-14 history extraction

First check which outputs count as success. For `4 + 4 < 2 ^ ℓz` and a fitting v1 layout,
[IVC.v1_knowledge_sound](IVC/V1KnowledgeSoundness.lean) assumes fold knowledge,
closure under extraction, an admitted initial stage and a depth bound.
A valid result can be a run witness, a state-hash collision or a Module-SIS solution.
The [test target `V1LaneKnowledge`](../../tests/Exec/ExecLaneFPrime.lean) and the public
claim both use `v1Lane_knowledgeSound`. Compare the [audit entry](../../STATUS.md#testsexecexeclanefprime)
with the [assumptions](../../../TRUST.md#4-assumptions-and-cited-theorems).
[OpenSecurity.adaptive_ivc](Security/Open/Security.lean) requires the run witnesses.

For submitted bytes, [HistoryExtraction.adaptive_ivc_from_submissions](History/Extraction/Submission.lean)
assumes [OneStage](../Proofs/History/Extraction/Opening/Chain.lean) for each admitted attacker.
At each reached prefix, an opening machine must meet its budget and error bound on
the tapes that reach that prefix. The theorem adds the stage errors to bounds for
keyed state collisions, reached accumulator collisions and seeded Module-SIS.
These bounds must apply to the selected chain and its reporter budgets.
[HistoryExtraction.kind14_extraction](History/Extraction/Kind14.lean) uses the
pinned argument encoding and depth 64.

In [PrimitiveSecurity.compact_split_keyed_history](Security/Primitives.lean), each
admitted attacker can have its own extractor. That extractor must satisfy both bounds
on missing reports and reached accumulator collisions. The keyed state and seeded
Module-SIS bounds apply to the projected reporter. See the
[history proofs](../Proofs/History/README.md) for the frozen statement.

## Extraction cost

[RecursiveUpdate.compact_adaptive_chain](IVC/RecursiveUpdate.lean) takes a chain,
a machine for the initial record and a polynomial bound on that record's width.
It bounds the final record width and counts the machine's finite control.
The [submitted-byte construction](History/Extraction/Submission.lean) still uses
finite tables for root decoding and history selection.

[Retry.interactive_fold_compact](Fold/Retry.lean) requires a compact driver for every
admitted prover in the public-coin experiment. Constructing that driver and justifying
a transfer to the fixed Poseidon2 verifier remain separate obligations. For the
replay assumptions, see [checkpoint lookup](History/CheckpointLookup.lean),
[replay](History/Replay.lean) and [terminal recovery](History/TerminalRecovery.lean).

## Terminal compression

[TerminalCubic.kind15_registered_fixed_transfer](Compression/TerminalCubic.lean)
uses the pinned seed, a supplied key, four lookups and the specified table layout
with `4 + 4 < 2 ^ e`.
For each admitted attacker, it requires a checkpoint coupling that preserves the
false-history probability. The transfer loss sums the supplied bounds on misses,
digest collisions, capacity collisions and Module-SIS breaks. The checkpoint
extractor for the root through level six remains open.

[CompressedHistory.compressed_history_of_admitted_transfer](Compression/History.lean)
also needs fitting blocks, the setup premises, fold knowledge, closure and an attacker
within budget. Its [transfer hypothesis](../Proofs/Compression/Transfer/AdmittedTransfer.lean)
requires coverage of the reference verifier's accepted statements. The strategy
that bounds false histories must itself produce an admitted first stage.
The [multi-seed targets](Security/Open/Security.lean) concern a hypothetical verifier family.

## Cost and open obligations

The [proposition list](../../artifacts/open-claims.txt) includes both proved and
refuted targets. Compare [OpenCost](Security/Open/Cost.lean) with the
[cost theorems](Cost/Bounds.lean). `Cost.unbounded_key_preparation` refutes a
polynomial bound for the complete key with unbounded column exponents.
`Cost.bounded_key_preparation` proves one under the
[column cap of 30](../Implementation/Machines/Cost/Lane.lean).

The [premise list](../../artifacts/claims-premises.tsv) records proof arguments and
fields of structures. A `.*` suffix flags a type that can still contain a proof.
For the exact quantifiers, read the declaration. The [premise audit](../../tests/Meta/PremiseAudit.lean)
checks that each public theorem applies a single source theorem outside this directory.

For comparison with [HyperNova](https://eprint.iacr.org/2023/573), see Definitions
7 through 12 and 29 and Appendix H.3. The v1 claims cover one application per run.
Multi-function dispatch, zero knowledge, CycleFold and nlookup fall outside that scope.
