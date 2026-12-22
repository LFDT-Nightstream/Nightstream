# Two-accumulator refresh draft

This experiment studies how to reconstruct a history by reading one predecessor per fold from a fixed view. The reader and its input are parameters. Building that reader from an accepted Nightstream proof remains open. The deployed protocol and its fold limit are unchanged.

## Which accumulator changes?

[Schedule.lean](Schedule.lean) follows Algorithms 3 and 5 of the [SuperNeo specification](https://github.com/LFDT-Nightstream/SuperNeo-deprecated/blob/96fddfbc260ae200ef2796ad1af672c6315b38c1/SPEC.md#L418-L425). The previous circuit selects the slot to update. The depth of that slot determines whether to run the light or refresh circuit. A light fold increments the selected depth. A refresh resets it to zero. The circuit that just ran selects the next slot.

The base application step initializes both slots. It counts as zero folds. With a cap of 64, [Checks.lean](Checks.lean) checks the following boundaries.

| Completed folds | Light depth | Refresh depth | Next slot |
| ---: | ---: | ---: | --- |
| 64 | 64 | 0 | Light |
| 65 | 0 | 0 | Refresh |
| 512 | 50 | 7 | Light |
| 4,289 | 0 | 64 | Refresh |
| 4,290 | 0 | 0 | Refresh |
| 4,291 | 0 | 1 | Light |

`all_depths_bounded` applies to any cap and fold count starting from the base state. `Schedule.self_refresh` resets a selected, full refresh slot while preserving the light depth. These results concern the scheduler. They say nothing about the validity of an opening.

## Six results and their hypotheses

All six are in `ProtogaLattice.Research.TwoAccumulator.LocalWalk`. The [axiom audit](../TwoAccumulator.lean) checks each declaration.

| Declaration | What it establishes |
| --- | --- |
| [time](Walk.lean) | If each reached read reports cost at most c, the sum of reported costs for n reads is at most n × c. |
| [loss](Walk.lean) | If every bad history outside a global exception has a collision or failed stage, bounds on reached stages add to the global exception probability. |
| [closure_by_comparison](Comparison.lean) | Given the same coverage condition, valid answers that open, and references preserving the original tape distribution, each stage costs at most the sum of four probabilities. These cover collision, missing local opening, failed reference and disagreeing openings. |
| [reference_from_a1](Reference.lean) | HyperNova Assumption 1 supplies an efficient reference with its stated error if the projected one-fold adversary is admitted. Efficiency and admission are supplied predicates. |
| [light_predecessor](Predecessor.lean) | Given a linear commitment, the output equation with unit parent coefficient and a fresh opening, subtraction yields a parent opening. |
| [refresh_predecessor](Predecessor.lean) | Given all 14 child openings and the weighted commitment equation, recomposition yields a parent opening. The generic lemma also covers the ten-digit case in `Checks.compact_predecessor`. |

## What remains open

1. Define a reader for the actual terminal proof and show that the transcript binds the selected slot, both prior accumulators and the application state. Prove that every bad history is covered, including a refresh of the refresh slot. SuperNeo's [IvcWalk.covered](https://github.com/LFDT-Nightstream/SuperNeo-deprecated/blob/96fddfbc260ae200ef2796ad1af672c6315b38c1/formal/nightstream-fprime/NightstreamFPrime/Export/BoundedDepth/IvcWalk.lean#L598) uses its own terminal relation and depth bound.
2. Show how the reader obtains the required openings, checks their norms and proves the correct lane equations at every reached prefix. Bound the collision, missing-opening and disagreement terms for those prefixes. Justify admission and the reference error for each projection under the intended hash model.
3. Account for constructing the view and computing each answer. A read could hide a recursive extraction. A linear sum of supplied costs alone cannot rule that out. SuperNeo also treats [closure as a premise](https://github.com/LFDT-Nightstream/SuperNeo-deprecated/blob/96fddfbc260ae200ef2796ad1af672c6315b38c1/formal/nightstream-fprime/SECURITY_MODEL.md#L1065-L1080).

## Related work and verification

[SingleRefresh](../SingleRefresh.lean) carries the digit and lane proofs from `143d2de`. [CycloRefresh](../CycloRefresh/README.md) includes the working changes from `nico/cyclo-refresh-soundness`. Its [TwoRefresh](../CycloRefresh/TwoRefresh.lean) studies two successive refreshes of one accumulator. [SingleWarp](../SingleWarp.lean) preserves the WARP decoding and conditional history results. These are separate experiments with different hypotheses.

From `formal/`, run `lake build --wfail RefreshResearch` for the research modules and their audits, or `lake build --wfail` for the full package.
