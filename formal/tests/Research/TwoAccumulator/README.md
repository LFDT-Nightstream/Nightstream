# Two-accumulator refresh draft

The executable Lean reader reconstructs the fresh openings of both slots in linear work from a private trace. Extracting that trace from a prover that only submits an accepted proof remains open. The deployed protocol and its fold limit are unchanged.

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

## What the executable reader observes

[Reader.extract](History.lean) takes a fixed commitment key, a depth cap, an expected terminal state, an ordered list of frames and a separate private stream. Each [frame](Step.lean) names the selected slot, the fold kind, the challenge, the fresh commitment and the resulting commitment. A refresh also carries ten mixing challenges. The stream supplies just the updated slot's **mixed opening** after each fold. The frame order, challenges and commitments must come from an authenticated execution for this check to say anything about that execution.

For each frame the reader computes the expected slot and fold kind. It uses the prior opening directly on a light fold. On a refresh it recomputes the ten balanced trits and mixes them with the frame's reset challenges. Call the resulting vector `seed`. In either case the equation is `out = seed + c · fresh`. The reader solves for `fresh`, checks its norm is at most one, checks both commitments and updates exactly the selected slot. When R refreshes itself the same code reads R, writes R and leaves L alone.

- [reciprocal_mul](Inverse.lean) proves the executable inverse correct for every nonzero v1 challenge. The reader rejects zero or out-of-range challenges. An adversarial success bound must account for the zero case.
- [split and spec_rebase](Blocks.lean) connect the computed digits to the ten-column model for openings of norm at most 29,524. [rebase_decides](Lane.lean) preserves the lane decision with bound 1,280 given an accepted parent and short mixing challenges. [recover_lane_step](Lane.lean) recovers the fresh vector from the honest lane step's input and output openings when its challenge is short and nonzero.
- [extract_iff](History.lean) characterizes success for arbitrary supplied frames and observations. It covers matching lengths, the scheduled slot and mode, checked norms and commitments, the opening equations and both terminal slots. It does not check application constraints or derive challenges from proof bytes.
- [roundtrip](Capture.lean) proves exact recovery from the local recorder for any number of folds at a cap of at most 64. Each input must be ternary, with a nonzero short challenge and short reset coins. The bound after a refresh including its fresh term is 1,408. Each following light fold adds at most 128 to the selected slot's bound.

## Work and privacy

[recovered_history](Bound.lean) gives exactly `2n + 1` control units for an honest recorded run of n folds. The count covers one read and one output-list reversal step per fold and one terminal check. [extraction_linear](Work.lean) bounds both successful and failed runs by `n(C + 2) + C + 1`. For any fixed dimensions, cap and local pricing, `uniform_cost` derives C from the finite domains of the reachable cursor, frame and mixed output. No local function receives the prefix, a replay service or an earlier extractor.

[ring_budget](Products.lean) uses a more specific charge for width m and commitment rank κ. It allows two κ-by-m commitments per fold, m products for recovery, up to 10m for a refresh and at most 4,096 products for binary inversion. The total including control and terminal checks is at most `n(2κm + 11m + 4098) + 2κm + 1` in this model. This is an operation budget. It does not measure processor time or count compiler instructions.

[record_and_extract_linear](Bound.lean) includes recording from an honest prover's inputs under the same fixed-width cost model. The recorder retains n blocks of m ring elements plus n frames. A full serialized block uses 512m bytes before framing. The reader needs only two running openings between reads, but the list interface also stores its input and returned history.

**Treat the entire capture as private.** At fixed frames, [mixed_of_extracted](Bound.lean) regenerates the exact observations from any successfully extracted history. Together with `extract_iff` this makes the observations witness-equivalent on accepted inputs. They must stay out of the public proof and logs.

## What remains open

The deployed [compressed final proof](../../../../crates/protogalattice/src/lifecycle/compressed/mod.rs) has a running instance, a fresh commitment when applicable, an input state and a shared argument. It does not contain the two-slot stream. Even [LaneFinalProof](../../../../crates/protogalattice/src/lifecycle/final_proof.rs) supplies only the final mixed witness for its lane. Neither format implements this draft's two-accumulator protocol.

To prove knowledge soundness, construct the frames and observations from an admitted adversary's allowed interactions, charge their acquisition, and prove coverage for all accepted paths. Bind the frames, both slots and application transitions to the verified statement. Account for missing observations, collisions, disagreement and reference errors under the intended transcript model. The concrete reader proves a forward opening equation. The six reverse-walk results above remain conditional on their own hypotheses.

SuperNeo's [IvcWalk.covered](https://github.com/LFDT-Nightstream/SuperNeo-deprecated/blob/96fddfbc260ae200ef2796ad1af672c6315b38c1/formal/nightstream-fprime/NightstreamFPrime/Export/BoundedDepth/IvcWalk.lean#L598) uses its own terminal relation and depth bound. Its [closure premise](https://github.com/LFDT-Nightstream/SuperNeo-deprecated/blob/96fddfbc260ae200ef2796ad1af672c6315b38c1/formal/nightstream-fprime/SECURITY_MODEL.md#L1065-L1080) leaves the cost of composing extractors to the caller.

## Related work and verification

[SingleRefresh](../SingleRefresh.lean) carries the digit and lane proofs from `143d2de`. [CycloRefresh](../CycloRefresh/README.md) includes the working changes from `nico/cyclo-refresh-soundness`. Its [TwoRefresh](../CycloRefresh/TwoRefresh.lean) studies two successive refreshes of one accumulator. [SingleWarp](../SingleWarp.lean) preserves the WARP decoding and conditional history results. These are separate experiments with different hypotheses.

From `formal/`, run `lake build --wfail RefreshResearch` for the research modules and their audits, or `lake build --wfail` for the full package.

[ReaderChecks.lean](ReaderChecks.lean) exercises the first self-refresh at a small cap, an actual polynomial challenge, and malformed frames and openings. To cross the first self-refresh at depth 64 with the same one-word fixture, run this after the build.

```sh
lake env lean --stdin <<'LEAN'
import tests.Research.TwoAccumulator.ReaderChecks
#guard ProtogaLattice.Research.TwoAccumulator.Reader.Checks.agrees 64 4291
LEAN
```

The fixture uses a one-row key and repeated inputs to test the scheduler and opening arithmetic. It does not exercise a full application circuit.
