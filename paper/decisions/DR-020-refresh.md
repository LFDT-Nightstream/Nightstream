# DR-020: A refresh fold lifts the 64-fold cap

**Superseded by [DR-027](DR-027-stacked-claims.md#dropping-the-refresh) for v1, 2026-11-18.**
Proposed and implemented 2026-11-10. The decision to drop refresh dates to
2026-11-17. v1 again uses one slot and at most 64 steps.

Refresh replaced DR-004's boot proposal for extending runs. It amended
DR-002, DR-008, DR-017 and DR-018, including DR-018 item 6. The printed
boot did not compose across extractions (ERR-PGL-016). Refresh followed
SuperNeo's bounded-depth schedule at `577ca95` (SPEC §§2.5, 3, 8 and
Algorithms 3, 4, 6). Refreshing every step would have charged every step
for all the child commitments.

## 1. Two slots

The state hash bound two slot digests, their depths and the circuit
selector `pc`. Each slot held one accumulator and counted light folds
since its last refresh. The first step folded nothing. Later steps folded
the previous fresh instance into the slot for the circuit that made it.
The other digest passed through. Both circuits needed the same size,
public width, degree and link rows.

## 2. The light fold

DR-015's step incremented the slot depth. The circuit required `d < 64`
using six bits and one recomposition row. The [range gadget](../../formal/ProtogaLattice/Implementation/Circuits/Gadgets/Range.lean)
still checks `d < 2^k` for the fold index. In the two-slot design only
the depth had a cap. The terminal check used the bound at that depth.

## 3. The refresh fold

At depth 64 Rust selected refresh. The circuit itself allowed earlier
refreshes. It split the witness into sign-magnitude binary digits,
committed the ternary children, and checked their recombination against
the parent. One merged sum-check covered the fresh CCS, the parent's
claims and the ranges of all inputs. The fresh instance and all children
folded onto zero. This gave each input its own coefficient and avoided a
product of slacks for one distinguished child. The depth returned to zero.

At `T = 336`, 15 children were necessary to cover `(15 + 1 + 64)T = 26,880`.
DR-022 lowered `T` to 128 and [DR-024](DR-024-refresh-children.md) chose
14 children. Binary digits matched SuperNeo even though balanced ternary
would have needed fewer children.

## 4. The transcript

A separate pattern distinguished refresh under the light step's parameter
words. It bound the child commitments before the sum-check and drew `θ`
between `β` and `γ` to batch the ranges. Claims and fold coefficients
used fresh input first, then children in digit order. DR-023 changed the
decoder and DR-025 and DR-026 changed the permutation.

## 5. Soundness

The coefficients formed one vector challenge. The tree argument used a
base transcript and one variation per coordinate (Fenzi, Moghaddas and
Nguyen, ePrint 2023/846, Definition 2.29 and Lemma 7.1). With fixed
openings, the range check bounded each child before recombination.
A refresh then recovered a parent bounded by `2^K − 1` for `K` children,
independent of the length of the preceding run. The historical
`RefreshStepTreeSS` and `V1BoundedChain` required the tree and Module-SIS
conditions in the [original record](README.md#decision-history). DR-027 retired those targets.

Acceptance of a step alone never sufficed. The `refresh_of_zeros` vector
passed the step verifier on the initial slot and failed the final check.
The golden refresh tested acceptance only. Honest vectors also could not
distinguish an unreduced top digit from one reduced modulo two within
the stated bound.

## 6. Sizes

The original refresh circuit needed 927,521 rows, so both packages used
`2^20`. Emitting both peaked at 9.58 GB, up from 2.38 GB for one `2^18`
package. Unit 8 timed five interleaved rounds on an Apple M5 Pro with a
Lean emitter running. The light median was 1.577 s (1.548 to 1.659 s)
and the refresh median was 8.280 s (8.092 to 8.640 s). The final proof
carried both live witnesses. It grew from 65,708,609 bytes after two
steps to 385,342,373 after 66.
