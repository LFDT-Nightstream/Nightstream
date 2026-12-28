import tests.V1R.TwoSlotRDirectCloseAlignedSolvedHonest
import tests.Meta.AxiomAudit

/-!
# Variant R at its sizes: runs that the game on two committed tables accepts, with the
accumulators of each aligned map

Decision record: `paper/decisions/DR-051-final-proof-size-reduction.md`, section 17.

`V1RDirectCloseAlignedSolvedNonVacuous` states its runs for every shape that a map hosts, with
the shape of one accumulator for at most 4,290 steps alone. On the map with one accumulator
that is every shape, so past 4,290 steps it names no run. Here the shape is fixed on each map:
both accumulators on the two maps that host both, at every number of steps, and the one
accumulator on the third map for at most 4,290 steps. The game is that of `rAlignedSolved`,
whose main sum-check is over the two committed tables.

* `AlignedWitnessAt`, `alignedWitnessAt_of`: runs of the reference application that the game
  accepts at one shape on one map.
* `V1RAlignedGroupsWitness`, `v1RAlignedGroupsWitness`: **the three maps at the deployed
  instance.**
-/

namespace ProtogaLattice.Tests.TwoSlotRDirectCloseAlignedGroupsHonest

open Finset Equiv ProtogaLattice ProtogaLattice.Math ProtogaLattice.Protocols
  ProtogaLattice.Protocols.IVC
  ProtogaLattice.Protocols.TwoSlot ProtogaLattice.Protocols.HashAccumulation
  ProtogaLattice.Protocols.HashAccumulation.CompiledStep ProtogaLattice.RoK
  ProtogaLattice.RoK.HashTree ProtogaLattice.Compression ProtogaLattice.Compression.Game
  ProtogaLattice.Exec
  ProtogaLattice.Exec.IVC ProtogaLattice.Exec.IVC.LaneTwoSlotIVC
  ProtogaLattice.Exec.IVC.LaneTwoSlotIVC.VariantR ProtogaLattice.Exec.Circuit
  ProtogaLattice.Exec.Circuit.TwoSlotStep ProtogaLattice.Tests.TwoSlotClosed
  ProtogaLattice.Tests.AccumulationCompiledV1 ProtogaLattice.Tests.CertTagsR
  ProtogaLattice.Tests.AccumulationCompiledR
  ProtogaLattice.Tests.AccumulationStepR
  ProtogaLattice.Tests.TwoSlotRInstance ProtogaLattice.Tests.TwoSlotRSteps
  ProtogaLattice.Tests.TwoSlotRRun ProtogaLattice.Tests.TwoSlotRIdeal
  ProtogaLattice.Tests.TwoSlotRNonVacuity
  ProtogaLattice.Tests.TwoSlotRTen ProtogaLattice.Tests.TwoSlotRIdealRun
  ProtogaLattice.Tests.TwoSlotRProverExplicit
  ProtogaLattice.Tests.TwoSlotRDirectClose ProtogaLattice.Tests.TwoSlotRDirectCloseRun
  ProtogaLattice.Tests.TwoSlotRDirectCloseCompression
  ProtogaLattice.Tests.TwoSlotRDirectCloseCompact
  ProtogaLattice.Tests.TwoSlotRDirectCloseCoin
  ProtogaLattice.Tests.TwoSlotRDirectCloseSetup
  ProtogaLattice.Tests.TwoSlotRDirectCloseAccSetup
  ProtogaLattice.Tests.TwoSlotRDirectCloseAccHonest
  ProtogaLattice.Tests.TwoSlotRDirectCloseCubedHonest
  ProtogaLattice.Tests.TwoSlotRDirectCloseCubed
  ProtogaLattice.Tests.TwoSlotRDirectCloseHidden
  ProtogaLattice.Tests.TwoSlotRDirectCloseHiddenCells
  ProtogaLattice.Tests.TwoSlotRDirectCloseHiddenHonest
  ProtogaLattice.Tests.TwoSlotRDirectCloseAligned
  ProtogaLattice.Tests.TwoSlotRDirectCloseAlignedHonest
  ProtogaLattice.Tests.TwoSlotRDirectCloseAlignedSolved
  ProtogaLattice.Tests.TwoSlotRDirectCloseAlignedSolvedHonest
  ProtogaLattice.Tests.TwoSlotRCubeCount ProtogaLattice.Tests.TwoSlotRBlockFit
  ProtogaLattice.Tests.TwoSlotRSharedLane ProtogaLattice.Tests.AccVerifierR
  ProtogaLattice.Exec.IVC.DirectFresh ProtogaLattice.Exec.IVC.DirectFresh.SharedLane
open ProtogaLattice.Params.TwoSlot (limit digitRange)
open ProtogaLattice.Params.TwoSlot (limit digitRange)

attribute [local instance] fact_nonSquare_v1 fact_towerNonSquare_v1 fact_five_lt_v1
attribute [local instance high] neZero_64
local notation "Q" => Params.v1Modulus

/-- **Runs of the reference application that the game accepts at the shape `s` on one map**:
for every number of steps `1 ≤ n < q` within `cap` there are an initial state and witnesses of
a run on the schedule of `n` steps such that, on every choice of lattice layouts, the clear
final verifier accepts the honest claim and the game of `rAlignedSolved` accepts with
probability 1 (`AlignedSolvedAcceptsRun`). -/
def AlignedWitnessAt (fbase tbase : ℕ) (s : AccShape)
    (bases : AlignedBases s.hosted fbase tbase) (cap : ℕ → Prop) (params : List ℕ)
    (seed : List UInt8) (T : V1Tags) : Prop :=
  ∀ (circuits : Slots (LaneStepCircuit Q 64 6 20 21 4))
    (words : Slots (List ℕ)) (n : ℕ), 0 < n → n < Q → cap n →
    let X := rSteps 9 nine_children params seed circuits chainApp.block T
      (rSideGadgets 9 params seed circuits chainApp.block T)
      (rLays chainApp.block.fields) words
    let R := rScheme 9 nine_children params seed circuits chainApp.block T
      (rSideGadgets 9 params seed circuits chainApp.block T)
      (rLays chainApp.block.fields) words
    ∃ (z0 : X.shape.State) (ωs : List X.shape.Witness),
      ωs.length = n ∧ R.ScheduledRun base z0 ωs ∧
        ∀ lat : ∀ kind, X.Layout kind,
          AlignedSolvedAcceptsRun 9 nine_children params seed circuits chainApp.block T
            (rLays chainApp.block.fields) words params lat z0 ωs s bases

theorem alignedWitnessAt_of {fbase tbase bound : ℕ} {hosts : AccShape → Prop}
    {bases : ∀ s, hosts s → AlignedBases s.hosted fbase tbase} {params : List ℕ}
    {seed : List UInt8} {T : V1Tags}
    (runs : V1RAlignedSolvedNonVacuousAt fbase tbase bound hosts bases params seed T)
    (s : AccShape) (host : hosts s) (hosted : 1 ≤ s.hosted) (cap : ℕ → Prop)
    (early : ∀ n, cap n → s.hosted = 1 → n ≤ 4290) :
    AlignedWitnessAt fbase tbase s (bases s host) cap params seed T :=
  fun circuits words n positive short within => by
    obtain ⟨z0, ωs, length, run, accepts⟩ := runs.2.2 circuits words n positive short
    exact ⟨z0, ωs, length, run, fun lat => accepts lat s host hosted (early n within)⟩

/-- **The game on two committed tables accepts runs with the accumulators of each map, at the
deployed instance with 9 children.**

* On the map with one aligned block of `2^26` cells and on the map with two aligned blocks of
  `2^25`, at the shape of both accumulators: runs of every number of steps `1 ≤ n < q`.
* On the map with one aligned block of `2^25` cells, at the shape of the light kind's
  accumulator alone: runs of every number of steps `1 ≤ n ≤ 4290`. A longer run has an
  accumulator of the refresh kind, which that map does not host. -/
def V1RAlignedGroupsWitness : Prop :=
  AtDeployed (AlignedWitnessAt (160 * 2 ^ 21) (192 * 2 ^ 21) bothAccumulatorsShape
      (bothBlockBases _) fun _ => True) ∧
    AtDeployed (AlignedWitnessAt (144 * 2 ^ 21) (176 * 2 ^ 21) bothAccumulatorsShape
      (bothTablesBases _) fun _ => True) ∧
    AtDeployed (AlignedWitnessAt (144 * 2 ^ 21) (160 * 2 ^ 21) oneAccumulatorShape
      (oneBlockBases _ le_rfl) fun n => n ≤ 4290)

theorem v1RAlignedGroupsWitness : V1RAlignedGroupsWitness :=
  ⟨fun base seed => alignedWitnessAt_of (v1RDirectCloseAlignedSolvedNonVacuous.1 base seed)
      bothAccumulatorsShape trivial (by decide) _ fun _ _ one => absurd one (by decide),
    fun base seed => alignedWitnessAt_of (v1RDirectCloseAlignedSolvedNonVacuous.2.1 base seed)
      bothAccumulatorsShape trivial (by decide) _ fun _ _ one => absurd one (by decide),
    fun base seed => alignedWitnessAt_of (v1RDirectCloseAlignedSolvedNonVacuous.2.2 base seed)
      oneAccumulatorShape le_rfl le_rfl _ fun _ within _ => within⟩

end ProtogaLattice.Tests.TwoSlotRDirectCloseAlignedGroupsHonest

#audit_axioms ProtogaLattice.Tests.TwoSlotRDirectCloseAlignedGroupsHonest.alignedWitnessAt_of
#audit_axioms ProtogaLattice.Tests.TwoSlotRDirectCloseAlignedGroupsHonest.v1RAlignedGroupsWitness
