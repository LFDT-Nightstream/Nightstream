import NightstreamFPrime.Export.BoundedDepth.PublicFoldOracle

set_option autoImplicit false

namespace NightstreamFPrime.Export.BoundedDepth.LightStageLoss

open NightstreamFPrime.Spec
open NightstreamFPrime.Spec.Folding.PiCCS.PaperJoint
open NightstreamFPrime.Lifecycle
open NightstreamFPrime.Lifecycle.PaperAlgebra
open NightstreamFPrime.Lifecycle.BoundedDepth
open NightstreamFPrime.Lifecycle.BoundedDepth.RandomOracle
open NightstreamFPrime.Export.BoundedDepth
open scoped BigOperators
open Classical

def StageBound
    {logicalWidth : Nat} {publicFits : ringDegree * publicRingColumns ≤ RingCarrierLayout.carrierWidth logicalWidth}
    {relation : ProductionKey.LogicalRelation logicalWidth publicFits}
    {ajtai : AjtaiKey (logicalWidth := logicalWidth) (publicFits := publicFits)}
    {circuitKeys : Fin 2 → CircuitKey logicalWidth publicFits} {step : AppState → AppWitness → AppState}
    {cubeFits : RingCarrierLayout.carrierWidth logicalWidth ≤ 2 ^ cubeVariables}
    (exports : TerminalBridge.Exports relation ajtai circuitKeys step cubeFits)
    {w tries : Nat} (seed : PublicReverseProgram.Seed w logicalWidth publicFits)
    (tapes : Nat → Fin tries → RomModel.Oracle logicalWidth publicFits) (eta : Nebula.EtaOracle.Oracle)
    (stage : Nat) (refresh : RefreshFork.Oracle logicalWidth publicFits) : Prop :=
    let s := fun (o : LightFork.Oracle logicalWidth publicFits) j =>
      PublicFoldOracle.publicSample ajtai circuitKeys exports seed tapes eta j (o, refresh)
    (𝔼 o, if ∃ a, PublicReverseHistory.target ajtai circuitKeys exports (s o stage) = some a ∧
      IvcWalk.WalkSucceeds ajtai a ∧ ¬ PublicFoldOracle.SameOpening a then (1:ℝ) else 0) <
      (𝔼 o, if PublicReverseHistory.StageLoss ajtai circuitKeys exports (s o stage) (s o (stage+1))
        then (1:ℝ) else 0) + 1 / ((2^97 : ℕ) : ℝ)

set_option maxRecDepth 2048 in -- fixed-size: 28 PiCCS rounds at the 128-bit classical budget
theorem at_classical_cap
    {logicalWidth : Nat} {publicFits : ringDegree * publicRingColumns ≤ RingCarrierLayout.carrierWidth logicalWidth}
    {relation : ProductionKey.LogicalRelation logicalWidth publicFits}
    {ajtai : AjtaiKey (logicalWidth := logicalWidth) (publicFits := publicFits)}
    {circuitKeys : Fin 2 → CircuitKey logicalWidth publicFits} {step : AppState → AppWitness → AppState}
    {cubeFits : RingCarrierLayout.carrierWidth logicalWidth ≤ 2 ^ cubeVariables}
    (exports : TerminalBridge.Exports relation ajtai circuitKeys step cubeFits)
    {w tries q : Nat} (seed : PublicReverseProgram.Seed w logicalWidth publicFits)
    (tapes : Nat → Fin tries → RomModel.Oracle logicalWidth publicFits) (eta : Nebula.EtaOracle.Oracle)
    (stage : Nat) (refresh : RefreshFork.Oracle logicalWidth publicFits) (seedBound : seed.QueryBound q)
    (stageCap : LightReverseClock.nestedFreshCap stage tries q ≤ 2^128) :
    StageBound exports seed tapes eta stage refresh := by
  unfold StageBound
  intro s
  rw [Nat.cast_pow, Nat.cast_ofNat]
  by_cases existsAttempt : Nonempty (IvcWalk.WalkAttempt logicalWidth publicFits)
  · exact (PublicFoldOracle.public_stage_loss_floor ajtai circuitKeys exports seed tapes eta seedBound
      existsAttempt.some stage refresh).trans_lt (add_lt_add_right (PublicFoldOracle.same_attempt_budget stageCap) _)
  · have none (o : LightFork.Oracle logicalWidth publicFits) :
        ¬ ∃ a, PublicReverseHistory.target ajtai circuitKeys exports (s o stage) = some a ∧
          IvcWalk.WalkSucceeds ajtai a ∧ ¬ PublicFoldOracle.SameOpening a := fun ⟨a,_⟩ => existsAttempt ⟨a⟩
    simp only [ite_eq_right (none _), Finset.expect_const_zero]
    apply add_pos_of_nonneg_of_pos
    · exact Finset.expect_nonneg fun _ _ => by split <;> norm_num
    · norm_num

end NightstreamFPrime.Export.BoundedDepth.LightStageLoss
