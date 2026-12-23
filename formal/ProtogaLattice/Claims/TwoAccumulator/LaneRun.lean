import ProtogaLattice.Proofs.Folding.TwoSlot.LaneRun

/-! # Honest two-slot run: the lane decision on both slots after any number of folds -/

namespace ProtogaLattice.Claims.TwoAccumulator

open ProtogaLattice.Exec ProtogaLattice.Exec.TwoSlot ProtogaLattice.Params ProtogaLattice.Math
  ProtogaLattice.Protocols ProtogaLattice.Protocols.TwoSlot ProtogaLattice.Relations
open scoped Matrix

/-- At a cap of at most 64 and an index cube of at least 64 points, start both slots at the zero
accumulator and run any list of inputs, each with a ternary fresh witness that satisfies the CCS
on its public state and with short reset coins. Then the schedule is the one after that many
folds, both depths are within the cap, and the lane decision accepts each slot's accumulator and
opening at bound `1408 + 128 · depth`. A further valid input that is not yet folded lies in the
fresh lane relation at bound one for its own commitment and public state. Both circuit kinds use
the same CCS here. The fold challenges come from the lane transcript hash `xof`, and the reset
coins are inputs, not transcript outputs. -/
theorem lane_run_decides {κ ℓ₀ ℓ₁ ℓz s ℓ₂ t M r : ℕ} [Fact (NonSquare v1Modulus r)]
    (xof : LaneHash v1Modulus r 64 κ ℓ₀ ℓ₁ s ℓ₂ t)
    (cs : FqCCS v1Modulus (2 ^ (ℓ₀ + ℓ₁)) (2 ^ ℓz) s) (lay : LaneLayoutC ℓz (2 ^ ℓ₁) 64)
    (idx : (Fin ℓ₀ → Bool) ≃ Fin M) (bits : Fin (s + 2) ↪ (Fin ℓ₂ → Bool))
    (A : Matrix (Fin κ) (Fin (2 ^ ℓ₁)) Word) (pp : List UInt8)
    {cap : ℕ} (fits : cap ≤ 64) (wide : 64 ≤ M)
    (inputs : List (LaneInput cs.w ℓ₁)) (valid : ∀ input ∈ inputs, input.Valid cs lay)
    (pending : LaneInput cs.w ℓ₁) (ready : pending.Valid cs lay) :
    let last := laneRun xof cs lay idx bits A pp cap laneStart inputs
    last.schedule = afterFolds cap inputs.length ∧ last.schedule.within cap ∧
      (∀ i, laneDecide lay idx bits cs A (limit (last.schedule.depths.get i))
        (last.slots.get i).acc (last.slots.get i).w = true) ∧
      CCSFreshRelLane (negaCoeffRep v1Modulus 64) (negaNorm v1Modulus 64) (A.map RqC.toRq)
        (lay.span.toLayout v1Modulus) cs.toSpec cs.pubSet (cs.pubVals pending.state) 1
        (fun i => RqC.toRq ((A *ᵥ pending.fresh) i)) fun j => RqC.toRq (pending.fresh j) :=
  Exec.TwoSlot.lane_run_decides xof cs lay idx bits A pp fits wide inputs valid pending ready

end ProtogaLattice.Claims.TwoAccumulator
