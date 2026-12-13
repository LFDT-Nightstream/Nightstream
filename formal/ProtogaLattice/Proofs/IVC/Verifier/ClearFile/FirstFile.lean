import ProtogaLattice.Implementation.IVC.Verifier.ClearFile.Submission

/-! # A supported one-step kind-14 file for the v1 reference application -/

namespace ProtogaLattice.Exec.IVC.Kind14Verifier
open Circuit AdaptiveFoldGame LaneCost
attribute [local instance] fact_nonSquare_v1
local notation "Q" => Params.v1Modulus

theorem tail_zero (a : Application) (z : Fin (2^a.logCols) → Fin Q)
    (k : Fin (2^19)) (hk : FreshSpanPrefix.count a ≤ k.val) :
    (spanLayoutC a.logCols (2^19) 64 41 v1LaneFirstColumn a.spans).encodeLaneC z k = 0 := by
  apply RqC.ext_coeff
  intro t
  have owner : spanOwner a.logCols 64 41 v1LaneFirstColumn a.spans k t = none := by
    unfold spanOwner
    split
    · rfl
    · split
      · split
        · rename_i h
          have endBound := spanPlace_end_le (Nat.zero_lt_of_lt h.2.1)
          unfold FreshSpanPrefix.count spanElements at hk
          omega
        · rfl
      · rfl
  simp only [LaneLayoutC.encodeLaneC, RqC.coeff_ofFn, spanLayoutC, owner]
  apply toZ_injective
  have h := congrFun (RqC.zcoeff_zero (q := Q) (N := 64)) t
  simpa [RqC.zcoeff, toZ_zero] using h.symm

variable {q r N M κ ℓ₀ ℓ₁ ℓz s ℓ₂ t : ℕ} [NeZero q]
  [Fact q.Prime] [Fact (NonSquare q r)] [NeZero N]
  (X : LaneIVC q r N M κ ℓ₀ ℓ₁ ℓz s ℓ₂ t)

theorem first_fold_zero (ps : X.ProverState) (k : Fin (2^ℓ₁))
    (h : ps.run.w k = 0) (hw : ps.w k = 0) : (X.fold ps).2.w k = 0 := by
  simp only [LaneIVC.fold, laneHonestStep, withTab, withTab₂, Pi.add_apply, Pi.smul_apply,
    hw, h, smul_zero, add_zero]

def firstBytes (hq : q ≤ 2^64) (live : Fin (2^ℓ₁ + 1)) (lay : X.Layout)
    (z0 : Fin X.zw → Fin q) (ω : Fin X.ww → Fin q) : List UInt8 :=
  let ps := X.proveStep lay z0 0 (X.startState z0) ω
  Kind14File.encode X hq live ⟨ps.run.acc, ps.fresh, (X.fold ps).1, (X.fold ps).2.w⟩

theorem first_file (hq : q ≤ 2^64) (live : Fin (2^ℓ₁ + 1))
    (lay : X.Layout) (complete : X.Complete lay) (cap : 1 ≤ X.L)
    (tail : ∀ (z : Fin (2^ℓz) → Fin q) (k : Fin (2^ℓ₁)), live.val ≤ k.val → X.lay.encodeLaneC z k = 0)
    (z0 : Fin X.zw → Fin q) (ω : Fin X.ww → Fin q) (valid : X.valid z0 ω) :
    verify X hq live 1 (List.ofFn z0) (List.ofFn (X.F z0 ω)) (some (firstBytes X hq live lay z0 ω)) = some () := by
  let ps := X.proveStep lay z0 0 (X.startState z0) ω
  let p : Kind14File.Proof X := ⟨ps.run.acc, ps.fresh, (X.fold ps).1, (X.fold ps).2.w⟩
  refine (accepts ..).mpr ⟨z0, X.F z0 ω, some p, rfl, rfl, ⟨rfl, ?_⟩, ?_⟩
  · intro k hk
    exact first_fold_zero X ps k rfl (tail _ k hk)
  · exact complete z0 [ω] ⟨valid, trivial⟩ cap

def reference : Application :=
  ⟨17, by decide, chainApp.block, chainApp.block.fields,
    laneFprimeOn_v1_fits (by decide) le_rfl⟩

set_option maxRecDepth 4096 in
def firstSubmission (seed : Fin 32 → UInt8) (z0 : Fin 4 → Fin Q) : Kind14History.Submission :=
  let key : KeyInput := ⟨seed, reference⟩
  let lay := v1LaneLayout reference.room (List.ofFn seed) reference.block reference.spans
  ⟨reference, 1, List.ofFn z0, List.ofFn (chainF z0),
    some (firstBytes key.lane (by decide) (liveWidth key) lay z0 (chainApp.witness z0))⟩

set_option maxRecDepth 4096 in
theorem first_reference (seed : Fin 32 → UInt8) (z0 : Fin 4 → Fin Q) :
    let sub := firstSubmission seed z0
    sub.steps = 1 ∧ sub.file.isSome = true ∧
      verifyV1 (sub.key seed) sub.steps sub.start sub.finish sub.file = some () := by
  refine ⟨rfl, rfl, ?_⟩
  change verifyV1 ⟨seed, reference⟩ 1 (List.ofFn z0) (List.ofFn (chainF z0)) (firstSubmission seed z0).file = some ()
  let key : KeyInput := ⟨seed, reference⟩
  have hw := chainApp.block_complete z0
  have finish : key.lane.F z0 (chainApp.witness z0) = chainF z0 := hw.2
  rw [← finish]
  exact first_file key.lane (by decide) (liveWidth key)
    (v1LaneLayout reference.room (List.ofFn seed) reference.block reference.spans)
    (v1Lane_complete reference.room (List.ofFn seed) reference.block reference.spans reference.fits
      chainApp.block.fitsSpans_fields).1 (by change 1 ≤ 64; decide)
    (tail_zero reference) z0 (chainApp.witness z0) hw.1

end ProtogaLattice.Exec.IVC.Kind14Verifier
