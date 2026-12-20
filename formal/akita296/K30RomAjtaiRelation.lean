import K30RomAjtaiLayout

set_option autoImplicit false
set_option maxRecDepth 8192
set_option maxHeartbeats 200000
set_option synthInstance.maxSize 512

namespace ProtogaLattice.Akita.K30.Change.Rom.Ajtai

open Exec Exec.IVC Exec.Compress Math Relations Compression Compression.Verifier Compression.Algebra
open NightstreamFPrime.Spec.Compression.Akita
open scoped Matrix
attribute [local instance] Circuit.fact_nonSquare_v1 fieldAlgebra K30.quadratic

noncomputable section

variable (A : Fresh.Key) (V : Targets) (e : Values) (W : Table)

private theorem commitment (c : Fin 4) {i l : ℕ} (row : i < 17) (lane : l < 2 ^ 6) :
    ringLeft (2 ^ 6) (2 ^ 19) ((layout A).form c (List.replicate 25 0))
      (sliceOf (F := Fresh.F) W (witness c)) i l =
    algebraMap Fresh.F E (cells (lv := 6) ((A *ᵥ read W c) ⟨i, row⟩) l) := by
  change ℕ → Fresh.F at W
  simp only [ringLeft, Verifier.Params.form, ite_eq_left (show i < (layout A).rows from row)]
  rw [Matrix.mulVec, dotProduct, cells_sum, map_sum, ← Fin.sum_univ_eq_sum_range]
  refine Finset.sum_congr rfl fun j _ => ?_
  rw [cells_mul _ _ lane, ringMul_map]
  refine (mul_congr_left lane (fun h _ => ?_) _).trans (mul_congr_right _ _ _ fun h lt => ?_)
  · simp only [layout]
    rw [keyOf, dite_eq_left row, dite_eq_left j.isLt]
  · simp only [sliceOf, read, sliceWitness, cells_cf_symm _ lt]

private theorem right (c : Fin 4) {i : ℕ} (row : i < 17) (l : ℕ) :
    (layout A).right (statement A V e c) i l =
      algebraMap Fresh.F E (cells (lv := 6) (V c ⟨i, row⟩) l) := by
  rw [Verifier.Params.right, ite_eq_left (show i < (layout A).rows from row)]
  simp only [statement, row, dite_true]

theorem holds : Valid A V e W → Holds A V W := by
  intro valid c
  obtain ⟨rings, -, lookup⟩ := valid c
  constructor
  · rw [NormModel.vecNorm_le_iff]
    intro j
    rw [negaNorm_norm, negaInfNorm_le_iff]
    intro h
    have lt : 2 ^ 6 * j.val + h.val < 2 ^ 25 := by
      have hj : j.val < 2 ^ 19 := j.isLt
      omega
    obtain ⟨v, hv, eq⟩ := lookup rfl _ lt
    have coeff := congrFun ((Nega.cf Fresh.F 64).apply_symm_apply
      (fun k => W ((witness c).offset + (2 ^ 6 * j.val + k.val)))) h
    change W ((witness c).offset + (2 ^ 6 * j.val + h.val)) = tableValue (F := Fresh.F) 1 v at eq
    exact (congrArg cabs (coeff.trans eq)).le.trans (cabs_tableValue hv)
  · funext i
    refine eq_of_cells (lv := 6) fun l lane => (algebraMap Fresh.F E).injective ?_
    have ring := rings i (by change i.val < 18; omega) l lane
    exact (commitment A W c i.isLt lane).symm.trans (ring.trans (right A V e c i.isLt l))

private def evaluations : Values := fun c l =>
  ringLeft (2 ^ 6) (2 ^ 19) ((layout A).form c (List.replicate 25 0))
    (sliceOf (F := Fresh.F) W (witness c)) 17 l

theorem represent : Holds A V W → ∃ e, Valid A V e W := by
  change ℕ → Fresh.F at W
  intro short
  refine ⟨evaluations A W, fun c => ⟨fun i hi l lane => ?_,
    fun y hy => absurd hy (Nat.not_lt_zero y), fun _ y hy => ?_⟩⟩
  · change i < 18 at hi
    change l < 64 at lane
    by_cases row : i < 17
    · rw [right A V (evaluations A W) c row, ← (short c).2]
      exact commitment A W c row lane
    · have eq : i = 17 := by omega
      subst i
      change _ = if h : l < 64 then evaluations A W c ⟨l, h⟩ else 0
      rw [dite_eq_left lane]
      rfl
  · change y < 2 ^ 25 at hy
    change ∃ v < 2 * 1 + 1, W ((witness c).offset + y) = tableValue (F := Fresh.F) 1 v
    apply exists_tableValue (q := Params.v1Modulus)
    have small := cabs_witnessCell (lv := 6) (ℓ₁ := 19) (read W c) (short c).1 y
    have inside : y / 2 ^ 6 < 2 ^ 19 := by omega
    simp only [witnessCell, dite_eq_left inside, read, sliceWitness,
      cells_cf_symm _ (Nat.mod_lt y (show 0 < 2 ^ 6 by decide)), Nat.div_add_mod] at small
    exact small

end
end ProtogaLattice.Akita.K30.Change.Rom.Ajtai

#audit_axioms ProtogaLattice.Akita.K30.Change.Rom.Ajtai.holds
#audit_axioms ProtogaLattice.Akita.K30.Change.Rom.Ajtai.represent
