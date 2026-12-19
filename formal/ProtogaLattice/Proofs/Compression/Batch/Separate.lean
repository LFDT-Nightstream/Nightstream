import ProtogaLattice.Proofs.Compression.Batch.Allowance

/-! # Ten-bit soundness and extraction with a separate oracle query budget -/

namespace ProtogaLattice.RoK.Batch

open Gates Profile Finset
open scoped Classical BigOperators
attribute [local irreducible] Check verify decode Profile.Verify Profile.Invalid
set_option maxRecDepth 4096

variable {e k : ℕ} (P : Profile e k)
  {Tape : Type} [Fintype Tape] [Nonempty Tape] (A : Tape → Prover k)
  (header : Tape → SampleSpace (Row k) → List UInt8) (gates calls : Tape → ℕ)

omit [Nonempty Tape] in
theorem separate_numerical (localCap : meanSize gates ≤ 2^63) (queryCap : meanSize calls ≤ 2^10) :
    replayError + 1/2^12 + (meanSize gates + meanSize calls * 2^53) / 2^76 < 1/2^10 := by
  refine lt_of_le_of_lt (add_le_add le_rfl (div_le_div_of_nonneg_right
    (add_le_add localCap (mul_le_mul_of_nonneg_right queryCap (by positivity))) (by positivity))) ?_
  norm_num [replayError,retryLoss,circuitBudget,fee,retries]

theorem affine_queries
    (adm : ∀ r, Meter (Query k) ∅ (A r) (gates r) (calls r))
    (hard : MatrixMSIS (2^116) (1/2^12)) :
    let n := fun r => gates r + calls r * 2^53
    let p := 𝔼 r, P.falsePosted (A r) (header r)
    let loss := 𝔼 r, P.deliveryLoss (A r) (header r) (n r)
    (∀ r, n r ≤ 2^76 → ∀ T : Fin (planFor (n r)).attempts → Coins,
      Build id ∅ (P.extract (A r) T) (2^116)) ∧
    p ≤ loss ∧
    loss ≤ replayError + 1/2^12 + (meanSize gates + meanSize calls * 2^53) / 2^76 ∧
    (meanSize gates ≤ 2^63 → meanSize calls ≤ 2^10 → loss < 1/2^10) ∧
    (1/2 ≤ p → 2^10 ≤ meanSize gates + meanSize calls) := by
  intro n p loss
  have priced (r : Tape) : Admitted (A r) (n r) := (adm r).compile
  have before : p ≤ loss :=
    expect_le_expect fun r _ => P.posted_le_loss (A r) (header r) (n r)
  have bound : loss ≤ replayError + 1/2^12 +
      (meanSize gates + meanSize calls * 2^53) / 2^76 := by
    have each := expect_le_expect (s := univ) fun r _ =>
      P.delivery_bound (A r) (header r) (priced r) hard
    simpa only [n,meanSize,Nat.cast_add,Nat.cast_mul,Nat.cast_pow,Nat.cast_ofNat,
      div_eq_mul_inv,expect_add_distrib,← expect_mul,Fintype.expect_const] using each
  have light (hg : meanSize gates ≤ 2^63) (hq : meanSize calls ≤ 2^10) :=
    bound.trans_lt (separate_numerical gates calls hg hq)
  refine ⟨?_,before,bound,light,?_⟩
  · intro r h T
    exact P.extract_cost (A r) (planFor (n r)) T (Build.pad (priced r) (plan_room h))
  · intro half
    by_contra! low
    have g : 0 ≤ meanSize gates := by unfold meanSize; positivity
    have q : 0 ≤ meanSize calls := by unfold meanSize; positivity
    have hg := (le_add_of_nonneg_right q).trans (low.le.trans (by norm_num : (2:ℝ)^10 ≤ 2^63))
    have hq := (le_add_of_nonneg_left g).trans low.le
    exact half.not_gt ((before.trans_lt (light hg hq)).trans (by norm_num))

end ProtogaLattice.RoK.Batch
