import ProtogaLattice.Proofs.History.Checkpoint.Replay.AdaptiveResponse

/-! # Charging a prover query to one challenge stage -/

namespace ProtogaLattice.Exec.IVC.InteractiveGame.Checkpoint.Adaptive
open Finset RoK ChallengeWords AddressCharge FinalResponse
open scoped Classical BigOperators
attribute [local irreducible] fieldChallenges Params.nega64ChallengeSet
local notation "q" => Params.v1Modulus

variable {K α β : Type} (book : Book K) (final : K → Prop)
  (P : OracleComp K Word β) (V : β → OracleComp K Word α)

def Separate : Prop := ∀ T k, final k → atKey book T k = .other

noncomputable def combined (T : K → Word) (k : K) : ℝ :=
  (if final k then 1/5^64 else 0) + fee (atKey book T k)

theorem combined_bound (sep : Separate book final) (T : K → Word) (k : K) :
    combined book final T k ≤ 25/(q:ℝ)^2 := by
  unfold combined
  split
  next h =>
    rw [sep _ _ h,fee,add_zero]
    norm_num [Params.v1Modulus_eq]
  next => rw [zero_add]; exact fee_bound _

theorem combined_sum (T : K → Word) :
    ∑ k ∈ visited P T, combined book final T k =
      eligible P final T * (1/5^64) + bill book P T := by
  simp only [combined,Finset.sum_add_distrib,← sum_filter,sum_const,nsmul_eq_mul,eligible,bill]

theorem separate_charge (Q : ℕ) (queries : P.QueryBound Q) (schedule : Scheduled book P V)
    (one : ∀ T, ((visited (V (P.run T)) T).filter final).card ≤ 1)
    (sep : Separate book final) (T : K → Word) :
    eligible (P.bind V) final T * (1/5^64) + bill book (P.bind V) T ≤ plainLoss Q + 1/5^64 := by
  have p : ∑ k ∈ visited P T, combined book final T k ≤ Q * (25/(q:ℝ)^2) := by
    refine le_trans (sum_le_sum fun k _ => combined_bound book final sep T k) ?_
    rw [sum_const,nsmul_eq_mul]
    exact mul_le_mul_of_nonneg_right (Nat.cast_le.mpr (AddressCharge.card_le P T Q queries))
      (by positivity)
  have v : ∑ k ∈ visited (V (P.run T)) T, combined book final T k ≤ 1 * (1/5^64) + prices.sum := by
    rw [combined_sum]
    refine add_le_add (mul_le_mul_of_nonneg_right ?_ (by positivity)) (verifier_le book P V schedule T)
    unfold eligible
    exact_mod_cast one T
  have merge : visited (P.bind V) T = visited P T ∪ visited (V (P.run T)) T := by
    simp [visited,OracleComp.trace_bind]
  rw [← combined_sum,merge]
  refine le_trans ?_ ((add_le_add p v).trans_eq (by rw [prices_total,plainLoss]; ring))
  rw [← sum_union_inter]
  refine le_add_of_nonneg_right (sum_nonneg fun k _ => ?_)
  unfold combined
  exact add_nonneg (by split <;> norm_num) (fee_nonneg _)

theorem capped_charge (Q m : ℕ) (queries : P.QueryBound Q) (schedule : Scheduled book P V)
    (one : ∀ T, ((visited (V (P.run T)) T).filter final).card ≤ 1)
    (sep : Separate book final) (T : K → Word) :
    eligible (P.bind V) final T * penalty m + bill book (P.bind V) T ≤
      plainLoss Q + 1/5^64 + ((Q:ℝ)+1)/((m:ℝ)+1) := by
  have count : eligible (P.bind V) final T ≤ (Q:ℝ)+1 := by
    rw [← Nat.cast_succ]
    exact Nat.cast_le.mpr (final_limit final P V Q queries one T)
  have bound := separate_charge book final P V Q queries schedule one sep T
  rw [penalty,mul_add,add_right_comm,← mul_one_div ((Q:ℝ)+1)]
  exact add_le_add bound (mul_le_mul_of_nonneg_right count (by positivity))

end ProtogaLattice.Exec.IVC.InteractiveGame.Checkpoint.Adaptive
