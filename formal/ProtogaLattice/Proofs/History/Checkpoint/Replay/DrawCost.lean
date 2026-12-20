import ProtogaLattice.Proofs.History.Checkpoint.Replay.Draw

/-! # Expected number of prover executions on the two stopped searches -/

namespace ProtogaLattice.Exec.IVC.InteractiveGame.Checkpoint.FinalResponse
open AdaptiveFoldGame HistoryAdaptiveFork.ChosenFile.Retry Finset Fintype ChallengeWords Protocols.IVC
open RoK (OracleComp)
open scoped Classical BigOperators
attribute [local instance] Circuit.fact_nonSquare_v1
attribute [local irreducible] paths fieldChallenges Params.nega64ChallengeSet Good candidate

variable {α : Type} (price : α → ℕ)

def prefixCost : (n : ℕ) → Tape α n → ℕ → ℕ
  | 0,_,_ => 0
  | _+1,_,0 => 0
  | n+1,(x,t),k+1 => price x + prefixCost n t k

theorem prefix_zero (n : ℕ) (t : Tape α n) : prefixCost price n t 0 = 0 := by
  cases n <;> rfl

variable [Fintype α] [Nonempty α]

theorem search_cost (accept : α → Bool) (n : ℕ) :
    (𝔼 t : Tape α n, (prefixCost price n t (search accept n t).2:ℝ)) =
      (𝔼 x, (price x:ℝ)) * calls (rejects accept) n := by
  induction n with
  | zero => simp [prefixCost,calls]
  | succ n ih =>
    rw [mean_step]
    have step (x : α) :
        (𝔼 t : Tape α n, (prefixCost price (n+1) (x,t) (search accept (n+1) (x,t)).2:ℝ)) =
          price x + (if accept x then (0:ℝ) else 1) *
            (𝔼 t : Tape α n, (prefixCost price n t (search accept n t).2:ℝ)) := by
      cases h : accept x <;> simp [search,h,prefixCost,prefix_zero,expect_add_distrib]
    simp_rw [step]
    rw [expect_add_distrib,← expect_mul,ih]
    simp only [calls,rejects]
    ring

variable {seed : List UInt8} {s : Statement seed}

theorem outer_cost (f : α → Option (Certificate seed s)) (n : ℕ) :
    (𝔼 i, 𝔼 t : Tape α n, (prefixCost price n t (Checkpoint.run f n i t).2:ℝ)) ≤
      𝔼 x, (price x:ℝ) := by
  let μ : ℝ := 𝔼 x, (price x:ℝ)
  have lo : 0 ≤ μ := expect_nonneg fun _ _ => by positivity
  refine le_trans (b := μ * (𝔼 i, 𝔼 t : Tape α n, ((Checkpoint.run f n i t).2:ℝ))) ?_
    ((mul_le_mul_of_nonneg_left (paid f n) lo).trans_eq (mul_one μ))
  rw [Finset.mul_expect]
  refine expect_le_expect fun i _ => ?_
  cases h : f i with
  | none => simp [Checkpoint.run,h,prefix_zero]
  | some x =>
    by_cases good : Good seed s (candidate x)
    · simp [Checkpoint.run,h,good,prefix_zero]
    · simp only [Checkpoint.run,h,good,ite_false,search_cost,cost,μ,le_refl]

variable {K β : Type} (src : Source K) (m : ℕ) (ready : Ready src s)

noncomputable def executions (i : Coins K m) : ℕ := 1 + (replay src.pick m i.1 i.2).2

noncomputable def total (ready : Ready src s) (n : ℕ) (i : Coins K m) (t : Tape (Coins K m) n) : ℕ :=
  executions src m i +
    prefixCost (executions src m) n t (Checkpoint.run (draw src m ready) n i t).2

include ready in
theorem total_le [Fintype K] (A : OracleComp K Word β) (final : K → Prop) (L n : ℕ)
    (selected : Selected src.pick A final) (limit : Limit A final L) :
    (𝔼 i, 𝔼 t : Tape (Coins K m) n, (total src m ready n i t:ℝ)) ≤ 2 * (1 + (L:ℝ)) := by
  have bound : (𝔼 i, (executions src m i:ℝ)) ≤ 1 + (L:ℝ) := by
    simp only [executions,Nat.cast_add,Nat.cast_one,expect_add_distrib,Fintype.expect_const]
    refine add_le_add le_rfl ?_
    unfold Coins
    rw [← univ_product_univ,expect_product]
    exact work_bound src.pick m A final L selected limit
  simp only [total,Nat.cast_add,expect_add_distrib,Fintype.expect_const]
  rw [two_mul]
  exact add_le_add bound ((outer_cost (executions src m) (draw src m ready) n).trans bound)

variable [Fintype K] {δ : Type} (book : Book K) (P : OracleComp K Word β)
  (V : β → OracleComp K Word δ) (Q : ℕ) (queries : P.QueryBound Q)
  (schedule : Scheduled book P V) (n : ℕ) (final : K → Prop)
  (selected : Selected src.pick (P.bind V) final)
  (one : ∀ J, ((RoK.AddressCharge.visited (V (P.run J)) J).filter final).card ≤ 1)

include queries selected one

theorem execution_bound :
    (𝔼 i, 𝔼 t : Tape (Coins K m) n, (total src m ready n i t:ℝ)) ≤ 2 * ((Q:ℝ) + 2) := by
  refine (total_le src m ready (P.bind V) final (Q+1) n selected
    (final_limit final P V Q queries one)).trans_eq ?_
  push_cast
  ring

include schedule in
theorem extraction_bound (log : Logged src book (P.bind V)) :
    (𝔼 i, 𝔼 t : Tape (Coins K m) n, missed src m ready n i t) ≤
      ((Q:ℝ)+1) * (1/5^64 + 1/((m:ℝ)+1)) +
      ((236 + 25*Q)/(Params.v1Modulus:ℝ)^2 + 2/5^64 + 1/((n:ℝ)+1)) := by
  rw [← Nat.cast_succ]
  exact joint src m book ready P V Q (Q+1) n final queries schedule log selected
    (final_limit final P V Q queries one)

end ProtogaLattice.Exec.IVC.InteractiveGame.Checkpoint.FinalResponse
