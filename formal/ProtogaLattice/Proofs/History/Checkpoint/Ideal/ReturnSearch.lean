import ProtogaLattice.Proofs.History.Checkpoint.Ideal.VisitSum

/-! # Cost of returning to a selected visit on private completions -/

namespace ProtogaLattice.Exec.IVC.InteractiveGame.Checkpoint.Ideal.Byte
open AdaptiveFoldGame HistoryAdaptiveFork.ChosenFile FinalResponse Finset Fintype
open scoped BigOperators Classical

variable {Ω K : Type} [Fintype Ω] (visits : Ω → Finset K) (pick : Ω → Option K)

noncomputable def returns (k : K) (i : pool visits k) := reached pick i.val k

noncomputable def seek (n : ℕ) (k : K) (t : Retry.Tape ↥(pool visits k) n) :=
  Retry.search (returns visits pick k) n t

theorem seek_selected (n : ℕ) (k : K) (t : Retry.Tape ↥(pool visits k) n) (j : pool visits k)
    (found : (seek visits pick n k t).1 = some j) : pick j.val = some k := by
  unfold seek at found
  induction n with
  | zero => contradiction
  | succ n ih =>
    obtain ⟨i,rest⟩ := t
    cases hit : returns visits pick k i with
    | true =>
      simp only [Retry.search,hit,ite_true,Option.some.injEq] at found
      subst j
      exact of_decide_eq_true hit
    | false => exact ih rest (by simpa only [Retry.search,hit,Bool.false_eq_true,ite_false] using found)

noncomputable def searchPrice (price : Ω → ℕ) (n : ℕ) (k : K) (_ : Ω) :=
  𝔼 t, (prefixCost (fun j : pool visits k => price j.val) n t (seek visits pick n k t).2 : ℝ)

omit [Fintype Ω] in
theorem weighted_const {T : Type} [Fintype T] [Nonempty T] (test : T → Bool) (c : ℝ) :
    (𝔼 i, if test i then c else 0) = (1-Retry.rejects test)*c := by
  rw [accept_mean,Finset.expect_mul]
  exact expect_congr rfl fun i _ => by cases test i <;> simp

theorem search_price (cover : ∀ i k, pick i = some k → k ∈ visits i)
    (N : ℕ) (limit : ∀ i, (visits i).card ≤ N) (price : Ω → ℕ) (n : ℕ) :
    (𝔼 i, atReturn pick (searchPrice visits pick price n) i) ≤ N * 𝔼 i, (price i:ℝ) := by
  refine visit_mean visits pick cover N limit _ _ (fun _ => by positivity) ?_
  intro k live
  let test := returns visits pick k
  let r := Retry.rejects test
  let c := 𝔼 i : pool visits k, (price i.val:ℝ)
  have lo : 0 ≤ r := expect_nonneg fun _ _ => by split <;> norm_num
  have pos : 0 ≤ c := expect_nonneg fun _ _ => by positivity
  simp only [searchPrice,seek,search_cost]
  change (𝔼 i, if test i then c * Retry.calls r n else 0) ≤ c
  rw [weighted_const,show (1-r)*(c * Retry.calls r n) = c*(Retry.calls r n * (1-r)) by ring,
    Retry.calls_times_success]
  exact mul_le_of_le_one_right pos (sub_le_self _ (pow_nonneg lo n))

end ProtogaLattice.Exec.IVC.InteractiveGame.Checkpoint.Ideal.Byte
