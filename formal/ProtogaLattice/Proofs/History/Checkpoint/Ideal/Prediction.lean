import ProtogaLattice.Proofs.History.Checkpoint.Ideal.ReturnSearch

/-! # Charging repeated invalid candidates to a prediction before the first reply -/

namespace ProtogaLattice.Exec.IVC.InteractiveGame.Checkpoint.Ideal.Byte
open AdaptiveFoldGame HistoryAdaptiveFork.ChosenFile FinalResponse Finset Fintype
open scoped BigOperators Classical

variable {Ω K : Type} [Fintype Ω] (visits : Ω → Finset K) (pick : Ω → Option K)

variable {L : Type} (label : Ω → Option L)

noncomputable def sameLabel (v : Option L) (j : Ω) := v.isSome && decide (label j = v)

noncomputable def repeatsAt (k : K) (v : Option L) (j : pool visits k) :=
  sameLabel label v j.val

noncomputable def frequency (k : K) (v : Option L) :=
  Retry.badMass (returns visits pick k) (repeatsAt visits label k v)

theorem has_peak (k : K) : ∃ v, ∀ i, frequency visits pick label k (label i) ≤
    frequency visits pick label k v := by
  by_cases h : Nonempty Ω
  · obtain ⟨i,_,best⟩ := Finset.exists_max_image (univ : Finset Ω)
      (fun j => frequency visits pick label k (label j)) univ_nonempty
    exact ⟨label i,fun j => best j (mem_univ j)⟩
  · exact ⟨none,fun i => (h ⟨i⟩).elim⟩

noncomputable def prediction (k : K) := (has_peak visits pick label k).choose

noncomputable def forecast (k : K) (i : Ω) : ℝ :=
  if sameLabel label (prediction visits pick label k) i then 1 else 0

noncomputable def unresolved (n : ℕ) (k : K) (i : Ω) :=
  𝔼 t, Retry.miss (repeatsAt visits label k (label i)) (seek visits pick n k t).1

theorem local_prediction (n : ℕ) (k : K) (live : Nonempty ↥(pool visits k)) :
    (𝔼 i : pool visits k, if reached pick i.val k then
      unresolved visits pick label n k i.val - forecast visits pick label k i.val else 0) ≤
        1 / ((n:ℝ)+1) := by
  let test := returns visits pick k
  let r := Retry.rejects test
  let b := frequency visits pick label k (prediction visits pick label k)
  have lo : 0 ≤ r := expect_nonneg fun _ _ => by split <;> norm_num
  have hi : r ≤ 1 := expect_le univ_nonempty fun _ _ => by split <;> norm_num
  have pos : 0 ≤ b := by
    unfold b frequency Retry.badMass
    exact expect_nonneg fun _ _ => by simp only [Retry.miss]; split_ifs <;> norm_num
  let lim := r^n + b * Retry.calls r n
  have each (i : pool visits k) :
      (if reached pick i.val k then
        unresolved visits pick label n k i.val - forecast visits pick label k i.val else 0) ≤
      (if test i then lim else 0) - (if test i then forecast visits pick label k i.val else 0) := by
    change (if test i then _ else _) ≤ _
    cases h : test i with
    | false => simp
    | true =>
      simp only [ite_true,unresolved,seek,Retry.failure]
      exact sub_le_sub (add_le_add le_rfl (mul_le_mul_of_nonneg_right
        ((has_peak visits pick label k).choose_spec i.val) (Retry.calls_nonneg lo n))) le_rfl
  apply le_trans (expect_le_expect fun i _ => each i)
  rw [expect_sub_distrib,weighted_const]
  change (1-r)*(r^n + b * Retry.calls r n) - b ≤ _
  have capped := Retry.calls_times_success r n
  have paid := mul_le_of_le_one_right pos (show Retry.calls r n*(1-r) ≤ 1 from
    capped.le.trans (sub_le_self _ (pow_nonneg lo n)))
  linarith only [paid,Checkpoint.timeout r lo hi n]

theorem prediction_bound [Nonempty Ω] (cover : ∀ i k, pick i = some k → k ∈ visits i)
    (N : ℕ) (limit : ∀ i, (visits i).card ≤ N) (n : ℕ) :
    (𝔼 i, atReturn pick (unresolved visits pick label n) i) ≤
      N * (1 / ((n:ℝ)+1)) + 𝔼 i, atReturn pick (forecast visits pick label) i := by
  let diff := fun k i => unresolved visits pick label n k i - forecast visits pick label k i
  have each (i : Ω) : atReturn pick diff i =
      atReturn pick (unresolved visits pick label n) i - atReturn pick (forecast visits pick label) i := by
    unfold atReturn
    cases pick i <;> simp [diff]
  rw [← sub_le_iff_le_add,← expect_sub_distrib]
  simp_rw [← each]
  rw [← Fintype.expect_const (ι := Ω) (1 / ((n:ℝ)+1))]
  refine visit_mean visits pick cover N limit diff _ (fun _ => by positivity) ?_
  intro k live
  rw [Fintype.expect_const]
  exact local_prediction visits pick label n k live

end ProtogaLattice.Exec.IVC.InteractiveGame.Checkpoint.Ideal.Byte
