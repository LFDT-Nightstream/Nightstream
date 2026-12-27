import tests.Whiteout.Transcript

/-! # Exhaustion of bounded transcript sampling -/

namespace Whiteout.Transcript

open ProtogaLattice.Exec ProtogaLattice.Compression.Game
open ProtogaLattice.Exec.IVC.Lane.CompressedArgument
open Finset

noncomputable section

def rejected (words : List Bytes) : Finset ℕ :=
  (range words.length).filter fun i =>
    (words[i]?.bind (decodeCoeff ProtogaLattice.Params.v1Modulus)).isNone

theorem partition (words : List Bytes) :
    (rejected words).card + (accepted words).length = words.length := by
  unfold rejected accepted
  simp only [card_filter]
  induction words with
  | nil => simp
  | cons w rest ih =>
    rw [List.length_cons, sum_range_succ', List.filterMap_cons]
    simp only [List.getElem?_cons_succ, List.getElem?_cons_zero, Option.bind_some]
    rcases (decodeCoeff ProtogaLattice.Params.v1Modulus w).eq_none_or_eq_some with h | ⟨a,h⟩
    · simp only [h, Option.isNone_none, ite_true]
      omega
    · simp only [h, Option.isNone_some, Bool.false_eq_true, ite_false, List.length_cons]
      omega

theorem exhausts_iff {n : ℕ} {words : List Bytes} (size : words.length = 2*n + 16) :
    sample n words = none ↔ 17 ≤ (rejected words).card := by
  rw [sample_exhausted]
  have := partition words
  omega

private theorem union_le {ι Ω : Type} [Fintype Ω] (indices : Finset ι)
    (event : ι → Ω → Prop) (goal : Ω → Prop)
    (covers : ∀ ω, goal ω → ∃ i ∈ indices, event i ω)
    (δ : ℝ) (bound : ∀ i ∈ indices, chance (event i) ≤ δ) :
    chance goal ≤ indices.card * δ := by
  classical
  have total : chance goal ≤ ∑ i ∈ indices, chance (event i) := by
    unfold chance
    rw [← expect_sum_comm]
    apply expect_le_expect
    intro ω _
    split
    · rename_i won
      obtain ⟨i,hi,good⟩ := covers ω won
      refine le_trans ?_ (single_le_sum (f := fun j => if event j ω then (1:ℝ) else 0)
        (fun _ _ => by split <;> simp) hi)
      simp [good]
    · exact sum_nonneg fun _ _ => by split <;> simp
  exact total.trans ((sum_le_sum bound).trans (by simp))

def rejectedTail : ℝ := ((59 : ℝ) / 2^64)^17

set_option maxRecDepth 4096 in
theorem exhaustion_bound {Ω : Type} [Fintype Ω]
    (width : Fin 66 → ℕ) (words : Fin 66 → Ω → List Bytes)
    (profile : ∀ j, width j ≤ 23)
    (size : ∀ j ω, (words j ω).length = 2 * width j + 16)
    (law : ∀ j (s : Finset ℕ), s ⊆ range 62 → 17 ≤ s.card →
      chance (fun ω => s ⊆ rejected (words j ω)) ≤ rejectedTail) :
    chance (fun ω => ∃ j, sample (width j) (words j ω) = none) < (2:ℝ)^(-900:ℤ) := by
  let m := 62
  have one : ∀ j, chance (fun ω => sample (width j) (words j ω) = none) ≤
      ↑((range m).powerset.card) * rejectedTail := by
    intro j
    refine union_le (range m).powerset
      (fun s ω => 17 ≤ s.card ∧ s ⊆ rejected (words j ω)) _ ?_ rejectedTail ?_
    · intro ω bad
      have sub : rejected (words j ω) ⊆ range m :=
        (filter_subset _ _).trans (range_mono (by rw [size]; have := profile j; dsimp [m]; omega))
      exact ⟨_, mem_powerset.mpr sub, (exhausts_iff (size j ω)).mp bad, Subset.rfl⟩
    · intro s hs
      by_cases h : 17 ≤ s.card
      · simpa only [h, true_and] using law j s (mem_powerset.mp hs) h
      · simp [h, chance]
        unfold rejectedTail
        positivity
  have bound := union_le (univ : Finset (Fin 66))
    (fun j ω => sample (width j) (words j ω) = none)
    (fun ω => ∃ j, sample (width j) (words j ω) = none)
    (fun ω h => by obtain ⟨j,hj⟩ := h; exact ⟨j,mem_univ _,hj⟩)
    _ (fun j _ => one j)
  rw [card_powerset, card_range, card_univ, Fintype.card_fin] at bound
  rw [show (-900 : ℤ) = (-90 : ℤ)*10 by norm_num, zpow_mul]
  have numeric : ((66:ℕ):ℝ) * (↑((2:ℕ)^m) * rejectedTail) < ((2:ℝ)^(-90:ℤ))^(10:ℤ) := by
    norm_num [rejectedTail,m]
  exact lt_of_le_of_lt bound numeric

end
end Whiteout.Transcript
