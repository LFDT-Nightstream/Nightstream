import ProtogaLattice.Proofs.IVC.Verifier.ClearFile.CachedWork
import ProtogaLattice.Implementation.Machines.Tapes.ConstantOutput

/-! # Fixing replay tapes before setup with a cap on machine price -/

namespace ProtogaLattice.Exec.IVC.AdaptiveFoldGame.Kind14Work.Cached
open Protocols.IVC Kind14History CheckpointChosenApplication CheckpointChosenTape
  CheckpointReplayCache Finset Fintype
open scoped Classical BigOperators

theorem same_cap (w : ℕ) :
    calls w w .state = 449*w + 330 ∧ calls w w .accumulator = 449*w ∧
      calls w w .kernel = 449*w := by
  simp only [calls,Branch.extra]
  omega

noncomputable def emptyPrice := price (TabulatedControl.translated (ConstantOutput.profile 0))

theorem empty_writes (B : ℕ) (fits : emptyPrice ≤ B) : Writes B (fun _ => []) :=
  ⟨_,_,fits,TabulatedControl.admits_translated (ConstantOutput.admitted []),fun _ => rfl⟩

variable {a : ℕ → ℕ} {A : Run a} (Q L : ℕ) (src : ReplaySource A)
  (br : Branch) (B : ℕ) (cost : Tape a → Coins → ℕ)

noncomputable def meanPrice : ℝ := 𝔼 t : Tape a, 𝔼 h : Coins, (cost t h : ℝ)

noncomputable def expensive : ℝ :=
  𝔼 t : Tape a, 𝔼 h : Coins, if B < cost t h then (1:ℝ) else 0

theorem expensive_le : expensive B cost ≤ meanPrice cost / (B+1) := by
  rw [le_div_iff₀ (by positivity)]
  unfold expensive meanPrice
  simp only [Finset.expect_mul]
  refine expect_le_expect fun t _ => expect_le_expect fun h _ => ?_
  split
  next high => rw [one_mul]; exact_mod_cast Nat.succ_le_of_lt high
  next => rw [zero_mul]; positivity

theorem realized_at_cap (impl : Tape a → Coins → Report) (fits : emptyPrice ≤ B)
    (writes : ∀ t h, Writes (cost t h) (impl t h)) :
    Realized Q L src br B (disagreement Q L src br impl + expensive B cost) := by
  let clipped : Tape a → Coins → Report :=
    fun t h => if B < cost t h then fun _ => [] else impl t h
  refine ⟨clipped,?_,?_⟩
  · intro t h
    unfold clipped
    split
    · exact empty_writes B fits
    next ok =>
      obtain ⟨p,r,bound,adm,out⟩ := writes t h
      exact ⟨p,r,Nat.le_trans bound (le_of_not_gt ok),adm,out⟩
  · unfold disagreement
    rw [←Fintype.expect_const (ι := Seed) (expensive B cost),←expect_add_distrib]
    apply expect_le_expect
    intro z _
    unfold expensive
    simp only [←expect_add_distrib]
    refine expect_le_expect fun t _ => expect_le_expect fun h _ => ?_
    by_cases high : B < cost t h
    · rw [ite_eq_left high]
      split <;> split <;> norm_num
    · simp only [clipped,ite_eq_right high,add_zero,le_refl]

theorem realized_of_average (impl : Tape a → Coins → Report) (fits : emptyPrice ≤ B)
    (writes : ∀ t h, Writes (cost t h) (impl t h)) (err : ℝ)
    (small : disagreement Q L src br impl + meanPrice cost / (B+1) ≤ err) :
    Realized Q L src br B err := by
  obtain ⟨r,adm,miss⟩ := realized_at_cap Q L src br B cost impl fits writes
  exact ⟨r,adm,miss.trans ((add_le_add le_rfl (expensive_le B cost)).trans small)⟩

theorem hundred (p : ReporterPrices) (δ : ℝ) (err hardness : Branch → ℝ)
    (sources : Sources Q L (2^100-1) p δ err)
    (hard : ∀ br, Hard (test br) (reporterPrice Q L p br) (hardness br))
    (small : 3*δ + 5*total err hardness < 3/2) :
    (2^100 : ℕ∞) ≤ tableWorkFactor (1/2) := by
  have bound := work Q L (2^100-1) p (1/2) δ err hardness sources hard (by
    push_cast
    linarith)
  rw [Nat.sub_add_cancel (by decide : 1 ≤ 2^100)] at bound
  exact_mod_cast bound

end ProtogaLattice.Exec.IVC.AdaptiveFoldGame.Kind14Work.Cached
