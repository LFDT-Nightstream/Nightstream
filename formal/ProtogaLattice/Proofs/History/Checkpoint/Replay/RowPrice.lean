import ProtogaLattice.Proofs.History.Checkpoint.Replay.RowSource

/-! # Partitioning the price of the global query trace by checkpoint -/

namespace ProtogaLattice.Exec.IVC.InteractiveGame.Checkpoint.Adaptive
open AdaptiveFoldGame HistoryAdaptiveFork.ChosenFile.Retry Protocols.IVC Finset Fintype RoK
  ChallengeWords AddressCharge FinalResponse
open scoped Classical BigOperators
attribute [local irreducible] fieldChallenges Params.nega64ChallengeSet

variable {I K : Type} (A : Program I K) (book : Book (I × K)) (final : I × K → Prop)
  (J : Grid I K) (i : I)

noncomputable def localCount : ℝ :=
  eligible (focus J i A) (fun k => final (i,k)) (J i)

noncomputable def localBill : ℝ := bill (slice book J i) (focus J i A) (J i)

private theorem visit_update (w : K → Word) :
    visited (focus (Function.update J i w) i A) w = visited (focus J i A) w := by
  ext k
  simp only [focus_visit,Function.update_idem]

theorem count_update (w : K → Word) :
    localCount A final (Function.update J i w) i = eligible (focus J i A) (fun k => final (i,k)) w := by
  simp only [localCount,eligible,Function.update_self,visit_update]

theorem bill_update (w : K → Word) :
    localBill A book (Function.update J i w) i = bill (slice book J i) (focus J i A) w := by
  simp only [localBill,bill,Function.update_self,visit_update,slice_key,Function.update_idem]

variable [Fintype I] [Fintype K]

theorem count_total :
    ∑ r, localCount A final J r = eligible A final (Function.uncurry J) := by
  have eq := sum_focus A J (fun q => if final q then (1:ℝ) else 0)
  simpa only [← sum_filter,sum_const,nsmul_eq_mul,mul_one,localCount,eligible] using eq

theorem bill_total :
    ∑ r, localBill A book J r = bill book A (Function.uncurry J) := by
  simp only [localBill,bill,slice_key,Function.update_eq_self]
  exact sum_focus A J (fun q => fee (atKey book (Function.uncurry J) q))

end ProtogaLattice.Exec.IVC.InteractiveGame.Checkpoint.Adaptive
