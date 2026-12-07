import ProtogaLattice.Proofs.History.Checkpoint.Address.Support

/-! # Retrying one complete oracle entry at an accepted stage address -/

namespace ProtogaLattice.Exec.IVC.CheckpointEntryRetry

open Finset Fintype OracleComp AdaptiveFoldGame HistoryAdaptiveFork.ChosenFile HistoryByteSubmission
  HistoryAddressResume HistoryJointOracle CheckpointSupport
open scoped BigOperators

variable (a : Application) (seed : List UInt8) (A : Submitter a seed) (i : Fin 33)
  (key : Transcript) (H : Oracle) {S : Type} [Fintype S] [Nonempty S]
  (entry : S → ℕ → List UInt8)

def replaceEntry (draw : S) : Oracle := fun tr n => if tr = key then entry draw n else H tr n

noncomputable def selected (draw : S) : Bool :=
  ((evalWithAnswerFn (answer (replaceEntry key H entry draw)) (checked a seed A)).bind
    fun row => (HistoryRawRoute.addresses a seed row.1)[i.val]?) == some key

omit [Fintype S] [Nonempty S] in
theorem selected_support (x : S) (hit : selected a seed A i key H entry x) :
    selectable a seed H A i key := by
  unfold selected at hit
  rw [beq_iff_eq] at hit
  cases h : evalWithAnswerFn (answer (replaceEntry key H entry x)) (checked a seed A) with
  | none => simp [h] at hit
  | some row =>
    exact ⟨_,row,fun tr n ne => by simp [replaceEntry,ne],h,by simpa [h] using hit⟩

theorem retry_test {S D : Type} [Fintype S] [Nonempty S] (test : S → Bool) [DecidableEq D] (decode : S → D) (n : ℕ) (bucket : ℝ)
    (atom : ∀ x, (𝔼 y, if decode y = decode x then (1 : ℝ) else 0) ≤ bucket) :
    (𝔼 x, if test x then (𝔼 ys : Retry.Tape S n,
      Retry.miss (fun y => decide (decode y = decode x)) (Retry.search test n ys).1) else 0)
        ≤ 1/((n : ℝ)+1) + bucket ∧
    (𝔼 x, if test x then (𝔼 ys : Retry.Tape S n, ((Retry.search test n ys).2 : ℝ)) else 0) ≤ 1 := by
  let w (x : S) : ℝ := if test x then 1 else 0
  let p := 𝔼 x, w x
  let r := Retry.rejects test
  have nonneg (x : S) : 0 ≤ w x := by dsimp [w]; split <;> norm_num
  have p0 : 0 ≤ p := expect_nonneg fun x _ => nonneg x
  have r0 : 0 ≤ r := expect_nonneg fun _ _ => by split <;> norm_num
  have total : p + r = 1 := by
    change (𝔼 x, w x) + (𝔼 x, if test x then (0:ℝ) else 1) = 1
    rw [← expect_add_distrib,← Fintype.expect_const (ι := S) (1 : ℝ)]
    apply expect_congr rfl
    intro x _
    cases h : test x <;> simp [w,h]
  have b0 : 0 ≤ bucket := (expect_nonneg (s := univ) fun y _ => by split <;> norm_num).trans
    (atom (Classical.choice (inferInstance : Nonempty S)))
  have bound := HistoryJointOracle.weighted_retries p0 r0 (show p ≤ 1-r by linarith) b0 n
  constructor
  · refine le_trans (b := 𝔼 x, w x * (r^n + bucket * Retry.calls r n)) (expect_le_expect ?_) ?_
    · intro x _
      cases h : test x with
      | false => simp [w,h]
      | true =>
        simp only [w,h,ite_true,one_mul,Retry.failure]
        refine add_le_add le_rfl ?_
        apply mul_le_mul_of_nonneg_right _ (Retry.calls_nonneg r0 n)
        refine le_trans (expect_le_expect ?_) (atom x)
        intro y _
        cases ht : test y <;> by_cases he : decode y = decode x <;> simp [he,Retry.miss]
    · rw [← expect_mul]; exact bound.1
  · refine le_trans (b := 𝔼 x, w x * Retry.calls r n) (expect_le_expect ?_) ?_
    · intro x _
      cases h : test x <;> simp [w,h,r,Retry.cost]
    · rw [← expect_mul]; exact bound.2

theorem retry {D : Type} [DecidableEq D] (decode : S → D) (n : ℕ) (bucket : ℝ)
    (atom : ∀ x, (𝔼 y, if decode y = decode x then (1 : ℝ) else 0) ≤ bucket) :
    let test := selected a seed A i key H entry
    (𝔼 x, if test x then (𝔼 ys : Retry.Tape S n,
      Retry.miss (fun y => decide (decode y = decode x)) (Retry.search test n ys).1) else 0)
        ≤ 1/((n : ℝ)+1) + bucket ∧
    (𝔼 x, if test x then (𝔼 ys : Retry.Tape S n, ((Retry.search test n ys).2 : ℝ)) else 0) ≤ 1 :=
  retry_test (selected a seed A i key H entry) decode n bucket atom

end ProtogaLattice.Exec.IVC.CheckpointEntryRetry
