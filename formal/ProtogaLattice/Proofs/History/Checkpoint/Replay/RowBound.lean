import ProtogaLattice.Proofs.History.Checkpoint.Replay.SeparateFees
import ProtogaLattice.Proofs.History.Checkpoint.Replay.RowRun
import ProtogaLattice.Proofs.History.Checkpoint.Replay.RowPrice

/-! # Loss and expected executions with adaptive checkpoint selection

Akita (ePrint 2026/1983), Appendix E.2, Claims 1 and 2. -/

namespace ProtogaLattice.Exec.IVC.InteractiveGame.Checkpoint.Adaptive
open AdaptiveFoldGame HistoryAdaptiveFork.ChosenFile.Retry Protocols.IVC Finset Fintype RoK
  ChallengeWords AddressCharge FinalResponse
open scoped Classical BigOperators
attribute [local instance] Circuit.fact_nonSquare_v1
attribute [local irreducible] paths fieldChallenges Params.nega64ChallengeSet

variable {I K : Type} [Fintype K] {seed : List UInt8} (stmt : I → Statement seed)
  (A : Program I K) (ok : Checked stmt A) (shared : Bound A) (m n : ℕ)
  (book : Book (I × K)) (final : I × K → Prop) (vis : Visits A final)
  (J : Grid I K) (i : I)

include ok shared vis in
theorem work_at :
    (𝔼 w, rowWork stmt A ok shared m n (Function.update J i w) i) ≤
      (𝔼 w, 2 * localCount A final (Function.update J i w) i) +
      if reachable (row A) J i then 1 else 0 := by
  by_cases h : reachable (row A) J i
  · simp only [h,ite_true,work_update,count_update]
    exact extra_price _ m n (ready stmt A J i ok shared) _ _ (chosen A final J i vis)
  · have zero (w : K → Word) := (idle stmt A ok shared m n (Function.update J i w) i
      (fun sel => h ⟨w,sel⟩)).2
    simp only [zero,Fintype.expect_const,h,ite_false,add_zero]
    exact expect_nonneg fun _ _ => by unfold localCount eligible; positivity

include ok shared vis in
theorem loss_at (logs : Logs A book) :
    (𝔼 w, rowLoss stmt A ok shared m n (Function.update J i w) i) ≤
      (𝔼 w, (localCount A final (Function.update J i w) i * penalty m +
        localBill A book (Function.update J i w) i)) +
      if reachable (row A) J i then 1/((n:ℝ)+1) else 0 := by
  by_cases h : reachable (row A) J i
  · simp only [h,ite_true,loss_update,count_update,bill_update]
    exact loss_price _ m n (ready stmt A J i ok shared) _ _ _ (chosen A final J i vis)
      (logged A book J i logs)
  · have zero (w : K → Word) := (idle stmt A ok shared m n (Function.update J i w) i
      (fun sel => h ⟨w,sel⟩)).1
    simp only [zero,Fintype.expect_const,h,ite_false,add_zero]
    unfold localBill bill
    refine expect_nonneg fun w _ => add_nonneg ?_ (Finset.sum_nonneg fun k _ => fee_nonneg _)
    unfold localCount eligible penalty
    positivity

variable [Fintype I] {β : Type} (P : OracleComp (I × K) Word β)
  (V : β → Program I K) (Q : ℕ) (queries : P.QueryBound Q)
  (oneRow : ∀ T, (AddressCharge.rows (V (P.run (Function.uncurry T))) T).card ≤ 1)
  (oneKey : ∀ T, ((visited (V (P.run T)) T).filter final).card ≤ 1)
  (checks : Checked stmt (P.bind V)) (binding : Bound (P.bind V))
  (visits : Visits (P.bind V) final)

include queries oneRow oneKey checks binding visits

theorem executions :
    (𝔼 T, 𝔼 t, ((extract stmt (P.bind V) checks binding m n T t).2:ℝ)) ≤ 3*(Q:ℝ) + 4 := by
  let D := P.bind V
  have avg := average_rows D (row D) (fun T r => rowWork stmt D checks binding m n T r)
    (fun T r => 2 * localCount D final T r) 1 (fun T r => row_visited D final T r visits)
    (fun T r => work_at stmt D checks binding m n final visits T r) (Q+1) (row_limit P V Q queries oneRow) zero_le_one
  have total : (𝔼 T, ∑ r, 2 * localCount D final T r) ≤ 2 * ((Q:ℝ)+1) := by
    refine Finset.expect_le univ_nonempty fun T _ => ?_
    rw [← Finset.mul_sum,count_total,← Nat.cast_succ]
    exact mul_le_mul_of_nonneg_left
      (Nat.cast_le.mpr (final_limit final P V Q queries oneKey (Function.uncurry T))) (by norm_num)
  simp only [split_work,expect_add_distrib,Fintype.expect_const]
  rw [Nat.cast_succ] at avg
  exact (add_le_add le_rfl (avg.trans (add_le_add total le_rfl))).trans_eq (by ring)

omit oneKey in
private theorem priced (logs : Logs (P.bind V) book) (budget : ℝ)
    (cap : ∀ T, eligible (P.bind V) final T * penalty m + bill book (P.bind V) T ≤ budget) :
    (𝔼 T, 𝔼 t, failure stmt (P.bind V) checks binding m n T t) ≤
      budget + ((Q:ℝ)+1)/((n:ℝ)+1) := by
  let D := P.bind V
  let price := fun T r => localCount D final T r * penalty m + localBill D book T r
  have avg := average_rows D (row D) (fun T r => rowLoss stmt D checks binding m n T r) price (1/((n:ℝ)+1))
    (fun T r => row_visited D final T r visits)
    (fun T r => loss_at stmt D checks binding m n book final visits T r logs) (Q+1)
    (row_limit P V Q queries oneRow) (by positivity)
  have total : (𝔼 T, ∑ r, price T r) ≤ budget := by
    refine Finset.expect_le univ_nonempty fun T _ => ?_
    simp only [price,sum_add_distrib,← Finset.sum_mul,count_total,bill_total]
    exact cap _
  simp only [split_loss]
  rw [Nat.cast_succ] at avg
  exact (avg.trans (add_le_add total le_rfl)).trans_eq (by ring)

theorem loss (schedule : Scheduled book P V) (logs : Logs (P.bind V) book) :
    (𝔼 T, 𝔼 t, failure stmt (P.bind V) checks binding m n T t) ≤
      plainLoss Q + ((Q:ℝ)+1) * (penalty m + 1/((n:ℝ)+1)) := by
  refine (priced stmt m n book final P V Q queries oneRow checks binding visits logs
    (((Q:ℝ)+1) * penalty m + plainLoss Q) ?_).trans_eq (by ring)
  intro T
  refine add_le_add ?_ (combined_le book P V Q queries schedule T)
  rw [← Nat.cast_succ]
  exact mul_le_mul_of_nonneg_right
    (Nat.cast_le.mpr (final_limit final P V Q queries oneKey T)) (by unfold penalty; positivity)

noncomputable def lossBound (Q m n : ℕ) : ℝ :=
  (236 + 25*Q)/(Params.v1Modulus:ℝ)^2 + 3/5^64 +
    ((Q:ℝ)+1)/((m:ℝ)+1) + ((Q:ℝ)+1)/((n:ℝ)+1)

theorem separate_loss (schedule : Scheduled book P V) (logs : Logs (P.bind V) book)
    (sep : Separate book final) :
    (𝔼 T, 𝔼 t, failure stmt (P.bind V) checks binding m n T t) ≤ lossBound Q m n := by
  refine (priced stmt m n book final P V Q queries oneRow checks binding visits logs _
    (capped_charge book final P V Q m queries schedule oneKey sep)).trans_eq ?_
  unfold plainLoss lossBound
  ring

omit queries oneRow oneKey checks binding visits

theorem comparison (q m n : ℕ) :
    lossBound q m n = (charge q : ℝ) + ((q:ℝ)+1)/((m:ℝ)+1) + ((q:ℝ)+1)/((n:ℝ)+1) := by
  rw [(arithmetic q).2]
  unfold lossBound
  push_cast
  ring

theorem scale :
    (1:ℝ) < lossBound 8 7 7 ∧
    (1:ℝ)/2^24 < lossBound (2^100) (2^128-1) (2^128-1) ∧
    lossBound (2^100) (2^128-1) (2^128-1) < (1:ℝ)/2^23 := by
  norm_num [lossBound,Params.v1Modulus_eq]

end ProtogaLattice.Exec.IVC.InteractiveGame.Checkpoint.Adaptive
