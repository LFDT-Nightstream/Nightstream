import ProtogaLattice.Proofs.History.Checkpoint.Replay.TableCharge

/-! # A prover query budget and a separate v1 verification pass -/

namespace ProtogaLattice.Exec.IVC.InteractiveGame.Checkpoint
open AdaptiveFoldGame HistoryAdaptiveFork.ChosenFile.Retry Protocols.IVC Finset Fintype RoK
  ChallengeWords AddressCharge
open scoped Classical BigOperators
attribute [local instance] Circuit.fact_nonSquare_v1
attribute [local irreducible] paths fieldChallenges Params.nega64ChallengeSet Hit
local notation "q" => Params.v1Modulus

theorem fee_nonneg (i : Input) : 0 ≤ fee i := by
  cases i <;> simp only [fee] <;> positivity

noncomputable def prices : List ℝ :=
  [25/(q:ℝ)^2,6/(q:ℝ)^2,2/(q:ℝ)^2] ++ List.replicate 25 (8/(q:ℝ)^2) ++
  [3/(q:ℝ)^2,1/5^64,1/5^64]

theorem prices_total : prices.sum = 236/(q:ℝ)^2 + 2/5^64 := by
  simp only [prices,List.sum_append,List.sum_cons,List.sum_nil,List.sum_replicate,nsmul_eq_mul]
  ring

private theorem prices_nonneg : ∀ y ∈ prices, 0 ≤ y := by
  simp only [prices,List.mem_append,List.mem_cons,List.mem_replicate,List.not_mem_nil,or_false]
  intro y h
  rcases h with (h|h)|h
  · rcases h with rfl|rfl|rfl <;> positivity
  · rw [h.2]; positivity
  · rw [or_self] at h
    rcases h with h|h <;> rw [h] <;> positivity

private theorem sublist_sum (xs ys : List ℝ) (h : xs.Sublist ys) (lo : ∀ y ∈ ys, 0 ≤ y) :
    xs.sum ≤ ys.sum := by
  induction h with
  | slnil => exact le_rfl
  | cons a _ ih =>
    rw [List.sum_cons]
    exact le_add_of_nonneg_of_le (lo a List.mem_cons_self) (ih fun y hy => lo y (List.mem_cons_of_mem _ hy))
  | cons_cons a _ ih =>
    rw [List.sum_cons,List.sum_cons]
    exact add_le_add le_rfl (ih fun y hy => lo y (List.mem_cons_of_mem _ hy))

variable {K α β : Type} {seed : List UInt8} {s : Statement seed} (book : Book K)
  (P : OracleComp K Word β) (V : β → OracleComp K Word α)

private theorem distinct_le (J : K → Word) (ks : List K) :
    ∑ k ∈ ks.toFinset, fee (atKey book J k) ≤
      ((ks.map fun k => fee (atKey book J k)).filter (· ≠ 0)).sum := by
  induction ks with
  | nil => simp
  | cons k ks ih =>
    rw [List.toFinset_cons,List.map_cons,List.filter_cons]
    have lo := fee_nonneg (atKey book J k)
    refine le_trans (b := fee (atKey book J k) + ∑ j ∈ ks.toFinset, fee (atKey book J j)) ?_ ?_
    · by_cases hk : k ∈ ks.toFinset
      · rw [insert_eq_of_mem hk]
        exact le_add_of_nonneg_left lo
      · rw [sum_insert hk]
    · split
      · rw [List.sum_cons]
        exact add_le_add le_rfl ih
      · next h =>
        simp only [decide_eq_true_eq,ne_eq,not_not] at h
        rwa [h,zero_add]

def Scheduled : Prop := ∀ J : K → Word,
  ((((V (P.run J)).trace J).map Prod.fst).map fun k => fee (atKey book J k)).filter
    (· ≠ 0) |>.Sublist prices

noncomputable def plainLoss (Q : ℕ) : ℝ := (236 + 25*Q)/(q:ℝ)^2 + 2/5^64

theorem verifier_le (schedule : Scheduled book P V) (J : K → Word) :
    bill book (V (P.run J)) J ≤ prices.sum :=
  (distinct_le book J _).trans (sublist_sum _ _ (schedule J) prices_nonneg)

theorem combined_le (Q : ℕ) (queries : P.QueryBound Q) (schedule : Scheduled book P V)
    (J : K → Word) : bill book (P.bind V) J ≤ plainLoss Q := by
  have merge : visited (P.bind V) J = visited P J ∪ visited (V (P.run J)) J := by
    simp [visited,OracleComp.trace_bind]
  calc
    _ ≤ bill book P J + bill book (V (P.run J)) J := by
      unfold bill
      rw [merge,← sum_union_inter]
      exact le_add_of_nonneg_right (sum_nonneg fun k _ => fee_nonneg _)
    _ ≤ Q * (25/(q:ℝ)^2) + prices.sum := add_le_add (bill_le book P J Q queries) (verifier_le book P V schedule J)
    _ = plainLoss Q := by rw [prices_total,plainLoss]; ring

variable [Fintype K] {τ : Type} [Fintype τ] [Nonempty τ]
  (draw : (K → Word) × τ → Option (Certificate seed s))

theorem with_coins (Q : ℕ) (queries : P.QueryBound Q) (schedule : Scheduled book P V)
    (observed : ∀ t, Recorded book (P.bind V) (fun J => draw (J,t))) (w : Openings) :
    fixedHit draw w ≤ plainLoss Q := by
  unfold fixedHit
  rw [← univ_product_univ,expect_product,Finset.expect_comm]
  refine Finset.expect_le univ_nonempty fun t _ => ?_
  exact (table_hits book (P.bind V) _ (observed t) w).trans
    (Finset.expect_le univ_nonempty fun J _ => combined_le book P V Q queries schedule J)

theorem with_retries (Q n : ℕ) (queries : P.QueryBound Q) (schedule : Scheduled book P V)
    (observed : ∀ t, Recorded book (P.bind V) (fun J => draw (J,t))) (allowed : Allowed draw) :
    (𝔼 i, 𝔼 t : Tape ((K → Word) × τ) n, lost draw n i t) ≤ plainLoss Q + 1/(n+1) :=
  weighted draw n _ (by unfold plainLoss; positivity) allowed
    (with_coins book P V draw Q queries schedule observed)

end ProtogaLattice.Exec.IVC.InteractiveGame.Checkpoint
