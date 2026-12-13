import ProtogaLattice.Proofs.History.Checkpoint.Ideal.ReturnSearch

/-! # Scan and replay calls for one selected row -/

namespace ProtogaLattice.Exec.IVC.InteractiveGame.Checkpoint.Ideal.Byte
open AdaptiveFoldGame HistoryAdaptiveFork.ChosenFile FinalResponse Finset Fintype
open scoped BigOperators Classical

variable {Ω K : Type} [Fintype Ω] (visits : Ω → Finset K) (pick : Ω → Option K)
  (scan replay : Ω → ℕ) (n : ℕ)

noncomputable def rowCalls (k : K) (i : Ω) (t : Retry.Tape ↥(pool visits k) n) : ℕ :=
  scan i + prefixCost (fun j : pool visits k => scan j.val) n t (seek visits pick n k t).2 +
    replay i + ((seek visits pick n k t).1.map fun j => replay j.val).getD 0

theorem rowCalls_le (k : K) (i : Ω) (t : Retry.Tape ↥(pool visits k) n)
    (N M : ℕ) (hscan : ∀ j, scan j ≤ N) (hreplay : ∀ j, replay j ≤ M) :
    rowCalls visits pick scan replay n k i t ≤ (n+1)*N + 2*M := by
  have prefix_le (m : ℕ) (u : Retry.Tape ↥(pool visits k) m) (r : ℕ) :
      prefixCost (fun j : pool visits k => scan j.val) m u r ≤ m*N := by
    induction m generalizing r with
    | zero => simp [prefixCost]
    | succ m ih =>
      obtain ⟨j,rest⟩ := u
      cases r with
      | zero => exact Nat.zero_le _
      | succ r =>
        rw [prefixCost,Nat.succ_mul,Nat.add_comm (m*N)]
        exact Nat.add_le_add (hscan j.val) (ih rest r)
  have last_le : ((seek visits pick n k t).1.map fun j => replay j.val).getD 0 ≤ M := by
    cases (seek visits pick n k t).1 with
    | none => exact Nat.zero_le _
    | some j => exact hreplay j.val
  unfold rowCalls
  rw [Nat.succ_mul,two_mul]
  have := prefix_le n t (seek visits pick n k t).2
  specialize hscan i
  specialize hreplay i
  omega

theorem row_price_given (cover : ∀ i k, pick i = some k → k ∈ visits i)
    (N : ℕ) (limit : (𝔼 i, atReturn pick (searchPrice visits pick scan n) i) ≤
      N * 𝔼 i, (scan i:ℝ)) :
    (𝔼 i, ((if pick i = none then (scan i : ℝ) else 0) +
      atReturn pick (fun k j => 𝔼 t, (rowCalls visits pick scan replay n k j t : ℝ)) i)) ≤
      ((N:ℝ)+1) * (𝔼 i, (scan i:ℝ)) + (𝔼 i, (replay i:ℝ)) +
        𝔼 i, atReturn pick (fun k _ =>
          𝔼 t, ((seek visits pick n k t).1.map fun j => (replay j.val:ℝ)).getD 0) i := by
  rw [add_mul,one_mul,add_comm ((N:ℝ) * _)]
  refine le_trans ?_ (add_le_add (add_le_add
    (add_le_add le_rfl limit) le_rfl) le_rfl)
  simp only [← expect_add_distrib]
  apply expect_le_expect
  intro i _
  unfold atReturn
  cases hit : pick i with
  | none => simp
  | some k =>
    have : Nonempty ↥(pool visits k) := ⟨⟨i,mem_filter.mpr ⟨mem_univ _,cover i k hit⟩⟩⟩
    simp [rowCalls,searchPrice,expect_add_distrib]
    apply expect_le_expect
    intro t _
    cases (seek visits pick n k t).1 <;> simp

theorem row_price_with_scan (cover : ∀ i k, pick i = some k → k ∈ visits i)
    (N : ℕ) (limit : ∀ i, (visits i).card ≤ N) :
    (𝔼 i, ((if pick i = none then (scan i : ℝ) else 0) +
      atReturn pick (fun k j => 𝔼 t, (rowCalls visits pick scan replay n k j t : ℝ)) i)) ≤
      ((N:ℝ)+1) * (𝔼 i, (scan i:ℝ)) + (𝔼 i, (replay i:ℝ)) +
        𝔼 i, atReturn pick (fun k _ =>
          𝔼 t, ((seek visits pick n k t).1.map fun j => (replay j.val:ℝ)).getD 0) i :=
  row_price_given visits pick scan replay n cover N (search_price visits pick cover N limit scan n)

end ProtogaLattice.Exec.IVC.InteractiveGame.Checkpoint.Ideal.Byte
