import ProtogaLattice.Proofs.History.Checkpoint.Ideal.RowPrice
import ProtogaLattice.Proofs.History.Checkpoint.Ideal.RowTransport

/-! # Scans are charged on every attempt and replay only on the first match -/

namespace ProtogaLattice.Exec.IVC.InteractiveGame.Checkpoint.Ideal.Byte
open AdaptiveFoldGame HistoryAdaptiveFork.ChosenFile FinalResponse Finset Fintype
open scoped BigOperators Classical

variable {Ω K : Type} [Fintype Ω] (visits : Ω → Finset K) (pick : Ω → Option K)
  (front : Ω → ℕ) (back : Ω → ℝ)

noncomputable def searchBill (n : ℕ) (k : K) (i : Ω) :=
  searchPrice visits pick front n k i + landedCost visits pick back n k i

local notation "bill" => searchBill visits pick front back

theorem bill_nonneg (pos : ∀ i, 0 ≤ back i) (n : ℕ) (k : K) (i : Ω) :
    0 ≤ bill n k i := by
  refine add_nonneg (expect_nonneg fun _ _ => Nat.cast_nonneg _) ?_
  unfold landedCost
  apply expect_nonneg
  intro t _
  cases (seek visits pick n k t).1 <;> simp [pos]

theorem bill_zero (k : K) (i : Ω) : bill 0 k i = 0 := by
  simp [searchBill,searchPrice,landedCost,seek,Retry.search,prefixCost]

theorem bill_step (n : ℕ) (k : K) (i : Ω) [Nonempty ↥(pool visits k)] :
    bill (n+1) k i =
      𝔼 j : pool visits k, ((front j.val:ℝ) +
        if pick j.val = some k then back j.val else bill n k i) := by
  let test := returns visits pick k
  have split (j : pool visits k) (c : ℝ) :
      (if pick j.val = some k then back j.val else c) =
      (if test j then back j.val else 0) + (if test j then (0:ℝ) else 1)*c := by
    by_cases h : pick j.val = some k <;> simp [test,returns,reached,h]
  simp_rw [split]
  rw [expect_add_distrib,expect_add_distrib,← expect_mul]
  simp only [searchBill,searchPrice,landedCost,seek,search_cost,search_weight,Retry.calls]
  unfold Retry.rejects test
  ring

theorem bill_mean (cover : ∀ i k, pick i = some k → k ∈ visits i)
    (N : ℕ) (limit : ∀ i, (visits i).card ≤ N) (pos : ∀ i, 0 ≤ back i) (n : ℕ) :
    (𝔼 i, atReturn pick (bill n) i) ≤ N * (𝔼 i, (front i:ℝ)) + 𝔼 i, back i := by
  refine le_trans ?_ (add_le_add (search_price visits pick cover N limit front n)
    (seek_transport visits pick cover back pos n))
  rw [← expect_add_distrib]
  apply expect_le_expect
  intro i _
  unfold atReturn
  cases pick i <;> simp [searchBill]

end ProtogaLattice.Exec.IVC.InteractiveGame.Checkpoint.Ideal.Byte
