import ProtogaLattice.Proofs.History.Checkpoint.Ideal.VisitWork
import ProtogaLattice.Proofs.History.Checkpoint.Ideal.RowCost

/-! # Query allowance from the initial visits and the final retry count -/

namespace ProtogaLattice.Exec.IVC.InteractiveGame.Checkpoint.Ideal.Byte
open AdaptiveFoldGame HistoryAdaptiveFork.ChosenFile FinalResponse Finset Fintype
open scoped BigOperators Classical

theorem search_supported {Ω K : Type} [Fintype Ω] (visits : Ω → Finset K) (pick : Ω → Option K)
    (cover : ∀ i k, pick i = some k → k ∈ visits i)
    (J : ℕ) (width : ∀ i, (supported visits pick i).card ≤ J) (scan : Ω → ℕ) (n : ℕ) :
    (𝔼 i, atReturn pick (searchPrice visits pick scan n) i) ≤ J * 𝔼 i, (scan i:ℝ) := by
  have price := work_mean visits pick (fun _ i => (scan i:ℝ)) cover (fun _ _ => Nat.cast_nonneg _) n
  refine le_trans (le_of_eq ?_) (price.trans ?_)
  · apply expect_congr rfl
    intro i _
    unfold atReturn
    cases h : pick i with
    | none => rfl
    | some k =>
      have : Nonempty ↥(pool visits k) := ⟨⟨i,mem_filter.mpr ⟨mem_univ _,cover i k h⟩⟩⟩
      simp only [Option.map_some,Option.getD_some,searchPrice,seek,search_cost,visitWork]
  · rw [Finset.mul_expect]
    refine expect_le_expect fun i _ => ?_
    rw [sum_const,nsmul_eq_mul]
    exact mul_le_mul_of_nonneg_right (Nat.cast_le.mpr (width i)) (Nat.cast_nonneg _)

namespace Rows
open CheckpointBlockChosen (World Producer escape)
open CheckpointBlockExposure (verified)
open CheckpointBlockWork (MixedBound)
attribute [local instance] Circuit.fact_nonSquare_v1
set_option maxRecDepth 4096

noncomputable def siteReads (N slack : ℕ) (R : ℝ) := 3*(N:ℝ)+1 + inflation slack * R * (2*N)
noncomputable def siteQueries (J N slack : ℕ) (R : ℝ) := ((J:ℝ)+1)*N + 2 * siteReads N slack R

variable (a : Application) (seed : List UInt8) (A : Producer a seed) (slack m n N : ℕ)
  (budget : MixedBound (CheckpointPermutation.guard a seed (verified a seed A)) N)
  (R : ℝ) (draws : (𝔼 p : World, (CheckpointBlockChosen.selected a seed A p m).2) ≤ R)
local notation "V" => visited a seed A slack m
local notation "P" => pick a seed A slack m
local notation "front" => scan a seed A slack m
local notation "back" => replay a seed A slack m
include budget draws

theorem site_read_mean : (𝔼 j, (back j:ℝ)) ≤ siteReads N slack R := by
  rw [← univ_product_univ,expect_product]
  refine le_trans ?_ (Restoration.reading_cost a seed A slack m N budget R draws)
  apply expect_le_expect
  intro p _
  by_cases dirty : escape a seed A p <;> simp [replay,Restoration.readCost,dirty]

theorem site_queries (J : ℕ) (width : ∀ j, (supported V P j).card ≤ J) :
    (𝔼 j, meanCalls a seed A slack m n j) ≤ siteQueries J N slack R := by
  have scanMean : (𝔼 j, (front j:ℝ)) ≤ N :=
    expect_le univ_nonempty fun j _ => Nat.cast_le.mpr (scan_bound a seed A slack m j N budget)
  have readMean := site_read_mean a seed A slack m N budget R draws
  refine (row_price_given V P front back n (cover a seed A slack m) J
    (search_supported V P (cover a seed A slack m) J width front n)).trans ?_
  rw [siteQueries,two_mul,← add_assoc]
  exact add_le_add (add_le_add (mul_le_mul_of_nonneg_left scanMean (by positivity)) readMean)
    ((seek_transport V P (cover a seed A slack m) (fun j => (back j:ℝ))
      (fun _ => Nat.cast_nonneg _) n).trans readMean)

end Rows
end ProtogaLattice.Exec.IVC.InteractiveGame.Checkpoint.Ideal.Byte
