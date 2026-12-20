import ProtogaLattice.Proofs.History.Checkpoint.Ideal.RowSearch
import ProtogaLattice.Proofs.History.Checkpoint.Ideal.RowPrice
import ProtogaLattice.Proofs.History.Checkpoint.Ideal.GammaPairsCost

/-! # Charge scans on every reached attempt and final replays only at the two endpoints -/

namespace ProtogaLattice.Exec.IVC.InteractiveGame.Checkpoint.Ideal.Byte.Rows
open Protocols.IVC AdaptiveFoldGame HistoryAdaptiveFork.ChosenFile Finset Fintype
open CheckpointBlockChosen (World Producer escape)
open CheckpointBlockExposure (verified)
open CheckpointBlockWork (MixedBound)
open HistoryFoldCollision
open Restoration (selection selection_run select_iff reading reading_run)
open scoped Classical BigOperators
attribute [local instance] Circuit.fact_nonSquare_v1
set_option maxRecDepth 4096

variable (a : Application) (seed : List UInt8) (A : Producer a seed) (slack m n : ℕ)
local notation "V" => visited a seed A slack m
local notation "R" => retained a seed A slack m
local notation "P" => pick a seed A slack m
local notation "T" => ReturnTape a seed A slack m n
local notation "S" => seek V P n
variable (k : VisitKey) (i : Sample slack m)
open CheckpointPairFuel (limit)

noncomputable def scan := ((selection a seed A).trace i.1).length

noncomputable def replay := Restoration.readCost a seed A slack m i.2 i.1

local notation "front" => scan a seed A slack m
local notation "back" => replay a seed A slack m

noncomputable def calls := rowCalls V P front back n k i

noncomputable def meanCalls :=
  (if P i = none then (front i:ℝ) else 0) +
    atReturn P (fun h j => 𝔼 t, (calls a seed A slack m n h j t:ℝ)) i

noncomputable def cost (N slack : ℕ) : ℝ := ((N:ℝ)+1)*N + 2 * replayCalls N 0 slack

variable (N : ℕ) (budget : MixedBound (CheckpointPermutation.guard a seed (verified a seed A)) N)
  (room : N < Params.v1Modulus^5)
include budget

theorem scan_bound : front i ≤ N :=
  CheckpointPermutation.trace_bound i.1 (Restoration.selection_bound a seed A N budget)

theorem replay_bound : back i ≤ limit N m := by
  unfold replay Restoration.readCost
  split
  · exact Nat.zero_le _
  · exact Restoration.reading_bound a seed A slack m i.2 i.1 N budget

theorem worst (t : T k) :
    calls a seed A slack m n k i t ≤ (n+1)*N + 2 * limit N m :=
  rowCalls_le V P front back n k i t N _ (fun j => scan_bound a seed A slack m j N budget)
    (fun j => replay_bound a seed A slack m j N budget)

include room

theorem replay_mean : (𝔼 j, (back j:ℝ)) ≤ replayCalls N 0 slack := by
  rw [← univ_product_univ,expect_product]
  refine le_trans ?_ (Restoration.reading_mean a seed A slack m N budget room)
  apply expect_le_expect
  intro p _
  by_cases dirty : escape a seed A p <;> simp [replay,Restoration.readCost,dirty]

theorem expected : (𝔼 j, meanCalls a seed A slack m n j) ≤ cost N slack := by
  have scanMean : (𝔼 j, (front j:ℝ)) ≤ N :=
    expect_le univ_nonempty fun j _ => Nat.cast_le.mpr (scan_bound a seed A slack m j N budget)
  have readMean := replay_mean a seed A slack m N budget room
  refine (row_price_with_scan V P front back n (cover a seed A slack m) N
    (fun j => visit_limit a seed A N budget j.1)).trans ?_
  rw [cost,two_mul,← add_assoc]
  exact add_le_add (add_le_add (mul_le_mul_of_nonneg_left scanMean (by positivity)) readMean)
    ((seek_transport V P (cover a seed A slack m) (fun j => (back j:ℝ))
      (fun _ => Nat.cast_nonneg _) n).trans readMean)

end ProtogaLattice.Exec.IVC.InteractiveGame.Checkpoint.Ideal.Byte.Rows
