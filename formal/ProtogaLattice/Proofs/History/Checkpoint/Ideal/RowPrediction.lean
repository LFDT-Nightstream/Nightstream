import ProtogaLattice.Proofs.History.Checkpoint.Ideal.RowSearch
import ProtogaLattice.Proofs.History.Checkpoint.Ideal.GammaResidual

/-! # Predicting repeated invalid openings from the initial visit alone -/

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
local notation "Lab" => labels a seed A slack m
local notation "G" => prediction V P Lab
attribute [local irreducible] result retained invalidLabel BadRead

theorem forecast_read :
    atReturn P (forecast V P Lab) i ≤
      indicator (¬escape a seed A i.1 ∧ PredictedRead a seed A G i.1) := by
  have pos (u : Prop) : 0 ≤ indicator u := by unfold indicator; split <;> norm_num
  unfold atReturn
  cases hit : P i with
  | none => exact pos _
  | some h =>
    simp only [Option.map_some,Option.getD_some,forecast]
    split
    next yes =>
      obtain ⟨bad,eq⟩ := label_eq _ _ _ yes
      unfold labels at bad eq
      cases one : R i with
      | none => simp [one] at bad
      | some u =>
        have he := Option.some.inj (hit.symm.trans (retained_pick a seed A slack m i u one))
        simp only [one,Option.bind_some,he] at bad eq
        have event := Restoration.label_read a seed A slack m G i.1 i.2 u one bad eq.symm
        exact (ite_eq_left event).symm.le
    next => exact pos _

variable (N : ℕ) (budget : MixedBound (CheckpointPermutation.guard a seed (verified a seed A)) N)
  (room : N < Params.v1Modulus^5)
include budget room

theorem repeat_bound :
    (𝔼 j, atReturn P (unresolved V P Lab n) j) ≤
      N * (1/((n:ℝ)+1)) + predictionFee N := by
  refine (prediction_bound V P Lab (cover a seed A slack m) N
    (fun j => visit_limit a seed A N budget j.1) n).trans (add_le_add le_rfl ?_)
  refine le_trans (expect_le_expect fun j _ => forecast_read a seed A slack m j) ?_
  have bound := predicted_read a seed A G N budget room
  rw [← univ_product_univ,expect_product]
  simp only [Fintype.expect_const]
  exact bound

end ProtogaLattice.Exec.IVC.InteractiveGame.Checkpoint.Ideal.Byte.Rows
