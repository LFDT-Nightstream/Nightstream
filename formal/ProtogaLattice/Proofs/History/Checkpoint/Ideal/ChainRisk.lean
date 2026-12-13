import ProtogaLattice.Proofs.History.Checkpoint.Ideal.ChainCoins
import ProtogaLattice.Proofs.History.Checkpoint.Ideal.ChainStages

/-! # Adaptive predecessor selection with fresh private bits at each fold -/

namespace ProtogaLattice.Exec.IVC.InteractiveGame.Checkpoint.Ideal.Byte.Lazy.Recursive
open Protocols.IVC AdaptiveFoldGame HistoryFoldCollision HistoryAdaptiveFork.ChosenFile
  CheckpointPermutation CheckpointFinalBlock CheckpointBlockExposure CheckpointBlockChronology
  CheckpointBlockMatch CheckpointBlockVisit CheckpointBlockFamily CheckpointBlockLeaf
  CheckpointBlockWork CheckpointNestedBlock CheckpointSelectedCharge
  _root_.OracleComp _root_.OracleSpec RoK.SelectedCheckpoint Finset Fintype
open CheckpointBlockChosen (World Producer checkedProgram escape report)
open scoped Classical BigOperators
attribute [local instance] Circuit.fact_nonSquare_v1
attribute [local irreducible] paths fieldChallenges Params.nega64ChallengeSet
local notation "Q" => Params.v1Modulus
open CheckpointReachedPair CheckpointVerifierBudget AdaptiveChildStage LaneCost

abbrev Tapes (cap : ℕ) := Fin 64 → Word cap

variable (key : KeyInput) (slack m n N k cap : ℕ) (path : Tapes cap → Fin 64 → Stage key)
local notation "a" => key.app
local notation "seed" => List.ofFn key.seed
local notation "row" => fun t => submissions key (path t)

def Fresh := ∀ t i u, path (Function.update t i u) i = path t i

def Dropped (A : Producer a seed) (p : World) (u : Word cap) :=
  (result A (environment a seed p)).isSome = true ∧
    (singleTape a seed A slack m n N k p cap u).join = none

local notation "lost" => Dropped key slack m n N k cap

noncomputable def adaptiveMiss :=
  𝔼 t, 𝔼 p, indicator (∃ i, lost ((row) t i) p (t i))

theorem fresh_loss (fresh : Fresh key cap path) (i : Fin 64) :
    (𝔼 t, 𝔼 p, indicator (lost ((row) t i) p (t i))) =
      𝔼 t, tapeMiss a seed ((row) t i) slack m n N k cap := by
  let g := fun t u => 𝔼 p, indicator (lost ((row) t i) p u)
  have stable (t : Tapes cap) (u v : Word cap) : g (Function.update t i u) v = g t v := by
    simp only [g,submissions,fresh t i u]
  refine (resample_coordinate i g stable).trans ?_
  apply expect_congr rfl
  intro t _
  unfold g tapeMiss Dropped
  rw [expect_comm]

theorem fresh_union (fresh : Fresh key cap path) :
    adaptiveMiss key slack m n N k cap path ≤
      𝔼 t, ∑ i, tapeMiss a seed ((row) t i) slack m n N k cap := by
  rw [expect_sum_comm]
  simp_rw [← fresh_loss key slack m n N k cap path fresh]
  rw [← expect_sum_comm]
  apply expect_le_expect
  intro t _
  rw [← expect_sum_comm]
  apply expect_le_expect
  intro p _
  have pos (P : Prop) : 0 ≤ indicator P := by unfold indicator; split <;> norm_num
  by_cases miss : ∃ i, lost ((row) t i) p (t i)
  · obtain ⟨i,h⟩ := miss
    refine le_trans ?_ (single_le_sum (fun _ _ => pos _) (mem_univ i))
    rw [indicator,ite_eq_left (show ∃ j, lost ((row) t j) p (t j) from ⟨i,h⟩),indicator,ite_eq_left h]
  · rw [indicator,ite_eq_right miss]
    exact sum_nonneg fun _ _ => pos _

theorem adaptive_bound (fresh : Fresh key cap path) (nested : ∀ t, Extends key (path t))
    (S : ℕ) (budget : ∀ t i, MixedBound (path t i) S) (room : S + 69615 < Q^5) :
    adaptiveMiss key slack m n (S + 69615) k cap path ≤
      sharedLoss slack m n (S + 69615) k cap := by
  refine (fresh_union key slack m n _ k cap path fresh).trans ?_
  exact expect_le univ_nonempty fun t _ => path_sum key _ (nested t) S (budget t) slack m n k cap room

end ProtogaLattice.Exec.IVC.InteractiveGame.Checkpoint.Ideal.Byte.Lazy.Recursive
