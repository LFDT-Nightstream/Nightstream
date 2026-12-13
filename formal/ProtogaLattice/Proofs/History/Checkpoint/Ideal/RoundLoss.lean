import ProtogaLattice.Proofs.History.Checkpoint.Ideal.RoundTest
import ProtogaLattice.Proofs.History.Checkpoint.Ideal.MixTest
import ProtogaLattice.Proofs.History.Checkpoint.Ideal.SigmaTest
import ProtogaLattice.Proofs.History.Checkpoint.Ideal.AlphaTest
import ProtogaLattice.Proofs.History.Checkpoint.Ideal.FrontLoss

/-! # All fixed-candidate challenge errors on the original permutation -/

namespace ProtogaLattice.Exec.IVC.InteractiveGame.Checkpoint.Ideal.Byte
open Math Relations Protocols Protocols.IVC AdaptiveFoldGame HistoryFoldCollision
  HistoryAdaptiveFork.ChosenFile HistoryCheckpointBytes HistoryAddressResume HistoryByteSubmission
  ChallengeWords FinalResponse
open scoped Classical
attribute [local instance] Circuit.fact_nonSquare_v1
attribute [local irreducible] paths fieldChallenges Params.nega64ChallengeSet
local notation "Q" => Params.v1Modulus
local notation "C" => Params.nega64ChallengeSet.C
local notation "E" => Fq2 Q 2
open FoldSegment Finset Fintype
open scoped BigOperators
open CheckpointPermutation CheckpointFinalBlock CheckpointBlockWork
open CheckpointBlockChosen (World Producer escape)
open CheckpointBlockLeaf (leafOracle)
open CheckpointRoundCausal (ch)
open CheckpointBlockExposure (verified)
local notation "R" => NegaQ Q 64

variable (a : Application) (seed : List UInt8) (A : Producer a seed)
  (s : Statement seed) (w : Openings)

theorem later_split (p : World) (hit : LaterHit a seed A s w p) :
    (∃ j, RoundHit a seed A s w j p) ∨ MixHit a seed A s w p ∨
      SigmaHit a seed A s w p ∨ AlphaHit a seed A s w p := by
  obtain ⟨r,ok,st,k,mem,bad⟩ := hit
  simp only [later,List.mem_append,List.mem_ofFn,List.mem_cons,List.not_mem_nil,or_false] at mem
  rcases mem with ⟨j,rfl⟩ | rfl | rfl | rfl
  · exact .inl ⟨j,round_fires a seed A s w j p r ok st bad⟩
  · exact .inr (.inl (mix_fires a seed A s w p r ok st bad))
  · exact .inr (.inr (.inl (sigma_fires a seed A s w p r ok st bad)))
  · exact .inr (.inr (.inr (alpha_fires a seed A s w p r ok st bad)))

theorem union_stages (clean hit : Prop) (round : Fin 25 → Prop) (mix sigma alpha : Prop)
    (part : hit → (∃ j, round j) ∨ mix ∨ sigma ∨ alpha) :
    indicator (clean ∧ hit) ≤ (∑ j, indicator (clean ∧ round j)) + indicator (clean ∧ mix) +
      indicator (clean ∧ sigma) + indicator (clean ∧ alpha) := by
  have pos (u : Prop) : 0 ≤ indicator u := by unfold indicator; split <;> norm_num
  have hz : 0 ≤ ∑ j, indicator (clean ∧ round j) :=
    sum_nonneg fun _ _ => pos _
  have yes {u : Prop} (h : u) : indicator u = 1 := ite_eq_left h
  by_cases h : clean ∧ hit
  · rw [yes h]
    rcases part h.2 with ⟨j,bad⟩ | bad | bad | bad
    · have one : (1:ℝ) ≤ ∑ i, indicator (clean ∧ round i) :=
        (yes (And.intro h.1 bad)).symm.le.trans (single_le_sum (fun _ _ => pos _) (mem_univ j))
      exact le_add_of_le_of_nonneg (le_add_of_le_of_nonneg (le_add_of_le_of_nonneg one (pos _)) (pos _)) (pos _)
    · rw [yes (And.intro h.1 bad)]
      exact le_add_of_le_of_nonneg (le_add_of_le_of_nonneg (le_add_of_nonneg_left hz) (pos _)) (pos _)
    · rw [yes (And.intro h.1 bad)]
      exact le_add_of_le_of_nonneg (le_add_of_nonneg_left (add_nonneg hz (pos _))) (pos _)
    · rw [yes (And.intro h.1 bad)]
      exact le_add_of_nonneg_left (add_nonneg (add_nonneg hz (pos _)) (pos _))
  · rw [indicator,ite_eq_right h]
    exact add_nonneg (add_nonneg (add_nonneg hz (pos _)) (pos _)) (pos _)

theorem later_sum (p : World) :
    indicator (¬ escape a seed A p ∧ LaterHit a seed A s w p) ≤
      (∑ j, indicator (¬ escape a seed A p ∧ RoundHit a seed A s w j p)) +
      indicator (¬ escape a seed A p ∧ MixHit a seed A s w p) +
      indicator (¬ escape a seed A p ∧ SigmaHit a seed A s w p) +
      indicator (¬ escape a seed A p ∧ AlphaHit a seed A s w p) :=
  union_stages _ _ (fun j => RoundHit a seed A s w j p) _ _ _ (later_split a seed A s w p)

noncomputable def remainingFee (N : ℕ) :=
  N * blockFee N (203/(Q:ℝ)^2 + 2*ringFee)

noncomputable def readFee (N : ℕ) := frontLoss N + remainingFee N

variable (N : ℕ) (budget : MixedBound (CheckpointPermutation.guard a seed (verified a seed A)) N)
  (room : N < Q^5)
include budget room

theorem later_bound : laterRate a seed A s w ≤ remainingFee N := by
  refine (expect_le_expect (s := univ) fun p _ => later_sum a seed A s w p).trans ?_
  simp only [expect_add_distrib,expect_sum_comm]
  have rounds := sum_le_sum (s := univ) (fun j _ => round_rate a seed A s w j N budget room)
  refine (add_le_add (add_le_add (add_le_add rounds (mix_rate a seed A s w N budget room))
    (sigma_rate a seed A s w N budget room)) (alpha_rate a seed A s w N budget room)).trans_eq ?_
  rw [sum_const,nsmul_eq_mul,card_univ,Fintype.card_fin]
  unfold remainingFee blockFee
  push_cast
  ring

theorem fixed_read : hitRate A (environment a seed) s w ≤ readFee N :=
  (read_rate a seed A s w N budget room).trans (add_le_add le_rfl (later_bound a seed A s w N budget room))

theorem worst_read : worstRead A (environment a seed) s ≤ readFee N := by
  refine read_bound A (environment a seed) s _ ?_ fun u => fixed_read a seed A s u N budget room
  unfold readFee frontLoss frontFee remainingFee blockFee ringFee CheckpointBlockChosen.capacityLoss
    CheckpointInitialAverage.capLoss
  positivity

end ProtogaLattice.Exec.IVC.InteractiveGame.Checkpoint.Ideal.Byte
