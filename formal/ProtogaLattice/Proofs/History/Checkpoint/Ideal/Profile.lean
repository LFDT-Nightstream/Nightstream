import ProtogaLattice.Proofs.History.Checkpoint.Ideal.Front
import ProtogaLattice.Proofs.History.Checkpoint.Replay.Initial.Average

/-! # Initial error conditional on the permutation replies before the first squeeze -/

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

open CheckpointInitialWalk CheckpointInitialResample CheckpointInitialAverage CheckpointPermutation

variable {seed : List UInt8} (s : Statement seed) (w : Openings)
  {h : History} {x : Block}

theorem fresh_profile {cs : Profile} (ok : FreshProfile h x cs) (base : Completion h x cs) :
    (𝔼 p : Completion h x cs, frontScore s w (rates p.val x)) ≤ 33/(Q:ℝ)^2 := by
  let : Nonempty (Reference h x cs) := ⟨((CheckpointInitialResample.separate ok) base).1⟩
  rw [independent ok]
  refine expect_le univ_nonempty fun ref _ => ?_
  have eq (r : Rates) : rates ((CheckpointInitialResample.separate ok).symm (ref,r)).val x = r :=
    (move_read ok ref.val r).2.2
  simp_rw [eq]
  exact front_rate s w

noncomputable def frontFee (N : ℕ) := 33/(Q:ℝ)^2 + capLoss N

theorem profile_bound (base : Worlds h) (fresh : x ∉ h.map Prod.fst) (N : ℕ)
    (size : h.length ≤ N) (room : N < Q^5) :
    (𝔼 p : Worlds h, frontScore s w (rates p.val x)) ≤ frontFee N := by
  have space : N+6 ≤ Q^12 := (Nat.add_le_add_right room.le 6).trans (by decide +kernel)
  unfold frontFee
  rw [← one_mul (capLoss N)]
  refine restrict_mean base fresh _ _ (by positivity) _ zero_le_one N size space
    (fun _ ok live => fresh_profile s w ok live.some) ?_
  intro p _
  unfold frontScore indicator
  split <;> norm_num

end ProtogaLattice.Exec.IVC.InteractiveGame.Checkpoint.Ideal.Byte
