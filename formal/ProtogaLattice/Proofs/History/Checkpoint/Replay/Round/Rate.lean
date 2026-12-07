import ProtogaLattice.Proofs.History.Checkpoint.Replay.Round.Trial
import ProtogaLattice.Proofs.History.Checkpoint.Replay.Probes.RootedChild
import ProtogaLattice.Proofs.History.Checkpoint.Replay.Lambda.Extraction

/-! # Recovery and child calls for the accepted file’s sumcheck rounds -/

namespace ProtogaLattice.Exec.IVC.CheckpointRoundRate
open AdaptiveFoldGame HistoryAdaptiveFork.ChosenFile CheckpointBlockChosen CheckpointBlockVisit CheckpointStageCharge
  CheckpointPermutation CheckpointBlockExposure CheckpointNestedBlock CheckpointBlockWork
  CheckpointEightProgram CheckpointEightRate CheckpointSampledWork Finset Fintype
open OracleComp OracleSpec
open scoped BigOperators
local notation "Q" => Params.v1Modulus
variable (a : Application) (seed : List UInt8)
open CheckpointLambdaProgram (Sixteen)
abbrev Child := World → Option (Sixteen a seed)
abbrev root (out : Sixteen a seed) : Row a seed := out.1.1.1.1

variable (idx : Fin 25)

theorem read_root (x : Block) (child : Child a seed) (p : World) :
    CheckpointRootedChild.atInput a seed (CheckpointRoundBlock.rawInput a seed idx) (root a seed) x child p =
      CheckpointRoundTrial.readAt a seed idx x child p := by
  classical
  unfold CheckpointRootedChild.atInput CheckpointRoundTrial.readAt CheckpointFullTrial.readAt
  cases got : child p with
  | none => rfl
  | some out =>
    by_cases key : CheckpointRoundBlock.rawInput a seed idx out.1.1.1.1.1 p = x <;> simp [root,CheckpointRoundTrial.address,key,Option.filter]

noncomputable def initial (child : Child a seed) : Meter a seed :=
  CheckpointRootedChild.base a seed (CheckpointRoundBlock.rawInput a seed idx) (root a seed) child

theorem initial_eq (child : Child a seed) (x l h f r p) :
    initial a seed idx child x l h f r p = win (CheckpointRoundTrial.readAt a seed idx x child p.val) :=
  congrArg win (read_root a seed idx x child p.val)

theorem kept (child : Child a seed) (j slack : ℕ) (x l h f r p) :
    CheckpointRoundTrial.gain a seed idx child j slack x l h f r p ≤ initial a seed idx child x l h f r p := by
  rw [initial_eq]
  apply expect_le univ_nonempty
  intro bits _
  cases got : CheckpointRoundTrial.trial a seed idx f child p j slack bits with
  | none => change (0 : ℝ) ≤ win _; unfold win; split <;> norm_num
  | some result =>
    obtain ⟨original,q,alt⟩ := result
    obtain ⟨orig,_,key,_⟩ := CheckpointFullTrial.run_result (CheckpointRoundTrial.address a seed idx) (CheckpointRoundTrial.bad a seed idx) f child p j slack bits original alt q got
    have ok := (CheckpointFullTrial.accepted (CheckpointRoundTrial.address a seed idx) x child p.val original).mpr ⟨orig,key⟩
    change win (some (original,q,alt)) ≤ win (CheckpointFullTrial.readAt (CheckpointRoundTrial.address a seed idx) x child p.val)
    rw [ok]; rfl

variable (A : Producer a seed)
theorem source (slack n m k j : ℕ) (i : Retry.Tape (Coin slack) n) (o : Retry.Tape (Coin slack) m)
    (t : Retry.Tape (Coin slack) k) (b : Retry.Tape (CheckpointFullTrial.Coin slack) j) (N : ℕ) (bound : (forward (checkedProgram a seed A)).QueryBound N)
    (room : N < Q^5) (p : World) :
    let child := CheckpointLambdaProgram.run a seed A slack n m k j i o t b
    win (child p) = measured a seed (CheckpointRoundBlock.rawInput a seed idx) A (initial a seed idx child) p := by
  intro child
  apply CheckpointRootedChild.source a seed A (CheckpointRoundBlock.absorbedOps a seed idx)
    (root a seed) child _ (CheckpointRoundBlock.query a seed idx) N bound room p
  intro w out hit
  have eight := (CheckpointLambdaProgram.original_evidence a seed A slack n m k j i o t b w out hit).1
  exact CheckpointLambdaEvidence.rooted a seed A slack n m k i o t w out.1 eight

noncomputable def stageLoss (N j slack : ℕ) : ℝ := 1/((j:ℝ)+1) + j*(1/2^slack) + CheckpointRoundUniform.rootLoss N

theorem after_child (N slack n m k j cap : ℕ) (i : Retry.Tape (Coin slack) n) (o : Retry.Tape (Coin slack) m)
    (t : Retry.Tape (Coin slack) k) (b : Retry.Tape (CheckpointFullTrial.Coin slack) j)
    (budget : MixedBound (CheckpointPermutation.guard a seed (CheckpointBlockExposure.verified a seed A)) N) (room : N < Q^5) :
    let child := CheckpointLambdaProgram.run a seed A slack n m k j i o t b
    (𝔼 p : World, win (child p)) - N*stageLoss N cap slack ≤
      𝔼 p, measured a seed (CheckpointRoundBlock.rawInput a seed idx) A (CheckpointRoundTrial.gain a seed idx child cap slack) p := by
  intro child
  apply retained a seed (CheckpointRoundBlock.rawInput a seed idx) A (initial a seed idx child) (CheckpointRoundTrial.gain a seed idx child cap slack)
    _ (source a seed idx A slack n m k j i o t b N (mixed_bound a seed _ N budget) room)
    (kept a seed idx child cap slack) _ (by unfold stageLoss CheckpointRoundUniform.rootLoss; positivity) N budget room
  intro x l h f r live len
  simp_rw [initial_eq]
  exact CheckpointRoundTrial.fixed_rate a seed idx f child (Classical.choice live) N cap slack len
    (room.trans_le (Nat.pow_le_pow_right (by decide : 0 < Q) (by decide : 5 ≤ 16)))

end ProtogaLattice.Exec.IVC.CheckpointRoundRate
