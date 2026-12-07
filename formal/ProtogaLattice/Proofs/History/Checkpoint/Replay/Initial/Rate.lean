import ProtogaLattice.Proofs.History.Checkpoint.Replay.Initial.Trial
import ProtogaLattice.Proofs.History.Checkpoint.Replay.Probes.RootedChild
import ProtogaLattice.Proofs.History.Checkpoint.Replay.Eight.Rate

/-! # Loss and alternate calls for the accepted file’s joint initial checkpoint -/

namespace ProtogaLattice.Exec.IVC.CheckpointInitialRate
open AdaptiveFoldGame HistoryAdaptiveFork.ChosenFile CheckpointPermutation CheckpointBlockChosen
  CheckpointBlockWork CheckpointBlockExposure CheckpointStageCharge CheckpointEightProgram
  CheckpointSampledWork CheckpointNestedBlock RoK.PermQuery Finset Fintype
open CheckpointInitialBlock (rawInput)
open CheckpointInitialTrial (Child selected counted)
open scoped BigOperators
local notation "Q" => Params.v1Modulus
variable (a : Application) (seed : List UInt8)

abbrev root (out : Eight a seed) : Row a seed := out.1.1.1

noncomputable def gain (child : Child a seed) (n slack : ℕ) : Meter a seed :=
  fun x _ _ _ _ p => 𝔼 bits, win (selected a seed x child p n slack bits).1

noncomputable def work (child : Child a seed) (n slack : ℕ) : Meter a seed :=
  fun x _ _ _ _ p => 𝔼 bits, ((selected a seed x child p n slack bits).2 : ℝ)

noncomputable def initial (child : Child a seed) : Meter a seed :=
  CheckpointRootedChild.base a seed (rawInput a seed) (root a seed) child

theorem read_root (x : Block) (child : Child a seed) (p : World) :
    CheckpointRootedChild.atInput a seed (rawInput a seed) (root a seed) x child p =
      CheckpointInitialTrial.readAt a seed x child p := by
  classical
  unfold CheckpointRootedChild.atInput CheckpointInitialTrial.readAt CheckpointFullTrial.readAt CheckpointInitialTrial.address
  cases got : child p with
  | none => rfl
  | some out =>
    by_cases key : rawInput a seed out.1.1.1.1 p = x <;> simp [root,key,Option.filter]

theorem initial_eq (child : Child a seed) (x l h f r p) :
    initial a seed child x l h f r p = win (CheckpointInitialTrial.readAt a seed x child p.val) :=
  congrArg win (read_root a seed x child p.val)

theorem kept (child : Child a seed) (n slack : ℕ) (x l h f r p) :
    gain a seed child n slack x l h f r p ≤ initial a seed child x l h f r p := by
  rw [initial_eq]
  apply expect_le univ_nonempty
  intro bits _
  cases got : (selected a seed x child p n slack bits).1 with
  | none => change (0 : ℝ) ≤ win _; unfold win; split <;> norm_num
  | some result =>
    obtain ⟨orig,q,alt⟩ := result
    have hit := (CheckpointWalkTrial.run_result (CheckpointInitialTrial.readAt a seed x child)
      (CheckpointInitialTrial.bad a seed) p x n slack bits orig q alt got).1
    simp [hit,win]

theorem room_walk {N : ℕ} (room : N < Q^5) : N+6 ≤ Q^12 :=
  (Nat.add_le_add_right room.le 6).trans (by decide +kernel)

noncomputable def stageLoss (N n slack : ℕ) : ℝ :=
  1/((n:ℝ)+1)+n*(1/2^slack)+27/(Q:ℝ)^2+CheckpointInitialAverage.capLoss N

variable (A : Producer a seed)

theorem source (slack n m k : ℕ) (inner : Retry.Tape (Coin slack) n) (middle : Retry.Tape (Coin slack) m)
    (sigma : Retry.Tape (Coin slack) k) (N : ℕ) (bound : (forward (checkedProgram a seed A)).QueryBound N)
    (room : N < Q^5) (p : World) :
    let child := CheckpointEightProgram.run a seed A slack n m k inner middle sigma
    win (child p) = measured a seed (rawInput a seed) A (initial a seed child) p := by
  intro child
  apply CheckpointRootedChild.source a seed A (CheckpointInitialBlock.absorbedOps a seed)
    (root a seed) child _ (CheckpointInitialBlock.query a seed) N bound room p
  intro w out hit
  have four := CheckpointLambdaPair.original_child a seed A slack n m k inner middle sigma w out hit
  exact CheckpointEightRate.four_rooted a seed A slack n m inner middle w out.1 four

theorem after_child (N slack n m k cap : ℕ) (inner : Retry.Tape (Coin slack) n)
    (middle : Retry.Tape (Coin slack) m) (sigma : Retry.Tape (Coin slack) k)
    (budget : MixedBound (CheckpointPermutation.guard a seed (verified a seed A)) N) (room : N < Q^5) :
    let child := CheckpointEightProgram.run a seed A slack n m k inner middle sigma
    (𝔼 p : World, win (child p)) - N*stageLoss N cap slack ≤
      𝔼 p, 𝔼 bits, win (counted a seed A child cap slack bits p).1 := by
  intro child
  have loss := retained a seed (rawInput a seed) A (initial a seed child) (gain a seed child cap slack)
    _ (source a seed A slack n m k inner middle sigma N (mixed_bound a seed _ N budget) room)
    (kept a seed child cap slack) (stageLoss N cap slack)
    (by unfold stageLoss CheckpointInitialAverage.capLoss; positivity) N budget room
    (fun x l h f r live size => by
      simp_rw [initial_eq]
      exact CheckpointWalkTrial.fixed_rate (CheckpointInitialTrial.readAt a seed x child)
        (CheckpointInitialTrial.bad a seed) live.some f N cap slack size (room_walk room) _
        (by positivity) (fun q w _ => CheckpointInitialTrial.rare a seed q w))
  simp_rw [CheckpointInitialTrial.measured_eq a seed A child cap slack _ (fun out => win out.1) rfl]
  exact loss

theorem original_calls (child : Child a seed) (N n slack : ℕ)
    (budget : MixedBound (CheckpointPermutation.guard a seed (verified a seed A)) N) (room : N < Q^5) :
    (𝔼 p : World, 𝔼 bits, ((counted a seed A child n slack bits p).2 : ℝ)) ≤
      N*(1+workBias n slack) := by
  simp_rw [CheckpointInitialTrial.measured_eq a seed A child n slack _ (fun out => (out.2 : ℝ)) (by simp)]
  apply original_mean a seed (rawInput a seed) A (work a seed child n slack)
    (fun x l h f r p => expect_nonneg (fun _ _ => Nat.cast_nonneg _))
    (1+workBias n slack) (by linarith [workBias_nonneg n slack]) N budget room
  intro x l h f r live size
  exact CheckpointWalkTrial.fixed_work (CheckpointInitialTrial.readAt a seed x child)
    (CheckpointInitialTrial.bad a seed) live.some f N n slack size (room_walk room)

end ProtogaLattice.Exec.IVC.CheckpointInitialRate
