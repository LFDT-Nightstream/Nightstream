import ProtogaLattice.Proofs.History.Checkpoint.Replay.Lambda.Trial
import ProtogaLattice.Proofs.History.Checkpoint.Replay.Probes.RootedChild
import ProtogaLattice.Proofs.History.Checkpoint.Replay.Eight.Extraction

/-! # Recovery and child calls for the accepted file’s stacking challenge -/

namespace ProtogaLattice.Exec.IVC.CheckpointLambdaRate
open AdaptiveFoldGame HistoryAdaptiveFork.ChosenFile CheckpointBlockChosen CheckpointBlockVisit CheckpointStageCharge
  CheckpointPermutation CheckpointBlockExposure CheckpointNestedBlock CheckpointBlockWork
  CheckpointEightProgram CheckpointEightRate CheckpointSampledWork Finset Fintype
open OracleComp OracleSpec
open scoped BigOperators
local notation "Q" => Params.v1Modulus
variable (a : Application) (seed : List UInt8)
abbrev Child := World → Option (Eight a seed)
abbrev root (out : Eight a seed) : Row a seed := out.1.1.1

noncomputable def gain (child : Child a seed) (j slack : ℕ) : Meter a seed :=
  fun _ _ _ f _ p => 𝔼 bits, win (CheckpointLambdaTrial.run a seed f child p j slack bits)

noncomputable def work (child : Child a seed) (j slack : ℕ) : Meter a seed :=
  fun _ _ _ f _ p => 1 + 𝔼 bits, ((CheckpointLambdaTrial.calls a seed f child p j slack bits) : ℝ)

theorem read_root (x : Block) (child : Child a seed) (p : World) :
    CheckpointRootedChild.atInput a seed (CheckpointLambdaBlock.rawInput a seed) (root a seed) x child p =
      CheckpointLambdaTrial.readAt a seed x child p := by
  classical
  unfold CheckpointRootedChild.atInput CheckpointLambdaTrial.readAt CheckpointFullTrial.readAt CheckpointLambdaTrial.address
  cases got : child p with
  | none => rfl
  | some out =>
    by_cases key : CheckpointLambdaBlock.rawInput a seed out.1.1.1.1 p = x <;> simp [root,key,Option.filter]

noncomputable def initial (child : Child a seed) : Meter a seed :=
  CheckpointRootedChild.base a seed (CheckpointLambdaBlock.rawInput a seed) (root a seed) child

theorem initial_eq (child : Child a seed) (x l h f r p) :
    initial a seed child x l h f r p = win (CheckpointLambdaTrial.readAt a seed x child p.val) :=
  congrArg win (read_root a seed x child p.val)

theorem kept (child : Child a seed) (j slack : ℕ) (x l h f r p) :
    gain a seed child j slack x l h f r p ≤ initial a seed child x l h f r p := by
  rw [initial_eq]
  apply expect_le univ_nonempty
  intro bits _
  cases got : CheckpointLambdaTrial.run a seed f child p j slack bits with
  | none => change (0 : ℝ) ≤ win _; unfold win; split <;> norm_num
  | some result =>
    obtain ⟨original,q,alt⟩ := result
    obtain ⟨orig,_,key,_⟩ := CheckpointLambdaTrial.run_result a seed f child p j slack bits original alt q got
    have ok := (CheckpointLambdaTrial.accepted a seed x child p.val original).mpr ⟨orig,key⟩
    simp [ok,win]

variable (A : Producer a seed)
theorem source (slack n m k : ℕ) (i : Retry.Tape (Coin slack) n) (o : Retry.Tape (Coin slack) m)
    (t : Retry.Tape (Coin slack) k) (N : ℕ) (bound : (forward (checkedProgram a seed A)).QueryBound N)
    (room : N < Q^5) (p : World) :
    let child := CheckpointEightProgram.run a seed A slack n m k i o t
    win (child p) = measured a seed (CheckpointLambdaBlock.rawInput a seed) A (initial a seed child) p := by
  intro child
  apply CheckpointRootedChild.source a seed A (CheckpointLambdaBlock.absorbedOps a seed)
    (root a seed) child _ (CheckpointLambdaBlock.query a seed) N bound room p
  intro w out hit
  have four := CheckpointLambdaPair.original_child a seed A slack n m k i o t w out hit
  exact four_rooted a seed A slack n m i o w out.1 four

noncomputable def stageLoss (N j slack : ℕ) : ℝ := 1/((j:ℝ)+1) + j*(1/2^slack) + CheckpointLambdaUniform.rootLoss N

theorem after_child (N slack n m k j : ℕ) (i : Retry.Tape (Coin slack) n) (o : Retry.Tape (Coin slack) m)
    (t : Retry.Tape (Coin slack) k)
    (budget : MixedBound (CheckpointPermutation.guard a seed (CheckpointBlockExposure.verified a seed A)) N) (room : N < Q^5) :
    let child := CheckpointEightProgram.run a seed A slack n m k i o t
    (𝔼 p : World, win (child p)) - N*stageLoss N j slack ≤
      𝔼 p, measured a seed (CheckpointLambdaBlock.rawInput a seed) A (gain a seed child j slack) p := by
  intro child
  apply retained a seed (CheckpointLambdaBlock.rawInput a seed) A (initial a seed child) (gain a seed child j slack)
    _ (source a seed A slack n m k i o t N (mixed_bound a seed _ N budget) room)
    (kept a seed child j slack) _ (by unfold stageLoss CheckpointLambdaUniform.rootLoss; positivity) N budget room
  intro x l h f r live len
  simp_rw [initial_eq]
  exact CheckpointLambdaTrial.fixed_rate a seed f child (Classical.choice live) N j slack len
    (room.trans_le (Nat.pow_le_pow_right (by decide : 0 < Q) (by decide : 5 ≤ 16)))

theorem rotate_four {I O T W : Type} [Fintype I] [Fintype O] [Fintype T] [Fintype W]
    (v : I → O → T → W → ℝ) :
    (𝔼 i, 𝔼 o, 𝔼 t, 𝔼 w, v i o t w) = 𝔼 w, 𝔼 i, 𝔼 o, 𝔼 t, v i o t w := by
  calc
    _ = (𝔼 i, 𝔼 w, 𝔼 o, 𝔼 t, v i o t w) := expect_congr rfl (fun i _ => rotate (v i))
    _ = _ := expect_comm univ univ _

noncomputable def totalLoss (N n m k j slack : ℕ) : ℝ :=
  CheckpointEightRate.totalLoss N n m k slack + N*stageLoss N j slack

theorem from_original (N n m k j slack : ℕ)
    (budget : MixedBound (CheckpointPermutation.guard a seed (CheckpointBlockExposure.verified a seed A)) N) (room : N < Q^5) :
    let child := CheckpointEightProgram.run a seed A slack n m k
    (𝔼 p : World, CheckpointBlockYield.accepted a seed A p) - totalLoss N n m k j slack ≤
      𝔼 p, 𝔼 i, 𝔼 o, 𝔼 t, measured a seed (CheckpointLambdaBlock.rawInput a seed) A
        (gain a seed (child i o t) j slack) p := by
  intro child
  have all := expect_le_expect (s := univ) (fun (i : Retry.Tape (Coin slack) n) _ =>
    expect_le_expect (s := univ) (fun (o : Retry.Tape (Coin slack) m) _ =>
      expect_le_expect (s := univ) (fun (t : Retry.Tape (Coin slack) k) _ =>
        after_child a seed A N slack n m k j i o t budget room)))
  simp_rw [expect_sub_distrib,Fintype.expect_const] at all
  rw [rotate_four (fun i o t p => win (child i o t p)),rotate_four (fun i o t p =>
    measured a seed (CheckpointLambdaBlock.rawInput a seed) A (gain a seed (child i o t) j slack) p)] at all
  have lower := (CheckpointEightExtraction.yield_calls a seed A N n m k slack budget room).1
  change (_ : ℝ) - _ ≤ 𝔼 p : World, 𝔼 i, 𝔼 o, 𝔼 t, win (child i o t p) at lower
  unfold totalLoss
  linarith only [lower,all]

theorem original_calls (child : Child a seed) (N j slack : ℕ)
    (budget : MixedBound (CheckpointPermutation.guard a seed (CheckpointBlockExposure.verified a seed A)) N) (room : N < Q^5) :
    (𝔼 p : World, measured a seed (CheckpointLambdaBlock.rawInput a seed) A (work a seed child j slack) p) ≤
      N*(2+workBias j slack) := by
  apply original_mean a seed (CheckpointLambdaBlock.rawInput a seed) A (work a seed child j slack)
    (fun x l h f r p => add_nonneg zero_le_one (expect_nonneg (fun _ _ => Nat.cast_nonneg _)))
    (2+workBias j slack) (by have := workBias_nonneg j slack; linarith) N budget room
  intro x l h f r live _
  unfold work
  rw [expect_add_distrib,Fintype.expect_const]
  linarith only [CheckpointLambdaTrial.fixed_work a seed f child (Classical.choice live) j slack]

end ProtogaLattice.Exec.IVC.CheckpointLambdaRate
