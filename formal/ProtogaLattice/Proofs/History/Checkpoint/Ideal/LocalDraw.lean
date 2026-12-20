import ProtogaLattice.Proofs.History.Checkpoint.Ideal.LocalReplay
import ProtogaLattice.Proofs.History.Checkpoint.Ideal.Posterior

/-! # Charging aborts and misses conditional on the original verification log -/

namespace ProtogaLattice.Exec.IVC.InteractiveGame.Checkpoint.Ideal.Byte.Lazy.Recursive.Private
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
open CheckpointFullOutput
open CheckpointPairFuel (limit)
open CheckpointBlockChosen (record_calls)

noncomputable def samplingCost (c : Profile) :=
  packetLoss budget c.retries 6 * c.fuel

variable (c : Profile) (key : KeyInput) (stage : Stage key) (i : Fin 64)
local notation "a" => key.app
local notation "seed" => List.ofFn key.seed
local notation "A" => atFold key stage i
local notation "obs" => observation key stage i
local notation "h" => fun p : World => RoK.OracleComp.trace (obs) p
local notation "P" => evidencePlan a seed A 16 c.retries c.retries budget 4

def missing (p : World) (e : Option (ReturnProof a seed)) :=
  (result A (environment a seed p)).isSome = true ∧ e = none

def Miss (p : World) (w : Word c.width) :=
  missing key stage i p (emitted c key stage i p w)

variable (bound : MixedBound stage 978961) (p : World) (u : Word c.bits)
local notation "event" => missing key stage i
local notation "pay" => fun y : Option (ReturnProof a seed) × Hist Block => indicator (event p (Prod.fst y))
local notation "loss" => fun q => indicator (Dropped key 16 c.retries c.retries budget 4 c.bits A q u)

attribute [local irreducible] result evidencePlan singleTape

theorem completion_loss (q : CheckpointFullOutput.Completion ((h) p)) :
    (pay) (Lazy.record (P u) q.val) = (loss) q.val := by
  simp only [missing,Lazy.record,evidence_value,Dropped,observed_result key stage i p q.val q.property]

theorem aborted (b : Packets c) :
    indicator (event p (replay c key stage i ((h) p) u b)) ≤
      withAbort (pay) (Lazy.run blockCodec 6 (P u) ((h) p) c.fuel b) := by
  unfold replay
  cases Lazy.run blockCodec 6 (P u) ((h) p) c.fuel b with
  | none => change indicator _ ≤ 1; unfold indicator; split <;> norm_num
  | some y => exact le_rfl

include bound

theorem conditional :
    (𝔼 b, indicator (event p (replay c key stage i ((h) p) u b))) ≤
      (𝔼 q : CheckpointFullOutput.Completion ((h) p), (loss) q.val) + samplingCost c := by
  have lim (q : CheckpointFullOutput.Completion ((h) p)) := evidence_length c key stage i q.val u bound
  have pos (y : Option (ReturnProof a seed) × Hist Block) : 0 ≤ (pay) y := by
    simp only [indicator]
    split <;> norm_num
  refine le_trans (expect_le_expect fun b _ => aborted c key stage i p u b) ?_
  refine (test_bound blockCodec block_fits 6 (P u) (compatible key stage i p) c.fuel
    (budget+c.fuel) (Nat.add_le_add_right (observed_length key stage i p bound) _) lim (pay) pos).trans ?_
  let : Nonempty (CheckpointFullOutput.Completion ((h) p)) := ⟨compatible key stage i p⟩
  rw [← Fintype.expect_const (ι := CheckpointFullOutput.Completion ((h) p)) (samplingCost c),← expect_add_distrib]
  apply expect_le_expect
  intro q _
  exact add_le_add (completion_loss c key stage i p u q).le
    (mul_le_mul_of_nonneg_left (Nat.cast_le.mpr (lim q)) (by positivity))

theorem resampled :
    (𝔼 p, 𝔼 b, indicator (event p (replay c key stage i ((h) p) u b))) ≤
      (𝔼 q : World, (loss) q) + samplingCost c := by
  refine (expect_le_expect fun p _ => conditional c key stage i bound p u).trans ?_
  rw [expect_add_distrib,Fintype.expect_const,posterior_mean (obs) (loss)]

end ProtogaLattice.Exec.IVC.InteractiveGame.Checkpoint.Ideal.Byte.Lazy.Recursive.Private
