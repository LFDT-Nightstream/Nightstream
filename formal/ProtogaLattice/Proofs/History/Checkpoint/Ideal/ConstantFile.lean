import ProtogaLattice.Proofs.History.Checkpoint.Ideal.ConstantReplay

/-! # A producer with constant output leaves the entire private walk at its initial state -/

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

variable (key : KeyInput) (c : Profile) (stage : Stage key) (i : Fin 64)
local notation "seed" => List.ofFn key.seed
local notation "row" => atFold key stage i
local notation "fixed" => CheckpointDeployedWorld.world
attribute [local irreducible] emitted result

def Stationary := ∀ p : World, (stateAt key stage p).2 = (stateAt key stage fixed).2

theorem stationary_empty (same : Stationary key stage) (p : World) (w : Word c.width) :
    emitted c key stage i p w = none := by
  by_contra nonempty
  obtain ⟨e,out⟩ := Option.ne_none_iff_exists.mp nonempty
  obtain ⟨r,hit,_⟩ := emitted_valid c key stage i p w e out.symm
  rw [original_result] at hit
  have ok := ((verified_row key.app seed p (row) r).mp hit).1
  have constant : CheckpointFixedRow.Returns key.app seed (row) r := by
    intro q
    rw [candidate_value,CheckpointReplayCache.initial_value,same q]
    rw [candidate_value,CheckpointReplayCache.initial_value,same p] at ok
    exact ok
  exact nonempty (fixed_emitted c key stage i r constant p w)

theorem update_none (r : CheckpointReachedPair.State key) : update key i r none = r := by
  unfold update
  split <;> rfl

theorem stationary_step (same : Stationary key stage) (p : World) (w : Word c.width) :
    stateAt key (nextStage key c stage i w) p = stateAt key stage p := by
  refine (next_value key c stage i w p).trans (congrArg (Sigma.mk key) ?_)
  rw [stationary_empty key c stage i same p w]
  exact update_none key i (stateAt key stage p).2

variable (B : Submit) (t : Tapes c.width)
local notation "first" => root key B
local notation "run" => drive key c (first) t

def ConstantInput := ∀ p : World, input key B p = input key B fixed

theorem stationary_root (same : ConstantInput key B) : Stationary key (first) := by
  intro p
  have h : stateAt key (first) p = stateAt key (first) fixed := by
    rw [root,CheckpointClearHistory.start_value,CheckpointClearHistory.start_value,
      input_claim,input_claim,same p]
  exact eq_of_heq (Sigma.mk.inj h).2

theorem stationary_drive (same : ConstantInput key B) (d : ℕ) :
    ∀ p, stateAt key (run d) p = stateAt key (first) p := by
  induction d with
  | zero => exact fun _ => rfl
  | succ d ih =>
    have invariant : Stationary key (run d) := fun p =>
      (eq_of_heq (Sigma.mk.inj (ih p)).2).trans
        ((stationary_root key B same p).trans (eq_of_heq (Sigma.mk.inj (ih fixed)).2).symm)
    intro p
    rw [drive]
    exact (stationary_step key c (run d) (index d) invariant p (t (index d))).trans (ih p)

theorem stationary_stages (same : ConstantInput key B) (j : Fin 64) :
    Stationary key (stages key c (first) t j) := by
  have eq := stationary_drive key c B t same (63-j.val)
  exact fun p => (eq_of_heq (Sigma.mk.inj (eq p)).2).trans
    ((stationary_root key B same p).trans (eq_of_heq (Sigma.mk.inj (eq fixed)).2).symm)

end ProtogaLattice.Exec.IVC.InteractiveGame.Checkpoint.Ideal.Byte.Lazy.Recursive.Private
