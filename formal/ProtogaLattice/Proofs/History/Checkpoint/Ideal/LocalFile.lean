import ProtogaLattice.Proofs.History.Checkpoint.Ideal.LocalTerminal

/-! # Witness recovery on the submitted kind-14 bytes -/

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
open CheckpointClearFileProducer (Arguments producer claim accepted)

variable (key : KeyInput) (c : Profile) (B : Submit) (t : Tapes c.width) (p : World)
local notation "seed" => List.ofFn key.seed
local notation "P" => producer key B

local notation "args" => input key B p
local notation "first" => root key B

noncomputable def lastState := (stateAt key (drive key c (first) t 64) p).2.2
local notation "last" => lastState key c B t p

def Returns :=
  ∃ ws z, last = .done (.history ws) ∧ List.ofFn z = (args).start ∧
    ws.length = (args).steps.toNat ∧ key.lane.scheme.ValidRun z ws ∧
    List.ofFn (ws.foldl key.lane.scheme.step z) = (args).finish

def StateHit :=
  ∃ x y, last = .done (.collision x y) ∧ x ≠ y ∧ key.lane.scheme.hash x = key.lane.scheme.hash y

def Broken :=
  ∃ b, last = .done (.broken b) ∧ (key.app.relation seed).breaks b

def Reports := DigestHit key c (first) t p ∨ StateHit key c B t p ∨ Broken key c B t p
def Failed := Accepted key B p ∧ ¬Returns key c B t p

attribute [local irreducible] drive

theorem file_outcome (ok : Accepted key B p) (checked : ¬Disagree key c (first) t p)
    (same : ¬DigestHit key c (first) t p)
    (found : ¬Lost key c (first) t p) :
    Returns key c B t p ∨ StateHit key c B t p ∨ Broken key c B t p := by
  have original := input_claim key B p
  have acceptedFile := accepted key (args) ok
  rw [← original] at acceptedFile
  obtain ⟨e,done,_,valid⟩ := terminal key c t p (P) acceptedFile checked same found
  change e.Valid key.lane.scheme (key.app.relation seed) (CheckpointClearHistory.original key (P) p) at valid
  rw [original] at valid
  cases e with
  | history ws =>
    obtain ⟨length,startEq,finishEq⟩ := CheckpointClearFileProducer.endpoints key (args) ok
    obtain ⟨len,run,finish⟩ := valid
    exact .inl ⟨ws,_,done,startEq,len.trans length,run,(congrArg List.ofFn finish).trans finishEq⟩
  | collision x y => exact .inr (.inl ⟨x,y,done,valid⟩)
  | broken b => exact .inr (.inr ⟨b,done,valid⟩)

theorem file_failure (fail : Failed key c B t p) :
    Disagree key c (first) t p ∨ Reports key c B t p ∨ Lost key c (first) t p := by
  by_cases check : Disagree key c (first) t p
  · exact .inl check
  by_cases digest : DigestHit key c (first) t p
  · exact .inr (.inl (.inl digest))
  by_cases lost : Lost key c (first) t p
  · exact .inr (.inr lost)
  exact .inr (.inl (.inr ((file_outcome key c B t p fail.1 check digest lost).resolve_left fail.2)))

end ProtogaLattice.Exec.IVC.InteractiveGame.Checkpoint.Ideal.Byte.Lazy.Recursive.Private
