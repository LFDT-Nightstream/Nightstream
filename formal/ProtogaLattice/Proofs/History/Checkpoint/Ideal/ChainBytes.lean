import ProtogaLattice.Proofs.History.Checkpoint.Ideal.ChainTerminal
import ProtogaLattice.Proofs.History.Checkpoint.Recovery.Clear.FileProducer

/-! # History witnesses and failure events for the original kind-14 file and endpoints -/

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
open CheckpointClearFileProducer (Arguments producer claim accepted)
open CheckpointClearHistory (start)

abbrev Submit := OracleComp Mixed Arguments
variable (key : KeyInput) (c : Limits) (B : Submit) (t : Tapes c.cap) (p : World)
local notation "seed" => List.ofFn key.seed
local notation "P" => producer key B

noncomputable def input :=
  evalWithAnswerFn (mixedAnswers (leafOracle key.app seed p) p) B

local notation "args" => input key B p
noncomputable def root := start key (P)
local notation "first" => root key B

def Accepted := Kind14Verifier.verifyV1 key (args).steps (args).start (args).finish (args).file = some ()

noncomputable def lastState := (stateAt key (walk key c (first) t 64) p).2.2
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

theorem input_claim : CheckpointClearHistory.original key (P) p = claim key (args) :=
  evalWithAnswerFn_map ..

theorem root_budget (S : ℕ) (bound : MixedBound B S) : MixedBound (first) S :=
  CheckpointClearHistory.start_budget key _ S (CheckpointClearFileProducer.budget key B S bound)

attribute [local irreducible] walk

theorem file_outcome (ok : Accepted key B p) (checked : ¬Disagree key c (first) t p)
    (within : ¬Timeout key c (first) t p) (same : ¬DigestHit key c (first) t p)
    (found : ¬Lost key c (first) t p) :
    Returns key c B t p ∨ StateHit key c B t p ∨ Broken key c B t p := by
  have original := input_claim key B p
  have acceptedFile := accepted key (args) ok
  rw [← original] at acceptedFile
  obtain ⟨e,done,_,valid⟩ := terminal key c t p (P) acceptedFile checked within same found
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
    Disagree key c (first) t p ∨ Timeout key c (first) t p ∨ Reports key c B t p ∨ Lost key c (first) t p := by
  by_cases check : Disagree key c (first) t p
  · exact .inl check
  by_cases time : Timeout key c (first) t p
  · exact .inr (.inl time)
  by_cases digest : DigestHit key c (first) t p
  · exact .inr (.inr (.inl (.inl digest)))
  by_cases lost : Lost key c (first) t p
  · exact .inr (.inr (.inr lost))
  exact .inr (.inr (.inl (.inr ((file_outcome key c B t p fail.1 check time digest lost).resolve_left fail.2))))

end ProtogaLattice.Exec.IVC.InteractiveGame.Checkpoint.Ideal.Byte.Lazy.Recursive
