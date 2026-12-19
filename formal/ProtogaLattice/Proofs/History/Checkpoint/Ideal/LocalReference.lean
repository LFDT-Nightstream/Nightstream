import ProtogaLattice.Proofs.History.Checkpoint.Ideal.LocalAccount
import ProtogaLattice.Proofs.IVC.Verifier.ClearFile.FirstFile

/-! # A one-step submission reaches a verified row on the pinned walk -/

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
open Kind14Verifier
set_option maxRecDepth 4096

variable (seed : Fin 32 → UInt8) (z : Fin 4 → Fin Q)
local notation "sub" => firstSubmission seed z

def exampleKey : KeyInput := ⟨seed,reference⟩

def exampleFile : Submit := pure ⟨(sub).steps,(sub).start,(sub).finish,(sub).file⟩

theorem example_bound : MixedBound (exampleFile seed z) 0 :=
  OracleComp.isQueryBound_pure ..

theorem example_accept (p : World) : Accepted (exampleKey seed) (exampleFile seed z) p :=
  (first_reference seed z).2.2

variable (key : KeyInput) (B : Submit) (p : World)
local notation "first" => root key B
local notation "r" => stateAt key (first) p
local notation "args" => input key B p

theorem start_active (x : Claim key.lane.types key.lane.types.RunningWitness)
    (yes : clearAccepts key.app (List.ofFn key.seed) x) (size : x.steps = 1) :
    active key 0 (x,Pending.start key.lane.scheme (fun _ _ w => w) x) = true := by
  have check := (key.lane.verifyAccepts x.steps x.z0 x.zn x.proof).mp yes
  unfold Pending.start
  unfold Scheme.Accepts at check
  cases hx : x.proof with
  | none =>
    rw [hx] at check
    exact absurd (check.1.symm.trans size) (by decide)
  | some v =>
    rw [hx] at check
    obtain ⟨_,_,U,verified,_⟩ := check
    change key.lane.scheme.verify _ (x.steps - 1) v.running v.fresh v.proof = some U at verified
    simp only [verified]
    change (x.steps - 1 == (0:ℕ)) = true
    rw [size]
    rfl

attribute [local irreducible] input CheckpointClearFileProducer.claim

theorem one_active (ok : Accepted key B p) (one : (args).steps.toNat = 1) :
    active key 0 (r).2 = true := by
  have yes := CheckpointClearFileProducer.accepted key (args) ok
  have size := (CheckpointClearFileProducer.endpoints key (args) ok).1.trans one
  have h := CheckpointClearHistory.start_value key (CheckpointClearFileProducer.producer key B) p
  rw [input_claim] at h
  have eq := eq_of_heq (Sigma.mk.inj h).2
  exact (congrArg (active key 0) eq).trans
    (start_active key (CheckpointClearFileProducer.claim key (args)) yes size)

theorem zero_only (s : CheckpointReachedPair.State key) (zero : active key 0 s = true)
    (i : Fin 64) (pos : 0 < i.val) : active key i s ≠ true := by
  unfold active at *
  cases splitEq : (StageProjection.split s).2 with
  | none => simp_all
  | some f =>
    intro bad
    have h : f.folds = i.val := eq_of_beq bad
    rw [splitEq] at zero
    have g : f.folds = 0 := eq_of_beq zero
    omega

variable (c : Profile) (t : Tapes c.width)
local notation "run" => drive key c (first) t

theorem unchanged (s : CheckpointReachedPair.State key) (i : Fin 64) (pos : 0 < i.val)
    (zero : active key 0 s = true) (e : Option (ReturnProof key.app (List.ofFn key.seed))) :
    update key i s e = s := by
  unfold update
  exact ite_eq_right (zero_only key s zero i pos)

theorem skip (st : Stage key) (i : Fin 64) (pos : 0 < i.val)
    (zero : active key 0 (stateAt key st p).2 = true) :
    stateAt key (nextStage key c st i (t i)) p = stateAt key st p := by
  exact (next_value key c st i (t i) p).trans (congrArg (Sigma.mk key)
    (unchanged key (stateAt key st p).2 i pos zero (emitted c key st i p (t i))))

theorem wait_zero (zero : active key 0 (r).2 = true) (d : ℕ) (early : d ≤ 63) :
    stateAt key (run d) p = r := by
  induction d with
  | zero => rfl
  | succ d ih =>
    have prev := ih (Nat.le_of_succ_le early)
    have same := eq_of_heq (Sigma.mk.inj prev).2
    have live := (congrArg (active key 0) same).trans zero
    rw [drive]
    exact (skip key p c t (run d) (index d) (Nat.sub_pos_of_lt early) live).trans prev

local notation "fixed" => CheckpointDeployedWorld.world
local notation "stage" => stages key c (first) t 0

attribute [local irreducible] drive result

theorem one_checked (ok : Accepted key B fixed) (one : (input key B fixed).steps.toNat = 1) :
    (result (atFold key (stage) 0) (environment key.app (List.ofFn key.seed) fixed)).isSome = true := by
  have zero := one_active key B fixed ok one
  have init := HistoryChainSoundness.initial ⟨key,CheckpointClearFileProducer.claim key (input key B fixed)⟩
    (show (CheckpointClearFileProducer.claim key (input key B fixed)).steps ≤ 1 from
      ((CheckpointClearFileProducer.endpoints key (input key B fixed) ok).1.trans one).le)
    (CheckpointClearFileProducer.accepted key (input key B fixed) ok)
  rw [← input_claim,← CheckpointClearHistory.start_value] at init
  obtain ⟨f,hit,eq,valid⟩ := active_file key 0 (stateAt key (first) fixed).2 init zero
  have h : (stateAt key (stage) fixed).2 = (stateAt key (first) fixed).2 :=
    eq_of_heq (Sigma.mk.inj (wait_zero key B fixed c t zero 63 le_rfl)).2
  rw [← h] at hit
  rw [row_checked key (stage) 0 fixed f hit eq (CheckpointDeployedWorld.checked _ _ f valid)]
  rfl

end ProtogaLattice.Exec.IVC.InteractiveGame.Checkpoint.Ideal.Byte.Lazy.Recursive.Private
