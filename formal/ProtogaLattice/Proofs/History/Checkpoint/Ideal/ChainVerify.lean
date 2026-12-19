import ProtogaLattice.Proofs.History.Checkpoint.Ideal.ChainWalk
import ProtogaLattice.Proofs.History.Checkpoint.Ideal.WitnessMass
import ProtogaLattice.Proofs.History.Checkpoint.Recovery.Clear.History

/-! # Verification and replay of the pending file at its own fold count -/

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
open HistoryCheckpointBytes Delivery

variable (key : KeyInput) (c : Limits) (stage : Stage key) (i : Fin 64) (p : World) (u : Word c.cap)
local notation "a" => key.app
local notation "seed" => List.ofFn key.seed
local notation "A" => atFold key stage i
local notation "r" => stateAt key stage p
local notation "row" => result A (environment a seed p)
local notation "output" => RoK.OracleComp.run (call key c stage i u (saved key stage p)) p

def Mismatch :=
  ∃ f, (StageProjection.split r.2).2 = some f ∧ f.folds = i.val ∧
    f.Accepted key.lane.scheme (key.app.relation seed) ∧ row ≠ some (f,f.witness)

def Overrun :=
  (row).isSome = true ∧ c.queries < ((extra key c stage i u (saved key stage p)).trace p).length

def Collision := Collides (row) (reportBytes (output))

theorem row_checked (f : File a seed) (hit : (StageProjection.split r.2).2 = some f)
    (eq : f.folds = i.val)
    (ok : checkedUnder a seed (LaneReplyFork.withOracle key.lane.xof (leafOracle a seed p)) f f.witness) :
    row = some (f,f.witness) := by
  rw [original_result]
  refine (verified_row a seed p A _).mpr ⟨?_,ok⟩
  have file := CheckpointPhysicalPacket.submitted (r) (CheckpointReachedPair.packet key stage) p
    (emits key stage p)
  change evalWithAnswerFn (CheckpointPermutation.answers p) (simulateQ (lower a seed) (submit key stage)) =
    (StageProjection.split r.2).2.map _ at file
  rw [atFold,projection,pending,simulateQ_map,evalWithAnswerFn_map,simulateQ_map,evalWithAnswerFn_map,file]
  simp [chooseRow,hit,eq]
  rfl

theorem pinned_check : ¬Mismatch key stage i CheckpointDeployedWorld.world := by
  rintro ⟨f,hit,eq,ok,missing⟩
  exact missing (row_checked key stage i _ f hit eq (CheckpointDeployedWorld.checked a seed f ok))

attribute [local irreducible] result singleTape publicPlan

theorem call_opens (f : File a seed) (yes : row = some (f,f.witness))
    (within : ¬Overrun key c stage i p u) (same : ¬Collision key c stage i p u)
    (found : ¬Dropped key c.slack c.inner c.outer c.guarded c.draws c.cap A p u) :
    ∃ o, output = some (.inl o) ∧ f.Extracted (key.app.relation seed) o := by
  have accepted : (row).isSome = true := by rw [yes]; rfl
  have fits := le_of_not_gt (fun h => within ⟨accepted,h⟩)
  have got := call_value key c stage i u p fits
  change output = delivered a seed A c.slack c.inner c.outer c.guarded c.draws c.cap p u at got
  obtain ⟨e,out⟩ := Option.ne_none_iff_exists.mp (show output ≠ none from
    fun h => found ⟨accepted,got.symm.trans h⟩)
  symm at out
  obtain ⟨v,eq,valid⟩ := delivered_valid a seed A c.slack c.inner c.outer c.guarded c.draws c.cap p u e
    (got.symm.trans out)
  cases Option.some.inj (eq.symm.trans yes)
  cases e with
  | inl o =>
    refine ⟨o,out,?_⟩
    have h := opening_valid f o valid
    cases o <;> exact h
  | inr files =>
    obtain ⟨x,y⟩ := files
    apply False.elim
    apply same
    unfold Collision
    rw [out]
    exact ⟨_,yes,digest_at a seed x y f valid⟩

end ProtogaLattice.Exec.IVC.InteractiveGame.Checkpoint.Ideal.Byte.Lazy.Recursive
