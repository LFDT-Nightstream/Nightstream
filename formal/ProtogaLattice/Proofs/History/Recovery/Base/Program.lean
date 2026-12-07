import ProtogaLattice.Proofs.History.Recovery.Base.Completion

/-! # Primitive calls for completing the earliest step on a reached replay tape -/

namespace ProtogaLattice.Exec.IVC.CheckpointBaseProgram
open AdaptiveFoldGame CheckpointReachedPair CheckpointHistoryReplay CheckpointBlockWork CheckpointPermutation
  CheckpointVerifierBudget CheckpointBlockChosen CheckpointBlockLeaf InitialHistoryRecord LaneCost
  Protocols.IVC OracleComp OracleSpec Finset
open scoped BigOperators
attribute [local instance] Circuit.fact_nonSquare_v1

variable (setup : KeyInput)
local notation "seed" => List.ofFn setup.seed
local notation "pinned" => CheckpointDeployedWorld.world
local notation "T" => LaneIVC.types setup.lane

noncomputable def draw (f : FoldClaim T) : OracleComp Mixed (List UInt8) :=
  liftM (Mixed.query (.inl (HistoryAdaptiveFork.checkpoint setup.app seed {f with folds := 0},40)))

theorem draw_budget (f : FoldClaim T) : MixedBound (draw setup f) (rowCost setup.app seed) :=
  (isQueryBound_query_iff ..).mpr ((callBound_words _ _).trans (checkpoint_words setup.app seed _))

def decode (z0 zi : setup.lane.types.State) (ws : List setup.lane.types.Witness) (f : FoldClaim T)
    (bs : List UInt8) :=
  let w := CheckpointBaseOpening.fromChallenge (sampleChallenge Params.v1Modulus 64 bs) f.witness
  (CheckpointBaseCircuit.readAssignment setup.app seed z0 zi f.running f.fresh.2 w).map (CheckpointBaseSuffix.append ws)

noncomputable def probe : Pending T → OracleComp Mixed (Option (Extraction T))
  | .fold 1 z0 zi ws f => decode setup z0 zi ws f <$> draw setup f
  | .fold _ _ _ _ _ => pure none
  | .done e => pure (some e)

theorem probe_budget (p : Pending T) : MixedBound (probe setup p) (rowCost setup.app seed) := by
  cases p with
  | done => exact isQueryBound_pure ..
  | fold i _ _ _ _ =>
    cases i with
    | zero => exact isQueryBound_pure ..
    | succ i => cases i with
      | zero => exact (mapBudget ..).2 (draw_budget setup _)
      | succ => exact isQueryBound_pure ..

local notation "H" => leafOracle setup.app seed pinned
local notation "M" => mixedAnswers H pinned

noncomputable def bytes (f : FoldClaim T) :=
  setup.lane.xof.toFS.oracle (HistoryAdaptiveFork.checkpoint setup.app seed {f with folds := 0}) 40

theorem draw_value (f : FoldClaim T) : evalWithAnswerFn M (draw setup f) = bytes setup f := by
  let tr := HistoryAdaptiveFork.checkpoint setup.app seed {f with folds := 0}
  have applyOracle := congrFun (congrFun (CheckpointDeployedWorld.oracle setup.app seed) tr) 40
  have read := CheckpointBaseReader.mixed_read H pinned tr 40
  exact (evalWithAnswerFn_liftM_query ..).trans (read.trans applyOracle)

theorem digit (f : FoldClaim T) : sampleChallenge Params.v1Modulus 64 (bytes setup f) =
    CheckpointBaseOpening.challenge setup.lane {f with folds := 0} := rfl

theorem recovered (f : FoldClaim T) :
    CheckpointBaseOpening.fromChallenge (sampleChallenge Params.v1Modulus 64 (bytes setup f)) f.witness =
      CheckpointBaseOpening.fromProof setup.app seed ⟨f.running,f.fresh,f.proof,f.witness⟩ := by
  have same := CheckpointBaseOpening.fromProof_eq setup.app seed {f with folds := 0} rfl
  exact (congrArg (fun ch => CheckpointBaseOpening.fromChallenge ch f.witness) (digit setup f)).trans same.symm

attribute [local irreducible] CheckpointBaseCircuit.readAssignment
theorem read_present (z0 zi : setup.lane.types.State) (p : FinalProof T setup.lane.types.RunningWitness) :
    CheckpointBaseCircuit.read setup.app seed ⟨1,z0,zi,some p⟩ =
      CheckpointBaseCircuit.readAssignment setup.app seed z0 zi p.running p.fresh.2
        (CheckpointBaseOpening.fromProof setup.app seed p) := by
  unfold CheckpointBaseCircuit.read
  rw [ite_eq_left (show (1:ℕ) = 1 from rfl)]
  exact Option.bind_some p _

attribute [local irreducible] CheckpointBaseOpening.fromChallenge
theorem decoded (z0 zi : setup.lane.types.State) (ws : List setup.lane.types.Witness) (f : FoldClaim T) :
    decode setup z0 zi ws f (bytes setup f) = CheckpointBaseSuffix.finish setup.app seed z0 zi ws f := by
  let p : FinalProof T setup.lane.types.RunningWitness := ⟨f.running,f.fresh,f.proof,f.witness⟩
  have assignment := congrArg (CheckpointBaseCircuit.readAssignment setup.app seed z0 zi f.running f.fresh.2) (recovered setup f)
  have eqn := assignment.trans (read_present setup z0 zi p).symm
  exact congrArg (Option.map (@CheckpointBaseSuffix.append setup.lane.types ws)) eqn

attribute [local irreducible] decode CheckpointBaseSuffix.finish
theorem value (p : Pending T) :
    evalWithAnswerFn M (probe setup p) = CheckpointBaseCompletion.complete setup p := by
  cases p with
  | done => rfl
  | fold i z0 zi ws f =>
    cases i with
    | zero => rfl
    | succ i => cases i with
      | succ => rfl
      | zero =>
        change evalWithAnswerFn M (decode setup z0 zi ws f <$> draw setup f) = CheckpointBaseSuffix.finish setup.app seed z0 zi ws f
        rw [evalWithAnswerFn_map,draw_value]
        exact decoded setup z0 zi ws f

noncomputable def run (stage : Stage setup) : OracleComp Mixed (Option (Extraction T)) :=
  stage >>= fun r => probe setup r.2

theorem run_value (stage : Stage setup) :
    evalWithAnswerFn (answers pinned) (simulateQ (lower setup.app seed) (run setup stage)) =
      CheckpointBaseCompletion.complete setup (stateAt setup stage pinned).2.2 := by
  rw [(mixed setup.app seed pinned _).1,run,evalWithAnswerFn_bind]
  refine (value setup (evalWithAnswerFn M stage).2).trans ?_
  change _ = CheckpointBaseCompletion.complete setup (evalWithAnswerFn (answers pinned) (simulateQ _ stage)).2
  rw [(mixed setup.app seed pinned stage).1]
  rfl

theorem calls (schedule : ℕ → Limits) (cap : ℕ → ℕ) (d : ℕ) (stage : Stage setup) (S : ℕ)
    (tape : Tapes schedule d) (bound : MixedBound stage S) :
    MixedBound (run setup (CheckpointCappedHistory.finish setup schedule cap d stage tape))
      ((S+∑ j ∈ range d, cap j)+rowCost setup.app seed) :=
  appendBudget (CheckpointCappedHistory.total_calls setup schedule cap d stage S tape bound)
    (fun r => probe_budget setup r.2)

end ProtogaLattice.Exec.IVC.CheckpointBaseProgram
