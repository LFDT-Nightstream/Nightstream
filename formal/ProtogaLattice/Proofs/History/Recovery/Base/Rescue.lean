import ProtogaLattice.Proofs.History.Recovery.Base.Driver

/-! # A capped opening when the reached base assignment fails the circuit -/

namespace ProtogaLattice.Exec.IVC.CheckpointBaseRescue
open AdaptiveFoldGame CheckpointBlockWork CheckpointPermutation CheckpointHistoryReplay CheckpointReachedPair
  CheckpointVerifierBudget CheckpointReachedPath InitialHistoryRecord AdaptiveChildStage HistoryChainSoundness
  Protocols.IVC LaneCost OracleSpec OracleComp
attribute [local instance] Circuit.fact_nonSquare_v1
variable (setup : KeyInput) (stage : Stage setup) (c : Limits) (L : ℕ) (b : c.Tape)
local notation "pinned" => CheckpointDeployedWorld.world
local notation "seed" => List.ofFn setup.seed
local notation "M" => mixedAnswers (CheckpointBlockLeaf.leafOracle setup.app seed pinned) pinned

def terminal {T : Types} : Pending T → Option (Extraction T)
  | .done e => some e
  | .fold .. => none

noncomputable def retry (r : State setup) :=
  (fun out => terminal (advanceWith setup r out).2) <$> embed (CheckpointPairFuel.cutoff L
    (CheckpointPairOpening.program setup.app seed (submit setup stage) c.slack c.inner b))

noncomputable def finish (r : State setup) := do
  let direct ← CheckpointBaseProgram.probe setup r.2
  match direct with
  | some e => pure (some e)
  | none => retry setup stage c L b r

noncomputable def run := stage >>= finish setup stage c L b

theorem calls (S : ℕ) (h : MixedBound stage S) :
    MixedBound (run setup stage c L b) (S + (rowCost setup.app seed + L)) := by
  apply appendBudget h
  intro r
  apply appendBudget (CheckpointBaseProgram.probe_budget setup r.2)
  intro o
  cases o with
  | some => exact isQueryBound_pure ..
  | none => exact (mapBudget ..).2 (CheckpointPairFuel.embed_bound (CheckpointPairFuel.cutoff_bound ..))

theorem value :
    let r := stateAt setup stage pinned
    let next := stateAt setup (CheckpointCappedStage.next setup c stage L b) pinned
    evalWithAnswerFn (answers pinned) (simulateQ (lower setup.app seed) (run setup stage c L b)) =
      (CheckpointBaseCompletion.complete setup r.2.2).orElse (fun _ => terminal next.2.2) := by
  intro r next
  rw [(mixed setup.app seed pinned _).1,run,evalWithAnswerFn_bind]
  have state : evalWithAnswerFn M stage = r.2 := ((mixed setup.app seed pinned stage).1).symm
  change evalWithAnswerFn M (finish setup stage c L b (evalWithAnswerFn M stage)) = _
  rw [state]
  unfold finish
  rw [evalWithAnswerFn_bind]
  have checked := CheckpointBaseProgram.value setup (evalWithAnswerFn M stage).2
  rw [state] at checked
  rw [checked]
  cases h : CheckpointBaseCompletion.complete setup r.2.2 with
  | some => rfl
  | none =>
    change evalWithAnswerFn M (retry setup stage c L b r.2) = terminal next.2.2
    unfold retry
    rw [evalWithAnswerFn_map,embed_run]
    have eqn := CheckpointCappedStage.next_value setup c stage L b pinned
    change next = advance (r,CheckpointCappedStage.answer setup c stage L b pinned) at eqn
    have rows := eq_of_heq (Sigma.mk.inj eqn).2
    exact (congrArg (fun x : State setup => terminal x.2) rows).symm

theorem valid (inv : Invariant 1 (stateAt setup stage pinned))
    (range : (stateAt setup stage pinned).2.1.steps < Params.v1Modulus)
    (available : CheckpointBaseCompletion.complete setup (stateAt setup stage pinned).2.2 ≠ none ∨
      ¬CheckpointCappedStage.Miss setup c stage L b pinned) :
    ∃ e, evalWithAnswerFn (answers pinned) (simulateQ (lower setup.app seed) (run setup stage c L b)) = some e ∧
      e.Valid setup.lane.scheme (setup.app.relation seed) (stateAt setup stage pinned).2.1 ∧ counterSafe (.done e) := by
  rw [value]
  cases h : CheckpointBaseCompletion.complete setup (stateAt setup stage pinned).2.2 with
  | some e => exact ⟨e,rfl,CheckpointBaseCompletion.complete_valid setup _ inv range _ h⟩
  | none =>
    have noMiss := available.resolve_left (fun ne => ne h)
    have opens := CheckpointCappedStage.step_opens setup c stage L b pinned 1 inv
      (by rintro ⟨f,_,ok,failed⟩; exact failed (CheckpointDeployedWorld.checked _ _ f ok)) noMiss
    have hi := HistoryChainSoundness.next inv opens
    rw [←CheckpointCappedStage.next_value] at hi
    obtain ⟨reach,good⟩ := hi
    let n := stateAt setup (CheckpointCappedStage.next setup c stage L b) pinned
    have origin : n.2.1 = (stateAt setup stage pinned).2.1 := by
      have same := CheckpointCappedStage.next_value setup c stage L b pinned
      have pair := eq_of_heq (Sigma.mk.inj same).2
      have first := congrArg (fun x : State setup => x.1) pair
      exact first
    cases hn : n.2.2 with
    | done e =>
      change Reached setup.app seed n.2.1 n.2.2 at reach
      change n.2.2.Good _ _ 0 n.2.1 at good
      rw [hn] at reach good
      exact ⟨e,rfl,origin ▸ good,reachedCounterSafe setup.app seed _ (origin.symm ▸ range) reach⟩
    | fold i z0 zi ws f =>
      change n.2.2.Good _ _ 0 n.2.1 at good
      rw [hn] at good
      exact False.elim (Nat.not_succ_le_zero 0 (good.1.trans good.2.1))

def Valid (bits : c.Tape) : Prop :=
  ∃ e, evalWithAnswerFn (answers pinned) (simulateQ (lower setup.app seed) (run setup stage c L bits)) = some e ∧
    e.Valid setup.lane.scheme (setup.app.relation seed) (stateAt setup stage pinned).2.1 ∧ counterSafe (.done e)

open scoped BigOperators Classical in
theorem loss (inv : Invariant 1 (stateAt setup stage pinned))
    (range : (stateAt setup stage pinned).2.1.steps < Params.v1Modulus) :
    (𝔼 bits : c.Tape, if Valid setup stage c L bits then (0:ℝ) else 1) ≤
      if CheckpointBaseCompletion.complete setup (stateAt setup stage pinned).2.2 = none then
        CheckpointDeployedMass.stageMass setup c stage L else 0 := by
  classical
  by_cases fails : CheckpointBaseCompletion.complete setup (stateAt setup stage pinned).2.2 = none
  · rw [ite_eq_left fails,←CheckpointDeployedMass.stage_exact]
    apply Finset.expect_le_expect
    intro bits _
    by_cases missed : CheckpointCappedStage.Miss setup c stage L bits pinned
    · rw [ite_eq_left missed]; split <;> norm_num
    · rw [ite_eq_right missed,ite_eq_left (show Valid setup stage c L bits from valid setup stage c L bits inv range (Or.inr missed))]
  · rw [ite_eq_right fails]
    apply Finset.expect_le Finset.univ_nonempty
    intro bits _
    exact (ite_eq_left (show Valid setup stage c L bits from valid setup stage c L bits inv range (Or.inl fails))).le

end ProtogaLattice.Exec.IVC.CheckpointBaseRescue
