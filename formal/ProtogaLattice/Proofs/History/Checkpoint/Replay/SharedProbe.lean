import ProtogaLattice.Proofs.History.Checkpoint.Replay.Reuse

/-! # A capped opening probe that shares the stage's physical query log -/

namespace ProtogaLattice.Exec.IVC.CheckpointReplayCache
open AdaptiveFoldGame CheckpointPermutation CheckpointBlockWork CheckpointBlockExposure
  CheckpointReachedPair CheckpointHistoryReplay CheckpointWordCredit LaneCost
  CheckpointBlockChosen OracleComp OracleSpec
open RoK.OracleComp (trace_bind trace_map trace_mapQuery)
open CheckpointPairOracle (Calls)

variable (k : KeyInput) (stage : Stage k) (c : Limits) (L : ℕ) (bits : c.Tape)
local notation "seed" => List.ofFn k.seed
local notation "trial" => CheckpointPairOpening.program k.app seed (submit k stage) c.slack c.inner bits

noncomputable def initialCalls : Calls (State k) :=
  CheckpointPairOracle.lower (forward (simulateQ (lower k.app seed) stage))

theorem initial_value (p : World) :
    (initialCalls k stage).run p = (stateAt k stage p).2 :=
  (CheckpointPairOracle.lower_law p (CheckpointPairOracle.of_lowered _)).1.trans (forward_run p _)

theorem shared (p : World) :
    (initialCalls k stage).trace p <+: (trial).trace p := by
  rw [CheckpointPairOpening.trace,CheckpointPairProgram.run,trace_bind]
  apply List.IsPrefix.trans _ (List.prefix_append ..)
  unfold initialCalls checkedProgram CheckpointPermutation.guard verified
  rw [CheckpointPairOracle.lower,CheckpointPairOracle.lower,trace_mapQuery,trace_mapQuery]
  apply List.IsPrefix.map
  rw [simulateQ_bind,forward_bind,trace_bind,simulateQ_bind,forward_bind,trace_bind]
  unfold submit CheckpointPhysicalPacket.producer packet
  rw [simulateQ_map,forward_map,trace_map,simulateQ_map,forward_map,trace_map]
  exact (List.prefix_append ..).trans (List.prefix_append ..)

open CheckpointCheckedStage CheckpointReachedPath HistoryAdaptiveFork.ChosenFile Protocols.IVC
local notation "O" => Opening (2^19)

noncomputable def tryOpening (h : List (Block × Block)) (f : Protocols.IVC.FoldClaim k.lane.types)
    (b : c.Tape) : Calls (Option O) :=
  (fun out => keep k f ((out.map Prod.snd).getD emptyOpening)) <$>
    retry h L (CheckpointPairOpening.program k.app seed (submit k stage) c.slack c.inner b)

noncomputable def select (n : ℕ) (t : Retry.Tape c.Tape n) (r : State k) (h : List (Block × Block)) :
    Calls (Option O) :=
  match fileOf k r with
  | none => .pure (some emptyOpening)
  | some f => CheckpointPairOracle.first (tryOpening k stage c L h f) n t

theorem select_bound (n : ℕ) (t : Retry.Tape c.Tape n) (r : State k) (h : List (Block × Block)) :
    (select k stage c L n t r h).QueryBound (n*L) := by
  unfold select
  split
  · exact .pure _ _
  next f _ =>
    induction n with
    | zero => exact .pure _ _
    | succ n ih =>
      obtain ⟨b,t⟩ := t
      rw [show (n+1)*L = L+n*L by ring]
      apply ((CheckpointPairFuel.cutoff_bound L _).map : (tryOpening k stage c L h f b).QueryBound L).bind
        (RoK.OracleComp.Ensures.of_forall (fun _ => trivial) _)
      intro got _
      cases got with
      | none => exact ih t
      | some => exact .pure _ _

noncomputable def allowance (p : World) := ((initialCalls k stage).trace p).length + L

theorem select_value (p : World) (n : ℕ) (t : Retry.Tape c.Tape n) (r : State k) :
    (select k stage c L n t r ((initialCalls k stage).trace p)).run p =
      (CheckpointCheckedStage.selected k stage c (allowance k stage L p) n t r).run p := by
  unfold select CheckpointCheckedStage.selected
  cases fileOf k r with
  | none => rfl
  | some f =>
    have same (b : c.Tape) :
        (tryOpening k stage c L ((initialCalls k stage).trace p) f b).run p =
        (CheckpointCheckedStage.probe k stage c (allowance k stage L p) f b).run p := by
      rw [tryOpening,CheckpointCheckedStage.probe,RoK.OracleComp.run_map,RoK.OracleComp.run_map,
        retry_value p L _ _ (shared k stage c b p)]
      rfl
    dsimp only
    induction n with
    | zero => rfl
    | succ n ih =>
      obtain ⟨b,t⟩ := t
      rw [CheckpointPairOracle.first,CheckpointPairOracle.first,RoK.OracleComp.run_bind,
        RoK.OracleComp.run_bind,same]
      cases (CheckpointCheckedStage.probe k stage c (allowance k stage L p) f b).run p with
      | none => exact ih t
      | some => rfl

noncomputable def advance (n : ℕ) (t : Retry.Tape c.Tape n) : Stage k :=
  embed ((record (initialCalls k stage)).bind fun r =>
    applyOpening k r.1 <$> select k stage c L n t r.1 r.2)

theorem advance_bound (S : ℕ) (h : MixedBound stage S) (n : ℕ) (t : Retry.Tape c.Tape n) :
    MixedBound (advance k stage c L n t) (S+n*L) := by
  apply CheckpointPairFuel.embed_bound
  have bound : (initialCalls k stage).QueryBound S := (mixed_bound k.app seed stage S h).mapQuery _
  apply (record_bound bound).bind (RoK.OracleComp.Ensures.of_forall (fun _ => trivial) _)
  exact fun r _ => (select_bound k stage c L n t r.1 r.2).map

theorem advance_value (p : World) (n : ℕ) (t : Retry.Tape c.Tape n) :
    stateAt k (advance k stage c L n t) p =
      stateAt k (CheckpointCheckedStage.next k stage c (allowance k stage L p) n t) p := by
  apply congrArg (Sigma.mk k)
  let M := mixedAnswers (CheckpointBlockLeaf.leafOracle k.app seed p) p
  have orig : evalWithAnswerFn M stage = (stateAt k stage p).2 := ((mixed k.app seed p stage).1).symm
  unfold advance CheckpointCheckedStage.next
  rw [(mixed k.app seed p _).1,(mixed k.app seed p _).1,embed_run,
    RoK.OracleComp.run_bind,(recorded p _).1,initial_value,RoK.OracleComp.run_map,
    select_value,evalWithAnswerFn_bind,evalWithAnswerFn_map,embed_run]
  rw [← orig]
  rfl

end ProtogaLattice.Exec.IVC.CheckpointReplayCache
