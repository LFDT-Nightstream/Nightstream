import ProtogaLattice.Proofs.History.Checkpoint.Replay.Round.Order

/-! # Physical queries recorded by a successful capped fold check -/

namespace ProtogaLattice.Exec.IVC.CheckpointComputeTrace
open LaneCost AdaptiveFoldGame HistoryFoldCollision CheckpointPermutation CheckpointBlockExposure HistoryAddressResume
  HistoryChallengeSchedule HistoryAddressPrefixes CheckpointSetupProjection CheckpointRoundOrder Protocols.IVC OracleComp OracleSpec
attribute [local irreducible] Params.v1Modulus Kind14RetryProgram.keyWords CheckpointTargetCheck.digest

private theorem byte_log {α : Type} (H : Transcript → ℕ → List UInt8) (p : Equiv.Perm Block)
    (A : OracleComp Spec α) (q : Spec.Domain) (seen : q ∈ addresses (runLog (answer H) A)) :
    ∃ e ∈ runLog (mixedAnswers H p) (simulateQ byteCalls A), e.1 = .inl q := by
  induction A using OracleComp.inductionOn with
  | pure => simp [addresses] at seen
  | query_bind t next ih =>
    rw [runLog_query_bind] at seen
    change q ∈ t :: addresses (runLog (answer H) (next (H t.1 t.2))) at seen
    rw [simulateQ_bind,simulateQ_spec_query]
    change ∃ e ∈ runLog (mixedAnswers H p) ((liftM (Mixed.query (.inl t))) >>= _), _
    rw [runLog_query_bind]
    rcases List.mem_cons.mp seen with rfl | later
    · exact ⟨_,List.mem_cons_self,rfl⟩
    · obtain ⟨e,he,eq⟩ := ih _ later
      exact ⟨e,List.mem_cons_of_mem _ he,eq⟩

private theorem address_recorded (k : KeyInput) (f : FoldClaim k.lane.types) (p : Equiv.Perm Block) (rest : Transcript)
    (scheduled : rest ∈ prefixes [] (blocks (ℓ₂ := 3) f.proof)) :
    let seed := List.ofFn k.seed
    let pp := (Kind14RetryProgram.keyWords k).run p
    let st := {fileStatement k.app seed f with pp := Duplex.bytesOfElems (List.ofFn pp)}
    let X := {k.lane.xof with digest := fun (_ : FramedStateHash.Running) => Duplex.bytesOfElems ((CheckpointTargetCheck.digest f.running).run p)}
    let A := simulateQ (lower k.app seed) (simulateQ byteCalls (HistoryChallengeSchedule.run X st f.proof))
    (foldTrace k f rest p).Sublist ((runLog (answers p) A).map (fun v => (v.1,v.2))) := by
  intro seed pp st X A
  let base := laneStatementTranscript X.digest st
  let H := Duplex.oracle ⟨p⟩ (tag k.app seed)
  have loc : base ++ rest ∈ (addresses (runLog (answer H) (HistoryChallengeSchedule.run X st f.proof))).map Prod.fst := by
    rw [run_addresses X st f.proof H (fun _ _ => [])]
    change base ++ rest ∈ (chart X st f.proof).map Prod.fst
    rw [chart_prefixes]
    have shift (xs : List Transcript) (tr : Transcript) :
        prefixes (base ++ tr) xs = (prefixes tr xs).map (base ++ ·) := by
      induction xs generalizing tr with
      | nil => rfl
      | cons x xs ih => simp only [prefixes,List.map_cons,List.append_assoc,ih]
    simpa only [List.append_nil] using (shift _ [] ▸ List.mem_map.mpr ⟨rest,scheduled,rfl⟩ :
      base ++ rest ∈ prefixes (base ++ []) (blocks (ℓ₂ := 3) f.proof))
  obtain ⟨q,hq,atq⟩ := List.mem_map.mp loc
  obtain ⟨v,hv,toq⟩ := byte_log H p _ q hq
  rw [(mixed k.app seed p _).2]
  obtain ⟨before,after,eq⟩ := List.append_of_mem hv
  rw [eq,List.flatMap_append,List.flatMap_cons]
  apply List.Sublist.trans _ (List.sublist_append_right ..)
  apply List.Sublist.trans _ (List.sublist_append_left ..)
  rw [toq]
  change (foldTrace k f rest p).Sublist ((RoK.Duplex.run (r := 12) (Duplex.rootOf (tag k.app seed)) (q.1.map Duplex.opOf)).trace p)
  rw [atq]
  exact List.Sublist.refl _

private theorem last_prefix (tr : Transcript) (xs : List Transcript) (nonempty : xs ≠ []) :
    tr ++ xs.flatten ∈ prefixes tr xs := by
  induction xs generalizing tr with
  | nil => contradiction
  | cons x xs ih =>
    cases xs with
    | nil => simp [prefixes]
    | cons y ys =>
      rw [List.flatten_cons,←List.append_assoc]
      exact List.mem_cons_of_mem _ (ih (tr ++ x) (by simp))

noncomputable def finalSuffix (k : KeyInput) (f : FoldClaim k.lane.types) : Transcript :=
  (blocks (ℓ₂ := 3) f.proof).flatten

theorem final_trace_length (k : KeyInput) (f : FoldClaim k.lane.types) (p : Equiv.Perm Block) :
    ((Kind14RetryProgram.keyWords k).trace p).length + ((CheckpointTargetCheck.digest f.running).trace p).length +
      (foldTrace k f (finalSuffix k f) p).length ≤ (runLog (answers p) (CheckpointSetupFold.compute k f)).length := by
  have last : finalSuffix k f ∈ prefixes [] (blocks (ℓ₂ := 3) f.proof) := last_prefix [] _ (by simp [blocks])
  have count := (address_recorded k f p _ last).length_le
  simp only [List.length_map] at count
  simp only [CheckpointSetupFold.compute,runLog_bind,lift_value,runLog_map,List.length_append]
  have len {α : Type} (A : RoK.OracleComp Block Block α) :
      (runLog (answers p) (lift A)).length = (A.trace p).length := by
    simpa only [List.length_map] using congrArg List.length (lift_trace p A)
  rw [len,len,Nat.add_assoc]
  exact Nat.add_le_add_left (Nat.add_le_add_left count _) _

theorem compute_final_trace (k : KeyInput) (f : FoldClaim k.lane.types) (p : Equiv.Perm Block) :
    ∀ e ∈ foldTrace k f (finalSuffix k f) p,
      e ∈ (runLog (answers p) (CheckpointSetupFold.compute k f)).map (fun v => (v.1,v.2)) := by
  simp only [CheckpointSetupFold.compute,runLog_bind,lift_value,runLog_map,List.map_append,lift_trace]
  have last : finalSuffix k f ∈ prefixes [] (blocks (ℓ₂ := 3) f.proof) := by
    exact last_prefix [] _ (by simp [blocks])
  intro e he
  exact List.mem_append_right _ (List.mem_append_right _ ((address_recorded k f p _ last).subset he))

theorem compute_trace (k : KeyInput) (f : FoldClaim k.lane.types) (p : Equiv.Perm Block) :
    let log := (runLog (answers p) (CheckpointSetupFold.compute k f)).map (fun v => (v.1,v.2))
    (∀ e ∈ (Kind14RetryProgram.keyWords k).trace p, e ∈ log) ∧
    (∀ e ∈ foldTrace k f (roundSuffix k f) p, e ∈ log) := by
  simp only [CheckpointSetupFold.compute,runLog_bind,lift_value,runLog_map,List.map_append,lift_trace]
  let pre : List Transcript := [[CheckpointInitialBlock.reqα],[CheckpointInitialBlock.reqβ],[CheckpointInitialBlock.reqγ]] ++
    f.proof.roundBytes.map roundOps
  have pre_last : roundSuffix k f = pre.flatten := by simp [pre,roundSuffix,List.flatMap_def]
  have scheduled : roundSuffix k f ∈ prefixes [] (blocks (ℓ₂ := 3) f.proof) := by
    change _ ∈ prefixes [] (pre ++ _)
    rw [prefixes_append,pre_last]
    exact List.mem_append_left _ (last_prefix [] pre (by simp [pre]))
  exact ⟨fun e he => List.mem_append_left _ he,fun e he => List.mem_append_right _
    (List.mem_append_right _ ((address_recorded k f p _ scheduled).subset he))⟩

private theorem lower_trace {α : Type} (p : Equiv.Perm Block) (A : OracleComp PermSpec α) :
    (CheckpointPairOracle.lower (forward A)).trace p =
      (runLog (answers p) A).map (fun e => (e.1,e.2)) := by
  induction A using OracleComp.inductionOn with
  | pure => rfl
  | query_bind x next ih =>
    rw [runLog_query_bind,List.map_cons]
    exact congrArg ((x,p x)::·) (ih (p x))

private theorem cutoff_trace {T F V : Type} (p : T → F) (n : ℕ) (c : RoK.OracleComp T F (Option V))
    (fits : (c.trace p).length ≤ n) : (CheckpointPairFuel.cutoff n c).trace p = c.trace p := by
  induction n generalizing c with
  | zero =>
    cases c with
    | pure => rfl
    | query => simp [RoK.OracleComp.trace] at fits
  | succ n ih =>
    cases c with
    | pure => rfl
    | query x next => exact congrArg ((x,p x)::·) (ih _ (Nat.le_of_succ_le_succ fits))

theorem limited_trace (k : KeyInput) (f : FoldClaim k.lane.types) (p : Equiv.Perm Block)
    (allowance : ℕ) (v : FramedStateHash.Running) (out : (CheckpointSetupFold.limited k f allowance).run p = some v) :
    (CheckpointSetupFold.limited k f allowance).trace p =
      (runLog (answers p) (CheckpointSetupFold.compute k f)).map (fun e => (e.1,e.2)) := by
  let raw := CheckpointPairOracle.lower (forward (CheckpointSetupFold.compute k f))
  by_cases fits : (raw.trace p).length ≤ allowance
  · exact (cutoff_trace p allowance raw fits).trans (lower_trace p _)
  · change (CheckpointPairFuel.cutoff allowance raw).run p = some v at out
    rw [CheckpointCappedStage.exhausted p allowance raw (Nat.lt_of_not_ge fits)] at out
    contradiction

theorem checked_trace (k : KeyInput) (f : FoldClaim k.lane.types) (p : Equiv.Perm Block) (allowance : ℕ)
    (hit : (CheckpointSetupFold.check k f allowance).run p = true) :
    ∃ v, evalWithAnswerFn (answers p) (CheckpointSetupFold.compute k f) = some v ∧
      f.folded ≠ v ∧
      (CheckpointTargetCheck.digest f.folded).run p = (CheckpointTargetCheck.digest v).run p ∧
      (CheckpointSetupFold.check k f allowance).trace p =
        (runLog (answers p) (CheckpointSetupFold.compute k f)).map (fun e => (e.1,e.2)) ++
        (CheckpointTargetCheck.digest f.folded).trace p ++ (CheckpointTargetCheck.digest v).trace p := by
  let raw := CheckpointPairOracle.lower (forward (CheckpointSetupFold.compute k f))
  have value := (CheckpointPairOracle.lower_law p (CheckpointPairOracle.of_lowered (CheckpointSetupFold.compute k f))).1.trans
    (forward_run p (CheckpointSetupFold.compute k f))
  unfold CheckpointSetupFold.check CheckpointSetupFold.limited at hit ⊢
  rw [RoK.OracleComp.run_bind] at hit
  change (CheckpointTargetCheck.compareOutput k f ((CheckpointPairFuel.cutoff allowance raw).run p)).run p = true at hit
  by_cases fits : (raw.trace p).length ≤ allowance
  · rw [CheckpointPairFuel.cutoff_value p allowance raw fits] at hit
    cases out : raw.run p with
    | none => rw [out] at hit; contradiction
    | some v =>
      rw [out] at hit
      simp only [CheckpointTargetCheck.compareOutput,RoK.OracleComp.run_bind,RoK.OracleComp.run_map,
        Bool.and_eq_true,decide_eq_true_eq] at hit
      refine ⟨v,value.symm.trans out,fun eq => hit.1.2 (congrArg _ eq),hit.2,?_⟩
      rw [RoK.OracleComp.trace_bind,cutoff_trace p allowance raw fits,CheckpointPairFuel.cutoff_value p allowance raw fits,out]
      simp only [CheckpointTargetCheck.compareOutput,RoK.OracleComp.trace_bind,RoK.OracleComp.trace_map,
        raw,lower_trace,List.append_assoc]
  · rw [CheckpointCappedStage.exhausted p allowance raw (Nat.lt_of_not_ge fits)] at hit
    contradiction

theorem bytes_coverage (z : Kind14History.Seed) (bs : List Bool) (p : Equiv.Perm Block) (allowance : ℕ)
    (hit : (CheckpointSetupFold.bytesCheck z allowance bs).run p = true) :
    ∃ (k : KeyInput) (f : FoldClaim k.lane.types) (v : FramedStateHash.Running),
      CheckpointTargetCheck.read z bs = some ⟨k,f⟩ ∧
      evalWithAnswerFn (answers p) (CheckpointSetupFold.compute k f) = some v ∧ f.folded ≠ v ∧
      (CheckpointTargetCheck.digest f.folded).run p = (CheckpointTargetCheck.digest v).run p ∧
      (∀ e ∈ (Kind14RetryProgram.keyWords k).trace p ++ foldTrace k f (roundSuffix k f) p ++
        (CheckpointTargetCheck.digest f.folded).trace p ++ (CheckpointTargetCheck.digest v).trace p,
        e ∈ (CheckpointSetupFold.bytesCheck z allowance bs).trace p) := by
  cases parsed : CheckpointTargetCheck.read z bs with
  | none => simp [CheckpointSetupFold.bytesCheck,parsed] at hit
  | some pair =>
    obtain ⟨k,f⟩ := pair
    simp only [CheckpointSetupFold.bytesCheck,parsed] at hit ⊢
    obtain ⟨v,out,ne,dig,tr⟩ := checked_trace k f p allowance hit
    refine ⟨k,f,v,rfl,out,ne,dig,?_⟩
    intro e he
    rw [tr]
    simp only [List.mem_append] at he ⊢
    obtain ((key | fold) | left) | right := he
    · exact .inl (.inl ((compute_trace k f p).1 _ key))
    · exact .inl (.inl ((compute_trace k f p).2 _ fold))
    · exact .inl (.inr left)
    · exact .inr right

end ProtogaLattice.Exec.IVC.CheckpointComputeTrace
