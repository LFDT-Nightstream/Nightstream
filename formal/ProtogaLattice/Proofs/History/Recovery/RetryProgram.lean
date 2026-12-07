import ProtogaLattice.Proofs.History.Recovery.ReplayRecovery
import ProtogaLattice.Proofs.IVC.Verifier.Key.Digest.Input

/-! # Forward permutation calls for recovering the first witness from a capped opening -/

namespace ProtogaLattice.Exec.IVC.Kind14RetryProgram
open Protocols.IVC AdaptiveFoldGame Circuit LaneCost Kind14ReplayRecovery Kind14BaseRecovery
  CheckpointBlockWork CheckpointReachedPair CheckpointHistoryReplay
  CheckpointReachedPath CheckpointPermutation CheckpointVerifierBudget CheckpointBlockLeaf OracleComp OracleSpec
attribute [local instance] fact_nonSquare_v1

variable (key : KeyInput)
local notation "seed" => List.ofFn key.seed
local notation "world" => CheckpointDeployedWorld.world

abbrev Program := RoK.OracleComp CheckpointPermutation.Block CheckpointPermutation.Block

def message (x : HashInput key.lane.types) : Program (List (Fin Params.v1Modulus)) :=
  (fun digest => List.ofFn x.key ++ [Fin.ofNat Params.v1Modulus x.iteration] ++ List.ofFn x.z0 ++ List.ofFn x.current ++ digest) <$>
    RoK.Duplex.hash (Duplex.rootOf HashDomain.accumulator.tag) (laneAccElems 2 x.running) 4

theorem message_value (x : HashInput key.lane.types) :
    (message key x).run world = key.lane.stateElems x := by
  rw [← FramedStateHash.words_parts key.app seed x,message,RoK.OracleComp.run_map]
  rfl

set_option maxRecDepth 8192 in
theorem accumulator_calls : RoK.Duplex.hashCalls 12 1978 4 = 165 := by
  decide

theorem message_calls (x : HashInput key.lane.types) : (message key x).QueryBound 165 := by
  have h := (RoK.Duplex.queryBound_hash (r := 12) (Duplex.rootOf HashDomain.accumulator.tag) (laneAccElems 2 x.running) 4)
  rw [acc_words] at h
  rw [accumulator_calls] at h
  exact h.map

def collision (x y : HashInput key.lane.types) : Program SpongePair :=
  (message key x).bind fun left => (fun right => ⟨.state,left,right⟩) <$> message key y

theorem collision_value (x y : HashInput key.lane.types) :
    (collision key x y).run world = ⟨.state,key.lane.stateElems x,key.lane.stateElems y⟩ := by
  simp only [collision,RoK.OracleComp.run_bind,RoK.OracleComp.run_map,message_value]

theorem collision_calls (x y : HashInput key.lane.types) : (collision key x y).QueryBound 330 :=
  (message_calls key x).bind (RoK.OracleComp.Ensures.of_forall (fun _ => trivial) _) fun _ _ => (message_calls key y).map

def report (pp : FramedStateHash.Words) (start current : key.lane.types.State)
    (suffix : List key.lane.types.Witness) (f : FoldClaim key.lane.types) (o : Opening (2^19)) :
    Program ((List key.lane.types.Witness ⊕ SpongePair) ⊕ key.lane.types.Break) :=
  match o with
  | .inr b => pure (.inr b)
  | .inl (_,w) => do
    let (inp,out) := (key.app.relation seed).read w
    if sameStep inp.iteration inp.zi start out.zNext current then return .inl (.inl (inp.witness :: suffix))
    (fun pair => .inl (.inr pair)) <$> collision key ⟨pp,1,start,current,f.running⟩ (inp.next out)


theorem report_value (start current : key.lane.types.State) (suffix : List key.lane.types.Witness)
    (f : FoldClaim key.lane.types) (o : Opening (2^19)) :
    (report key key.lane.ppElems start current suffix f o).run world = retryResult key start current suffix f o := by
  cases o with
  | inr => rfl
  | inl pair =>
    obtain ⟨W,w⟩ := pair
    simp only [report,retryResult,Kind14BaseRecovery.select]
    split
    · rfl
    · rw [RoK.OracleComp.run_map]
      exact congrArg (fun pair => Sum.inl (Sum.inr pair)) (collision_value key _ _)

theorem report_calls (pp : FramedStateHash.Words) (start current : key.lane.types.State)
    (suffix : List key.lane.types.Witness) (f : FoldClaim key.lane.types) (o : Opening (2^19)) :
    (report key pp start current suffix f o).QueryBound 330 := by
  cases o with
  | inr => exact .pure _ _
  | inl pair =>
    obtain ⟨W,w⟩ := pair
    simp only [report]
    split
    · exact .pure _ _
    · exact (collision_calls key _ _).map

variable (pp : FramedStateHash.Words) (stage : Stage key) (c : Limits) (L : ℕ) (bits : c.Tape)
local notation "capped" => CheckpointPairFuel.cutoff L (CheckpointPairOpening.program key.app seed
  (submit key stage) c.slack c.inner bits)

noncomputable def onPending : Pending key.lane.types →
    Program (Option ((List key.lane.types.Witness ⊕ SpongePair) ⊕ key.lane.types.Break))
  | .fold 1 start current suffix f => (capped).bind fun found =>
    some <$> report key pp start current suffix f ((found.map Prod.snd).getD (.inl (fun _ => 0,fun _ => 0)))
  | _ => pure none

noncomputable def run := stage >>= fun r => embed (onPending key pp stage c L bits r.2)

theorem run_calls (S : ℕ) (budget : MixedBound stage S) :
    MixedBound (run key pp stage c L bits) (S + (L+330)) := by
  apply appendBudget budget
  intro r
  apply CheckpointPairFuel.embed_bound
  cases r.2 with
  | done => exact .pure _ _
  | fold n start current suffix f =>
    cases n with
    | zero => exact .pure _ _
    | succ n => cases n with
      | succ => exact .pure _ _
      | zero =>
        apply (CheckpointPairFuel.cutoff_bound L _).bind (RoK.OracleComp.Ensures.of_forall (fun _ => trivial) _)
        exact fun _ _ => (report_calls ..).map

theorem run_value (start current : key.lane.types.State) (suffix : List key.lane.types.Witness)
    (f : FoldClaim key.lane.types)
    (atBase : (stateAt key stage world).2.2 = .fold 1 start current suffix f) :
    evalWithAnswerFn (answers world) (simulateQ (lower key.app seed) (run key key.lane.ppElems stage c L bits)) =
      some (retryResult key start current suffix f (CheckpointCappedStage.answer key c stage L bits world)) := by
  let M := mixedAnswers (leafOracle key.app seed world) world
  have same : evalWithAnswerFn M stage = (stateAt key stage world).2 := ((mixed key.app seed world stage).1).symm
  rw [(mixed key.app seed world _).1,run,evalWithAnswerFn_bind]
  change evalWithAnswerFn M (embed (onPending key key.lane.ppElems stage c L bits (evalWithAnswerFn M stage).2)) = _
  rw [same,atBase,embed_run]
  change ((capped).bind (fun found => some <$> report key key.lane.ppElems start current suffix f
    ((found.map Prod.snd).getD (.inl (fun _ => 0,fun _ => 0))))).run world = _
  rw [RoK.OracleComp.run_bind,RoK.OracleComp.run_map,report_value]
  rfl

def keyWords : Program FramedStateHash.Words :=
  (fun xs j => xs.getD j.val 0) <$> RoK.Duplex.hash (Duplex.rootOf (KeyDigestInput.tag key))
    ((KeyDigestInput.words key).map (Fin.ofNat Params.v1Modulus)) 4

def keyCalls := RoK.Duplex.hashCalls 12 (KeyDigestInput.words key).length 4

theorem key_value : (keyWords key).run world = key.lane.ppElems := by
  rw [keyWords,RoK.OracleComp.run_map]
  funext j
  unfold LaneIVC.ppElems
  rw [KeyDigestInput.digest,Circuit.elemsOfBytes_bytesOfElems (by decide : Params.v1Modulus ≤ 2^64)]
  rfl

theorem key_calls : (keyWords key).QueryBound (keyCalls key) := by
  have h := RoK.Duplex.queryBound_hash (r := 12) (Duplex.rootOf (KeyDigestInput.tag key))
    ((KeyDigestInput.words key).map (Fin.ofNat Params.v1Modulus)) 4
  rw [List.length_map] at h
  exact h.map

noncomputable def seededRun := embed (keyWords key) >>= fun words => run key words stage c L bits

attribute [local irreducible] keyWords run keyCalls in
theorem seeded_calls (S : ℕ) (budget : MixedBound stage S) :
    MixedBound (seededRun key stage c L bits) (keyCalls key + (S + (L+330))) := by
  unfold seededRun
  apply appendBudget (CheckpointPairFuel.embed_bound (key_calls key))
  exact fun words => run_calls key words stage c L bits S budget

theorem seeded_value :
    evalWithAnswerFn (answers world) (simulateQ (lower key.app seed) (seededRun key stage c L bits)) =
      evalWithAnswerFn (answers world) (simulateQ (lower key.app seed) (run key key.lane.ppElems stage c L bits)) := by
  rw [(mixed key.app seed world _).1,(mixed key.app seed world _).1]
  rw [seededRun,evalWithAnswerFn_bind,embed_run,key_value]

open scoped BigOperators Classical
noncomputable def success (claim : Claim key.lane.types key.lane.types.RunningWitness) (current : key.lane.types.State) : ℝ :=
  let output := evalWithAnswerFn (answers world) (simulateQ (lower key.app seed) (seededRun key stage c L bits))
  if ∃ result, output = some result ∧ RetryValid key claim current result then 1 else 0

theorem reached_success (claim : Claim key.lane.types key.lane.types.RunningWitness)
    (start current : key.lane.types.State) (suffix : List key.lane.types.Witness) (f : FoldClaim key.lane.types)
    (atBase : (stateAt key stage world).2.2 = .fold 1 start current suffix f)
    (good : (Pending.fold 1 start current suffix f).Good key.lane.scheme (key.app.relation seed) 1 claim) :
    1 ≤ CheckpointDeployedMass.stageMass key c stage L + 𝔼 b : c.Tape, success key stage c L b claim current := by
  have eqn (b : c.Tape) : success key stage c L b claim current = retryScore key stage c L claim start current suffix f b := by
    simp only [success,seeded_value key stage c L b,run_value key stage c L b start current suffix f atBase,Option.some.injEq,exists_eq_left',retryScore]
  simpa only [eqn] using retry_mass key stage c L claim start current suffix f atBase good

end ProtogaLattice.Exec.IVC.Kind14RetryProgram
