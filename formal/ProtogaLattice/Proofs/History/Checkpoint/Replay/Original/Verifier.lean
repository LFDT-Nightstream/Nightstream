import ProtogaLattice.Proofs.History.Checkpoint.Replay.Original.Site
import ProtogaLattice.Proofs.History.Checkpoint.Output.CrossApplication

/-! # Rechecking the original fold and public output state in one permutation world -/

namespace ProtogaLattice.Exec.IVC.CheckpointOriginalVerifier
open Protocols.IVC LaneCost AdaptiveFoldGame Kind14History CheckpointPermutation CheckpointTargetCheck
  Kind14RetryProgram
open scoped Classical
attribute [local instance] Circuit.fact_nonSquare_v1
local notation "Q" => Params.v1Modulus
local notation "pinned" => CheckpointDeployedWorld.world

def message (pp : FramedStateHash.Words) (n : ℕ) (start finish acc : List (Fin Q)) :=
  List.ofFn pp ++ [Fin.ofNat Q n] ++ start ++ finish ++ List.ofFn (fun i : Fin 4 => acc.getD i.val 0)

noncomputable def stateCheck (k : KeyInput) (c : Claim k.lane.types k.lane.types.RunningWitness)
    (f : FinalProof k.lane.types k.lane.types.RunningWitness) : Kind14RetryProgram.Program Bool := do
  let pp ← Kind14RetryProgram.keyWords k
  let acc ← digest f.running
  (fun out => decide (out = List.ofFn (k.lane.scheme.out f.fresh))) <$> RoK.Duplex.hash (Duplex.rootOf HashDomain.state.tag)
    (message pp c.steps (List.ofFn c.z0) (List.ofFn c.zn) acc) 4

theorem state_value (s : Submission) (z : Seed)
    (c : Claim (s.key z).lane.types (s.key z).lane.types.RunningWitness)
    (f : FinalProof (s.key z).lane.types (s.key z).lane.types.RunningWitness) :
    (stateCheck (s.key z) c f).run pinned = true ↔
      (s.key z).lane.scheme.out f.fresh = (s.key z).lane.scheme.hash (CheckpointSeedBinding.expected s z c f) := by
  let k := s.key z
  let u := CheckpointSeedBinding.expected s z c f
  have dig : k.lane.xof.digest f.running = Duplex.bytesOfElems ((digest f.running).run pinned) :=
    CheckpointPhysicalReport.digest_deployed k.app (List.ofFn z) f.running
  have len : ((digest f.running).run pinned).length = 4 := by rw [CheckpointTargetTrace.terminal_words]; rfl
  have msg : message k.lane.ppElems c.steps (List.ofFn c.z0) (List.ofFn c.zn) ((digest f.running).run pinned) =
      k.lane.stateElems u := by
    unfold message LaneIVC.stateElems
    rw [← CheckpointCrossApplication.restore _ len]
    change _ = _ ++ _ ++ _ ++ _ ++ Duplex.elemsOfBytes (k.lane.xof.digest f.running)
    rw [dig,Circuit.elemsOfBytes_bytesOfElems (by decide : Q ≤ 2^64)]
    rfl
  simp only [stateCheck,RoK.OracleComp.bind_eq,RoK.OracleComp.run_bind,RoK.OracleComp.run_map,Kind14RetryProgram.key_value,decide_eq_true_eq]
  change Duplex.hash Duplex.v1 HashDomain.state.tag _ 4 = _ ↔ _
  rw [msg,CheckpointCrossApplication.state_hash]
  exact ⟨fun h => (List.ofFn_injective h).symm,fun h => congrArg List.ofFn h.symm⟩

def stateCalls (k : KeyInput) := keyCalls k + (165 + RoK.Duplex.hashCalls 12 (9 + 2*k.lane.zw) 4)

attribute [local irreducible] Params.v1Modulus keyWords keyCalls digest

theorem state_calls (k : KeyInput) (c : Claim k.lane.types k.lane.types.RunningWitness)
    (f : FinalProof k.lane.types k.lane.types.RunningWitness) : (stateCheck k c f).QueryBound (stateCalls k) := by
  unfold stateCheck stateCalls
  simp only [RoK.OracleComp.bind_eq]
  apply (key_calls k).bind (RoK.OracleComp.Ensures.of_forall (fun _ => trivial) _)
  intro pp _
  apply (digest_calls f.running).bind (RoK.OracleComp.Ensures.of_forall (fun _ => trivial) _)
  intro acc _
  apply RoK.OracleComp.QueryBound.map
  have len : (message pp c.steps (List.ofFn c.z0) (List.ofFn c.zn) acc).length = 9 + 2*k.lane.zw := by
    simp [message]
    omega
  rw [←len]
  exact RoK.Duplex.queryBound_hash ..

noncomputable def check (s : Submission) (z : Seed) (allowance : ℕ) : Kind14RetryProgram.Program Bool :=
  let k := s.key z
  match s.read z with
  | none => .pure false
  | some c => match c.proof with
    | none => .pure (decide (c.steps = 0 ∧ c.zn = c.z0))
    | some f => if c.steps = 0 then .pure false else do
      let ok ← stateCheck k c f
      if ok then
        (fun out => out.elim false (fun v => decide (k.lane.finalCheck c.steps v f.decider))) <$>
          CheckpointSetupFold.limited k (CheckpointOriginalFoldTrace.input k c.steps f) allowance
      else .pure false

private theorem submitted (s : Submission) (z : Seed) :
    Kind14Verifier.verifyV1 (s.key z) s.steps s.start s.finish s.file = some () ↔
      ∃ c, s.read z = some c ∧ (s.key z).lane.scheme.Accepts (s.key z).lane.finalCheck c := by
  rw [Kind14Verifier.acceptsV1]
  constructor
  · rintro ⟨a,b,p,ha,hb,rep,valid⟩
    exact ⟨⟨_,a,b,p⟩,(read_iff ..).2 ⟨rfl,ha,hb,rep⟩,valid⟩
  · rintro ⟨⟨n,a,b,p⟩,read,valid⟩
    obtain ⟨hn,ha,hb,rep⟩ := (read_iff ..).1 read
    exact ⟨a,b,p,ha,hb,rep,hn.symm ▸ valid⟩

private theorem elim_iff {α : Type} (v : Option α) (test : α → Prop) [DecidablePred test] :
    v.elim false (fun a => decide (test a)) = true ↔ ∃ a, v = some a ∧ test a := by
  cases v <;> simp

theorem deployed (s : Submission) (z : Seed) (allowance : ℕ) (fits : CheckpointSetupFold.foldCalls (s.key z) ≤ allowance) :
    (check s z allowance).run pinned = true ↔ Kind14Verifier.verifyV1 (s.key z) s.steps s.start s.finish s.file = some () := by
  rw [submitted]
  cases read : s.read z with
  | none => simp [check,read,RoK.OracleComp.run_pure']
  | some c =>
    simp only [Option.some.injEq,exists_eq_left']
    cases hf : c.proof with
    | none => simp [check,read,hf,Scheme.Accepts,RoK.OracleComp.run_pure']
    | some f =>
      simp only [check,read,hf,Scheme.Accepts]
      split
      next zero => simp [zero,RoK.OracleComp.run_pure']
      next nz =>
        simp only [RoK.OracleComp.bind_eq,RoK.OracleComp.run_bind]
        split
        next good =>
          have hash := (state_value s z c f).mp good
          simp only [RoK.OracleComp.run_map,CheckpointSetupFold.limited_deployed _ _ _ fits]
          change (Option.elim ((s.key z).lane.scheme.verify _ (c.steps-1) f.running f.fresh f.proof) false _) = true ↔ _
          rw [elim_iff]
          exact ⟨fun h => ⟨Nat.pos_of_ne_zero nz,hash,h⟩,fun h => h.2.2⟩
        next bad =>
          have hash := mt (state_value s z c f).mpr bad
          exact ⟨fun h => Bool.noConfusion h,fun h => (hash h.2.1).elim⟩

attribute [local irreducible] stateCheck stateCalls

theorem calls (s : Submission) (z : Seed) (allowance : ℕ) :
    (check s z allowance).QueryBound (stateCalls (s.key z) + allowance) := by
  cases hr : s.read z with
  | none => simp only [check,hr]; exact .pure _ _
  | some c =>
    cases hf : c.proof with
    | none => simp only [check,hr,hf]; exact .pure _ _
    | some f =>
      simp only [check,hr,hf]
      split
      · exact .pure _ _
      · simp only [RoK.OracleComp.bind_eq]
        apply (state_calls (s.key z) c f).bind (RoK.OracleComp.Ensures.of_forall (fun _ => trivial) _)
        intro ok _
        split
        · exact (CheckpointPairFuel.cutoff_bound ..).map
        · exact .pure _ _

noncomputable def inspect (z : Seed) (bytes : List Bool) (foldAllowance total : ℕ) : Kind14RetryProgram.Program Bool :=
  match Kind14Arguments.decode bytes with
  | none => .pure false
  | some s => (fun out => out.getD false) <$> CheckpointPairFuel.cutoff total (some <$> check s z foldAllowance)

theorem inspect_calls (z : Seed) (bytes : List Bool) (foldAllowance total : ℕ) :
    (inspect z bytes foldAllowance total).QueryBound total := by
  unfold inspect
  split
  · exact .pure _ _
  · exact (CheckpointPairFuel.cutoff_bound ..).map

theorem inspect_deployed (z : Seed) (bytes : List Bool) (s : Submission) (foldAllowance total : ℕ)
    (decoded : Kind14Arguments.decode bytes = some s) (foldFits : CheckpointSetupFold.foldCalls (s.key z) ≤ foldAllowance)
    (fits : stateCalls (s.key z) + foldAllowance ≤ total) :
    (inspect z bytes foldAllowance total).run pinned = true ↔ Kind14Verifier.verifyV1 (s.key z) s.steps s.start s.finish s.file = some () := by
  simp only [inspect,decoded,RoK.OracleComp.run_map]
  rw [CheckpointPairFuel.cutoff_value,RoK.OracleComp.run_map]
  · exact deployed s z foldAllowance foldFits
  · rw [RoK.OracleComp.trace_map]
    exact (trace_bound _ (calls s z foldAllowance)).trans fits

theorem positive_replay (z : Seed) (bytes : List Bool) (s : Submission) (foldAllowance total : ℕ)
    (c : Claim (s.key z).lane.types (s.key z).lane.types.RunningWitness)
    (f : FinalProof (s.key z).lane.types (s.key z).lane.types.RunningWitness) (p : Equiv.Perm Block)
    (decoded : Kind14Arguments.decode bytes = some s) (read : s.read z = some c) (proof : c.proof = some f)
    (positive : 0 < c.steps) :
    (inspect z bytes foldAllowance total).run p = true ↔
      ((check s z foldAllowance).trace p).length ≤ total ∧ (stateCheck (s.key z) c f).run p = true ∧
        (CheckpointOriginalFoldTrace.inspect z bytes foldAllowance).run p = true := by
  simp only [inspect,decoded,RoK.OracleComp.run_map]
  by_cases fits : ((check s z foldAllowance).trace p).length ≤ total
  · rw [CheckpointPairFuel.cutoff_value,RoK.OracleComp.run_map]
    · rw [and_iff_right fits]
      simp only [Option.getD_some,check,read,proof,ite_eq_right (Nat.ne_of_gt positive),
        RoK.OracleComp.bind_eq,RoK.OracleComp.run_bind,CheckpointOriginalFoldTrace.inspect,decoded]
      cases (stateCheck (s.key z) c f).run p <;> simp [RoK.OracleComp.run_pure']
    · simpa only [RoK.OracleComp.trace_map] using fits
  · rw [CheckpointCappedStage.exhausted]
    · simp [fits]
    · simpa only [RoK.OracleComp.trace_map] using Nat.lt_of_not_ge fits

end ProtogaLattice.Exec.IVC.CheckpointOriginalVerifier
