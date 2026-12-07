import ProtogaLattice.Proofs.History.Checkpoint.Replay.ReplaySupport

/-! # Restarting checked extraction at the running-witness bound -/

namespace ProtogaLattice.Exec.IVC.CheckpointInnerPrefix
open Protocols.IVC AdaptiveFoldGame LaneCost HistoryChainSoundness Kind14History
open Math Protocols Relations Matrix
open scoped Matrix
attribute [local instance] Circuit.fact_nonSquare_v1
variable (k : KeyInput)
local notation "rel" => k.app.relation (List.ofFn k.seed)

def rowSum (U : k.lane.types.Running) (W : k.lane.types.RunningWitness) :=
  ∑ c : Fin 2, pow U.β c * laneRowsC k.lane.lay k.lane.idx k.lane.bits k.lane.dk.cs U W c

def predecessor (W : k.lane.types.RunningWitness) (w : k.lane.types.FreshWitness) : Claim k.lane.types k.lane.types.RunningWitness :=
  let inp := ((rel).read w).1
  ⟨inp.iteration,inp.z0,inp.zi,some ⟨inp.running,inp.fresh,inp.proof,W⟩⟩

private theorem transfer (n : ℕ) (U V : k.lane.types.Running) (W : k.lane.types.RunningWitness)
    (left : (rel).running n U W) :
    (rel).running n V W ↔ U.cm = V.cm ∧ rowSum k V W = V.e := by
  change laneDecide _ _ _ _ _ (v1LaneGamma n) U W = true at left
  change laneDecide _ _ _ _ _ (v1LaneGamma n) V W = true ↔ _
  simp only [laneDecide,Bool.and_eq_true,decide_eq_true_eq,withTab,rowSum] at left ⊢
  rw [←left.1.1]
  exact ⟨fun h => h.1,fun h => ⟨h,left.2⟩⟩

private theorem accepts_predecessor (inp : Input k.lane.types) (U : k.lane.types.Running)
    (W : k.lane.types.RunningWitness) (pos : 0 < inp.iteration)
    (digest : k.lane.scheme.out inp.fresh = k.lane.scheme.hash ⟨k.lane.scheme.key,inp.iteration,inp.z0,inp.zi,inp.running⟩)
    (verify : k.lane.scheme.verify k.lane.scheme.key (inp.iteration-1) inp.running inp.fresh inp.proof = some U) :
    k.lane.scheme.Accepts (rel).running ⟨inp.iteration,inp.z0,inp.zi,some ⟨inp.running,inp.fresh,inp.proof,W⟩⟩ ↔
      (rel).running inp.iteration U W := by
  constructor
  · rintro ⟨_,_,V,found,valid⟩
    cases Option.some.inj (verify.symm.trans found)
    exact valid
  · exact fun h => ⟨pos,digest,U,verify,h⟩


theorem restart (root : Claim k.lane.types k.lane.types.RunningWitness) (x y : HashInput k.lane.types)
    (f : FoldClaim k.lane.types) (W : k.lane.types.RunningWitness) (w : k.lane.types.FreshWitness)
    (source : CheckpointReachedAccumulator.fromOpening k root x y f W w)
    (safe : x.iteration < Params.v1Modulus ∧ y.iteration < Params.v1Modulus)
    (domain : (spongePair k.lane x y).domain = .accumulator) (later : 2 ≤ x.iteration) :
    let child := predecessor k W w
    0 < child.steps ∧ child.steps < root.steps ∧
    ((x.running.cm = y.running.cm ∧ rowSum k y.running W = y.running.e) ↔
      k.lane.scheme.Accepts (rel).running child) := by
  intro child
  have same : k.lane.stateElems x = k.lane.stateElems y := by
    by_contra diff; rw [spongePair,ite_eq_right diff] at domain; cases domain
  obtain ⟨keys,counts,_,_,_⟩ := k.lane.stateElems_eq safe.1 safe.2 same
  obtain ⟨_,bound,key,_,run,folds,_,opened,next,_⟩ := source
  let inp := ((rel).read w).1
  let out := ((rel).read w).2
  rw [next] at keys counts
  change x.iteration = inp.iteration + 1 at counts
  change x.key = inp.key at keys
  have step := (ReachableTerminal.circuit k.app (List.ofFn k.seed) f.fresh w opened.2).1
  change k.lane.scheme.Transition inp out at step
  have pos : 0 < inp.iteration := Nat.lt_of_succ_lt_succ (later.trans_eq counts)
  obtain ⟨zero,_,_⟩ | ⟨_,hash,verify⟩ := step.2.2.2
  · exact (Nat.ne_of_gt pos zero).elim
  have keyEq := keys.symm.trans key
  rw [keyEq] at verify
  have digest : k.lane.scheme.out inp.fresh = k.lane.scheme.hash ⟨k.lane.scheme.key,inp.iteration,inp.z0,inp.zi,inp.running⟩ := by
    simpa only [Input.prior,keyEq] using hash
  have count : f.folds = inp.iteration := Nat.succ.inj (folds.trans counts)
  change y = inp.next out at next
  have right := congrArg (fun h : HashInput k.lane.types => h.running) next
  change y.running = out.runningNext at right
  have left : (rel).running inp.iteration x.running W := by rw [←count,run]; exact opened.1
  have eqn := transfer k inp.iteration x.running y.running W left
  have pred := accepts_predecessor k inp out.runningNext W pos digest verify
  have matchU : (rel).running inp.iteration y.running W ↔ (rel).running inp.iteration out.runningNext W := by rw [right]
  have ok : (x.running.cm = y.running.cm ∧ rowSum k y.running W = y.running.e) ↔
      k.lane.scheme.Accepts (rel).running child := eqn.symm.trans (matchU.trans pred.symm)
  refine ⟨pos,?_,ok⟩
  exact Nat.lt_of_succ_le (counts.symm.le.trans bound)

theorem read_predecessor (W : k.lane.types.RunningWitness) (w : k.lane.types.FreshWitness)
    (extent : CheckpointCollisionPrefix.liveWitness k W = W) (count : (predecessor k W w).steps < 2^32) :
    let inp := ((rel).read w).1
    let s := CheckpointCollisionPrefix.submission k inp W
    s.read k.seed = some (predecessor k W w) := by
  intro inp s
  apply (Kind14History.read_iff s k.seed _).mpr
  have rep : Kind14Verifier.Represents k.lane (by decide) (Kind14Verifier.liveWidth k) s.file
      (some (CheckpointCollisionPrefix.proof k inp W)) := ⟨rfl,fun i hi => ite_eq_right (Nat.not_lt_of_ge hi)⟩
  have same : CheckpointCollisionPrefix.proof k inp W = ⟨inp.running,inp.fresh,inp.proof,W⟩ := by
    unfold CheckpointCollisionPrefix.proof; rw [extent]
  rw [same] at rep
  exact ⟨Nat.mod_eq_of_lt count,rfl,rfl,rep⟩

theorem original_read (z : Seed) (A : CheckpointChosenApplication.Raw) (v : Kind14Arguments.Arguments)
    (s : Submission) (c : Claim (s.key z).lane.types (s.key z).lane.types.RunningWitness)
    (raw : Kind14Arguments.encoding.decode (A.run CheckpointDeployedWorld.world) = some v)
    (checked : v.check = some s) (read : s.read z = some c) :
    let k := s.key z
    CheckpointClearHistory.original k (CheckpointClearFileProducer.producer k (CheckpointChosenApplication.replay A v))
      CheckpointDeployedWorld.world = c := by
  intro k
  have fixed := CheckpointChosenApplication.same_submission v s checked
  rw [CheckpointClearFileProducer.original_claim,CheckpointChosenApplication.replay_value k A v raw]
  change ((CheckpointClearFileProducer.submission s.app (CheckpointChosenApplication.args v)).read z).getD _ = _
  have fields := congrArg (fun r : Submission => (⟨r.steps,r.start,r.finish,r.file⟩ : CheckpointClearFileProducer.Arguments)) fixed
  change CheckpointChosenApplication.args v = _ at fields
  rw [fields]
  change (s.read z).getD _ = c
  rw [read]; rfl

def eligible (z : Seed) (bytes : List Bool) : Prop :=
  ∃ (s : Submission) (c : Claim (s.key z).lane.types (s.key z).lane.types.RunningWitness),
    Kind14Arguments.decode bytes = some s ∧ s.read z = some c ∧ c.steps ≤ 64 ∧
    (s.key z).lane.scheme.Accepts (s.app.relation (List.ofFn z)).running c

def ready (z : Seed) (bytes : List Bool) : Prop :=
  ∃ (s : Submission) (c : Claim (s.key z).lane.types (s.key z).lane.types.RunningWitness),
    Kind14Arguments.decode bytes = some s ∧ s.read z = some c ∧ c.steps ≤ 64 ∧
    (s.key z).lane.scheme.Accepts (s.app.relation (List.ofFn z)).running c ∧ ¬Kind14Work.hasRun s z

theorem eligible_read (z : Seed) (bytes : List Bool) (s : Submission)
    (c : Claim (s.key z).lane.types (s.key z).lane.types.RunningWitness)
    (decoded : Kind14Arguments.decode bytes = some s) (read : s.read z = some c) (depth : c.steps ≤ 64) :
    eligible z bytes ↔ (s.key z).lane.scheme.Accepts (s.app.relation (List.ofFn z)).running c := by
  constructor
  · rintro ⟨r,b,hr,hb,_,ok⟩
    cases Option.some.inj (decoded.symm.trans hr)
    cases Option.some.inj (read.symm.trans hb)
    exact ok
  · exact fun ok => ⟨s,c,decoded,read,depth,ok⟩

end ProtogaLattice.Exec.IVC.CheckpointInnerPrefix
