import ProtogaLattice.Proofs.History.Checkpoint.Replay.Round.PrefixMatch

/-! # Adaptive returns at the original stacking query -/

namespace ProtogaLattice.Exec.IVC.CheckpointAdaptiveStack
open CheckpointOriginalStack
open LaneCost Protocols.IVC AdaptiveFoldGame HistoryFoldCollision CheckpointPermutation CheckpointOriginalInitial
  CheckpointRoundOrder HistoryAddressPrefixes CheckpointInitialBlock CheckpointTargetCheck
attribute [local instance] Circuit.fact_nonSquare_v1
attribute [local irreducible] Params.v1Modulus Kind14RetryProgram.keyWords digest
open scoped Classical BigOperators
theorem same_stack_data (k : KeyInput) (g f : FoldClaim k.lane.types) (q : Equiv.Perm Block)
    (st : fileStatement k.app (List.ofFn k.seed) g = fileStatement k.app (List.ofFn k.seed) f)
    (ops : stackingPrefix k g q = stackingPrefix k f q) :
    g.proof.v1 = f.proof.v1 ∧ g.proof.v0 = f.proof.v0 ∧
    (verifierChallenges k g q).βlo = (verifierChallenges k f q).βlo ∧
    (verifierChallenges k g q).ρ = (verifierChallenges k f q).ρ ∧
    (verifierChallenges k g q).lam = (verifierChallenges k f q).lam := by
  have acc := congrArg (fun s => s.acc) st
  change g.running = f.running at acc
  have base : statementOps k g q = statementOps k f q := by simp only [statementOps,statement,st,acc]
  let pre (t : FoldClaim k.lane.types) := statementOps k t q ++ roundSuffix k t
  have eq := CheckpointValueAddress.unpack (pre g) (pre f) g.proof.v1 g.proof.v0 f.proof.v1 f.proof.v0
    (by simpa only [CheckpointValueAddress.appendValues,pre,stackingPrefix,StackProof.valueBytes,List.append_assoc,List.cons_append,List.nil_append] using
      congrArg (· ++ [squeeze "sum/lambda" kindE 3]) ops)
  have r : roundSuffix k g = roundSuffix k f := by
    have eqp := eq.1
    simpa only [pre,base,List.append_right_inj] using eqp
  have ms : g.proof.roundBytes = f.proof.roundBytes := by
    let top := [reqα,reqβ,reqγ]
    change CheckpointRound.extend top g.proof.roundBytes = CheckpointRound.extend top f.proof.roundBytes at r
    simpa only [CheckpointRound.messages,List.append_right_inj] using congrArg HistoryCheckpointBytes.absorbed r
  refine ⟨eq.2.1,eq.2.2,?_,?_,?_⟩
  · simp only [verifierChallenges,laneChallenges,st,acc]
  · simp only [verifierChallenges,laneChallenges,st,acc,ms]
  · simp only [stacking_reply,stackingState,ops]

open CheckpointFileSchedule in
theorem values_schedule (k : KeyInput) (f g : FoldClaim k.lane.types) :
    let tail := fun t : FoldClaim k.lane.types => roundSuffix k t ++ [absorb "sum/values" t.proof.valueBytes]
    List.Forall₂ Aligned (tail f) (tail g) := by
  intro tail
  apply List.rel_append
  · apply List.rel_append
    · exact .cons (squeeze_aligned ..) (.cons (squeeze_aligned ..) (.cons (squeeze_aligned ..) .nil))
    · simp only [List.flatMap_def,StackProof.roundBytes,List.map_append,List.flatten_append]
      exact List.rel_append (List.rel_flatten (paired_rounds _ _)) (List.rel_flatten (paired_rounds _ _))
  · exact .cons (absorb_aligned _ (append_encoded (round_encoded _ _) (round_encoded _ _))) .nil

open CheckpointFileSchedule in
theorem same_physical_prefix (k : KeyInput) (g f : FoldClaim k.lane.types) (q : Equiv.Perm Block)
    (hg : g.folds < 64) (hf : f.folds < 64)
    (h : List (Block × Block)) (unique : RoK.ChainsUnique {Duplex.rootOf (tag k.app (List.ofFn k.seed))} h)
    (left : ∀ e ∈ (stackingCalls k g q).trace q, e ∈ h) (right : ∀ e ∈ (stackingCalls k f q).trace q, e ∈ h)
    (address : (stackingState k g q).block = (stackingState k f q).block) :
    stackingPrefix k g q = stackingPrefix k f q := by
  apply CheckpointRoundPrefixMatch.aligned_at_address _ _ _ _ _ _ unique _ left right address
  simp only [stackingPrefix,List.append_assoc]
  exact List.rel_append (CheckpointRoundPrefixMatch.statement_paired k g f q q hg hf) (values_schedule k g f)

open CheckpointValueMix CheckpointOriginalSite CheckpointFinalBlock CheckpointSetupProjection

def Match (k : KeyInput) (f g : FoldClaim k.lane.types) (p q : Equiv.Perm Block)
    (bytes : List Bool) (allowance total : ℕ) : Prop :=
  readFold k.seed bytes = some ⟨k,g⟩ ∧
  (CheckpointOriginalVerifier.inspect k.seed bytes allowance total).run q = true ∧
  fileStatement k.app (List.ofFn k.seed) g = fileStatement k.app (List.ofFn k.seed) f ∧
  stackingPrefix k g q = stackingPrefix k f p

def PhysicalMatch (k : KeyInput) (f g : FoldClaim k.lane.types) (q : Equiv.Perm Block)
    (h : List (Block × Block)) (bytes : List Bool) (allowance total : ℕ) : Prop :=
  readFold k.seed bytes = some ⟨k,g⟩ ∧
  (CheckpointOriginalVerifier.inspect k.seed bytes allowance total).run q = true ∧
  fileStatement k.app (List.ofFn k.seed) g = fileStatement k.app (List.ofFn k.seed) f ∧
  (stackingState k g q).block = (stackingState k f q).block ∧
  RoK.ChainsUnique {Duplex.rootOf (tag k.app (List.ofFn k.seed))} h ∧
  (∀ e ∈ (stackingCalls k g q).trace q, e ∈ h) ∧ (∀ e ∈ (stackingCalls k f q).trace q, e ∈ h)

def Exposes (k : KeyInput) (f : FoldClaim k.lane.types) (p q : Equiv.Perm Block)
    (bytes : List Bool) (allowance total : ℕ) (side : Bool) : Prop :=
  ∃ g, Match k f g p q bytes allowance total ∧
    (Report k f.witness g.witness ∨ ∃ i, candidateRow k g q side i ≠ 0)

private theorem quiet_mix (k : KeyInput) (f g : FoldClaim k.lane.types) (q : Equiv.Perm Block)
    (bytes : List Bool) (allowance total : ℕ)
    (read : readFold k.seed bytes = some ⟨k,g⟩) (pass : (CheckpointOriginalVerifier.inspect k.seed bytes allowance total).run q = true)
    (st : fileStatement k.app (List.ofFn k.seed) g = fileStatement k.app (List.ofFn k.seed) f)
    (ops : stackingPrefix k g q = stackingPrefix k f q) (w : f.witness = g.witness)
    (side : Bool) (zero : ∀ i, candidateRow k g q side i = 0) :
    let lam := (verifierChallenges k f q).lam
    mix k.app (List.ofFn k.seed) lam (if side then f.proof.v1 else f.proof.v0) =
      mix k.app (List.ofFn k.seed) lam (sideReadings k f q side) := by
  obtain ⟨v1,v0,beta,rho,lam⟩ := same_stack_data k g f q st ops
  have acc : g.running = f.running := congrArg (fun s => s.acc) st
  simpa only [sideReadings,candidateReadings,v1,v0,beta,rho,lam,acc,←w] using
    checked_side_mix k g q (checked_fold k g bytes q allowance total read pass) side zero

theorem exposes_or_root (k : KeyInput) (f g : FoldClaim k.lane.types) (p q : Equiv.Perm Block)
    (orig bytes : List Bool) (allowance total : ℕ) (side : Bool) (zero : f.fresh.1 = 0)
    (anchor : ReturnsOpening k f f.witness allowance (CheckpointOriginalChallenge.site k f p) orig p)
    (parsed : readFold k.seed bytes = some ⟨k,g⟩) (checked : (CheckpointOriginalVerifier.inspect k.seed bytes allowance total).run q = true)
    (st : fileStatement k.app (List.ofFn k.seed) g = fileStatement k.app (List.ofFn k.seed) f)
    (localOps : stackingPrefix k g q = stackingPrefix k f q) (kept : stackingPrefix k f q = stackingPrefix k f p) :
    Exposes k f p q bytes allowance total side ∨
      mix k.app (List.ofFn k.seed) (verifierChallenges k f q).lam (if side then f.proof.v1 else f.proof.v0) =
        mix k.app (List.ofFn k.seed) (verifierChallenges k f q).lam (sideReadings k f q side) := by
  by_cases yes : Exposes k f p q bytes allowance total side
  · exact .inl yes
  have no := fun e => yes ⟨g,⟨parsed,checked,st,localOps.trans kept⟩,e⟩
  have same := (matching_witness k f g f.witness zero allowance _ _ p anchor bytes allowance total q parsed checked st).resolve_right
    (fun r => no (.inl r))
  exact .inr (quiet_mix k f g q bytes allowance total parsed checked st localOps same side
    (fun i => Classical.not_not.mp fun ne => no (.inr ⟨i,ne⟩)))

open Kind14History CheckpointFullOutput CheckpointChainOrigin RoK SelectedCheckpoint PermQuery CheckpointOriginalFoldTrace Finset in
set_option maxRecDepth 8192 in
theorem replay_rows (h : CheckpointInitialWalk.History) (z : Seed) (A : Producer) (allowance total : ℕ)
    (p : CheckpointInitialAverage.Worlds h) (s : Kind14History.Submission) (c : Claim (s.key z).lane.types (s.key z).lane.types.RunningWitness)
    (proof : FinalProof (s.key z).lane.types (s.key z).lane.types.RunningWitness)
    (pass : (CheckpointOriginalFoldTrace.inspect z (A.run (answer p.val)) allowance).run p.val = true)
    (decoded : Kind14Arguments.decode (A.run (answer p.val)) = some s) (read : s.read z = some c) (has : c.proof = some proof)
    (stable : ∀ src, ¬ CheckpointOriginalDigest.Changed src h z A allowance p.val) (side : Bool) :
    let k := s.key z
    let f := CheckpointOriginalFoldTrace.input k c.steps proof
    let x := (stackingState k f p.val).block
    let claimed := if side then f.proof.v1 else f.proof.v0
    f.fresh.1 = 0 → claimed ≠ sideReadings k f p.val side →
    (foldTrace k f (CheckpointComputeTrace.finalSuffix k f) p.val).Sublist (newForward h (A.trace (answer p.val))) →
    ∀ cp, (SelectedCheckpoint.inspect x A h).run (answer p.val) = .found cp → cp.before.length < Params.v1Modulus^16 →
      let bytes := fun q : Completion cp.before => (cp.next (q.val x)).run (answer q.val)
      (𝔼 q, if Exposes k f p.val q.val (bytes q) allowance total side then (0:ℝ) else 1) ≤
        (𝔼 q, if ∃ g, PhysicalMatch k f g q.val cp.before (bytes q) allowance total then (0:ℝ) else 1) +
          CheckpointLambdaUniform.rootLoss cp.before.length := by
  intro k f x claimed zero different ordered cp found room bytes
  have logged := recorded_before h A k f p.val ordered cp found
  have rate := recorded_stacking_root h z A allowance p s c proof pass decoded read has stable side different cp found logged room
  refine le_trans ?_ (add_le_add_right rate _)
  rw [←Finset.expect_add_distrib]
  apply Finset.expect_le_expect
  intro q _
  by_cases yes : Exposes k f p.val q.val (bytes q) allowance total side
  · rw [ite_eq_left yes]; split_ifs <;> norm_num
  rw [ite_eq_right yes]
  split
  next hit =>
    obtain ⟨g,m⟩ := hit
    obtain ⟨parsed,checked,st,address,unique,left,right⟩ := m
    obtain ⟨_,_,strict,_⟩ := CheckpointOriginalChallenge.verified z _ s c proof decoded read has p.val allowance pass
    have depth : c.steps ≤ 64 := strict.1
    have hf : f.folds < 64 := show c.steps - 1 < 64 by omega
    have idx : g.folds = f.folds := congrArg (fun a => a.index) st
    have localOps := same_physical_prefix k g f q.val (idx ▸ hf) hf cp.before unique left right address
    have ops := (stacking_replay h z A allowance p.val s c proof pass decoded read has stable cp found logged q.val q.property).1
    have anchor : ReturnsOpening k f f.witness allowance (CheckpointOriginalChallenge.site k f p.val) (A.run (answer p.val)) p.val :=
      ⟨pass,s,c,proof,decoded,read,has,rfl,rfl,rfl,rfl,rfl⟩
    have mixEq := (exposes_or_root k f g p.val q.val _ _ allowance total side zero anchor parsed checked st localOps ops).resolve_left yes
    rw [ite_eq_left mixEq]; norm_num
  next => split_ifs <;> norm_num

end ProtogaLattice.Exec.IVC.CheckpointAdaptiveStack
