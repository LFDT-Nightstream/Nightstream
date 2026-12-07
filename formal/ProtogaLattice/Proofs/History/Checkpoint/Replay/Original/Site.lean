import ProtogaLattice.Proofs.History.Checkpoint.Replay.Original.Digest
import ProtogaLattice.Proofs.History.Checkpoint.Replay.Zero.Fresh
/-! # Replaying the original producer at the final fold challenge -/

namespace ProtogaLattice.Exec.IVC.CheckpointOriginalSite
open CheckpointPermutation CheckpointPresetReturn CheckpointChainOrigin RoK PermQuery SelectedCheckpoint
open scoped Classical
private theorem length_known (t : Trace) (start : History) : (known start t).length = start.length + t.length := by
  induction t generalizing start with
  | nil => simp [known]
  | cons e es ih =>
    change (known (reveal e.1 e.2 :: start) es).length = _
    rw [ih]; simp only [List.length_cons]; omega

theorem cut {α : Type} (h : History) (p : Equiv.Perm Block) (x : Block) (A : Program Block α)
    (s : Site Block α) (found : (inspect x A h).run (answer p) = .found s) :
    ∃ pre rest, A.trace (answer p) = pre ++ (.inl x,p x)::rest ∧ s.before = known h pre ∧ x ∉ s.before.map Prod.fst := by
  unfold inspect at found
  split at found
  · contradiction
  · rename_i fresh
    induction A generalizing h with
    | pure => contradiction
    | query t next ih =>
      cases t with
      | inl y =>
        by_cases eq : y = x
        · subst y
          simp only [locate,ite_true,OracleComp.run_pure',Result.found.injEq] at found
          subst s
          exact ⟨[],_,rfl,rfl,fresh⟩
        · simp only [locate,ite_eq_right eq,OracleComp.run,answer] at found
          have old : x ∉ ((y,p y)::h).map Prod.fst := by simp [Ne.symm eq,fresh]
          obtain ⟨pre,rest,t,hist,unseen⟩ := ih (p y) _ old found
          exact ⟨(.inl y,p y)::pre,rest,congrArg (List.cons ((Sum.inl y : PermQuery Block),p y)) t,hist,unseen⟩
      | inr b =>
        simp only [locate,OracleComp.run] at found
        by_cases ne : answer p (.inr b) = x
        · rw [ite_eq_left ne] at found; contradiction
        · rw [ite_eq_right ne] at found
          change p.symm b ≠ x at ne
          have old : x ∉ ((p.symm b,b)::h).map Prod.fst := by simp [Ne.symm ne,fresh]
          obtain ⟨pre,rest,t,hist,unseen⟩ := ih (p.symm b) _ old found
          exact ⟨(.inr b,p.symm b)::pre,rest,congrArg (List.cons ((Sum.inr b : PermQuery Block),p.symm b)) t,hist,unseen⟩

theorem earlier (h : History) (pre rest : Trace) (prior : History) (x b : Block)
    (fresh : x ∉ (known h pre).map Prod.fst)
    (ordered : (prior++[(x,b)]).Sublist (newForward h (pre ++ (.inl x,b)::rest))) :
    prior.Sublist (newForward h pre) := by
  let cut := pre ++ [(.inl x,b)]
  have haveX : x ∈ (known h cut).map Prod.fst := by
    rw [show known h cut = (x,b)::known h pre from by dsimp only [cut]; rw [known_append]; rfl]
    exact List.mem_cons_self
  have all := CheckpointOriginalOwner.owned_prefix h cut rest prior (x,b) (by simpa [cut] using ordered) haveX
  dsimp only [cut] at all
  rw [CheckpointOriginalOwner.fresh_append] at all
  have single : newForward (known h pre) [(.inl x,b)] = [(x,b)] := by simp [newForward,Known,fresh]
  rw [single] at all
  exact (List.append_sublist_append_right _).mp all
open Math LaneCost Protocols.IVC AdaptiveFoldGame HistoryFoldCollision CheckpointOriginalChallenge
  CheckpointSetupProjection CheckpointTargetCheck CheckpointFinalBlock
open Kind14History CheckpointOriginalFoldTrace CheckpointDigestTiming CheckpointOriginalOwner Finset
attribute [local irreducible] CheckpointOriginalFoldTrace.input CheckpointOriginalFoldTrace.inspect CheckpointOriginalDigest.Changed foldTrace newForward known site CheckpointDigestPrefix.computation Kind14Arguments.decode
set_option maxRecDepth 8192 in
theorem same_site (h : History) (z : Seed) (A : Producer) (allowance : ℕ) (p : Equiv.Perm Block)
    (s : Submission) (c : Claim (s.key z).lane.types (s.key z).lane.types.RunningWitness)
    (proof : FinalProof (s.key z).lane.types (s.key z).lane.types.RunningWitness)
    (pass : (CheckpointOriginalFoldTrace.inspect z (A.run (answer p)) allowance).run p = true)
    (decoded : Kind14Arguments.decode (A.run (answer p)) = some s) (read : s.read z = some c) (has : c.proof = some proof)
    (stable : ∀ src, ¬ CheckpointOriginalDigest.Changed src h z A allowance p) :
    let k := s.key z
    let f := CheckpointOriginalFoldTrace.input k c.steps proof
    let x := site k f p
    (foldTrace k f (CheckpointComputeTrace.finalSuffix k f) p).Sublist (newForward h (A.trace (answer p))) →
    ∀ cp, (SelectedCheckpoint.inspect x A h).run (answer p) = .found cp →
      ∀ q : Equiv.Perm Block, RoK.Agrees q cp.before → site k f q = x := by
  intro k f x ordered cp found q kept
  obtain ⟨pr,rest,split,hist,fresh⟩ := cut h p x A cp found
  let prior := (beforeCalls k f p).trace p
  obtain ⟨eqTrace,a,first⟩ := final_trace_parts k f p
  have sub : (prior ++ [(x,p x)]).Sublist (newForward h (pr ++ (.inl x,p x)::rest)) := by
    rwa [eqTrace,split] at ordered
  have earlierCalls := earlier h pr rest prior x (p x) (hist ▸ fresh) sub
  have mem : (a,p a) ∈ prior := by
    change prior.head? = some (a,p a) at first
    cases e : prior with
    | nil => simp [e] at first
    | cons b bs => simp [e] at first; exact List.mem_cons.mpr (.inl first.symm)
  have old : a ∈ dom (known h pr) := List.mem_toFinset.mpr (List.mem_map.mpr
    ⟨_,CheckpointDigestPrefix.forward_known _ _ _ (earlierCalls.subset mem),rfl⟩)
  have head : (foldTrace k f (CheckpointComputeTrace.finalSuffix k f) p).head? = some (a,p a) := by
    rw [eqTrace,List.head?_append]; simp only [first,Option.some_or]
  have fixed (src : DigestSource) : (CheckpointDigestPrefix.computation src k f).run q =
      (CheckpointDigestPrefix.computation src k f).run p := by
    by_contra ne
    apply stable src
    unfold CheckpointOriginalDigest.Changed
    exact ⟨pass,s,c,proof,decoded,read,has,pr,_,a,q,split,head,old,hist ▸ kept,ne⟩
  have keyEq : (Kind14RetryProgram.keyWords k).run q = (Kind14RetryProgram.keyWords k).run p := by
    simp only [Kind14RetryProgram.keyWords,RoK.OracleComp.run_map]
    have hs := fixed .setup
    simp only [CheckpointDigestPrefix.computation,CheckpointDigestPrefix.root,CheckpointDigestPrefix.words] at hs
    rw [hs]
  have digestEq : (digest f.running).run q = (digest f.running).run p := by
    simpa only [CheckpointDigestPrefix.computation,CheckpointDigestPrefix.root,CheckpointDigestPrefix.words,digest] using fixed .running
  have preEq : pre k f q = pre k f p := by simp only [pre,keyEq,digestEq]
  change site k f q = site k f p
  unfold site
  rw [preEq]
  exact CheckpointFinalBlock.replay_input p _ _ _ q (fun e he =>
    kept e (hist.symm ▸ CheckpointDigestPrefix.forward_known _ _ _ (earlierCalls.subset he)))

open CheckpointFullOutput
open scoped BigOperators

def ReturnsOpening (k : KeyInput) (f : FoldClaim k.lane.types) (w : k.lane.types.RunningWitness)
    (allowance : ℕ) (x : Block) (bs : List Bool) (p : Equiv.Perm Block) : Prop :=
  (CheckpointOriginalFoldTrace.inspect k.seed bs allowance).run p = true ∧
    ∃ (s : Submission) (c : Claim (s.key k.seed).lane.types (s.key k.seed).lane.types.RunningWitness)
      (r : FinalProof (s.key k.seed).lane.types (s.key k.seed).lane.types.RunningWitness),
      Kind14Arguments.decode bs = some s ∧ s.read k.seed = some c ∧ c.proof = some r ∧
      s.app = k.app ∧ r.running.cm = f.running.cm ∧ r.fresh.1 = f.fresh.1 ∧ r.decider = w ∧
      site (s.key k.seed) (CheckpointOriginalFoldTrace.input (s.key k.seed) c.steps r) p = x

set_option maxRecDepth 8192 in
theorem opening_bounded (k : KeyInput) (f : FoldClaim k.lane.types) (w : k.lane.types.RunningWitness)
    (allowance : ℕ) (x : Block) (bs : List Bool) (p : Equiv.Perm Block)
    (returned : ReturnsOpening k f w allowance x bs p) :
    HistoryAdaptiveFork.ChosenFile.Bounded k.app (List.ofFn k.seed) f (CheckpointSavedPair.leaf k (finalWords (p x)) w) := by
  obtain ⟨pass,s,c,r,dec,read,has,app,cm,fresh,same,atSite⟩ := returned
  obtain ⟨z,a⟩ := k
  dsimp only at app
  subst a
  have pred := CheckpointOriginalChallenge.bounded z bs s c r dec read has p allowance pass
  dsimp only at pred
  rw [atSite] at pred
  obtain ⟨inC,eq,small⟩ := pred
  refine ⟨inC,?_,?_⟩
  · simp only [CheckpointOriginalFoldTrace.input] at eq
    rw [cm,fresh] at eq
    subst w
    exact eq
  · subst w; exact small

set_option maxRecDepth 8192 in
theorem opening_predicts (k : KeyInput) (f : FoldClaim k.lane.types) (w : k.lane.types.RunningWitness)
    (allowance : ℕ) (x : Block) (bs : List Bool) (p : Equiv.Perm Block) (nz : f.fresh.1 ≠ 0)
    (returned : ReturnsOpening k f w allowance x bs p) :
    CheckpointSavedPrediction.predicts k (f,w) (finalWords (p x)) :=
  ⟨nz,opening_bounded k f w allowance x bs p returned⟩

theorem matching_challenge (k : KeyInput) (f : FoldClaim k.lane.types) (w : k.lane.types.RunningWitness)
    (allowance : ℕ) (x : Block) (bs bs' : List Bool) (p q : Equiv.Perm Block) (live : f.fresh.1 ≠ 0)
    (original : ReturnsOpening k f w allowance x bs p) (alternate : ReturnsOpening k f w allowance x bs' q) :
    CheckpointFinalEntry.decode (finalWords (p x)) = CheckpointFinalEntry.decode (finalWords (q x)) := by
  have first := opening_predicts k f w allowance x bs p live original
  have second := opening_predicts k f w allowance x bs' q live alternate
  exact RqC.toRq_injective (CheckpointSavedPair.fixed_vector_challenge k _ _ first.2 second.2 rfl live)

theorem equal_witness_distinct_challenges (k : KeyInput) (f : FoldClaim k.lane.types) (W : k.lane.types.RunningWitness)
    (allowance : ℕ) (x : Block) (bs bs' : List Bool) (p q : Equiv.Perm Block)
    (original : ReturnsOpening k f W allowance x bs p) (alternate : ReturnsOpening k f W allowance x bs' q)
    (distinct : CheckpointFinalEntry.decode (finalWords (p x)) ≠ CheckpointFinalEntry.decode (finalWords (q x))) :
    f.fresh.1 = 0 ∧ ∀ w, (k.app.relation (List.ofFn k.seed)).fresh f.fresh w →
      keySolutionWins 17 (2^19) Params.v1.chainMSIS (List.ofFn k.seed) (seedBits (RqC.encodeVec w)) := by
  have zero : f.fresh.1 = 0 := by
    by_contra live
    exact distinct (matching_challenge k f W allowance x bs bs' p q live original alternate)
  exact ⟨zero, fun w opened => CheckpointZeroFresh.kernel_of_opening k.app _ f.fresh w zero opened⟩

theorem zero_fresh_bounded (k : KeyInput) (f : FoldClaim k.lane.types) (W V : k.lane.types.RunningWitness)
    (a b : CheckpointFinalBlock.Words) (zero : f.fresh.1 = 0)
    (left : HistoryAdaptiveFork.ChosenFile.Bounded k.app (List.ofFn k.seed) f (CheckpointSavedPair.leaf k a W))
    (right : HistoryAdaptiveFork.ChosenFile.Bounded k.app (List.ofFn k.seed) f (CheckpointSavedPair.leaf k b V)) :
    W = V ∨ keySolutionWins 17 (2^19) Params.v1.chainMSIS (List.ofFn k.seed)
      (seedBits (RqC.encodeVec (fun j => W j - V j))) := by
  by_cases same : W = V
  · exact .inl same
  · apply Or.inr (CheckpointPrefixOpening.difference k W V 16384 16384 left.2.2 right.2.2 (by decide) _ same)
    have noFresh : (fun i => RqC.toRq (f.fresh.1 i)) = 0 := by
      rw [zero]
      exact funext fun _ => RqC.toRq_zero
    have first := left.2.1
    have second := right.2.1
    rw [noFresh,smul_zero,add_zero] at first second
    exact first.trans second.symm

theorem zero_fresh_return (k : KeyInput) (f : FoldClaim k.lane.types) (W V : k.lane.types.RunningWitness)
    (allowance otherAllowance : ℕ) (x y : Block) (bs bs' : List Bool) (p q : Equiv.Perm Block) (zero : f.fresh.1 = 0)
    (original : ReturnsOpening k f W allowance x bs p) (alternate : ReturnsOpening k f V otherAllowance y bs' q) :
    W = V ∨ keySolutionWins 17 (2^19) Params.v1.chainMSIS (List.ofFn k.seed)
      (seedBits (RqC.encodeVec (fun j => W j - V j))) := by
  exact zero_fresh_bounded k f W V _ _ zero (opening_bounded k f W allowance x bs p original)
    (opening_bounded k f V otherAllowance y bs' q alternate)

theorem commitments_of_bounded (k : KeyInput) (f : FoldClaim k.lane.types) (W : k.lane.types.RunningWitness)
    (a b : CheckpointFinalBlock.Words)
    (left : HistoryAdaptiveFork.ChosenFile.Bounded k.app (List.ofFn k.seed) f (CheckpointSavedPair.leaf k a W))
    (right : HistoryAdaptiveFork.ChosenFile.Bounded k.app (List.ofFn k.seed) f (CheckpointSavedPair.leaf k b W))
    (distinct : CheckpointFinalEntry.decode a ≠ CheckpointFinalEntry.decode b) :
    f.fresh.1 = 0 ∧ (k.lane.key.map RqC.toRq).mulVec (fun j => RqC.toRq (W j)) = (fun i => (f.running.cm i).toRq) := by
  have zero : f.fresh.1 = 0 := by
    by_contra live
    exact distinct (RqC.toRq_injective (CheckpointSavedPair.fixed_vector_challenge k _ _ left right rfl live))
  have noFresh : (fun i => RqC.toRq (f.fresh.1 i)) = 0 := by
    rw [zero]
    exact funext fun _ => RqC.toRq_zero
  have opened := left.2.1
  rw [noFresh,smul_zero,add_zero] at opened
  exact ⟨zero,opened⟩

theorem equal_witness_commitments (k : KeyInput) (f : FoldClaim k.lane.types) (W : k.lane.types.RunningWitness)
    (allowance alternateAllowance : ℕ) (x x' : Block) (bs bs' : List Bool) (p q : Equiv.Perm Block)
    (original : ReturnsOpening k f W allowance x bs p) (alternate : ReturnsOpening k f W alternateAllowance x' bs' q)
    (distinct : CheckpointFinalEntry.decode (finalWords (p x)) ≠ CheckpointFinalEntry.decode (finalWords (q x'))) :
    f.fresh.1 = 0 ∧
      (k.lane.key.map RqC.toRq).mulVec (fun j => RqC.toRq (W j)) = (fun i => (f.running.cm i).toRq) := by
  exact commitments_of_bounded k f W _ _ (opening_bounded k f W allowance x bs p original)
    (opening_bounded k f W alternateAllowance x' bs' q alternate) distinct

theorem equal_witness_candidate (k : KeyInput) (f : FoldClaim k.lane.types) (W : k.lane.types.RunningWitness)
    (allowance alternateAllowance : ℕ) (x x' : Block) (bs bs' : List Bool) (p q : Equiv.Perm Block)
    (original : ReturnsOpening k f W allowance x bs p) (alternate : ReturnsOpening k f W alternateAllowance x' bs' q)
    (distinct : CheckpointFinalEntry.decode (finalWords (p x)) ≠ CheckpointFinalEntry.decode (finalWords (q x'))) :
    let l := CheckpointSavedPair.leaf k (finalWords (p x)) W
    let r := CheckpointSavedPair.leaf k (finalWords (q x')) W
    (k.lane.key.map RqC.toRq).mulVec l.2 = (fun i => (f.running.cm i).toRq) ∧
      ¬ CheckpointPairValidity.Valid k.app (List.ofFn k.seed) f (CheckpointPredecessor.candidate l r) ∧
      ∀ V otherAllowance y bytes t, ReturnsOpening k f V otherAllowance y bytes t → W ≠ V →
        keySolutionWins 17 (2^19) Params.v1.chainMSIS (List.ofFn k.seed)
          (seedBits (RqC.encodeVec (fun j => W j - V j))) := by
  intro l r
  obtain ⟨zero,opened⟩ := equal_witness_commitments k f W allowance alternateAllowance x x' bs bs' p q original alternate distinct
  have fixed : CheckpointPredecessor.candidate l r = (l.2,0) := by
    simp only [l,r,CheckpointPredecessor.candidate,interpolate,CheckpointSavedPair.leaf,sub_self,smul_zero,sub_zero]
  refine ⟨opened,fixed ▸ CheckpointZeroFresh.invalid k.app _ f _,?_⟩
  intro V otherAllowance y bytes t hit different
  exact (zero_fresh_return k f W V allowance otherAllowance x y bs bytes p t zero original hit).resolve_left different

noncomputable def repeatedOpeningMass (k : KeyInput) (f : FoldClaim k.lane.types)
    (w : k.lane.types.RunningWitness) (allowance : ℕ) (x : Block) (cp : Site Block (List Bool)) : ℝ :=
  𝔼 q : Completion cp.before, if ReturnsOpening k f w allowance x ((cp.next (q.val x)).run (answer q.val)) q.val then (1:ℝ) else 0

private theorem repeated_opening (k : KeyInput) (f : FoldClaim k.lane.types) (w : k.lane.types.RunningWitness)
    (allowance : ℕ) (x : Block) (cp : Site Block (List Bool)) (live : f.fresh.1 ≠ 0)
    (free : x ∉ cp.before.map Prod.fst) (ref : Completion cp.before) (room : cp.before.length < Params.v1Modulus^16) :
    repeatedOpeningMass k f w allowance x cp ≤ ((1+1/2^171)/5^64) *
      ((Params.v1Modulus:ℝ)^16/(Params.v1Modulus^16-cp.before.length : ℕ)) := by
  apply le_trans _ (CheckpointSavedPrediction.fresh_prediction k (f,w) cp.before ref x free room)
  apply expect_le_expect
  intro q _
  split
  next h => rw [ite_eq_left (opening_predicts k f w allowance x _ q.val live h)]
  next => split <;> norm_num

noncomputable def repeatedFileMass (z : Seed) (bs : List Bool) (allowance : ℕ) (x : Block)
    (cp : Site Block (List Bool)) : ℝ :=
  𝔼 q : Completion cp.before,
    let returned := (cp.next (q.val x)).run (answer q.val)
    if returned = bs ∧ (CheckpointOriginalFoldTrace.inspect z returned allowance).run q.val = true then (1:ℝ) else 0

private theorem repeated_file (z : Seed) (bs : List Bool) (allowance : ℕ) (s : Submission)
    (c : Claim (s.key z).lane.types (s.key z).lane.types.RunningWitness)
    (proof : FinalProof (s.key z).lane.types (s.key z).lane.types.RunningWitness)
    (dec : Kind14Arguments.decode bs = some s) (read : s.read z = some c) (has : c.proof = some proof)
    (nz : proof.fresh.1 ≠ 0) (x : Block) (cp : Site Block (List Bool)) (free : x ∉ cp.before.map Prod.fst)
    (ref : Completion cp.before) (room : cp.before.length < Params.v1Modulus^16)
    (address : ∀ q : Completion cp.before, site (s.key z) (CheckpointOriginalFoldTrace.input (s.key z) c.steps proof) q.val = x) :
    repeatedFileMass z bs allowance x cp ≤ ((1+1/2^171)/5^64) *
      ((Params.v1Modulus:ℝ)^16/(Params.v1Modulus^16-cp.before.length : ℕ)) := by
  let k := s.key z
  let f := CheckpointOriginalFoldTrace.input k c.steps proof
  apply le_trans _ (CheckpointSavedPrediction.fresh_prediction k (f,proof.decider) cp.before ref x free room)
  apply expect_le_expect
  intro q _
  dsimp only
  split
  next hit =>
    obtain ⟨same,pass⟩ := hit
    rw [same] at pass
    have predicted := CheckpointOriginalChallenge.predicts z bs s c proof dec read has q.val allowance pass nz
    dsimp only at predicted
    rw [address q] at predicted
    rw [ite_eq_left predicted]
  next => split <;> norm_num

def MissingReplay (h : History) (z : Seed) (A : Producer) (allowance : ℕ) (p : Equiv.Perm Block) : Prop :=
  let bs := A.run (answer p)
  (CheckpointOriginalFoldTrace.inspect z bs allowance).run p = true ∧
    ∃ (s : Submission) (c : Claim (s.key z).lane.types (s.key z).lane.types.RunningWitness)
      (proof : FinalProof (s.key z).lane.types (s.key z).lane.types.RunningWitness),
      Kind14Arguments.decode bs = some s ∧ s.read z = some c ∧ c.proof = some proof ∧ proof.fresh.1 ≠ 0 ∧
      let k := s.key z
      let f := CheckpointOriginalFoldTrace.input k c.steps proof
      let x := site k f p
      ¬ ∃ cp, (SelectedCheckpoint.inspect x A h).run (answer p) = .found cp ∧
        Agrees p cp.before ∧ x ∉ cp.before.map Prod.fst ∧
        (∀ q : Equiv.Perm Block, Agrees q cp.before →
          site k f q = x ∧ A.run (answer q) = (cp.next (q x)).run (answer q)) ∧
        cp.before.length < Params.v1Modulus^16 ∧
        let atom := ((1+1/2^171)/5^64) * ((Params.v1Modulus:ℝ)^16/(Params.v1Modulus^16-cp.before.length : ℕ))
        repeatedFileMass z bs allowance x cp ≤ atom ∧ repeatedOpeningMass k f proof.decider allowance x cp ≤ atom

theorem missing_cases (h : History) (z : Seed) (A : Producer) (allowance : ℕ) (p : Completion h)
    (room : h.length + (A.trace (answer p.val)).length < Params.v1Modulus^16)
    (miss : MissingReplay h z A allowance p.val) :
    CheckpointOriginalOwner.Missing h z A allowance p.val ∨
      CheckpointOriginalDigest.Changed .setup h z A allowance p.val ∨
      CheckpointOriginalDigest.Changed .running h z A allowance p.val := by
  by_contra! safe
  obtain ⟨pass,s,c,proof,dec,read,has,nonzero,fail⟩ := miss
  let k := s.key z
  let f := CheckpointOriginalFoldTrace.input k c.steps proof
  let x := site k f p.val
  have ready : (foldTrace k f (CheckpointComputeTrace.finalSuffix k f) p.val).Sublist (newForward h (A.trace (answer p.val))) ∧
      ∃ cp, (SelectedCheckpoint.inspect x A h).run (answer p.val) = .found cp := by
    by_contra no
    exact safe.1 ⟨pass,s,c,proof,dec,read,has,nonzero,no⟩
  obtain ⟨order,cp,found⟩ := ready
  have stable (src : DigestSource) : ¬ CheckpointOriginalDigest.Changed src h z A allowance p.val := by
    cases src with
    | setup => exact safe.2.1
    | running => exact safe.2.2
  have same := same_site h z A allowance p.val s c proof pass dec read has stable order cp found
  apply fail
  refine ⟨cp,found,?_⟩
  unfold SelectedCheckpoint.inspect at found
  split at found
  · contradiction
  · rename_i fresh
    obtain ⟨agree,free,replay⟩ := located x A h p.val p.property fresh cp found
    obtain ⟨prior,rest,split,history,_⟩ := cut h p.val x A cp (by simpa [SelectedCheckpoint.inspect,fresh] using found)
    rw [split,List.length_append,List.length_cons] at room
    have space : cp.before.length < Params.v1Modulus^16 := by rw [history,length_known]; omega
    exact ⟨agree,free,(fun q kept => ⟨same q kept,(replay q kept).1⟩),space,
      repeated_file z _ allowance s c proof dec read has nonzero x cp free ⟨p.val,agree⟩ space (fun q => same q.val q.property),
      repeated_opening k f proof.decider allowance x cp (by simpa only [f,CheckpointOriginalFoldTrace.input] using nonzero) free ⟨p.val,agree⟩ space⟩

theorem rate (h : History) (ref : Completion h) (A : Seed → Producer) (queries allowance : ℕ)
    (budget : ∀ z, (A z).QueryBound queries) (room : h.length + queries + (allowance+1) < Params.v1Modulus^16) :
    let n := queries+allowance
    let P := (dom h).card
    let M := Fintype.card Block
    let digestLoss := permEscapeSum (fun i => (2*i+1+CheckpointOriginalDigest.roots.card)*Params.v1Modulus^12) M P n +
      permEscapeSum (fun i => (i+1)*Params.v1Modulus^12) M P n
    (𝔼 z : Seed, 𝔼 p : Completion h, if MissingReplay h z (A z) allowance p.val then (1:ℝ) else 0) ≤
      (((P : ℚ)/2^256 + (permEscapeSum (fun i => (2*i+1+Params.v1Modulus^2)*Params.v1Modulus^12) M P n +
        permEscapeSum (fun _ => P*Params.v1Modulus^12) M P n) : ℚ) : ℝ) +
      (allowance+1 : ℕ) * CheckpointOriginalUnread.atomCost (h.length+queries+(allowance+1)) + 2*(digestLoss : ℝ) := by
  intro n P M digestLoss
  have per (z : Seed) (src : DigestSource) :
      (𝔼 p : Completion h, if CheckpointOriginalDigest.Changed src h z (A z) allowance p.val then (1:ℝ) else 0) ≤ (digestLoss : ℝ) := by
    rw [CheckpointPresetRetry.mass_indicator]
    have bound := (Rat.cast_le (K := ℝ)).mpr (CheckpointOriginalDigest.rate src h ref.val ref.property z (A z) queries allowance (budget z))
    simpa only [Rat.cast_div,Rat.cast_natCast] using bound
  have localBound (z : Seed) :
      (𝔼 p : Completion h, if MissingReplay h z (A z) allowance p.val then (1:ℝ) else 0) ≤
      (𝔼 p : Completion h, if CheckpointOriginalOwner.Missing h z (A z) allowance p.val then (1:ℝ) else 0) + 2*(digestLoss : ℝ) := by
    rw [two_mul,←add_assoc]
    refine le_trans ?_ (add_le_add (add_le_add (le_refl _) (per z .setup)) (per z .running))
    rw [←expect_add_distrib,←expect_add_distrib]
    apply expect_le_expect
    intro p _
    by_cases hit : MissingReplay h z (A z) allowance p.val
    · obtain h | h | h := missing_cases h z (A z) allowance p (by have := trace_bound (answer p.val) (budget z); omega) hit <;> rw [ite_eq_left h] <;> split_ifs <;> norm_num
    · rw [ite_eq_right hit]; split_ifs <;> norm_num
  apply (expect_le_expect (s := univ) (fun z _ => localBound z)).trans
  rw [expect_add_distrib,Fintype.expect_const]
  exact add_le_add_left (CheckpointOriginalOwner.rate h ref A queries allowance budget room) _

end ProtogaLattice.Exec.IVC.CheckpointOriginalSite
