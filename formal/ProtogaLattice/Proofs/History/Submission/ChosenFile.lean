import ProtogaLattice.Proofs.History.Extraction.AdaptiveFork

/-! # Recovering commitments from prover-chosen fold files at a logged final request -/

namespace ProtogaLattice.Exec.IVC.AdaptiveFoldGame.HistoryAdaptiveFork

open OracleComp OracleSpec

variable {ι α : Type} {S : OracleSpec ι} [DecidableEq ι]

def beforeNth (target : ι) : QueryLog S → ℕ → Option (QueryLog S)
  | [], _ => none
  | e :: rest, n =>
    if e.1 = target then
      match n with
      | 0 => some []
      | j+1 => (beforeNth target rest j).map (e :: ·)
    else (beforeNth target rest n).map (e :: ·)

theorem beforeNth_append (target : ι) (prior tail : QueryLog S) (x : S.Range target) :
    beforeNth target (prior ++ ⟨target,x⟩ :: tail) (prior.countQ (· = target)) = some prior := by
  induction prior with
  | nil => simp [beforeNth,QueryLog.countQ]
  | cons e rest ih =>
    by_cases same : e.1 = target <;> simp [QueryLog.countQ_cons,beforeNth,same,ih]

theorem shared_prefix [∀ t, DecidableEq (S.Range t)] (driver : OracleComp S α) (k : ℕ) (target : ι)
    (choose : α × QueryLog S → Option (Fin (k+1))) {t u : α × QueryLog S}
    (ok : some (t,u) ∈ support (contextFork driver.withQueryLog (fun _ => k) target choose)) :
    ∃ (slot : Fin (k+1)) (prior : QueryLog S) (x y : S.Range target) (left right : QueryLog S),
      choose t = some slot ∧ choose u = some slot ∧ prior.countQ (· = target) = slot.val ∧
      t.2 = prior ++ ⟨target,x⟩ :: left ∧ u.2 = prior ++ ⟨target,y⟩ :: right ∧ x ≠ y := by
  let main := driver.withQueryLog
  obtain ⟨path,slot,located,second,hpath,first,_,different,next,rfl,rfl⟩ :=
    contextFork_success main (fun _ => k) target choose ok
  have recorded (p : PFunctor.FreeM.Path main) :
      (PFunctor.FreeM.output main p).2 = (replayPathResult main p).2 := by
    apply withQueryLog_self_log_eq driver
    exact replayPathResult_mem_support_replayFirstRun main p (mem_support_replayFirstPath main p)
  refine ⟨slot,located.occurrence.before.toList,located.completion.answer,second.answer,
    (replayPathResult (located.occurrence.resume located.completion.answer) located.completion.suffix).2,
    (replayPathResult (located.occurrence.resume second.answer) second.suffix).2,
    first,next,?_,?_,?_,different⟩
  · exact (QueryLog.countQ_eq_occurrences (spec := S) located.occurrence.before.toList target).trans (by simp)
  · rw [recorded]
    exact (congrArg (fun p => (replayPathResult main p).2) located.path_eq.symm).trans
      (congrArg FreeMonoid.toList
        (located.occurrence.trace_plug located.completion.answer located.completion.suffix))
  · rw [recorded]
    exact congrArg FreeMonoid.toList (located.occurrence.trace_plug second.answer second.suffix)


namespace ChosenFile

open HistoryFoldFork HistoryCheckpointGame Protocols.IVC
open scoped ENNReal
attribute [local instance] Circuit.fact_nonSquare_v1
set_option maxRecDepth 4000

abbrev Spec := (unifSpec + (Exec.Transcript →ₒ Block)) + (Unit →ₒ Index)
abbrev target : (ℕ ⊕ Exec.Transcript) ⊕ Unit := .inr ()

noncomputable abbrev measure : UniformAnswerMeasure Spec := by
  letI : Nonempty Block := ⟨⟨0,by decide⟩⟩
  letI : UniformAnswerMeasure (Exec.Transcript →ₒ Block) := .ofFiniteNonempty _
  letI : UniformAnswerMeasure (Unit →ₒ Index) := .ofFiniteNonempty _
  infer_instance

attribute [local instance] measure

def oracle : QueryImpl Source (StateT Entries (OracleComp Spec)) where
  toFun
    | .inl n => StateT.lift (liftM (Spec.query (.inl (.inl n))))
    | .inr tr => fun entries =>
      match lookup entries tr with
      | some (i,b) => pure (wordEquiv (.inl (b,i)),entries)
      | none => queryBind (.inl (.inr tr)) fun (b : Block) => queryBind target fun (i : Index) =>
          pure (wordEquiv (.inl (b,i)),entries ++ [(tr,i,b)])

def lastBlock (log : QueryLog Spec) : Option (Exec.Transcript × Block) :=
  match log.getLast? with
  | some ⟨.inl (.inr tr),b⟩ => some (tr,b)
  | _ => none

variable (a : Application) (seed : List UInt8) (k : ℕ)

abbrev File := FoldClaim (a.lane seed).types
abbrev Submission := File a seed × W a seed
abbrev Report := Fin (k+1) × Submission a seed

noncomputable def run (submit : OracleComp Source (Option (Submission a seed))) :
    OracleComp Spec (Option (Report a seed k)) := do
  let (out,entries) ← (simulateQ oracle submit).run []
  return do
    let (f,w) ← out
    let j ← findSlot k (checkpoint a seed f) entries
    return (j,f,w)

abbrev Trace := Option (Report a seed k) × QueryLog Spec

noncomputable def verifies (f : File a seed) (xs : Words) : Bool :=
  let X := a.lane seed
  (laneFsVerify (forkHash a seed f xs) X.dk.cs X.b X.L X.idx X.bits (HistoryFoldCollision.fileStatement a seed f)
    (encodeStackProof f.proof)).isSome

theorem verified_depth (a : Application) (seed : List UInt8) (f : File a seed) (xs : Words)
    (ok : verifies a seed f xs = true) : f.folds < 64 := by
  obtain ⟨out,eq⟩ := Option.isSome_iff_exists.mp ok
  exact ((laneFsVerify_eq_some_iff_holds _ _ _ _ _ _ _ _ out).mp eq).1

noncomputable def check (t : Trace a seed k) : Option (Fin (k+1)) := do
  let (j,f,w) ← t.1
  let prior ← beforeNth target t.2 j.val
  let (tr,b) ← lastBlock prior
  let i ← t.2.getQueryValue? target j
  if tr = checkpoint a seed f ∧ verifies a seed f (wordEquiv (.inl (b,i))) ∧ laneDecide (a.lane seed).lay (a.lane seed).idx (a.lane seed).bits
      (a.lane seed).dk.cs (a.lane seed).key (v1LaneGamma (f.folds+1))
      (forkOutput a seed f (wordEquiv (.inl (b,i)))) w then return j else none

attribute [local irreducible] verifies checkpoint forkOutput wordEquiv laneDecide

theorem checked {t : Trace a seed k} {slot : Fin (k+1)} (won : check a seed k t = some slot) :
    ∃ f w prior b i, t.1 = some (slot,f,w) ∧ beforeNth target t.2 slot.val = some prior ∧
      lastBlock prior = some (checkpoint a seed f,b) ∧ t.2.getQueryValue? target slot = some i ∧ f.folds < 64 ∧
      (a.relation seed).running (f.folds+1) (forkOutput a seed f (wordEquiv (.inl (b,i)))) w := by
  simp only [check,Option.bind_eq_bind,Option.bind_eq_some_iff,Prod.exists] at won
  obtain ⟨j,f,w,ret,p,prior,tr,b,block,i,idx,done⟩ := won
  split at done
  · rename_i valid
    obtain ⟨same,verified,accept⟩ := valid
    rw [same] at block
    obtain rfl := Option.some.inj done
    exact ⟨f,w,p,b,i,ret,prior,block,idx,verified_depth a seed f _ verified,accept⟩
  · contradiction

variable (driver : OracleComp Spec (Option (Report a seed k)))

noncomputable abbrev experiment := contextFork driver.withQueryLog (fun _ => k) target (check a seed k)

theorem aligned {t u : Trace a seed k} (ok : some (t,u) ∈ support (experiment a seed k driver)) :
    ∃ slot f g w v prior b i j, t.1 = some (slot,f,w) ∧ u.1 = some (slot,g,v) ∧
      beforeNth target t.2 slot.val = some prior ∧ beforeNth target u.2 slot.val = some prior ∧
      lastBlock prior = some (checkpoint a seed f,b) ∧ t.2.getQueryValue? target slot = some i ∧
      u.2.getQueryValue? target slot = some j ∧ checkpoint a seed f = checkpoint a seed g ∧ i ≠ j ∧ f.folds < 64 ∧
      (a.relation seed).running (f.folds+1) (forkOutput a seed f (wordEquiv (.inl (b,i)))) w ∧
      (a.relation seed).running (g.folds+1) (forkOutput a seed g (wordEquiv (.inl (b,j)))) v := by
  obtain ⟨slot,prior,x,y,l,r,first,second,count,left,right,different⟩ :=
    shared_prefix driver k target (check a seed k) ok
  obtain ⟨f,w,p,b,i,ret,pre,block,idx,cap,ow⟩ := checked a seed k first
  obtain ⟨g,v,p',d,j,ret',pre',block',idx',_,ov⟩ := checked a seed k second
  rw [left,← count,beforeNth_append] at pre
  rw [right,← count,beforeNth_append] at pre'
  cases Option.some.inj pre
  cases Option.some.inj pre'
  have eqs := Prod.mk.inj (Option.some.inj (block.symm.trans block'))
  obtain ⟨same,rfl⟩ := eqs
  have lx := idx
  have ry := idx'
  rw [left,← count,QueryLog.getQueryValue?_append_self_at_countQ] at lx
  rw [right,← count,QueryLog.getQueryValue?_append_self_at_countQ] at ry
  cases Option.some.inj lx
  cases Option.some.inj ry
  exact ⟨_,_,_,_,_,_,_,_,_,ret,ret',by rw [left,← count,beforeNth_append],by rw [right,← count,beforeNth_append],block,idx,idx',same,different,cap,ow,ov⟩

noncomputable def readLeaf (t : Trace a seed k) : Option (File a seed × Math.NegaQ Params.v1Modulus 64 × RingVector) := do
  let (j,f,w) ← t.1
  let prior ← beforeNth target t.2 j.val
  let (_,b) ← lastBlock prior
  let i ← t.2.getQueryValue? target j
  return (f,RqC.toRq (challengeOfDraw (wordEquiv (.inl (b,i)))),fun l => RqC.toRq (w l))

abbrev Recovery := File a seed × File a seed × RingVector × RingVector

noncomputable def extract (out : Option (Trace a seed k × Trace a seed k)) : Option (Recovery a seed) := do
  let (t,u) ← out
  let (f,x,w) ← readLeaf a seed k t
  let (g,y,v) ← readLeaf a seed k u
  return (f,g,HistoryFoldCollision.interpolate x y w v)

open scoped Matrix in
noncomputable def valid : Option (Recovery a seed) → Prop
  | none => False
  | some (f,g,u,v) =>
    let A := (a.lane seed).key.map RqC.toRq
    (A *ᵥ u = (fun l => RqC.toRq (f.running.cm l)) ∧ A *ᵥ v = (fun l => RqC.toRq (f.fresh.1 l))) ∨
    (f.running ≠ g.running ∧ (a.lane seed).xof.digest f.running = (a.lane seed).xof.digest g.running)

theorem reachable : PathCfReachable driver.withQueryLog (fun _ => k) target (check a seed k) := by
  apply CfReachable.toPathCfReachable
  intro t log h j won
  obtain ⟨_,_,_,_,_,_,_,_,idx,_⟩ := checked a seed k won
  rw [← withQueryLog_self_log_eq driver h,idx]
  rfl

noncomputable def mass : ℝ≥0∞ := ∑ j, Pr{let t ← driver.withQueryLog}[check a seed k t = some j]

theorem fork_rate :
    mass a seed k driver * (mass a seed k driver / (k+1 : ℕ) - ((5^64 : ℕ) : ℝ≥0∞)⁻¹) ≤
      Pr{let r ← experiment a seed k driver}[r.isSome] := by
  have h := le_prEvent_isSome_contextFork driver.withQueryLog (fun _ => k) target (check a seed k)
    (reachable a seed k driver)
  simpa [mass,experiment,Spec,target,Index] using h

theorem reduction (submit : OracleComp Source (Option (Submission a seed))) :
    let driver := run a seed k submit
    let p := mass a seed k driver
    p * (p / (k+1 : ℕ) - ((5^64 : ℕ) : ℝ≥0∞)⁻¹) ≤
      Pr{let r ← experiment a seed k driver}[valid a seed (extract a seed k r)] := by
  intro driver p
  refine (fork_rate a seed k driver).trans (prEvent_mono_of_support _ _ _ ?_)
  rintro (_ | ⟨t,u⟩) hr retained
  · contradiction
  obtain ⟨slot,f,g,w,v,prior,b,i,j,ret,ret',pr,pr',block,idx,idx',same,diff,_,first,second⟩ :=
    aligned a seed k driver hr
  have result := openings_or_collision a seed f g same _ _ w v first second (different_blocks diff)
  simpa [extract,readLeaf,ret,ret',pr,pr',block,idx,idx',valid] using result

end ChosenFile

end ProtogaLattice.Exec.IVC.AdaptiveFoldGame.HistoryAdaptiveFork
