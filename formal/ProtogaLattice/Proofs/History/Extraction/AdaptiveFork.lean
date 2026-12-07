import ProtogaLattice.Proofs.History.Checkpoint.Game

/-! # Forking at the answer selected by a checked fold opening -/

namespace ProtogaLattice.Exec.IVC.AdaptiveFoldGame.HistoryAdaptiveFork

open OracleComp OracleSpec HistoryCheckpointGame HistoryFoldFork Protocols.IVC
open scoped ENNReal Matrix
attribute [local instance] Circuit.fact_nonSquare_v1
attribute [local irreducible] forkOutput wordEquiv
set_option maxRecDepth 4000

attribute [local instance] wordMeasure

variable (a : Application) (seed : List UInt8) (f : FoldClaim (a.lane seed).types) (k : ℕ)

abbrev Report := Fin (k+1) × W a seed
abbrev Driver := OracleComp Spec (Option (Report a seed k))
abbrev Trace := Option (Report a seed k) × QueryLog Spec

noncomputable def checkpoint :=
  let X := a.lane seed
  LaneFinalFork.before X.xof (HistoryFoldCollision.fileStatement a seed f) f.proof ++ [LaneFinalFork.request]

theorem checkpoint_commitments (g : FoldClaim (a.lane seed).types)
    (same : checkpoint a seed f = checkpoint a seed g) :
    (a.lane seed).xof.digest f.running = (a.lane seed).xof.digest g.running ∧ f.fresh.1 = g.fresh.1 := by
  have frames := congrArg (fun (tr : Transcript) => (tr.take 4).map Op.payload) same
  unfold checkpoint at frames
  rw [LaneFinalFork.statement_frames,LaneFinalFork.statement_frames] at frames
  obtain ⟨digest,fresh⟩ := List.cons.inj (List.cons.inj (List.cons.inj frames).2).2
  exact ⟨digest,Option.some.inj (by
    rw [← RqC.decodeVec_encodeVec (by decide) f.fresh.1, ← RqC.decodeVec_encodeVec (by decide) g.fresh.1]
    exact congrArg _ (List.cons.inj fresh).1)⟩

open HistoryFoldCollision in
theorem openings_or_collision (a : Application) (seed : List UInt8) (f g : FoldClaim (a.lane seed).types)
    (same : checkpoint a seed f = checkpoint a seed g) (xs ys : Words)
    (u v : (a.lane seed).types.RunningWitness)
    (first : (a.relation seed).running (f.folds+1) (forkOutput a seed f xs) u)
    (second : (a.relation seed).running (g.folds+1) (forkOutput a seed g ys) v)
    (distinct : RqC.toRq (challengeOfDraw (N := 64) xs) ≠ RqC.toRq (challengeOfDraw ys)) :
    let x := RqC.toRq (challengeOfDraw (N := 64) xs)
    let y := RqC.toRq (challengeOfDraw (N := 64) ys)
    let pair := interpolate x y (fun j => RqC.toRq (u j)) (fun j => RqC.toRq (v j))
    let A := (a.lane seed).key.map RqC.toRq
    (A *ᵥ pair.1 = (fun j => RqC.toRq (f.running.cm j)) ∧ A *ᵥ pair.2 = (fun j => RqC.toRq (f.fresh.1 j))) ∨
      (f.running ≠ g.running ∧ (a.lane seed).xof.digest f.running = (a.lane seed).xof.digest g.running) := by
  obtain ⟨digest,fresh⟩ := checkpoint_commitments a seed f g same
  by_cases equal : f.running = g.running
  · left
    have rightEq := fork_equation a seed g ys v second
    rw [← equal,← fresh] at rightEq
    apply interpolate_open _ _ (fork_equation a seed f xs u first) rightEq
    apply Params.nega64ChallengeSet.isUnit_sub _ _ _ _ distinct <;>
      rw [Params.nega64ChallengeSet_C] <;> exact toRq_challengeOfDraw_mem (by decide) _
  · exact Or.inr ⟨equal,digest⟩
def findSlot (tr : Exec.Transcript) (entries : Entries) : Option (Fin (k+1)) := do
  let j ← entries.findIdx? (fun row => row.1 == tr)
  if h : j < k+1 then return ⟨j,h⟩ else none

noncomputable def cached (submit : OracleComp Source (Option (W a seed))) : Driver a seed k := do
  let (out,entries) ← (simulateQ oracle submit).run []
  return do
    let w ← out
    let slot ← findSlot k (checkpoint a seed f) entries
    return (slot,w)

theorem slot_readback {tr : Exec.Transcript} {entries : Entries} {j : Fin (k+1)}
    (found : findSlot k tr entries = some j) : ∃ h : j.val < entries.length, entries[j.val].1 = tr := by
  cases eq : entries.findIdx? (fun row => row.1 == tr) with
  | none => simp [findSlot,eq] at found
  | some n =>
    obtain ⟨h,matchTr,_⟩ := List.findIdx?_eq_some_iff_getElem.mp eq
    simp [findSlot,eq] at found
    obtain ⟨_,rfl⟩ := found
    exact ⟨h,by simpa using matchTr⟩

def inspect {S B I V : Type} (report : Option (S × V)) (block : S → Option B)
    (index : S → Option I) (accept : B → I → V → Bool) : Option S := do
  let (slot,w) ← report
  let b ← block slot
  let i ← index slot
  if accept b i w then return slot else none

theorem inspected {S B I V : Type} (report : Option (S × V)) (block : S → Option B)
    (index : S → Option I) (accept : B → I → V → Bool) {slot : S}
    (won : inspect report block index accept = some slot) :
    ∃ b i w, report = some (slot,w) ∧ block slot = some b ∧ index slot = some i ∧ accept b i w = true := by
  rcases report with _ | ⟨j,w⟩
  · simp [inspect] at won
  cases hb : block j with
  | none => simp [inspect,hb] at won
  | some b =>
    cases hi : index j with
    | none => simp [inspect,hb,hi] at won
    | some i =>
      simp [inspect,hb,hi] at won
      obtain ⟨ok,rfl⟩ := won
      exact ⟨b,i,w,rfl,hb,hi,ok⟩

noncomputable def check (t : Trace a seed k) : Option (Fin (k+1)) :=
  inspect t.1 (fun j => t.2.getQueryValue? (.inl (.inr ())) j) (fun j => t.2.getQueryValue? finalRequest j)
    (fun b i w => laneDecide (a.lane seed).lay (a.lane seed).idx (a.lane seed).bits (a.lane seed).dk.cs
      (a.lane seed).key (v1LaneGamma (f.folds+1)) (forkOutput a seed f (wordEquiv (.inl (b,i)))) w)

theorem check_opened {t : Trace a seed k} {slot : Fin (k+1)} (won : check a seed f k t = some slot) :
    ∃ b i w, t.1 = some (slot,w) ∧ t.2.getQueryValue? (.inl (.inr ())) slot = some b ∧
      t.2.getQueryValue? finalRequest slot = some i ∧
      (a.relation seed).running (f.folds+1) (forkOutput a seed f (wordEquiv (.inl (b,i)))) w :=
  inspected t.1 _ _ _ won

variable (driver : Driver a seed k)

theorem reachable : PathCfReachable driver.withQueryLog (fun _ => k) finalRequest (check a seed f k) := by
  apply CfReachable.toPathCfReachable
  intro t log support slot won
  obtain ⟨b,i,w,_,_,lookup,_⟩ := check_opened a seed f k won
  rw [← withQueryLog_self_log_eq driver support,lookup]
  rfl

noncomputable abbrev experiment := contextFork driver.withQueryLog (fun _ => k) finalRequest (check a seed f k)

noncomputable def mass : ℝ≥0∞ := ∑ j, Pr{let t ← driver.withQueryLog}[check a seed f k t = some j]

theorem success :
    mass a seed f k driver * (mass a seed f k driver / (k+1 : ℕ) - ((5^64 : ℕ) : ℝ≥0∞)⁻¹) ≤
      Pr{let r ← experiment a seed f k driver}[r.isSome] := by
  have h := le_prEvent_isSome_contextFork driver.withQueryLog (fun _ => k)
    finalRequest (check a seed f k) (reachable a seed f k driver)
  simpa [mass,experiment,Spec,Index,finalRequest] using h

theorem fork_openings {t u : Trace a seed k} (ok : some (t,u) ∈ support (experiment a seed f k driver)) :
    ∃ (slot : Fin (k+1)) (b d : Block) (i j : Index) (w v : W a seed),
      t.1 = some (slot,w) ∧ u.1 = some (slot,v) ∧
      t.2.getQueryValue? finalRequest slot = some i ∧ u.2.getQueryValue? finalRequest slot = some j ∧
      t.2.getQueryValue? (.inl (.inr ())) slot = some b ∧ u.2.getQueryValue? (.inl (.inr ())) slot = some d ∧
      i ≠ j ∧
      let x := RqC.toRq (challengeOfDraw (N := 64) (wordEquiv (.inl (b,i))))
      let y := RqC.toRq (challengeOfDraw (N := 64) (wordEquiv (.inl (d,j))))
      let pair := HistoryFoldCollision.interpolate x y (fun l => RqC.toRq (w l)) (fun l => RqC.toRq (v l))
      let A := (a.lane seed).key.map RqC.toRq
      A *ᵥ pair.1 = (fun l => RqC.toRq (f.running.cm l)) ∧ A *ᵥ pair.2 = (fun l => RqC.toRq (f.fresh.1 l)) := by
  obtain ⟨l,r,slot,first,second,eqL,eqR,diff⟩ := contextFork_propertyTransfer driver.withQueryLog
    (fun _ => k) finalRequest (check a seed f k) (fun row log => row.2 = log)
    (fun h => withQueryLog_self_log_eq driver h) ok
  obtain ⟨b,i,w,ret,block,readI,opened⟩ := check_opened a seed f k first
  obtain ⟨d,j,v,ret',block',readJ,opened'⟩ := check_opened a seed f k second
  rw [← eqL,← eqR,readI,readJ] at diff
  have different : i ≠ j := fun eq => diff (congrArg some eq)
  refine ⟨slot,b,d,i,j,w,v,ret,ret',readI,readJ,block,block',different,?_⟩
  apply HistoryFoldCollision.interpolate_open _ _ (fork_equation a seed f _ _ opened) (fork_equation a seed f _ _ opened')
  apply Params.nega64ChallengeSet.isUnit_sub
  · rw [Params.nega64ChallengeSet_C]
    exact toRq_challengeOfDraw_mem (by decide) _
  · rw [Params.nega64ChallengeSet_C]
    exact toRq_challengeOfDraw_mem (by decide) _
  · exact different_blocks different

abbrev RingVector := Fin (2^19) → Math.NegaQ Params.v1Modulus 64

noncomputable def observed (t : Trace a seed k) : Option (Math.NegaQ Params.v1Modulus 64 × RingVector) := do
  let (slot,w) ← t.1
  let b ← t.2.getQueryValue? (.inl (.inr ())) slot
  let i ← t.2.getQueryValue? finalRequest slot
  return (RqC.toRq (challengeOfDraw (wordEquiv (.inl (b,i)))),fun l => RqC.toRq (w l))

noncomputable def extract (out : Option (Trace a seed k × Trace a seed k)) : Option (RingVector × RingVector) := do
  let (t,u) ← out
  let (x,v) ← observed a seed k t
  let (y,w) ← observed a seed k u
  return HistoryFoldCollision.interpolate x y v w

noncomputable def opens (out : Option (RingVector × RingVector)) : Prop :=
  ∃ v w, out = some (v,w) ∧ ((a.lane seed).key.map RqC.toRq) *ᵥ v = (fun l => RqC.toRq (f.running.cm l)) ∧
    ((a.lane seed).key.map RqC.toRq) *ᵥ w = (fun l => RqC.toRq (f.fresh.1 l))

theorem reduction :
    mass a seed f k driver * (mass a seed f k driver / (k+1 : ℕ) - ((5^64 : ℕ) : ℝ≥0∞)⁻¹) ≤
      Pr{let r ← experiment a seed f k driver}[opens a seed f (extract a seed k r)] := by
  refine (success a seed f k driver).trans (prEvent_mono_of_support _ _ _ ?_)
  rintro (_ | ⟨t,u⟩) h retained
  · contradiction
  obtain ⟨slot,b,d,i,j,w,v,wt,vu,ti,uj,tb,ud,_,left,right⟩ := fork_openings a seed f k driver h
  refine ⟨_,_,?_,left,right⟩
  simp [extract,observed,wt,vu,ti,uj,tb,ud]

theorem cached_reduction (submit : OracleComp Source (Option (W a seed))) :
    let driver := cached a seed f k submit
    let p := mass a seed f k driver
    p * (p / (k+1 : ℕ) - ((5^64 : ℕ) : ℝ≥0∞)⁻¹) ≤
      Pr{let r ← experiment a seed f k driver}[opens a seed f (extract a seed k r)] :=
  reduction a seed f k (cached a seed f k submit)

end ProtogaLattice.Exec.IVC.AdaptiveFoldGame.HistoryAdaptiveFork
