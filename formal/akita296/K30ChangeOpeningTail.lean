import K30ChangeOpeningFront

set_option autoImplicit false
set_option maxRecDepth 16384
set_option maxHeartbeats 1500000
set_option synthInstance.maxSize 512

namespace ProtogaLattice.Akita.K30.Change.Wire.Opening

open Exec Exec.IVC Exec.IVC.Lane
open CompressedArgument
attribute [local instance] Circuit.fact_nonSquare_v1


structure Tail where
  third : AkitaEvaluationCubic.Checkpoint
  fourth : AkitaEvaluationCubic.Checkpoint
  fifth : AkitaTerminalRawRelation.Prepared
  signed : AkitaRecursiveFold.Checkpoint
  switch : AkitaRecursiveSwitch.Checkpoint AkitaTerminalRawRelation.priorShape
  range : AkitaTerminalPhysicalRange.RangeOutput
  cubic : AkitaStageTwoReplay.Checkpoint
  sixth : AkitaTerminalRawRelation.Prepared
  signed₆ : AkitaRecursiveFold.Checkpoint
  switch₆ : AkitaTerminalWitness.Checkpoint
  range₆ : AkitaTerminalPhysicalRange.RangeOutput
  cubic₆ : AkitaStageTwoReplay.Checkpoint
  ext : AkitaTerminalReplay.Extension
  prepared : AkitaTerminalCheck.Prepared
  response : AkitaTerminalCheck.Response
  matrix : AkitaTerminalCheck.Matrix
  zs : List ℤ

def tail (t : Front) (budget : ℕ) : Option Tail := do
  let matrix ← AkitaMiddleCubic.setupPages 128 budget
  let third ← AkitaEvaluationCubic.readCubic AkitaV29MiddleCubic.third row matrix t.points₂ t.resolved.2.1
  let fourth ← AkitaEvaluationCubic.readCubic AkitaV29MiddleCubic.fourth row matrix third.switch third.cubic
  let cm ← AkitaFifthCubic.commitment row fourth.signed
  let p ← AkitaTerminalRawRelation.prepareAt 17 cm fourth.cubic.point fourth.cubic.witness
    fourth.cubic.state fourth.cubic.remaining
  let s ← AkitaRecursiveFold.readAt row 5 p.cursor p.remaining
  let sw ← AkitaFifthCubic.switched row s
  let range ← AkitaFifthCubic.rangeAt row sw
  let c ← AkitaTerminalHandoff.read range.batch.state range.batch.remaining
    (range.claim (p.fields.relation sw.alpha sw.tau1.point) (p.fields.openingClaim sw.tau1.point))
  let q ← AkitaTerminalRawRelation.prepare sw.payload.1 c.point c.witness c.state c.remaining
  let s₆ ← AkitaRecursiveFold.readAt row 6 q.cursor q.remaining
  let sw₆ ← AkitaRecursiveSwitch.read AkitaTerminalWitness.lastSwitch s₆
  let range₆ ← AkitaTerminalPhysicalRange.read row sw₆
  let c₆ ← AkitaTerminalHandoff.read range₆.batch.state range₆.batch.remaining
    (range₆.claim (q.fields.relation sw₆.alpha sw₆.tau1.point) (q.fields.openingClaim sw₆.tau1.point))
  let entry := AkitaTerminalHandoff.entry row sw₆ c₆ false
  let ext ← AkitaTerminalReplay.readExtension entry
  let prepared ← ext.prepared
  let response ← AkitaTerminalCheck.readResponse entry.predecessor.row prepared
  let A ← AkitaTerminalCheck.loadMatrix budget
  let zs ← AkitaTerminalCheck.payload response.zPayload
  return ⟨third,fourth,p,s,sw,range,c,q,s₆,sw₆,range₆,c₆,ext,prepared,response,A,zs⟩

private theorem bind_eq {α β : Type} {x : Option α} {a : α} {f : α → Option β} {y : Option β}
    (h : x = some a) (next : f a = y) : (x >>= f) = y := by rw [h]; exact next

private theorem read_switch {n : ℕ} {s : AkitaRecursiveFold.Checkpoint} {g : AkitaRecursiveSwitch.Shape}
    {sw : AkitaRecursiveSwitch.Checkpoint g}
    (h : AkitaRecursiveSwitch.readAt row n s = some ⟨g,sw⟩) :
    AkitaRecursiveSwitch.read g s = some sw := by
  unfold AkitaRecursiveSwitch.readAt at h
  obtain ⟨g',_,h'⟩ := Option.bind_eq_some_iff.mp h
  obtain ⟨sw',hs,h''⟩ := Option.bind_eq_some_iff.mp h'
  change some (Sigma.mk g' sw' : AkitaRecursiveSecondSwitch.Switch) = some ⟨g,sw⟩ at h''
  cases Option.some.inj h''
  exact hs

open AkitaTerminalCheck in
def Tail.Checked (u : Tail) : Prop :=
  let pre := (AkitaTerminalHandoff.entry row u.switch₆ u.cubic₆ false).predecessor
  u.response.remaining = [] ∧ normSq u.zs ≤ normLimit ∧
    digest (bytes (eLast u.prepared u.response (ringZ u.zs))) = u.response.eDigest ∧
    digest ((List.ofFn (tLast pre u.matrix u.response (ringZ u.zs))).flatMap bytes) = pre.tDigest ∧
    traceEval u.prepared u.response (ringZ u.zs) = u.prepared.target

theorem tail_of_terminal (t : Front) (budget : ℕ) (result : AkitaTerminalCheck.Response)
    (ok : AkitaV29MiddleCubic.terminal row t.points₂ t.resolved.2.1 false plan 0 budget = some result) :
    ∃ u, tail t budget = some u ∧ u.response = result ∧ u.Checked := by
  obtain ⟨matrix,t3,t4,hm,h3,h4,h5⟩ := (AkitaV29MiddleCubic.linked ..).mp ok
  obtain ⟨cm,p,s,sw,range,c,A,hcm,hp,hs,hw,hr,hc,_,_,raw⟩ := AkitaFifthCubic.checked _ _ _ _ _ _ _ _ h5
  obtain ⟨prior,q,s₆,sw₆,range₆,c₆,weight,A₆,hprior,hq,hs₆,hsw₆,hr₆,hc₆,_,_,_,term⟩ :=
    AkitaTerminalRawMatrix.checked _ _ _ _ _ _ _ _ raw
  obtain ⟨_,eof,prepared,A',zs,heor,hresponse,hA,hz,norm,eDigest,tDigest,trace⟩ :=
    AkitaTerminalReplay.verified_terminal _ _ _ _ _ term
  obtain ⟨ext,hext,hprepared⟩ := Option.bind_eq_some_iff.mp heor
  have hw' := read_switch hprior
  have h₆ := read_switch hsw₆
  have hs' : AkitaRecursiveSwitch.read AkitaTerminalRawRelation.priorShape s = some sw := by
    unfold AkitaFifthCubic.switched at hw
    obtain ⟨_,_,out⟩ := Option.bind_eq_some_iff.mp hw
    exact out
  have eq := Option.some.inj (hw'.symm.trans hs')
  subst prior
  refine ⟨⟨t3,t4,p,s,sw,range,c,q,s₆,sw₆,range₆,c₆,ext,prepared,result,A',zs⟩, ?_, rfl,
    eof,norm,eDigest,tDigest,trace⟩
  unfold tail
  refine bind_eq hm ?_
  refine bind_eq h3 ?_
  refine bind_eq h4 ?_
  refine bind_eq hcm ?_
  refine bind_eq hp ?_
  refine bind_eq hs ?_
  refine bind_eq hw ?_
  refine bind_eq hr ?_
  refine bind_eq hc ?_
  refine bind_eq hq ?_
  refine bind_eq hs₆ ?_
  refine bind_eq h₆ ?_
  refine bind_eq hr₆ ?_
  refine bind_eq hc₆ ?_
  refine bind_eq hext ?_
  refine bind_eq hprepared ?_
  refine bind_eq hresponse ?_
  refine bind_eq hA ?_
  refine bind_eq hz ?_
  rfl

end ProtogaLattice.Akita.K30.Change.Wire.Opening

#audit_axioms ProtogaLattice.Akita.K30.Change.Wire.Opening.Tail
#audit_axioms ProtogaLattice.Akita.K30.Change.Wire.Opening.tail
#audit_axioms ProtogaLattice.Akita.K30.Change.Wire.Opening.Tail.Checked
#audit_axioms ProtogaLattice.Akita.K30.Change.Wire.Opening.tail_of_terminal
