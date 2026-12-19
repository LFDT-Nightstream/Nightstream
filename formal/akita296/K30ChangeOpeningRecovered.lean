import K30ChangeOpeningRange

set_option autoImplicit false
set_option maxRecDepth 16384
set_option maxHeartbeats 1500000
set_option synthInstance.maxSize 512

namespace ProtogaLattice.Akita.K30.Change.Wire.Opening

open Exec Exec.IVC Exec.IVC.Lane
open CompressedArgument
attribute [local instance] Circuit.fact_nonSquare_v1


open AkitaTerminalPhysicalRange
open AkitaRecursiveStageOne (Product readProduct)

structure Middle where
  quartet : Quartet 4
  norm : NormInput
  claim : E

def middle (g : AkitaEvaluationCubic.Geometry) (prev : AkitaRecursiveSecondSwitch.Switch)
    (out : AkitaEvaluationCubic.Checkpoint) : Option Middle := do
  let (payload,_) ← AkitaRootPayload.read out.reduction.remaining
  let commitment ← AkitaRecursiveHandoff.outer prev.1.successor prev.2.payload
  let q ← middleQuartet g.ringBits out.switch.2
  let leaf ← AkitaMiddlePhysicalRange.quarticLeaf g.ringBits out.switch.2
  let norm ← normInput leaf
  return ⟨q,norm,AkitaEvaluationCubic.inputClaim g.firstRow commitment payload out.reduction
    out.switch out.range⟩

theorem middle_of_cubic {g : AkitaEvaluationCubic.Geometry} {prev : AkitaRecursiveSecondSwitch.Switch}
    {out : AkitaEvaluationCubic.Checkpoint} {matrix : Array CompressedPrefix.Field}
    {c : AkitaStageTwoReplay.Checkpoint} {cap : ℕ}
    (route : g.route row = some (.quarticPhysical cap)) (bound : cap ≤ 3050574770)
    (ok : AkitaEvaluationCubic.readCubic g row matrix prev c = some out) :
    ∃ m, middle g prev out = some m ∧ m.norm.energy.val ≤ cap ∧
      AkitaStageTwoReplay.readClaim g.rounds
        (AkitaSumcheckWire.absorbElement out.range.batch.state 0 m.claim)
        out.range.batch.remaining m.claim = some out.cubic := by
  obtain ⟨mode,payload,rest,cm,group,route',_,_,hp,_,_,_,hr,hcm,hc,_⟩ :=
    AkitaEvaluationCubic.cubic_checked _ _ _ _ _ _ ok
  have eq := Option.some.inj (route'.symm.trans route)
  subst mode
  obtain ⟨leaf,r,hl,hd,_⟩ := (AkitaMiddlePhysicalRange.read_iff g.ringBits cap out.switch.2 out.range).mp hr
  obtain ⟨q,hq,_⟩ := middleQuartet_of_leaf hl
  obtain ⟨n,hn,he,_⟩ := normInput_of_direct bound hd
  refine ⟨⟨q,n,AkitaEvaluationCubic.inputClaim g.firstRow cm payload out.reduction out.switch out.range⟩,
    ?_,he,hc⟩
  unfold middle
  refine bind_some_result hp ?_
  refine bind_some_result hcm ?_
  refine bind_some_result hq ?_
  refine bind_some_result hl ?_
  refine bind_some_result hn ?_
  rfl

structure Lower where
  product : Product
  quartet : Quartet 8
  norm : NormInput

def lower {g : AkitaRecursiveSwitch.Shape} (sw : AkitaRecursiveSwitch.Checkpoint g) :
    Option Lower := do
  let p ← readProduct (equality sw.tau0.point) sw.tau1.continuation.state sw.tau1.remaining
  let q ← lastQuartet p
  let leaf ← readQuartic p
  let norm ← normInput leaf
  return ⟨p,q,norm⟩

theorem lower_of_direct {g : AkitaRecursiveSwitch.Shape} {sw : AkitaRecursiveSwitch.Checkpoint g}
    {p : Product} {leaf : Leaf} {cap : ℕ} {out : RangeOutput}
    (bound : cap ≤ 3050574770)
    (hp : readProduct (equality sw.tau0.point) sw.tau1.continuation.state sw.tau1.remaining = some p)
    (hl : readQuartic p = some leaf) (ok : readDirect leaf cap = some out) :
    ∃ l, lower sw = some l ∧ l.norm.energy.val ≤ cap := by
  unfold readDirect at ok
  obtain ⟨_,hd,_⟩ := Option.bind_eq_some_iff.mp ok
  obtain ⟨q,hq,_⟩ := lastQuartet_of_leaf hl
  obtain ⟨n,hn,he,_⟩ := normInput_of_direct bound hd
  refine ⟨⟨p,q,n⟩,?_,he⟩
  unfold lower
  refine bind_some_result hp ?_
  refine bind_some_result hq ?_
  refine bind_some_result hl ?_
  refine bind_some_result hn ?_
  rfl

structure Recovered where
  third : Middle
  fourth : Middle
  fifth : Lower
  sixth : Lower
  tensor : TensorInput
  signed : AkitaRecursiveFold.Checkpoint

def recover (x : Front × Tail) : Option Recovered := do
  let t := x.1
  let u := x.2
  let third ← middle AkitaV29MiddleCubic.third t.points₂ u.third
  let fourth ← middle AkitaV29MiddleCubic.fourth u.third.switch u.fourth
  let fifth ← lower u.switch
  let sixth ← lower u.switch₆
  let tensor ← lastTensor (AkitaTerminalHandoff.entry row u.switch₆ u.cubic₆ false)
  let signed ← lastFold u.prepared
  return ⟨third,fourth,fifth,sixth,tensor,signed⟩

theorem recover_of_tail {t : Front} {u : Tail} {budget : ℕ} (ok : tail t budget = some u) :
    ∃ r, recover (t,u) = some r := by
  unfold tail at ok
  obtain ⟨v0,_,ok⟩ := Option.bind_eq_some_iff.mp ok
  obtain ⟨v1,h3,ok⟩ := Option.bind_eq_some_iff.mp ok
  obtain ⟨v2,h4,ok⟩ := Option.bind_eq_some_iff.mp ok
  obtain ⟨v3,_,ok⟩ := Option.bind_eq_some_iff.mp ok
  obtain ⟨v4,_,ok⟩ := Option.bind_eq_some_iff.mp ok
  obtain ⟨v5,_,ok⟩ := Option.bind_eq_some_iff.mp ok
  obtain ⟨v6,_,ok⟩ := Option.bind_eq_some_iff.mp ok
  obtain ⟨v7,h5,ok⟩ := Option.bind_eq_some_iff.mp ok
  obtain ⟨v8,_,ok⟩ := Option.bind_eq_some_iff.mp ok
  obtain ⟨v9,_,ok⟩ := Option.bind_eq_some_iff.mp ok
  obtain ⟨v10,_,ok⟩ := Option.bind_eq_some_iff.mp ok
  obtain ⟨v11,_,ok⟩ := Option.bind_eq_some_iff.mp ok
  obtain ⟨v12,h6,ok⟩ := Option.bind_eq_some_iff.mp ok
  obtain ⟨v13,_,ok⟩ := Option.bind_eq_some_iff.mp ok
  obtain ⟨v14,hx,ok⟩ := Option.bind_eq_some_iff.mp ok
  obtain ⟨v15,_,ok⟩ := Option.bind_eq_some_iff.mp ok
  obtain ⟨v16,hs,ok⟩ := Option.bind_eq_some_iff.mp ok
  obtain ⟨v17,_,ok⟩ := Option.bind_eq_some_iff.mp ok
  obtain ⟨v18,_,done⟩ := Option.bind_eq_some_iff.mp ok
  cases Option.some.inj done
  obtain ⟨third,hthird,_⟩ := middle_of_cubic (cap := 603892647) rfl (by decide) h3
  obtain ⟨fourth,hfourth,_⟩ := middle_of_cubic (cap := 3010495410) rfl (by decide) h4
  unfold AkitaFifthCubic.rangeAt at h5
  obtain ⟨cap,hcap,h5⟩ := Option.bind_eq_some_iff.mp h5
  have eq : cap = 1598144197 := Option.some.inj hcap.symm
  subst cap
  obtain ⟨_,_,h5⟩ := Option.bind_eq_some_iff.mp h5
  obtain ⟨_,hp,h5⟩ := Option.bind_eq_some_iff.mp h5
  obtain ⟨_,hl,hd⟩ := Option.bind_eq_some_iff.mp h5
  obtain ⟨fifth,hfifth,_⟩ := lower_of_direct (sw := v6) (by decide) hp hl hd
  obtain ⟨cap,_,_,hcap,_,hp,hl,hd⟩ := (AkitaTerminalPhysicalRange.read_iff ..).mp h6
  have eq : cap = 3050574770 := Option.some.inj hcap.symm
  subst cap
  obtain ⟨sixth,hsixth,_⟩ := lower_of_direct (sw := v11) (by decide) hp hl hd
  obtain ⟨tensor,htensor,_⟩ := lastTensor_of_extension hx
  obtain ⟨signed,hsigned⟩ := lastFold_of_response (p := v15) (r := v16) hs
  refine ⟨⟨third,fourth,fifth,sixth,tensor,signed⟩,?_⟩
  unfold recover
  refine bind_some_result hthird ?_
  refine bind_some_result hfourth ?_
  refine bind_some_result hfifth ?_
  refine bind_some_result hsixth ?_
  refine bind_some_result htensor ?_
  refine bind_some_result hsigned ?_
  rfl

end ProtogaLattice.Akita.K30.Change.Wire.Opening

#audit_axioms ProtogaLattice.Akita.K30.Change.Wire.Opening.Middle
#audit_axioms ProtogaLattice.Akita.K30.Change.Wire.Opening.middle
#audit_axioms ProtogaLattice.Akita.K30.Change.Wire.Opening.middle_of_cubic
#audit_axioms ProtogaLattice.Akita.K30.Change.Wire.Opening.Lower
#audit_axioms ProtogaLattice.Akita.K30.Change.Wire.Opening.lower
#audit_axioms ProtogaLattice.Akita.K30.Change.Wire.Opening.lower_of_direct
#audit_axioms ProtogaLattice.Akita.K30.Change.Wire.Opening.Recovered
#audit_axioms ProtogaLattice.Akita.K30.Change.Wire.Opening.recover
#audit_axioms ProtogaLattice.Akita.K30.Change.Wire.Opening.recover_of_tail
