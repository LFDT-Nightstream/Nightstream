import K30ChangeOpeningRecovered
import K30ChangeOpeningPage

set_option autoImplicit false
set_option maxRecDepth 16384
set_option maxHeartbeats 1500000
set_option synthInstance.maxSize 512

namespace ProtogaLattice.Akita.K30.Change.Wire.Opening

open Exec Exec.IVC Exec.IVC.Lane
open CompressedArgument
attribute [local instance] Circuit.fact_nonSquare_v1


open NightstreamFPrime.Spec.Compression.Akita
open AkitaSumcheckWire (Format Trace Round)

noncomputable section

def single (v : Send) : Slot := ![some v,none,none]

def blank : Slot := fun _ => none

def sendAt {f : AkitaSumcheckWire.Format} (trace : Trace f) (i : ℕ) (h : f.width ≤ 8) : Slot :=
  match trace.rounds[i]? with
  | none => blank
  | some r => single (.vector r.body h)

def plain {f : AkitaSumcheckWire.Format} (trace : Trace f) (claim : E) (next : E → Round f → E)
    (i : ℕ) (h : f.width + 1 ≤ 8) : Option Send :=
  match trace.rounds[i]? with
  | none => none
  | some r =>
    let start := (trace.rounds.take i).foldl next claim
    some (.vector (Replay.coefficients f.width (Replay.plainPoly start (List.ofFn r.body))) h)

def cubic (c : AkitaStageTwoReplay.Checkpoint) (claim : E) (i : ℕ) : Slot :=
  ![plain c.trace claim (fun z r => AkitaStageTwoRounds.advance z r.body r.challenge) i (by decide),none,none]

def quadratic (tr : Trace AkitaStageThree.wire) (claim : E) (i : ℕ) : Option Send :=
  plain tr claim (fun z r => AkitaStageThree.advance z r.body r.challenge) i (by decide)

def packing (n : ℕ) {f : AkitaSumcheckWire.Format} (leaf : Trace f) (width : f.width ≤ 8)
    (image claim : E) (c : AkitaStageTwoReplay.Checkpoint) (i : ℕ) : Slot :=
  if i < 4 then blank
  else if i < 4+n then sendAt leaf (i-4) width
  else if i = 4+n then single (.scalar image)
  else if i = 5+n then blank
  else cubic c claim (i-(6+n))

def setup (t : Front) (i : ℕ) : Slot :=
  let poly := quadratic t.setup.trace t.setup.setupClaim i
  if i = 0 then ![some (.scalar t.cubic.witness),some (.scalar t.setup.setupClaim),poly]
  else ![poly,none,none]

def tensor (w : E) (t : TensorInput) (i : ℕ) : Slot :=
  if i = 0 then ![some (.scalar w),some (.pair t.left t.right),none]
  else ![quadratic t.trace t.claim (i-1),none,none]

def ofPrefix (p : AkitaRecursiveExtension.Prefix) : TensorInput :=
  ⟨p.left,p.right,p.input,p.trace⟩

def normStage (n : ℕ) (d : NormInput) (i : ℕ) : Slot :=
  if i = 0 then single (.energy d.energy.val (Nat.le_of_lt_succ d.energy.isLt))
  else if i ≤ n then
    ![plain d.trace d.claim AkitaTerminalPhysicalRange.advance (i-1) (by decide),none,none]
  else if i = n+1 then single (.pair d.virtual d.image)
  else blank

def middleStage (n : ℕ) (d : Middle) (c : AkitaStageTwoReplay.Checkpoint) (i : ℕ) : Slot :=
  if i < 4 then blank
  else if i < 4+n then sendAt d.quartet.trace (i-4) (by decide)
  else if i = 4+n then single (.vector d.quartet.children (by decide))
  else if i < 9+2*n then normStage n d.norm (i-(5+n))
  else cubic c d.claim (i-(9+2*n))

def lowerStage {g : AkitaRecursiveSwitch.Shape} (d : Lower)
    (p : AkitaTerminalRawRelation.Prepared) (sw : AkitaRecursiveSwitch.Checkpoint g)
    (range : AkitaTerminalPhysicalRange.RangeOutput) (c : AkitaStageTwoReplay.Checkpoint)
    (i : ℕ) : Slot :=
  if i < 4 then blank
  else if i < 21 then sendAt d.product.trace (i-4) (by decide)
  else if i = 21 then single (.vector d.product.children (by decide))
  else if i < 39 then sendAt d.quartet.trace (i-22) (by decide)
  else if i = 39 then single (.vector d.quartet.children (by decide))
  else if i < 60 then normStage 17 d.norm (i-40)
  else cubic c (range.claim (p.fields.relation sw.alpha sw.tau1.point)
    (p.fields.openingClaim sw.tau1.point)) (i-60)

def slot (t : Front) (u : Tail) (r : Recovered) (k : ℕ) : Slot :=
  if k < 166 then blank
  else if k < 228 then packing 28 t.leaf.trace (by decide) t.leaf.rangeImage t.mix.inputClaim t.cubic (k-166)
  else if k < 251 then setup t (k-228)
  else if k = 251 then single (.scalar t.setup.prefixEval)
  else if k < 308 then packing 25 t.range.trace (by decide) t.range.rangeImage t.input.inputClaim t.next (k-252)
  else if k = 308 then single (.scalar t.next.witness)
  else if k < 358 then packing 22 t.range₂.trace (by decide) t.range₂.rangeImage
    t.resolved.1.inputClaim t.resolved.2.1 (k-308)
  else if k < 380 then tensor t.resolved.2.1.witness (ofPrefix u.third.reduction) (k-358)
  else if k = 380 then single (.scalar u.third.reduction.output)
  else if k < 446 then middleStage 19 r.third u.third.cubic (k-380)
  else if k < 465 then tensor u.third.cubic.witness (ofPrefix u.fourth.reduction) (k-446)
  else if k = 465 then single (.scalar u.fourth.reduction.output)
  else if k < 528 then middleStage 18 r.fourth u.fourth.cubic (k-465)
  else if k < 546 then tensor u.fourth.cubic.witness (ofPrefix u.fifth.reduction) (k-528)
  else if k = 546 then single (.scalar u.fifth.reduction.output)
  else if k < 623 then lowerStage r.fifth u.fifth u.switch u.range u.cubic (k-546)
  else if k < 640 then tensor u.cubic.witness (ofPrefix u.sixth.reduction) (k-623)
  else if k = 640 then single (.scalar u.sixth.reduction.output)
  else if k < 717 then lowerStage r.sixth u.sixth u.switch₆ u.range₆ u.cubic₆ (k-640)
  else if k < 734 then tensor u.cubic₆.witness r.tensor (k-717)
  else if k = 734 then single (.scalar u.ext.out)
  else blank

def nonce (t : Front) (u : Tail) (r : Recovered) : ℕ → Fin 4096
  | 166 => t.decoded.response.responseNonce
  | 252 => t.signed.responseNonce
  | 308 => t.second.responseNonce
  | 380 => u.third.signed.responseNonce
  | 465 => u.fourth.signed.responseNonce
  | 546 => u.signed.responseNonce
  | 640 => u.signed₆.responseNonce
  | 734 => r.signed.responseNonce
  | _ => 0

theorem cuts :
    166 + 1 + foldDraws 28 8 true + 23 = 251 ∧
    252 + 1 + foldDraws 25 8 true = 308 ∧
    308 + 1 + foldDraws 22 8 true + 22 = 380 ∧
    380 + 1 + Extract.foldDrawsSq 19 32 true + 19 = 465 ∧
    465 + 1 + Extract.foldDrawsSq 18 32 true + 18 = 546 ∧
    546 + 1 + Extract.foldDrawsSq 17 64 false + 17 = 640 ∧
    640 + 1 + Extract.foldDrawsSq 17 64 false + 17 = 734 ∧
    734 + 1 = 165 + 570 := by decide

end
end ProtogaLattice.Akita.K30.Change.Wire.Opening

#audit_axioms ProtogaLattice.Akita.K30.Change.Wire.Opening.single
#audit_axioms ProtogaLattice.Akita.K30.Change.Wire.Opening.blank
#audit_axioms ProtogaLattice.Akita.K30.Change.Wire.Opening.sendAt
#audit_axioms ProtogaLattice.Akita.K30.Change.Wire.Opening.plain
#audit_axioms ProtogaLattice.Akita.K30.Change.Wire.Opening.cubic
#audit_axioms ProtogaLattice.Akita.K30.Change.Wire.Opening.quadratic
#audit_axioms ProtogaLattice.Akita.K30.Change.Wire.Opening.packing
#audit_axioms ProtogaLattice.Akita.K30.Change.Wire.Opening.setup
#audit_axioms ProtogaLattice.Akita.K30.Change.Wire.Opening.tensor
#audit_axioms ProtogaLattice.Akita.K30.Change.Wire.Opening.ofPrefix
#audit_axioms ProtogaLattice.Akita.K30.Change.Wire.Opening.normStage
#audit_axioms ProtogaLattice.Akita.K30.Change.Wire.Opening.middleStage
#audit_axioms ProtogaLattice.Akita.K30.Change.Wire.Opening.lowerStage
#audit_axioms ProtogaLattice.Akita.K30.Change.Wire.Opening.slot
#audit_axioms ProtogaLattice.Akita.K30.Change.Wire.Opening.nonce
#audit_axioms ProtogaLattice.Akita.K30.Change.Wire.Opening.cuts
