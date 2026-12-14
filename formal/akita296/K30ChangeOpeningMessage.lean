import K30ChangeOpeningDecode
import K30Readers
import W24CanonicalDataPages

set_option autoImplicit false
set_option maxRecDepth 16384
set_option maxHeartbeats 1500000
set_option synthInstance.maxSize 512

namespace ProtogaLattice.Akita.K30.Change.Wire.Opening

open Exec Exec.IVC Exec.IVC.Lane
open CompressedArgument
attribute [local instance] Circuit.fact_nonSquare_v1


open NightstreamFPrime.Spec.Compression.Akita
open Fresh24.W24Link.CanonicalData (unpack)

noncomputable section

abbrev Msg := Readers.Message .v29w29 E

def rings {n d r : ℕ} (words : Fin n → CompressedPrefix.Field) : Fin r → Rq d :=
  fun i => ofCoeffs fun j => if h : i.val * d + j < n then (words ⟨_,h⟩).val else 0

private def rootPayload (p : AkitaRecursiveExtension.Prefix) : AkitaRootPayload.Payload :=
  ((AkitaRootPayload.read p.remaining).map Prod.fst).getD 0

private def tensor {S : Shape} (p : AkitaRecursiveExtension.Prefix) : Readers.Tensor E S × E :=
  (unpack (p.trace.rounds.map (·.challenge),p.output), p.weight)

private def fold (t : Front) (u : Tail) (i : Fin 5) :
    Readers.Fold E (Readers.level .v29w29 i) (decide (Readers.traceFrom .v29w29 ≤ i.val + 2)) := by
  match i with
  | ⟨0,_⟩ => exact ⟨rings t.batch.group.commitment, rings t.batch.openingPayload,
      unpack (t.batch.group.point,t.batch.group.claim)⟩
  | ⟨1,_⟩ => exact ⟨rings t.points₂.2.payload.1, rings (rootPayload u.third.reduction),
      tensor (S := K30V29W29.level₃.shape) u.third.reduction⟩
  | ⟨2,_⟩ => exact ⟨rings u.third.switch.2.payload.1, rings (rootPayload u.fourth.reduction),
      tensor (S := K30V29W29.level₄.shape) u.fourth.reduction⟩
  | ⟨3,_⟩ => exact ⟨rings u.fifth.commitment, rings u.fifth.opening,
      tensor (S := K30V29W29.level₅.shape) u.fifth.reduction⟩
  | ⟨4,_⟩ => exact ⟨rings u.sixth.commitment, rings u.sixth.opening,
      tensor (S := K30V29W29.level₆.shape) u.sixth.reduction⟩

def ring (x : AkitaTerminalCheck.Ring) : Rq 64 :=
  ofCoeffs fun i => if h : i < 64 then (x.coeffs[i]'h).val else 0

open AkitaTerminalCheck in
def message (x : Front × Tail) : Msg :=
  let t := x.1
  let u := x.2
  let pre := (AkitaTerminalHandoff.entry row u.switch₆ u.cubic₆ false).predecessor
  let z := ringZ u.zs
  { commit := by
      intro i
      match i with
      | ⟨0,_⟩ => exact rings t.root.statement.key.rows
      | ⟨1,_⟩ => exact rings t.root.statement.witness.rows
      | ⟨2,_⟩ => exact rings t.root.statement.inverse.rows
    opening := rings t.root.payload
    row := by
      intro i
      match i with
      | ⟨0,_⟩ => exact unpack (t.root.statement.key.point.val,t.root.statement.key.value)
      | ⟨1,_⟩ => exact unpack (t.root.statement.witness.point.val,t.root.statement.witness.value)
      | ⟨2,_⟩ => exact unpack (t.root.statement.inverse.point.val,t.root.statement.inverse.value)
    weight := t.draw.weights
    commit₁ := rings t.first.groups.witness.commitment
    opening₁ := rings t.first.payload
    row₁ := by
      intro i
      match i with
      | ⟨0,_⟩ => exact unpack (t.first.groups.setup.point,t.first.groups.setup.claim)
      | ⟨1,_⟩ => exact unpack (t.first.groups.witness.point,t.first.groups.witness.claim)
    weight₁ := ![t.first.weights.1,t.first.weights.2]
    fold := fold t u
    state := fun i j => ring (if h : i.val < 4 then pre.tPrefix ⟨_,h⟩ j else tLast pre u.matrix u.response z j)
    last := unpack (u.ext.rho,u.ext.out)
    scale := u.ext.scale
    partials := fun i => ring (if h : i.val < 4 then u.response.ePrefix ⟨_,h⟩ else eLast u.prepared u.response z)
    response := fun i => ring (z i.1) }

end

end ProtogaLattice.Akita.K30.Change.Wire.Opening

#audit_axioms ProtogaLattice.Akita.K30.Change.Wire.Opening.rings
#audit_axioms ProtogaLattice.Akita.K30.Change.Wire.Opening.ring
#audit_axioms ProtogaLattice.Akita.K30.Change.Wire.Opening.message
