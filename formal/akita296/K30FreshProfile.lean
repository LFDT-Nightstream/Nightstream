import K30FreshQuadratic
import K30FreshAddress
import K30FreshReadback
import K30FreshExtract

set_option autoImplicit false
set_option maxRecDepth 8192
set_option maxHeartbeats 1000000
set_option synthInstance.maxSize 512

namespace ProtogaLattice.Akita.K30.Fresh

open Exec Exec.IVC Exec.IVC.AdaptiveFoldGame Math Relations Protocols Protocols.IVC
open scoped Matrix
attribute [local instance] Circuit.fact_nonSquare_v1

noncomputable section

namespace Arithmetic

open Classical
open scoped BigOperators

namespace Profile

abbrev E := Fq2 Memory.fieldModulus 2
abbrev Bits := 3 * 2 ^ 16

def nodes {n : ℕ} (h : n ≤ Memory.fieldModulus) : Fin n ↪ E where
  toFun i := ⟨i.castLE h, 0⟩
  inj' := fun _ _ eq => Fin.ext (congrArg (fun x : E => x.re.val) eq)

def interpolation : Fin 17 ↪ E := nodes (by decide)
def samples : Fin (32 * Bits + 1) ↪ E := nodes (by decide)

structure Parameters (Root Proof Link : Type) where
  root : Address.Codec Root 4096
  proof : Address.Codec Proof 16384
  link : Address.Codec Link 16384
  CurveRoot : Type
  CurveProof : Type
  CurveLink : Type
  aux : PCS.Commitment CurveRoot CurveProof CurveLink
  rootBits : CurveRoot ↪ Cube (2 ^ 16)
  linkBits : CurveLink ↪ Cube (2 ^ 16)
  challenge : Curve.State E Bits → (Fin 16 → PCS.Input Root Proof Link) → CurveRoot → E

variable {Root Proof Link : Type} (p : Parameters Root Proof Link)

def Parameters.seal : Seal E Bits interpolation samples :=
  ⟨p.CurveRoot, p.CurveProof, p.CurveLink, p.aux, v1Readings (by decide) interpolation samples⟩

def Parameters.setup : Lane.Setup Root Proof Link E Bits :=
  let a := Address.ticket p.root p.proof p.link
  ⟨a.encode, a.decode, a.decode_iff, interpolation, samples, p.seal, p.challenge⟩

def Parameters.space : p.setup.Space :=
  ⟨Address.fieldBits, p.rootBits, p.linkBits, le_rfl⟩

variable (challenge : Curve.State E Bits →
  (Fin 16 → PCS.Input Root Proof (Fin (2 ^ 64) × Link)) → p.CurveRoot → E)

def Parameters.nonceSetup : Lane.Setup Root Proof (Fin (2 ^ 64) × Link) E Bits :=
  let a := Address.nonceTicket p.root p.proof p.link
  ⟨a.encode, a.decode, a.decode_iff, interpolation, samples, p.seal, challenge⟩

def Parameters.nonceSpace : (p.nonceSetup challenge).Space :=
  ⟨Address.fieldBits, p.rootBits, p.linkBits, le_rfl⟩

end Profile

end Arithmetic

end
end ProtogaLattice.Akita.K30.Fresh

#audit_axioms ProtogaLattice.Akita.K30.Fresh.Arithmetic.Profile.E
#audit_axioms ProtogaLattice.Akita.K30.Fresh.Arithmetic.Profile.Bits
#audit_axioms ProtogaLattice.Akita.K30.Fresh.Arithmetic.Profile.nodes
#audit_axioms ProtogaLattice.Akita.K30.Fresh.Arithmetic.Profile.interpolation
#audit_axioms ProtogaLattice.Akita.K30.Fresh.Arithmetic.Profile.samples
#audit_axioms ProtogaLattice.Akita.K30.Fresh.Arithmetic.Profile.Parameters
#audit_axioms ProtogaLattice.Akita.K30.Fresh.Arithmetic.Profile.Parameters.seal
#audit_axioms ProtogaLattice.Akita.K30.Fresh.Arithmetic.Profile.Parameters.setup
#audit_axioms ProtogaLattice.Akita.K30.Fresh.Arithmetic.Profile.Parameters.space
#audit_axioms ProtogaLattice.Akita.K30.Fresh.Arithmetic.Profile.Parameters.nonceSetup
#audit_axioms ProtogaLattice.Akita.K30.Fresh.Arithmetic.Profile.Parameters.nonceSpace
