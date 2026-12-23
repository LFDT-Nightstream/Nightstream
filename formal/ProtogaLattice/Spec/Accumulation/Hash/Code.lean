import ProtogaLattice.Spec.Accumulation.Hash.Relation
import ProtogaLattice.Spec.Transcript.Code.Basic
import Mathlib.LinearAlgebra.Pi

/-!
# One code for the commitment and for the accumulation relation

Paper: ePrint 2025/753, Definition 3.6 and Section 3.1's `binary`. Decision record:
`paper/decisions/DR-041-refresh-certificate.md`, sections 1 and 2.

The code commitment (`Spec.Transcript.Code.Basic`) holds a word as `Fin n → A`, one symbol per
leaf of a tree. The accumulation relation (`Spec.Accumulation.Hash.Relation`) holds a word on the
cube `{0,1}^ν`, so that it has a multilinear extension. At `n = 2^ν` the two are one word, read
through the library's `binEquiv`: position `binEquiv ν b` is the point `b`.

* `Code.cubeWord ν`: a word on `2^ν` positions as a word on the cube.
* `Code.LinearCode.onCube`: the relation's code of a commitment's linear code of length `2^ν`. The
  commitment's `LinearCode F k n` stays the one structure with a decoder. The relation's
  `LinearCode K k ν` is built from it and never the other way.

The paper's `binary` has no stated bit order. `binEquiv`'s bit `s` weighs `2^s`, the order that
`padCube` and `FqCCS.toSystem` already take.
-/

namespace ProtogaLattice.RoK.Code

open ProtogaLattice.Exec

/-- A word on `2^ν` positions as a word on the cube: the point `b` has the symbol of position
`binEquiv ν b`. -/
def cubeWord {A : Type*} (ν : ℕ) : (Fin (2 ^ ν) → A) ≃ ((Fin ν → Bool) → A) :=
  Equiv.arrowCongr (binEquiv ν).symm (Equiv.refl A)

/-- The accumulation relation's code of a linear code of length `2^ν`: the same encoder, with
each codeword read on the cube. -/
def LinearCode.onCube {K : Type*} [Field K] {k ν : ℕ} (C : LinearCode K k (2 ^ ν)) :
    Protocols.HashAccumulation.LinearCode K k ν where
  encode := (LinearEquiv.funCongrLeft K K (binEquiv ν)).toLinearMap ∘ₗ C.enc
  injective := fun _ _ h => Function.LeftInverse.injective C.dec_enc
    ((LinearEquiv.funCongrLeft K K (binEquiv ν)).injective h)

end ProtogaLattice.RoK.Code
