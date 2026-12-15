import K30FreshStorage
import K30FreshFields
import K30FreshAdvice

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

namespace Domain

variable {Root Proof K : Type} {m : ℕ} [Field K]
  (D : Domain Root Proof K m) (C : Test Root Proof) (a : Application) (seed : List UInt8)
  (space : D.Space) (digest : Digest (D.acc 0) C a seed)

def write (i : Input (D.TypesAt C a seed)) : Capacity.W :=
  D.store C a seed space i
    (Fin.append (Advice.encode a i.witness) (Fields.encode a seed (D.strip C a seed i)))

theorem write_injective (fits : a.block.FitsSpans a.spans)
    (room : 4 * 41 + spanLanes 41 a.spans ≤ 10000000)
    (x y) (hx : D.step C a seed digest x) (hy : D.step C a seed digest y)
    (eq : D.write C a seed space x.1 = D.write C a seed space y.1) : x.1 = y.1 := by
  obtain ⟨same, rest⟩ := D.store_injective C a seed space eq
  have appEq : Advice.encode a x.1.witness = Advice.encode a y.1.witness := by
    funext i
    simpa only [Fin.append_left] using congrFun rest (Fin.castAdd 2000000 i)
  have fields : Fields.encode a seed (D.strip C a seed x.1) =
      Fields.encode a seed (D.strip C a seed y.1) := by
    funext i
    simpa only [Fin.append_right] using congrFun rest (Fin.natAdd 10000000 i)
  have witnesses : x.1.witness = y.1.witness :=
    Advice.encode_injective (a := a) fits room (z := x.1.zi) (z' := y.1.zi)
      hx.2.1 hy.2.1 appEq
  exact D.strip_extra C a seed (Fields.injective a seed _ _ hx.1 hy.1 witnesses fields) same

theorem first (z : Fin 4 → Fin Params.v1Modulus)
    (w : Fin (4 + a.block.k) → Fin Params.v1Modulus) (valid : a.block.valid z w) :
    ∃ x, D.step C a seed digest x ∧ x.1.iteration = 0 := by
  let S := D.staticScheme C a seed digest
  let π : (a.lane seed).types.Proof := ⟨0, 0, 0, 0, 0, 0, 0⟩
  let r : Receipt Root Proof :=
    ⟨C.commit 0 (Fresh.encode 0), fun _ => honestReply C 0 0 0⟩
  let input : Input (D.TypesAt C a seed) :=
    ⟨S.key, 0, z, z, S.default, (0, 0), w, (π, r, D.curve.certify 0 0)⟩
  let next := S.step z w
  let out : Output (D.TypesAt C a seed) :=
    ⟨next, S.default, S.hash ⟨S.key, 1, z, next, S.default⟩⟩
  exact ⟨(input, out), ⟨show 1 < Params.v1Modulus by decide,
    valid, rfl, rfl, .inl ⟨rfl, rfl, rfl⟩⟩, rfl⟩

theorem readback (fits : a.block.FitsSpans a.spans)
    (room : 4 * 41 + spanLanes 41 a.spans ≤ 10000000)
    (z : Fin 4 → Fin Params.v1Modulus) (w : Fin (4 + a.block.k) → Fin Params.v1Modulus)
    (valid : a.block.valid z w) :
    ∃ read : Decoder (D.acc 0) C a seed, ∀ x, D.step C a seed digest x →
      read (D.write C a seed space x.1).val = x := by
  obtain ⟨x, ok, _⟩ := D.first C a seed digest z w valid
  exact D.readback_of_injective C a seed digest ⟨x, ok⟩ _
    (D.write_injective C a seed space digest fits room)

theorem native_readback {i : Fin 4} {g : Exec.IVC.Lane.Change.Layout}
    (d : Change.Native.Certificate i g)
    (h : Digest (D.acc 0) C d.app seed) (fits : d.app.block.FitsSpans d.app.spans)
    (z : Fin 4 → Fin Params.v1Modulus) (w : Fin (4 + d.app.block.k) → Fin Params.v1Modulus)
    (valid : d.app.block.valid z w) :
    ∃ read : Decoder (D.acc 0) C d.app seed, ∀ x, D.step C d.app seed h x →
      read (D.write C d.app seed space x.1).val = x :=
  D.readback C d.app seed space h fits (Advice.shape_bound i) z w valid

theorem recursive (f : Claim (D.acc 0) C a seed) (cap : f.folds + 2 < Params.v1Modulus)
    (z₀ z : Fin 4 → Fin Params.v1Modulus) (w : Fin (4 + a.block.k) → Fin Params.v1Modulus)
    (valid : a.block.valid z w)
    (linked : (a.scheme seed).out f.fresh =
      digest ⟨(a.scheme seed).key, f.folds + 1, z₀, z, f.running⟩)
    (check : (D.staticScheme C a seed digest).verify (a.scheme seed).key
      f.folds f.running f.fresh f.proof = some f.folded) :
    ∃ x, D.step C a seed digest x ∧ x.1.iteration = f.folds + 1 ∧
      x.1.fresh = f.fresh ∧ x.1.proof = f.proof ∧ x.2.runningNext = f.folded := by
  let S := D.staticScheme C a seed digest
  let input : Input (D.TypesAt C a seed) :=
    ⟨S.key, f.folds + 1, z₀, z, f.running, f.fresh, w, f.proof⟩
  let next := S.step z w
  let out : Output (D.TypesAt C a seed) :=
    ⟨next, f.folded, S.hash ⟨S.key, f.folds + 2, z₀, next, f.folded⟩⟩
  exact ⟨(input, out), ⟨cap, valid, rfl, rfl,
    .inr ⟨Nat.succ_pos _, linked, check⟩⟩, rfl, rfl, rfl, rfl⟩

end Domain

end Arithmetic

end
end ProtogaLattice.Akita.K30.Fresh

#audit_axioms ProtogaLattice.Akita.K30.Fresh.Arithmetic.Domain.write
#audit_axioms ProtogaLattice.Akita.K30.Fresh.Arithmetic.Domain.write_injective
#audit_axioms ProtogaLattice.Akita.K30.Fresh.Arithmetic.Domain.first
#audit_axioms ProtogaLattice.Akita.K30.Fresh.Arithmetic.Domain.readback
#audit_axioms ProtogaLattice.Akita.K30.Fresh.Arithmetic.Domain.native_readback
#audit_axioms ProtogaLattice.Akita.K30.Fresh.Arithmetic.Domain.recursive
