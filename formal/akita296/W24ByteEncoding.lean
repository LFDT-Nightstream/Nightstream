import W24ByteOracle
import W24ShortDigest

set_option autoImplicit false
set_option maxRecDepth 8192

namespace ProtogaLattice.Akita.Fresh24.Factored.Small.Ideal.Short

open NightstreamFPrime.Spec.Compression.Akita
open NightstreamFPrime.Spec.Compression.Akita.Replay
open Replayer W24Terminal

noncomputable section

private def decodeInput (x : ByteArray) : Input :=
  if x.size = 544 then .inl (atom x) else .inr (stripe x)

theorem encodeInput_atom_size (e : Atom) : (encodeInput (.inl e)).size = 544 := by
  rw [encodeInput, size_eInput]
  decide

theorem encodeInput_stripe_size (t : Stripe) : (encodeInput (.inr t)).size = 4128 := by
  rw [encodeInput, size_tInput]
  decide

private theorem decode_encode (m : Input) : decodeInput (encodeInput m) = m := by
  cases m with
  | inl e => rw [decodeInput, encodeInput_atom_size, ite_eq_left rfl, encodeInput, atom_input]
  | inr t =>
    rw [decodeInput, encodeInput_stripe_size, ite_eq_right (by decide), encodeInput, stripe_input]
    apply congrArg Sum.inr
    funext i
    rw [dite_eq_left i.isLt]

theorem encodeInput_injective : Function.Injective encodeInput :=
  Function.LeftInverse.injective decode_encode

private def readInput (x : ByteArray) : Option Input :=
  if x.size = 544 ∨ x.size = 4128 then
    let m := decodeInput x
    if encodeInput m = x then some m else none
  else none

def encoding : Digest.ByteOracle.Encoding Input where
  pack := encodeInput
  read := readInput
  left m := by
    have size : (encodeInput m).size = 544 ∨ (encodeInput m).size = 4128 := by
      cases m with
      | inl e => exact .inl (encodeInput_atom_size e)
      | inr t => exact .inr (encodeInput_stripe_size t)
    simp only [readInput, ite_eq_left size, decode_encode, ↓reduceIte]
  sound x m h := by
    unfold readInput at h
    split at h
    · dsimp only at h
      split at h
      · cases h
        assumption
      · contradiction
    · contradiction

theorem encoding_read_some (x : ByteArray) (m : Input) :
    encoding.read x = some m ↔ encodeInput m = x :=
  ⟨encoding.sound x m, fun h => h ▸ encoding.left m⟩

theorem encoding_read_none (x : ByteArray) :
    encoding.read x = none ↔ x ∉ Set.range encodeInput := by
  constructor
  · rintro h ⟨m, eq⟩
    rw [(encoding_read_some x m).mpr eq] at h
    contradiction
  · intro h
    cases eq : encoding.read x with
    | none => rfl
    | some m => exact (h ⟨m, encoding.sound x m eq⟩).elim

theorem encoding_read_bad_length (x : ByteArray) (he : x.size ≠ 544) (ht : x.size ≠ 4128) :
    encoding.read x = none :=
  ite_eq_right (not_or.mpr ⟨he, ht⟩)

theorem encoding_read_atom (x : ByteArray) (size : x.size = 544) :
    encoding.read x = none ↔ encodeInput (.inl (atom x)) ≠ x := by
  change readInput x = none ↔ _
  simp only [readInput, decodeInput, size, ↓reduceIte, true_or]
  split <;> simp_all only [ne_eq, not_true_eq_false, not_false_eq_true, reduceCtorEq]

theorem encoding_read_stripe (x : ByteArray) (size : x.size = 4128) :
    encoding.read x = none ↔ encodeInput (.inr (stripe x)) ≠ x := by
  change readInput x = none ↔ _
  simp only [readInput, decodeInput, size, ↓reduceIte, or_true, show ¬(4128 : ℕ) = 544 by decide]
  split <;> simp_all only [ne_eq, not_true_eq_false, not_false_eq_true, reduceCtorEq]

#audit_axioms ProtogaLattice.Akita.Fresh24.Factored.Small.Ideal.Short.encoding_read_atom
#audit_axioms ProtogaLattice.Akita.Fresh24.Factored.Small.Ideal.Short.encoding_read_stripe
#audit_axioms ProtogaLattice.Akita.Fresh24.Factored.Small.Ideal.Short.encodeInput_atom_size
#audit_axioms ProtogaLattice.Akita.Fresh24.Factored.Small.Ideal.Short.encodeInput_stripe_size
#audit_axioms ProtogaLattice.Akita.Fresh24.Factored.Small.Ideal.Short.encodeInput_injective
#audit_axioms ProtogaLattice.Akita.Fresh24.Factored.Small.Ideal.Short.encoding
#audit_axioms ProtogaLattice.Akita.Fresh24.Factored.Small.Ideal.Short.encoding_read_some
#audit_axioms ProtogaLattice.Akita.Fresh24.Factored.Small.Ideal.Short.encoding_read_none
#audit_axioms ProtogaLattice.Akita.Fresh24.Factored.Small.Ideal.Short.encoding_read_bad_length

end
end ProtogaLattice.Akita.Fresh24.Factored.Small.Ideal.Short
