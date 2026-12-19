import W24Terminal

set_option autoImplicit false

namespace ProtogaLattice.Akita.Fresh24.W24Terminal

open NightstreamFPrime.Spec.Compression.Akita
open NightstreamFPrime.Spec.Compression.Akita.Replay
open Replayer

@[ext] structure Pair where
  e : ByteArray
  t : ByteArray

namespace Pair

def log (p : Pair) (digest : ByteArray → ByteArray) : Log :=
  [(p.e, digest p.e), (p.t, digest p.t)]

noncomputable def ofLast (b : Last) : Pair := ⟨eInput b.e, tInput terminal b.t⟩

def Valid (p : Pair) : Prop := p.e.size = 544 ∧ p.t.size = 4128

def encode (p : Pair) : ByteArray := p.e ++ p.t

def parse (bytes : ByteArray) : Option Pair :=
  if bytes.size = 4672 then some ⟨bytes.extract 0 544, bytes.extract 544 4672⟩ else none

variable {p q : Pair} {bytes : ByteArray} {pub : Public} {s : Replayer} {full : Array Fq} {b : Last}

theorem valid_ofLast (b : Last) : (ofLast b).Valid := by
  simp only [Valid, ofLast, size_eInput, size_tInput]
  decide

theorem size_encode (valid : p.Valid) : p.encode.size = 4672 := by
  rw [encode, ByteArray.size_append, valid.1, valid.2]

theorem parse_encode (valid : p.Valid) : parse p.encode = some p := by
  rw [parse, ite_eq_left (size_encode valid), encode, ByteArray.extract_append_eq_left valid.1.symm,
    ByteArray.extract_append_eq_right valid.1.symm (by rw [valid.1, valid.2])]

theorem encode_injective (hp : p.Valid) (hq : q.Valid) (same : p.encode = q.encode) : p = q :=
  Option.some.inj ((parse_encode hp).symm.trans ((congrArg parse same).trans (parse_encode hq)))

theorem parse_iff : parse bytes = some p ↔ p.Valid ∧ bytes = p.encode := by
  constructor
  · unfold parse
    split
    · rename_i len
      intro eq
      cases eq
      constructor
      · simp only [Valid, ByteArray.size_extract, len]
        exact ⟨rfl, rfl⟩
      · change bytes = bytes.extract 0 544 ++ bytes.extract 544 4672
        rw [ByteArray.extract_append_extract]
        change bytes = bytes.extract 0 4672
        rw [← len, ByteArray.extract_zero_size]
    · simp
  · rintro ⟨valid, rfl⟩
    exact parse_encode valid

theorem log_ofLast (found : Reconstructed pub s full b) :
    (ofLast b).log pub.digest = completion pub s full := by
  obtain ⟨e, t, blocks, he, ht⟩ := found
  unfold completion
  rw [blocks]
  simp only [log, ofLast, he, ht]

theorem log_checked (found : Reconstructed pub s full b) (digests : Digests pub s b) :
    (ofLast b).log pub.digest = completion pub s full ∧
      Listed ((ofLast b).log pub.digest) s b ∧ ¬ Collision ((ofLast b).log pub.digest) := by
  rw [log_ofLast found]
  exact ⟨rfl, completed found digests⟩

theorem log_eq_iff (found : Reconstructed pub s full b) :
    p.log pub.digest = completion pub s full ↔ p = ofLast b := by
  rw [← log_ofLast found]
  constructor
  · intro eq
    obtain ⟨he, ht⟩ := List.cons.inj eq
    exact Pair.ext (Prod.mk.inj he).1 (Prod.mk.inj (List.cons.inj ht).1).1
  · intro eq
    rw [eq]

theorem parse_log_iff (found : Reconstructed pub s full b) :
    (∃ x, parse bytes = some x ∧ x.log pub.digest = completion pub s full) ↔
      bytes = (ofLast b).encode := by
  simp only [log_eq_iff found, exists_eq_right, parse_iff, valid_ofLast, true_and]

end Pair

#audit_axioms ProtogaLattice.Akita.Fresh24.W24Terminal.Pair.valid_ofLast
#audit_axioms ProtogaLattice.Akita.Fresh24.W24Terminal.Pair.size_encode
#audit_axioms ProtogaLattice.Akita.Fresh24.W24Terminal.Pair.parse_encode
#audit_axioms ProtogaLattice.Akita.Fresh24.W24Terminal.Pair.encode_injective
#audit_axioms ProtogaLattice.Akita.Fresh24.W24Terminal.Pair.parse_iff
#audit_axioms ProtogaLattice.Akita.Fresh24.W24Terminal.Pair.log_ofLast
#audit_axioms ProtogaLattice.Akita.Fresh24.W24Terminal.Pair.log_checked
#audit_axioms ProtogaLattice.Akita.Fresh24.W24Terminal.Pair.log_eq_iff
#audit_axioms ProtogaLattice.Akita.Fresh24.W24Terminal.Pair.parse_log_iff

end ProtogaLattice.Akita.Fresh24.W24Terminal
