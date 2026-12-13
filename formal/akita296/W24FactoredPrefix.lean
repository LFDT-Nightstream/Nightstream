import W24FactoredBytes

set_option autoImplicit false
namespace ProtogaLattice.Akita.Fresh24.Factored
open ProtogaLattice.Exec
open DirectBytes (Widths Blob roundCounts)
open DirectBytes.Argument (bytesOfField withLength)

variable {raw other : ByteArray} {widths : Widths} {tails : Tails} {version : Version}

private theorem field_width (a : Fq2 Memory.fieldModulus 2) : (bytesOfField a).length = 16 := by
  simp [bytesOfField, length_wordBytes]

private theorem input_width (ws : List (Fin Memory.fieldModulus)) :
    (ws.flatMap fun w => wordBytes 8 w.val).length = ws.length * 8 := by
  induction ws with
  | nil => rfl
  | cons _ _ ih => simp only [List.flatMap_cons, List.length_append, length_wordBytes,
      ih, List.length_cons]; omega

theorem before_length (a : Argument raw widths tails) (b : Argument other widths tails) :
    (a.beforeOpening version).length = (b.beforeOpening version).length := by
  have witness : a.witness.payload.size = b.witness.payload.size :=
    a.canonical.1.trans b.canonical.1.symm
  simp only [Argument.beforeOpening, List.length_append, withLength, length_wordBytes,
    Array.length_toList, ByteArray.size_data, witness, field_width,
    encodeFn, List.length_flatten, List.map_ofFn,
    Function.comp_def, input_width, List.length_ofFn]

private theorem blob_bound (span : Blob raw) : span.payload.size < 256 ^ 8 := by
  have canonical := span.canonicalLength
  have fits := span.fits
  rw [Blob.payload, ByteArray.size_extract, Blob.stop, min_eq_left fits]
  exact lt_of_le_of_lt (by omega) (canonical.trans_le (by decide))

private theorem splitLength {p q a b ext : List UInt8} (len : p.length = q.length)
    (ha : a.length < 256 ^ 8) (hb : b.length < 256 ^ 8)
    (eq : (p ++ (wordBytes 8 a.length ++ a)) ++ ext = q ++ (wordBytes 8 b.length ++ b)) :
    ext.length = 0 := by
  have first := congrArg (fun xs => (xs.drop q.length).take 8) eq
  rw [List.append_assoc, List.drop_left' len, List.drop_left, List.append_assoc,
    List.take_left' (length_wordBytes 8 _), List.take_left' (length_wordBytes 8 _)] at first
  have values := congrArg wordValue first
  rw [wordValue_wordBytes, wordValue_wordBytes, Nat.mod_eq_of_lt ha, Nat.mod_eq_of_lt hb] at values
  have total := congrArg List.length eq
  simp only [List.length_append, length_wordBytes, len, values] at total
  omega

theorem reject_trailing {a : Argument raw widths tails}
    (decoded : decode version raw widths tails = some a) (extra : ByteArray) (positive : 0 < extra.size) :
    decode version (raw ++ extra) widths tails = none := by
  cases h : decode version (raw ++ extra) widths tails with
  | none => rfl
  | some b =>
    have eq := congrArg (fun t : ByteArray => t.data.toList)
      ((congrArg (fun t => t ++ extra) (original decoded).1).trans (original h).1.symm)
    simp only [Argument.encode, ByteArray.data_append, Array.toList_append, List.toList_toArray,
      withLength] at eq
    have bad := splitLength (a := a.akita.payload.data.toList) (b := b.akita.payload.data.toList)
      (before_length (version := version) a b) (by simpa using blob_bound a.akita)
      (by simpa using blob_bound b.akita) (ext := extra.data.toList) (by simpa using eq)
    simp only [Array.length_toList, ByteArray.size_data] at bad
    omega

#audit_axioms ProtogaLattice.Akita.Fresh24.Factored.before_length
#audit_axioms ProtogaLattice.Akita.Fresh24.Factored.reject_trailing

end ProtogaLattice.Akita.Fresh24.Factored
