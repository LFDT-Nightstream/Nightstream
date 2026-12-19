import W24FactoredPrefix
import tests.Meta.AxiomAudit

set_option autoImplicit false
set_option maxRecDepth 16384
set_option maxHeartbeats 340000

namespace ProtogaLattice.Akita.Fresh24.Transaction.Wire.Native

open Exec
open Exec.Memory (F fieldModulus)
open DirectBytes (roundCounts)
open DirectBytes.Argument (bytesOfField withLength)
local notation "E" => Fq2 fieldModulus 2

abbrev Body (raw : ByteArray) := Factored.Argument raw (fun _ => 4) (fun _ => 7)

private theorem word_unique {x y : F} (h : wordBytes 8 x.val = wordBytes 8 y.val) : x = y := by
  have words := congrArg wordValue h
  have small : fieldModulus ≤ 256 ^ 8 := by decide
  rw [wordValue_wordBytes, wordValue_wordBytes, Nat.mod_eq_of_lt (x.isLt.trans_le small),
    Nat.mod_eq_of_lt (y.isLt.trans_le small)] at words
  exact Fin.ext words

private theorem field_width (x : E) : (bytesOfField x).length = 16 := by
  simp [bytesOfField, length_wordBytes]

private theorem field_unique {x y : E} (h : bytesOfField x = bytesOfField y) : x = y := by
  obtain ⟨a, b⟩ := List.append_inj h ((length_wordBytes 8 _).trans (length_wordBytes 8 _).symm)
  have re := word_unique a
  have im := word_unique b
  cases x
  cases y
  congr

private theorem chunks {n : ℕ} {xs ys : Fin n → List UInt8}
    (same : (List.ofFn xs).flatten = (List.ofFn ys).flatten)
    (width : ∀ i, (xs i).length = (ys i).length) (i : Fin n) : xs i = ys i := by
  induction n with
  | zero => exact i.elim0
  | succ n ih =>
    rw [List.ofFn_succ, List.ofFn_succ, List.flatten_cons, List.flatten_cons] at same
    obtain ⟨first, rest⟩ := List.append_inj same (width 0)
    exact Fin.cases first (ih rest (fun j => width j.succ)) i

private theorem rows_width {n m : ℕ} (a : Fin n → Fin m → E) :
    (List.ofFn fun i => encodeFn bytesOfField m (a i)).flatten.length = n * (m * 16) :=
  length_encodeFn (encodeFn bytesOfField m) (m * 16) (length_encodeFn _ 16 field_width m) n a

private theorem rows_unique {n m : ℕ} {a b : Fin n → Fin m → E}
    (same : (List.ofFn fun i => encodeFn bytesOfField m (a i)).flatten =
      (List.ofFn fun i => encodeFn bytesOfField m (b i)).flatten) : a = b := by
  funext i j
  have row := chunks same (fun _ => by simp only [length_encodeFn _ 16 field_width]) i
  exact field_unique (chunks row (fun _ => (field_width _).trans (field_width _).symm) j)

section

variable {counts : Fin 2 → ℕ} (a b : (g : Fin 2) → Fin (counts g) → Fin 7 → E)

def freshBatchBytes (a : (g : Fin 2) → Fin (counts g) → Fin 7 → E) :=
  (List.ofFn fun g : Fin 2 =>
    (List.ofFn fun i : Fin (counts g) => encodeFn bytesOfField 7 (a g i)).flatten).flatten

private theorem batch_width : (freshBatchBytes a).length = (freshBatchBytes b).length := by
  simp only [freshBatchBytes, List.length_flatten, List.map_ofFn, Function.comp_def,
    length_encodeFn _ 16 field_width]

private theorem batch_unique (same : freshBatchBytes a = freshBatchBytes b) : a = b := by
  funext g
  exact rows_unique (chunks same (fun _ => (rows_width _).trans (rows_width _).symm) g)

theorem transcript_fields {n : ℕ} {p q : List UInt8}
    {freshA freshB : (g : Fin 2) → Fin (counts g) → Fin 7 → E}
    {namedA namedB : Fin n → Fin 5 → E} {wa wb : ByteArray}
    {mainA mainB : Fin 24 → Fin 2 → E} {va vb : E}
    (size : wa.size = wb.size)
    (same : p ++ freshBatchBytes freshA ++ (List.ofFn fun i => encodeFn bytesOfField 5 (namedA i)).flatten ++
        withLength wa ++ wordBytes 8 24 ++
        (List.ofFn fun i => encodeFn bytesOfField 2 (mainA i)).flatten ++ bytesOfField va =
      q ++ freshBatchBytes freshB ++ (List.ofFn fun i => encodeFn bytesOfField 5 (namedB i)).flatten ++
        withLength wb ++ wordBytes 8 24 ++
        (List.ofFn fun i => encodeFn bytesOfField 2 (mainB i)).flatten ++ bytesOfField vb) :
    freshA = freshB ∧ namedA = namedB ∧ wa = wb ∧ mainA = mainB ∧ va = vb := by
  obtain ⟨headPart, value⟩ := List.append_inj' same ((field_width _).trans (field_width _).symm)
  obtain ⟨headPart, main⟩ := List.append_inj' headPart ((rows_width _).trans (rows_width _).symm)
  have headPart := (List.append_inj' headPart rfl).1
  obtain ⟨headPart, witness⟩ := List.append_inj' headPart (by
    simp only [withLength, List.length_append, length_wordBytes, Array.length_toList,
      ByteArray.size_data, size])
  obtain ⟨headPart, named⟩ := List.append_inj' headPart ((rows_width _).trans (rows_width _).symm)
  have fresh := (List.append_inj' headPart (batch_width freshA freshB)).2
  unfold withLength at witness
  rw [size] at witness
  exact ⟨batch_unique freshA freshB fresh, rows_unique named,
    ByteArray.ext (Array.toList_inj.mp (List.append_cancel_left witness)),
    rows_unique main, field_unique value⟩

end

variable {raw other : ByteArray} (a : Body raw) (b : Body other)

theorem prefix_fields (same : a.beforeOpening .compact = b.beforeOpening .compact) :
    a.fresh = b.fresh ∧ a.named = b.named ∧ a.witness.payload = b.witness.payload ∧
      a.main = b.main ∧ a.value = b.value := by
  unfold Factored.Argument.beforeOpening at same
  exact transcript_fields (counts := roundCounts) (a.canonical.1.trans b.canonical.1.symm) same

end ProtogaLattice.Akita.Fresh24.Transaction.Wire.Native

#audit_axioms ProtogaLattice.Akita.Fresh24.Transaction.Wire.Native.transcript_fields
#audit_axioms ProtogaLattice.Akita.Fresh24.Transaction.Wire.Native.prefix_fields
