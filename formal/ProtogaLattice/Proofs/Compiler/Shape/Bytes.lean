import ProtogaLattice.Proofs.Compiler.Cells.Reader
import ProtogaLattice.Implementation.Transcript.FiatShamir.Seeded

/-!
# Decoding the complete CCS structure tape of HyperNova Definition 12
-/

namespace ProtogaLattice.Exec.IVC.CompilerModel.CompilerCCS

open CellReader (digits)

def binaryValue (bytes : List UInt8) : ℕ :=
  bytes.foldl (fun n b => 2 * n + if b = 49 then 1 else 0) 0

theorem binaryValue_digits (n : ℕ) : binaryValue (digits n) = n := by
  induction n using Nat.strong_induction_on with
  | ind n ih =>
    rcases lt_or_ge n 2 with small | large
    · interval_cases n <;> rfl
    · have prev := ih (n / 2) (Nat.div_lt_self (by omega) (by decide))
      unfold digits binaryValue at *
      rw [Nat.toDigits_of_base_le (by decide) large, List.map_append, List.foldl_append, prev]
      have hd := Nat.mod_lt n (by decide : 0 < 2)
      rcases (show n % 2 = 0 ∨ n % 2 = 1 by omega) with h | h
      · rw [h]; change 2 * (n / 2) + 0 = n; omega
      · rw [h]; change 2 * (n / 2) + 1 = n; omega

theorem split_words (ws : List ℕ) : (bits ws).splitOn 44 = ws.map digits ++ [[]] := by
  induction ws with
  | nil => rfl
  | cons n ws ih =>
    change ((digits n ++ [44]) ++ bits ws).splitOn 44 = _
    rw [List.append_assoc, List.singleton_append, List.splitOn_append_cons_self_of_not_mem
      (CellReader.comma_not_mem n), ih]
    rfl

def readWords (bytes : List UInt8) : List ℕ :=
  ((bytes.splitOn 44).dropLast).map binaryValue

theorem readWords_bits (ws : List ℕ) : readWords (bits ws) = ws := by
  simp [readWords, split_words, List.map_map, Function.comp_def, binaryValue_digits]

def shapeOfWords (ws : List ℕ) : Option Shape := do
  let n :: M :: 4 :: _ := ws | none
  if room : 8 < M then
    let c ← decodeCCS (q := Params.v1Modulus) (n := n) (M := M) (s := 4) ws
    if width : c.w = 4 then some ⟨n,M,c,width,room⟩ else none
  else none

theorem shapeOfWords_ccs (S : Shape) : shapeOfWords (ccsWords S.ccs) = some S := by
  obtain ⟨n,M,C,width,room⟩ := S
  change shapeOfWords (ccsWords C) = _
  unfold shapeOfWords
  simp only [ccsWords, List.cons_append, List.nil_append]
  rw [dite_eq_left room]
  change ((decodeCCS (ccsWords C) : Option (FqCCS Params.v1Modulus n M 4)).bind
    (fun c => if h : c.w = 4 then some (⟨n,M,c,h,room⟩ : Shape) else none)) = _
  simp [width, decodeCCS_ccsWords]

def parseShape (bytes : List UInt8) : Option Shape := do
  let s ← shapeOfWords (readWords bytes)
  if shapeBytes s = bytes then some s else none

theorem parseShape_canonical (bytes : List UInt8) (S : Shape) :
    parseShape bytes = some S ↔ bytes = shapeBytes S := by
  constructor
  · intro accepted
    unfold parseShape at accepted
    cases h : shapeOfWords (readWords bytes) with
    | none => simp [h] at accepted
    | some s =>
      simp only [h, Option.bind_some, Option.bind_eq_bind] at accepted
      split at accepted
      · rename_i agrees
        cases accepted
        exact agrees.symm
      · contradiction
  · rintro rfl
    simp only [parseShape, shapeBytes, readWords_bits, shapeOfWords_ccs, Option.bind_eq_bind,
      Option.bind_some, ite_true]

/-- Decode the tape and then recover the source; an invalid shape or source returns the none tag. -/
def decodeStructureBytes (bytes : List UInt8) : List UInt8 :=
  optionalBytes (fun p : Source => bits p.val.words) ((parseShape bytes).bind readShape)

theorem decodeStructureBytes_shape (S : Shape) : decodeStructureBytes (shapeBytes S) =
    optionalBytes (fun p : Source => bits p.val.words) (encoding.readStructure S) := by
  rw [decodeStructureBytes, (parseShape_canonical _ _).mpr rfl, Option.bind_some]
  rfl

end ProtogaLattice.Exec.IVC.CompilerModel.CompilerCCS
