import ProtogaLattice.Implementation.IVC.Verifier.Key.Columns.Coefficient
import ProtogaLattice.Implementation.Machines.Bytecode.ByteSegments

/-!
# Replacing a linear form's term count with a column-zero term for its constant
-/

namespace ProtogaLattice.Exec.IVC.LaneCost.KeyTermHeader

open Turing Protocols.IVC BytePipeline CompilerModel CompilerCCS CellReader ByteSegments

abbrev Pair := ℕ × F

def record (p : Pair) := MatrixReader.word p.1 ++ MatrixReader.word p.2.val

def records (f : Circuit.Lin Params.v1Modulus) : List Pair := (0,f.const)::f.terms

def instructions : Fin 3 → Action (Fin 3)
  | 0 => .read .word (· == .a) 1
  | 1 => .read .word (fun _ => false) 2
  | 2 => .write .a (MatrixReader.word 0) none

def header := ByteSegments.program 0 instructions

theorem safe (n : ℕ) (x : UInt8) (h : x ∈ digits n) : some x ≠ Mode.word.delimiter := by
  change some x ≠ some 44
  exact fun e => comma_not_mem n (Option.some.inj e ▸ h)

theorem terms (xs : List Pair) : bits (xs.flatMap fun t => [t.1,t.2.val]) = xs.flatMap record := by
  induction xs with
  | nil => rfl
  | cons x xs ih =>
    rw [List.flatMap_cons,ShapeMatrix.bits_append,ih,List.flatMap_cons,record,ShapeMatrix.bits_cons,KeyCCSHeader.word]

theorem run (f : Circuit.Lin Params.v1Modulus) : Nonempty (TM2OutputsInTime header.tm (bits (linWords f))
    (some ((records f).flatMap record)) (3*(bits (linWords f)).length+3)) := by
  let a := f.const.val
  let k := f.terms.length
  let xs := f.terms.flatMap record
  let mask (j : Slot) := j == .a
  let buf : Buffers := fun j => if j=.a then (MatrixReader.word a).reverse else []
  have h := ByteSegments.read 0 instructions 0 1 .word mask (digits a) (MatrixReader.word k ++ xs)
    (fun _ => []) rfl (safe a) (by simp)
  have eq1 : saved mask (kept .word (digits a)) (fun _ => []) = buf := by
    funext j; cases j <;> simp [mask,saved,kept,buf,MatrixReader.word]
  rw [eq1] at h
  have j := ByteSegments.read 0 instructions 1 2 .word (fun _ => false) (digits k) xs buf rfl (safe k) (by simp)
  have eq2 : saved (fun _ => false) (kept .word (digits k)) buf = buf := by rfl
  rw [eq2] at j
  have w := ByteSegments.write 0 instructions 2 none .a (MatrixReader.word 0) xs buf rfl
  have clean : clear .a buf = fun _ => [] := by funext s; cases s <;> rfl
  have keptA : buf .a = (MatrixReader.word a).reverse := by rfl
  rw [clean,keptA,List.reverse_reverse,List.length_reverse] at w
  have form (n : ℕ) (t : List UInt8) : digits n ++ boundary .word t = MatrixReader.word n ++ t := by
    simp [boundary,Mode.delimiter,MatrixReader.word,List.append_assoc]
  rw [form] at h j
  have all := ByteSegments.trans 0 instructions h (ByteSegments.trans 0 instructions j w)
  have inEq : bits (linWords f) = MatrixReader.word a ++ (MatrixReader.word k ++ xs) := by
    rw [linWords,ShapeMatrix.bits_cons,ShapeMatrix.bits_cons,terms]
  have outEq : (records f).flatMap record = MatrixReader.word 0 ++ (MatrixReader.word a ++ xs) := by
    simp only [records,List.flatMap_cons,record,List.append_assoc]; rfl
  refine ⟨{steps:=(digits a).length+1+((digits k).length+1+((MatrixReader.word a).length+1)),evals_in_steps:=?_,steps_le_m:=?_}⟩
  · change BlockMap.Runs header.tm (initList header.tm _) (haltList header.tm _) _
    erw [inEq,outEq,ByteSegments.init,ByteSegments.halt]
    exact all
  · rw [inEq,List.length_append,List.length_append,MatrixReader.word_length,MatrixReader.word_length]; omega

end ProtogaLattice.Exec.IVC.LaneCost.KeyTermHeader
