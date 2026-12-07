import ProtogaLattice.Proofs.IVC.Verifier.Key.Columns.PlacedCoefficient
import ProtogaLattice.Implementation.IVC.Compiler.Rows.Compare

/-!
# Checking the application's declared column width from the original v1 setup request
-/

namespace ProtogaLattice.Exec.IVC.LaneCost.KeyInputColumn

open Turing Protocols.IVC BytePipeline BytePolynomial ByteTime CompilerModel CompilerCCS
open KeyPreparation (input)
open CellReader (digits)
open MatrixReader (word)

def count (s : BoundedKeyInput) := s.val.app.block.k

theorem middle : Computes input (fun s => KeyInputLayout.afterExp s.val) := by
  refine ⟨⟨KeyInputLayout.first⟩,Polynomial.X+2,fun s => ?_⟩
  obtain ⟨r⟩ := KeyInputLayout.first_time s.val
  refine ⟨{r with steps_le_m:=r.steps_le_m.trans ?_}⟩
  simp only [Polynomial.eval_add,Polynomial.eval_X,Polynomial.eval_ofNat,input,KeyInputLayout.input_form,
    List.length_append,List.length_ofFn,List.length_cons]; omega

def keep := DimensionWriter.program false 0 [44]

theorem count_word : Computes input (fun s => word (count s)) := by
  apply middle.follow
  refine ⟨⟨keep⟩,2*Polynomial.X+4,fun s => ?_⟩
  have r := DimensionWriter.time false 0 [44] 0 (count s) (KeyInputLayout.rest s.val)
  simp only [DimensionWriter.skipped,Bool.false_eq_true,ite_false,List.nil_append,Fin.val_zero,Nat.add_zero] at r
  simp only [Polynomial.eval_add,Polynomial.eval_mul,Polynomial.eval_X,Polynomial.eval_ofNat,
    KeyInputLayout.afterExp,KeyCCSHeader.word]
  exact r

def compare : Program (Option Bool) (Option Bool) RowCompare.Register :=
  ⟨none,some false,RowCompare.init,RowCompare.machine.m⟩

def threshold (i : ℕ) := i+1-9

theorem decision (i k : ℕ) : threshold i ≤ k ↔ i < 1+4+4+k := by unfold threshold; omega

theorem compare_count (i : ℕ) : Computes (fun s : BoundedKeyInput => word (threshold i) ++ word (count s))
    (fun s => [if i<s.val.app.block.width then (1:UInt8) else 0]) := by
  refine ⟨⟨compare⟩,2*Polynomial.X+3,fun s => ?_⟩
  have h := RowCompare.compare_words (threshold i) (count s) []
  have src : bits [threshold i,count s] ++ [] = word (threshold i) ++ word (count s) := by
    rw [List.append_nil,ShapeMatrix.bits_cons,KeyCCSHeader.word]
  let result (x y : List UInt8) := Nonempty (TM2OutputsInTime compare.tm x (some y) (RowCompare.compareSteps (threshold i) (count s)))
  have dst : [(if threshold i ≤ count s then (1:UInt8) else 0)] = [(if i<s.val.app.block.width then (1:UInt8) else 0)] := by
    have eq : threshold i ≤ count s ↔ i<s.val.app.block.width := decision i (count s)
    by_cases fits : i<s.val.app.block.width
    · simp [fits,eq.mpr fits]
    · simp [fits,mt eq.mp fits]
  have h' := Eq.mp (congrArg₂ result src dst) h
  obtain ⟨r⟩ := h'
  refine ⟨{r with steps_le_m:=r.steps_le_m.trans ?_}⟩
  simp only [RowCompare.compareSteps,Polynomial.eval_add,Polynomial.eval_mul,Polynomial.eval_X,Polynomial.eval_ofNat,
    List.length_append,MatrixReader.word_length]; omega

theorem fits (i : ℕ) : Computes input (fun s => [if i<s.val.app.block.width then (1:UInt8) else 0]) :=
  ((KeyCCSWriter.constant_output (word (threshold i))).append count_word).follow (compare_count i)

end ProtogaLattice.Exec.IVC.LaneCost.KeyInputColumn
