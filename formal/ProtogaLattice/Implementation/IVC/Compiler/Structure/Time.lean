import ProtogaLattice.Implementation.IVC.Compiler.Shape.ReadShape
import ProtogaLattice.Proofs.Compiler.Gates.Scan
import ProtogaLattice.Implementation.IVC.Compiler.Gates.PrepareGates

/-!
# Polynomial-time structure decoding for the reversible v1 CCS compiler
-/

namespace ProtogaLattice.Exec.IVC.CompilerModel.CompilerCCS.StructureTime

open Protocols.IVC BytePipeline
open DimensionReader (headerMatches)

def dimensions := ValidatePayload.program DimensionReader.program

def payload (s : Shape) := ValidatePayload.answer
  (headerMatches s.rows s.cols (shapeWords s)) (bits (shapeWords s))

theorem dimensions_run : dimensions.Computes HeadedMetadata.tape payload := by
  refine ⟨Polynomial.C 6 * Polynomial.X + Polynomial.C 12, fun s => ?_⟩
  let ws := shapeWords s
  have input : HeadedMetadata.tape s =
      KeepHeader.header (CellReader.digits s.rows) (CellReader.digits s.cols) ++ bits ws := by
    simp [HeadedMetadata.tape, ws, ShapeMatrix.bits_cons, KeepHeader.header, MatrixReader.word, List.append_assoc]
  have run := DimensionReader.program_run s.rows s.cols ws
  change Nonempty (Turing.TM2OutputsInTime DimensionReader.program.tm (HeadedMetadata.tape s) _ _) at run
  rw [input] at run
  obtain ⟨cert⟩ := ValidatePayload.validate_time DimensionReader.program _ _ _ (CellReader.comma_not_mem s.rows)
    (CellReader.comma_not_mem s.cols) _ _ run
  rw [← input] at cert
  refine ⟨{ steps := cert.steps, evals_in_steps := cert.evals_in_steps, steps_le_m := cert.steps_le_m.trans ?_ }⟩
  simp only [Polynomial.eval_add, Polynomial.eval_mul, Polynomial.eval_C, Polynomial.eval_X]
  change 3 * (HeadedMetadata.tape s).length + 8 + 3 * (HeadedMetadata.tape s).length + 4 ≤ _
  omega

structure Request where
  count : ℕ
  bound : ℕ
  words : List ℕ

def request (r k : ℕ) (ws : List ℕ) : Request :=
  match ws with
  | a :: n :: xs => if headerMatches r k (a::n::xs) then ⟨n,4+a,xs⟩ else ⟨0,0,[]⟩
  | _ => ⟨0,0,[]⟩

def args (s : Shape) := request s.rows s.cols (shapeWords s)

def ready (s : Shape) := bits ((args s).count :: (args s).bound :: (args s).words)

theorem prepare_run : PrepareGates.program.Computes payload ready := by
  refine ⟨Polynomial.C 3 * Polynomial.X + Polynomial.C 8, fun s => ?_⟩
  simp only [Polynomial.eval_add, Polynomial.eval_mul, Polynomial.eval_C, Polynomial.eval_X]
  unfold payload ready args
  generalize shapeWords s = ws
  have failure : Nonempty (Turing.TM2OutputsInTime PrepareGates.program.tm [(0 : UInt8)]
      (some (bits [0,0])) (3 * [(0 : UInt8)].length + 8)) := by
    obtain ⟨r⟩ := PrepareGates.rejected
    exact ⟨{steps := r.steps, evals_in_steps := r.evals_in_steps, steps_le_m := r.steps_le_m.trans (by decide)}⟩
  cases ws with
  | nil => exact failure
  | cons a ws =>
    cases ws with
    | nil => exact failure
    | cons n xs =>
      cases h : headerMatches s.rows s.cols (a::n::xs) with
      | false => simp only [request, h, Bool.false_eq_true, ite_false, ValidatePayload.answer]; exact failure
      | true => simp only [request, h, ite_true, ValidatePayload.answer]; exact PrepareGates.prepared a n xs

theorem checked_request (r k : ℕ) (ws : List ℕ) :
    let g := request r k ws
    Validation.scan g.count g.bound g.words = Validation.check r k ws := by
  cases ws with
  | nil => rfl
  | cons a ws =>
    cases ws with
    | nil => rfl
    | cons n xs =>
      by_cases h : 4*n+10 = r ∧ a+n+9 = k
      · have col : 9+(a+n) = k := by omega
        simp [request, headerMatches, Validation.check, h, col]
      · have no : ¬ (9+(a+n) = k ∧ 4*n+10 = r) := by omega
        simp [request, headerMatches, Validation.check, h, no, Validation.scan, Validation.finish]

def validator := thenRun (thenRun dimensions PrepareGates.program) GateScan.program

theorem validator_run : validator.Computes HeadedMetadata.tape StructureReader.validByte := by
  have scan := GateScan.program_run (fun s => (args s).count) (fun s => (args s).bound) (fun s => (args s).words)
  have joined := (dimensions_run.thenRun _ _ prepare_run).thenRun _ _ scan
  have out : (fun s : Shape => [if Validation.scan (args s).count (args s).bound (args s).words then
      (1 : UInt8) else (0 : UInt8)]) = StructureReader.validByte := by
    funext s
    unfold args StructureReader.validByte StructureReader.accepted
    rw [checked_request]
  rw [← out]
  exact joined

theorem decoder_of_validator {K L V : Type} [DecidableEq K] [Fintype K] [Fintype L] [Fintype V]
    (p : BytePipeline.Program K L V) (h : p.Computes HeadedMetadata.tape StructureReader.validByte) :
    polytime shapeBytes (optionalBytes (fun x : Source => bits x.val.words)) readShape :=
  HeadedMetadata.polytime_of_run (StructureReader.reader p) _ _ _ (StructureReader.readShape_run p h)

/-- HyperNova Definition 12. The input is an arbitrary typed CCS serialized by shapeBytes.
A single finite byte machine returns the canonical source or the one-byte rejection tag. -/
theorem readShape_polytime : polytime shapeBytes (optionalBytes (fun p : Source => bits p.val.words)) readShape :=
  decoder_of_validator validator validator_run

end ProtogaLattice.Exec.IVC.CompilerModel.CompilerCCS.StructureTime
