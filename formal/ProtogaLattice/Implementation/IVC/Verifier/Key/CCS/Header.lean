import ProtogaLattice.Proofs.IVC.Verifier.Key.CCS.Words
import ProtogaLattice.Implementation.Machines.Bytecode.ByteTime

/-!
# Writing the actual v1 decider CCS dimensions and term list from the key request
-/

namespace ProtogaLattice.Exec.IVC.LaneCost.KeyCCSHeader

open Turing Protocols.IVC BytePipeline ByteTime CompilerModel CompilerCCS

def src (s : BoundedKeyInput) := s.val.bytes
def exp (s : BoundedKeyInput) := s.val.app.logCols
def tail (s : BoundedKeyInput) := s.val.blockDescription
def afterSeed (s : BoundedKeyInput) := MatrixReader.word (exp s) ++ tail s

theorem word (n : ℕ) : bits [n] = MatrixReader.word n := by simp [bits,MatrixReader.word,CellReader.digits]

def terms := bits DimensionWriter.terms
def output (s : BoundedKeyInput) := bits ([2^25,2^exp s] ++ DimensionWriter.terms)

def removeSeed := ByteProgram.routine ([] : List (ByteProgram.Expr 32))

theorem remove : Feasible (controlSize removeSeed.machine) 1 src afterSeed := by
  have r := ByteProgram.feasible ([] : List (ByteProgram.Expr 32)) le_rfl (fun s : BoundedKeyInput => List.ofFn s.val.seed)
    afterSeed (fun _ => []) (fun _ => List.length_ofFn) (fun _ => rfl)
  have input (s : BoundedKeyInput) : List.ofFn s.val.seed ++ afterSeed s = src s := by
    have e := s.val.request_after_seed
    rw [word] at e
    change s.val.bytes.drop 32 = MatrixReader.word (exp s) ++ tail s at e
    rw [src,afterSeed,← e,KeyInput.bytes,List.drop_left' (show (List.ofFn s.val.seed).length=32 from List.length_ofFn)]
  change Feasible (controlSize (ByteProgram.machine ([] : List (ByteProgram.Expr 32)))) 1 src afterSeed
  simpa only [input,List.nil_append] using r

def trim := DimensionWriter.program false 0 (44::terms)

theorem select_exponent : Timed (controlSize trim.tm) (fun s => 2*(afterSeed s).length+4) afterSeed
    (fun s => MatrixReader.word (exp s) ++ terms) := by
  refine ⟨⟨trim⟩,le_rfl,fun s => ?_⟩
  have r := DimensionWriter.time false 0 (44::terms) 0 (exp s) (tail s)
  change Nonempty (TM2OutputsInTime trim.tm (afterSeed s) (some (MatrixReader.word (exp s) ++ terms)) (2*(afterSeed s).length+4))
  simpa only [DimensionWriter.skipped,Bool.false_eq_true,ite_false,List.nil_append,Fin.val_zero,Nat.add_zero,
    MatrixReader.word,List.append_assoc,List.singleton_append,afterSeed,trim] using r

def dimension : BytePipeline.Program Unit Unit (Fin 32 × Bool) := ⟨(),(),(0,false),dimensionMachine.m⟩

theorem size_word : Feasible 335 37 (fun s : BoundedKeyInput => MatrixReader.word (exp s) ++ terms)
    (fun s => MatrixReader.word (2^exp s) ++ terms) := by
  refine ⟨⟨dimension⟩,dimensionMachine_controlSize.le,fun s => ?_⟩
  let e : ColumnExponent := ⟨exp s,by have := s.property; unfold exp; omega⟩
  have r := dimensionMachine_runs e terms
  rw [word,word] at r
  exact ⟨{steps:=dimensionSteps e,steps_le_m:=dimensionSteps_le e,evals_in_steps:=r}⟩

def row := (bits [2^25]).map (ByteProgram.Expr.const (n:=0))

theorem add_rows : Feasible (controlSize (ByteProgram.machine row)) 1
    (fun s : BoundedKeyInput => MatrixReader.word (2^exp s) ++ terms) output := by
  have h := ByteProgram.feasible row le_rfl (fun _ : BoundedKeyInput => []) (fun s => MatrixReader.word (2^exp s) ++ terms)
    (fun _ => bits [2^25]) (fun _ => rfl) (fun _ => by simp only [row,List.map_map]; rfl)
  have eq (s : BoundedKeyInput) : bits [2^25] ++ (MatrixReader.word (2^exp s) ++ terms) = output s := by
    simp only [output,terms,bits,MatrixReader.word,CellReader.digits,List.flatMap_append,List.flatMap_cons,List.flatMap_nil,
      List.append_nil,List.append_assoc]
  simpa only [List.nil_append,eq] using h

noncomputable def control := controlSize removeSeed.machine+controlSize trim.tm+6+335+6+controlSize (ByteProgram.machine row)+6

theorem linear : Timed control (fun s => 2*(src s).length+49) src output := by
  apply Timed.enlarge (((constant remove).thenRun select_exponent).thenRun (constant size_word) |>.thenRun (constant add_rows))
  intro s
  have len : (afterSeed s).length ≤ (src s).length := by
    have h := s.val.request_after_seed
    rw [word] at h
    change s.val.bytes.drop 32 = afterSeed s at h
    rw [← h,List.length_drop]; exact Nat.sub_le ..
  omega

theorem machine : computesWithin control src output (fun s => 2*(src s).length+49) := linear.realizes

theorem actual (s : BoundedKeyInput) :
    (bits (ccsWords s.val.lane.dk.cs)).take (output s).length = output s := by
  rw [KeyCCSWords.words]
  change (bits ((([2^25,2^exp s] ++ DimensionWriter.terms) ++ _) ++ _)).take (output s).length = output s
  rw [List.append_assoc]
  have split (xs ys : List ℕ) : bits (xs++ys) = bits xs ++ bits ys := by simp only [bits,List.flatMap_append]
  rw [split]
  exact List.take_left

end ProtogaLattice.Exec.IVC.LaneCost.KeyCCSHeader
