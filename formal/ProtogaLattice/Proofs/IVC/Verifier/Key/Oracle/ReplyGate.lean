import ProtogaLattice.Proofs.IVC.Verifier.Key.Oracle.Address
import ProtogaLattice.Proofs.IVC.Verifier.Key.Oracle.Reply

/-! # Deciding whether a raw DR-011 reply has enough acceptable words for programming -/

namespace ProtogaLattice.Exec.IVC.LaneCost.KeyOracleReplyGate

open IdealDR011 Protocols.IVC BytePipeline ByteProgram
open KeyOracleAddress (flag boundTest boundTest_eval)
open KeyOracleRawMachine (serialize)

private def wordTest (i : Position) : Expr 672 :=
  boundTest (window 672 (8*i.val) 8 (by omega)) Params.v1Modulus

private def count : List Position → Expr 672
  | [] => .const 0
  | i :: is => .binary (· + ·) (wordTest i) (count is)

private def gate := Expr.unary (fun b => flag (decide (64 ≤ b.toNat))) (count (List.finRange 84))

private def program := gate :: window 672 0 672 (by decide)

def enabled (s : Stream) := flag (decide (64 ≤ (accepted (rejected s)).length))

private theorem wire (s : Stream) : serialize s = (List.ofFn s).flatMap (fun w => wordBytes 8 w.val) := by
  simp only [KeyOracleRawMachine.serialize,words,List.ofFn_eq_map,List.flatMap_map]

private theorem size (s : Stream) : (serialize s).length = 672 := by
  rw [wire,SeededKeyMatrix.uniform_length (List.ofFn s) (fun w => wordBytes 8 w.val) 8 (fun w => length_wordBytes 8 w.val),List.length_ofFn]

private theorem word_eval (s : Stream) (i : Position) :
    eval (registers (serialize s) (size s)) (wordTest i) = flag (decide ((s i).val < Params.v1Modulus)) := by
  rw [wordTest,boundTest_eval,window_bytes,registers_bytes,wire,take_drop_flatMap_wordBytes _ _ (by simp),
    List.getElem_ofFn,wordValue_wordBytes,Nat.mod_eq_of_lt (show (s i).val < 256^8 from (s i).isLt)]

private theorem count_eval (s : Stream) (is : List Position) :
    eval (registers (serialize s) (size s)) (count is) =
      UInt8.ofNat (is.filter (fun i => (s i).val < Params.v1Modulus)).length := by
  induction is with
  | nil => rfl
  | cons i is ih =>
    simp only [count,eval,word_eval,ih,List.filter_cons]
    split <;> simp_all [flag,List.length_cons,UInt8.ofNat_add,add_comm]

private theorem correct (s : Stream) : program.map (eval (registers (serialize s) (size s))) =
    enabled s :: serialize s := by
  have accept : (List.finRange 84).filter (fun i => decide ((s i).val < Params.v1Modulus)) = accepted (rejected s) := by
    apply List.filter_congr
    intro i _
    simp [rejected]
  have upper : (accepted (rejected s)).length < 256 := by
    rw [← accept]
    have h := List.length_filter_le (fun i => decide ((s i).val < Params.v1Modulus)) (List.finRange 84)
    simp only [List.length_finRange] at h
    omega
  simp only [program,List.map_cons,gate,eval,count_eval,accept,UInt8.toNat_ofNat',Nat.mod_eq_of_lt upper,
    enabled,window_bytes,registers_bytes,List.drop_zero,List.take_of_length_le (size s).le]

set_option maxRecDepth 4096 in
private theorem budget : controlSize (machine program) = 179780 := by
  rw [control_size]
  simp only [program,List.map_cons,List.sum_cons,window_nodes]
  decide

theorem test {α : Type} (raw : α → Stream) (tail : α → List UInt8) :
    Feasible 179780 1 (fun p => serialize (raw p) ++ tail p)
      (fun p => (enabled (raw p) :: serialize (raw p)) ++ tail p) :=
  feasible program budget.le (fun p => serialize (raw p)) tail (fun p => enabled (raw p) :: serialize (raw p))
    (fun p => size (raw p)) (fun p => correct (raw p))

theorem gate_machine :
    computesWithin 179780 (fun p : Stream × Coefficients => serialize p.1 ++ (KeyOracleReply.coefficients p.2).flatten)
      (fun p => enabled p.1 :: (serialize p.1 ++ (KeyOracleReply.coefficients p.2).flatten)) (fun _ => 1) :=
  ByteProgram.realizes (test Prod.fst (fun p => (KeyOracleReply.coefficients p.2).flatten))

end ProtogaLattice.Exec.IVC.LaneCost.KeyOracleReplyGate
