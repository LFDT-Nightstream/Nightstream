import ProtogaLattice.Spec.Security.ModuleSIS.Experiment
import ProtogaLattice.Proofs.IVC.Verifier.Key.Oracle.ReplyMachine

/-! # Column-first byte encoding of the uniform Module-SIS matrix -/

namespace ProtogaLattice.Exec.IVC.LaneCost.KeyOracleMatrixTape

open IdealDR011 AdaptiveFoldGame.ModuleSISExperiment

def cell (a : MatrixInput) (c : Fin (2^19)) (r : Fin 17) :=
  (List.ofFn (a c r)).flatMap (fun z => wordBytes 8 z.val)

def column (a : MatrixInput) (c : Fin (2^19)) := (List.finRange 17).flatMap (cell a c)

def bytes (a : MatrixInput) := (List.finRange (2^19)).flatMap (column a)

def index (e : Entry) := 17*e.2.val + e.1.val

theorem cell_size (a : MatrixInput) (c : Fin (2^19)) (r : Fin 17) : (cell a c r).length = 512 := by
  rw [cell,SeededKeyMatrix.uniform_length _ (fun z : ZMod Params.v1Modulus => wordBytes 8 z.val) 8
    (fun _ => length_wordBytes ..),List.length_ofFn]

theorem cell_reply (a : MatrixInput) (e : Entry) :
    cell a e.2 e.1 = (KeyOracleReply.coefficients (entries a e)).flatten := by
  rw [cell,List.flatMap_def,List.map_ofFn]
  rfl

theorem column_size (a : MatrixInput) (c : Fin (2^19)) : (column a c).length = 8704 := by
  rw [column,SeededKeyMatrix.uniform_length _ _ 512 (cell_size a c),List.length_finRange]

theorem size (a : MatrixInput) : (bytes a).length = 4563402752 := by
  rw [bytes,SeededKeyMatrix.uniform_length _ _ 8704 (column_size a),List.length_finRange]
  decide

private theorem drop_block {α : Type} (xs : List α) (f : α → List UInt8) (w : ℕ)
    (width : ∀ x, (f x).length = w) (i : ℕ) (h : i < xs.length) :
    (xs.flatMap f).drop (w*i) = f xs[i] ++ ((xs.drop (i+1)).flatMap f) := by
  induction xs generalizing i with
  | nil => simp at h
  | cons x xs ih =>
    cases i with
    | zero => simp
    | succ i =>
      rw [List.flatMap_cons,Nat.mul_succ,Nat.add_comm,← List.drop_drop,List.drop_left' (width x)]
      exact ih i (by simpa using h)

theorem lookup (a : MatrixInput) (e : Entry) :
    ((bytes a).drop (512*index e)).take 512 = (KeyOracleReply.coefficients (entries a e)).flatten := by
  rw [← cell_reply,show 512*index e = 8704*e.2.val + 512*e.1.val by unfold index; omega,
    ← List.drop_drop,bytes,drop_block _ _ _ (column_size a) _ (by simp),List.getElem_finRange]
  change (((column a e.2 ++ _).drop (512*e.1.val)).take 512) = _
  have room : 512*e.1.val ≤ (column a e.2).length := by rw [column_size]; have := e.1.isLt; omega
  rw [List.drop_append_of_le_length room,column,drop_block _ _ _ (cell_size a e.2) _ (by simp),List.getElem_finRange, List.append_assoc]
  exact List.take_left' (cell_size a e.2 e.1)

end ProtogaLattice.Exec.IVC.LaneCost.KeyOracleMatrixTape
