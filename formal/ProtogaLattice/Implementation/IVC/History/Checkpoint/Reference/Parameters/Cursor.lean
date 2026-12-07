import ProtogaLattice.Implementation.IVC.History.Checkpoint.Reference.Parameters.Rows

/-! # Reading a sparse matrix cursor on the kind-14 argument tape -/

namespace ProtogaLattice.Exec.IVC.CheckpointParameterCursor
open AdaptiveFoldGame PhysicalBitProgram Protocols.IVC CheckpointParameterCell
open FoldProjectionMachine (frame)
local notation "SparseCell" => CheckpointParameterCell.Cell

def matrixReader (i : Fin 4) : Expr :=
  let matrices := Expr.input.snd.fst.fst
  match i with
  | 0 => matrices.snd
  | 1 => matrices.fst.snd
  | 2 => matrices.fst.fst.snd
  | 3 => matrices.fst.fst.fst

theorem matrix_read (v : Kind14Arguments.Arguments) (i : Fin 4) :
    (matrixReader i).eval (Kind14Arguments.encoding.encode v) = Kind14Arguments.matrix.encode (v.block.mats i) := by
  fin_cases i
  · change Split.snd (Split.fst (Split.fst (Split.snd (frame _ (frame (frame (frame _ _) _) _))))) = _
    rw [Split.snd_frame,Split.fst_frame,Split.fst_frame,Split.snd_frame]; rfl
  · change Split.snd (Split.fst (Split.fst (Split.fst (Split.snd (frame _ (frame (frame (frame (frame _ _) _) _) _)))))) = _
    rw [Split.snd_frame,Split.fst_frame,Split.fst_frame,Split.fst_frame,Split.snd_frame]; rfl
  · change Split.snd (Split.fst (Split.fst (Split.fst (Split.fst (Split.snd (frame _ (frame (frame (frame (frame (frame _ _) _) _) _) _))))))) = _
    rw [Split.snd_frame,Split.fst_frame,Split.fst_frame,Split.fst_frame,Split.fst_frame,Split.snd_frame]; rfl
  · change Split.fst (Split.fst (Split.fst (Split.fst (Split.fst (Split.snd (frame _ (frame (frame (frame (frame (frame _ _) _) _) _) _))))))) = _
    rw [Split.snd_frame,Split.fst_frame,Split.fst_frame,Split.fst_frame,Split.fst_frame,Split.fst_frame]; rfl

noncomputable def inspect :=
  let body := Expr.input.snd
  let row := Expr.input.fst
  let matchAtHead := Expr.equal body.fst.snd row
  let result := Expr.frame (.seq body.fst term) body.snd
  Expr.choice body (.choice matchAtHead result (.frame (.const []) body)) (.frame (.const []) body)

def input (r : ℕ) (cells : List SparseCell) :=
  frame (CanonicalStageWire.nat.encode r) (CanonicalStageWire.listBody encoding cells)

theorem empty (r : ℕ) : inspect.eval (input r []) = frame [] [] := by
  simp [inspect,input,Expr.eval,Split.snd_frame,CanonicalStageWire.listBody]

theorem nonempty (r : ℕ) (c : SparseCell) (cells : List SparseCell) :
    inspect.eval (input r (c :: cells)) =
      if c.1 = r then frame (seedBits (CompilerModel.bits [c.2.1,c.2.2.val])) (CanonicalStageWire.listBody encoding cells)
      else frame [] (CanonicalStageWire.listBody encoding (c :: cells)) := by
  have marker (suffix : List Bool) : (frame (encoding.encode c) suffix).headD false = true := by
    change (frame (frame _ _) suffix).headD false = true
    generalize CanonicalStageWire.nat.encode c.1 = bs
    cases bs <;> rfl
  have row : Split.snd (encoding.encode c) = CanonicalStageWire.nat.encode c.1 := Split.snd_frame ..
  have inj : Function.Injective CanonicalStageWire.nat.encode := by
    intro x y eqn
    exact Option.some.inj (((CanonicalStageWire.nat.canonical _ x).mpr eqn).symm.trans
      ((CanonicalStageWire.nat.canonical _ y).mpr rfl))
  simp only [inspect,input,CanonicalStageWire.listBody,Expr.eval,Split.snd_frame,Split.fst_frame,marker,
    ite_true,row,List.headD_cons,decide_eq_true_eq,inj.eq_iff,term_words]

end ProtogaLattice.Exec.IVC.CheckpointParameterCursor
