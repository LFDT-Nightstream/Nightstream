import ProtogaLattice.Implementation.Machines.Bytecode.ByteChoice
import ProtogaLattice.Implementation.Machines.Cost.BytePipelineCost

/-! # Finite control of a byte-flag branch -/

namespace ProtogaLattice.Protocols.IVC.ByteChoice

open BytePipeline

variable {K L V K' L' V' : Type} [DecidableEq K] [DecidableEq K']
variable [Fintype K] [Fintype L] [Fintype V] [Fintype K'] [Fintype L'] [Fintype V']

theorem control (a : Program K L V) (b : Program K' L' V') :
    controlSize (program a b).tm ≤ controlSize a.tm + controlSize b.tm + 6 := by
  let p := program a b
  have same (l : Labels L L') : statementSize p.tm (p.code l) =
      statementSize (thenRun a b).tm ((thenRun a b).code l) := by
    rcases l with i | (j | flag)
    · exact (call_size a p (left a b) (a.code i)).trans
        (call_size a (thenRun a b) (leftCall a b) (a.code i)).symm
    · exact (call_size b p (rightCall a b) (b.code j)).trans
        (call_size b (thenRun a b) (rightCall a b) (b.code j)).symm
    · cases flag <;> rfl
  apply le_trans _ (thenRun_control a b)
  rw [program_control,program_control]
  exact le_of_eq (congrArg (_ + ·) (Finset.sum_congr rfl fun l _ => same l))

end ProtogaLattice.Protocols.IVC.ByteChoice
