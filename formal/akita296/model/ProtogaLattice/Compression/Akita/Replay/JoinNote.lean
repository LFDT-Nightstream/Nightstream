import ProtogaLattice.Compression.Akita.Replay.LinkRoot
import ProtogaLattice.Compression.Akita.Replay.LinkTerminal
import ProtogaLattice.Compression.Akita.Replay.ShapeLayout20
import ProtogaLattice.Compression.Akita.Replay.FinalGame

set_option autoImplicit false

namespace ProtogaLattice.Compression.Akita.Replay

open ProtogaLattice.Compression.Lib
open ProtogaLattice.Compression.Akita

open Replayer

variable {E : Type} [Field E] [Algebra Zq E] [Degree2 E]

variable (E) in
/-- The basis `(1, u)` of `E` over `Z_q`. -/
noncomputable def basis20 : Module.Basis (Fin 2) Zq E :=
  (QuadraticAlgebra.basis (2 : Zq) 0).map (Degree2.coords (E := E)).symm.toLinearEquiv

/-- The basis `basis20` is the basis `extBasis` of the replay. -/
theorem basis20_apply (t : Fin 2) : basis20 E t = (extBasis.getD t Ext.zero).into := by
  show (Degree2.coords (E := E)).symm (QuadraticAlgebra.basis (2 : Zq) 0 t) =
    (Degree2.coords (E := E)).symm (extBasis.getD t Ext.zero).toE
  congr 1
  fin_cases t
  · exact (QuadraticAlgebra.basis_apply_zero _ _).trans Ext.toE_one.symm
  · refine QuadraticAlgebra.basis_apply_one.trans ?_
    ext <;> simp [extBasis, Ext.toE, Fq.toZq_zero, Fq.toZq_one]

end ProtogaLattice.Compression.Akita.Replay
