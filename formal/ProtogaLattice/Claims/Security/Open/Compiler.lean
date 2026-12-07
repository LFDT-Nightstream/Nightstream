import ProtogaLattice.Proofs.Compiler.Compatibility
import ProtogaLattice.Proofs.Cost.Update

/-!
# Cost propositions for the single-function compiler

HyperNova Definition 12 and the one-function case of Definition 11(iv), ePrint 2023/573.
The source language has four public state words, variable private advice and straight-line
addition and multiplication over the v1 field. Both sides of the lane fold use the same CCS.
-/

namespace ProtogaLattice.Claims.OpenCompiler

open Exec.IVC.CompilerModel

export Exec.IVC.CompilerModel (circuit_encoding partial_encodings monotone_constraints compatible_compiler)

export Exec.IVC.CompilerModel (uniform_update_time)

end ProtogaLattice.Claims.OpenCompiler
