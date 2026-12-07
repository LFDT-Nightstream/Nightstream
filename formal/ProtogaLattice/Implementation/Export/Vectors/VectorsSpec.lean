import ProtogaLattice.Implementation.Export.Vectors.Vectors
import ProtogaLattice.Spec.Parameters.V1

/-!
# The vector emitter's constants are v1's

`Implementation.Export.Vectors.Vectors` imports only Lean's core, so it restates v1's `q` and `N` instead of importing
`Spec.Parameters.V1`. `params_eq_v1` proves the restated values equal those of `Params.v1`.
-/

namespace ProtogaLattice.Export

theorem params_eq_v1 : q = Params.v1.q ∧ N = Params.v1.N :=
  ⟨rfl, rfl⟩

end ProtogaLattice.Export
