import ProtogaLattice.Spec.CCS.Linearization.Linearize

/-! # Linearization on the field and the Boolean cube -/

namespace ProtogaLattice.Claims.CCS

open MvPolynomial ProtogaLattice.RoK ProtogaLattice.Protocols

variable {K E : Type*} [Field K] [Field E] [Algebra K E] {ℓn ℓz s : ℕ} (C : FieldCCS K ℓn ℓz s)

/-- The CCS polynomial at an extension-field point combines the multilinear matrix evaluations. -/
theorem linearize (z : (Fin ℓz → Bool) → K) (r : Fin ℓn → E) :
    eval r (C.poly (E := E) z) = C.combine fun l => eval r (mle (C.mulVec l z)) :=
  C.eval_poly z r

/-- On the Boolean cube the linearization evaluates to the corresponding CCS row. -/
theorem row (z : (Fin ℓz → Bool) → K) (x : Fin ℓn → Bool) :
    eval (cube x) (C.poly (E := E) z) = algebraMap K E (C.rowVal z x) :=
  C.eval_cube_poly z x

end ProtogaLattice.Claims.CCS
