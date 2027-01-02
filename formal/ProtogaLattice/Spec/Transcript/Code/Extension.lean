import ProtogaLattice.Spec.Transcript.Code.Basic
import Mathlib.Algebra.Algebra.Defs
import Mathlib.Algebra.BigOperators.Pi

/-!
# The extension code of a linear code

Paper: ePrint 2025/753, Appendix D.1, Definitions D.1 and D.2. Decision record:
`paper/decisions/DR-041-refresh-certificate.md`, section 2, "Two fields".

`F` is the base field of the code and `K` an `F`-algebra that is a field, Appendix D's `B` and
`F`. The embedding `ψ` of Definition D.1 is `algebraMap F K`.

* `liftWord K w`: `ψ` on each symbol of a word over `F`.
* `extendEnc K enc`: the encoder of the extension code, the `K`-linear map that has the matrix of
  `enc`. Its value at `v` is `∑_i v_i · ψ(enc(e_i))` for the unit messages `e_i`.

Definition D.2 writes the extension code with a `F`-linear isomorphism `φ : K → F^e` as
`C_K(v) = φ⁻¹(C_F(φ_1(v)), …, C_F(φ_e(v)))`. The definition here names no `φ`. It is that code
for every `φ` (`extendEnc_eq_coords`, `Proofs.Transcript.Code.Extension`), so the extension code
does not depend on the presentation.
-/

namespace ProtogaLattice.RoK.Code

variable {F : Type*} [Field F] (K : Type*) [Field K] [Algebra F K]

/-- A word over `F` as a word over `K`: the embedding on each symbol. -/
def liftWord {ι : Type*} (w : ι → F) : ι → K :=
  fun j => algebraMap F K (w j)

variable {k n : ℕ}

/-- The encoder of the extension code over `K` (ePrint 2025/753, Definition D.2): the `K`-linear
map with the matrix of the encoder `enc` over `F`. -/
def extendEnc (enc : (Fin k → F) →ₗ[F] (Fin n → F)) : (Fin k → K) →ₗ[K] (Fin n → K) where
  toFun v j := ∑ i, v i * algebraMap F K (enc (Pi.single i 1) j)
  map_add' v v' := by
    funext j
    simp only [Pi.add_apply, add_mul, Finset.sum_add_distrib]
  map_smul' a v := by
    funext j
    simp only [Pi.smul_apply, smul_eq_mul, RingHom.id_apply, Finset.mul_sum, mul_assoc]

end ProtogaLattice.RoK.Code
