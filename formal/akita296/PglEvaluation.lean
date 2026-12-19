import Fresh24
import ProtogaLattice.Proofs.Compression.Fresh.Direct.Composition

/-! The W24 opening evaluation in the field and low-bit-first order of DR-034's scalar sum-check. -/

namespace ProtogaLattice.Akita.Fresh24

open NightstreamFPrime.Spec.Compression.Akita
open ProtogaLattice.Exec

attribute [local instance] Circuit.fact_nonSquare_v1
local notation "E" => Fq2 ProtogaLattice.Exec.Memory.fieldModulus 2

local instance : Algebra Zq E := inferInstanceAs (Algebra (ZMod ProtogaLattice.Exec.Memory.fieldModulus) E)

abbrev challengeDegreeTwo : Degree2 E :=
  ⟨AlgEquiv.ofRingEquiv (f := Fq2.equivQA) (fun c => by
    change ZMod Memory.fieldModulus at c
    change Fq2.toQA (algebraMap (ZMod Memory.fieldModulus) E c) = ⟨c, 0⟩
    rw [Fq2.algebraMap_eq, Fq2.toQA_ofBase, toZ_ofZ])⟩

theorem fold_agrees {K : Type} [CommRing K] (point : List K) (table : ℕ → K) :
    ProtogaLattice.Compression.Lib.fold point table =
      NightstreamFPrime.Spec.Compression.Lib.fold point table := by
  induction point generalizing table with
  | nil => rfl
  | cons r rest ih => exact ih _

/-- An extracted opening at the supplied scalar sum-check point authenticates its claimed
evaluation, for a nonzero group weight and the W24 root statement carrying that weighted value. -/
theorem pglScalarEvaluation {β : ∀ g, Module.Basis (Fin (root.planes g)) Zq E}
    {st : root.Statement E} {ω : root.Weak} {factorBound sourceBound : Fin 1 → ℕ}
    (opened : ω.Opens β factorBound sourceBound st
      (fun g => (root.shape g).decode (ω.certified g).source))
    (block position pack tail : List E)
    (blocks : block.length = 7) (positions : position.length = 7)
    (packs : pack.length = 3) (tails : tail.length = 7)
    (placed : st.point 0 = Point.ofSegments (root.opening 0) block position pack tail)
    (claimed : E) (weighted : st.value = st.weight 0 * claimed) (nonzero : st.weight 0 ≠ 0) :
    ProtogaLattice.Compression.Lib.mle (pack ++ tail ++ position ++ block)
      (fun cell => algebraMap (ZMod ProtogaLattice.Exec.Memory.fieldModulus) E
        ((root.shape 0).decode (ω.certified 0).source cell)) = claimed := by
  have eq := rootEvaluation opened block position pack tail blocks positions packs tails placed
  rw [weighted] at eq
  apply mul_left_cancel₀ nonzero at eq
  unfold ProtogaLattice.Compression.Lib.mle
  rw [fold_agrees]
  exact eq

#audit_axioms ProtogaLattice.Akita.Fresh24.pglScalarEvaluation

end ProtogaLattice.Akita.Fresh24
