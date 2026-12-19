import K30RomAjtaiExtract

set_option autoImplicit false
set_option maxRecDepth 8192
set_option maxHeartbeats 540000
set_option synthInstance.maxSize 512

namespace ProtogaLattice.Akita.K30.Change.Rom.Ajtai

open Exec
open NightstreamFPrime.Spec.Compression.Akita
open NightstreamFPrime.Spec.RandomOracle (OracleComp)
open scoped BigOperators
attribute [local instance] Circuit.fact_nonSquare_v1 fieldAlgebra K30.quadratic
attribute [local instance low] Classical.propDecidable

noncomputable section

variable {M X : Type} (A : Fresh.Key) (parse : Extract.Reader M) (get : X → Proof M)
  (p : Supply → OracleComp (Key M) Reply X)

noncomputable def report : Uniform.Report (Random M) := by
  exact fun s r => solve get (p s) A parse s r.1 r.2

variable [Finite M]

def advantage : ℝ := ∑ i, Uniform.advantage (report A parse get p) i

theorem shared :
    (𝔼 s : Supply, 𝔼 r : Random M,
      if (solve get (p s) A parse s r.1 r.2).isSome then (1 : ℝ) else 0) =
      advantage A parse get p :=
  Uniform.shared_eq (report A parse get p)

theorem family_loss (lim : ∀ s, (p s).QueryBound (2^20)) :
    (𝔼 s : Supply, 𝔼 r : Random M,
      if failed get (p s) A parse s r.1 r.2 then (1 : ℝ) else 0) ≤
      1 / 2^31 + advantage A parse get p := by
  rw [← shared]
  refine le_trans (Finset.expect_le_expect fun s _ =>
    loss get (p s) A parse s (lim s) le_rfl) ?_
  rw [Finset.expect_add_distrib, Finset.expect_const Finset.univ_nonempty]

theorem advantage_eq_zero (i : Uniform.Index) (other : i.1 ≠ row) :
    Uniform.advantage (report A parse get p) i = 0 := by
  have miss (m : Uniform.Challenge i) (coins : Supply × Random M) :
      ¬ (Uniform.solver (report A parse get p) i m coins).isSome := by
    rw [Uniform.solver_isSome]
    rintro ⟨z, got, index⟩
    unfold report solve at got
    obtain ⟨w, _, rfl⟩ := Option.map_eq_some_iff.mp got
    exact other (congrArg Sigma.fst index.symm)
  simp only [Uniform.advantage, ite_eq_right (miss _ _), Finset.expect, Finset.sum_const_zero,
    smul_zero]

end
end ProtogaLattice.Akita.K30.Change.Rom.Ajtai

#audit_axioms ProtogaLattice.Akita.K30.Change.Rom.Ajtai.report
#audit_axioms ProtogaLattice.Akita.K30.Change.Rom.Ajtai.advantage
#audit_axioms ProtogaLattice.Akita.K30.Change.Rom.Ajtai.shared
#audit_axioms ProtogaLattice.Akita.K30.Change.Rom.Ajtai.family_loss
#audit_axioms ProtogaLattice.Akita.K30.Change.Rom.Ajtai.advantage_eq_zero
