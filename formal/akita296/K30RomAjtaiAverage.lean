import K30RomAjtaiUniform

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

private theorem reorder {S Z R H F : Type} [Fintype S] [Fintype Z] [Fintype R]
    [Fintype H] [Fintype F] (g : S → Z × R → H → F → ℝ) :
    (𝔼 s, 𝔼 y, 𝔼 h, 𝔼 f, g s y h f) =
      𝔼 z, 𝔼 h, 𝔼 f, 𝔼 s, 𝔼 r, g s (z,r) h f := by
  simp_rw [← Finset.univ_product_univ, Finset.expect_product,
    Finset.expect_comm (Finset.univ (α := R)) (Finset.univ (α := H)),
    Finset.expect_comm (Finset.univ (α := R)) (Finset.univ (α := F)),
    Finset.expect_comm (Finset.univ (α := S)) (Finset.univ (α := Z)),
    Finset.expect_comm (Finset.univ (α := S)) (Finset.univ (α := H)),
    Finset.expect_comm (Finset.univ (α := S)) (Finset.univ (α := F))]

variable {M X Z H F : Type} [Finite M] [Fintype Z] [Nonempty Z] [Fintype H] [Nonempty H]
  [Fintype F] [Nonempty F] (A : Fresh.Key) (parse : Extract.Reader M) (get : X → Proof M)
  (p : Supply → Z → H → F → OracleComp (Key M) Reply X)

theorem average (lim : ∀ s z h f, (p s z h f).QueryBound (2^20)) :
    (𝔼 s : Supply, 𝔼 y : Z × Random M, 𝔼 h : H, 𝔼 f : F,
      if failed get (p s y.1 h f) A parse s y.2.1 y.2.2 then (1 : ℝ) else 0) ≤
      1 / 2^31 + (𝔼 z : Z, 𝔼 h : H, 𝔼 f : F, advantage A parse get (fun s => p s z h f)) := by
  rw [reorder]
  refine le_trans (Finset.expect_le_expect fun z _ => Finset.expect_le_expect fun h _ =>
    Finset.expect_le_expect fun f _ =>
      family_loss A parse get (fun s => p s z h f) (fun s => lim s z h f)) ?_
  simp only [Finset.expect_add_distrib, Finset.expect_const Finset.univ_nonempty, le_refl]

theorem average_cost (lim : ∀ s z h f, (p s z h f).QueryBound (2^20)) :
    (𝔼 s : Supply, 𝔼 y : Z × Random M, 𝔼 h : H, 𝔼 f : F,
      ((packet A parse s).runs s (project get (p s y.1 h f)) y.2 : ℝ)) ≤
      (proverCalls (2^20) : ℝ) := by
  rw [reorder]
  refine Finset.expect_le Finset.univ_nonempty fun z _ =>
    Finset.expect_le Finset.univ_nonempty fun h _ =>
    Finset.expect_le Finset.univ_nonempty fun f _ =>
    Finset.expect_le Finset.univ_nonempty fun s _ => ?_
  exact expected get (p s z h f) A parse s (lim s z h f)

end
end ProtogaLattice.Akita.K30.Change.Rom.Ajtai

#audit_axioms ProtogaLattice.Akita.K30.Change.Rom.Ajtai.average
#audit_axioms ProtogaLattice.Akita.K30.Change.Rom.Ajtai.average_cost
