import ProtogaLattice.Proofs.History.Checkpoint.Block.Visit

/-! # Uniform averaging over keys witnessed by a positive charge -/

namespace ProtogaLattice.Exec.IVC.CheckpointBlockVisit
open Finset Fintype
open scoped Classical BigOperators

theorem mean_by_key {Ω K : Type} [Fintype Ω] [Nonempty Ω]
    (keyOf : Ω → K) (pay : Ω → ℝ) (b : ℝ) (pos : 0 ≤ b)
    (each : ∀ i, 0 < pay i → (𝔼 j : {j // keyOf j = keyOf i}, pay j.val) ≤ b) :
    (𝔼 i, pay i) ≤ b := by
  let key : Ω → Set.range keyOf := Set.rangeFactorization keyOf
  let _ : Fintype (Set.range keyOf) := Fintype.ofFinite _
  refine expect_partition key pay b fun k live => ?_
  by_cases hit : ∃ i : {i // key i = k}, 0 < pay i.val
  · obtain ⟨⟨i,hi⟩,good⟩ := hit
    subst k
    let e : {j // key j = key i} ≃ {j // keyOf j = keyOf i} :=
      Equiv.subtypeEquivRight fun _ => Subtype.ext_iff
    exact (Fintype.expect_equiv e _ (fun j => pay j.val) (fun _ => rfl)).le.trans (each i good)
  · push Not at hit
    exact expect_le univ_nonempty fun i _ => (hit i).trans pos

end ProtogaLattice.Exec.IVC.CheckpointBlockVisit
