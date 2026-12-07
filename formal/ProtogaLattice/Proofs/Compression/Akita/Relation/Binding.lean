import ProtogaLattice.Proofs.Compression.Akita.Relation.Claim
import ProtogaLattice.Spec.Compression.Akita.RingSwitch.Geometry

/-!
# Distinguishing the four public image rows of the Akita root

Akita d50f700, `stages/relation_claim.rs::prepare_relation_claim`. The bounds hold for
images fixed before independent uniform alpha and tau1. The deployed transcript supplies
one deterministic pair of points.
-/

namespace ProtogaLattice.Exec.IVC.Lane.AkitaRelationBinding

open CompressedArgument AkitaRelationImages AkitaRelationClaim Compression.Lib CompressedProfile
attribute [local instance] Circuit.fact_nonSquare_v1

theorem collision (first vars : ℕ) (fits : first + 4 ≤ 2^vars) (xs ys : Images) (diff : xs ≠ ys) :
    density (Finset.univ.filter fun p : E × (Fin vars → E) =>
      evaluate first xs p.1 (List.ofFn p.2) = evaluate first ys p.1 (List.ofFn p.2)) ≤
      ((vars : ℝ) + 31) / (Params.v1Modulus : ℝ)^2 := by
  have h := AkitaRelationDensity.collision 32 vars (table first xs) (table first ys)
    (table_difference first vars fits xs ys diff)
  convert h using 1
  · congr 1
  · norm_num [E,Fq2.card]

theorem fits_shape (row : ℕ × ℕ) (w v : Profile) (g : AkitaRingSwitch.Shape)
    (profiles : catalog.lookup row = some (w,v)) (shape : AkitaRingSwitch.shape row = some g) :
    start w v + 4 ≤ 2^g.tau1Vars ∧ g.tau1Vars ≤ 6 := by
  have rows : catalog.all (fun e => (AkitaRingSwitch.shape e.1).any fun s =>
    decide (start e.2.1 e.2.2 + 4 ≤ 2^s.tau1Vars ∧ s.tau1Vars ≤ 6)) = true := by decide
  obtain ⟨pre,post,eq,_⟩ := List.lookup_eq_some_iff.mp profiles
  have mem : (row,w,v) ∈ catalog := by rw [eq]; exact List.mem_append_right _ (List.mem_cons_self ..)
  have ok := List.all_eq_true.mp rows (row,w,v) mem
  simpa [shape] using ok

/-- On every registered row the four terminal images, fixed before both challenges,
agree at a uniform scalar and row point with probability at most 37/q² if they differ. -/
theorem registered_collision (row : ℕ × ℕ) (w v : Profile) (g : AkitaRingSwitch.Shape)
    (profiles : catalog.lookup row = some (w,v)) (shape : AkitaRingSwitch.shape row = some g)
    (xs ys : Images) (diff : xs ≠ ys) :
    density (Finset.univ.filter fun p : E × (Fin g.tau1Vars → E) =>
      evaluate (start w v) xs p.1 (List.ofFn p.2) = evaluate (start w v) ys p.1 (List.ofFn p.2)) ≤
      37 / (Params.v1Modulus : ℝ)^2 := by
  obtain ⟨fits,small⟩ := fits_shape row w v g profiles shape
  apply (collision _ _ fits xs ys diff).trans
  apply div_le_div_of_nonneg_right _ (by positivity)
  exact_mod_cast (show g.tau1Vars + 31 ≤ 37 by omega)

end ProtogaLattice.Exec.IVC.Lane.AkitaRelationBinding
