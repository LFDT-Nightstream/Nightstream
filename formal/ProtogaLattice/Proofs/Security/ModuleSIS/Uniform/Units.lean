import ProtogaLattice.Proofs.Security.ModuleSIS.Seeded.Coverage
import ProtogaLattice.Spec.Parameters.Ring

/-!
# Uniform v1 matrices on short nonzero vectors

ProtogaLattice Definition 3 and Lemma 2, DR-022. A v1 Module-SIS candidate
within the chain bound has a unit coordinate. Its matrix product takes every
value in the 17-row output space on equally many unrestricted matrices.
-/

namespace ProtogaLattice.Exec.IVC.UniformKernelUnits

open Math Matrix Compression.Lib UniformKernelBound
open FixedSetupKernel (Q R)
open scoped UniformKernelBound

noncomputable def sectionAt {n : ℕ} (j : Fin n) (u : Rˣ) (y : Fin 17 → R) : Key n :=
  fun i k => if k = j then y i * ↑u⁻¹ else 0

theorem section_action {n : ℕ} (v : Vector n) (j : Fin n) (h : IsUnit (v j)) (y : Fin 17 → R) :
    sectionAt j h.unit y *ᵥ v = y := by
  funext i
  simp only [sectionAt,Matrix.mulVec,dotProduct,ite_mul,zero_mul,Finset.sum_ite_eq',Finset.mem_univ,ite_true]
  calc
    _ = y i * ↑h.unit⁻¹ * ↑h.unit := congrArg (y i * ↑h.unit⁻¹ * ·) h.unit_spec.symm
    _ = _ := by simp [mul_assoc]

noncomputable def split {n : ℕ} (v : Vector n) (j : Fin n) (h : IsUnit (v j)) :
    (↥(annihilators v) × (Fin 17 → R)) ≃ Key n where
  toFun p := p.1.val + sectionAt j h.unit p.2
  invFun A := (⟨A - sectionAt j h.unit (A *ᵥ v),Finset.mem_filter.mpr
    ⟨Finset.mem_univ _,by rw [sub_mulVec,section_action,sub_self]⟩⟩, A *ᵥ v)
  left_inv := by
    rintro ⟨A,y⟩
    have kernel := (Finset.mem_filter.mp A.property).2
    have action : (A.val + sectionAt j h.unit y) *ᵥ v = y := by rw [add_mulVec,kernel,zero_add,section_action]
    exact Prod.ext (Subtype.ext (by simp [action])) action
  right_inv := by intro A; exact sub_add_cancel ..

theorem density_eq {n : ℕ} (v : Vector n) (j : Fin n) (h : IsUnit (v j)) :
    density (annihilators v) = 1 / (Q : ℝ)^1088 := by
  have dimensions : Fintype.card R = Q^64 := by
    rw [Fintype.card_congr (Nega.cf (ZMod Q) 64).toEquiv,Fintype.card_fun,Fintype.card_fin,ZMod.card]
  have count := Fintype.card_congr (split v j h)
  rw [Fintype.card_prod,Fintype.card_coe,Fintype.card_fun,Fintype.card_fin,dimensions,← pow_mul] at count
  have realCount : ((annihilators v).card : ℝ) * (Q : ℝ)^1088 = Fintype.card (Key n) := by
    simpa only [Nat.cast_mul,Nat.cast_pow] using congrArg (Nat.cast : ℕ → ℝ) count
  have keys : (Fintype.card (Key n) : ℝ) ≠ 0 := by exact_mod_cast Fintype.card_ne_zero
  have qpos : (0 : ℝ) < Q := by exact_mod_cast Params.v1_prime.pos
  unfold density
  exact (div_eq_div_iff keys (pow_ne_zero _ qpos.ne')).mpr (by simpa only [one_mul] using realCount)

theorem short_density_eq {n : ℕ} (v : Vector n) (nonzero : v ≠ 0)
    (short : (negaNorm Q 64).vecNorm v ≤ Params.v1.chainMSIS) :
    density (annihilators v) = 1 / (Q : ℝ)^1088 := by
  obtain ⟨j,hj⟩ : ∃ j, v j ≠ 0 := by
    by_contra! all
    exact nonzero (funext all)
  apply density_eq v j
  exact Params.v1Nega_isUnit_of_infNorm_le (e := 5) (by decide) (by decide) hj
    ((negaNorm Q 64).vecNorm_le_iff.mp short j)

theorem short_family_density_le {n : ℕ} (s : Finset (Vector n)) (nonzero : ∀ v ∈ s, v ≠ 0)
    (short : ∀ v ∈ s, (negaNorm Q 64).vecNorm v ≤ Params.v1.chainMSIS) :
    density (familyAnnihilators s) ≤ s.card / (Q : ℝ)^1088 := by
  apply (Compression.Verifier.density_biUnion_le s annihilators).trans_eq
  rw [Finset.sum_congr rfl (fun v hv => short_density_eq v (nonzero v hv) (short v hv)),
    Finset.sum_const,nsmul_eq_mul,mul_one_div]

end ProtogaLattice.Exec.IVC.UniformKernelUnits

namespace ProtogaLattice.Exec.IVC.AdaptiveFoldGame.SeededKernelCoverage

open scoped UniformKernelBound

set_option maxRecDepth 5000 in
theorem short_comparison (s : Finset Vector) :
    (fraction s : ℝ) ≤ (eligible s).card / (Params.v1Modulus : ℝ)^1088 + excess s := by
  classical
  have ideal := UniformKernelUnits.short_family_density_le (eligible s)
    (fun _ h => (Finset.mem_filter.mp (show _ ∈ Finset.filter _ _ from h)).2.1)
    (fun _ h => (Finset.mem_filter.mp (show _ ∈ Finset.filter _ _ from h)).2.2)
  have gap := le_max_right 0 ((fraction s : ℝ) - Compression.Lib.density (UniformKernelBound.familyAnnihilators (eligible s)))
  unfold excess
  change Compression.Lib.density _ ≤ (eligible s).card / (Params.v1Modulus : ℝ)^1088 at ideal
  linarith

end ProtogaLattice.Exec.IVC.AdaptiveFoldGame.SeededKernelCoverage
