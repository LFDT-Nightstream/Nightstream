import ProtogaLattice.Proofs.Security.ModuleSIS.Uniform.Units

/-!
# Uniform v1 matrices on arbitrary nonzero vectors

DR-022 factors the ring modulus into two irreducible polynomials of degree 32.
A nonzero difference supported in the lower 32 coefficients is therefore a unit.
-/

namespace ProtogaLattice.Exec.IVC.UniformKernelHalf

open Math Matrix Compression.Lib UniformKernelBound
open FixedSetupKernel (Q R)
open scoped UniformKernelBound

abbrev Half := Fin 32 → ZMod Q

noncomputable def low (a : Half) : R :=
  (Nega.cf (ZMod Q) 64).symm (fun i => Fin.addCases (motive := fun _ : Fin (32+32) => ZMod Q) a (fun _ : Fin 32 => 0) i)

theorem low_sub_unit {a b : Half} (different : a ≠ b) : IsUnit (low a - low b) := by
  by_contra failed
  obtain ⟨μ,_,divides⟩ := Nega.exists_dvd_of_not_isUnit (e := 5) Params.v1Modulus_mod_four
    (Params.orderOf_v1Modulus (by decide)) failed
  apply different
  funext i
  have eq := add_mul_eq_zero_of_dvd (n := 32) (by decide) (Nega.natDegree_modByMonicHom_lt (low a - low b))
    divides i.isLt
  change (AdjoinRoot.modByMonicHom _ (low a-low b)).coeff (i.castAdd 32).val +
    (AdjoinRoot.modByMonicHom _ (low a-low b)).coeff (i.natAdd 32).val * μ = 0 at eq
  rw [← Nega.cf_apply,← Nega.cf_apply,map_sub] at eq
  simpa only [Pi.sub_apply,low,LinearEquiv.apply_symm_apply,Fin.addCases_left,Fin.addCases_right,
    sub_self,zero_mul,add_zero,sub_eq_zero] using eq

theorem injective_action {x : R} (nonzero : x ≠ 0) : Function.Injective (fun a : Half => low a * x) := by
  intro a b eq
  by_contra different
  apply nonzero
  apply (low_sub_unit different).mul_right_injective
  simp only [sub_mul,eq,sub_self,mul_zero]

noncomputable def columnAt {n : ℕ} (j : Fin n) (a : Fin 17 → Half) : Key n :=
  fun i k => if k=j then low (a i) else 0

theorem density_le {n : ℕ} (v : Vector n) (nonzero : v ≠ 0) :
    density (annihilators v) ≤ 1 / (Q : ℝ)^544 := by
  classical
  obtain ⟨j,hj⟩ : ∃ j, v j ≠ 0 := by
    by_contra! all
    exact nonzero (funext all)
  let shift (p : ↥(annihilators v) × (Fin 17 → Half)) := p.1.val + columnAt j p.2
  have injective : Function.Injective shift := by
    rintro ⟨A,a⟩ ⟨B,b⟩ eq
    have action := congrArg (fun M : Key n => M *ᵥ v) eq
    simp only [shift,add_mulVec,(Finset.mem_filter.mp A.property).2,
      (Finset.mem_filter.mp B.property).2,zero_add] at action
    have same : a = b := by
      funext i
      apply injective_action hj
      simpa [Matrix.mulVec,dotProduct,columnAt,ite_mul] using congrFun action i
    subst b
    exact Prod.ext (Subtype.ext (add_right_cancel eq)) rfl
  have count := Fintype.card_le_of_injective shift injective
  simp only [Fintype.card_prod,Fintype.card_coe,Fintype.card_fun,Fintype.card_fin,ZMod.card,← pow_mul] at count
  have realCount : ((annihilators v).card : ℝ) * (Q : ℝ)^544 ≤ Fintype.card (Key n) := by
    simpa only [Nat.cast_mul,Nat.cast_pow] using (Nat.cast_le (α := ℝ)).mpr count
  have size : (0 : ℝ) < Fintype.card (Key n) := by exact_mod_cast Fintype.card_pos (α := Key n)
  have qpos : (0 : ℝ) < Q := by exact_mod_cast Params.v1_prime.pos
  unfold density
  exact (div_le_div_iff₀ size (pow_pos qpos _)).mpr (by simpa only [one_mul] using realCount)

theorem family_density_le {n : ℕ} (s : Finset (Vector n)) (nonzero : ∀ v ∈ s, v ≠ 0) :
    density (familyAnnihilators s) ≤ s.card / (Q : ℝ)^544 := by
  refine (Compression.Verifier.density_biUnion_le s annihilators).trans ?_
  calc
    ∑ v ∈ s, density (annihilators v) ≤ ∑ _v ∈ s, (1 / (Q : ℝ)^544) :=
      Finset.sum_le_sum fun v hv => density_le v (nonzero v hv)
    _ = _ := by rw [Finset.sum_const,nsmul_eq_mul,mul_one_div]

end ProtogaLattice.Exec.IVC.UniformKernelHalf
