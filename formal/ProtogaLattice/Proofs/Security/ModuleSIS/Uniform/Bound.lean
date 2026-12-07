import ProtogaLattice.Proofs.Security.ModuleSIS.FixedSetupKernel
import ProtogaLattice.Proofs.Compression.Verifier.Bad

/-!
# Uniform rank-17 matrix bound for fixed Module-SIS candidates

ProtogaLattice Definition 3. The comparison draws every entry of the matrix uniformly
from the v1 ring. The event for a fixed family is the union of its vectors' kernels.
-/

namespace ProtogaLattice.Exec.IVC.UniformKernelBound

open ProtogaLattice.Math Matrix Compression.Lib
open FixedSetupKernel (Q R)

noncomputable scoped instance ringFintype : Fintype R :=
  Fintype.ofEquiv (Fin 64 → ZMod Q) (Nega.cf (ZMod Q) 64).toEquiv.symm

abbrev Key (n : ℕ) := Matrix (Fin 17) (Fin n) R
abbrev Vector (n : ℕ) := Fin n → R

open Classical in
noncomputable def annihilators {n : ℕ} (v : Vector n) : Finset (Key n) :=
  Finset.univ.filter fun A => A *ᵥ v = 0

noncomputable def column {n : ℕ} (j : Fin n) (a : Fin 17 → ZMod Q) : Key n :=
  fun i k => if k = j then algebraMap (ZMod Q) R (a i) else 0

theorem column_action {n : ℕ} (v : Vector n) (j : Fin n)
    (a : Fin 17 → ZMod Q) (i : Fin 17) :
    (column j a *ᵥ v) i = a i • v j := by
  simp [Matrix.mulVec, dotProduct, column, ite_mul, Algebra.smul_def]

/-- A fixed nonzero vector is annihilated by at most a (1/q^{17}) fraction of
unrestricted v1 matrices. The uniform sample ranges over every matrix entry in the ring. -/
theorem density_le {n : ℕ} (v : Vector n) (nonzero : v ≠ 0) :
    density (annihilators v) ≤ 1 / (Q : ℝ)^17 := by
  classical
  obtain ⟨j, hj⟩ : ∃ j, v j ≠ 0 := by
    by_contra! h
    exact nonzero (funext h)
  let f : (↥(annihilators v) × (Fin 17 → ZMod Q)) → Key n :=
    fun p => p.1.val + column j p.2
  have injective : Function.Injective f := by
    rintro ⟨A,a⟩ ⟨B,b⟩ eq
    have ha : A.val *ᵥ v = 0 := (Finset.mem_filter.mp A.property).2
    have hb : B.val *ᵥ v = 0 := (Finset.mem_filter.mp B.property).2
    have action := congrArg (fun M : Key n => M *ᵥ v) eq
    change (A.val + column j a) *ᵥ v = (B.val + column j b) *ᵥ v at action
    rw [add_mulVec,add_mulVec,ha,hb,zero_add,zero_add] at action
    have scalars : a = b := by
      funext i
      have h := congrFun action i
      rw [column_action,column_action] at h
      exact smul_left_injective (ZMod Q) hj h
    subst b
    exact Prod.ext (Subtype.ext (add_right_cancel eq)) rfl
  have bound := Fintype.card_le_of_injective f injective
  rw [Fintype.card_prod,Fintype.card_coe,Fintype.card_fun,Fintype.card_fin,ZMod.card] at bound
  have realBound : ((annihilators v).card : ℝ) * (Q : ℝ)^17 ≤ Fintype.card (Key n) := by
    exact_mod_cast bound
  have size : (0 : ℝ) < Fintype.card (Key n) := by
    exact_mod_cast Fintype.card_pos (α := Key n)
  have qpos : (0 : ℝ) < (Q : ℝ)^17 := by
    exact pow_pos (by exact_mod_cast Params.v1_prime.pos) _
  unfold density
  exact (div_le_div_iff₀ size qpos).mpr (by simpa using realBound)

open Classical in
noncomputable def familyAnnihilators {n : ℕ} (candidates : Finset (Vector n)) : Finset (Key n) :=
  candidates.biUnion annihilators

theorem mem_familyAnnihilators {n : ℕ} (candidates : Finset (Vector n)) (A : Key n) :
    A ∈ familyAnnihilators candidates ↔ ∃ v ∈ candidates, A *ᵥ v = 0 := by
  classical
  simp [familyAnnihilators,annihilators]

/-- The candidate family is fixed before the ideal matrix draw. -/
theorem family_density_le {n : ℕ} (candidates : Finset (Vector n))
    (nonzero : ∀ v ∈ candidates, v ≠ 0) :
    density (familyAnnihilators candidates) ≤ candidates.card / (Q : ℝ)^17 := by
  classical
  refine (Compression.Verifier.density_biUnion_le candidates annihilators).trans ?_
  calc
    ∑ v ∈ candidates, density (annihilators v) ≤ ∑ _v ∈ candidates, (1 / (Q : ℝ)^17) :=
      Finset.sum_le_sum fun v member => density_le v (nonzero v member)
    _ = _ := by rw [Finset.sum_const,nsmul_eq_mul,mul_one_div]

end ProtogaLattice.Exec.IVC.UniformKernelBound
