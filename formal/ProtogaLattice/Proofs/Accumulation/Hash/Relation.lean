import ProtogaLattice.Spec.Accumulation.Hash.Relation
import ProtogaLattice.Proofs.Accumulation.Hash.Family

/-!
# The accumulation relation: its claims and the claims that enter it

Paper: ePrint 2025/753, Definitions 5.6 and 5.7, Construction 5.10, Remarks 5.9 and 9.3.

* `mleVal_cube`, `mleVal_zero`, `mleVal_eq_eval_mle`: the multilinear extension of a word at a
  point of the cube is the word's symbol there, and it is the library's `mle` evaluated.
* `Claim.holds_iff`, `Claim.holds_encode_iff`: the twin constraint relation unfolded, and on the
  word of a message `w`, where injectivity makes `w` the message.
* `mem_constrained_iff_forall`: at `r ≥ 1` the multi-constraint code is the intersection of the
  single-constraint codes, as Definition 5.6 writes it.
* `freshWord_mem_constrained`: completeness of Construction 5.10. A satisfying pair over `F` gives
  a word in `R_{C,0}` at `β = (τ, x)` and `η = 0`, for every `τ`. `freshClaim_holds` is the same
  in `R_C` after Remark 5.9's evaluation at `0`.
* `dummyClaim_holds`, `accRelation_dummy`: the dummy claim holds of the zero word, and with the
  zero word's root it is an accumulator in the relation.
-/

namespace ProtogaLattice.Protocols.HashAccumulation

open MvPolynomial Finset ProtogaLattice.RoK

variable {F K Root : Type*} [Field F] [Field K] [Algebra F K] {m κ k ν : ℕ}

/-- At a point of the cube the multilinear extension is the word's symbol. -/
theorem mleVal_cube (u : (Fin ν → Bool) → K) (b : Fin ν → Bool) : mleVal u (cube b) = u b := by
  simp only [mleVal, eqVal_cube_cube, ite_mul, one_mul, zero_mul, sum_ite_eq, mem_univ, ite_true]

theorem mleVal_zero (α : Fin ν → K) : mleVal (0 : (Fin ν → Bool) → K) α = 0 := by
  simp only [mleVal, Pi.zero_apply, mul_zero, sum_const_zero]

/-- `mleVal` is the library's multilinear extension, evaluated. -/
theorem mleVal_eq_eval_mle (u : (Fin ν → Bool) → K) (α : Fin ν → K) :
    mleVal u α = eval α (mle (E := K) u) := by
  rw [eval_mle, mleVal]
  exact sum_congr rfl fun b _ => by rw [eqVal_cube, mul_comm, Algebra.algebraMap_self_apply]

theorem Claim.holds_iff (C : LinearCode K k ν) (S : EquationSystem F m κ k) (c : Claim K m κ ν)
    (u : (Fin ν → Bool) → K) :
    c.Holds C S u ↔ ∃ w, C.encode w = u ∧ mleVal u c.α = c.μ ∧ S.bundle c.τ c.x w = c.η := by
  simp only [Claim.Holds, constrained, Set.mem_ofPred_eq, forall_const]

/-- On the word of a message `w`, the claim holds exactly when its two targets are the word's
evaluation and `P̂` at `w`. -/
theorem Claim.holds_encode_iff (C : LinearCode K k ν) (S : EquationSystem F m κ k)
    (c : Claim K m κ ν) (w : Fin k → K) :
    c.Holds C S (C.encode w) ↔
      mleVal (C.encode w) c.α = c.μ ∧ S.bundle c.τ c.x w = c.η := by
  rw [Claim.holds_iff]
  constructor
  · rintro ⟨w', hw', hμ, hη⟩
    rw [C.injective hw'] at hη
    exact ⟨hμ, hη⟩
  · rintro ⟨hμ, hη⟩
    exact ⟨w, rfl, hμ, hη⟩

/-- With at least one evaluation claim, the multi-constraint code is the intersection of the
single-constraint codes (Definition 5.6). -/
theorem mem_constrained_iff_forall (C : LinearCode K k ν) (S : EquationSystem F m κ k) {r : ℕ}
    (hr : 0 < r) (pts : Fin r → (Fin ν → K) × K) (τ : Fin m → K) (x : Fin κ → K) (η : K)
    (u : (Fin ν → Bool) → K) :
    u ∈ constrained C S pts τ x η ↔
      ∀ i, u ∈ constrained C S (fun _ : Fin 1 => pts i) τ x η := by
  simp only [constrained, Set.mem_ofPred_eq, forall_const]
  constructor
  · rintro ⟨w, hw, hp, hη⟩ i
    exact ⟨w, hw, hp i, hη⟩
  · intro h
    obtain ⟨w, hw, -, hη⟩ := h ⟨0, hr⟩
    refine ⟨w, hw, fun i => ?_, hη⟩
    obtain ⟨-, -, hp, -⟩ := h i
    exact hp

/-- Completeness of Construction 5.10: a satisfying pair over `F` gives, at every zerocheck
randomness `τ`, a word in `R_{C,0}` at `β = (τ, x)` and `η = 0`. -/
theorem freshWord_mem_constrained (C : LinearCode K k ν) (S : EquationSystem F m κ k)
    {x : Fin κ → F} {w : Fin k → F} (h : S.Sat x w) (τ : Fin m → K) :
    freshWord C w ∈
      constrained C S (fun i : Fin 0 => i.elim0) τ (fun j => algebraMap F K (x j)) 0 :=
  ⟨liftMsg w, rfl, fun i => i.elim0, S.bundle_algebraMap_of_sat h τ⟩

/-- A satisfying pair over `F` gives, at every `τ`, a fresh claim that holds of its word. -/
theorem freshClaim_holds (C : LinearCode K k ν) (S : EquationSystem F m κ k) {x : Fin κ → F}
    {w : Fin k → F} (h : S.Sat x w) (τ : Fin m → K) :
    (freshClaim C τ x w).Holds C S (freshWord C w) :=
  (Claim.holds_encode_iff C S _ _).mpr ⟨rfl, S.bundle_algebraMap_of_sat h τ⟩

/-- The dummy claim holds of the zero word. -/
theorem dummyClaim_holds (C : LinearCode K k ν) (S : EquationSystem F m κ k) :
    (dummyClaim S : Claim K m κ ν).Holds C S 0 :=
  (Claim.holds_iff C S _ _).mpr ⟨0, map_zero _, mleVal_zero _, rfl⟩

/-- The dummy claim under the zero word's root is an accumulator in the relation. -/
theorem accRelation_dummy (commit : ((Fin ν → Bool) → K) → Root) (C : LinearCode K k ν)
    (S : EquationSystem F m κ k) :
    AccRelation commit C S ⟨commit 0, dummyClaim S⟩ dummyWitness :=
  ⟨rfl, map_zero _, dummyClaim_holds C S⟩

end ProtogaLattice.Protocols.HashAccumulation
