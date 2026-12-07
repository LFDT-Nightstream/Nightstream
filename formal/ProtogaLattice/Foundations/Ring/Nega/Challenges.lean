import ProtogaLattice.Foundations.Ring.Nega.Units
import Mathlib.Data.Int.Interval

/-!
# The challenge set `[−a, a]^N` in `ℤ_q[X]/(X^N + 1)`

Decision record: `paper/decisions/DR-022-field-ring.md`, "The challenge box". Paper: Section 6.1
(lines 755–763) of `docs/ProtogaLattice-Lattice-based-Algebraic-Folding_2026-1317.md`.

`negaChallenges q N a` is the symmetric box `[−a, a]^N`. DR-022 takes `a = 2` and `N = 64`: `5^64`
challenges, about `2^148.6`, and `T = N a = 128`.

* `card_negaChallenges`: `|C| = (2a + 1)^N` when `2a + 1 ≤ q`, since distinct vectors of the box
  stay distinct modulo `q`;
* `mem_negaChallenges_iff`: `x ∈ C` exactly when every centred coefficient of `x` is in `[−a, a]`;
* `negaOpNorm_le_of_mem`: every challenge has `‖c‖_op ≤ ‖c‖_1 ≤ N a`;
* `negaInfNorm_sub_le_of_mem`: a difference of two challenges has `‖·‖_∞ ≤ 2a`.

`negaChallengeSet` is the `ChallengeSet` with `T = N a`, given that every nonzero element with
`‖·‖_∞ ≤ 2a` is a unit (`Foundations.Ring.Nega.Units` at `N = 2^{e+1}`).

The sampler reads a challenge from `N` words `w_i < q`, coefficient `i` being
`(w_i mod (2a + 1)) − a`. That element is in `C` (`negaOfIntCoeffs_mod_mem`).
-/

namespace ProtogaLattice.Math

open Finset Nega

/-- The coefficient vectors `[−a, a]^N`. -/
noncomputable def negaChallengeCoeffs (N a : ℕ) : Finset (Fin N → ℤ) :=
  Fintype.piFinset fun _ => Icc (-(a : ℤ)) a

theorem mem_negaChallengeCoeffs {N a : ℕ} {c : Fin N → ℤ} :
    c ∈ negaChallengeCoeffs N a ↔ ∀ j, -(a : ℤ) ≤ c j ∧ c j ≤ a := by
  simp [negaChallengeCoeffs]

theorem natAbs_le_of_mem_negaChallengeCoeffs {N a : ℕ} {c : Fin N → ℤ}
    (hc : c ∈ negaChallengeCoeffs N a) (j : Fin N) : (c j).natAbs ≤ a := by
  have := mem_negaChallengeCoeffs.mp hc j
  omega

theorem natAbs_sub_le_of_mem_negaChallengeCoeffs {N a : ℕ} {c c' : Fin N → ℤ}
    (hc : c ∈ negaChallengeCoeffs N a) (hc' : c' ∈ negaChallengeCoeffs N a) (j : Fin N) :
    (c j - c' j).natAbs ≤ 2 * a := by
  have := mem_negaChallengeCoeffs.mp hc j
  have := mem_negaChallengeCoeffs.mp hc' j
  omega

variable {q N : ℕ} [Fact (1 < q)] [NeZero N]

/-- The challenge set `C = [−a, a]^N`. -/
noncomputable def negaChallenges (q N a : ℕ) [Fact (1 < q)] [NeZero N] :
    Finset (NegaQ q N) := by
  classical
  exact (negaChallengeCoeffs N a).image negaOfIntCoeffs

theorem mem_negaChallenges {a : ℕ} {x : NegaQ q N} :
    x ∈ negaChallenges q N a ↔ ∃ c ∈ negaChallengeCoeffs N a, negaOfIntCoeffs c = x := by
  classical
  unfold negaChallenges
  exact Finset.mem_image

/-- `C` in coefficients: the elements `∑_i c_i θ^i` with every `c_i ∈ [−a, a]`. Stated without
membership in `negaChallengeCoeffs`, so it can be used at a concrete `N` without evaluating that
finite set. -/
theorem mem_negaChallenges_iff_cf_symm {a : ℕ} {x : NegaQ q N} :
    x ∈ negaChallenges q N a ↔ ∃ c : Fin N → ℤ, (∀ i, -(a : ℤ) ≤ c i ∧ c i ≤ a) ∧
      x = (cf (ZMod q) N).symm fun i => (c i : ZMod q) := by
  rw [mem_negaChallenges]
  constructor
  · rintro ⟨c, hc, rfl⟩
    exact ⟨c, mem_negaChallengeCoeffs.mp hc, negaOfIntCoeffs_eq_cf_symm c⟩
  · rintro ⟨c, hc, rfl⟩
    exact ⟨c, mem_negaChallengeCoeffs.mpr hc, (negaOfIntCoeffs_eq_cf_symm c).symm⟩

/-- `C` by centred coefficients: `x ∈ C` exactly when every centred coefficient is in `[−a, a]`. -/
theorem mem_negaChallenges_iff {a : ℕ} (hq : 2 * a + 1 ≤ q) {x : NegaQ q N} :
    x ∈ negaChallenges q N a ↔ ∀ j, -(a : ℤ) ≤ (cf (ZMod q) N x j).valMinAbs ∧
      (cf (ZMod q) N x j).valMinAbs ≤ a := by
  rw [mem_negaChallenges_iff_cf_symm]
  constructor
  · rintro ⟨c, hc, rfl⟩ j
    rw [LinearEquiv.apply_symm_apply, valMinAbs_intCast_of_mem_Icc hq (hc j)]
    exact hc j
  · intro h
    refine ⟨fun j => (cf (ZMod q) N x j).valMinAbs, h, ?_⟩
    apply (cf (ZMod q) N).injective
    rw [LinearEquiv.apply_symm_apply]
    funext j
    exact (ZMod.coe_valMinAbs _).symm

/-- Every challenge has `‖c‖_op ≤ ‖c‖_1 ≤ N a`. -/
theorem negaOpNorm_le_of_mem {a : ℕ} {x : NegaQ q N} (hx : x ∈ negaChallenges q N a) :
    (negaNorm q N).opNorm x ≤ N * a := by
  obtain ⟨c, hc, rfl⟩ := mem_negaChallenges.mp hx
  refine (negaOpNorm_le _).trans ?_
  calc negaOneNorm (negaOfIntCoeffs (q := q) c)
      ≤ ∑ j, (c j).natAbs := negaOneNorm_ofIntCoeffs_le c
    _ ≤ ∑ _j : Fin N, a := sum_le_sum fun j _ => natAbs_le_of_mem_negaChallengeCoeffs hc j
    _ = N * a := by simp

/-- A difference of two challenges has `‖·‖_∞ ≤ 2a`. -/
theorem negaInfNorm_sub_le_of_mem {a : ℕ} {x x' : NegaQ q N} (hx : x ∈ negaChallenges q N a)
    (hx' : x' ∈ negaChallenges q N a) : negaInfNorm (x - x') ≤ 2 * a := by
  obtain ⟨c, hc, rfl⟩ := mem_negaChallenges.mp hx
  obtain ⟨c', hc', rfl⟩ := mem_negaChallenges.mp hx'
  rw [negaOfIntCoeffs_sub]
  exact negaInfNorm_ofIntCoeffs_le fun j => natAbs_sub_le_of_mem_negaChallengeCoeffs hc hc' j

/-- `|C| = (2a + 1)^N` for `2a + 1 ≤ q`: distinct vectors in `[−a, a]^N` stay distinct modulo
`q`. -/
theorem card_negaChallenges {a : ℕ} (hq : 2 * a + 1 ≤ q) :
    (negaChallenges q N a).card = (2 * a + 1) ^ N := by
  classical
  have hinj : Set.InjOn (negaOfIntCoeffs (q := q) (N := N)) (negaChallengeCoeffs N a) := by
    intro c hc c' hc' h
    have h' := congrArg (cf (ZMod q) N) h
    rw [cf_negaOfIntCoeffs, cf_negaOfIntCoeffs] at h'
    funext j
    have hj := congrFun h' j
    rw [ZMod.intCast_eq_intCast_iff_dvd_sub] at hj
    have hb := natAbs_sub_le_of_mem_negaChallengeCoeffs hc hc' j
    have hz : c' j - c j = 0 := by
      refine Int.eq_zero_of_abs_lt_dvd hj ?_
      rw [abs_sub_comm, Int.abs_eq_natAbs]
      omega
    omega
  unfold negaChallenges
  convert Finset.card_image_of_injOn hinj using 1
  rw [negaChallengeCoeffs, Fintype.card_piFinset]
  simp only [Int.card_Icc, prod_const, card_univ, Fintype.card_fin]
  congr 1
  omega

/-- The challenge set `[−a, a]^N` as a strong sampling set with `T = N a`, given that every
nonzero element with `‖·‖_∞ ≤ 2a` is a unit. -/
noncomputable def negaChallengeSet (a : ℕ)
    (hunit : ∀ y : NegaQ q N, y ≠ 0 → negaInfNorm y ≤ 2 * a → IsUnit y) :
    ChallengeSet (negaNorm q N) where
  C := negaChallenges q N a
  T := N * a
  opNorm_le := fun _ hc => negaOpNorm_le_of_mem hc
  isUnit_sub := fun _ hc _ hc' hne =>
    hunit _ (sub_ne_zero.mpr hne) (negaInfNorm_sub_le_of_mem hc hc')

/-- The sampler's element, coefficient `i` being `(w_i mod (2a + 1)) − a`, is in `[−a, a]^N`. -/
theorem negaOfIntCoeffs_mod_mem (a : ℕ) (ws : Fin N → ℕ) :
    negaOfIntCoeffs (q := q) (fun i => ((ws i % (2 * a + 1) : ℕ) : ℤ) - a) ∈
      negaChallenges q N a :=
  mem_negaChallenges.mpr ⟨_, mem_negaChallengeCoeffs.mpr fun i => by
    have := Nat.mod_lt (ws i) (by omega : 0 < 2 * a + 1)
    omega, rfl⟩

end ProtogaLattice.Math
