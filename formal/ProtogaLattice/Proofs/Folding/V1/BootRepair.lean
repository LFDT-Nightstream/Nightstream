import ProtogaLattice.Proofs.Folding.V1.Relaxed

/-!
# PGL-Boot with tight digits: reconstruction without rewinding

Decision record: `paper/decisions/DR-004-boot-composition.md`. Paper: Section 4.2 and Corollary 1
(lines 316–378), Figure 3 (lines 640–715) and Appendix D.5 (lines 1385–1437) of
`docs/ProtogaLattice-Lattice-based-Algebraic-Folding_2026-1317.md`.

Corollary 1 reconstructs the fold's input accumulator from tight fresh witnesses instead of
extracting it. The same works for PGL-Boot once its digits have tight openings, which a folding
range proof on each digit provides (DR-004). Given tight openings `ŵ_j` of the digit commitments
`t_j` and the boot's outputs `W(y) = (w(y), σ(y))` at every `y ∈ S^k`:

* the collision at `y` is `σ(y)(w(y) − ∑_j L_j(1, y) ŵ_j)` (`bootRPCollision`). Both `w(y)` and
  `∑_j L_j(1, y) ŵ_j` open `∑_j L_j(1, y) t_j`, so it is `0` or a solution of `MSIS_β` with
  `β = γ + ϱ (2Tk + 1) B_d` (`hboot_reconstruct`);
* if every collision is `0`, `hboot_sound` applies with the openings `ŵ_j`, and the input
  accumulator has the witness `(∑_j b^j ŵ_j, 1)` with bound `B_d ∑_{j ≤ k} b^j`, whatever `γ` and
  `ϱ` the outputs had. With `B_d = b − 1` the bound is `b^{k+1} − 1`.

No challenge of the boot is rewound, so the slack is `1` and the bound does not depend on the
outputs' bounds. The outputs' bounds enter only the MSIS bound.
-/

namespace ProtogaLattice.Protocols

open MvPolynomial Finset ProtogaLattice.Math ProtogaLattice.Relations
open scoped Matrix

variable {R : Type*} [CommRing R] {κ m mRP nG t k : ℕ}

/-- The repaired boot's collision at `y`: `σ(y)(w(y) − ∑_j L_j(1, y) ŵ_j)`, for the output `W(y)`
and the tight digit openings `ŵ`. -/
noncomputable def bootRPCollision (W : (Fin k → R) → RelWit R m) (wd : Fin (k + 1) → Fin m → R)
    (y : Fin k → R) : Fin m → R :=
  (W y).s • ((W y).w - fig2Comb (fig2Point y) wd)

/-- `‖∑_j b^j ŵ_j‖ ≤ B_d ∑_{j ≤ k} b^j` when every `‖ŵ_j‖ ≤ B_d`. -/
theorem vecNorm_sum_pow_smul_le {N : NormModel R} {b Bd : ℕ} {wd : Fin (k + 1) → Fin m → R}
    (h : ∀ j, N.vecNorm (wd j) ≤ Bd) :
    N.vecNorm (∑ j : Fin (k + 1), (b : R) ^ (j : ℕ) • wd j) ≤ Bd * ∑ j ∈ range (k + 1), b ^ j := by
  refine (vecNorm_sum_le _ _).trans ?_
  calc ∑ j : Fin (k + 1), N.vecNorm ((b : R) ^ (j : ℕ) • wd j)
      ≤ ∑ j : Fin (k + 1), b ^ (j : ℕ) * Bd := sum_le_sum fun j _ => by
        rw [← Nat.cast_pow]
        exact (vecNorm_natCast_smul_le _ _).trans (Nat.mul_le_mul_left _ (h j))
    _ = Bd * ∑ j ∈ range (k + 1), b ^ j := by
        rw [Fin.sum_univ_eq_sum_range (fun j => b ^ j * Bd), ← sum_mul, mul_comm]

/-- `∑_j L_j(1, y) ŵ_j` opens `∑_j L_j(1, y) t_j` when every `ŵ_j` opens `t_j`. -/
theorem mulVec_fig2Comb {A : Matrix (Fin κ) (Fin m) R} {wd : Fin (k + 1) → Fin m → R}
    {cms : Fin (k + 1) → Fin κ → R} (h : ∀ j, A *ᵥ wd j = cms j) (v : Fin (k + 1) → R) :
    A *ᵥ fig2Comb v wd = fig2Comb v cms := by
  rw [fig2Comb_eq_sum, fig2Comb_eq_sum, mulVec_sum_smul]
  simp only [h]

/-- PGL-Boot from tight digit openings (DR-004). Let `S ⊆ C` with `d < |S|`, `d ≥ 2` and
`T ≥ 1`, and let the public digits satisfy `∑_j b^j x_j = x`. Suppose the message passes the
three checks, the digit commitments have openings `ŵ_j` with `‖ŵ_j‖ ≤ B_d`, and at every
`y ∈ S^k` the output `W(y)` has a unit slack and lies in the homogenized relation with bound `γ`
and slack bound `ϱ`. Then:

* at every `y ∈ S^k` the collision `σ(y)(w(y) − ∑_j L_j(1, y) ŵ_j)` is `0` or a solution of
  `MSIS_{γ + ϱ(2Tk + 1)B_d}`;
* if every collision is `0`, the input accumulator has the witness `(∑_j b^j ŵ_j, 1)` in the
  homogenized relation with bound `B_d ∑_{j ≤ k} b^j` and slack `1`. -/
theorem hboot_reconstruct {N : NormModel R} (Ch : ChallengeSet N) (hT : 1 ≤ Ch.T) {S : Finset R}
    (hSC : S ⊆ Ch.C) {d γ ϱ Bd b : ℕ} (hd : 2 ≤ d) (hcard : d < S.card)
    {A : Matrix (Fin κ) (Fin m) R} {g : Fin nG → MvPolynomial (Fin mRP ⊕ Fin m) R}
    {inp : HAccInst R κ mRP t} {xs : Fin (k + 1) → Fin mRP → R}
    (hxs : ∑ j : Fin (k + 1), (b : R) ^ (j : ℕ) • xs j = inp.x) {msg : BootMsg R κ k}
    (hchk : bootChecks d (b : R) inp.toAccInst msg) {wd : Fin (k + 1) → Fin m → R}
    (hwd : ∀ j, A *ᵥ wd j = msg.cms j ∧ N.vecNorm (wd j) ≤ Bd) {W : (Fin k → R) → RelWit R m}
    (hW : ∀ y : Fin k → R, (∀ j, y j ∈ S) →
      IsUnit (W y).s ∧ HAccRel N A g d γ ϱ (hbootVerifier inp xs msg y) (W y)) :
    (∀ y : Fin k → R, (∀ j, y j ∈ S) →
        bootRPCollision W wd y = 0 ∨
          IsMSISSolution N A (γ + ϱ * ((2 * Ch.T * k + 1) * Bd)) (bootRPCollision W wd y)) ∧
      ((∀ y : Fin k → R, (∀ j, y j ∈ S) → bootRPCollision W wd y = 0) →
        HAccRel N A g d (Bd * ∑ j ∈ range (k + 1), b ^ j) 1 inp
          ⟨∑ j : Fin (k + 1), (b : R) ^ (j : ℕ) • wd j, 1⟩) := by
  have hF : ∀ y : Fin k → R, (∀ j, y j ∈ S) →
      N.vecNorm (fig2Comb (fig2Point y) wd) ≤ (2 * Ch.T * k + 1) * Bd := fun y hy =>
    vecNorm_fig2Comb_le rfl (fun j => by
      induction j using Fin.cases with
      | zero => exact N.opNorm_one_le.trans hT
      | succ i => exact Ch.opNorm_le _ (hSC (hy i))) fun j => (hwd j).2
  refine ⟨fun y hy => ?_, fun hzero => ?_⟩
  · by_cases hv0 : bootRPCollision W wd y = 0
    · exact Or.inl hv0
    obtain ⟨-, hop, hA, hn, -⟩ := hW y hy
    refine Or.inr ⟨hv0, ?_, ?_⟩
    · rw [bootRPCollision, Matrix.mulVec_smul, Matrix.mulVec_sub, hA,
        mulVec_fig2Comb fun j => (hwd j).1]
      show (W y).s • (fig2Comb (fig2Point y) msg.cms - fig2Comb (fig2Point y) msg.cms) = 0
      rw [sub_self, smul_zero]
    · rw [bootRPCollision, smul_sub]
      refine (N.vecNorm_sub_le _ _).trans (Nat.add_le_add hn ?_)
      exact (N.vecNorm_smul_le _ _).trans (Nat.mul_le_mul hop (hF y hy))
  have hcons : ∀ y : Fin k → R, (∀ j, y j ∈ S) → (W y).w = fig2Comb (fig2Point y) wd :=
    fun y hy => by
      have h := hzero y hy
      rw [bootRPCollision, (hW y hy).1.smul_eq_zero, sub_eq_zero] at h
      exact h
  have hS : ∀ a ∈ S, ∀ c ∈ S, a ≠ c → a - c ∈ nonZeroDivisors R := fun a ha c hc hac =>
    (Ch.isUnit_sub a (hSC ha) c (hSC hc) hac).mem_nonZeroDivisors
  obtain ⟨hA, he⟩ := hboot_sound (f := g) (inp := inp) (msg := msg) hS hd hcard hxs hchk
    (wbar := wd) (fun j => (hwd j).1) fun y hy => by
      have h := (hW y hy).2.2.2.2
      rwa [hcons y hy] at h
  refine ⟨N.opNorm_one_le, hA, ?_, he⟩
  rw [one_smul]
  exact vecNorm_sum_pow_smul_le fun j => (hwd j).2

end ProtogaLattice.Protocols
