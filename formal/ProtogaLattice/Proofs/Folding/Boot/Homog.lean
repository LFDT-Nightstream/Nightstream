import ProtogaLattice.Foundations.Commitments.Homog
import ProtogaLattice.Spec.Folding.Boot.Basic

/-!
# PGL-Boot on the homogenized accumulator of DR-001

DR-001 item 8 (`paper/decisions/DR-001-homogenized-fold.md`). Paper: Figure 3 (lines 640–715),
Theorem 3 (line 719) and Appendix D.5 (lines 1385–1436) of
`docs/ProtogaLattice-Lattice-based-Algebraic-Folding_2026-1317.md`.

With the slack `u` fixed, `f_u = f^h(u, ·)` is `homogAt d u f`, the homogenization with `none`
sent to the constant `u`. It is a polynomial over the variables of `f`:

* `f_u(ω) = f^h(u, ω)` (`eval_homogAt`);
* `deg f_u ≤ d` for every `f`, because `f^h` is homogeneous of degree `d` (`totalDegree_homogAt_le`);
* `f_u(0) = 0` when `f(0) = 0` (`eval_zero_homogAt`);
* the homogenized accumulator equation with slack `u` is Definition 6's equation for `f_u`
  (`hAccEq_iff`), and `HAccRel` is Definition 6's `Ξ^acc` for `f_u` (`hAccRel_iff`).

So PGL-Boot runs unchanged on `f_u`: the checks are `bootChecks` and the honest prover is
`bootHonest` for `f_u`. `bootVerifier` outputs an `AccInst`, which has no slack, so
`hbootVerifier` pairs its output with the input's `u`. `hboot_complete` and `hboot_sound` are
`boot_complete` and `boot_sound` for `f_u`. Neither needs `deg f_i ≤ d`, since `homogenize d`
truncates every `f_i` to degree `d`; `hboot_complete` needs `f(0) = 0`, as `boot_complete` does.
-/

namespace ProtogaLattice.Protocols

open MvPolynomial ProtogaLattice.Math ProtogaLattice.Relations
open scoped Matrix

variable {R : Type*} [CommRing R] {σ : Type*}

/-- DR-001 item 8: `f_u = f^h(u, ·)`, the homogenization of `f` with its slack fixed to `u`. -/
noncomputable def homogAt (d : ℕ) (u : R) (f : MvPolynomial σ R) : MvPolynomial σ R :=
  aeval (Option.elim' (C u) X) (homogenize d f)

theorem eval_homogAt (d : ℕ) (u : R) (f : MvPolynomial σ R) (ω : σ → R) :
    eval ω (homogAt d u f) = eval (Option.elim' u ω) (homogenize d f) := by
  rw [homogAt, MvPolynomial.eval_aeval_eq_eval]
  congr 2
  funext o
  cases o <;> simp

theorem totalDegree_homogAt_le (d : ℕ) (u : R) (f : MvPolynomial σ R) :
    (homogAt d u f).totalDegree ≤ d := by
  have h := MvPolynomial.totalDegree_aeval_le (D := 1) (g := Option.elim' (C u) X)
    (fun o => by cases o <;> simp [MvPolynomial.totalDegree_X_le]) (homogenize d f)
  rw [mul_one] at h
  exact h.trans (totalDegree_homogenize_le d f)

/-- With `f(0) = 0`, `f_u(0) = f^h(u, 0) = 0`: the map `ω ↦ f^h(u, ω)` has no constant term. -/
theorem eval_zero_homogAt {f : MvPolynomial σ R} (hf : eval 0 f = 0) (d : ℕ) (u : R) :
    eval 0 (homogAt d u f) = 0 := by
  rw [eval_homogAt]
  exact eval_homogenize_zero hf d u

/-- Figure 3's verifier output on a homogenized accumulator: `bootVerifier`'s output with the
input's slack `u`. -/
noncomputable def hbootVerifier {κ mRP t k : ℕ} (inp : HAccInst R κ mRP t)
    (xs : Fin (k + 1) → Fin mRP → R) (msg : BootMsg R κ k) (y : Fin k → R) : HAccInst R κ mRP t :=
  ⟨bootVerifier inp.toAccInst xs msg y, inp.u⟩

variable {κ m mRP n t : ℕ}

/-- The homogenized accumulator equation with slack `u` is Definition 6's equation for `f_u`. -/
theorem hAccEq_iff (f : Fin n → MvPolynomial (Fin mRP ⊕ Fin m) R) (d : ℕ)
    (inst : HAccInst R κ mRP t) (w : Fin m → R) :
    HAccEq f d inst w ↔
      ∑ i : Fin n, pow inst.β i * eval (Sum.elim inst.x w) (homogAt d inst.u (f i)) = inst.e := by
  simp only [HAccEq, eval_homogAt]

/-- `HAccRel` with slack `u` is Definition 6's `Ξ^acc` for `f_u`. -/
theorem hAccRel_iff (N : NormModel R) (A : Matrix (Fin κ) (Fin m) R)
    (f : Fin n → MvPolynomial (Fin mRP ⊕ Fin m) R) (d B ϱ : ℕ) (inst : HAccInst R κ mRP t)
    (wit : RelWit R m) :
    HAccRel N A f d B ϱ inst wit ↔
      AccRel N A (fun i => homogAt d inst.u (f i)) B ϱ inst.toAccInst wit := by
  rw [HAccRel, AccRel, hAccEq_iff]

/-- PGL-Boot completeness on the homogenized accumulator (DR-001 item 8): `boot_complete` for
`f_u`. Take an accumulator `((t, x, u, β, e); w)` in the homogenized relation and a digit
decomposition `w = ∑_j b^j w_j`, `x = ∑_j b^j x_j` with every `‖w_j‖ ≤ b − 1`. The honest message
for `f_u` passes the three checks, and at every challenge `y_1, …, y_k ∈ C` the output, with the
same `u`, witness `∑_j c_j w_j` and slack `1`, lies in the homogenized relation with norm bound
`(2Tk + 1)(b − 1)`. -/
theorem hboot_complete {k d b γ' : ℕ} {N : NormModel R} (Ch : ChallengeSet N) (hT : 1 ≤ Ch.T)
    {A : Matrix (Fin κ) (Fin m) R} {f : Fin n → MvPolynomial (Fin mRP ⊕ Fin m) R}
    (hf0 : ∀ i, eval 0 (f i) = 0) {inp : HAccInst R κ mRP t} {w : Fin m → R}
    (hacc : HAccRel N A f d γ' 1 inp ⟨w, 1⟩) {xs : Fin (k + 1) → Fin mRP → R}
    {ws : Fin (k + 1) → Fin m → R} (hxs : ∑ j : Fin (k + 1), (b : R) ^ (j : ℕ) • xs j = inp.x)
    (hws : ∑ j : Fin (k + 1), (b : R) ^ (j : ℕ) • ws j = w)
    (hnorm : ∀ j, N.vecNorm (ws j) ≤ b - 1) :
    bootChecks d (b : R) inp.toAccInst (bootHonest A inp.β (fun i => homogAt d inp.u (f i)) xs ws) ∧
      ∀ y : Fin k → R, (∀ j, y j ∈ Ch.C) →
        HAccRel N A f d ((2 * Ch.T * k + 1) * (b - 1)) 1
          (hbootVerifier inp xs (bootHonest A inp.β (fun i => homogAt d inp.u (f i)) xs ws) y)
          ⟨fig2Comb (fig2Point y) ws, 1⟩ := by
  obtain ⟨hchk, hout⟩ := boot_complete Ch hT (fun i => totalDegree_homogAt_le d inp.u (f i))
    (fun i => eval_zero_homogAt (hf0 i) d inp.u) ((hAccRel_iff N A f d γ' 1 inp _).mp hacc) hxs
    hws hnorm
  exact ⟨hchk, fun y hy => (hAccRel_iff N A f d _ 1 _ _).mpr (hout y hy)⟩

/-- PGL-Boot soundness on the homogenized accumulator, deterministic algebraic core (DR-001
item 8): `boot_sound` for `f_u`. Let `S` be a finite sampling set with `d < |S|` and `d ≥ 2`.
Suppose the message passes the three checks, the openings `w̄_j` satisfy `A w̄_j = t_j`, and at
every challenge `y_1, …, y_k ∈ S` the homogenized output equation with the same `u` holds for the
witness `∑_j c_j(y) w̄_j`. Then `w̄ = ∑_j b^j w̄_j` satisfies `A w̄ = t` and
`∑_i pow_i(β) f_i^h(u, x, w̄) = e`.

Assumed and not modelled as in `boot_sound`: one set of openings serves every challenge, and the
norm bounds of the extraction are left out. -/
theorem hboot_sound {k d : ℕ} {S : Finset R}
    (hS : ∀ c ∈ S, ∀ c' ∈ S, c ≠ c' → c - c' ∈ nonZeroDivisors R) (hd : 2 ≤ d)
    (hcard : d < S.card) {A : Matrix (Fin κ) (Fin m) R}
    {f : Fin n → MvPolynomial (Fin mRP ⊕ Fin m) R} {b : R} {inp : HAccInst R κ mRP t}
    {xs : Fin (k + 1) → Fin mRP → R} (hxs : ∑ j : Fin (k + 1), b ^ (j : ℕ) • xs j = inp.x)
    {msg : BootMsg R κ k} (hchk : bootChecks d b inp.toAccInst msg)
    {wbar : Fin (k + 1) → Fin m → R} (hopen : ∀ j, A *ᵥ wbar j = msg.cms j)
    (hout : ∀ y : Fin k → R, (∀ j, y j ∈ S) →
      HAccEq f d (hbootVerifier inp xs msg y) (fig2Comb (fig2Point y) wbar)) :
    A *ᵥ (∑ j : Fin (k + 1), b ^ (j : ℕ) • wbar j) = inp.cm ∧
      HAccEq f d inp (∑ j : Fin (k + 1), b ^ (j : ℕ) • wbar j) := by
  have hout' : ∀ y : Fin k → R, (∀ j, y j ∈ S) →
      ∑ i : Fin n, pow inp.β i * eval (Sum.elim (bootVerifier inp.toAccInst xs msg y).x
          (fig2Comb (fig2Point y) wbar)) (homogAt d inp.u (f i)) =
        (bootVerifier inp.toAccInst xs msg y).e :=
    fun y hy => (hAccEq_iff f d (hbootVerifier inp xs msg y) _).mp (hout y hy)
  obtain ⟨hA, he⟩ := boot_sound (f := fun i => homogAt d inp.u (f i)) (inp := inp.toAccInst) hS
    hd hcard (fun i => totalDegree_homogAt_le d inp.u (f i)) hxs hchk hopen hout'
  exact ⟨hA, (hAccEq_iff f d inp _).mpr he⟩

end ProtogaLattice.Protocols
