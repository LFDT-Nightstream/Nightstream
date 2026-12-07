import ProtogaLattice.Foundations.Commitments.Homog
import ProtogaLattice.Proofs.Folding.PGLFold.Seed

/-!
# DR-001: PGL-Fold with a homogenizing slack, completeness and deterministic soundness

Decision record: `paper/decisions/DR-001-homogenized-fold.md`, items 2–6. Paper: Figure 2
(lines 531–603), Theorem 2 (lines 507–511) and Appendix D.4 (lines 1201–1383) of
`docs/ProtogaLattice-Lattice-based-Algebraic-Folding_2026-1317.md`.

DR-001 keeps Figure 2's rounds 1 and 2 and replaces round 3. Conventions:

* `f_i^h = homogenize d f_i`, and `ω̂_0 = (u_0, x_0, w_0)` and `ω̂_j = (1, x_j, w_j)` are the
  points `Option.elim' u (Sum.elim x w)`. The witnesses are numbered `0, …, k`, the accumulator
  first. The challenges of round 3 are `c_1, …, c_k`, numbered `0, …, k − 1`;
* `F i` for `i : Fin t` is `F_{i+1}`, and `δ⃗_ℓ = δ^{2^ℓ}`, as in `Spec.Folding.PGLFold.Verifier`;
* `Φ*_h = ∑_i pow_i(β*) f_i^h` is `bootPhi β* f^h`, with `β* = β + α δ⃗`.

The verifier (`hfoldVerifier`) receives `F_1, …, F_t` after `δ` and `G ∈ R[c_1, …, c_k]` after `α`.
It checks that `deg G ≤ d`, that `G` has no constant term and that `G` has no pure power `c_j^d`
(`hfoldChecks`). It samples `c` and outputs `t* = t_0 + ∑_j c_j t_j`, `x* = x_0 + ∑_j c_j x_j`,
`u* = u_0 + ∑_j c_j`, `β*` and `e* = e + ∑_{i=1}^t F_i α^i + G(c)`. DR-001 sends the coefficients
of `G`; here `G` is the polynomial they define.

* At `d = 1` the checks hold exactly when `G = 0` (`hfoldChecks_one_iff`).
* `hfoldHonest` is the honest prover. `F` is `foldF` of the homogenized constraints at `ω̂_0`,
  `G(c) = Φ*_h(ω̂_0 + ∑_j c_j ω̂_j) − F(α)`, and the output witness is `w_0 + ∑_j c_j w_j` with
  slack `1`.
* `hfold_complete` (DR-001 item 5): from an accumulator in the homogenized relation with bound `γ`
  and fresh inputs in `Ξ^fold_{B,1}`, with `deg f_i ≤ d`, the honest `G` passes the checks, and at
  every `c ∈ C^k` the output lies in the homogenized relation with bound `γ + kTB`.
* `hfold_sound_at` (DR-001 item 6): at fixed `δ, α`, if `G` passes the checks and the output
  equation holds for `w̄_0 + ∑_j c_j w̄_j` at every `c ∈ S^k`, then `Φ*(ω̄_j) = 0` for every fresh
  `j` and `Φ*_h(ω̂_0) = e + ∑_{i=1}^t F_i α^i`.
* `hfold_sound` adds D.4's `(α, δ)` step and concludes `f(x_j, w̄_j) = 0` for every row and
  `∑_i pow_i(β) f_i^h(u_0, x_0, w̄_0) = e`.
-/

namespace ProtogaLattice.Protocols

open MvPolynomial Finset ProtogaLattice.Math ProtogaLattice.Relations
open scoped Matrix

variable {R : Type*} [CommRing R]

/-- DR-001's verifier input: a homogenized accumulator instance and `k` fresh instances. -/
structure HFoldInput (R : Type*) (κ mRP t k : ℕ) where
  acc : HAccInst R κ mRP t
  fresh : Fin k → FoldInst R κ mRP

/-- A deterministic prover for DR-001 that has fixed its input instances. By its type, each
message depends only on the challenges sent before it: `F_1, …, F_t` on `δ`, `G` on `δ` and `α`,
and the output witness `(w*, s*)` on `δ`, `α` and `c_1, …, c_k`. -/
structure HFoldProver (R : Type*) [CommRing R] (m t k : ℕ) where
  F : R → Fin t → R
  G : R → R → MvPolynomial (Fin k) R
  out : R → R → (Fin k → R) → RelWit R m

/-- DR-001 item 4's checks on `G`: total degree at most `d`, no constant term, and no pure power
`c_j^d`. -/
def hfoldChecks {k : ℕ} (d : ℕ) (G : MvPolynomial (Fin k) R) : Prop :=
  G.totalDegree ≤ d ∧ G.coeff 0 = 0 ∧ ∀ j, G.coeff (Finsupp.single j d) = 0

/-- At degree `1`, DR-001's checks on `G` hold exactly when `G = 0`: its monomials of degree at
most `1` are the constant and the `c_j`, which the checks exclude. So the fold sends no `G`. -/
theorem hfoldChecks_one_iff {k : ℕ} (G : MvPolynomial (Fin k) R) : hfoldChecks 1 G ↔ G = 0 := by
  constructor
  · rintro ⟨hdeg, h0, h1⟩
    ext d
    by_contra hd
    have hd0 : G.coeff d ≠ 0 := by simpa using hd
    have hle : d.degree ≤ 1 := (le_totalDegree (mem_support_iff.mpr hd0)).trans hdeg
    rcases Nat.le_one_iff_eq_zero_or_eq_one.mp hle with h | h
    · rw [(Finsupp.degree_eq_zero_iff d).mp h] at hd0
      exact hd0 h0
    · obtain ⟨j, rfl⟩ : d ∈ Set.range fun j : Fin k => Finsupp.single j 1 := by
        rw [Finsupp.range_single_one]
        exact h
      exact hd0 (h1 j)
  · rintro rfl
    exact ⟨by simp, by simp, fun _ => by simp⟩

/-- DR-001 item 4's verifier output `(t*, x*, u*, β*, e*)`, from the input, the prover's messages
`F_1, …, F_t` and `G`, and the challenges `δ`, `α` and `c_1, …, c_k`: `t* = t_0 + ∑_j c_j t_j`,
`x* = x_0 + ∑_j c_j x_j`, `u* = u_0 + ∑_j c_j`, `β*_ℓ = β_ℓ + α δ^{2^ℓ}` and
`e* = e + ∑_{i=1}^t F_i α^i + G(c)`. -/
noncomputable def hfoldVerifier {κ mRP t k : ℕ} (inp : HFoldInput R κ mRP t k) (δ α : R)
    (F : Fin t → R) (G : MvPolynomial (Fin k) R) (c : Fin k → R) : HAccInst R κ mRP t where
  cm := inp.acc.cm + ∑ j, c j • (inp.fresh j).cm
  x := inp.acc.x + ∑ j, c j • (inp.fresh j).x
  β := fun l => inp.acc.β l + α * δ ^ 2 ^ (l : ℕ)
  e := inp.acc.e + ∑ i : Fin t, F i * α ^ ((i : ℕ) + 1) + eval c G
  u := inp.acc.u + ∑ j, c j

/-- DR-001's honest prover, from the input instance and the witnesses `ws` (accumulator first).
`F_i` is the coefficient of `X^i` in `F(X) = ∑_i pow_i(β + X δ⃗) f_i^h(ω̂_0)` for `1 ≤ i ≤ t`.
`G(c) = Φ*_h(ω̂_0 + ∑_j c_j ω̂_j) − F(α)` with `Φ*_h = ∑_i pow_i(β*) f_i^h`. The output witness is
`w_0 + ∑_j c_j w_j` with slack `1`. -/
noncomputable def hfoldHonest {κ m mRP n t k : ℕ} (d : ℕ)
    (f : Fin n → MvPolynomial (Fin mRP ⊕ Fin m) R) (inp : HFoldInput R κ mRP t k)
    (ws : Fin (k + 1) → Fin m → R) : HFoldProver R m t k where
  F δ i := (foldF inp.acc.β (fun i => homogenize d (f i))
    (Option.elim' inp.acc.u (Sum.elim inp.acc.x (ws 0))) δ).coeff ((i : ℕ) + 1)
  G δ α := affSubst (Option.elim' inp.acc.u (Sum.elim inp.acc.x (ws 0)))
      (fun j => Option.elim' 1 (Sum.elim (inp.fresh j).x (ws j.succ)))
      (bootPhi (fun l => inp.acc.β l + α * δ ^ 2 ^ (l : ℕ)) fun i => homogenize d (f i)) -
    C ((foldF inp.acc.β (fun i => homogenize d (f i))
      (Option.elim' inp.acc.u (Sum.elim inp.acc.x (ws 0))) δ).eval α)
  out _ _ c := ⟨ws 0 + ∑ j, c j • ws j.succ, 1⟩

/-- The output point `(u*, x*, w_0 + ∑_j c_j w_j)` is the fold `ω̂_0 + ∑_j c_j ω̂_j` of the input
points, with `ω̂_0 = (u_0, x_0, w_0)` and `ω̂_j = (1, x_j, w_j)`. -/
theorem elim_hfoldVerifier {κ m mRP t k : ℕ} (inp : HFoldInput R κ mRP t k) (δ α : R)
    (F : Fin t → R) (G : MvPolynomial (Fin k) R) (c : Fin k → R) (ws : Fin (k + 1) → Fin m → R) :
    Option.elim' (hfoldVerifier inp δ α F G c).u
        (Sum.elim (hfoldVerifier inp δ α F G c).x (ws 0 + ∑ j, c j • ws j.succ)) =
      Option.elim' inp.acc.u (Sum.elim inp.acc.x (ws 0)) +
        ∑ j, c j • Option.elim' 1 (Sum.elim (inp.fresh j).x (ws j.succ)) := by
  funext o
  rcases o with _ | v | v <;> simp [hfoldVerifier, Finset.sum_apply]

theorem isHomogeneous_bootPhi_homogenize {σ : Type*} {n t : ℕ} (β : Fin t → R) (d : ℕ)
    (f : Fin n → MvPolynomial σ R) :
    (bootPhi β fun i => homogenize d (f i)).IsHomogeneous d :=
  IsHomogeneous.sum _ _ _ fun i _ => (isHomogeneous_homogenize d (f i)).C_mul _

/-- `Φ*_h(1, ω) = Φ*(ω)` for `deg f_i ≤ d`. -/
theorem eval_bootPhi_homogenize_one {σ : Type*} {n t d : ℕ} (β : Fin t → R)
    {f : Fin n → MvPolynomial σ R} (hdeg : ∀ i, (f i).totalDegree ≤ d) (ω : σ → R) :
    eval (Option.elim' 1 ω) (bootPhi β fun i => homogenize d (f i)) =
      ∑ i : Fin n, pow β i * eval ω (f i) := by
  rw [eval_bootPhi]
  exact sum_congr rfl fun i _ => by rw [eval_homogenize_one (hdeg i)]

/-- `‖w_0 + ∑_j c_j w_j‖ ≤ γ + kTB` from `‖w_0‖ ≤ γ`, `‖w_j‖ ≤ B` and `‖c_j‖_op ≤ T`. -/
theorem vecNorm_hfold_le {N : NormModel R} {k m T γ B : ℕ} {c : Fin k → R}
    (hc : ∀ j, N.opNorm (c j) ≤ T) {w : Fin (k + 1) → Fin m → R} (hw0 : N.vecNorm (w 0) ≤ γ)
    (hw : ∀ j : Fin k, N.vecNorm (w j.succ) ≤ B) :
    N.vecNorm (w 0 + ∑ j, c j • w j.succ) ≤ γ + k * T * B := by
  refine N.vecNorm_le_iff.mpr fun i => ?_
  simp only [Pi.add_apply, Finset.sum_apply, Pi.smul_apply, smul_eq_mul]
  refine (N.norm_add_le _ _).trans (Nat.add_le_add ((N.norm_le_vecNorm _ i).trans hw0) ?_)
  refine (N.norm_sum_le _ _).trans ?_
  calc ∑ j, N.norm (c j * w j.succ i) ≤ ∑ _j : Fin k, T * B := sum_le_sum fun j _ =>
        (N.norm_mul_le _ _).trans (Nat.mul_le_mul (hc j) ((N.norm_le_vecNorm _ i).trans (hw j)))
    _ = k * T * B := by simp [mul_assoc]

/-- DR-001 completeness (item 5). Take an accumulator `((t_0, x_0, u_0, β, e); (w_0, 1))` in the
homogenized relation with bound `γ`, fresh inputs `((t_j, x_j); (w_j, 1))` in `Ξ^fold_{B,1}`, and
constraints with `deg f_i ≤ d`. For every `δ` and `α`, the honest `G` passes the checks, and for
every `c ∈ C^k` the verifier's output with the honest witness `(w_0 + ∑_j c_j w_j, 1)` lies in the
homogenized relation with bound `γ + kTB`. `f(0) = 0` is not needed. -/
theorem hfold_complete {κ m mRP n t k d γ B : ℕ} {N : NormModel R} (Ch : ChallengeSet N)
    {A : Matrix (Fin κ) (Fin m) R} {f : Fin n → MvPolynomial (Fin mRP ⊕ Fin m) R}
    (hdeg : ∀ i, (f i).totalDegree ≤ d) {inp : HFoldInput R κ mRP t k}
    {ws : Fin (k + 1) → Fin m → R} (hacc : HAccRel N A f d γ 1 inp.acc ⟨ws 0, 1⟩)
    (hfresh : ∀ j, FoldRel N A f B 1 (inp.fresh j) ⟨ws j.succ, 1⟩) (δ α : R) :
    hfoldChecks d ((hfoldHonest d f inp ws).G δ α) ∧
      ∀ c : Fin k → R, (∀ j, c j ∈ Ch.C) →
        HAccRel N A f d (γ + k * Ch.T * B) 1
          (hfoldVerifier inp δ α ((hfoldHonest d f inp ws).F δ) ((hfoldHonest d f inp ws).G δ α) c)
          ((hfoldHonest d f inp ws).out δ α c) := by
  obtain ⟨-, hA0, hn0, he⟩ := hacc
  dsimp only at hA0 hn0 he
  rw [one_smul] at hn0
  set fh : Fin n → MvPolynomial (Option (Fin mRP ⊕ Fin m)) R := fun i => homogenize d (f i)
  set a := Option.elim' inp.acc.u (Sum.elim inp.acc.x (ws 0))
  set b : Fin k → Option (Fin mRP ⊕ Fin m) → R :=
    fun j => Option.elim' 1 (Sum.elim (inp.fresh j).x (ws j.succ))
  set Φ := bootPhi (fun l => inp.acc.β l + α * δ ^ 2 ^ (l : ℕ)) fh
  set Fp := foldF inp.acc.β fh a δ
  have hG : (hfoldHonest d f inp ws).G δ α = affSubst a b Φ - C (Fp.eval α) := rfl
  have hΦ : Φ.IsHomogeneous d := isHomogeneous_bootPhi_homogenize _ d f
  have hFα : Fp.eval α = eval a Φ := by rw [eval_foldF, eval_bootPhi]
  have hF0 : Fp.eval 0 = inp.acc.e := by
    rw [eval_foldF, ← he]
    simp only [zero_mul, add_zero]
    rfl
  have hFexp : inp.acc.e + ∑ i : Fin t, (hfoldHonest d f inp ws).F δ i * α ^ ((i : ℕ) + 1) =
      Fp.eval α := by
    rw [eval_eq_eval_zero_add_coeff (natDegree_foldF_le _ _ _ δ) α, hF0]
    rfl
  have hc0 : ((hfoldHonest d f inp ws).G δ α).coeff 0 = 0 := by
    rw [hG, coeff_sub, coeff_zero_affSubst, coeff_zero_C, hFα, sub_self]
  refine ⟨⟨?_, hc0, fun j => ?_⟩, fun c hc => ⟨N.opNorm_one_le, ?_, ?_, ?_⟩⟩
  · rw [hG]
    refine (totalDegree_sub _ _).trans (max_le ((totalDegree_affSubst_le a b Φ).trans
      hΦ.totalDegree_le) (by simp))
  · rcases Nat.eq_zero_or_pos d with rfl | hd
    · rw [Finsupp.single_zero]
      exact hc0
    · rw [hG, coeff_sub, coeff_single_affSubst hΦ, coeff_C,
        ite_eq_right (Finsupp.single_ne_zero.mpr hd.ne').symm, sub_zero,
        eval_bootPhi_homogenize_one _ hdeg]
      exact sum_eq_zero fun i _ => by rw [(hfresh j).2.2.2 i, mul_zero]
  · show A *ᵥ (ws 0 + ∑ j, c j • ws j.succ) = inp.acc.cm + ∑ j, c j • (inp.fresh j).cm
    rw [Matrix.mulVec_add, mulVec_sum_smul, hA0]
    exact congrArg _ (sum_congr rfl fun j _ => by rw [(hfresh j).2.1])
  · show N.vecNorm ((1 : R) • (ws 0 + ∑ j, c j • ws j.succ)) ≤ _
    rw [one_smul]
    refine vecNorm_hfold_le (fun j => Ch.opNorm_le _ (hc j)) hn0 fun j => ?_
    have h := (hfresh j).2.2.1
    rwa [one_smul] at h
  · show ∑ i : Fin n, pow (fun l => inp.acc.β l + α * δ ^ 2 ^ (l : ℕ)) i *
        eval (Option.elim' (hfoldVerifier inp δ α ((hfoldHonest d f inp ws).F δ)
          ((hfoldHonest d f inp ws).G δ α) c).u (Sum.elim (hfoldVerifier inp δ α
            ((hfoldHonest d f inp ws).F δ) ((hfoldHonest d f inp ws).G δ α) c).x
              (ws 0 + ∑ j, c j • ws j.succ))) (fh i) =
      inp.acc.e + ∑ i : Fin t, (hfoldHonest d f inp ws).F δ i * α ^ ((i : ℕ) + 1) +
        eval c ((hfoldHonest d f inp ws).G δ α)
    rw [elim_hfoldVerifier, ← eval_bootPhi, hFexp, hG, map_sub, eval_affSubst, eval_C]
    ring

/-- DR-001 soundness at fixed `δ` and `α` (item 6). Let `S` be a finite sampling set with
`d < |S|`, let `d ≥ 1`, and let every `f_i` have total degree at most `d`. Suppose `G` passes the
checks and, at every `c ∈ S^k`, the output equation holds for the witness
`w̄_0 + ∑_j c_j w̄_j`. Then `Φ*(x_j, w̄_j) = 0` for every fresh input and
`Φ*_h(u_0, x_0, w̄_0) = e + ∑_{i=1}^t F_i α^i`, where `Φ* = ∑_i pow_i(β*) f_i` and
`β* = β + α δ⃗`. The grid lemma makes `Φ*_h(ω̂_0 + ∑_j c_j ω̂_j) − e*` the zero polynomial in `c`.
With the checks on `G`, its `c_j^d` coefficient is `Φ*(ω̄_j)` and its constant coefficient is
`Φ*_h(ω̂_0) − e − ∑_{i=1}^t F_i α^i`. -/
theorem hfold_sound_at {κ m mRP n t k d : ℕ} {S : Finset R}
    (hS : ∀ a ∈ S, ∀ b ∈ S, a ≠ b → a - b ∈ nonZeroDivisors R) (hd : 1 ≤ d) (hcard : d < S.card)
    {f : Fin n → MvPolynomial (Fin mRP ⊕ Fin m) R} (hdeg : ∀ i, (f i).totalDegree ≤ d)
    {inp : HFoldInput R κ mRP t k} {δ α : R} {F : Fin t → R} {G : MvPolynomial (Fin k) R}
    (hchk : hfoldChecks d G) {ws : Fin (k + 1) → Fin m → R}
    (hout : ∀ c : Fin k → R, (∀ j, c j ∈ S) →
      HAccEq f d (hfoldVerifier inp δ α F G c) (ws 0 + ∑ j, c j • ws j.succ)) :
    (∀ j : Fin k, ∑ i : Fin n, pow (fun l => inp.acc.β l + α * δ ^ 2 ^ (l : ℕ)) i *
        eval (Sum.elim (inp.fresh j).x (ws j.succ)) (f i) = 0) ∧
      ∑ i : Fin n, pow (fun l => inp.acc.β l + α * δ ^ 2 ^ (l : ℕ)) i *
          eval (Option.elim' inp.acc.u (Sum.elim inp.acc.x (ws 0))) (homogenize d (f i)) =
        inp.acc.e + ∑ i : Fin t, F i * α ^ ((i : ℕ) + 1) := by
  obtain ⟨hGdeg, hG0, hGj⟩ := hchk
  set a := Option.elim' inp.acc.u (Sum.elim inp.acc.x (ws 0))
  set b : Fin k → Option (Fin mRP ⊕ Fin m) → R :=
    fun j => Option.elim' 1 (Sum.elim (inp.fresh j).x (ws j.succ))
  set Φ := bootPhi (fun l => inp.acc.β l + α * δ ^ 2 ^ (l : ℕ)) fun i => homogenize d (f i)
  set E := inp.acc.e + ∑ i : Fin t, F i * α ^ ((i : ℕ) + 1)
  have hΦ : Φ.IsHomogeneous d := isHomogeneous_bootPhi_homogenize _ d f
  have hzero : affSubst a b Φ - C E - G = 0 := by
    refine MvPolynomial.eq_zero_of_eval_grid hS hcard (fun i => (degreeOf_le_totalDegree _ i).trans ?_)
      fun c hc => ?_
    · refine (totalDegree_sub _ _).trans (max_le ((totalDegree_sub _ _).trans (max_le
        ((totalDegree_affSubst_le a b Φ).trans hΦ.totalDegree_le) (by simp))) hGdeg)
    · have h : eval (a + ∑ j, c j • b j) Φ = E + eval c G := by
        have h := hout c hc
        rw [HAccEq, elim_hfoldVerifier, ← eval_bootPhi] at h
        exact h
      rw [map_sub, map_sub, eval_affSubst, eval_C, h]
      ring
  refine ⟨fun j => ?_, ?_⟩
  · have h := congrArg (fun P : MvPolynomial _ R => P.coeff (Finsupp.single j d)) hzero
    rw [coeff_sub, coeff_sub, coeff_single_affSubst hΦ, coeff_C,
      ite_eq_right (Finsupp.single_ne_zero.mpr (by omega)).symm, hGj j, AddMonoidAlgebra.coeff_zero,
      Finsupp.zero_apply, sub_zero,
      sub_zero, eval_bootPhi_homogenize_one _ hdeg] at h
    exact h
  · have h := congrArg (fun P : MvPolynomial _ R => P.coeff 0) hzero
    rw [coeff_sub, coeff_sub, coeff_zero_affSubst, coeff_zero_C, hG0, AddMonoidAlgebra.coeff_zero,
      Finsupp.zero_apply, sub_zero,
      sub_eq_zero, eval_bootPhi] at h
    exact h

/-- DR-001 soundness, deterministic algebraic core (item 6 with D.4's `(α, δ)` step). Let `S` be
a finite sampling set with `d < |S|` and `2^t − 1 < |S|`, let `1 ≤ d`, `n ≤ 2^t` and
`deg f_i ≤ d`. Suppose `G` passes the checks at every `δ, α ∈ S`, the openings `w̄_0, …, w̄_k`
satisfy `A w̄_j = t_j`, and at every `δ, α ∈ S` and `c ∈ S^k` the output equation holds for the
witness `w̄_0 + ∑_j c_j w̄_j`. Then every fresh input satisfies every row, `f_i(x_j, w̄_j) = 0`, and
the accumulator satisfies `∑_i pow_i(β) f_i^h(u_0, x_0, w̄_0) = e`. The inputs lie in their
relations without the norm bounds.

Assumed: one set of openings `w̄_j` serves every challenge. D.4 and DR-001 item 7 obtain this from
MSIS binding. Not modelled: the norm bounds of the extraction. The grid lemma in `α` needs
`t < |S|`, which follows from `2^t − 1 < |S|`. -/
theorem hfold_sound {κ m mRP n t k d : ℕ} {S : Finset R}
    (hS : ∀ a ∈ S, ∀ b ∈ S, a ≠ b → a - b ∈ nonZeroDivisors R) (hd : 1 ≤ d) (hcard : d < S.card)
    (hcardt : 2 ^ t - 1 < S.card) (hn : n ≤ 2 ^ t) {A : Matrix (Fin κ) (Fin m) R}
    {f : Fin n → MvPolynomial (Fin mRP ⊕ Fin m) R} (hdeg : ∀ i, (f i).totalDegree ≤ d)
    {inp : HFoldInput R κ mRP t k} (P : HFoldProver R m t k)
    (hchk : ∀ δ ∈ S, ∀ α ∈ S, hfoldChecks d (P.G δ α)) {ws : Fin (k + 1) → Fin m → R}
    (hopen : A *ᵥ ws 0 = inp.acc.cm ∧ ∀ j, A *ᵥ ws j.succ = (inp.fresh j).cm)
    (hout : ∀ δ ∈ S, ∀ α ∈ S, ∀ c : Fin k → R, (∀ j, c j ∈ S) →
      HAccEq f d (hfoldVerifier inp δ α (P.F δ) (P.G δ α) c) (ws 0 + ∑ j, c j • ws j.succ)) :
    (A *ᵥ ws 0 = inp.acc.cm ∧ HAccEq f d inp.acc (ws 0)) ∧
      ∀ j, A *ᵥ ws j.succ = (inp.fresh j).cm ∧
        ∀ i, eval (Sum.elim (inp.fresh j).x (ws j.succ)) (f i) = 0 := by
  have hat := fun δ hδ α hα => hfold_sound_at hS hd hcard hdeg (hchk δ hδ α hα) (hout δ hδ α hα)
  obtain ⟨δ₀, hδ₀⟩ : S.Nonempty := card_pos.mp (by omega)
  have ht : t < S.card := (Nat.le_sub_one_of_lt Nat.lt_two_pow_self).trans_lt hcardt
  refine ⟨⟨hopen.1, ?_⟩, fun j => ⟨hopen.2 j, eq_zero_of_pow_seed hS hn hcardt inp.acc.β
    fun δ hδ α hα => (hat δ hδ α hα).1 j⟩⟩
  have h := eval_zero_eq_of_eval_eq hS ht (natDegree_foldF_le inp.acc.β
    (fun i => homogenize d (f i)) (Option.elim' inp.acc.u (Sum.elim inp.acc.x (ws 0))) δ₀)
    (F := P.F δ₀) fun α hα => by rw [eval_foldF]; exact (hat δ₀ hδ₀ α hα).2
  rw [eval_foldF] at h
  unfold HAccEq
  simpa only [zero_mul, add_zero] using h

end ProtogaLattice.Protocols
