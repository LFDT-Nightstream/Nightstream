import ProtogaLattice.Spec.Parameters.Knowledge
import ProtogaLattice.Proofs.Folding.Range.Coeff
import ProtogaLattice.Spec.Folding.V1.Step
import tests.Meta.AxiomAudit

/-!
# Definition 7 and Corollary 1

Each `def … : Prop` states a claim about one step of Corollary 1: a folding range proof
(Definition 7) on each fresh input, then DR-001's fold, with Mathlib notions only, in the
conventions of the DR-001 targets of `tests/Paper/Claims.lean` and `tests/Paper/Extraction.lean`.
The exception is the norm model: the targets quantify over `NormModel` and `ChallengeSet`,
structures whose fields are the norm laws.
Each `theorem` proves its target from the library (`Proofs.Security.Oracle.RangeProof`, `Spec.Folding.V1.Step`).
`tests/V1/Nega64.lean` instantiates these claims at v1's ring `F_q[X]/(X^64 + 1)` with DR-003's
range proof (`NegaNCFoldingRangeProof`, `StepNC`).
Paper line numbers refer to `docs/ProtogaLattice-Lattice-based-Algebraic-Folding_2026-1317.md`;
DR-003 is `paper/decisions/DR-003-range-proof-embedding.md`, DR-022
`paper/decisions/DR-022-field-ring.md`.

Shared notation. `(f, f_RP)` is `Fin.append (fun i => rename Sum.inr (f i)) fRP`: the `n` rows of
the fresh constraints `f`, which read only `w`, then the `n_RP` rows of `f_RP`, which read
`(x_RP, w)`. A range proof is given by its verifier: the challenge paths `grid` it samples,
`accepts t P ρ` for a prover `P` on the path `ρ`, and its output `x_RP(t, P, ρ)`. `RPComplete` and
`RPSound` are Definition 7's two directions for v1's relations, written out. `StepCompleteFor` and
`StepSoundFor` are Corollary 1's two claims for one step with a given range proof, so that
`StepComplete`, `StepSound` (any range proof) and `StepNC` (DR-003's, at v1, in
`tests/V1/Nega64.lean`) state the same claims. A
break of binding is stated as data, as in `tests/Paper/Extraction.lean`: a vector computed from the
transcripts that is `0` or a nonzero kernel vector of `A` with an explicit norm bound.
-/

namespace ProtogaLattice.Tests.Corollary1

open MvPolynomial Finset ProtogaLattice.Math ProtogaLattice.Relations ProtogaLattice.RoK
  ProtogaLattice.Protocols ProtogaLattice.Params
open scoped Matrix

universe u v

/-! ## Definition 7 -/

/-- Definition 7, completeness (lines 334–338), for an honest prover `honest t w`: for
`(t; w) ∈ Ξ_{f,n,B}`, that is `A w = t`, `‖w‖ ≤ B` and `f(w) = 0`, and every path `ρ`, the
honest prover is accepted and `((t, x_RP); (w, 1)) ∈ Ξ^fold_{(f,f_RP),n+n_RP,B,1}`. -/
def RPComplete {R : Type u} [CommRing R] (N : NormModel R) {κ m n mRP nRP : ℕ}
    (A : Matrix (Fin κ) (Fin m) R) (f : Fin n → MvPolynomial (Fin m) R)
    (fRP : Fin nRP → MvPolynomial (Fin mRP ⊕ Fin m) R) (B : ℕ) {Path Prover : Type v}
    (accepts : (Fin κ → R) → Prover → Path → Prop)
    (xRP : (Fin κ → R) → Prover → Path → Fin mRP → R)
    (honest : (Fin κ → R) → (Fin m → R) → Prover) : Prop :=
  ∀ (cm : Fin κ → R) (w : Fin m → R), A *ᵥ w = cm → (∀ i, N.norm (w i) ≤ B) →
    (∀ i, eval w (f i) = 0) → ∀ ρ : Path,
      accepts cm (honest cm w) ρ ∧ N.opNorm 1 ≤ 1 ∧ A *ᵥ w = cm ∧
        (∀ i, N.norm (((1 : R) • w) i) ≤ B) ∧
        ∀ i, eval (Sum.elim (xRP cm (honest cm w) ρ) w)
          (Fin.append (fun i => rename Sum.inr (f i)) fRP i) = 0

/-- Definition 7, knowledge soundness (lines 339–342), deterministically on the grid: if a prover
`P` is accepted on every path `ρ` of the grid and one relaxed opening `(w̄, s)` lies in
`Ξ^fold_{(f,f_RP),n+n_RP,B_ext,ϱ}` for `(t, x_RP(ρ))` on every such path (`‖s‖_op ≤ ϱ`,
`A w̄ = t`, `‖s w̄‖ ≤ B_ext` and every row of `(f, f_RP)` vanishes), then `(t; w̄) ∈ Ξ_{f,n,B}`. -/
def RPSound {R : Type u} [CommRing R] (N : NormModel R) {κ m n mRP nRP : ℕ}
    (A : Matrix (Fin κ) (Fin m) R) (f : Fin n → MvPolynomial (Fin m) R)
    (fRP : Fin nRP → MvPolynomial (Fin mRP ⊕ Fin m) R) (B Bext ϱ : ℕ) {Path Prover : Type v}
    (grid : Set Path) (accepts : (Fin κ → R) → Prover → Path → Prop)
    (xRP : (Fin κ → R) → Prover → Path → Fin mRP → R) : Prop :=
  ∀ (cm : Fin κ → R) (P : Prover) (wbar : Fin m → R) (s : R),
    (∀ ρ ∈ grid, accepts cm P ρ ∧ N.opNorm s ≤ ϱ ∧ A *ᵥ wbar = cm ∧
      (∀ i, N.norm ((s • wbar) i) ≤ Bext) ∧
      ∀ i, eval (Sum.elim (xRP cm P ρ) wbar)
        (Fin.append (fun i => rename Sum.inr (f i)) fRP i) = 0) →
    A *ᵥ wbar = cm ∧ (∀ i, N.norm (wbar i) ≤ B) ∧ ∀ i, eval wbar (f i) = 0

theorem rangeVerifier_complete {R : Type u} [CommRing R] {N : NormModel R} {κ m n mRP nRP : ℕ}
    {A : Matrix (Fin κ) (Fin m) R} {f : Fin n → MvPolynomial (Fin m) R}
    {fRP : Fin nRP → MvPolynomial (Fin mRP ⊕ Fin m) R} {B : ℕ} {Path Prover : Type v}
    {accepts : (Fin κ → R) → Prover → Path → Prop}
    {xRP : (Fin κ → R) → Prover → Path → Fin mRP → R}
    {honest : (Fin κ → R) → (Fin m → R) → Prover} (grid : Set Path)
    (h : RPComplete N A f fRP B accepts xRP honest) :
    (⟨fRP, grid, accepts, xRP⟩ : RangeVerifier R κ m mRP nRP Path Prover).Complete honest N A f B :=
  fun cm w ⟨hA, hn, hf⟩ ρ => by
    obtain ⟨h1, h2, h3, h4, h5⟩ := h cm w hA (N.vecNorm_le_iff.mp hn) hf ρ
    exact ⟨h1, h2, h3, N.vecNorm_le_iff.mpr h4, h5⟩

theorem rangeVerifier_sound {R : Type u} [CommRing R] {N : NormModel R} {κ m n mRP nRP : ℕ}
    {A : Matrix (Fin κ) (Fin m) R} {f : Fin n → MvPolynomial (Fin m) R}
    {fRP : Fin nRP → MvPolynomial (Fin mRP ⊕ Fin m) R} {B Bext ϱ : ℕ} {Path Prover : Type v}
    {grid : Set Path} {accepts : (Fin κ → R) → Prover → Path → Prop}
    {xRP : (Fin κ → R) → Prover → Path → Fin mRP → R}
    (h : RPSound N A f fRP B Bext ϱ grid accepts xRP) :
    (⟨fRP, grid, accepts, xRP⟩ : RangeVerifier R κ m mRP nRP Path Prover).Sound N A f B Bext ϱ :=
  fun cm P wbar s hP => by
    obtain ⟨hA, hn, hf⟩ := h cm P wbar s fun ρ hρ => by
      obtain ⟨h1, h2, h3, h4, h5⟩ := hP ρ hρ
      exact ⟨h1, h2, h3, N.vecNorm_le_iff.mp h4, h5⟩
    exact ⟨hA, N.vecNorm_le_iff.mpr hn, hf⟩

/-! ## Corollary 1

The conventions of the DR-001 targets: `f^h` written out as `∑_{l ≤ d} u^{d − l} f_l(ω)`, the
point `(u, ω)` as `Option.elim' u ω`, the challenges `c_1, …, c_k` numbered `0, …, k − 1`, and
the inputs numbered `0, …, k`, the accumulator first. The fold runs on `(f, f_RP)`. Fresh input
`j` enters the fold as `(t_j, x_RP(t_j, P_j, ρ_j))`, where `P_j` is its range-proof prover and
`ρ_j` its path. -/

/-- Corollary 1's completeness claim (lines 366–374) for one step with the range proof
`(f_RP, accepts, x_RP, honest)`, given `deg f_i ≤ d`. The accumulator `((t_0, x_0, u, β, e); w_0)`
has `A w_0 = t_0`, `‖w_0‖ ≤ γ` and `∑_i pow_i(β) f_i^h(u, x_0, w_0) = e` for the rows of
`(f, f_RP)`. Each fresh input `(t_j; w_j)` is in `Ξ_{f,n,B}`.

Claim, at every range-proof path tuple `ρ`, every `δ, α` and every `c ∈ C^k`. The honest prover
runs the range proof's honest prover on each `w_j`, which outputs `x_j = x_RP(t_j, P_j, ρ_j)`,
and then DR-001's honest prover: `F(X) = ∑_i pow_i(β + X δ⃗) f_i^h(u, x_0, w_0)` and
`G(c) = ∑_i pow_i(β*) f_i^h(u + ∑_j c_j, ω_0 + ∑_j c_j ω_j) − F(α)` with `ω_0 = (x_0, w_0)` and
`ω_j = (x_j, w_j)`. Every range proof accepts, `G` passes the three checks, and the folded witness
`w* = w_0 + ∑_j c_j w_j` with slack `1` opens `t*`, has `‖w*‖ ≤ γ + kTB` and satisfies the output
equation. -/
def StepCompleteFor {R : Type u} [CommRing R] (N : NormModel R) (Ch : ChallengeSet N)
    {κ m n mRP nRP : ℕ} (t k d γ B : ℕ) (A : Matrix (Fin κ) (Fin m) R)
    (f : Fin n → MvPolynomial (Fin m) R) (fRP : Fin nRP → MvPolynomial (Fin mRP ⊕ Fin m) R)
    {Path Prover : Type v} (accepts : (Fin κ → R) → Prover → Path → Prop)
    (xRP : (Fin κ → R) → Prover → Path → Fin mRP → R)
    (honest : (Fin κ → R) → (Fin m → R) → Prover) : Prop :=
  (∀ i, (f i).totalDegree ≤ d) →
    let pw : (Fin t → R) → ℕ → R := fun β i => ∏ l : Fin t, if i.testBit l then β l else 1
    let fc : Fin (n + nRP) → MvPolynomial (Fin mRP ⊕ Fin m) R :=
      Fin.append (fun i => rename Sum.inr (f i)) fRP
    let fh : Fin (n + nRP) → MvPolynomial (Option (Fin mRP ⊕ Fin m)) R := fun i =>
      ∑ l ∈ range (d + 1), X none ^ (d - l) * rename some (homogeneousComponent l (fc i))
    ∀ (cms : Fin (k + 1) → Fin κ → R) (x0 : Fin mRP → R) (u : R) (β : Fin t → R) (e : R)
      (ws : Fin (k + 1) → Fin m → R),
      (∀ j, A *ᵥ ws j = cms j) → (∀ i, N.norm (ws 0 i) ≤ γ) →
      ∑ i : Fin (n + nRP), pw β i * eval (Option.elim' u (Sum.elim x0 (ws 0))) (fh i) = e →
      (∀ j : Fin k, (∀ i, N.norm (ws j.succ i) ≤ B) ∧ ∀ i, eval (ws j.succ) (f i) = 0) →
      ∀ (ρ : Fin k → Path) (δ α : R) (c : Fin k → R), (∀ j, c j ∈ Ch.C) →
        let xs : Fin k → Fin mRP → R := fun j =>
          xRP (cms j.succ) (honest (cms j.succ) (ws j.succ)) (ρ j)
        let F : Polynomial R := ∑ i : Fin (n + nRP),
          (∏ l : Fin t, if (i : ℕ).testBit l then
            Polynomial.C (β l) + Polynomial.X * Polynomial.C (δ ^ 2 ^ (l : ℕ)) else 1) *
          Polynomial.C (eval (Option.elim' u (Sum.elim x0 (ws 0))) (fh i))
        let βs : Fin t → R := fun l => β l + α * δ ^ 2 ^ (l : ℕ)
        let G : MvPolynomial (Fin k) R :=
          aeval (Option.elim' (C u + ∑ j : Fin k, X j) fun v =>
              C (Sum.elim x0 (ws 0) v) + ∑ j : Fin k, X j * C (Sum.elim (xs j) (ws j.succ) v))
            (∑ i : Fin (n + nRP), C (pw βs i) * fh i) - C (F.eval α)
        let w : Fin m → R := ws 0 + ∑ j, c j • ws j.succ
        let x : Fin mRP → R := x0 + ∑ j, c j • xs j
        (∀ j, accepts (cms j.succ) (honest (cms j.succ) (ws j.succ)) (ρ j)) ∧
          G.totalDegree ≤ d ∧ G.coeff 0 = 0 ∧ (∀ j, G.coeff (Finsupp.single j d) = 0) ∧
          A *ᵥ w = cms 0 + ∑ j, c j • cms j.succ ∧ (∀ i, N.norm (w i) ≤ γ + k * Ch.T * B) ∧
          ∑ i : Fin (n + nRP), pw βs i * eval (Option.elim' (u + ∑ j, c j) (Sum.elim x w)) (fh i) =
            e + ∑ i : Fin t, F.coeff ((i : ℕ) + 1) * α ^ ((i : ℕ) + 1) + eval c G

/-- Corollary 1, completeness (lines 366–374): `StepCompleteFor` holds for every norm
model, strong sampling set `C` with expansion factor `T`, key `A`, fresh constraints `f`, and
range proof that is complete in the sense of `RPComplete` with `deg f_RP,i ≤ d`. -/
def StepComplete : Prop :=
  ∀ (R : Type u) [CommRing R] (N : NormModel R) (Ch : ChallengeSet N)
    (κ m n mRP nRP t k d γ B : ℕ) (A : Matrix (Fin κ) (Fin m) R)
    (f : Fin n → MvPolynomial (Fin m) R) (fRP : Fin nRP → MvPolynomial (Fin mRP ⊕ Fin m) R)
    (Path Prover : Type v) (accepts : (Fin κ → R) → Prover → Path → Prop)
    (xRP : (Fin κ → R) → Prover → Path → Fin mRP → R)
    (honest : (Fin κ → R) → (Fin m → R) → Prover),
    RPComplete N A f fRP B accepts xRP honest → (∀ i, (fRP i).totalDegree ≤ d) →
      StepCompleteFor N Ch t k d γ B A f fRP accepts xRP honest

/-- The substitution `u ↦ u_0 + ∑_j c_j`, `v ↦ ω_0 v + ∑_j c_j ω_j v` is `affSubst` at
`a = (u_0, ω_0)` and `b_j = (1, ω_j)`. -/
theorem aeval_elim_eq_affSubst {R : Type u} [CommRing R] {σ : Type v} {k : ℕ} (u₀ : R)
    (ω₀ : σ → R) (ω : Fin k → σ → R) :
    aeval (R := R) (Option.elim' (C u₀ + ∑ j : Fin k, X j) fun v =>
        C (ω₀ v) + ∑ j : Fin k, X j * C (ω j v)) =
      affSubst (Option.elim' u₀ ω₀) fun j => Option.elim' 1 (ω j) := by
  rw [affSubst]
  congr 1
  funext o
  cases o <;> simp

theorem stepComplete : StepComplete.{u, v} := by
  intro R _ N Ch κ m n mRP nRP t k d γ B A f fRP Path Prover accepts xRP honest hRP hdegRP hdeg
    pw fc fh cms x0 u β e ws hA hn0 he hfresh ρ δ α c hc xs F βs G w x
  let V : RangeVerifier R κ m mRP nRP Path Prover := ⟨fRP, Set.univ, accepts, xRP⟩
  let inp : StepInput R κ mRP t k := ⟨⟨⟨cms 0, x0, β, e⟩, u⟩, fun j => cms j.succ⟩
  have hacc : HAccRel N A (withRP f V.fRP) d γ 1 inp.acc ⟨ws 0, 1⟩ :=
    ⟨N.opNorm_one_le, hA 0, by rw [one_smul]; exact N.vecNorm_le_iff.mpr hn0, he⟩
  have hfr : ∀ j, FreshRel N A f B (inp.fresh j) (ws j.succ) := fun j =>
    ⟨hA j.succ, N.vecNorm_le_iff.mpr (hfresh j).1, (hfresh j).2⟩
  obtain ⟨⟨hrp, hchk, -, -, hAy, hny, hey⟩, -⟩ :=
    step_complete Ch V (rangeVerifier_complete Set.univ hRP) hdeg hdegRP hacc hfr ρ δ α hc
  have hG : G = ((stepHonest f V honest d inp ws).fold ρ).G δ α := by
    show aeval _ _ - _ = _
    rw [aeval_elim_eq_affSubst]
    rfl
  dsimp only [stepHonest, stepHonestFor, hfoldHonest] at hny
  rw [one_smul] at hny
  rw [hG]
  exact ⟨hrp, hchk.1, hchk.2.1, hchk.2.2, hAy, N.vecNorm_le_iff.mp hny, hey⟩

/-- Corollary 1's special-soundness claim (lines 366–378) for one step with the range proof
`(f_RP, grid, accepts, x_RP)`. Hypotheses: `S ⊆ C` with `d < |S|` and `2^t − 1 < |S|`, `1 ≤ d`,
`n + n_RP ≤ 2^t` and `deg f_i ≤ d`. The step is accepted on the product grid: at every path tuple
`ρ` with every `ρ_j` in the grid and every `δ, α ∈ S` and `c ∈ S^k`, every range proof accepts,
`G(ρ, δ, α)` passes the three checks, and the output witness `w*(ρ, δ, α, c)` opens
`t* = t_0 + ∑_j c_j t_j`, has norm at most `γ`, and satisfies the output equation, in which fresh
input `j` carries `x_j = x_RP(t_j, P_j, ρ_j)`.

The extractor rewinds at `ρ_0`, `δ_0, α_0 ∈ S` and `c, c' ∈ S^k` with `c_j ≠ c'_j`, as in
`HFoldExtraction`: `z_j = c_j − c'_j`, `w̄_j = z_j⁻¹ (w*(c) − w*(c[j ↦ c'_j]))`,
`w̄_0 = w*(c) − ∑_j c_j w̄_j` and `s = ∏_j z_j`, all at `(ρ_0, δ_0, α_0)`. The collision at a
transcript `(ρ, δ, α, c'')` is `v = s (w*(ρ, δ, α, c'') − w̄_0 − ∑_j c''_j w̄_j)`.

Claim. At every transcript of the grid, `v` is `0` or a nonzero kernel vector of `A` of norm at
most `2(k + 1)(2T)^k γ`. If every `v` is `0`, then:
1. each fresh input has the tight witness `w̄_j` in `Ξ_{f,n,B}`: `A w̄_j = t_j`, `‖w̄_j‖ ≤ B` and
   `f(w̄_j) = 0`;
2. the accumulator has the witness `(w̄_0, 1)` in the homogenized relation for `(f, f_RP)` with
   bound `γ + kTB`: `A w̄_0 = t_0`, `‖w̄_0‖ ≤ γ + kTB` and
   `∑_i pow_i(β) f_i^h(u, x_0, w̄_0) = e`. -/
def StepSoundFor {R : Type u} [CommRing R] (N : NormModel R) (Ch : ChallengeSet N) (S : Finset R)
    {κ m n mRP nRP : ℕ} (t k d γ B : ℕ) (A : Matrix (Fin κ) (Fin m) R)
    (f : Fin n → MvPolynomial (Fin m) R) (fRP : Fin nRP → MvPolynomial (Fin mRP ⊕ Fin m) R)
    {Path Prover : Type v} (grid : Set Path) (accepts : (Fin κ → R) → Prover → Path → Prop)
    (xRP : (Fin κ → R) → Prover → Path → Fin mRP → R) : Prop :=
  S ⊆ Ch.C → 1 ≤ d → d < S.card → 2 ^ t - 1 < S.card → n + nRP ≤ 2 ^ t →
    (∀ i, (f i).totalDegree ≤ d) →
    let pw : (Fin t → R) → ℕ → R := fun β i => ∏ l : Fin t, if i.testBit l then β l else 1
    let fc : Fin (n + nRP) → MvPolynomial (Fin mRP ⊕ Fin m) R :=
      Fin.append (fun i => rename Sum.inr (f i)) fRP
    let fh : Fin (n + nRP) → MvPolynomial (Option (Fin mRP ⊕ Fin m)) R := fun i =>
      ∑ l ∈ range (d + 1), X none ^ (d - l) * rename some (homogeneousComponent l (fc i))
    ∀ (cms : Fin (k + 1) → Fin κ → R) (x0 : Fin mRP → R) (u : R) (β : Fin t → R) (e : R)
      (rp : Fin k → Prover) (F : (Fin k → Path) → R → Fin t → R)
      (G : (Fin k → Path) → R → R → MvPolynomial (Fin k) R)
      (w : (Fin k → Path) → R → R → (Fin k → R) → Fin m → R),
      (∀ ρ : Fin k → Path, (∀ j, ρ j ∈ grid) → ∀ δ ∈ S, ∀ α ∈ S, ∀ c : Fin k → R,
        (∀ j, c j ∈ S) →
        (∀ j, accepts (cms j.succ) (rp j) (ρ j)) ∧
          (G ρ δ α).totalDegree ≤ d ∧ (G ρ δ α).coeff 0 = 0 ∧
          (∀ j, (G ρ δ α).coeff (Finsupp.single j d) = 0) ∧
          A *ᵥ w ρ δ α c = cms 0 + ∑ j, c j • cms j.succ ∧ (∀ i, N.norm (w ρ δ α c i) ≤ γ) ∧
          ∑ i : Fin (n + nRP), pw (fun l => β l + α * δ ^ 2 ^ (l : ℕ)) i *
              eval (Option.elim' (u + ∑ j, c j)
                (Sum.elim (x0 + ∑ j, c j • xRP (cms j.succ) (rp j) (ρ j)) (w ρ δ α c))) (fh i) =
            e + ∑ i : Fin t, F ρ δ i * α ^ ((i : ℕ) + 1) + eval c (G ρ δ α)) →
      ∀ ρ₀ : Fin k → Path, (∀ j, ρ₀ j ∈ grid) → ∀ δ₀ ∈ S, ∀ α₀ ∈ S, ∀ c c' : Fin k → R,
        (∀ j, c j ∈ S) → (∀ j, c' j ∈ S) → (∀ j, c j ≠ c' j) →
        let z : Fin k → R := fun j => c j - c' j
        let wbar : Fin k → Fin m → R := fun j =>
          Ring.inverse (z j) • (w ρ₀ δ₀ α₀ c - w ρ₀ δ₀ α₀ (Function.update c j (c' j)))
        let wbar0 : Fin m → R := w ρ₀ δ₀ α₀ c - ∑ j, c j • wbar j
        let s : R := ∏ j, z j
        let v : (Fin k → Path) → R → R → (Fin k → R) → Fin m → R := fun ρ δ α c'' =>
          s • (w ρ δ α c'' - (wbar0 + ∑ j, c'' j • wbar j))
        (∀ ρ : Fin k → Path, (∀ j, ρ j ∈ grid) → ∀ δ ∈ S, ∀ α ∈ S, ∀ c'' : Fin k → R,
          (∀ j, c'' j ∈ S) →
          v ρ δ α c'' = 0 ∨ (v ρ δ α c'' ≠ 0 ∧ A *ᵥ v ρ δ α c'' = 0 ∧
            ∀ i, N.norm (v ρ δ α c'' i) ≤ 2 * (k + 1) * (2 * Ch.T) ^ k * γ)) ∧
          ((∀ ρ : Fin k → Path, (∀ j, ρ j ∈ grid) → ∀ δ ∈ S, ∀ α ∈ S, ∀ c'' : Fin k → R,
              (∀ j, c'' j ∈ S) → v ρ δ α c'' = 0) →
            (∀ j, A *ᵥ wbar j = cms j.succ ∧ (∀ i, N.norm (wbar j i) ≤ B) ∧
              ∀ i, eval (wbar j) (f i) = 0) ∧
            A *ᵥ wbar0 = cms 0 ∧ (∀ i, N.norm (wbar0 i) ≤ γ + k * Ch.T * B) ∧
            ∑ i : Fin (n + nRP), pw β i * eval (Option.elim' u (Sum.elim x0 wbar0)) (fh i) = e)

/-- Corollary 1, special soundness without probability (lines 366–378): `StepSoundFor`
holds for every norm model, strong sampling set `C` with expansion factor `T`, key `A`, fresh
constraints `f`, and range proof that is sound in the sense of `RPSound` from
`Ξ^fold_{B_ext,ϱ}` with `deg f_RP,i ≤ d`, `2γ ≤ B_ext` and `2T ≤ ϱ`. -/
def StepSound : Prop :=
  ∀ (R : Type u) [CommRing R] (N : NormModel R) (Ch : ChallengeSet N) (S : Finset R)
    (κ m n mRP nRP t k d γ B Bext ϱ : ℕ) (A : Matrix (Fin κ) (Fin m) R)
    (f : Fin n → MvPolynomial (Fin m) R) (fRP : Fin nRP → MvPolynomial (Fin mRP ⊕ Fin m) R)
    (Path Prover : Type v) (grid : Set Path) (accepts : (Fin κ → R) → Prover → Path → Prop)
    (xRP : (Fin κ → R) → Prover → Path → Fin mRP → R),
    RPSound N A f fRP B Bext ϱ grid accepts xRP → (∀ i, (fRP i).totalDegree ≤ d) →
      2 * γ ≤ Bext → 2 * Ch.T ≤ ϱ → StepSoundFor N Ch S t k d γ B A f fRP grid accepts xRP

theorem stepSound : StepSound.{u, v} := by
  intro R _ N Ch S κ m n mRP nRP t k d γ B Bext ϱ A f fRP Path Prover grid accepts xRP hRP
    hdegRP hBext hϱ hSC hd hcard hcardt hn hdeg pw fc fh cms x0 u β e rp F G w hacc ρ₀ hρ₀ δ₀
    hδ₀ α₀ hα₀ c c' hc hc' hne z wbar wbar0 s v
  let V : RangeVerifier R κ m mRP nRP Path Prover := ⟨fRP, grid, accepts, xRP⟩
  let inp : StepInput R κ mRP t k := ⟨⟨⟨cms 0, x0, β, e⟩, u⟩, fun j => cms j.succ⟩
  let P : StepProver R m t k Path Prover :=
    ⟨rp, fun ρ => ⟨F ρ, G ρ, fun δ α c => ⟨w ρ δ α c, 1⟩⟩⟩
  have hacc' : ∀ ρ : Fin k → Path, (∀ j, ρ j ∈ V.grid) → ∀ δ ∈ S, ∀ α ∈ S, ∀ c : Fin k → R,
      (∀ j, c j ∈ S) → StepAccepts N A f V d γ inp P ρ δ α c := fun ρ hρ δ hδ α hα c hc => by
    obtain ⟨h0, hG1, hG2, hG3, hA, hnorm, he⟩ := hacc ρ hρ δ hδ α hα c hc
    exact ⟨h0, ⟨hG1, hG2, hG3⟩, rfl, N.opNorm_one_le, hA,
      by rw [one_smul]; exact N.vecNorm_le_iff.mpr hnorm, he⟩
  obtain ⟨hcoll, hvalid⟩ := step_sound Ch V (rangeVerifier_sound hRP) hSC hd hcard hcardt hn hdeg
    hdegRP hBext hϱ hacc' hρ₀ hδ₀ hα₀ hc hc' hne
  refine ⟨fun ρ hρ δ hδ α hα c'' hc'' => ?_, fun hzero => ?_⟩
  · rcases hcoll ρ hρ δ hδ α hα c'' hc'' with h | ⟨h1, h2, h3⟩
    · exact Or.inl h
    · exact Or.inr ⟨h1, h2, N.vecNorm_le_iff.mp h3⟩
  · obtain ⟨hfr, -, hA0, hn0, he0⟩ := hvalid hzero
    rw [one_smul] at hn0
    refine ⟨fun j => ?_, hA0, N.vecNorm_le_iff.mp hn0, he0⟩
    obtain ⟨hAj, hnj, hfj⟩ := hfr j
    exact ⟨hAj, N.vecNorm_le_iff.mp hnj, hfj⟩

/-! ## Range-proof paths

DR-003's range proof samples a path `(α, γ, r')` with `α, r' ∈ E^ℓ`. `NCPathT` and `ncGridT` are the
paths and the grid that the targets over v1's ring (`tests/V1/Nega64.lean`) and the chain targets
reuse. -/

/-- A path `(α, γ, r')` of DR-003's range proof. -/
abbrev NCPathT (E : Type v) (ℓ : ℕ) : Type v :=
  (Fin ℓ → E) × E × (Fin ℓ → E)

/-- The challenge paths `S^{ℓ} × S × S^{ℓ}`. -/
def ncGridT {E : Type v} (ℓ : ℕ) (S : Finset E) : Set (NCPathT E ℓ) :=
  {ρ | (∀ j, ρ.1 j ∈ S) ∧ ρ.2.1 ∈ S ∧ ∀ j, ρ.2.2 j ∈ S}

/-! ## Axiom audit: targets and every exported library theorem -/

#audit_axioms ProtogaLattice.Tests.Corollary1.rangeVerifier_complete
#audit_axioms ProtogaLattice.Tests.Corollary1.rangeVerifier_sound
#audit_axioms ProtogaLattice.Tests.Corollary1.aeval_elim_eq_affSubst
#audit_axioms ProtogaLattice.Tests.Corollary1.stepComplete
#audit_axioms ProtogaLattice.Tests.Corollary1.stepSound
-- Proofs.Security.Oracle.RangeProof
#audit_axioms ProtogaLattice.RoK.eval_withRP_eq_zero_iff
#audit_axioms ProtogaLattice.RoK.totalDegree_withRP_le
-- Spec.Folding.V1.Step
#audit_axioms ProtogaLattice.Protocols.step_complete
#audit_axioms ProtogaLattice.Protocols.update_mem_set
#audit_axioms ProtogaLattice.Protocols.vecNorm_sub_sum_smul_le
#audit_axioms ProtogaLattice.Protocols.step_sound
-- Proofs.Folding.Range.Coeff
#audit_axioms ProtogaLattice.Protocols.ncX_rIdx
#audit_axioms ProtogaLattice.Protocols.ncX_yIdx
#audit_axioms ProtogaLattice.Protocols.repr_prod
#audit_axioms ProtogaLattice.Protocols.eval_eqCoordAt
#audit_axioms ProtogaLattice.Protocols.eval_eqCoordPoly
#audit_axioms ProtogaLattice.Protocols.totalDegree_eqCoordAt_le
#audit_axioms ProtogaLattice.Protocols.eval_ncFRP
#audit_axioms ProtogaLattice.Protocols.totalDegree_ncFRP_le
#audit_axioms ProtogaLattice.Protocols.eval_zero_ncFRP
#audit_axioms ProtogaLattice.Protocols.CoeffRep.rep_algebraMap_mul
#audit_axioms ProtogaLattice.Protocols.coeff_liftECoeff
#audit_axioms ProtogaLattice.Protocols.liftECoeff_eq_ringEval
#audit_axioms ProtogaLattice.Protocols.liftECoeff_eq_ringEval_iff
#audit_axioms ProtogaLattice.Protocols.ncCoeff_complete
#audit_axioms ProtogaLattice.Protocols.ncCoeff_sound

end ProtogaLattice.Tests.Corollary1
