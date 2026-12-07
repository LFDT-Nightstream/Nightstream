import ProtogaLattice.Proofs.Folding.PGLFold.Extract
import tests.Meta.AxiomAudit
import tests.Paper.Claims

/-!
# Extraction: rewinding, MSIS binding and explicit bounds

Each `def … : Prop` states an extraction result for DR-001's fold, for PGL-Boot or for the
commitment half of PGL-Fold, or a comparison with the paper's bounds, with Mathlib notions only,
in the conventions of `tests/Paper/Claims.lean` (whose `Yv` and `lagrange_eq` this file reuses). The
exception is the norm model: the targets quantify over `NormModel` and `ChallengeSet`, structures
whose fields are the norm laws. Each `theorem` proves its target from the library
(`Proofs.Folding.SlackFold.Extract`, `Proofs.Folding.Boot.Extract`, `Proofs.Folding.PGLFold.Extract`). Paper line numbers
refer to `docs/ProtogaLattice-Lattice-based-Algebraic-Folding_2026-1317.md`.

Shape of the extraction targets. The verifier accepts at every challenge of a grid built from a
subset `S` of the challenge set `C`. The extractor rewinds at chosen challenges and defines the
openings and slacks explicitly from the transcripts, with `Ring.inverse` the inverse of a unit. A
break of binding is stated as data: at every transcript of the grid, a vector `v` computed from
the transcripts is `0` or a nonzero kernel vector of `A` with an explicit norm bound, a solution of
`MSIS_β` (Definition 3). If every such `v` is `0`, the extracted witnesses lie in the relaxed
relations. The targets never state `∃ v, v ≠ 0 ∧ A v = 0 ∧ ‖v‖ ≤ β`: for a compressing `A` such
vectors exist by pigeonhole.
-/

namespace ProtogaLattice.Tests.Extraction

open MvPolynomial Finset ProtogaLattice.Math ProtogaLattice.Algebra ProtogaLattice.Relations
  ProtogaLattice.Protocols ProtogaLattice.Tests.Notation
open scoped Matrix

universe u

/-! ## DR-001: PGL-Fold with a homogenizing slack

The conventions of the DR-001 targets in `tests/Paper/Claims.lean`: `f^h` written out as
`∑_{l ≤ d} u^{d − l} f_l(ω)`, the point `(u, ω)` as `Option.elim' u ω`, the challenges
`c_1, …, c_k` numbered `0, …, k − 1`, and the prover's messages `F(δ)`, `G(δ, α)` and output
witness `w*(δ, α, c)` with slack `1`, each a function of the challenges sent before it. -/

/-- DR-001 knowledge soundness without probability (items 6 and 7; D.4's extractor without
telescoping). Setting: a norm model, a strong sampling set `C` with expansion factor `T`, a
subset `S ⊆ C` with `d < |S|` and `2^t − 1 < |S|`, `1 ≤ d`, `n ≤ 2^t`, a key `A`, and
constraints `f_i` of total degree at most `d`. The verifier accepts at every `δ, α ∈ S` and
`c ∈ S^k`: `G(δ, α)` passes the three checks, and the output witness `w*(δ, α, c)` opens
`t* = t_0 + ∑_j c_j t_j`, has norm at most `γ`, and satisfies the output equation
`∑_i pow_i(β*) f_i^h(u*, x*, w*) = e*`.

The extractor rewinds at `δ_0, α_0 ∈ S` and `c, c' ∈ S^k` with `c_j ≠ c'_j`, with `c[j ↦ c'_j]`
the tuple that differs from `c` in coordinate `j`:
`z_j = c_j − c'_j`, `w̄_j = z_j⁻¹ (w*(c) − w*(c[j ↦ c'_j]))`, `w̄_0 = w*(c) − ∑_j c_j w̄_j` and
`s = ∏_j z_j`, all at `(δ_0, α_0)`. The collision at a transcript `(δ, α, c'')` is
`v = s (w*(δ, α, c'') − w̄_0 − ∑_j c''_j w̄_j)`.

Claim. Every `z_j` and `s` is a unit. At every transcript of the grid, `v` is `0` or a nonzero
kernel vector of `A` of norm at most `2(k + 1)(2T)^k γ`. If every `v` is `0`, then:
1. each fresh input has the relaxed witness `(w̄_j, z_j)` in `Ξ^fold_{2γ, 2T}`:
   `‖z_j‖_op ≤ 2T`, `A w̄_j = t_j`, `‖z_j w̄_j‖ ≤ 2γ` and `f(x_j, w̄_j) = 0` for every row;
2. the accumulator has the relaxed witness `(w̄_0, s)` in the homogenized relation with bound
   `(k + 1)(2T)^k γ` and `ϱ = (2T)^k`: `‖s‖_op ≤ (2T)^k`, `A w̄_0 = t_0`,
   `‖s w̄_0‖ ≤ (k + 1)(2T)^k γ` and `∑_i pow_i(β) f_i^h(u, x_0, w̄_0) = e`. -/
def HFoldExtraction : Prop :=
  ∀ (R : Type u) [CommRing R] (N : NormModel R) (Ch : ChallengeSet N) (S : Finset R)
    (κ m mRP n t k d γ : ℕ) (A : Matrix (Fin κ) (Fin m) R)
    (f : Fin n → MvPolynomial (Fin mRP ⊕ Fin m) R),
    S ⊆ Ch.C → 1 ≤ d → d < S.card → 2 ^ t - 1 < S.card → n ≤ 2 ^ t →
    (∀ i, (f i).totalDegree ≤ d) →
    let pw : (Fin t → R) → ℕ → R := fun β i => ∏ l : Fin t, if i.testBit l then β l else 1
    let fh : Fin n → MvPolynomial (Option (Fin mRP ⊕ Fin m)) R := fun i =>
      ∑ l ∈ range (d + 1), X none ^ (d - l) * rename some (homogeneousComponent l (f i))
    ∀ (cms : Fin (k + 1) → Fin κ → R) (xs : Fin (k + 1) → Fin mRP → R) (u : R) (β : Fin t → R)
      (e : R) (F : R → Fin t → R) (G : R → R → MvPolynomial (Fin k) R)
      (w : R → R → (Fin k → R) → Fin m → R),
      (∀ δ ∈ S, ∀ α ∈ S, ∀ c : Fin k → R, (∀ j, c j ∈ S) →
        (G δ α).totalDegree ≤ d ∧ (G δ α).coeff 0 = 0 ∧
          (∀ j, (G δ α).coeff (Finsupp.single j d) = 0) ∧
          A *ᵥ w δ α c = cms 0 + ∑ j, c j • cms j.succ ∧ (∀ i, N.norm (w δ α c i) ≤ γ) ∧
          ∑ i : Fin n, pw (fun l => β l + α * δ ^ 2 ^ (l : ℕ)) i *
              eval (Option.elim' (u + ∑ j, c j) (Sum.elim (xs 0 + ∑ j, c j • xs j.succ)
                (w δ α c))) (fh i) =
            e + ∑ i : Fin t, F δ i * α ^ ((i : ℕ) + 1) + eval c (G δ α)) →
      ∀ δ₀ ∈ S, ∀ α₀ ∈ S, ∀ c c' : Fin k → R, (∀ j, c j ∈ S) → (∀ j, c' j ∈ S) →
        (∀ j, c j ≠ c' j) →
        let z : Fin k → R := fun j => c j - c' j
        let wbar : Fin k → Fin m → R := fun j =>
          Ring.inverse (z j) • (w δ₀ α₀ c - w δ₀ α₀ (Function.update c j (c' j)))
        let wbar0 : Fin m → R := w δ₀ α₀ c - ∑ j, c j • wbar j
        let s : R := ∏ j, z j
        let v : R → R → (Fin k → R) → Fin m → R := fun δ α c'' =>
          s • (w δ α c'' - (wbar0 + ∑ j, c'' j • wbar j))
        (∀ j, IsUnit (z j)) ∧ IsUnit s ∧
          (∀ δ ∈ S, ∀ α ∈ S, ∀ c'' : Fin k → R, (∀ j, c'' j ∈ S) →
            v δ α c'' = 0 ∨ (v δ α c'' ≠ 0 ∧ A *ᵥ v δ α c'' = 0 ∧
              ∀ i, N.norm (v δ α c'' i) ≤ 2 * (k + 1) * (2 * Ch.T) ^ k * γ)) ∧
          ((∀ δ ∈ S, ∀ α ∈ S, ∀ c'' : Fin k → R, (∀ j, c'' j ∈ S) → v δ α c'' = 0) →
            (∀ j, N.opNorm (z j) ≤ 2 * Ch.T ∧ A *ᵥ wbar j = cms j.succ ∧
              (∀ i, N.norm ((z j • wbar j) i) ≤ 2 * γ) ∧
              ∀ i, eval (Sum.elim (xs j.succ) (wbar j)) (f i) = 0) ∧
            N.opNorm s ≤ (2 * Ch.T) ^ k ∧ A *ᵥ wbar0 = cms 0 ∧
            (∀ i, N.norm ((s • wbar0) i) ≤ (k + 1) * (2 * Ch.T) ^ k * γ) ∧
            ∑ i : Fin n, pw β i * eval (Option.elim' u (Sum.elim (xs 0) wbar0)) (fh i) = e)

theorem hfoldExtraction : HFoldExtraction.{u} := by
  intro R _ N Ch S κ m mRP n t k d γ A f hSC hd hcard hcardt hn hdeg pw fh cms xs u β e F G w hacc
    δ₀ hδ₀ α₀ hα₀ c c' hc hc' hne z wbar wbar0 s v
  let inp : HFoldInput R κ mRP t k := ⟨⟨⟨cms 0, xs 0, β, e⟩, u⟩, fun j => ⟨cms j.succ, xs j.succ⟩⟩
  let P : HFoldProver R m t k := ⟨F, G, fun δ α c => ⟨w δ α c, 1⟩⟩
  have hacc' : ∀ δ ∈ S, ∀ α ∈ S, ∀ c : Fin k → R, (∀ j, c j ∈ S) →
      HFoldAccepts N A f d γ inp P δ α c := fun δ hδ α hα c hc => by
    obtain ⟨hG1, hG2, hG3, hA, hnorm, he⟩ := hacc δ hδ α hα c hc
    exact ⟨⟨hG1, hG2, hG3⟩, rfl, N.opNorm_one_le, hA,
      by rw [one_smul]; exact N.vecNorm_le_iff.mpr hnorm, he⟩
  obtain ⟨hz, hs, hcoll, hvalid⟩ :=
    hfold_extract Ch hSC hd hcard hcardt hn hdeg hacc' hδ₀ hα₀ hc hc' hne
  refine ⟨hz, hs, fun δ hδ α hα c'' hc'' => ?_, fun hzero => ?_⟩
  · rcases hcoll δ hδ α hα c'' hc'' with h | ⟨h1, h2, h3⟩
    · exact Or.inl h
    · exact Or.inr ⟨h1, h2, N.vecNorm_le_iff.mp h3⟩
  · obtain ⟨hfr, hop, hA0, hn0, he0⟩ := hvalid hzero
    refine ⟨fun j => ?_, hop, hA0, N.vecNorm_le_iff.mp hn0, he0⟩
    obtain ⟨hopj, hAj, hnj, hfj⟩ := hfr j
    exact ⟨hopj, hAj, N.vecNorm_le_iff.mp hnj, hfj⟩

/-! ## PGL-Boot (Figure 3, Theorem 3)

The conventions of the Boot targets in `tests/Paper/Claims.lean`: `k' = k + 1` digits `0, …, k`,
challenges `y_1, …, y_k` numbered `0, …, k − 1`, the point `(1, y_1, …, y_k)`, `L j` is
`L_j = Y_j − Y_{j−1}` (`L_0 = Y_0`), `D_j = ∑_{i ≤ j} b^i` and
`Q K y = ∑_{r ≤ s} K_rs(y) Z_rs(y)`. The message `(t_j, e_j)_j, (K_rs)_{r ≤ s}` is sent before
the challenges, and the output witness `w*(y)` has slack `1`. -/

/-- PGL-Boot knowledge soundness without probability (Theorem 3; D.5 "Soundness", lines
1395–1437, running D.4's steps 2–7, lines 1255–1266). Setting: a norm model, a strong sampling
set `C` with expansion factor `T`, a subset `S ⊆ C` with `d < |S|`, `2 ≤ d`, a key `A`,
constraints `f_i` of total degree at most `d`, a base `b ∈ ℕ` and public digits
`∑_j b^j x_j = x`. The message passes the three checks, and at every `y ∈ S^k`, with
`c_j = L_j(1, y)`, the output witness `w*(y)` opens `∑_j c_j t_j`, has norm at most `γ` and
satisfies `∑_i pow_i(β) f_i(∑_j c_j x_j, w*(y)) = Q K (1, y) + ∑_j c_j e_j`.

The extractor rewinds at `y, y' ∈ S^k` with `y_i ≠ y'_i`, following D.4: `z_i = y_i − y'_i`,
`Δ_i = z_i⁻¹ (w*(y) − w*(y[i ↦ y'_i]))` (D.4's `Δ_{i+1}`, which opens `t_{i+1} − t_{i+2}`), the
digit openings `w̄_{j+1} = ∑_{i ≥ j} Δ_i` and `w̄_0 = w*(y) − ∑_{j ≥ 1} L_j(1, y) w̄_j`, the slack
`s = ∏_i z_i` (D.4's `s_0 = s_1`) and the input witness `w̄ = ∑_j b^j w̄_j`. The collision at
`y''` is `v = s (w*(y'') − ∑_j L_j(1, y'') w̄_j)`.

Claim. `s` is a unit and `A w̄_j = t_j` for every digit. At every `y'' ∈ S^k`, `v` is `0` or a
nonzero kernel vector of `A` of norm at most `2k'(2T)^{k'−1} γ`. If every `v` is `0`, then
`(w̄, s)` lies in `Ξ^acc_{γ_ext, (2T)^{k'−1}}`: `‖s‖_op ≤ (2T)^k`, `A w̄ = t`,
`‖s w̄‖ ≤ γ_ext = (2T)^k γ + (kT + ∑_{l=1}^{k} D_l)(2T)^{k−1}(2γ)`, and
`∑_i pow_i(β) f_i(x, w̄) = e`. Theorem 3 states the slack `(2T)^{k'}` and
`γ_ext = (k' − 1) γ (2T)^{k'} (2γ')`; see `BootExtractionVsTheorem3`. -/
def BootExtraction : Prop :=
  ∀ (R : Type u) [CommRing R] (N : NormModel R) (Ch : ChallengeSet N) (S : Finset R)
    (κ m mRP n t k d γ b : ℕ) (A : Matrix (Fin κ) (Fin m) R)
    (f : Fin n → MvPolynomial (Fin mRP ⊕ Fin m) R),
    S ⊆ Ch.C → 2 ≤ d → d < S.card → (∀ i, (f i).totalDegree ≤ d) →
    let pw : (Fin t → R) → ℕ → R := fun β i => ∏ l : Fin t, if i.testBit l then β l else 1
    let L : ℕ → MvPolynomial (Fin (k + 1)) R :=
      fun j => if j = 0 then Yv R (k + 1) 0 else Yv R (k + 1) j - Yv R (k + 1) (j - 1)
    let D : Fin (k + 1) → R := fun j => ∑ i ∈ range (j + 1), (b : R) ^ i
    let Q : (Fin (k + 1) → Fin (k + 1) → MvPolynomial (Fin (k + 1)) R) → (Fin (k + 1) → R) → R :=
      fun K y => ∑ r, ∑ s, if r ≤ s then eval y (K r s) * (y r * (y s - 1)) else 0
    ∀ (cm : Fin κ → R) (x : Fin mRP → R) (β : Fin t → R) (e : R)
      (xs : Fin (k + 1) → Fin mRP → R) (cms : Fin (k + 1) → Fin κ → R) (es : Fin (k + 1) → R)
      (K : Fin (k + 1) → Fin (k + 1) → MvPolynomial (Fin (k + 1)) R)
      (w : (Fin k → R) → Fin m → R),
      ∑ j : Fin (k + 1), (b : R) ^ (j : ℕ) • xs j = x →
      (∀ r s, r ≤ s → (K r s).totalDegree ≤ d - 2) →
      ∑ j : Fin (k + 1), (b : R) ^ (j : ℕ) • cms j = cm →
      ∑ j : Fin (k + 1), (b : R) ^ (j : ℕ) * es j = e - Q K D →
      (∀ y : Fin k → R, (∀ j, y j ∈ S) →
        A *ᵥ w y = ∑ j : Fin (k + 1), eval (Fin.cons 1 y) (L j) • cms j ∧
          (∀ i, N.norm (w y i) ≤ γ) ∧
          ∑ i : Fin n, pw β i *
              eval (Sum.elim (∑ j : Fin (k + 1), eval (Fin.cons 1 y) (L j) • xs j) (w y)) (f i) =
            Q K (Fin.cons 1 y) + ∑ j : Fin (k + 1), eval (Fin.cons 1 y) (L j) * es j) →
      ∀ y y' : Fin k → R, (∀ j, y j ∈ S) → (∀ j, y' j ∈ S) → (∀ j, y j ≠ y' j) →
        let z : Fin k → R := fun i => y i - y' i
        let Δ : Fin k → Fin m → R := fun i =>
          Ring.inverse (z i) • (w y - w (Function.update y i (y' i)))
        let wbar : Fin (k + 1) → Fin m → R :=
          Fin.cons (w y - ∑ j : Fin k, eval (Fin.cons 1 y) (L ((j : ℕ) + 1)) •
              ∑ i ∈ univ.filter (j ≤ ·), Δ i)
            fun j => ∑ i ∈ univ.filter (j ≤ ·), Δ i
        let s : R := ∏ i, z i
        let wext : Fin m → R := ∑ j : Fin (k + 1), (b : R) ^ (j : ℕ) • wbar j
        let v : (Fin k → R) → Fin m → R := fun y'' =>
          s • (w y'' - ∑ j : Fin (k + 1), eval (Fin.cons 1 y'') (L j) • wbar j)
        IsUnit s ∧ (∀ j, A *ᵥ wbar j = cms j) ∧
          (∀ y'' : Fin k → R, (∀ j, y'' j ∈ S) →
            v y'' = 0 ∨ (v y'' ≠ 0 ∧ A *ᵥ v y'' = 0 ∧
              ∀ i, N.norm (v y'' i) ≤ 2 * (k + 1) * (2 * Ch.T) ^ k * γ)) ∧
          ((∀ y'' : Fin k → R, (∀ j, y'' j ∈ S) → v y'' = 0) →
            N.opNorm s ≤ (2 * Ch.T) ^ k ∧ A *ᵥ wext = cm ∧
            (∀ i, N.norm ((s • wext) i) ≤ (2 * Ch.T) ^ k * γ +
              (k * Ch.T + ∑ l : Fin k, ∑ j ∈ range (l + 2), b ^ j) * (2 * Ch.T) ^ (k - 1) *
                (2 * γ)) ∧
            ∑ i : Fin n, pw β i * eval (Sum.elim x wext) (f i) = e)

theorem bootExtraction : BootExtraction.{u} := by
  intro R _ N Ch S κ m mRP n t k d γ b A f hSC hd hcard hdeg pw L D Q cm x β e xs cms es K w hxs
    hK hcm hDc hacc y y' hy hy' hne z Δ wbar s wext v
  have hL : ∀ j : Fin (k + 1), L j = lagrange R (k + 1) j.castSucc := fun j => by
    rw [lagrange_eq, Fin.val_castSucc]
  have hQ : ∀ K y, Q K y = eval y (quotPart K) := fun K y => (eval_quotPart y K).symm
  have hcj : ∀ (y : Fin k → R) (j : Fin (k + 1)),
      eval (Fin.cons 1 y) (L j) = eval (fig2Point y) (lagrange R (k + 1) j.castSucc) :=
    fun y j => by rw [hL]; rfl
  have hcomb : ∀ (y : Fin k → R) (M : ℕ) (u : Fin (k + 1) → Fin M → R),
      ∑ j : Fin (k + 1), eval (Fin.cons 1 y) (L j) • u j = fig2Comb (fig2Point y) u :=
    fun y M u => by
    rw [fig2Comb_eq_sum]
    exact sum_congr rfl fun j _ => by rw [hcj]
  let inp : AccInst R κ mRP t := ⟨cm, x, β, e⟩
  let msg : BootMsg R κ k := ⟨cms, es, K⟩
  have hacc' : ∀ y : Fin k → R, (∀ j, y j ∈ S) →
      BootAccepts N A f d γ (b : R) inp xs msg y (w y) := fun y hy => by
    obtain ⟨hA, hn, he⟩ := hacc y hy
    refine ⟨⟨hK, hcm, by rw [← hQ]; exact hDc⟩, N.opNorm_one_le, ?_,
      by rw [one_smul]; exact N.vecNorm_le_iff.mpr hn, ?_⟩
    · show A *ᵥ w y = fig2Comb (fig2Point y) cms
      rw [← hcomb]
      exact hA
    · show ∑ i : Fin n, pow β i * eval (Sum.elim (fig2Comb (fig2Point y) xs) (w y)) (f i) =
        eval (fig2Point y) (quotPart K) +
          ∑ j : Fin (k + 1), eval (fig2Point y) (lagrange R (k + 1) j.castSucc) * es j
      rw [← hcomb, ← hQ]
      simp only [hcj] at he ⊢
      exact he
  obtain ⟨hs, hopen, hcoll, hvalid⟩ := boot_extract Ch hSC hd hcard hdeg hxs hacc' hy hy' hne
  have hwbar : wbar = bootExtract w y y' :=
    cons_sum_filter_eq_bootExtract w y y' _ fun j => hcj y j.succ
  have hv : ∀ y'', v y'' = bootCollision w y y' y'' := fun y'' => by
    show s • (w y'' - ∑ j : Fin (k + 1), eval (Fin.cons 1 y'') (L j) • wbar j) = _
    rw [hcomb, hwbar]
    rfl
  refine ⟨hs, fun j => by rw [hwbar]; exact hopen j, fun y'' hy'' => ?_, fun hzero => ?_⟩
  · rw [hv]
    rcases hcoll y'' hy'' with h | ⟨h1, h2, h3⟩
    · exact Or.inl h
    · exact Or.inr ⟨h1, h2, N.vecNorm_le_iff.mp h3⟩
  · obtain ⟨hop, hA, hn, he⟩ := hvalid fun y'' hy'' => (hv y'').symm.trans (hzero y'' hy'')
    have hwext : wext = ∑ j : Fin (k + 1), (b : R) ^ (j : ℕ) • bootExtract w y y' j := by
      show ∑ j : Fin (k + 1), (b : R) ^ (j : ℕ) • wbar j = _
      rw [hwbar]
    rw [hwext]
    exact ⟨hop, hA, N.vecNorm_le_iff.mp hn, he⟩

/-- Theorem 3 (lines 719–725) against `BootExtraction`, with `k' = k + 1`. Theorem 3 states the
slack `(2T)^{k'}`, `γ_ext = (k' − 1) γ (2T)^{k'} (2γ')` and the assumption
`MSIS_{2(k'−1)(2T)^{2k'} γ (2γ')}`, where `γ'` is PGL-Boot's input bound and `γ` its output
bound. `BootExtraction` gives the slack `(2T)^k`,
`γ_ext = (2T)^k γ + (kT + ∑_{l=1}^{k} D_l)(2T)^{k−1}(2γ)` with `D_l = ∑_{j ≤ l} b^j`, and needs
`MSIS_{2k'(2T)^k γ}`. Claim: when `T, γ' ≥ 1`, `k' ≥ 2` and `∑_{j < k'} b^j ≤ 2T²γ'`, each of
Theorem 3's three values is at least the corresponding value of `BootExtraction`. So Theorem 3's
statement holds with these bounds in that range. -/
def BootExtractionVsTheorem3 : Prop :=
  ∀ k T γ γ' b : ℕ, 1 ≤ k → 1 ≤ T → 1 ≤ γ' → ∑ j ∈ range (k + 1), b ^ j ≤ 2 * T ^ 2 * γ' →
    (2 * T) ^ k ≤ (2 * T) ^ (k + 1) ∧
      (2 * T) ^ k * γ + (k * T + ∑ l : Fin k, ∑ j ∈ range (l + 2), b ^ j) * (2 * T) ^ (k - 1) *
          (2 * γ) ≤ k * γ * (2 * T) ^ (k + 1) * (2 * γ') ∧
      2 * (k + 1) * (2 * T) ^ k * γ ≤ 2 * k * (2 * T) ^ (2 * (k + 1)) * γ * (2 * γ')

theorem bootExtractionVsTheorem3 : BootExtractionVsTheorem3 :=
  fun _ _ _ _ _ hk hT hγ' hb => bootExtract_le_theorem3 hk hT hγ' hb

/-- D.5's bound on `‖s_0 w̄‖` (line 1411) goes from
`∑_{j=1}^{k'−1} b^j (2T)^j (2T)^{k'−j} (2γ') + (2T)^{k'−1} (2γ')` to `k' γ (2T)^{k'−1} (2γ')`,
with Theorem 3's `γ = (2T(k' − 1) + 1) b`. Dividing by `(2T)^{k'−1}(2γ')`, the step reads
`2T ∑_{j=1}^{k'−1} b^j + 1 ≤ k' γ`, which fails once `b` is large for `k' ≥ 3`. Claim: it fails at
Table 3's `T = 480` with `k' = 3`, `b = 6` and `γ' = 150`, where the corrected base
`⌈(γ' + 1)^{1/k'}⌉` (ERR-PGL-011) is `6`. -/
def D5ChainStepFails : Prop :=
  let k' := 3
  let T := 480
  let b := 6
  let γ' := 150
  let γ := (2 * T * (k' - 1) + 1) * b
  k' * γ * (2 * T) ^ (k' - 1) * (2 * γ') <
    ∑ j ∈ Icc 1 (k' - 1), b ^ j * (2 * T) ^ j * (2 * T) ^ (k' - j) * (2 * γ') +
      (2 * T) ^ (k' - 1) * (2 * γ')

theorem d5ChainStepFails : D5ChainStepFails := by
  unfold D5ChainStepFails
  decide

/-! ## The extractors invert an honest fold -/

/-- The rewinding extractor of `HFoldExtraction` recovers the witnesses of an honest affine fold.
Over any commutative ring, if `w(c) = w_0 + ∑_j c_j w_j` for every `c`, and every
`c_j − c'_j` is a unit, then `z_j⁻¹ (w(c) − w(c[j ↦ c'_j])) = w_j` and
`w(c) − ∑_j c_j w̄_j = w_0`. -/
def RewindExtractHonest : Prop :=
  ∀ (R : Type u) [CommRing R] (m k : ℕ) (u : Fin (k + 1) → Fin m → R) (c c' : Fin k → R),
    (∀ j, IsUnit (c j - c' j)) →
    let w : (Fin k → R) → Fin m → R := fun c => u 0 + ∑ j, c j • u j.succ
    let wbar : Fin k → Fin m → R := fun j =>
      Ring.inverse (c j - c' j) • (w c - w (Function.update c j (c' j)))
    (∀ j, wbar j = u j.succ) ∧ w c - ∑ j, c j • wbar j = u 0

theorem rewindExtractHonest : RewindExtractHonest.{u} := by
  intro R _ m k u c c' hz w wbar
  have h := rewindExtract_of_affine (w := w) (c := c) (c' := c') hz fun _ => rfl
  exact ⟨fun j => congrFun h j.succ, congrFun h 0⟩

/-- D.4's digit openings, in the form of `BootExtraction` and `FoldCommitmentExtraction`, recover
the digits of an honest fold. Over any commutative ring, if `w(y) = ∑_j L_j(1, y) w_j` for every
`y`, and every `y_i − y'_i` is a unit, then `w̄_j = w_j` for every `j`, where
`Δ_i = z_i⁻¹ (w(y) − w(y[i ↦ y'_i]))`, `w̄_{j+1} = ∑_{i ≥ j} Δ_i` and
`w̄_0 = w(y) − ∑_{j ≥ 1} L_j(1, y) w̄_j`. -/
def BootExtractHonest : Prop :=
  ∀ (R : Type u) [CommRing R] (m k : ℕ) (u : Fin (k + 1) → Fin m → R) (y y' : Fin k → R),
    (∀ i, IsUnit (y i - y' i)) →
    let L : ℕ → MvPolynomial (Fin (k + 1)) R :=
      fun j => if j = 0 then Yv R (k + 1) 0 else Yv R (k + 1) j - Yv R (k + 1) (j - 1)
    let w : (Fin k → R) → Fin m → R := fun y =>
      ∑ j : Fin (k + 1), eval (Fin.cons 1 y) (L j) • u j
    let Δ : Fin k → Fin m → R := fun i =>
      Ring.inverse (y i - y' i) • (w y - w (Function.update y i (y' i)))
    let wbar : Fin (k + 1) → Fin m → R :=
      Fin.cons (w y - ∑ j : Fin k, eval (Fin.cons 1 y) (L ((j : ℕ) + 1)) •
          ∑ i ∈ univ.filter (j ≤ ·), Δ i)
        fun j => ∑ i ∈ univ.filter (j ≤ ·), Δ i
    wbar = u

theorem bootExtractHonest : BootExtractHonest.{u} := by
  intro R _ m k u y y' hz L w Δ wbar
  have hL : ∀ j : Fin (k + 1), L j = lagrange R (k + 1) j.castSucc := fun j => by
    rw [lagrange_eq, Fin.val_castSucc]
  have hcj : ∀ (y : Fin k → R) (j : Fin (k + 1)),
      eval (Fin.cons 1 y) (L j) = eval (fig2Point y) (lagrange R (k + 1) j.castSucc) :=
    fun y j => by rw [hL]; rfl
  have hw : ∀ y'' : Fin k → R, w y'' = fig2Comb (fig2Point y'') u := fun y'' => by
    show ∑ j : Fin (k + 1), eval (Fin.cons 1 y'') (L j) • u j = _
    rw [fig2Comb_eq_sum]
    exact sum_congr rfl fun j _ => by rw [hcj]
  exact (cons_sum_filter_eq_bootExtract w y y' _ fun j => hcj y j.succ).trans
    (bootExtract_of_fig2Comb hz hw)

/-! ## PGL-Fold (Figure 2, Theorem 2): the commitment half of D.4

The conventions of the PGL-Fold targets in `tests/Paper/Claims.lean`: inputs `0, …, k`, the
accumulator first, `L j` as in the Boot targets, and `t* = ∑_j L_j(1, y) t_j`. Only the opening
and norm clauses of the output relation are assumed. The constraint half of D.4 fails for
Figure 2 with `y_0 ← 1` (ERR-PGL-003, `theorem2Soundness_false`). -/

/-- The commitment half of PGL-Fold's knowledge soundness (Theorem 2; D.4 steps 1–7 and the norm
bounds, lines 1243–1333). Setting: a norm model, a strong sampling set `C` with expansion factor
`T`, a subset `S ⊆ C` and a key `A`. At every `δ, α ∈ S` and `y ∈ S^k` the output witness
`w*(δ, α, y)` opens `∑_j L_j(1, y) t_j` and has norm at most `γ'`, Theorem 2's output bound,
written `γ` in the statement.

D.4's extractor rewinds at `δ_0, α_0 ∈ S` and `y, y' ∈ S^k` with `y_i ≠ y'_i`:
`z_i = y_i − y'_i`, `Δ_i = z_i⁻¹ (w*(y) − w*(y[i ↦ y'_i]))` (D.4's `Δ_{i+1}`), the openings
`w̄_{j+1} = ∑_{i ≥ j} Δ_i` and `w̄_0 = w*(y) − ∑_{j ≥ 1} L_j(1, y) w̄_j`, the slacks
`s_{j+1} = ∏_{i ≥ j} z_i` and `s_0 = ∏_i z_i`, all at `(δ_0, α_0)`. The collision at a
transcript `(δ, α, y'')` is `v = s_0 (w*(δ, α, y'') − ∑_j L_j(1, y'') w̄_j)`.

Claim. The slacks are units and `A w̄_j = t_j` for every input. The exact bounds:
`‖s_{j+1}‖_op ≤ (2T)^{k−j}`, `‖s_{j+1} w̄_{j+1}‖ ≤ (k − j)(2T)^{k−j−1}(2γ')`,
`‖s_0‖_op ≤ (2T)^k` and `‖s_0 w̄_0‖ ≤ (2T)^k γ' + k(T + 1)(2T)^{k−1}(2γ')`. For `T ≥ 1`, D.4's
bounds: every slack has operator norm at most `ϱ = (2T)^k`, and every `‖s_j w̄_j‖` is at most
`B_ext = (2T)^k (k² + k + 1) γ'`. At every transcript of the grid, `v` is `0` or a nonzero kernel
vector of `A` of norm at most `2(k + 1)(2T)^k γ'`. If every `v` is `0`, then
`w*(δ, α, y'') = ∑_j L_j(1, y'') w̄_j` at every transcript of the grid. -/
def FoldCommitmentExtraction : Prop :=
  ∀ (R : Type u) [CommRing R] (N : NormModel R) (Ch : ChallengeSet N) (S : Finset R)
    (κ m k γ : ℕ) (A : Matrix (Fin κ) (Fin m) R),
    S ⊆ Ch.C →
    let L : ℕ → MvPolynomial (Fin (k + 1)) R :=
      fun j => if j = 0 then Yv R (k + 1) 0 else Yv R (k + 1) j - Yv R (k + 1) (j - 1)
    ∀ (cms : Fin (k + 1) → Fin κ → R) (w : R → R → (Fin k → R) → Fin m → R),
      (∀ δ ∈ S, ∀ α ∈ S, ∀ y : Fin k → R, (∀ j, y j ∈ S) →
        A *ᵥ w δ α y = ∑ j : Fin (k + 1), eval (Fin.cons 1 y) (L j) • cms j ∧
          ∀ i, N.norm (w δ α y i) ≤ γ) →
      ∀ δ₀ ∈ S, ∀ α₀ ∈ S, ∀ y y' : Fin k → R, (∀ j, y j ∈ S) → (∀ j, y' j ∈ S) →
        (∀ j, y j ≠ y' j) →
        let z : Fin k → R := fun i => y i - y' i
        let Δ : Fin k → Fin m → R := fun i =>
          Ring.inverse (z i) • (w δ₀ α₀ y - w δ₀ α₀ (Function.update y i (y' i)))
        let wbar : Fin (k + 1) → Fin m → R :=
          Fin.cons (w δ₀ α₀ y - ∑ j : Fin k, eval (Fin.cons 1 y) (L ((j : ℕ) + 1)) •
              ∑ i ∈ univ.filter (j ≤ ·), Δ i)
            fun j => ∑ i ∈ univ.filter (j ≤ ·), Δ i
        let sf : Fin k → R := fun j => ∏ i ∈ univ.filter (j ≤ ·), z i
        let s0 : R := ∏ i, z i
        let v : R → R → (Fin k → R) → Fin m → R := fun δ α y'' =>
          s0 • (w δ α y'' - ∑ j : Fin (k + 1), eval (Fin.cons 1 y'') (L j) • wbar j)
        let Bext : ℕ := (2 * Ch.T) ^ k * (k ^ 2 + k + 1) * γ
        IsUnit s0 ∧ (∀ j, IsUnit (sf j)) ∧ (∀ j, A *ᵥ wbar j = cms j) ∧
          (∀ j : Fin k, N.opNorm (sf j) ≤ (2 * Ch.T) ^ (k - j) ∧
            ∀ i, N.norm ((sf j • wbar j.succ) i) ≤ (k - j) * (2 * Ch.T) ^ (k - j - 1) * (2 * γ)) ∧
          N.opNorm s0 ≤ (2 * Ch.T) ^ k ∧
          (∀ i, N.norm ((s0 • wbar 0) i) ≤
            (2 * Ch.T) ^ k * γ + k * (Ch.T + 1) * (2 * Ch.T) ^ (k - 1) * (2 * γ)) ∧
          (1 ≤ Ch.T →
            (∀ j : Fin k, N.opNorm (sf j) ≤ (2 * Ch.T) ^ k ∧
              ∀ i, N.norm ((sf j • wbar j.succ) i) ≤ Bext) ∧
            ∀ i, N.norm ((s0 • wbar 0) i) ≤ Bext) ∧
          (∀ δ ∈ S, ∀ α ∈ S, ∀ y'' : Fin k → R, (∀ j, y'' j ∈ S) →
            v δ α y'' = 0 ∨ (v δ α y'' ≠ 0 ∧ A *ᵥ v δ α y'' = 0 ∧
              ∀ i, N.norm (v δ α y'' i) ≤ 2 * (k + 1) * (2 * Ch.T) ^ k * γ)) ∧
          ((∀ δ ∈ S, ∀ α ∈ S, ∀ y'' : Fin k → R, (∀ j, y'' j ∈ S) → v δ α y'' = 0) →
            ∀ δ ∈ S, ∀ α ∈ S, ∀ y'' : Fin k → R, (∀ j, y'' j ∈ S) →
              w δ α y'' = ∑ j : Fin (k + 1), eval (Fin.cons 1 y'') (L j) • wbar j)

theorem foldCommitmentExtraction : FoldCommitmentExtraction.{u} := by
  intro R _ N Ch S κ m k γ A hSC L cms w hacc δ₀ hδ₀ α₀ hα₀ y y' hy hy' hne z Δ wbar sf s0 v Bext
  have hL : ∀ j : Fin (k + 1), L j = lagrange R (k + 1) j.castSucc := fun j => by
    rw [lagrange_eq, Fin.val_castSucc]
  have hcj : ∀ (y : Fin k → R) (j : Fin (k + 1)),
      eval (Fin.cons 1 y) (L j) = eval (fig2Point y) (lagrange R (k + 1) j.castSucc) :=
    fun y j => by rw [hL]; rfl
  have hcomb : ∀ (y : Fin k → R) (M : ℕ) (u : Fin (k + 1) → Fin M → R),
      ∑ j : Fin (k + 1), eval (Fin.cons 1 y) (L j) • u j = fig2Comb (fig2Point y) u :=
    fun y M u => by
      rw [fig2Comb_eq_sum]
      exact sum_congr rfl fun j _ => by rw [hcj]
  have hacc' : ∀ δ ∈ S, ∀ α ∈ S, ∀ y : Fin k → R, (∀ j, y j ∈ S) →
      IsAffOpening N A γ (topDiff cms) y (w δ α y) := fun δ hδ α hα y hy => by
    obtain ⟨hA, hn⟩ := hacc δ hδ α hα y hy
    refine ⟨?_, N.vecNorm_le_iff.mpr hn⟩
    rw [hA, hcomb, fig2Comb_fig2Point]
  obtain ⟨hs0, hsf, hopen, hfresh, hop0, hn0, hcoll, hcons⟩ :=
    fold_extract Ch hSC hacc' hδ₀ hα₀ hy hy' hne
  have hwbar : wbar = foldExtract w δ₀ α₀ y y' :=
    cons_sum_filter_eq_bootExtract (w δ₀ α₀) y y' _ fun j => hcj y j.succ
  have hv : ∀ δ α y'', v δ α y'' = foldCollision w δ₀ α₀ y y' δ α y'' := fun δ α y'' => by
    show s0 • (w δ α y'' - ∑ j : Fin (k + 1), eval (Fin.cons 1 y'') (L j) • wbar j) = _
    rw [hcomb, hwbar]
    rfl
  have hd4 := d4_bounds_le (k := k) (γ := γ) (T := Ch.T)
  rw [hwbar]
  refine ⟨hs0, hsf, hopen, fun j => ⟨(hfresh j).1, N.vecNorm_le_iff.mp (hfresh j).2⟩, hop0,
    N.vecNorm_le_iff.mp hn0, fun hT => ?_, fun δ hδ α hα y'' hy'' => ?_, fun hzero => ?_⟩
  · obtain ⟨hj, hacc0, hacc1⟩ := hd4 hT
    refine ⟨fun j => ⟨(hfresh j).1.trans (hj j).1, N.vecNorm_le_iff.mp ((hfresh j).2.trans
      (hj j).2)⟩, N.vecNorm_le_iff.mp (hn0.trans (hacc0.trans hacc1))⟩
  · rw [hv]
    rcases hcoll δ hδ α hα y'' hy'' with h | ⟨h1, h2, h3⟩
    · exact Or.inl h
    · exact Or.inr ⟨h1, h2, N.vecNorm_le_iff.mp h3⟩
  · intro δ hδ α hα y'' hy''
    rw [hcomb]
    exact hcons (fun δ hδ α hα y'' hy'' => by rw [← hv]; exact hzero δ hδ α hα y'' hy'')
      δ hδ α hα y'' hy''

/-- D.4's uniqueness claim (line 1333) as relaxed binding (Section 2.7). Two relaxed openings
`(w, s)` and `(w', s')` of one commitment, with `‖s‖_op, ‖s'‖_op ≤ ϱ` and `‖s w‖, ‖s' w'‖ ≤ B`,
give `v = s' (s w) − s (s' w')`. Claim: `v` is `0` or a nonzero kernel vector of `A` of norm at
most `2ϱB`, and with unit slacks `v = 0` exactly when `w = w'`. With `ϱ = (2T)^k` and
`B = B_ext` this is the proof's `MSIS_{2ϱB_ext}`. -/
def RelaxedOpeningCollision : Prop :=
  ∀ (R : Type u) [CommRing R] (N : NormModel R) (κ m B ϱ : ℕ) (A : Matrix (Fin κ) (Fin m) R)
    (cm : Fin κ → R) (w w' : Fin m → R) (s s' : R),
    A *ᵥ w = cm → A *ᵥ w' = cm → N.opNorm s ≤ ϱ → N.opNorm s' ≤ ϱ →
    (∀ i, N.norm ((s • w) i) ≤ B) → (∀ i, N.norm ((s' • w') i) ≤ B) →
    let v : Fin m → R := s' • (s • w) - s • (s' • w')
    (v = 0 ∨ (v ≠ 0 ∧ A *ᵥ v = 0 ∧ ∀ i, N.norm (v i) ≤ 2 * ϱ * B)) ∧
      (IsUnit s → IsUnit s' → (v = 0 ↔ w = w'))

theorem relaxedOpeningCollision : RelaxedOpeningCollision.{u} := by
  intro R _ N κ m B ϱ A cm w w' s s' hA hA' hs hs' hn hn' v
  refine ⟨?_, fun hu hu' => relaxedOpening_collision_eq_zero_iff hu hu'⟩
  rcases relaxedOpening_collision hA hA' hs hs' (N.vecNorm_le_iff.mpr hn)
      (N.vecNorm_le_iff.mpr hn') with h | ⟨h1, h2, h3⟩
  · exact Or.inl h
  · exact Or.inr ⟨h1, h2, N.vecNorm_le_iff.mp h3⟩

/-- ERR-PGL-009, commitment half (lines 509, 772, 1333). With Theorem 2's
`γ' = γ + (2kT + 1)B`, `T ≥ 1` and `k ≥ 1`, the bound `2(k + 1)(2T)^k γ'` that the binding step
of `FoldCommitmentExtraction` needs is at most Theorem 2's `2(2T)^{2k}(2γ' + B)` and at most
Table 4's `(2T)^{2k}(k² + k + 1)γ'`, and both are at most the proof's
`2ϱB_ext = 2(2T)^k (2T)^k (k² + k + 1)γ'`, which `RelaxedOpeningCollision` needs for D.4's
uniqueness step. -/
def FoldMSISBounds : Prop :=
  ∀ k T γ B : ℕ, 1 ≤ k → 1 ≤ T →
    let γ' := γ + (2 * k * T + 1) * B
    2 * (k + 1) * (2 * T) ^ k * γ' ≤ 2 * (2 * T) ^ (2 * k) * (2 * γ' + B) ∧
      2 * (k + 1) * (2 * T) ^ k * γ' ≤ (2 * T) ^ (2 * k) * (k ^ 2 + k + 1) * γ' ∧
      2 * (2 * T) ^ (2 * k) * (2 * γ' + B) ≤
        2 * (2 * T) ^ k * ((2 * T) ^ k * (k ^ 2 + k + 1) * γ') ∧
      (2 * T) ^ (2 * k) * (k ^ 2 + k + 1) * γ' ≤
        2 * (2 * T) ^ k * ((2 * T) ^ k * (k ^ 2 + k + 1) * γ')

theorem foldMSISBounds : FoldMSISBounds := by
  intro k T γ B hk hT γ'
  exact fold_msis_bounds hk hT
    ((Nat.le_mul_of_pos_left B (by omega : 0 < 2 * k * T + 1)).trans (Nat.le_add_left _ _))

/-! ## Axiom audit: targets and every exported library theorem -/

#audit_axioms ProtogaLattice.Tests.Extraction.hfoldExtraction
#audit_axioms ProtogaLattice.Tests.Extraction.bootExtraction
#audit_axioms ProtogaLattice.Tests.Extraction.bootExtractionVsTheorem3
#audit_axioms ProtogaLattice.Tests.Extraction.d5ChainStepFails
#audit_axioms ProtogaLattice.Tests.Extraction.foldCommitmentExtraction
#audit_axioms ProtogaLattice.Tests.Extraction.relaxedOpeningCollision
#audit_axioms ProtogaLattice.Tests.Extraction.foldMSISBounds
#audit_axioms ProtogaLattice.Tests.Extraction.rewindExtractHonest
#audit_axioms ProtogaLattice.Tests.Extraction.bootExtractHonest
-- Proofs.Folding.SlackFold.Extract
#audit_axioms ProtogaLattice.Protocols.vecNorm_add_le
#audit_axioms ProtogaLattice.Protocols.vecNorm_sum_le
#audit_axioms ProtogaLattice.Protocols.vecNorm_natCast_smul_le
#audit_axioms ProtogaLattice.Protocols.opNorm_prod_le_pow
#audit_axioms ProtogaLattice.Protocols.vecNorm_prod_smul_le
#audit_axioms ProtogaLattice.Protocols.vecNorm_smul_le_of_opNorm_le
#audit_axioms ProtogaLattice.Protocols.mul_mul_two_pow_pred
#audit_axioms ProtogaLattice.Protocols.isMSISSolution_unit_smul
#audit_axioms ProtogaLattice.Protocols.sum_smul_sub_sum_update_smul
#audit_axioms ProtogaLattice.Protocols.update_mem
#audit_axioms ProtogaLattice.Protocols.smul_rewindOpening
#audit_axioms ProtogaLattice.Protocols.rewindExtract_of_affine
#audit_axioms ProtogaLattice.Protocols.mulVec_rewindExtract
#audit_axioms ProtogaLattice.Protocols.vecNorm_smul_rewindExtract_succ_le
#audit_axioms ProtogaLattice.Protocols.vecNorm_rewindSlack_smul_le
#audit_axioms ProtogaLattice.Protocols.rewindCollision_eq_zero_iff
#audit_axioms ProtogaLattice.Protocols.rewindCollision_spec
#audit_axioms ProtogaLattice.Protocols.HFoldAccepts.isAffOpening
#audit_axioms ProtogaLattice.Protocols.hfold_extract
-- Proofs.Folding.Boot.Extract
#audit_axioms ProtogaLattice.Protocols.topSum_castSucc
#audit_axioms ProtogaLattice.Protocols.topSum_last
#audit_axioms ProtogaLattice.Protocols.topSum_succ
#audit_axioms ProtogaLattice.Protocols.topDiff_topSum
#audit_axioms ProtogaLattice.Protocols.topSum_topDiff
#audit_axioms ProtogaLattice.Protocols.mulVec_topSum
#audit_axioms ProtogaLattice.Protocols.fig2Comb_eq_sum_topDiff
#audit_axioms ProtogaLattice.Protocols.fig2Comb_fig2Point
#audit_axioms ProtogaLattice.Protocols.bootAccepts_isAffOpening
#audit_axioms ProtogaLattice.Protocols.mulVec_bootExtract
#audit_axioms ProtogaLattice.Protocols.fig2Comb_bootExtract
#audit_axioms ProtogaLattice.Protocols.bootExtract_zero
#audit_axioms ProtogaLattice.Protocols.bootExtract_of_fig2Comb
#audit_axioms ProtogaLattice.Protocols.cons_sum_filter_eq_bootExtract
#audit_axioms ProtogaLattice.Protocols.bootCollision_eq
#audit_axioms ProtogaLattice.Protocols.sum_pow_smul_bootExtract
#audit_axioms ProtogaLattice.Protocols.bootPoint_succ_eq_natCast
#audit_axioms ProtogaLattice.Protocols.vecNorm_bootExtract_le
#audit_axioms ProtogaLattice.Protocols.boot_extract
#audit_axioms ProtogaLattice.Protocols.bootExtract_le_theorem3
-- Proofs.Folding.PGLFold.Extract
#audit_axioms ProtogaLattice.Protocols.FoldAccepts.isAffOpening
#audit_axioms ProtogaLattice.Protocols.vecNorm_zero_le
#audit_axioms ProtogaLattice.Protocols.topSum_zero
#audit_axioms ProtogaLattice.Protocols.bootExtract_zero_eq
#audit_axioms ProtogaLattice.Protocols.card_filter_le_fin
#audit_axioms ProtogaLattice.Protocols.fold_extract
#audit_axioms ProtogaLattice.Protocols.d4_bounds_le
#audit_axioms ProtogaLattice.Protocols.relaxedOpening_collision
#audit_axioms ProtogaLattice.Protocols.relaxedOpening_collision_eq_zero_iff
#audit_axioms ProtogaLattice.Protocols.fold_msis_bounds

end ProtogaLattice.Tests.Extraction
