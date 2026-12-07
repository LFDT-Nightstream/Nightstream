import ProtogaLattice.Foundations.Commitments.Defs
import Mathlib.Algebra.MvPolynomial.Degrees

/-!
# Definition 7: folding range proofs

Paper: Definition 6 (lines 326–330), Definition 7 (lines 334–342) and Corollary 1 (lines 366–378)
of `docs/ProtogaLattice-Lattice-based-Algebraic-Folding_2026-1317.md`; DR-003 item 5
(`paper/decisions/DR-003-range-proof-embedding.md`).

A folding range proof for the fresh relation `Ξ_{f,n,B}` adds an instance part `x_RP` and a
constraint map `f_RP`. Its output relation is Definition 6's `Ξ^fold` for `(f, f_RP)`
(`withRP`): the rows of `f`, which do not read `x_RP`, then the rows of `f_RP`, as `n + n_RP`
polynomials in `(x_RP, w)`.

* `RangeVerifier` is the verifier as data: `f_RP`, the challenge paths `grid` it samples, its
  acceptance and its output `x_RP` on a path. Every map takes the commitment `t`. A prover has
  fixed its input, as in `Spec.Folding.SlackFold.Basic`.
* `RangeVerifier.Complete` is Definition 7's completeness for an honest prover: for
  `(t; w) ∈ Ξ_{f,n,B}` and every path `ρ`, the honest prover is accepted and
  `((t, x_RP(ρ)); (w, 1)) ∈ Ξ^fold_{(f,f_RP),B,1}`.
* `RangeVerifier.Sound` is Definition 7's knowledge soundness in deterministic grid form: if a
  prover is accepted on every path of the grid, and one relaxed opening `(w̄, s)` lies in
  `Ξ^fold_{(f,f_RP),B_ext,ϱ}` for `(t, x_RP(ρ))` on every path `ρ` of the grid, then
  `(t; w̄) ∈ Ξ_{f,n,B}`. The opening is the same on every path, which binding provides in
  Corollary 1 (DR-003 item 5). The tight witness is `w̄` itself: a different tight opening of `t`
  would break relaxed binding together with `(w̄, s)`.
* `FoldingRangeProof` bundles the verifier, an honest prover and both properties.
* `RangeVerifier.CompleteFor` and `RangeVerifier.SoundFor` are the two properties with the output
  relation's constraint map `g` given explicitly. `Complete` and `Sound` are the case
  `g = (f, f_RP)`. DR-004's selector-gated system (`Proofs.Folding.V1.Gated`) is another `g`.
* `RangeVerifier.CompleteFrom` and `RangeVerifier.SoundTo` are the same with any input relation in
  place of `Ξ_{f,n,B}`. `CompleteFor` and `SoundFor` are the case `Ξ_{f,n,B}`. DR-010's reductions
  are another: their input is a witness whose digits decode to a solution of a CCS over `F_q`,
  which no constraint map over `R_q` expresses.

Definition 7 states soundness from `Ξ^fold_{B,ϱ}`, with the tight bound `B` as the relaxed bound.
Here the relaxed bound `B_ext` is separate, since DR-001's extractor gives `2γ`.
-/

namespace ProtogaLattice.RoK

open MvPolynomial ProtogaLattice.Math ProtogaLattice.Relations
open scoped Matrix

variable {R : Type*} [CommRing R]

/-- `(f, f_RP)`: the rows of `f` read only `w`, then the rows of `f_RP` read `(x_RP, w)`. -/
noncomputable def withRP {m n mRP nRP : ℕ} (f : Fin n → MvPolynomial (Fin m) R)
    (fRP : Fin nRP → MvPolynomial (Fin mRP ⊕ Fin m) R) :
    Fin (n + nRP) → MvPolynomial (Fin mRP ⊕ Fin m) R :=
  Fin.append (fun i => rename Sum.inr (f i)) fRP

theorem eval_withRP_eq_zero_iff {m n mRP nRP : ℕ} {f : Fin n → MvPolynomial (Fin m) R}
    {fRP : Fin nRP → MvPolynomial (Fin mRP ⊕ Fin m) R} {x : Fin mRP → R} {w : Fin m → R} :
    (∀ i, eval (Sum.elim x w) (withRP f fRP i) = 0) ↔
      (∀ i, eval w (f i) = 0) ∧ ∀ i, eval (Sum.elim x w) (fRP i) = 0 := by
  rw [Fin.forall_fin_add]
  simp only [withRP, Fin.append_left, Fin.append_right, eval_rename, Sum.elim_comp_inr]

theorem totalDegree_withRP_le {m n mRP nRP d : ℕ} {f : Fin n → MvPolynomial (Fin m) R}
    {fRP : Fin nRP → MvPolynomial (Fin mRP ⊕ Fin m) R} (hf : ∀ i, (f i).totalDegree ≤ d)
    (hRP : ∀ i, (fRP i).totalDegree ≤ d) (i : Fin (n + nRP)) :
    (withRP f fRP i).totalDegree ≤ d := by
  refine Fin.addCases (fun i => ?_) (fun i => ?_) i
  · rw [withRP, Fin.append_left]
    exact (totalDegree_rename_le _ _).trans (hf i)
  · rw [withRP, Fin.append_right]
    exact hRP i

/-- A range proof's verifier as data: the constraint map `f_RP`, the challenge paths `grid` it
samples, its acceptance and its output `x_RP` on a path. -/
structure RangeVerifier (R : Type*) [CommRing R] (κ m mRP nRP : ℕ) (Path Prover : Type*) where
  fRP : Fin nRP → MvPolynomial (Fin mRP ⊕ Fin m) R
  grid : Set Path
  accepts : (Fin κ → R) → Prover → Path → Prop
  xRP : (Fin κ → R) → Prover → Path → Fin mRP → R

namespace RangeVerifier

variable {κ m n mRP nRP nG : ℕ} {Path Prover : Type*}

/-- Completeness from the input relation `Src` into `Ξ^fold_{g,B,1}`: with the honest prover
`honest t w`, every `(t; w) ∈ Src` is accepted on every path with output witness `(w, 1)`. -/
def CompleteFrom (V : RangeVerifier R κ m mRP nRP Path Prover)
    (honest : (Fin κ → R) → (Fin m → R) → Prover) (N : NormModel R)
    (A : Matrix (Fin κ) (Fin m) R) (Src : (Fin κ → R) → (Fin m → R) → Prop)
    (g : Fin nG → MvPolynomial (Fin mRP ⊕ Fin m) R) (B : ℕ) : Prop :=
  ∀ cm w, Src cm w → ∀ ρ, V.accepts cm (honest cm w) ρ ∧
    FoldRel N A g B 1 ⟨cm, V.xRP cm (honest cm w) ρ⟩ ⟨w, 1⟩

/-- Knowledge soundness on the grid into the relation `Tgt`: one relaxed opening in
`Ξ^fold_{g,B_ext,ϱ}` on every accepted path of the grid is a witness of `Tgt`. -/
def SoundTo (V : RangeVerifier R κ m mRP nRP Path Prover) (N : NormModel R)
    (A : Matrix (Fin κ) (Fin m) R) (Tgt : (Fin κ → R) → (Fin m → R) → Prop)
    (g : Fin nG → MvPolynomial (Fin mRP ⊕ Fin m) R) (Bext ϱ : ℕ) : Prop :=
  ∀ cm P (wbar : Fin m → R) (s : R),
    (∀ ρ ∈ V.grid, V.accepts cm P ρ ∧
      FoldRel N A g Bext ϱ ⟨cm, V.xRP cm P ρ⟩ ⟨wbar, s⟩) →
    Tgt cm wbar

/-- Definition 7, completeness, for the output relation `Ξ^fold` of the fold system `g`: with the
honest prover `honest t w`, `Ξ_{f,n,B} → Ξ^fold_{g,B,1}` on every path. -/
def CompleteFor (V : RangeVerifier R κ m mRP nRP Path Prover)
    (honest : (Fin κ → R) → (Fin m → R) → Prover) (N : NormModel R)
    (A : Matrix (Fin κ) (Fin m) R) (f : Fin n → MvPolynomial (Fin m) R)
    (g : Fin nG → MvPolynomial (Fin mRP ⊕ Fin m) R) (B : ℕ) : Prop :=
  V.CompleteFrom honest N A (FreshRel N A f B) g B

/-- Definition 7, knowledge soundness on the grid, for the output relation `Ξ^fold` of the fold
system `g`: one relaxed opening in `Ξ^fold_{g,B_ext,ϱ}` on every accepted path of the grid is a
witness of `Ξ_{f,n,B}`. -/
def SoundFor (V : RangeVerifier R κ m mRP nRP Path Prover) (N : NormModel R)
    (A : Matrix (Fin κ) (Fin m) R) (f : Fin n → MvPolynomial (Fin m) R)
    (g : Fin nG → MvPolynomial (Fin mRP ⊕ Fin m) R) (B Bext ϱ : ℕ) : Prop :=
  V.SoundTo N A (FreshRel N A f B) g Bext ϱ

/-- Definition 7, completeness: with the honest prover `honest t w`,
`Ξ_{f,n,B} → Ξ^fold_{(f,f_RP),n+n_RP,B,1}` on every path. -/
def Complete (V : RangeVerifier R κ m mRP nRP Path Prover)
    (honest : (Fin κ → R) → (Fin m → R) → Prover) (N : NormModel R)
    (A : Matrix (Fin κ) (Fin m) R) (f : Fin n → MvPolynomial (Fin m) R) (B : ℕ) : Prop :=
  V.CompleteFor honest N A f (withRP f V.fRP) B

/-- Definition 7, knowledge soundness on the grid: one relaxed opening in
`Ξ^fold_{(f,f_RP),n+n_RP,B_ext,ϱ}` on every accepted path of the grid is a witness of
`Ξ_{f,n,B}`. -/
def Sound (V : RangeVerifier R κ m mRP nRP Path Prover) (N : NormModel R)
    (A : Matrix (Fin κ) (Fin m) R) (f : Fin n → MvPolynomial (Fin m) R) (B Bext ϱ : ℕ) : Prop :=
  V.SoundFor N A f (withRP f V.fRP) B Bext ϱ

end RangeVerifier

/-- Definition 7 for v1's relations: a verifier with an honest prover that is complete for
`Ξ_{f,n,B}`, and sound from `Ξ^fold_{(f,f_RP),n+n_RP,B_ext,ϱ}` on its grid. -/
structure FoldingRangeProof (N : NormModel R) {κ m n : ℕ} (A : Matrix (Fin κ) (Fin m) R)
    (f : Fin n → MvPolynomial (Fin m) R) (B Bext ϱ mRP nRP : ℕ) (Path Prover : Type*)
    extends RangeVerifier R κ m mRP nRP Path Prover where
  honest : (Fin κ → R) → (Fin m → R) → Prover
  complete : toRangeVerifier.Complete honest N A f B
  sound : toRangeVerifier.Sound N A f B Bext ϱ

end ProtogaLattice.RoK
