import ProtogaLattice.Proofs.Security.Oracle.Gated
import ProtogaLattice.Proofs.Folding.V1.Relaxed
import ProtogaLattice.Proofs.Folding.Range.Coeff

/-!
# Π_NC on the selector-gated constraint system

Decision record: `paper/decisions/DR-004-boot-composition.md`, item 3; DR-003
(`paper/decisions/DR-003-range-proof-embedding.md`). Paper: Definition 7 (lines 334–342) and
Corollary 1 (lines 366–378) of `docs/ProtogaLattice-Lattice-based-Algebraic-Folding_2026-1317.md`.

Π_NC through DR-003's embedding (`Proofs.Folding.Range.Coeff`) is complete and sound for every `f`, so with
the selector entry of `Proofs.Security.Oracle.Gated` it is a folding range proof for the gated system on both kinds of
instance: on fresh inputs, with selector `1`, for `Ξ_{f,n,b−1}` (`ncCoeffGated_fresh`), and on
sub-digit claims, with selector `0`, for `A w = t` and `‖w‖ ≤ b − 1` (`ncCoeffGated_digit`). The gated
system has degree at most `max(deg f + 1, ℓ₁ + 1)` and vanishes at `0` (`ncCoeffGated_shape`).

`step_sound_for` takes the range proof's soundness as `RangeVerifier.SoundFor`, and
`step_sound_rel` and `Chain.extract` as `RangeTight` (`rangeTight_of_soundFor`), so both apply to
sub-digit folds.
-/

namespace ProtogaLattice.Protocols

open MvPolynomial Finset ProtogaLattice.Math ProtogaLattice.Relations ProtogaLattice.RoK
open scoped Matrix

variable {R : Type*} [CommRing R] {m n mRP nRP : ℕ} {f : Fin n → MvPolynomial (Fin m) R}

/-- A range proof sound from `Ξ^fold_g` makes openings tight for `g`, as `step_sound_rel` and
`Chain.extract` use it. -/
theorem rangeTight_of_soundFor {κ nG : ℕ} {Path Prover : Type*} {N : NormModel R}
    {A : Matrix (Fin κ) (Fin m) R} {g : Fin nG → MvPolynomial (Fin mRP ⊕ Fin m) R}
    {V : RangeVerifier R κ m mRP nRP Path Prover} {B Bext ϱ : ℕ}
    (h : V.SoundFor N A f g B Bext ϱ) : RangeTight N A g V B Bext ϱ :=
  fun cm P wbar s hP => (h cm P wbar s hP).2.1

/-! ## Π_NC on the gated system -/

section NC

variable {q D : ℕ} [Algebra (ZMod q) R] (cr : CoeffRep q R D) {E : Type*} [Field E]
  [Algebra (ZMod q) E] {ν : ℕ} (bE : Module.Basis (Fin ν) (ZMod q) E) {ℓ₀ ℓ₁ M : ℕ} [Fact q.Prime]
  (ctw : CtTwist E D) {N : NormModel R}

/-- Π_NC on fresh inputs (`x_sel = 1`): complete for `Ξ_{f,n,b−1}` into `Ξ^fold` of the gated
system, and sound for it from `Ξ^fold_{B_ext,ϱ}` of the gated system, for every `A`, `f`, `B_ext`
and `ϱ`, when `1 ≤ b` and `2b < |S|`. -/
theorem ncCoeffGated_fresh (hD : 1 ≤ D) (hDM : D ≤ M)
    (hN : ∀ x B, N.norm x ≤ B ↔ ∀ t : Fin D, cabs ((cr.rep x).coeff t) ≤ B) {κ : ℕ} {b : ℕ}
    (hb : 1 ≤ b) {S : Finset E} (hcard : 2 * b < S.card)
    (idx : (Fin ℓ₀ → Bool) ≃ Fin M) (pos : (Fin ℓ₁ → Bool) ≃ Fin m)
    (A : Matrix (Fin κ) (Fin m) R) (f : Fin n → MvPolynomial (Fin m) R)
    (Bext ϱ : ℕ) :
    ((ncCoeffVerifier (κ := κ) cr bE ctw b S idx pos).withSel 1).CompleteFor
        (fun _ w => ncCoeffHonest cr bE b idx pos w) N A f
        ((ncCoeffVerifier (κ := κ) cr bE ctw b S idx pos).gated f) (b - 1) ∧
      ((ncCoeffVerifier (κ := κ) cr bE ctw b S idx pos).withSel 1).SoundFor N A f
        ((ncCoeffVerifier (κ := κ) cr bE ctw b S idx pos).gated f) (b - 1) Bext ϱ :=
  ⟨RangeVerifier.completeFor_withSel_one _ (ncCoeff_complete cr bE ctw hD hDM hN hb S idx pos A f),
    RangeVerifier.soundFor_withSel_one _
      (ncCoeff_sound cr bE ctw hD hDM hN hb hcard idx pos A f Bext ϱ)⟩

/-- Π_NC on sub-digit claims (`x_sel = 0`): complete for `A w = t`, `‖w‖ ≤ b − 1` into `Ξ^fold`
of the gated system of any `f`, and sound for it from `Ξ^fold_{B_ext,ϱ}` of the gated system,
when `1 ≤ b` and `2b < |S|`. -/
theorem ncCoeffGated_digit (hD : 1 ≤ D) (hDM : D ≤ M)
    (hN : ∀ x B, N.norm x ≤ B ↔ ∀ t : Fin D, cabs ((cr.rep x).coeff t) ≤ B) {κ : ℕ} {b : ℕ}
    (hb : 1 ≤ b) {S : Finset E} (hcard : 2 * b < S.card)
    (idx : (Fin ℓ₀ → Bool) ≃ Fin M) (pos : (Fin ℓ₁ → Bool) ≃ Fin m)
    (A : Matrix (Fin κ) (Fin m) R) (f : Fin n → MvPolynomial (Fin m) R)
    (Bext ϱ : ℕ) :
    ((ncCoeffVerifier (κ := κ) cr bE ctw b S idx pos).withSel 0).CompleteFor
        (fun _ w => ncCoeffHonest cr bE b idx pos w) N A ![]
        ((ncCoeffVerifier (κ := κ) cr bE ctw b S idx pos).gated f) (b - 1) ∧
      ((ncCoeffVerifier (κ := κ) cr bE ctw b S idx pos).withSel 0).SoundFor N A ![]
        ((ncCoeffVerifier (κ := κ) cr bE ctw b S idx pos).gated f) (b - 1) Bext ϱ :=
  ⟨RangeVerifier.completeFor_withSel_zero _
      (ncCoeff_complete cr bE ctw hD hDM hN hb S idx pos A ![]),
    RangeVerifier.soundFor_withSel_zero _
      (ncCoeff_sound cr bE ctw hD hDM hN hb hcard idx pos A ![] Bext ϱ)⟩

omit [Fact q.Prime] in
/-- The gated system of Π_NC's rows has degree at most `max(deg f + 1, ℓ₁ + 1)` and vanishes at
`0`. -/
theorem ncCoeffGated_shape {κ : ℕ} {b : ℕ} {S : Finset E} (idx : (Fin ℓ₀ → Bool) ≃ Fin M)
    (pos : (Fin ℓ₁ → Bool) ≃ Fin m) {f : Fin n → MvPolynomial (Fin m) R} {df : ℕ}
    (hf : ∀ i, (f i).totalDegree ≤ df) (i : Fin (n + ν)) :
    ((ncCoeffVerifier (κ := κ) cr bE ctw b S idx pos).gated f i).totalDegree ≤
        max (df + 1) (ℓ₁ + 1) ∧
      eval 0 ((ncCoeffVerifier (κ := κ) cr bE ctw b S idx pos).gated f i) = 0 :=
  ⟨RangeVerifier.totalDegree_gated_le _ hf (totalDegree_ncFRP_le bE pos) i,
    RangeVerifier.eval_zero_gated _ (eval_zero_ncFRP bE pos) i⟩

end NC

end ProtogaLattice.Protocols
