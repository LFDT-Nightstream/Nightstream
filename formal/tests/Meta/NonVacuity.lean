import tests.Meta.AxiomAudit
import tests.Paper.Extraction
import tests.Paper.RangeProof
import tests.Paper.SchwartzZippel
import tests.V1.SlackFold
import tests.Paper.Counterexamples

/-!
# Non-vacuity of the soundness targets

A soundness theorem whose hypotheses can never all hold is true and says nothing. For the
soundness targets listed below, this file shows that their hypotheses hold together.

* An honest-run target (`…HonestRun`) says: for every valid input, the honest prover's transcript
  satisfies every hypothesis of the soundness target that mentions the transcript. It is proved
  from the completeness targets (`BootComplete`, `HBootComplete`, `HFoldComplete`, `FoldComplete`,
  `SumcheckComplete`, `NCComplete`). Where a target quantifies over a grid of challenges from `S`,
  the honest prover's acceptance at every challenge of `C ⊇ S` covers it. For the extraction
  targets the honest-run target also says that the extractor returns the honest witnesses and
  that every collision vector is `0`, so the branch "if every `v` is `0`" is reachable too.
* A non-vacuity target (`…NonVacuous`) lists every hypothesis of one soundness target on a fixed
  instance and asserts that some transcript satisfies all of them. The instance has at least one
  constraint row and nonzero witnesses. Each is proved from an honest-run target, and an
  `example` after it feeds the hypotheses to the soundness theorem, so that a hypothesis copied
  wrongly would fail the build.

The fixed instance is the toy of `tests/Paper/Counterexamples.lean`, section (h): `ZMod 11`, the
centred absolute value as both norms (`toyNorm`), the challenges `C = S = {−1, 0, 1}` with `T = 1`
(`toyC`), the key `A = I` (`κ = m = 1`), no `x_RP`, one row `f(w) = w² − w` (so `t = 0`, and `pow`
is `1`), `k = 1` and `d = 2`. The range proofs use `S = {−2, …, 2}` and `b = 2`.

Coverage. `BootHonestRun` covers `BootSound` and `BootExtraction`, `HBootHonestRun` covers
`HBootSound`, `HFoldHonestRun` covers `HFoldSound` and `HFoldExtraction`, `FoldCommitmentHonestRun`
covers `FoldCommitmentExtraction`, `SumcheckHonestRun` covers `SumcheckSound`, `NCHonestRun` covers
`NCSound` and `NCSoundZMod`, and `NCRingHonestRun` covers `NCRingSound`. `SZRootCount`,
`Lemma1Count`, `SZTotalDegree`, `Lemma1`, `AjtaiBinding`, `RelaxedOpeningCollision` and
`RelaxedBinding` are covered on instances only. The targets about v1's ring over `2^64 − 59`
(`tests/V1/Nega64.lean`) have no hypotheses. `StepSound` (`tests/V1/Corollary1.lean`) and
`StepNC` (`tests/V1/Nega64.lean`), Corollary 1's step, are covered in `tests/V1/StepNonVacuity.lean`.
`V1CertifiedRunFirstFail` (`tests/V1/TwoSlotCertificateFirstFail.lean`), the joint statement of the two-slot
certificate log, is covered in `tests/V1/TwoSlotCertificateNonVacuity.lean`.
Not restated: `GridVanishing` and `SeedCoefficients`, whose inner hypothesis holds only for the zero
input, which is their claim, and whose setting hypotheses appear
in `SchwartzZippelNonVacuous` and `HFoldSoundNonVacuous`; `Theorem2Soundness`, `LiteralFig2Sound`,
`CorrectedFig2Sound` and `LiteralBootPerDigit`, which `tests/Paper/Counterexamples.lean` refutes
with runs that satisfy their hypotheses; and `HFoldRejectsCheat`, a negation, whose honest
counterpart is `HFoldSoundNonVacuous`. The last section has the negative check: a sumcheck soundness
target with a mistyped sampling-set hypothesis is provable without looking at the transcript, and
its non-vacuity target is refuted. The conventions are those of `tests/Paper/Claims.lean`: Mathlib
notions only, apart from `NormModel` and `ChallengeSet`.
-/

namespace ProtogaLattice.Tests.NonVacuity

open MvPolynomial Finset ProtogaLattice.Math ProtogaLattice.Algebra ProtogaLattice.Relations
  ProtogaLattice.Protocols ProtogaLattice.Tests.Claims ProtogaLattice.Tests.Notation ProtogaLattice.Tests.SlackFold
  ProtogaLattice.Tests.SchwartzZippel
open ProtogaLattice.Tests.Counterexamples (toyNorm toyC)
open scoped Matrix

universe u

/-! ## The toy instance -/

theorem sampling_of_subset {R : Type u} [CommRing R] {N : NormModel R} (Ch : ChallengeSet N)
    {S : Finset R} (hSC : S ⊆ Ch.C) : ∀ a ∈ S, ∀ a' ∈ S, a ≠ a' → a - a' ∈ nonZeroDivisors R :=
  fun a ha a' ha' h => (Ch.isUnit_sub a (hSC ha) a' (hSC ha') h).mem_nonZeroDivisors

theorem toy_sampling (S : Finset (ZMod 11)) :
    ∀ a ∈ S, ∀ a' ∈ S, a ≠ a' → a - a' ∈ nonZeroDivisors (ZMod 11) :=
  fun _ _ _ _ h => mem_nonZeroDivisors_of_ne_zero (sub_ne_zero.mpr h)

theorem toy_card : ({-1, 0, 1} : Finset (ZMod 11)).card = 3 := by decide

theorem toy_totalDegree :
    (X (Sum.inr 0) ^ 2 - X (Sum.inr 0) : MvPolynomial (Fin 0 ⊕ Fin 1) (ZMod 11)).totalDegree ≤
      2 := by
  have hX := MvPolynomial.totalDegree_X_le (R := ZMod 11) (Sum.inr 0 : Fin 0 ⊕ Fin 1)
  exact (totalDegree_sub _ _).trans (max_le ((totalDegree_pow _ _).trans (by omega)) (by omega))

theorem toy_eval (x : Fin 0 → ZMod 11) (w : Fin 1 → ZMod 11) :
    eval (Sum.elim x w)
        (X (Sum.inr 0) ^ 2 - X (Sum.inr 0) : MvPolynomial (Fin 0 ⊕ Fin 1) (ZMod 11)) =
      w 0 ^ 2 - w 0 := by
  simp

theorem toy_norm (a : ZMod 11) :
    toyNorm.norm a = a.valMinAbs.natAbs ∧ toyNorm.opNorm a = a.valMinAbs.natAbs :=
  ⟨(Counterexamples.cnorm_eq_natAbs_valMinAbs a).1, (Counterexamples.cnorm_eq_natAbs_valMinAbs a).1⟩

/-! ## PGL-Boot (`BootSound`, `BootExtraction`) -/

/-- The honest PGL-Boot run satisfies the transcript hypotheses of `BootSound` and of
`BootExtraction`. Setting and input as in `BootComplete`, with `S ⊆ C`. The honest prover sends
`t_j = A w_j`, `e_j = ∑_i pow_i(β) f_i(x_j, w_j)` and the quotients `K_rs` of `BootComplete`, and
opens `t_j` to the digit `w_j`; its output witness is `w*(y) = ∑_j L_j(1, y) w_j`. Claim: `S` is a
sampling set; the message passes the three checks; the openings open the `t_j`; at every
`y ∈ S^k` the output witness opens `t*`, has norm at most `(2Tk + 1)(b − 1)` and satisfies the
output equation, which with the openings `w_j` is `BootSound`'s; and for every rewinding choice
of `BootExtraction` the extractor returns the digits `w_j` and every collision `v` is `0`. -/
def BootHonestRun : Prop :=
  ∀ (R : Type u) [CommRing R] (N : NormModel R) (Ch : ChallengeSet N) (S : Finset R)
    (κ m mRP n t k d b : ℕ) (A : Matrix (Fin κ) (Fin m) R)
    (f : Fin n → MvPolynomial (Fin mRP ⊕ Fin m) R),
    S ⊆ Ch.C → 1 ≤ Ch.T → (∀ i, (f i).totalDegree ≤ d) → (∀ i, eval 0 (f i) = 0) →
    let pw : (Fin t → R) → ℕ → R := fun β i => ∏ l : Fin t, if i.testBit l then β l else 1
    let L : ℕ → MvPolynomial (Fin (k + 1)) R :=
      fun j => if j = 0 then Yv R (k + 1) 0 else Yv R (k + 1) j - Yv R (k + 1) (j - 1)
    let D : Fin (k + 1) → R := fun j => ∑ i ∈ range (j + 1), (b : R) ^ i
    let Q : (Fin (k + 1) → Fin (k + 1) → MvPolynomial (Fin (k + 1)) R) → (Fin (k + 1) → R) → R :=
      fun K y => ∑ r, ∑ s, if r ≤ s then eval y (K r s) * (y r * (y s - 1)) else 0
    ∀ (cm : Fin κ → R) (x : Fin mRP → R) (β : Fin t → R) (e : R) (w : Fin m → R)
      (xs : Fin (k + 1) → Fin mRP → R) (ws : Fin (k + 1) → Fin m → R),
      A *ᵥ w = cm → ∑ i : Fin n, pw β i * eval (Sum.elim x w) (f i) = e →
      ∑ j : Fin (k + 1), (b : R) ^ (j : ℕ) • xs j = x →
      ∑ j : Fin (k + 1), (b : R) ^ (j : ℕ) • ws j = w → (∀ j c, N.norm (ws j c) ≤ b - 1) →
      let cms : Fin (k + 1) → Fin κ → R := fun j => A *ᵥ ws j
      let es : Fin (k + 1) → R :=
        fun j => ∑ i : Fin n, pw β i * eval (Sum.elim (xs j) (ws j)) (f i)
      let wy : (Fin k → R) → Fin m → R := fun y =>
        ∑ j : Fin (k + 1), eval (Fin.cons 1 y) (L j) • ws j
      (∀ a ∈ S, ∀ a' ∈ S, a ≠ a' → a - a' ∈ nonZeroDivisors R) ∧
      ∃ K : Fin (k + 1) → Fin (k + 1) → MvPolynomial (Fin (k + 1)) R,
        (∀ r s, r ≤ s → (K r s).totalDegree ≤ d - 2) ∧
        ∑ j : Fin (k + 1), (b : R) ^ (j : ℕ) • cms j = cm ∧
        ∑ j : Fin (k + 1), (b : R) ^ (j : ℕ) * es j = e - Q K D ∧
        (∀ j, A *ᵥ ws j = cms j) ∧
        (∀ y : Fin k → R, (∀ j, y j ∈ S) →
          A *ᵥ wy y = ∑ j : Fin (k + 1), eval (Fin.cons 1 y) (L j) • cms j ∧
            (∀ i, N.norm (wy y i) ≤ (2 * Ch.T * k + 1) * (b - 1)) ∧
            ∑ i : Fin n, pw β i *
                eval (Sum.elim (∑ j : Fin (k + 1), eval (Fin.cons 1 y) (L j) • xs j) (wy y)) (f i) =
              Q K (Fin.cons 1 y) + ∑ j : Fin (k + 1), eval (Fin.cons 1 y) (L j) * es j) ∧
        ∀ y y' : Fin k → R, (∀ j, y j ∈ S) → (∀ j, y' j ∈ S) → (∀ j, y j ≠ y' j) →
          let z : Fin k → R := fun i => y i - y' i
          let Δ : Fin k → Fin m → R := fun i =>
            Ring.inverse (z i) • (wy y - wy (Function.update y i (y' i)))
          let wbar : Fin (k + 1) → Fin m → R :=
            Fin.cons (wy y - ∑ j : Fin k, eval (Fin.cons 1 y) (L ((j : ℕ) + 1)) •
                ∑ i ∈ univ.filter (j ≤ ·), Δ i)
              fun j => ∑ i ∈ univ.filter (j ≤ ·), Δ i
          let s : R := ∏ i, z i
          let v : (Fin k → R) → Fin m → R := fun y'' =>
            s • (wy y'' - ∑ j : Fin (k + 1), eval (Fin.cons 1 y'') (L j) • wbar j)
          wbar = ws ∧ ∀ y'', v y'' = 0

theorem bootHonestRun : BootHonestRun.{u} := by
  intro R _ N Ch S κ m mRP n t k d b A f hSC hT hdeg hf0 pw L D Q cm x β e w xs ws hA he hxs hws
    hnorm cms es wy
  obtain ⟨K, hK, hcm, hD, hout⟩ :=
    bootComplete R N Ch κ m mRP n t k d b A f hT hdeg hf0 cm x β e w xs ws hA he hxs hws hnorm
  refine ⟨sampling_of_subset Ch hSC, K, hK, hcm, hD, fun _ => rfl,
    fun y hy => hout y fun j => hSC (hy j), fun y y' hy hy' hne => ?_⟩
  intro z Δ wbar s v
  have hw : wbar = ws := Extraction.bootExtractHonest R m k ws y y' fun i =>
    Ch.isUnit_sub _ (hSC (hy i)) _ (hSC (hy' i)) (hne i)
  refine ⟨hw, fun y'' => ?_⟩
  show s • (wy y'' - ∑ j : Fin (k + 1), eval (Fin.cons 1 y'') (L j) • wbar j) = 0
  rw [hw]
  exact smul_eq_zero_of_right s (sub_self _)

/-- `BootSound`'s hypotheses on the toy instance with `b = 2` and two digits (`k = 1`): the
accumulator `t = 3`, `x = ()`, `β = ()` and `e = f(3) = 6`, whose only opening is `w = 3`. Some
message `(t_j, e_j)_j, (K_rs)` and openings `w̄_j` satisfy all of them. -/
def BootSoundNonVacuous : Prop :=
  let S : Finset (ZMod 11) := {-1, 0, 1}
  let d : ℕ := 2
  let b : ZMod 11 := 2
  let f : Fin 1 → MvPolynomial (Fin 0 ⊕ Fin 1) (ZMod 11) :=
    fun _ => X (Sum.inr 0) ^ 2 - X (Sum.inr 0)
  let A : Matrix (Fin 1) (Fin 1) (ZMod 11) := 1
  let cm : Fin 1 → ZMod 11 := ![3]
  let x : Fin 0 → ZMod 11 := ![]
  let β : Fin 0 → ZMod 11 := ![]
  let e : ZMod 11 := 6
  let pw : (Fin 0 → ZMod 11) → ℕ → ZMod 11 :=
    fun β i => ∏ l : Fin 0, if i.testBit l then β l else 1
  let L : ℕ → MvPolynomial (Fin 2) (ZMod 11) :=
    fun j => if j = 0 then Yv (ZMod 11) 2 0 else Yv (ZMod 11) 2 j - Yv (ZMod 11) 2 (j - 1)
  let D : Fin 2 → ZMod 11 := fun j => ∑ i ∈ range (j + 1), b ^ i
  let Q : (Fin 2 → Fin 2 → MvPolynomial (Fin 2) (ZMod 11)) → (Fin 2 → ZMod 11) → ZMod 11 :=
    fun K y => ∑ r, ∑ s, if r ≤ s then eval y (K r s) * (y r * (y s - 1)) else 0
  (∀ a ∈ S, ∀ a' ∈ S, a ≠ a' → a - a' ∈ nonZeroDivisors (ZMod 11)) ∧ 2 ≤ d ∧ d < S.card ∧
    (∀ i, (f i).totalDegree ≤ d) ∧
    ∃ (xs : Fin 2 → Fin 0 → ZMod 11) (cms : Fin 2 → Fin 1 → ZMod 11) (es : Fin 2 → ZMod 11)
      (K : Fin 2 → Fin 2 → MvPolynomial (Fin 2) (ZMod 11)) (wbar : Fin 2 → Fin 1 → ZMod 11),
      ∑ j : Fin 2, b ^ (j : ℕ) • xs j = x ∧
      (∀ r s, r ≤ s → (K r s).totalDegree ≤ d - 2) ∧
      ∑ j : Fin 2, b ^ (j : ℕ) • cms j = cm ∧
      ∑ j : Fin 2, b ^ (j : ℕ) * es j = e - Q K D ∧
      (∀ j, A *ᵥ wbar j = cms j) ∧
      ∀ y : Fin 1 → ZMod 11, (∀ j, y j ∈ S) →
        let c : Fin 2 → ZMod 11 := fun j => eval (Fin.cons 1 y) (L j)
        ∑ i : Fin 1, pw β i * eval (Sum.elim (∑ j, c j • xs j) (∑ j, c j • wbar j)) (f i) =
          Q K (Fin.cons 1 y) + ∑ j, c j * es j

theorem bootSoundNonVacuous : BootSoundNonVacuous := by
  obtain ⟨-, K, hK, hcm, hD, hopen, hout, -⟩ :=
    bootHonestRun.{0} (ZMod 11) toyNorm toyC {-1, 0, 1} 1 1 0 1 0 1 2 2 1
      (fun _ => X (Sum.inr 0) ^ 2 - X (Sum.inr 0)) (subset_refl _) le_rfl (fun _ => toy_totalDegree)
      (fun _ => by simp) ![3] ![] ![] 6 ![3] (fun _ => ![]) ![![1], ![1]] (Matrix.one_mulVec _)
      (by simp only [Fin.sum_univ_one, toy_eval]; decide)
      (Subsingleton.elim _ _) (by funext i; fin_cases i; simp; decide) (by decide)
  exact ⟨toy_sampling _, le_rfl, by simp [toy_card], fun _ => toy_totalDegree, _, _, _, K, _,
    Subsingleton.elim _ _, hK, hcm, hD, hopen, fun y hy => (hout y hy).2.2⟩

example (h : BootSoundNonVacuous) : True := by
  obtain ⟨hS, hd, hc, hdeg, xs, cms, es, K, wbar, h1, h2, h3, h4, h5, h6⟩ := h
  exact (fun _ => trivial) (bootSound (ZMod 11) {-1, 0, 1} 1 1 0 1 0 1 2 2 1
    (fun _ => X (Sum.inr 0) ^ 2 - X (Sum.inr 0)) hS hd hc hdeg ![3] ![] ![] 6 xs cms es K wbar
    h1 h2 h3 h4 h5 h6)

/-- `BootExtraction`'s hypotheses on the toy instance of `BootSoundNonVacuous`, with the output
bound `γ = (2Tk + 1)(b − 1) = 3`, together with its inner hypothesis: at some rewinding choice
`y, y'`, every collision vector `v` of the grid is `0`. The norm model is the centred absolute
value and `C = S`. -/
def BootExtractionNonVacuous : Prop :=
  let S : Finset (ZMod 11) := {-1, 0, 1}
  let d : ℕ := 2
  let γ : ℕ := 3
  let b : ℕ := 2
  let f : Fin 1 → MvPolynomial (Fin 0 ⊕ Fin 1) (ZMod 11) :=
    fun _ => X (Sum.inr 0) ^ 2 - X (Sum.inr 0)
  let A : Matrix (Fin 1) (Fin 1) (ZMod 11) := 1
  let cm : Fin 1 → ZMod 11 := ![3]
  let x : Fin 0 → ZMod 11 := ![]
  let β : Fin 0 → ZMod 11 := ![]
  let e : ZMod 11 := 6
  let pw : (Fin 0 → ZMod 11) → ℕ → ZMod 11 :=
    fun β i => ∏ l : Fin 0, if i.testBit l then β l else 1
  let L : ℕ → MvPolynomial (Fin 2) (ZMod 11) :=
    fun j => if j = 0 then Yv (ZMod 11) 2 0 else Yv (ZMod 11) 2 j - Yv (ZMod 11) 2 (j - 1)
  let D : Fin 2 → ZMod 11 := fun j => ∑ i ∈ range (j + 1), (b : ZMod 11) ^ i
  let Q : (Fin 2 → Fin 2 → MvPolynomial (Fin 2) (ZMod 11)) → (Fin 2 → ZMod 11) → ZMod 11 :=
    fun K y => ∑ r, ∑ s, if r ≤ s then eval y (K r s) * (y r * (y s - 1)) else 0
  ∃ (N : NormModel (ZMod 11)) (Ch : ChallengeSet N),
    (∀ a, N.norm a = a.valMinAbs.natAbs ∧ N.opNorm a = a.valMinAbs.natAbs) ∧ Ch.C = S ∧
    Ch.T = 1 ∧ S ⊆ Ch.C ∧ 2 ≤ d ∧ d < S.card ∧ (∀ i, (f i).totalDegree ≤ d) ∧
    ∃ (xs : Fin 2 → Fin 0 → ZMod 11) (cms : Fin 2 → Fin 1 → ZMod 11) (es : Fin 2 → ZMod 11)
      (K : Fin 2 → Fin 2 → MvPolynomial (Fin 2) (ZMod 11))
      (w : (Fin 1 → ZMod 11) → Fin 1 → ZMod 11),
      ∑ j : Fin 2, (b : ZMod 11) ^ (j : ℕ) • xs j = x ∧
      (∀ r s, r ≤ s → (K r s).totalDegree ≤ d - 2) ∧
      ∑ j : Fin 2, (b : ZMod 11) ^ (j : ℕ) • cms j = cm ∧
      ∑ j : Fin 2, (b : ZMod 11) ^ (j : ℕ) * es j = e - Q K D ∧
      (∀ y : Fin 1 → ZMod 11, (∀ j, y j ∈ S) →
        A *ᵥ w y = ∑ j : Fin 2, eval (Fin.cons 1 y) (L j) • cms j ∧
          (∀ i, N.norm (w y i) ≤ γ) ∧
          ∑ i : Fin 1, pw β i *
              eval (Sum.elim (∑ j : Fin 2, eval (Fin.cons 1 y) (L j) • xs j) (w y)) (f i) =
            Q K (Fin.cons 1 y) + ∑ j : Fin 2, eval (Fin.cons 1 y) (L j) * es j) ∧
      ∃ y y' : Fin 1 → ZMod 11, (∀ j, y j ∈ S) ∧ (∀ j, y' j ∈ S) ∧ (∀ j, y j ≠ y' j) ∧
        let z : Fin 1 → ZMod 11 := fun i => y i - y' i
        let Δ : Fin 1 → Fin 1 → ZMod 11 := fun i =>
          Ring.inverse (z i) • (w y - w (Function.update y i (y' i)))
        let wbar : Fin 2 → Fin 1 → ZMod 11 :=
          Fin.cons (w y - ∑ j : Fin 1, eval (Fin.cons 1 y) (L ((j : ℕ) + 1)) •
              ∑ i ∈ univ.filter (j ≤ ·), Δ i)
            fun j => ∑ i ∈ univ.filter (j ≤ ·), Δ i
        let s : ZMod 11 := ∏ i, z i
        let v : (Fin 1 → ZMod 11) → Fin 1 → ZMod 11 := fun y'' =>
          s • (w y'' - ∑ j : Fin 2, eval (Fin.cons 1 y'') (L j) • wbar j)
        ∀ y'' : Fin 1 → ZMod 11, (∀ j, y'' j ∈ S) → v y'' = 0

theorem bootExtractionNonVacuous : BootExtractionNonVacuous := by
  obtain ⟨-, K, hK, hcm, hD, -, hout, hext⟩ :=
    bootHonestRun.{0} (ZMod 11) toyNorm toyC {-1, 0, 1} 1 1 0 1 0 1 2 2 1
      (fun _ => X (Sum.inr 0) ^ 2 - X (Sum.inr 0)) (subset_refl _) le_rfl (fun _ => toy_totalDegree)
      (fun _ => by simp) ![3] ![] ![] 6 ![3] (fun _ => ![]) ![![1], ![1]] (Matrix.one_mulVec _)
      (by simp only [Fin.sum_univ_one, toy_eval]; decide)
      (Subsingleton.elim _ _) (by funext i; fin_cases i; simp; decide) (by decide)
  have hy : ∀ j : Fin 1, (![1] : Fin 1 → ZMod 11) j ∈ ({-1, 0, 1} : Finset (ZMod 11)) := by
    decide
  have hy' : ∀ j : Fin 1, (![0] : Fin 1 → ZMod 11) j ∈ ({-1, 0, 1} : Finset (ZMod 11)) := by
    decide
  have hne : ∀ j : Fin 1, (![1] : Fin 1 → ZMod 11) j ≠ ![0] j := by decide
  exact ⟨toyNorm, toyC, toy_norm, rfl, rfl, subset_refl _, le_rfl,
    by simp [toy_card], fun _ => toy_totalDegree, _, _, _, K, _, Subsingleton.elim _ _, hK, hcm,
    hD, hout, ![1], ![0], hy, hy', hne, fun y'' _ => (hext _ _ hy hy' hne).2 y''⟩

example (h : BootExtractionNonVacuous) : True := by
  obtain ⟨N, Ch, -, -, -, hSC, hd, hc, hdeg, xs, cms, es, K, w, h1, h2, h3, h4, h5, y, y', hy,
    hy', hne, -⟩ := h
  exact (fun _ => trivial) (Extraction.bootExtraction (ZMod 11) N Ch {-1, 0, 1} 1 1 0 1 0 1 2 3 2
    1 (fun _ => X (Sum.inr 0) ^ 2 - X (Sum.inr 0)) hSC hd hc hdeg ![3] ![] ![] 6 xs cms es K w
    h1 h2 h3 h4 h5 y y' hy hy' hne)

/-! ## PGL-Boot on the homogenized accumulator (`HBootSound`) -/

/-- The honest run of DR-001 item 8 satisfies the transcript hypotheses of `HBootSound`. Setting
and input as in `HBootComplete`, with `S ⊆ C`: the honest message `t_j = A w_j`,
`e_j = ∑_i pow_i(β) f_i^h(u, x_j, w_j)`, the quotients of `HBootComplete`, and the openings
`w_j`. -/
def HBootHonestRun : Prop :=
  ∀ (R : Type u) [CommRing R] (N : NormModel R) (Ch : ChallengeSet N) (S : Finset R)
    (κ m mRP n t k d b : ℕ) (A : Matrix (Fin κ) (Fin m) R)
    (f : Fin n → MvPolynomial (Fin mRP ⊕ Fin m) R),
    S ⊆ Ch.C → 1 ≤ Ch.T → (∀ i, eval 0 (f i) = 0) →
    let pw : (Fin t → R) → ℕ → R := fun β i => ∏ l : Fin t, if i.testBit l then β l else 1
    let fh : Fin n → MvPolynomial (Option (Fin mRP ⊕ Fin m)) R := fun i =>
      ∑ l ∈ range (d + 1), X none ^ (d - l) * rename some (homogeneousComponent l (f i))
    let L : ℕ → MvPolynomial (Fin (k + 1)) R :=
      fun j => if j = 0 then Yv R (k + 1) 0 else Yv R (k + 1) j - Yv R (k + 1) (j - 1)
    let D : Fin (k + 1) → R := fun j => ∑ i ∈ range (j + 1), (b : R) ^ i
    let Q : (Fin (k + 1) → Fin (k + 1) → MvPolynomial (Fin (k + 1)) R) → (Fin (k + 1) → R) → R :=
      fun K y => ∑ r, ∑ s, if r ≤ s then eval y (K r s) * (y r * (y s - 1)) else 0
    ∀ (cm : Fin κ → R) (x : Fin mRP → R) (u : R) (β : Fin t → R) (e : R) (w : Fin m → R)
      (xs : Fin (k + 1) → Fin mRP → R) (ws : Fin (k + 1) → Fin m → R),
      A *ᵥ w = cm → ∑ i : Fin n, pw β i * eval (Option.elim' u (Sum.elim x w)) (fh i) = e →
      ∑ j : Fin (k + 1), (b : R) ^ (j : ℕ) • xs j = x →
      ∑ j : Fin (k + 1), (b : R) ^ (j : ℕ) • ws j = w → (∀ j c, N.norm (ws j c) ≤ b - 1) →
      let cms : Fin (k + 1) → Fin κ → R := fun j => A *ᵥ ws j
      let es : Fin (k + 1) → R :=
        fun j => ∑ i : Fin n, pw β i * eval (Option.elim' u (Sum.elim (xs j) (ws j))) (fh i)
      (∀ a ∈ S, ∀ a' ∈ S, a ≠ a' → a - a' ∈ nonZeroDivisors R) ∧
      ∃ K : Fin (k + 1) → Fin (k + 1) → MvPolynomial (Fin (k + 1)) R,
        (∀ r s, r ≤ s → (K r s).totalDegree ≤ d - 2) ∧
        ∑ j : Fin (k + 1), (b : R) ^ (j : ℕ) • cms j = cm ∧
        ∑ j : Fin (k + 1), (b : R) ^ (j : ℕ) * es j = e - Q K D ∧
        (∀ j, A *ᵥ ws j = cms j) ∧
        ∀ y : Fin k → R, (∀ j, y j ∈ S) →
          let c : Fin (k + 1) → R := fun j => eval (Fin.cons 1 y) (L j)
          ∑ i : Fin n, pw β i *
              eval (Option.elim' u (Sum.elim (∑ j, c j • xs j) (∑ j, c j • ws j))) (fh i) =
            Q K (Fin.cons 1 y) + ∑ j, c j * es j

theorem hbootHonestRun : HBootHonestRun.{u} := by
  intro R _ N Ch S κ m mRP n t k d b A f hSC hT hf0 pw fh L D Q cm x u β e w xs ws hA he hxs hws
    hnorm cms es
  obtain ⟨K, hK, hcm, hD, hout⟩ :=
    hbootComplete R N Ch κ m mRP n t k d b A f hT hf0 cm x u β e w xs ws hA he hxs hws hnorm
  exact ⟨sampling_of_subset Ch hSC, K, hK, hcm, hD, fun _ => rfl,
    fun y hy => (hout y fun j => hSC (hy j)).2.2⟩

/-- `HBootSound`'s hypotheses on the toy instance of `BootSoundNonVacuous` with the slack `u = 1`,
so `e = f^h(1, 3) = f(3) = 6`. -/
def HBootSoundNonVacuous : Prop :=
  let S : Finset (ZMod 11) := {-1, 0, 1}
  let d : ℕ := 2
  let b : ZMod 11 := 2
  let f : Fin 1 → MvPolynomial (Fin 0 ⊕ Fin 1) (ZMod 11) :=
    fun _ => X (Sum.inr 0) ^ 2 - X (Sum.inr 0)
  let A : Matrix (Fin 1) (Fin 1) (ZMod 11) := 1
  let cm : Fin 1 → ZMod 11 := ![3]
  let x : Fin 0 → ZMod 11 := ![]
  let u : ZMod 11 := 1
  let β : Fin 0 → ZMod 11 := ![]
  let e : ZMod 11 := 6
  let pw : (Fin 0 → ZMod 11) → ℕ → ZMod 11 :=
    fun β i => ∏ l : Fin 0, if i.testBit l then β l else 1
  let fh : Fin 1 → MvPolynomial (Option (Fin 0 ⊕ Fin 1)) (ZMod 11) := fun i =>
    ∑ l ∈ range (d + 1), X none ^ (d - l) * rename some (homogeneousComponent l (f i))
  let L : ℕ → MvPolynomial (Fin 2) (ZMod 11) :=
    fun j => if j = 0 then Yv (ZMod 11) 2 0 else Yv (ZMod 11) 2 j - Yv (ZMod 11) 2 (j - 1)
  let D : Fin 2 → ZMod 11 := fun j => ∑ i ∈ range (j + 1), b ^ i
  let Q : (Fin 2 → Fin 2 → MvPolynomial (Fin 2) (ZMod 11)) → (Fin 2 → ZMod 11) → ZMod 11 :=
    fun K y => ∑ r, ∑ s, if r ≤ s then eval y (K r s) * (y r * (y s - 1)) else 0
  (∀ a ∈ S, ∀ a' ∈ S, a ≠ a' → a - a' ∈ nonZeroDivisors (ZMod 11)) ∧ 2 ≤ d ∧ d < S.card ∧
    ∃ (xs : Fin 2 → Fin 0 → ZMod 11) (cms : Fin 2 → Fin 1 → ZMod 11) (es : Fin 2 → ZMod 11)
      (K : Fin 2 → Fin 2 → MvPolynomial (Fin 2) (ZMod 11)) (wbar : Fin 2 → Fin 1 → ZMod 11),
      ∑ j : Fin 2, b ^ (j : ℕ) • xs j = x ∧
      (∀ r s, r ≤ s → (K r s).totalDegree ≤ d - 2) ∧
      ∑ j : Fin 2, b ^ (j : ℕ) • cms j = cm ∧
      ∑ j : Fin 2, b ^ (j : ℕ) * es j = e - Q K D ∧
      (∀ j, A *ᵥ wbar j = cms j) ∧
      ∀ y : Fin 1 → ZMod 11, (∀ j, y j ∈ S) →
        let c : Fin 2 → ZMod 11 := fun j => eval (Fin.cons 1 y) (L j)
        ∑ i : Fin 1, pw β i *
            eval (Option.elim' u (Sum.elim (∑ j, c j • xs j) (∑ j, c j • wbar j))) (fh i) =
          Q K (Fin.cons 1 y) + ∑ j, c j * es j

theorem hbootSoundNonVacuous : HBootSoundNonVacuous := by
  obtain ⟨-, K, hK, hcm, hD, hopen, hout⟩ :=
    hbootHonestRun.{0} (ZMod 11) toyNorm toyC {-1, 0, 1} 1 1 0 1 0 1 2 2 1
      (fun _ => X (Sum.inr 0) ^ 2 - X (Sum.inr 0)) (subset_refl _) le_rfl
      (fun _ => by simp) ![3] ![] 1 ![] 6 ![3] (fun _ => ![]) ![![1], ![1]] (Matrix.one_mulVec _)
      (by
        simp only [Fin.sum_univ_one]
        rw [show (∑ l ∈ range (2 + 1), X none ^ (2 - l) *
            rename some (homogeneousComponent l (X (Sum.inr 0) ^ 2 - X (Sum.inr 0) :
              MvPolynomial (Fin 0 ⊕ Fin 1) (ZMod 11)))) = homogenize 2 _ from rfl,
          eval_homogenize_one toy_totalDegree, toy_eval]
        decide)
      (Subsingleton.elim _ _) (by funext i; fin_cases i; simp; decide) (by decide)
  exact ⟨toy_sampling _, le_rfl, by simp [toy_card], _, _, _, K, _, Subsingleton.elim _ _, hK,
    hcm, hD, hopen, hout⟩

example (h : HBootSoundNonVacuous) : True := by
  obtain ⟨hS, hd, hc, xs, cms, es, K, wbar, h1, h2, h3, h4, h5, h6⟩ := h
  exact (fun _ => trivial) (hbootSound (ZMod 11) {-1, 0, 1} 1 1 0 1 0 1 2 2 1
    (fun _ => X (Sum.inr 0) ^ 2 - X (Sum.inr 0)) hS hd hc ![3] ![] 1 ![] 6 xs cms es K wbar
    h1 h2 h3 h4 h5 h6)

/-! ## DR-001's fold (`HFoldSound`, `HFoldExtraction`) -/

/-- The honest run of DR-001's fold satisfies the transcript hypotheses of `HFoldSound` and of
`HFoldExtraction`. Setting and input as in `HFoldComplete`, with `S ⊆ C`. The honest prover
sends `F(δ)`, the coefficients of `F_δ(X) = ∑_i pow_i(β + X δ⃗) f_i^h(u, x_0, w_0)`, and
`G(δ, α)`; it opens with the input witnesses `w_j` and outputs `w*(c) = w_0 + ∑_j c_j w_j`.
Claim: `S` is a sampling set; `G(δ, α)` passes the three checks at every `δ, α ∈ S`; at every
`δ, α ∈ S` and `c ∈ S^k` the output witness opens `t*`, has norm at most `γ + kTB` and satisfies
the output equation, which with the openings `w_j` is `HFoldSound`'s; and for every rewinding
choice of `HFoldExtraction` the extractor returns `w_0, …, w_k` and every collision `v` is `0`. -/
def HFoldHonestRun : Prop :=
  ∀ (R : Type u) [CommRing R] (N : NormModel R) (Ch : ChallengeSet N) (S : Finset R)
    (κ m mRP n t k d γ B : ℕ) (A : Matrix (Fin κ) (Fin m) R)
    (f : Fin n → MvPolynomial (Fin mRP ⊕ Fin m) R),
    S ⊆ Ch.C → (∀ i, (f i).totalDegree ≤ d) →
    let pw : (Fin t → R) → ℕ → R := fun β i => ∏ l : Fin t, if i.testBit l then β l else 1
    let fh : Fin n → MvPolynomial (Option (Fin mRP ⊕ Fin m)) R := fun i =>
      ∑ l ∈ range (d + 1), X none ^ (d - l) * rename some (homogeneousComponent l (f i))
    ∀ (cms : Fin (k + 1) → Fin κ → R) (xs : Fin (k + 1) → Fin mRP → R) (u : R) (β : Fin t → R)
      (e : R) (ws : Fin (k + 1) → Fin m → R),
      (∀ j, A *ᵥ ws j = cms j) → (∀ c, N.norm (ws 0 c) ≤ γ) →
      ∑ i : Fin n, pw β i * eval (Option.elim' u (Sum.elim (xs 0) (ws 0))) (fh i) = e →
      (∀ j : Fin k, (∀ c, N.norm (ws j.succ c) ≤ B) ∧
        ∀ i, eval (Sum.elim (xs j.succ) (ws j.succ)) (f i) = 0) →
      let Fp : R → Polynomial R := fun δ => ∑ i : Fin n,
        (∏ l : Fin t, if (i : ℕ).testBit l then
          Polynomial.C (β l) + Polynomial.X * Polynomial.C (δ ^ 2 ^ (l : ℕ)) else 1) *
        Polynomial.C (eval (Option.elim' u (Sum.elim (xs 0) (ws 0))) (fh i))
      let F : R → Fin t → R := fun δ i => (Fp δ).coeff ((i : ℕ) + 1)
      let G : R → R → MvPolynomial (Fin k) R := fun δ α =>
        aeval (Option.elim' (C u + ∑ j : Fin k, X j) fun v =>
            C (Sum.elim (xs 0) (ws 0) v) +
              ∑ j : Fin k, X j * C (Sum.elim (xs j.succ) (ws j.succ) v))
          (∑ i : Fin n, C (pw (fun l => β l + α * δ ^ 2 ^ (l : ℕ)) i) * fh i) -
          C ((Fp δ).eval α)
      let w : R → R → (Fin k → R) → Fin m → R := fun _ _ c => ws 0 + ∑ j, c j • ws j.succ
      (∀ a ∈ S, ∀ a' ∈ S, a ≠ a' → a - a' ∈ nonZeroDivisors R) ∧
      (∀ δ ∈ S, ∀ α ∈ S, (G δ α).totalDegree ≤ d ∧ (G δ α).coeff 0 = 0 ∧
        ∀ j, (G δ α).coeff (Finsupp.single j d) = 0) ∧
      (∀ δ ∈ S, ∀ α ∈ S, ∀ c : Fin k → R, (∀ j, c j ∈ S) →
        A *ᵥ w δ α c = cms 0 + ∑ j, c j • cms j.succ ∧
          (∀ i, N.norm (w δ α c i) ≤ γ + k * Ch.T * B) ∧
          ∑ i : Fin n, pw (fun l => β l + α * δ ^ 2 ^ (l : ℕ)) i *
              eval (Option.elim' (u + ∑ j, c j) (Sum.elim (xs 0 + ∑ j, c j • xs j.succ)
                (w δ α c))) (fh i) =
            e + ∑ i : Fin t, F δ i * α ^ ((i : ℕ) + 1) + eval c (G δ α)) ∧
      ∀ δ₀ ∈ S, ∀ α₀ ∈ S, ∀ c c' : Fin k → R, (∀ j, c j ∈ S) → (∀ j, c' j ∈ S) →
        (∀ j, c j ≠ c' j) →
        let z : Fin k → R := fun j => c j - c' j
        let wbar : Fin k → Fin m → R := fun j =>
          Ring.inverse (z j) • (w δ₀ α₀ c - w δ₀ α₀ (Function.update c j (c' j)))
        let wbar0 : Fin m → R := w δ₀ α₀ c - ∑ j, c j • wbar j
        let s : R := ∏ j, z j
        let v : R → R → (Fin k → R) → Fin m → R := fun δ α c'' =>
          s • (w δ α c'' - (wbar0 + ∑ j, c'' j • wbar j))
        (∀ j, wbar j = ws j.succ) ∧ wbar0 = ws 0 ∧ ∀ δ α c'', v δ α c'' = 0

theorem hfoldHonestRun : HFoldHonestRun.{u} := by
  intro R _ N Ch S κ m mRP n t k d γ B A f hSC hdeg pw fh cms xs u β e ws hA hn0 he hfresh Fp F
    G w
  have hc := hfoldComplete R N Ch κ m mRP n t k d γ B A f hdeg cms xs u β e ws hA hn0 he hfresh
  refine ⟨sampling_of_subset Ch hSC, fun δ _ α _ => ?_, fun δ _ α _ c hcS =>
    ((hc δ).2.2 α).2.2.2 c fun j => hSC (hcS j), fun δ₀ _ α₀ _ c c' hcS hcS' hne => ?_⟩
  · obtain ⟨h1, h2, h3, -⟩ := (hc δ).2.2 α
    exact ⟨h1, h2, h3⟩
  intro z wbar wbar0 s v
  obtain ⟨hwbar, hw0⟩ := Extraction.rewindExtractHonest R m k ws c c' fun j =>
    Ch.isUnit_sub _ (hSC (hcS j)) _ (hSC (hcS' j)) (hne j)
  have hwbar' : ∀ j, wbar j = ws j.succ := hwbar
  have hw0' : wbar0 = ws 0 := hw0
  refine ⟨hwbar', hw0', fun δ α c'' => ?_⟩
  show s • (w δ α c'' - (wbar0 + ∑ j, c'' j • wbar j)) = 0
  simp only [hwbar', hw0']
  exact smul_eq_zero_of_right s (sub_self _)

/-- `HFoldSound`'s hypotheses on the toy instance with `t = 0` and `n = 1`: the accumulator
`t_0 = 2` with `u = 1`, `β = ()` and `e = f^h(1, 2) = f(2) = 2`, and the fresh commitment
`t_1 = 1`, whose opening `1` satisfies `f`. Some messages `F(δ)`, `G(δ, α)` and openings `w̄_j`
satisfy all of them. On the same instance with `t_1 = −1`, which opens only to a witness that
violates `f`, no prover passes DR-001's verifier at every challenge (`HFoldRejectsCheat`). -/
def HFoldSoundNonVacuous : Prop :=
  let S : Finset (ZMod 11) := {-1, 0, 1}
  let d : ℕ := 2
  let f : Fin 1 → MvPolynomial (Fin 0 ⊕ Fin 1) (ZMod 11) :=
    fun _ => X (Sum.inr 0) ^ 2 - X (Sum.inr 0)
  let A : Matrix (Fin 1) (Fin 1) (ZMod 11) := 1
  let cms : Fin 2 → Fin 1 → ZMod 11 := ![![2], ![1]]
  let xs : Fin 2 → Fin 0 → ZMod 11 := fun _ => ![]
  let u : ZMod 11 := 1
  let β : Fin 0 → ZMod 11 := ![]
  let e : ZMod 11 := 2
  let pw : (Fin 0 → ZMod 11) → ℕ → ZMod 11 :=
    fun β i => ∏ l : Fin 0, if i.testBit l then β l else 1
  let fh : Fin 1 → MvPolynomial (Option (Fin 0 ⊕ Fin 1)) (ZMod 11) := fun i =>
    ∑ l ∈ range (d + 1), X none ^ (d - l) * rename some (homogeneousComponent l (f i))
  (∀ a ∈ S, ∀ a' ∈ S, a ≠ a' → a - a' ∈ nonZeroDivisors (ZMod 11)) ∧ 1 ≤ d ∧ d < S.card ∧
    2 ^ 0 - 1 < S.card ∧ 1 ≤ 2 ^ 0 ∧ (∀ i, (f i).totalDegree ≤ d) ∧
    ∃ (F : ZMod 11 → Fin 0 → ZMod 11) (G : ZMod 11 → ZMod 11 → MvPolynomial (Fin 1) (ZMod 11))
      (wbar : Fin 2 → Fin 1 → ZMod 11),
      (∀ j, A *ᵥ wbar j = cms j) ∧
      (∀ δ ∈ S, ∀ α ∈ S, (G δ α).totalDegree ≤ d ∧ (G δ α).coeff 0 = 0 ∧
        ∀ j, (G δ α).coeff (Finsupp.single j d) = 0) ∧
      ∀ δ ∈ S, ∀ α ∈ S, ∀ c : Fin 1 → ZMod 11, (∀ j, c j ∈ S) →
        let w : Fin 1 → ZMod 11 := wbar 0 + ∑ j, c j • wbar j.succ
        let x : Fin 0 → ZMod 11 := xs 0 + ∑ j, c j • xs j.succ
        ∑ i : Fin 1, pw (fun l => β l + α * δ ^ 2 ^ (l : ℕ)) i *
            eval (Option.elim' (u + ∑ j, c j) (Sum.elim x w)) (fh i) =
          e + ∑ i : Fin 0, F δ i * α ^ ((i : ℕ) + 1) + eval c (G δ α)

/-- The accumulator equation of the toy fold input: `f^h(1, 2) = f(2) = 2`. -/
theorem toy_hacc :
    ∑ i : Fin 1, (∏ l : Fin 0, if (i : ℕ).testBit l then (![] : Fin 0 → ZMod 11) l else 1) *
      eval (Option.elim' 1 (Sum.elim ![] ![2]))
        (∑ l ∈ range (2 + 1), X none ^ (2 - l) * rename some (homogeneousComponent l
          (X (Sum.inr 0) ^ 2 - X (Sum.inr 0) : MvPolynomial (Fin 0 ⊕ Fin 1) (ZMod 11)))) = 2 := by
  simp only [Fin.sum_univ_one]
  rw [show (∑ l ∈ range (2 + 1), X none ^ (2 - l) *
      rename some (homogeneousComponent l (X (Sum.inr 0) ^ 2 - X (Sum.inr 0) :
        MvPolynomial (Fin 0 ⊕ Fin 1) (ZMod 11)))) = homogenize 2 _ from rfl,
    eval_homogenize_one toy_totalDegree, toy_eval]
  decide

theorem hfoldSoundNonVacuous : HFoldSoundNonVacuous := by
  obtain ⟨-, hchk, hacc, -⟩ :=
    hfoldHonestRun.{0} (ZMod 11) toyNorm toyC {-1, 0, 1} 1 1 0 1 0 1 2 2 1 1
      (fun _ => X (Sum.inr 0) ^ 2 - X (Sum.inr 0)) (subset_refl _) (fun _ => toy_totalDegree)
      ![![2], ![1]] (fun _ => ![]) 1 ![] 2 ![![2], ![1]] (fun _ => Matrix.one_mulVec _) (by decide)
      toy_hacc
      (fun j => by fin_cases j; exact ⟨by decide, fun i => by rw [toy_eval]; decide⟩)
  exact ⟨toy_sampling _, by decide, by simp [toy_card], by simp [toy_card], le_rfl,
    fun _ => toy_totalDegree, _, _, ![![2], ![1]], fun _ => Matrix.one_mulVec _, hchk,
    fun δ hδ α hα c hc => (hacc δ hδ α hα c hc).2.2⟩

example (h : HFoldSoundNonVacuous) : True := by
  obtain ⟨hS, hd, hc, hct, hn, hdeg, F, G, wbar, h1, h2, h3⟩ := h
  exact (fun _ => trivial) (hfoldSound (ZMod 11) {-1, 0, 1} 1 1 0 1 0 1 2 1
    (fun _ => X (Sum.inr 0) ^ 2 - X (Sum.inr 0)) hS hd hc hct hn hdeg ![![2], ![1]]
    (fun _ => ![]) 1 ![] 2 F G wbar h1 h2 h3)

/-- `HFoldExtraction`'s hypotheses on the toy instance of `HFoldSoundNonVacuous`, with the output
bound `γ = γ_0 + kTB = 3` for `γ_0 = 2` and `B = 1`, together with its inner hypothesis: at some
rewinding choice `δ_0, α_0, c, c'`, every collision vector `v` of the grid is `0`. The norm model
is the centred absolute value and `C = S`. -/
def HFoldExtractionNonVacuous : Prop :=
  let S : Finset (ZMod 11) := {-1, 0, 1}
  let d : ℕ := 2
  let γ : ℕ := 3
  let f : Fin 1 → MvPolynomial (Fin 0 ⊕ Fin 1) (ZMod 11) :=
    fun _ => X (Sum.inr 0) ^ 2 - X (Sum.inr 0)
  let A : Matrix (Fin 1) (Fin 1) (ZMod 11) := 1
  let cms : Fin 2 → Fin 1 → ZMod 11 := ![![2], ![1]]
  let xs : Fin 2 → Fin 0 → ZMod 11 := fun _ => ![]
  let u : ZMod 11 := 1
  let β : Fin 0 → ZMod 11 := ![]
  let e : ZMod 11 := 2
  let pw : (Fin 0 → ZMod 11) → ℕ → ZMod 11 :=
    fun β i => ∏ l : Fin 0, if i.testBit l then β l else 1
  let fh : Fin 1 → MvPolynomial (Option (Fin 0 ⊕ Fin 1)) (ZMod 11) := fun i =>
    ∑ l ∈ range (d + 1), X none ^ (d - l) * rename some (homogeneousComponent l (f i))
  ∃ (N : NormModel (ZMod 11)) (Ch : ChallengeSet N),
    (∀ a, N.norm a = a.valMinAbs.natAbs ∧ N.opNorm a = a.valMinAbs.natAbs) ∧ Ch.C = S ∧
    Ch.T = 1 ∧ S ⊆ Ch.C ∧ 1 ≤ d ∧ d < S.card ∧ 2 ^ 0 - 1 < S.card ∧ 1 ≤ 2 ^ 0 ∧
    (∀ i, (f i).totalDegree ≤ d) ∧
    ∃ (F : ZMod 11 → Fin 0 → ZMod 11) (G : ZMod 11 → ZMod 11 → MvPolynomial (Fin 1) (ZMod 11))
      (w : ZMod 11 → ZMod 11 → (Fin 1 → ZMod 11) → Fin 1 → ZMod 11),
      (∀ δ ∈ S, ∀ α ∈ S, ∀ c : Fin 1 → ZMod 11, (∀ j, c j ∈ S) →
        (G δ α).totalDegree ≤ d ∧ (G δ α).coeff 0 = 0 ∧
          (∀ j, (G δ α).coeff (Finsupp.single j d) = 0) ∧
          A *ᵥ w δ α c = cms 0 + ∑ j, c j • cms j.succ ∧ (∀ i, N.norm (w δ α c i) ≤ γ) ∧
          ∑ i : Fin 1, pw (fun l => β l + α * δ ^ 2 ^ (l : ℕ)) i *
              eval (Option.elim' (u + ∑ j, c j) (Sum.elim (xs 0 + ∑ j, c j • xs j.succ)
                (w δ α c))) (fh i) =
            e + ∑ i : Fin 0, F δ i * α ^ ((i : ℕ) + 1) + eval c (G δ α)) ∧
      ∃ δ₀ ∈ S, ∃ α₀ ∈ S, ∃ c c' : Fin 1 → ZMod 11, (∀ j, c j ∈ S) ∧ (∀ j, c' j ∈ S) ∧
        (∀ j, c j ≠ c' j) ∧
        let z : Fin 1 → ZMod 11 := fun j => c j - c' j
        let wbar : Fin 1 → Fin 1 → ZMod 11 := fun j =>
          Ring.inverse (z j) • (w δ₀ α₀ c - w δ₀ α₀ (Function.update c j (c' j)))
        let wbar0 : Fin 1 → ZMod 11 := w δ₀ α₀ c - ∑ j, c j • wbar j
        let s : ZMod 11 := ∏ j, z j
        let v : ZMod 11 → ZMod 11 → (Fin 1 → ZMod 11) → Fin 1 → ZMod 11 := fun δ α c'' =>
          s • (w δ α c'' - (wbar0 + ∑ j, c'' j • wbar j))
        ∀ δ ∈ S, ∀ α ∈ S, ∀ c'' : Fin 1 → ZMod 11, (∀ j, c'' j ∈ S) → v δ α c'' = 0

theorem hfoldExtractionNonVacuous : HFoldExtractionNonVacuous := by
  obtain ⟨-, hchk, hacc, hext⟩ :=
    hfoldHonestRun.{0} (ZMod 11) toyNorm toyC {-1, 0, 1} 1 1 0 1 0 1 2 2 1 1
      (fun _ => X (Sum.inr 0) ^ 2 - X (Sum.inr 0)) (subset_refl _) (fun _ => toy_totalDegree)
      ![![2], ![1]] (fun _ => ![]) 1 ![] 2 ![![2], ![1]] (fun _ => Matrix.one_mulVec _) (by decide)
      toy_hacc
      (fun j => by fin_cases j; exact ⟨by decide, fun i => by rw [toy_eval]; decide⟩)
  have h0 : (0 : ZMod 11) ∈ ({-1, 0, 1} : Finset (ZMod 11)) := by decide
  have hy : ∀ j : Fin 1, (![1] : Fin 1 → ZMod 11) j ∈ ({-1, 0, 1} : Finset (ZMod 11)) := by
    decide
  have hy' : ∀ j : Fin 1, (![0] : Fin 1 → ZMod 11) j ∈ ({-1, 0, 1} : Finset (ZMod 11)) := by
    decide
  have hne : ∀ j : Fin 1, (![1] : Fin 1 → ZMod 11) j ≠ ![0] j := by decide
  exact ⟨toyNorm, toyC, toy_norm, rfl, rfl, subset_refl _, by decide,
    by simp [toy_card], by simp [toy_card], le_rfl, fun _ => toy_totalDegree, _, _, _,
    fun δ hδ α hα c hc => ⟨(hchk δ hδ α hα).1, (hchk δ hδ α hα).2.1, (hchk δ hδ α hα).2.2,
      hacc δ hδ α hα c hc⟩,
    0, h0, 0, h0, ![1], ![0], hy, hy', hne,
    fun δ _ α _ c'' _ => (hext 0 h0 0 h0 _ _ hy hy' hne).2.2 δ α c''⟩

example (h : HFoldExtractionNonVacuous) : True := by
  obtain ⟨N, Ch, -, -, -, hSC, hd, hc, hct, hn, hdeg, F, G, w, h1, δ₀, hδ₀, α₀, hα₀, c, c', hcS,
    hcS', hne, -⟩ := h
  exact (fun _ => trivial) (Extraction.hfoldExtraction (ZMod 11) N Ch {-1, 0, 1} 1 1 0 1 0 1 2 3
    1 (fun _ => X (Sum.inr 0) ^ 2 - X (Sum.inr 0)) hSC hd hc hct hn hdeg ![![2], ![1]]
    (fun _ => ![]) 1 ![] 2 F G w h1 δ₀ hδ₀ α₀ hα₀ c c' hcS hcS' hne)

/-! ## The commitment half of PGL-Fold (`FoldCommitmentExtraction`) -/

/-- The honest fold of Figure 2 satisfies the hypothesis of `FoldCommitmentExtraction`. Let
`A w_j = t_j` with `‖w_0‖ ≤ γ` and `‖w_j‖ ≤ B` for `j ≥ 1`, and `S ⊆ C`. The honest output
witness `w*(δ, α, y) = ∑_j L_j(1, y) w_j` opens `∑_j L_j(1, y) t_j` and has norm at most
`γ + (2kT + 1)B` at every `δ, α ∈ S` and `y ∈ S^k` (`FoldComplete` with no constraint rows). For
every rewinding choice the extractor returns `w_0, …, w_k`, and every collision `v` is `0`. -/
def FoldCommitmentHonestRun : Prop :=
  ∀ (R : Type u) [CommRing R] (N : NormModel R) (Ch : ChallengeSet N) (S : Finset R)
    (κ m k γ B : ℕ) (A : Matrix (Fin κ) (Fin m) R),
    S ⊆ Ch.C →
    let L : ℕ → MvPolynomial (Fin (k + 1)) R :=
      fun j => if j = 0 then Yv R (k + 1) 0 else Yv R (k + 1) j - Yv R (k + 1) (j - 1)
    ∀ (cms : Fin (k + 1) → Fin κ → R) (ws : Fin (k + 1) → Fin m → R),
      (∀ j, A *ᵥ ws j = cms j) → (∀ c, N.norm (ws 0 c) ≤ γ) →
      (∀ j : Fin k, ∀ c, N.norm (ws j.succ c) ≤ B) →
      let w : R → R → (Fin k → R) → Fin m → R := fun _ _ y =>
        ∑ j : Fin (k + 1), eval (Fin.cons 1 y) (L j) • ws j
      (∀ δ ∈ S, ∀ α ∈ S, ∀ y : Fin k → R, (∀ j, y j ∈ S) →
        A *ᵥ w δ α y = ∑ j : Fin (k + 1), eval (Fin.cons 1 y) (L j) • cms j ∧
          ∀ i, N.norm (w δ α y i) ≤ γ + (2 * k * Ch.T + 1) * B) ∧
      ∀ δ₀ ∈ S, ∀ α₀ ∈ S, ∀ y y' : Fin k → R, (∀ j, y j ∈ S) → (∀ j, y' j ∈ S) →
        (∀ j, y j ≠ y' j) →
        let z : Fin k → R := fun i => y i - y' i
        let Δ : Fin k → Fin m → R := fun i =>
          Ring.inverse (z i) • (w δ₀ α₀ y - w δ₀ α₀ (Function.update y i (y' i)))
        let wbar : Fin (k + 1) → Fin m → R :=
          Fin.cons (w δ₀ α₀ y - ∑ j : Fin k, eval (Fin.cons 1 y) (L ((j : ℕ) + 1)) •
              ∑ i ∈ univ.filter (j ≤ ·), Δ i)
            fun j => ∑ i ∈ univ.filter (j ≤ ·), Δ i
        let s0 : R := ∏ i, z i
        let v : R → R → (Fin k → R) → Fin m → R := fun δ α y'' =>
          s0 • (w δ α y'' - ∑ j : Fin (k + 1), eval (Fin.cons 1 y'') (L j) • wbar j)
        wbar = ws ∧ ∀ δ α y'', v δ α y'' = 0

theorem foldCommitmentHonestRun : FoldCommitmentHonestRun.{u} := by
  intro R _ N Ch S κ m k γ B A hSC L cms ws hA hn0 hnB w
  refine ⟨fun δ _ α _ y hy => ?_, fun δ₀ _ α₀ _ y y' hy hy' hne => ?_⟩
  · obtain ⟨K, -, hK⟩ := (foldComplete R N Ch κ m 0 0 0 k 0 γ B A Fin.elim0 (fun i => i.elim0)
      (fun i => i.elim0) cms (fun _ => ![]) ![] 0 ws hA hn0 (Fin.sum_univ_zero _)
      (fun j => ⟨hnB j, fun i => i.elim0⟩) δ).2.2 α
    exact ⟨(hK y fun j => hSC (hy j)).1, (hK y fun j => hSC (hy j)).2.1⟩
  intro z Δ wbar s0 v
  have hw : wbar = ws := Extraction.bootExtractHonest R m k ws y y' fun i =>
    Ch.isUnit_sub _ (hSC (hy i)) _ (hSC (hy' i)) (hne i)
  refine ⟨hw, fun δ α y'' => ?_⟩
  show s0 • (w δ α y'' - ∑ j : Fin (k + 1), eval (Fin.cons 1 y'') (L j) • wbar j) = 0
  rw [hw]
  exact smul_eq_zero_of_right s0 (sub_self _)

/-- `FoldCommitmentExtraction`'s hypotheses on the toy instance: commitments `t_0 = 2` and
`t_1 = 1`, the output bound `γ = 2 + (2kT + 1) · 1 = 5`, and the inner hypothesis at some
rewinding choice: every collision vector `v` of the grid is `0`. -/
def FoldCommitmentExtractionNonVacuous : Prop :=
  let S : Finset (ZMod 11) := {-1, 0, 1}
  let γ : ℕ := 5
  let A : Matrix (Fin 1) (Fin 1) (ZMod 11) := 1
  let cms : Fin 2 → Fin 1 → ZMod 11 := ![![2], ![1]]
  let L : ℕ → MvPolynomial (Fin 2) (ZMod 11) :=
    fun j => if j = 0 then Yv (ZMod 11) 2 0 else Yv (ZMod 11) 2 j - Yv (ZMod 11) 2 (j - 1)
  ∃ (N : NormModel (ZMod 11)) (Ch : ChallengeSet N),
    (∀ a, N.norm a = a.valMinAbs.natAbs ∧ N.opNorm a = a.valMinAbs.natAbs) ∧ Ch.C = S ∧
    Ch.T = 1 ∧ S ⊆ Ch.C ∧
    ∃ w : ZMod 11 → ZMod 11 → (Fin 1 → ZMod 11) → Fin 1 → ZMod 11,
      (∀ δ ∈ S, ∀ α ∈ S, ∀ y : Fin 1 → ZMod 11, (∀ j, y j ∈ S) →
        A *ᵥ w δ α y = ∑ j : Fin 2, eval (Fin.cons 1 y) (L j) • cms j ∧
          ∀ i, N.norm (w δ α y i) ≤ γ) ∧
      ∃ δ₀ ∈ S, ∃ α₀ ∈ S, ∃ y y' : Fin 1 → ZMod 11, (∀ j, y j ∈ S) ∧ (∀ j, y' j ∈ S) ∧
        (∀ j, y j ≠ y' j) ∧
        let z : Fin 1 → ZMod 11 := fun i => y i - y' i
        let Δ : Fin 1 → Fin 1 → ZMod 11 := fun i =>
          Ring.inverse (z i) • (w δ₀ α₀ y - w δ₀ α₀ (Function.update y i (y' i)))
        let wbar : Fin 2 → Fin 1 → ZMod 11 :=
          Fin.cons (w δ₀ α₀ y - ∑ j : Fin 1, eval (Fin.cons 1 y) (L ((j : ℕ) + 1)) •
              ∑ i ∈ univ.filter (j ≤ ·), Δ i)
            fun j => ∑ i ∈ univ.filter (j ≤ ·), Δ i
        let s0 : ZMod 11 := ∏ i, z i
        let v : ZMod 11 → ZMod 11 → (Fin 1 → ZMod 11) → Fin 1 → ZMod 11 := fun δ α y'' =>
          s0 • (w δ α y'' - ∑ j : Fin 2, eval (Fin.cons 1 y'') (L j) • wbar j)
        ∀ δ ∈ S, ∀ α ∈ S, ∀ y'' : Fin 1 → ZMod 11, (∀ j, y'' j ∈ S) → v δ α y'' = 0

theorem foldCommitmentExtractionNonVacuous : FoldCommitmentExtractionNonVacuous := by
  obtain ⟨hacc, hext⟩ := foldCommitmentHonestRun.{0} (ZMod 11) toyNorm toyC {-1, 0, 1} 1 1 1 2 1
    1 (subset_refl _) ![![2], ![1]] ![![2], ![1]] (fun _ => Matrix.one_mulVec _) (by decide)
    (by decide)
  have h0 : (0 : ZMod 11) ∈ ({-1, 0, 1} : Finset (ZMod 11)) := by decide
  have hy : ∀ j : Fin 1, (![1] : Fin 1 → ZMod 11) j ∈ ({-1, 0, 1} : Finset (ZMod 11)) := by
    decide
  have hy' : ∀ j : Fin 1, (![0] : Fin 1 → ZMod 11) j ∈ ({-1, 0, 1} : Finset (ZMod 11)) := by
    decide
  have hne : ∀ j : Fin 1, (![1] : Fin 1 → ZMod 11) j ≠ ![0] j := by decide
  exact ⟨toyNorm, toyC, toy_norm, rfl, rfl, subset_refl _, _,
    hacc, 0, h0, 0, h0, ![1], ![0], hy, hy', hne,
    fun δ _ α _ y'' _ => (hext 0 h0 0 h0 _ _ hy hy' hne).2 δ α y''⟩

example (h : FoldCommitmentExtractionNonVacuous) : True := by
  obtain ⟨N, Ch, -, -, -, hSC, w, h1, δ₀, hδ₀, α₀, hα₀, y, y', hy, hy', hne, -⟩ := h
  exact (fun _ => trivial) (Extraction.foldCommitmentExtraction (ZMod 11) N Ch {-1, 0, 1} 1 1 1 5
    1 hSC ![![2], ![1]] w h1 δ₀ hδ₀ α₀ hα₀ y y' hy hy' hne)

/-! ## The sumcheck (`SumcheckSound`) -/

/-- The honest sumcheck prover satisfies the hypothesis of `SumcheckSound` on every challenge
path, not only on `S^ℓ`. Let `Q` have degree at most `D` in each variable. The honest round-`i`
message, a function of the earlier challenges `p = (r_0, …, r_{i−1})`, is
`g_i(X) = ∑_x Q(p_0, …, p_{i−1}, X, x_{i+1}, …, x_{ℓ−1})` over the bit strings `x` with
`x_0 = … = x_i = 0`, and the claim is `∑_x Q(x)`. -/
def SumcheckHonestRun : Prop :=
  ∀ (R : Type u) [CommRing R] (ℓ D : ℕ) (Q : MvPolynomial (Fin ℓ) R),
    (∀ i, Q.degreeOf i ≤ D) →
    let c : R := ∑ x : Fin ℓ → Bool, eval (fun j => if x j then 1 else 0) Q
    let P : (i : Fin ℓ) → (Fin i → R) → Polynomial R := fun i p =>
      ∑ x ∈ univ.filter (fun x : Fin ℓ → Bool => ∀ j, j ≤ i → x j = false),
        aeval (fun j => if h : j < i then Polynomial.C (p ⟨j, h⟩) else if j = i then Polynomial.X
          else Polynomial.C (if x j then 1 else 0)) Q
    ∀ r : Fin ℓ → R,
      let g : Fin ℓ → Polynomial R := fun i => P i (Fin.take i i.isLt.le r)
      let v : Fin (ℓ + 1) → R := Fin.cons c fun i => (g i).eval (r i)
      (∀ i, (g i).natDegree ≤ D ∧ (g i).eval 0 + (g i).eval 1 = v i.castSucc) ∧
        v (Fin.last ℓ) = eval r Q

theorem sumcheckHonestRun : SumcheckHonestRun.{u} := by
  intro R _ ℓ D Q hQ c P r
  exact RangeProof.sumcheckComplete R ℓ D Q hQ r

/-- `SumcheckSound`'s hypotheses for `Q = X_0 X_1` over `ZMod 11`, with `ℓ = 2` rounds, `D = 1`
and `S = {−1, 0, 1}`: some claim `c` and prover pass every path of `S^2`. -/
def SumcheckSoundNonVacuous : Prop :=
  let S : Finset (ZMod 11) := {-1, 0, 1}
  let D : ℕ := 1
  let Q : MvPolynomial (Fin 2) (ZMod 11) := X 0 * X 1
  (∀ a ∈ S, ∀ a' ∈ S, a ≠ a' → a - a' ∈ nonZeroDivisors (ZMod 11)) ∧ D < S.card ∧
    (∀ i, Q.degreeOf i ≤ D) ∧
    ∃ (c : ZMod 11) (P : (i : Fin 2) → (Fin i → ZMod 11) → Polynomial (ZMod 11)),
      ∀ r : Fin 2 → ZMod 11, (∀ i, r i ∈ S) →
        let g : Fin 2 → Polynomial (ZMod 11) := fun i => P i (Fin.take i i.isLt.le r)
        let v : Fin (2 + 1) → ZMod 11 := Fin.cons c fun i => (g i).eval (r i)
        (∀ i, (g i).natDegree ≤ D ∧ (g i).eval 0 + (g i).eval 1 = v i.castSucc) ∧
          v (Fin.last 2) = eval r Q

theorem toy_degreeOf : ∀ i, (X 0 * X 1 : MvPolynomial (Fin 2) (ZMod 11)).degreeOf i ≤ 1 := by
  intro i
  refine (degreeOf_mul_le _ _ _).trans ?_
  rw [degreeOf_X, degreeOf_X]
  fin_cases i <;> simp

theorem sumcheckSoundNonVacuous : SumcheckSoundNonVacuous :=
  ⟨toy_sampling _, by simp [toy_card], toy_degreeOf,
    ∑ x : Fin 2 → Bool, eval (fun j => if x j then 1 else 0) (X 0 * X 1), fun i p =>
      ∑ x ∈ univ.filter (fun x : Fin 2 → Bool => ∀ j, j ≤ i → x j = false),
        aeval (fun j => if h : j < i then Polynomial.C (p ⟨j, h⟩) else if j = i then Polynomial.X
          else Polynomial.C (if x j then 1 else 0)) (X 0 * X 1 : MvPolynomial (Fin 2) (ZMod 11)),
    fun r _ => sumcheckHonestRun.{0} (ZMod 11) 2 1 (X 0 * X 1) toy_degreeOf r⟩

example (h : SumcheckSoundNonVacuous) : True := by
  obtain ⟨hS, hc, hQ, c, P, h⟩ := h
  exact (fun _ => trivial) (RangeProof.sumcheckSound (ZMod 11) {-1, 0, 1} 2 1 (X 0 * X 1)
    c P hS hc hQ h)

/-! ## Π_NC (`NCSound`, `NCSoundZMod`) and the Neo embedding (`NCRingSound`) -/

/-- The honest Π_NC prover satisfies the hypothesis of `NCSound` on every path, not only on
`S^ℓ × S × S^ℓ`. For witnesses with every coordinate in `{−b+1, …, b−1}`, some prover (the honest
sumcheck prover for `Q = eq(X, α) · NC(X)` of `NCComplete`) with the true claims
`y'_i = w̃_i(r')` passes every round check and step 4's check. -/
def NCHonestRun : Prop :=
  ∀ (K E : Type u) [Field K] [Field E] [Algebra K E] (ℓ k b : ℕ)
    (w : Fin k → (Fin ℓ → Bool) → K),
    (∀ i x, ∃ a ∈ Ioo (-(b : ℤ)) b, w i x = a) →
    ∃ (g : (Fin ℓ → E) → E → (i : Fin ℓ) → (Fin i → E) → Polynomial E)
      (y : (Fin ℓ → E) → E → (Fin ℓ → E) → Fin k → E),
      ∀ (α : Fin ℓ → E) (γ : E) (r : Fin ℓ → E),
        let gs : Fin ℓ → Polynomial E := fun i => g α γ i (Fin.take i i.isLt.le r)
        let c : Fin (ℓ + 1) → E := Fin.cons 0 fun i => (gs i).eval (r i)
        ((∀ i, (gs i).natDegree ≤ 2 * b ∧ (gs i).eval 0 + (gs i).eval 1 = c i.castSucc) ∧
          c (Fin.last ℓ) = (∏ j, (α j * r j + (1 - α j) * (1 - r j))) *
            ∑ i : Fin k, γ ^ (i : ℕ) * ∏ a ∈ Ioo (-(b : ℤ)) b, (y α γ r i - a)) ∧
        ∀ i, y α γ r i =
          ∑ x : Fin ℓ → Bool, algebraMap K E (w i x) * ∏ j, (if x j then r j else 1 - r j)

theorem ncHonestRun : NCHonestRun.{u} := by
  intro K E _ _ _ ℓ k b w hw
  refine ⟨fun α γ => RoK.honest (ncQ b α γ w), fun _ _ r i => eval r (mle (w i)),
    fun α γ r => ?_⟩
  obtain ⟨hacc, -⟩ := nc_complete (E := E) (com := fun _ => ()) (t := fun _ => ())
    (fun i => ⟨rfl, hw i⟩) α γ r
  exact ⟨hacc, fun i => eval_mle _ _⟩

/-- `NCSound`'s hypotheses with `K = E = ZMod 11`, `S = {−2, …, 2}`, `ℓ = k = 1`, `b = 2` and the
witness `w(x) = 1` if `x_0 = 1`, `−1` otherwise. With `q = 11` they are also `NCSoundZMod`'s. -/
def NCSoundNonVacuous : Prop :=
  let S : Finset (ZMod 11) := {-2, -1, 0, 1, 2}
  let b : ℕ := 2
  let w : Fin 1 → (Fin 1 → Bool) → ZMod 11 := fun _ x => if x 0 then 1 else -1
  1 ≤ b ∧ 2 * b < S.card ∧ 1 ≤ S.card ∧
    ∃ (g : (Fin 1 → ZMod 11) → ZMod 11 → (i : Fin 1) → (Fin i → ZMod 11) → Polynomial (ZMod 11))
      (y : (Fin 1 → ZMod 11) → ZMod 11 → (Fin 1 → ZMod 11) → Fin 1 → ZMod 11),
      ∀ α : Fin 1 → ZMod 11, (∀ j, α j ∈ S) → ∀ γ ∈ S, ∀ r : Fin 1 → ZMod 11, (∀ j, r j ∈ S) →
        let gs : Fin 1 → Polynomial (ZMod 11) := fun i => g α γ i (Fin.take i i.isLt.le r)
        let c : Fin (1 + 1) → ZMod 11 := Fin.cons 0 fun i => (gs i).eval (r i)
        ((∀ i, (gs i).natDegree ≤ 2 * b ∧ (gs i).eval 0 + (gs i).eval 1 = c i.castSucc) ∧
          c (Fin.last 1) = (∏ j, (α j * r j + (1 - α j) * (1 - r j))) *
            ∑ i : Fin 1, γ ^ (i : ℕ) * ∏ a ∈ Ioo (-(b : ℤ)) b, (y α γ r i - a)) ∧
        ∀ i, y α γ r i = ∑ x : Fin 1 → Bool,
          algebraMap (ZMod 11) (ZMod 11) (w i x) * ∏ j, (if x j then r j else 1 - r j)

theorem toy_card5 : ({-2, -1, 0, 1, 2} : Finset (ZMod 11)).card = 5 := by decide

theorem ncSoundNonVacuous : NCSoundNonVacuous := by
  obtain ⟨g, y, h⟩ := ncHonestRun.{0} (ZMod 11) (ZMod 11) 1 1 2
    (fun _ x => if x 0 then 1 else -1) fun _ x => by
      cases x 0
      · exact ⟨-1, by decide, by simp⟩
      · exact ⟨1, by decide, by simp⟩
  exact ⟨by decide, by simp [toy_card5], by simp [toy_card5], g, y, fun α _ γ _ r _ => h α γ r⟩

example (h : NCSoundNonVacuous) : True := by
  obtain ⟨hb, hc, hk, g, y, h⟩ := h
  exact (fun _ _ => trivial)
    (RangeProof.ncSound (ZMod 11) (ZMod 11) {-2, -1, 0, 1, 2} 1 1 2 hb hc hk
      (fun _ x => if x 0 then 1 else -1) g y h)
    (RangeProof.ncSoundZMod 11 (ZMod 11) {-2, -1, 0, 1, 2} 1 1 2 hb hc hk
      (fun _ x => if x 0 then 1 else -1) g y h)

/-- The honest run of DR-003's ring-level Π_NC over `E[X]/(X^N + 1)` satisfies the hypothesis
of `NCRingSound` on every path. For ring witnesses of degree below `N`, laid out in `M ≥ N`
slots, whose coefficients all lie in `{−b+1, …, b−1}`, some prover (the honest Π_NC
prover on the coefficient vectors `cf(w_i)`) with the true ring claims
`ŷ_i = ∑_j eq(r'_hi, j) w_{i,j}` passes every check, where `y'_i = ct(ĉ · ŷ_i)`. -/
def NCRingHonestRun : Prop :=
  ∀ (K E : Type u) [Field K] [Field E] [Algebra K E] (ℓ₀ ℓ₁ N M k b : ℕ), 0 < N → N ≤ M →
    ∀ (idx : (Fin ℓ₀ → Bool) ≃ Fin M) (w : Fin k → (Fin ℓ₁ → Bool) → Polynomial K),
      (∀ i j, (w i j).natDegree < N) →
      (∀ i j (t : Fin M), ∃ a ∈ Ioo (-(b : ℤ)) b, (w i j).coeff t = a) →
      ∃ (g : (Fin (ℓ₀ + ℓ₁) → E) → E → (i : Fin (ℓ₀ + ℓ₁)) → (Fin i → E) → Polynomial E)
        (yhat : (Fin (ℓ₀ + ℓ₁) → E) → E → (Fin (ℓ₀ + ℓ₁) → E) → Fin k → Polynomial E),
        ∀ (α : Fin (ℓ₀ + ℓ₁) → E) (γ : E) (r : Fin (ℓ₀ + ℓ₁) → E),
          let gs : Fin (ℓ₀ + ℓ₁) → Polynomial E := fun i => g α γ i (Fin.take i i.isLt.le r)
          let c : Fin (ℓ₀ + ℓ₁ + 1) → E := Fin.cons 0 fun i => (gs i).eval (r i)
          let e : ℕ → E := fun t => if h : t < M then
            ∏ s, (if idx.symm ⟨t, h⟩ s then r (Fin.castAdd ℓ₁ s) else 1 - r (Fin.castAdd ℓ₁ s))
            else 0
          let y : Fin k → E := fun i =>
            ((RangeProof.twist N e * yhat α γ r i) %ₘ (Polynomial.X ^ N + 1)).coeff 0
          ((∀ i, (gs i).natDegree ≤ 2 * b ∧ (gs i).eval 0 + (gs i).eval 1 = c i.castSucc) ∧
            c (Fin.last _) = (∏ j, (α j * r j + (1 - α j) * (1 - r j))) *
              ∑ i : Fin k, γ ^ (i : ℕ) * ∏ a ∈ Ioo (-(b : ℤ)) b, (y i - a)) ∧
          ∀ i, yhat α γ r i = ∑ j : Fin ℓ₁ → Bool,
            Polynomial.C (∏ s, (if j s then r (Fin.natAdd ℓ₀ s) else 1 - r (Fin.natAdd ℓ₀ s))) *
              (w i j).map (algebraMap K E)

theorem ncRingHonestRun : NCRingHonestRun.{u} := by
  intro K E _ _ _ ℓ₀ ℓ₁ N M k b hN hM idx w hw hcoef
  have : NeZero N := ⟨by omega⟩
  refine ⟨fun α γ => RoK.honest (ncQ b α γ fun i => cfVec idx (w i)),
    fun _ _ r i => ringEval (w i) fun s => r (Fin.natAdd ℓ₀ s), fun α γ r => ?_⟩
  obtain ⟨hacc, -⟩ := nc_complete (E := E) (com := fun _ => ()) (t := fun _ => ())
    (w := fun i => cfVec idx (w i)) (b := b) (fun i => ⟨rfl, fun x => hcoef i _ _⟩) α γ r
  have hy : (fun i => eval r (mle (E := E) (cfVec idx (w i)))) = fun i =>
      negaCt N (negaTwist N (eqLo idx fun t => r (Fin.castAdd ℓ₁ t)) *
        ringEval (w i) fun s => r (Fin.natAdd ℓ₀ s)) := funext fun i => by
    have h := ct_tw_ringEval (negaCtTwist E N) (by omega) hM idx (hw i)
      (fun t => r (Fin.castAdd ℓ₁ t)) (fun s => r (Fin.natAdd ℓ₀ s))
    rw [Fin.append_castAdd_natAdd] at h
    exact h.symm
  have hc : eqLo idx (fun t => r (Fin.castAdd ℓ₁ t)) = fun t => if h : t < M then
      ∏ s, (if idx.symm ⟨t, h⟩ s then r (Fin.castAdd ℓ₁ s) else 1 - r (Fin.castAdd ℓ₁ s))
      else 0 := funext fun t => by
    simp only [eqLo, eqVal_cube]
  change ncAccepts b α γ _ r (fun i => eval r (mle (E := E) (cfVec idx (w i)))) at hacc
  rw [hy, hc, ← RangeProof.twist_eq] at hacc
  exact ⟨hacc, fun i => by simp only [ringEval, eqVal_cube]⟩

/-- `NCRingSound`'s hypotheses with `K = E = ZMod 11`, `S = {−2, …, 2}`, `ℓ₀ = ℓ₁ = 1`, `N = 2`
(the ring `E[X]/(X^2 + 1)`, its two coefficients in `M = 2` slots), `k = 1`, `b = 2`, the
coefficient layout `idx(x) = x_0` and the ring witness `w = 1 + X`. -/
def NCRingSoundNonVacuous : Prop :=
  let S : Finset (ZMod 11) := {-2, -1, 0, 1, 2}
  let N : ℕ := 2
  let M : ℕ := 2
  let b : ℕ := 2
  let idx : (Fin 1 → Bool) ≃ Fin 2 := (Equiv.funUnique (Fin 1) Bool).trans finTwoEquiv.symm
  let w : Fin 1 → (Fin 1 → Bool) → Polynomial (ZMod 11) := fun _ _ => 1 + Polynomial.X
  0 < N ∧ N ≤ M ∧ 1 ≤ b ∧ 2 * b < S.card ∧ 1 ≤ S.card ∧
    (∀ i j, (w i j).natDegree < N) ∧
    ∃ (g : (Fin (1 + 1) → ZMod 11) → ZMod 11 → (i : Fin (1 + 1)) → (Fin i → ZMod 11) →
        Polynomial (ZMod 11))
      (yhat : (Fin (1 + 1) → ZMod 11) → ZMod 11 → (Fin (1 + 1) → ZMod 11) → Fin 1 →
        Polynomial (ZMod 11)),
      ∀ α : Fin (1 + 1) → ZMod 11, (∀ j, α j ∈ S) → ∀ γ ∈ S, ∀ r : Fin (1 + 1) → ZMod 11,
        (∀ j, r j ∈ S) →
        let gs : Fin (1 + 1) → Polynomial (ZMod 11) := fun i => g α γ i (Fin.take i i.isLt.le r)
        let c : Fin (1 + 1 + 1) → ZMod 11 := Fin.cons 0 fun i => (gs i).eval (r i)
        let e : ℕ → ZMod 11 := fun t => if h : t < M then
          ∏ s, (if idx.symm ⟨t, h⟩ s then r (Fin.castAdd 1 s) else 1 - r (Fin.castAdd 1 s))
          else 0
        let y : Fin 1 → ZMod 11 := fun i =>
          ((RangeProof.twist N e * yhat α γ r i) %ₘ (Polynomial.X ^ N + 1)).coeff 0
        ((∀ i, (gs i).natDegree ≤ 2 * b ∧ (gs i).eval 0 + (gs i).eval 1 = c i.castSucc) ∧
          c (Fin.last _) = (∏ j, (α j * r j + (1 - α j) * (1 - r j))) *
            ∑ i : Fin 1, γ ^ (i : ℕ) * ∏ a ∈ Ioo (-(b : ℤ)) b, (y i - a)) ∧
        ∀ i, yhat α γ r i = ∑ j : Fin 1 → Bool,
          Polynomial.C (∏ s, (if j s then r (Fin.natAdd 1 s) else 1 - r (Fin.natAdd 1 s))) *
            (w i j).map (algebraMap (ZMod 11) (ZMod 11))

theorem toy_ring_natDegree : (1 + Polynomial.X : Polynomial (ZMod 11)).natDegree < 2 := by
  rw [add_comm, ← Polynomial.C_1, Polynomial.natDegree_X_add_C]
  norm_num

theorem ncRingSoundNonVacuous : NCRingSoundNonVacuous := by
  obtain ⟨g, yhat, h⟩ := ncRingHonestRun.{0} (ZMod 11) (ZMod 11) 1 1 2 2 1 2 (by decide)
    (by decide) ((Equiv.funUnique (Fin 1) Bool).trans finTwoEquiv.symm)
    (fun _ _ => 1 + Polynomial.X) (fun _ _ => toy_ring_natDegree) fun _ _ t =>
      ⟨1, by decide, by fin_cases t <;> simp [Polynomial.coeff_one, Polynomial.coeff_X]⟩
  exact ⟨by decide, by decide, by decide, by simp [toy_card5], by simp [toy_card5],
    fun _ _ => toy_ring_natDegree, g, yhat, fun α _ γ _ r _ => h α γ r⟩

example (h : NCRingSoundNonVacuous) : True := by
  obtain ⟨hN, hM, hb, hc, hk, hw, g, yhat, h⟩ := h
  exact (fun _ => trivial) (RangeProof.ncRingSound (ZMod 11) (ZMod 11) {-2, -1, 0, 1, 2}
    1 1 2 2 1 2 hN hM hb hc hk ((Equiv.funUnique (Fin 1) Bool).trans finTwoEquiv.symm)
    (fun _ _ => 1 + Polynomial.X) hw g yhat h)

/-! ## Lemma 1 (`SZRootCount`, `Lemma1Count`, `SZTotalDegree`, `Lemma1`) -/

/-- The hypotheses of the four Schwartz–Zippel targets with `C = {−1, 0, 1} ⊆ ZMod 11` and
`d = 1`: the one-variable `p = X − 1` and the two-variable `f = X_0 X_1` are nonzero, of degree at
most `1` (in each variable for `f`). `GridVanishing` has the same setting hypotheses; its inner
hypothesis, vanishing on `S` or `S^n`, holds only for the zero polynomial, which is its claim. -/
def SchwartzZippelNonVacuous : Prop :=
  let C : Finset (ZMod 11) := {-1, 0, 1}
  let p : Polynomial (ZMod 11) := Polynomial.X - Polynomial.C 1
  let f : MvPolynomial (Fin 2) (ZMod 11) := X 0 * X 1
  (∀ a ∈ C, ∀ b ∈ C, a ≠ b → a - b ∈ nonZeroDivisors (ZMod 11)) ∧
    p ≠ 0 ∧ p.natDegree ≤ 1 ∧ f ≠ 0 ∧ ∀ i, f.degreeOf i ≤ 1

theorem schwartzZippelNonVacuous : SchwartzZippelNonVacuous := by
  refine ⟨toy_sampling _, Polynomial.X_sub_C_ne_zero 1, (Polynomial.natDegree_X_sub_C 1).le,
    fun h => ?_, toy_degreeOf⟩
  have h1 := congrArg (eval fun _ => (1 : ZMod 11)) h
  simp at h1

example (h : SchwartzZippelNonVacuous) : True := by
  obtain ⟨hC, hp, hpd, hf, hfd⟩ := h
  exact (fun _ _ _ _ => trivial)
    (szRootCount (ZMod 11) {-1, 0, 1} hC 1 _ hp hpd)
    (lemma1Count (ZMod 11) {-1, 0, 1} hC 2 1 _ hf hfd)
    (szTotalDegree (ZMod 11) {-1, 0, 1} hC 2 _ hf)
    (lemma1 (ZMod 11) {-1, 0, 1} hC 2 1 _ hf hfd)

/-! ## Binding (`AjtaiBinding`, `RelaxedOpeningCollision`, `RelaxedBinding`) -/

/-- The hypotheses of `AjtaiBinding`, `RelaxedOpeningCollision` and `RelaxedBinding` with the
compressing key `A = (1 1)` over `ZMod 11`, `t = 1` and its two openings `x_1 = (1, 0)` and
`x_2 = (0, 1)` of norm `1`. For `RelaxedOpeningCollision` the slacks are `s = s' = 1` with
`ϱ = 1`; for `RelaxedBinding` the challenges are `c_1 = c_2 = 1` and `c_1' = c_2' = 0`. -/
def BindingNonVacuous : Prop :=
  let A : Matrix (Fin 1) (Fin 2) (ZMod 11) := !![1, 1]
  let cm : Fin 1 → ZMod 11 := ![1]
  let x₁ : Fin 2 → ZMod 11 := ![1, 0]
  let x₂ : Fin 2 → ZMod 11 := ![0, 1]
  let B : ℕ := 1
  ∃ (N : NormModel (ZMod 11)) (Ch : ChallengeSet N),
    (∀ a, N.norm a = a.valMinAbs.natAbs ∧ N.opNorm a = a.valMinAbs.natAbs) ∧
    Ch.C = {-1, 0, 1} ∧ Ch.T = 1 ∧
    (A *ᵥ x₁ = cm ∧ A *ᵥ x₂ = cm ∧ (∀ i, N.norm (x₁ i) ≤ B) ∧ (∀ i, N.norm (x₂ i) ≤ B) ∧
      x₁ ≠ x₂) ∧
    (N.opNorm 1 ≤ 1 ∧ (∀ i, N.norm (((1 : ZMod 11) • x₁) i) ≤ B) ∧
      ∀ i, N.norm (((1 : ZMod 11) • x₂) i) ≤ B) ∧
    ∃ c₁ c₁' c₂ c₂' : ZMod 11, c₁ ∈ Ch.C ∧ c₁' ∈ Ch.C ∧ c₂ ∈ Ch.C ∧ c₂' ∈ Ch.C ∧
      (c₁ - c₁') • cm = A *ᵥ x₁ ∧ (∀ i, N.norm (x₁ i) ≤ B) ∧
      (c₂ - c₂') • cm = A *ᵥ x₂ ∧ (∀ i, N.norm (x₂ i) ≤ B) ∧
      (c₁ - c₁') • x₂ ≠ (c₂ - c₂') • x₁

theorem bindingNonVacuous : BindingNonVacuous := by
  have h₁ : (!![1, 1] : Matrix (Fin 1) (Fin 2) (ZMod 11)) *ᵥ ![1, 0] = ![1] := by
    funext i; fin_cases i; simp [Matrix.mulVec, dotProduct]
  have h₂ : (!![1, 1] : Matrix (Fin 1) (Fin 2) (ZMod 11)) *ᵥ ![0, 1] = ![1] := by
    funext i; fin_cases i; simp [Matrix.mulVec, dotProduct]
  have hn₁ : ∀ i, toyNorm.norm ((![1, 0] : Fin 2 → ZMod 11) i) ≤ 1 := by decide
  have hn₂ : ∀ i, toyNorm.norm ((![0, 1] : Fin 2 → ZMod 11) i) ≤ 1 := by decide
  have h1 : (1 : ZMod 11) ∈ toyC.C := by decide
  have h0 : (0 : ZMod 11) ∈ toyC.C := by decide
  refine ⟨toyNorm, toyC, toy_norm, rfl, rfl, ⟨h₁, h₂, hn₁, hn₂, by decide⟩,
    ⟨toyNorm.opNorm_one_le, by simpa only [one_smul] using hn₁, by simpa only [one_smul] using hn₂⟩,
    1, 0, 1, 0, h1, h0, h1, h0, ?_, hn₁, ?_, hn₂, by decide⟩
  · rw [h₁, sub_zero, one_smul]
  · rw [h₂, sub_zero, one_smul]

example (h : BindingNonVacuous) : True := by
  obtain ⟨N, Ch, -, -, -, ⟨h₁, h₂, hn₁, hn₂, hne⟩, ⟨hs, hs₁, hs₂⟩, c₁, c₁', c₂, c₂', hc₁, hc₁', hc₂,
    hc₂', ho₁, hm₁, ho₂, hm₂, hne'⟩ := h
  exact (fun _ _ _ => trivial)
    (ajtaiBinding (ZMod 11) N 1 2 1 !![1, 1] ![1] ![1, 0] ![0, 1] h₁ h₂ hn₁ hn₂ hne)
    (Extraction.relaxedOpeningCollision (ZMod 11) N 1 2 1 1 !![1, 1] ![1] ![1, 0] ![0, 1] 1 1
      h₁ h₂ hs hs hs₁ hs₂)
    (relaxedBinding (ZMod 11) N Ch 1 2 1 !![1, 1] ![1] c₁ c₁' c₂ c₂' ![1, 0] ![0, 1] hc₁ hc₁'
      hc₂ hc₂' ho₁ hm₁ ho₂ hm₂ hne')

/-! ## The negative check -/

/-- `SumcheckSound` with a typo: the sampling-set hypothesis has lost its `a ≠ a'`. -/
def SumcheckSoundTypo : Prop :=
  ∀ (R : Type u) [CommRing R] (S : Finset R) (ℓ D : ℕ) (Q : MvPolynomial (Fin ℓ) R) (c : R)
    (P : (i : Fin ℓ) → (Fin i → R) → Polynomial R),
    (∀ a ∈ S, ∀ a' ∈ S, a - a' ∈ nonZeroDivisors R) → D < S.card →
    (∀ i, Q.degreeOf i ≤ D) →
    (∀ r : Fin ℓ → R, (∀ i, r i ∈ S) →
      let g : Fin ℓ → Polynomial R := fun i => P i (Fin.take i i.isLt.le r)
      let v : Fin (ℓ + 1) → R := Fin.cons c fun i => (g i).eval (r i)
      (∀ i, (g i).natDegree ≤ D ∧ (g i).eval 0 + (g i).eval 1 = v i.castSucc) ∧
        v (Fin.last ℓ) = eval r Q) →
    c = ∑ x : Fin ℓ → Bool, eval (fun j => if x j then 1 else 0) Q

/-- `SumcheckSoundTypo` holds vacuously. Its hypothesis at `a = a'` puts `0` among the
non-zero-divisors, which happens only in the zero ring, where every equation holds. The proof
never looks at `Q` or at the prover. -/
theorem sumcheckSoundTypo : SumcheckSoundTypo.{u} := by
  intro R _ S ℓ D Q c P hS hcard _ _
  obtain ⟨a, ha⟩ : S.Nonempty := card_pos.mp (by omega)
  have h0 := hS a ha a ha
  rw [sub_self, mem_nonZeroDivisors_iff] at h0
  have := subsingleton_of_zero_eq_one (h0.2 1 (mul_zero 1)).symm
  exact Subsingleton.elim _ _

/-- `SumcheckSoundNonVacuous` with the typo of `SumcheckSoundTypo`. -/
def SumcheckSoundTypoNonVacuous : Prop :=
  let S : Finset (ZMod 11) := {-1, 0, 1}
  let D : ℕ := 1
  let Q : MvPolynomial (Fin 2) (ZMod 11) := X 0 * X 1
  (∀ a ∈ S, ∀ a' ∈ S, a - a' ∈ nonZeroDivisors (ZMod 11)) ∧ D < S.card ∧
    (∀ i, Q.degreeOf i ≤ D) ∧
    ∃ (c : ZMod 11) (P : (i : Fin 2) → (Fin i → ZMod 11) → Polynomial (ZMod 11)),
      ∀ r : Fin 2 → ZMod 11, (∀ i, r i ∈ S) →
        let g : Fin 2 → Polynomial (ZMod 11) := fun i => P i (Fin.take i i.isLt.le r)
        let v : Fin (2 + 1) → ZMod 11 := Fin.cons c fun i => (g i).eval (r i)
        (∀ i, (g i).natDegree ≤ D ∧ (g i).eval 0 + (g i).eval 1 = v i.castSucc) ∧
          v (Fin.last 2) = eval r Q

/-- The non-vacuity check catches the typo: `SumcheckSoundTypoNonVacuous` is false, while
`SumcheckSoundNonVacuous` holds. In `ZMod 11`, `0 − 0 = 0` is a zero divisor. -/
theorem sumcheckSoundTypoNonVacuous_false : ¬ SumcheckSoundTypoNonVacuous := by
  rintro ⟨hS, -⟩
  have h0 := hS 0 (by decide) 0 (by decide)
  rw [sub_self, mem_nonZeroDivisors_iff] at h0
  exact one_ne_zero (h0.2 1 (mul_zero 1))

/-! ## Axiom audit -/

#audit_axioms ProtogaLattice.Tests.NonVacuity.sampling_of_subset
#audit_axioms ProtogaLattice.Tests.NonVacuity.toy_sampling
#audit_axioms ProtogaLattice.Tests.NonVacuity.toy_card
#audit_axioms ProtogaLattice.Tests.NonVacuity.toy_totalDegree
#audit_axioms ProtogaLattice.Tests.NonVacuity.toy_eval
#audit_axioms ProtogaLattice.Tests.NonVacuity.toy_norm
#audit_axioms ProtogaLattice.Tests.NonVacuity.bootHonestRun
#audit_axioms ProtogaLattice.Tests.NonVacuity.bootSoundNonVacuous
#audit_axioms ProtogaLattice.Tests.NonVacuity.bootExtractionNonVacuous
#audit_axioms ProtogaLattice.Tests.NonVacuity.hbootHonestRun
#audit_axioms ProtogaLattice.Tests.NonVacuity.hbootSoundNonVacuous
#audit_axioms ProtogaLattice.Tests.NonVacuity.hfoldHonestRun
#audit_axioms ProtogaLattice.Tests.NonVacuity.toy_hacc
#audit_axioms ProtogaLattice.Tests.NonVacuity.hfoldSoundNonVacuous
#audit_axioms ProtogaLattice.Tests.NonVacuity.hfoldExtractionNonVacuous
#audit_axioms ProtogaLattice.Tests.NonVacuity.foldCommitmentHonestRun
#audit_axioms ProtogaLattice.Tests.NonVacuity.foldCommitmentExtractionNonVacuous
#audit_axioms ProtogaLattice.Tests.NonVacuity.sumcheckHonestRun
#audit_axioms ProtogaLattice.Tests.NonVacuity.toy_degreeOf
#audit_axioms ProtogaLattice.Tests.NonVacuity.sumcheckSoundNonVacuous
#audit_axioms ProtogaLattice.Tests.NonVacuity.ncHonestRun
#audit_axioms ProtogaLattice.Tests.NonVacuity.toy_card5
#audit_axioms ProtogaLattice.Tests.NonVacuity.ncSoundNonVacuous
#audit_axioms ProtogaLattice.Tests.NonVacuity.ncRingHonestRun
#audit_axioms ProtogaLattice.Tests.NonVacuity.toy_ring_natDegree
#audit_axioms ProtogaLattice.Tests.NonVacuity.ncRingSoundNonVacuous
#audit_axioms ProtogaLattice.Tests.NonVacuity.schwartzZippelNonVacuous
#audit_axioms ProtogaLattice.Tests.NonVacuity.bindingNonVacuous
#audit_axioms ProtogaLattice.Tests.NonVacuity.sumcheckSoundTypo
#audit_axioms ProtogaLattice.Tests.NonVacuity.sumcheckSoundTypoNonVacuous_false

end ProtogaLattice.Tests.NonVacuity
