import ProtogaLattice.Spec.Parameters.Knowledge
import ProtogaLattice.Proofs.Folding.V1.Gated
import ProtogaLattice.Proofs.Folding.V1.HonestChain
import tests.Meta.AxiomAudit
import tests.V1.Corollary1
import tests.V1.Chain
import tests.V1.Schedule

/-!
# DR-004, the deferred boot: the gated system, sub-digits, completeness, non-vacuity and the profile

Decision record: `paper/decisions/DR-004-boot-composition.md` (deferred). v1 has no boot (DR-002,
2026-10-21); the boot is deferred, and its profile is `Params.v1Boot`. Below, "at v1" means at that
profile: v1's ring and fold with the boot's parameters. Paper line numbers refer to
`docs/ProtogaLattice-Lattice-based-Algebraic-Folding_2026-1317.md`. These targets close what
DR-004's Verification section lists as not proved.

1. The selector-gated constraint system. `GatedSystem`: the rows of `f` gated by an entry `sel` of
   `x_RP` evaluate to `(f, f_RP)` at `x_sel = 1` and leave `f_RP` alone at `x_sel = 0`; the system
   vanishes at `0` when `f_RP` does; its degree is at most `max(deg f + 1, deg f_RP)`.
   `GatedRangeProof`: a folding range proof (Definition 7, lines 334–342) with the selector
   appended to its output stays one for the gated system, on fresh inputs (selector `1`, relation
   `Ξ_{f,n,B}`) and on sub-digit claims (selector `0`, relation `A w = t`, `‖w‖ ≤ B`). `GatedNC`:
   so does Π_NC through DR-003's embedding. `GatedSteps`: the step's soundness from relaxed
   outputs (`RelStepSoundFor`, S1's form of `step_sound_rel`) applies to both kinds of fold.
2. Sub-digits. `BalancedDigits` and `NegaBalancedSubDigits`: digits of norm at most `b − 1` split
   into `s` balanced sub-digits of base `B_s` with norm at most `B_d` when
   `b − 1 ≤ B_d ∑_{i<s} B_s^i`, `303 ≤ 12 · 26` at v1. `SubDigitRecombination`: honest sub-digit
   commitments pass the recombination check.
3. Completeness of the repaired schedule. `RepairedSteps` pins the library's repaired state
   machine to P3's (`Spec.Folding.V1.Schedule`), and `RepairedScheduleComplete` and
   `V1RepairedScheduleComplete` state that every schedule that boots at least every `L` folds is
   complete under DR-004's budget `(2Tk + 1)(b − 1) + (k + 1)s T B_d + L T B ≤ γ_max`,
   `γ_max + 1 ≤ b^{k+1}`.
4. Non-vacuity of the repaired chain. `HonestChainAccepts`: the honest prover's tree over every
   schedule under `repairKinds` satisfies `Chain.Accepts`, the premise of `ChainExtraction` about
   the transcripts. `RepairedChainNonVacuous`: every premise of `ChainExtraction` holds at once on
   a run with a boot at v1's ring and parameters; an `example` feeds them to `chainExtraction`.
5. v1's profile. `V1RepairedProfile`, `RepairedBoundFormulas`, `V1ChainInstance`,
   `V1RepairedSizes` and `V1DigitKnowledge`.

Conventions. Items 1 and 2 use Mathlib notions only, apart from `NormModel`, `ChallengeSet` and
the library's `negaNorm`, in the conventions of `tests/V1/Corollary1.lean` and
`tests/V1/Nega64.lean`, whose Π_NC (`ncAcceptsNega`, `ncXRPNega`, `ncHonestNega`, `ncFRPNega`,
`ncGridT`) they reuse. Items 3 and 4 name the
library's models, as `tests/V1/Schedule.lean` and `tests/V1/Chain.lean` do: `RScheme`, `RState`,
`RStep`, `RScheme.step`, `RScheme.checks`, `RScheme.run`, `RScheme.Accepts` and `repair` with P3's
`Scheme` and `Step`, and `Chain.honestTree` with S1's `Chain`, `Tree`, `Chain.Accepts` and
`repairKinds`. Item 5 names `Params`.
-/

namespace ProtogaLattice.Tests.Repaired

open MvPolynomial Finset ProtogaLattice.Math ProtogaLattice.Relations ProtogaLattice.RoK
  ProtogaLattice.Protocols ProtogaLattice.Params ProtogaLattice.Tests.Nega64
  ProtogaLattice.Tests.Corollary1
  ProtogaLattice.Tests.Chain ProtogaLattice.Tests.Schedule
open scoped Matrix

universe u v

/-! ## 1. The selector-gated constraint system -/

/-- DR-004 item 3's fold system `g`: the rows of `f`, each multiplied by the entry `sel` of
`x_RP`, then the rows of `f_RP`.
1. On fresh inputs (`x_sel = 1`) row `i` of `g` evaluates to row `i` of `(f, f_RP)`.
2. On sub-digit claims (`x_sel = 0`) the rows of `f` evaluate to `0`, and the rows of `g` vanish
   iff those of `f_RP` do.
3. `g(0) = 0` when `f_RP(0) = 0`, whatever `f` is.
4. `deg g_i ≤ max(deg f + 1, deg f_RP)`. -/
def GatedSystem : Prop :=
  ∀ (R : Type u) [CommRing R] (m n mRP nRP : ℕ) (sel : Fin mRP)
    (f : Fin n → MvPolynomial (Fin m) R) (fRP : Fin nRP → MvPolynomial (Fin mRP ⊕ Fin m) R),
    let g : Fin (n + nRP) → MvPolynomial (Fin mRP ⊕ Fin m) R :=
      Fin.append (fun i => X (Sum.inl sel) * rename Sum.inr (f i)) fRP
    (∀ (x : Fin mRP → R) (w : Fin m → R), x sel = 1 → ∀ i,
      eval (Sum.elim x w) (g i) =
        eval (Sum.elim x w) (Fin.append (fun i => rename Sum.inr (f i)) fRP i)) ∧
    (∀ (x : Fin mRP → R) (w : Fin m → R), x sel = 0 →
      (∀ i, eval (Sum.elim x w) (g (Fin.castAdd nRP i)) = 0) ∧
        ((∀ i, eval (Sum.elim x w) (g i) = 0) ↔ ∀ i, eval (Sum.elim x w) (fRP i) = 0)) ∧
    ((∀ i, eval 0 (fRP i) = 0) → ∀ i, eval 0 (g i) = 0) ∧
    ∀ df dRP : ℕ, (∀ i, (f i).totalDegree ≤ df) → (∀ i, (fRP i).totalDegree ≤ dRP) →
      ∀ i, (g i).totalDegree ≤ max (df + 1) dRP

theorem gatedSystem : GatedSystem.{u} := by
  intro R _ m n mRP nRP sel f fRP g
  refine ⟨fun x w hx i => eval_gatedRP_of_one hx w i, fun x w hx => ⟨fun i => ?_,
    eval_gatedRP_eq_zero_iff_of_zero hx w⟩, eval_zero_gatedRP,
    fun df dRP hf hRP => totalDegree_gatedRP_le hf hRP⟩
  show eval (Sum.elim x w) (gatedRP sel f fRP (Fin.castAdd nRP i)) = 0
  rw [eval_gatedRP_castAdd, hx, zero_mul]

/-- Definition 7's completeness (lines 334–338) into `Ξ^fold` of a fold system `g`, for the fresh
relation `Ξ_{f,n,B}`: for `A w = t`, `‖w‖ ≤ B`, `f(w) = 0` and every path, the honest prover is
accepted and `((t, x_RP); (w, 1))` satisfies `g`. -/
def RPCompleteFor {R : Type u} [CommRing R] (N : NormModel R) {κ m n mRP nG : ℕ}
    (A : Matrix (Fin κ) (Fin m) R) (f : Fin n → MvPolynomial (Fin m) R)
    (g : Fin nG → MvPolynomial (Fin mRP ⊕ Fin m) R) (B : ℕ) {Path Prover : Type v}
    (accepts : (Fin κ → R) → Prover → Path → Prop)
    (xRP : (Fin κ → R) → Prover → Path → Fin mRP → R)
    (honest : (Fin κ → R) → (Fin m → R) → Prover) : Prop :=
  ∀ (cm : Fin κ → R) (w : Fin m → R), A *ᵥ w = cm → (∀ i, N.norm (w i) ≤ B) →
    (∀ i, eval w (f i) = 0) → ∀ ρ : Path,
      accepts cm (honest cm w) ρ ∧ N.opNorm 1 ≤ 1 ∧ A *ᵥ w = cm ∧
        (∀ i, N.norm (((1 : R) • w) i) ≤ B) ∧
        ∀ i, eval (Sum.elim (xRP cm (honest cm w) ρ) w) (g i) = 0

/-- Definition 7's knowledge soundness (lines 339–342) from `Ξ^fold` of a fold system `g`,
deterministically on the grid: one relaxed opening `(w̄, s)` that satisfies `g` at `x_RP(ρ)` on
every accepted path of the grid is a witness of `Ξ_{f,n,B}`. -/
def RPSoundFor {R : Type u} [CommRing R] (N : NormModel R) {κ m n mRP nG : ℕ}
    (A : Matrix (Fin κ) (Fin m) R) (f : Fin n → MvPolynomial (Fin m) R)
    (g : Fin nG → MvPolynomial (Fin mRP ⊕ Fin m) R) (B Bext ϱ : ℕ) {Path Prover : Type v}
    (grid : Set Path) (accepts : (Fin κ → R) → Prover → Path → Prop)
    (xRP : (Fin κ → R) → Prover → Path → Fin mRP → R) : Prop :=
  ∀ (cm : Fin κ → R) (P : Prover) (wbar : Fin m → R) (s : R),
    (∀ ρ ∈ grid, accepts cm P ρ ∧ N.opNorm s ≤ ϱ ∧ A *ᵥ wbar = cm ∧
      (∀ i, N.norm ((s • wbar) i) ≤ Bext) ∧
      ∀ i, eval (Sum.elim (xRP cm P ρ) wbar) (g i) = 0) →
    A *ᵥ wbar = cm ∧ (∀ i, N.norm (wbar i) ≤ B) ∧ ∀ i, eval wbar (f i) = 0

theorem rpCompleteFor_of {R : Type u} [CommRing R] {N : NormModel R} {κ m n mRP nRP nG : ℕ}
    {A : Matrix (Fin κ) (Fin m) R} {f : Fin n → MvPolynomial (Fin m) R}
    {g : Fin nG → MvPolynomial (Fin mRP ⊕ Fin m) R} {B : ℕ} {Path Prover : Type v}
    {V : RangeVerifier R κ m mRP nRP Path Prover} {honest : (Fin κ → R) → (Fin m → R) → Prover}
    (h : V.CompleteFor honest N A f g B) : RPCompleteFor N A f g B V.accepts V.xRP honest :=
  fun cm w hA hn hf ρ => by
    obtain ⟨h1, h2, h3, h4, h5⟩ := h cm w ⟨hA, N.vecNorm_le_iff.mpr hn, hf⟩ ρ
    exact ⟨h1, h2, h3, N.vecNorm_le_iff.mp h4, h5⟩

theorem rpSoundFor_of {R : Type u} [CommRing R] {N : NormModel R} {κ m n mRP nRP nG : ℕ}
    {A : Matrix (Fin κ) (Fin m) R} {f : Fin n → MvPolynomial (Fin m) R}
    {g : Fin nG → MvPolynomial (Fin mRP ⊕ Fin m) R} {B Bext ϱ : ℕ} {Path Prover : Type v}
    {V : RangeVerifier R κ m mRP nRP Path Prover} (h : V.SoundFor N A f g B Bext ϱ) :
    RPSoundFor N A f g B Bext ϱ V.grid V.accepts V.xRP := fun cm P wbar s hP => by
  obtain ⟨hA, hn, hf⟩ := h cm P wbar s fun ρ hρ => by
    obtain ⟨h1, h2, h3, h4, h5⟩ := hP ρ hρ
    exact ⟨h1, h2, h3, N.vecNorm_le_iff.mpr h4, h5⟩
  exact ⟨hA, N.vecNorm_le_iff.mp hn, hf⟩

/-- A folding range proof stays one for DR-004's gated system on both kinds of instance. Let
`(grid, accepts, x_RP, honest)` be complete and sound (`RPComplete`, `RPSound`) for `Ξ_{f,n,B}`
into `Ξ^fold_{(f,f_RP)}` and for the relation with no rows, `A w = t` and `‖w‖ ≤ B`, into
`Ξ^fold_{f_RP}`. Append the selector `v` to its output, `x_RP ↦ (x_RP, v)`, and let `g` gate the
rows of `f` by that last entry, with `f_RP` not reading it. Then with `v = 1` it is complete and
sound for `Ξ_{f,n,B}` into `Ξ^fold_g` (fresh inputs), and with `v = 0` for the relation with no
rows into `Ξ^fold_g` (sub-digit claims). -/
def GatedRangeProof : Prop :=
  ∀ (R : Type u) [CommRing R] (N : NormModel R) (κ m n mRP nRP B Bext ϱ : ℕ)
    (A : Matrix (Fin κ) (Fin m) R) (f : Fin n → MvPolynomial (Fin m) R)
    (fRP : Fin nRP → MvPolynomial (Fin mRP ⊕ Fin m) R) (Path Prover : Type v) (grid : Set Path)
    (accepts : (Fin κ → R) → Prover → Path → Prop)
    (xRP : (Fin κ → R) → Prover → Path → Fin mRP → R)
    (honest : (Fin κ → R) → (Fin m → R) → Prover),
    RPComplete N A f fRP B accepts xRP honest → RPSound N A f fRP B Bext ϱ grid accepts xRP →
    RPComplete N A ![] fRP B accepts xRP honest → RPSound N A ![] fRP B Bext ϱ grid accepts xRP →
    let g : Fin (n + nRP) → MvPolynomial (Fin (mRP + 1) ⊕ Fin m) R :=
      Fin.append (fun i => X (Sum.inl (Fin.last mRP)) * rename Sum.inr (f i))
        fun i => rename (Sum.map Fin.castSucc id) (fRP i)
    let xSel : R → (Fin κ → R) → Prover → Path → Fin (mRP + 1) → R :=
      fun v cm P ρ => Fin.snoc (α := fun _ => R) (xRP cm P ρ) v
    RPCompleteFor N A f g B accepts (xSel 1) honest ∧ RPSoundFor N A f g B Bext ϱ grid accepts (xSel 1) ∧
      RPCompleteFor N A ![] g B accepts (xSel 0) honest ∧
      RPSoundFor N A ![] g B Bext ϱ grid accepts (xSel 0)

theorem gatedRangeProof : GatedRangeProof.{u, v} := by
  intro R _ N κ m n mRP nRP B Bext ϱ A f fRP Path Prover grid accepts xRP honest hc hs hc0 hs0 g
    xSel
  let V : RangeVerifier R κ m mRP nRP Path Prover := ⟨fRP, grid, accepts, xRP⟩
  exact ⟨rpCompleteFor_of (V := V.withSel 1) (V.completeFor_withSel_one (rangeVerifier_complete grid hc)),
    rpSoundFor_of (V := V.withSel 1) (V.soundFor_withSel_one (rangeVerifier_sound hs)),
    rpCompleteFor_of (V := V.withSel 0) (V.completeFor_withSel_zero (rangeVerifier_complete grid hc0)),
    rpSoundFor_of (V := V.withSel 0) (V.soundFor_withSel_zero (rangeVerifier_sound hs0))⟩

/-- Π_NC through DR-003's embedding is a folding range proof for DR-004's gated system on both
kinds of instance (S1 had this as inferred). Let `q` be prime, `1 ≤ b`, `2b < |S|` and
`deg f_i ≤ d_f`. The selector `v` is appended to Π_NC's output `x_RP = (r'_hi, ŷ)`, and the gated
system `g` has the rows of `f` times that entry, then Π_NC's rows `f_RP`. Then:
1. on fresh inputs (`v = 1`), Π_NC is complete for `Ξ_{f,n,b−1}` into `Ξ^fold_g` and sound for it
   from `Ξ^fold_{g,B_ext,ϱ}` on `S^{ℓ₀+ℓ₁} × S × S^{ℓ₀+ℓ₁}`;
2. on sub-digit claims (`v = 0`), it is complete for `A w = t`, `‖w‖ ≤ b − 1` into `Ξ^fold_g` and
   sound for it from `Ξ^fold_{g,B_ext,ϱ}`;
3. `deg g_i ≤ max(d_f + 1, ℓ₁ + 1)` and `g(0) = 0`. -/
def GatedNC : Prop :=
  ∀ (q D : ℕ) [Fact q.Prime] [NeZero D]
    (hmon : (Polynomial.X ^ D + 1 : Polynomial (ZMod q)).Monic)
    (E : Type v) [Field E] [Algebra (ZMod q) E] (ν : ℕ) (bE : Module.Basis (Fin ν) (ZMod q) E)
    (S : Finset E) (ℓ₀ ℓ₁ n' M b κ n Bext ϱ df : ℕ) (idx : (Fin ℓ₀ → Bool) ≃ Fin M)
    (pos : (Fin ℓ₁ → Bool) ≃ Fin n') (A : Matrix (Fin κ) (Fin n') (PolyN (ZMod q) D))
    (f : Fin n → MvPolynomial (Fin n') (PolyN (ZMod q) D)),
    D ≤ M → 1 ≤ b → 2 * b < S.card → (∀ i, (f i).totalDegree ≤ df) →
    let g : Fin (n + ν) → MvPolynomial (Fin (ℓ₁ * ν + ν + 1) ⊕ Fin n') (PolyN (ZMod q) D) :=
      Fin.append (fun i => X (Sum.inl (Fin.last _)) * rename Sum.inr (f i))
        fun a => rename (Sum.map Fin.castSucc id) (ncFRPNega q D bE ℓ₁ pos a)
    let xSel : PolyN (ZMod q) D → (Fin κ → PolyN (ZMod q) D) → NCProverNega q D E (ℓ₀ + ℓ₁) ν →
        NCPathT E (ℓ₀ + ℓ₁) → Fin (ℓ₁ * ν + ν + 1) → PolyN (ZMod q) D :=
      fun v cm P ρ => Fin.snoc (α := fun _ => PolyN (ZMod q) D) (ncXRPNega q D bE ℓ₀ ℓ₁ cm P ρ) v
    RPCompleteFor (negaNorm q D) A f g (b - 1) (ncAcceptsNega q D hmon bE ℓ₀ ℓ₁ b idx) (xSel 1)
        (ncHonestNega q D hmon bE ℓ₀ ℓ₁ b idx pos) ∧
      RPSoundFor (negaNorm q D) A f g (b - 1) Bext ϱ (ncGridT (ℓ₀ + ℓ₁) S)
        (ncAcceptsNega q D hmon bE ℓ₀ ℓ₁ b idx) (xSel 1) ∧
      RPCompleteFor (negaNorm q D) A ![] g (b - 1) (ncAcceptsNega q D hmon bE ℓ₀ ℓ₁ b idx) (xSel 0)
        (ncHonestNega q D hmon bE ℓ₀ ℓ₁ b idx pos) ∧
      RPSoundFor (negaNorm q D) A ![] g (b - 1) Bext ϱ (ncGridT (ℓ₀ + ℓ₁) S)
        (ncAcceptsNega q D hmon bE ℓ₀ ℓ₁ b idx) (xSel 0) ∧
      (∀ i, (g i).totalDegree ≤ max (df + 1) (ℓ₁ + 1)) ∧ ∀ i, eval 0 (g i) = 0

theorem gatedNC : GatedNC.{v} := by
  intro q D _ _ hmon E _ _ ν bE S ℓ₀ ℓ₁ n' M b κ n Bext ϱ df idx pos A f hM hb hcard hf g xSel
  obtain ⟨h1, h2, h3, h4⟩ := gatedRangeProof.{0, v} (PolyN (ZMod q) D) (negaNorm q D) κ n' n
    (ℓ₁ * ν + ν) ν (b - 1) Bext ϱ A f (ncFRPNega q D bE ℓ₁ pos) _ _ (ncGridT (ℓ₀ + ℓ₁) S)
    (ncAcceptsNega q D hmon bE ℓ₀ ℓ₁ b idx) (ncXRPNega q D bE ℓ₀ ℓ₁)
    (ncHonestNega q D hmon bE ℓ₀ ℓ₁ b idx pos) (ncRPNega_complete hmon bE S idx pos A f hM hb)
    (ncRPNega_sound hmon bE S idx pos A f hM hb hcard Bext ϱ)
    (ncRPNega_complete hmon bE S idx pos A ![] hM hb)
    (ncRPNega_sound hmon bE S idx pos A ![] hM hb hcard Bext ϱ)
  refine ⟨h1, h2, h3, h4, fun i => totalDegree_gatedRP_le hf
    (fun a => (totalDegree_rename_le _ _).trans (Protocols.totalDegree_ncFRP_le bE pos a)) i,
    fun i => eval_zero_gatedRP (fun a => ?_) i⟩
  rw [eval_rename]
  exact eval_zero_ncFRP bE pos a

/-- The step's special soundness from relaxed outputs applies to both kinds of fold on the gated
system: `RelStepSoundFor` (S1's statement of `step_sound_rel`, `tests/V1/Chain.lean`) holds for
DR-004's gated system with Π_NC on sub-digit claims (selector `0`, tight bound `b − 1`), and on
fresh inputs (selector `1`), for every challenge set, grid `S`, `t`, `k`, `d`, `γ`, `ϱ` and `Z`,
when `D ≤ M`, `1 ≤ b` and `2b < |S_E|`. -/
def GatedSteps : Prop :=
  ∀ (q D : ℕ) [Fact q.Prime] [NeZero D]
    (hmon : (Polynomial.X ^ D + 1 : Polynomial (ZMod q)).Monic)
    (E : Type v) [Field E] [Algebra (ZMod q) E] (ν : ℕ) (bE : Module.Basis (Fin ν) (ZMod q) E)
    (SE : Finset E) (ℓ₀ ℓ₁ n' M b κ n t k d γ ϱ Z : ℕ) (idx : (Fin ℓ₀ → Bool) ≃ Fin M)
    (pos : (Fin ℓ₁ → Bool) ≃ Fin n') (Ch : ChallengeSet (negaNorm q D))
    (S : Finset (PolyN (ZMod q) D)) (A : Matrix (Fin κ) (Fin n') (PolyN (ZMod q) D))
    (f : Fin n → MvPolynomial (Fin n') (PolyN (ZMod q) D)),
    D ≤ M → 1 ≤ b → 2 * b < SE.card →
    let g : Fin (n + ν) → MvPolynomial (Fin (ℓ₁ * ν + ν + 1) ⊕ Fin n') (PolyN (ZMod q) D) :=
      Fin.append (fun i => X (Sum.inl (Fin.last _)) * rename Sum.inr (f i))
        fun a => rename (Sum.map Fin.castSucc id) (ncFRPNega q D bE ℓ₁ pos a)
    let xSel : PolyN (ZMod q) D → (Fin κ → PolyN (ZMod q) D) → NCProverNega q D E (ℓ₀ + ℓ₁) ν →
        NCPathT E (ℓ₀ + ℓ₁) → Fin (ℓ₁ * ν + ν + 1) → PolyN (ZMod q) D :=
      fun v cm P ρ => Fin.snoc (α := fun _ => PolyN (ZMod q) D) (ncXRPNega q D bE ℓ₀ ℓ₁ cm P ρ) v
    RelStepSoundFor (negaNorm q D) Ch S t k d γ ϱ Z (b - 1) A g (ncGridT (ℓ₀ + ℓ₁) SE)
        (ncAcceptsNega q D hmon bE ℓ₀ ℓ₁ b idx) (xSel 0) ∧
      RelStepSoundFor (negaNorm q D) Ch S t k d γ ϱ Z (b - 1) A g (ncGridT (ℓ₀ + ℓ₁) SE)
        (ncAcceptsNega q D hmon bE ℓ₀ ℓ₁ b idx) (xSel 1)

/-- `RPSoundFor` gives `RangeTightFor`. -/
theorem rangeTightFor_of_rpSoundFor {R : Type u} [CommRing R] {N : NormModel R}
    {κ m n mRP nG : ℕ} {A : Matrix (Fin κ) (Fin m) R} {f : Fin n → MvPolynomial (Fin m) R}
    {g : Fin nG → MvPolynomial (Fin mRP ⊕ Fin m) R} {B Bext ϱ : ℕ} {Path Prover : Type v}
    {grid : Set Path} {accepts : (Fin κ → R) → Prover → Path → Prop}
    {xRP : (Fin κ → R) → Prover → Path → Fin mRP → R}
    (h : RPSoundFor N A f g B Bext ϱ grid accepts xRP) :
    RangeTightFor N A g B Bext ϱ grid accepts xRP :=
  fun cm P wbar s hP => (h cm P wbar s hP).2.1

theorem gatedSteps : GatedSteps.{v} := by
  intro q D _ _ hmon E _ _ ν bE SE ℓ₀ ℓ₁ n' M b κ n t k d γ ϱ Z idx pos Ch S A f hM hb hcard g
    xSel
  obtain ⟨-, hs1, -, hs0, -, -⟩ := gatedNC.{v} q D hmon E ν bE SE ℓ₀ ℓ₁ n' M b κ n (2 * ϱ * γ)
    (Z * ϱ ^ 2) (Finset.univ.sup fun i => (f i).totalDegree) idx pos A f hM hb hcard
    (fun i => Finset.le_sup (f := fun i => (f i).totalDegree) (Finset.mem_univ i))
  exact ⟨relStepSound.{0, v} _ _ Ch S κ n' (ℓ₁ * ν + ν + 1) (n + ν) t k d γ ϱ Z (b - 1) A g _ _ _
      _ _ (rangeTightFor_of_rpSoundFor hs0),
    relStepSound.{0, v} _ _ Ch S κ n' (ℓ₁ * ν + ν + 1) (n + ν) t k d γ ϱ Z (b - 1) A g _ _ _ _ _
      (rangeTightFor_of_rpSoundFor hs1)⟩

/-- `step_sound_for`, the step's special soundness with outputs of slack `1`, applies to sub-digit
folds with the library's Π_NC on the gated system over v1's ring (`ncCoeffGated_digit`): its
range-proof hypothesis is `ncCoeffGated_digit`'s soundness, and the rest are the step's own. -/
example {q D M : ℕ} [Fact q.Prime] [NeZero D] {E : Type} [Field E] [Algebra (ZMod q) E] {ν : ℕ}
    (bE : Module.Basis (Fin ν) (ZMod q) E) {ℓ₀ ℓ₁ n' n κ t k b : ℕ} (hM : D ≤ M) (hb : 1 ≤ b)
    {SE : Finset E} (hcardE : 2 * b < SE.card) (idx : (Fin ℓ₀ → Bool) ≃ Fin M)
    (pos : (Fin ℓ₁ → Bool) ≃ Fin n') (A : Matrix (Fin κ) (Fin n') (NegaQ q D))
    (f : Fin n → MvPolynomial (Fin n') (NegaQ q D))
    (Ch : ChallengeSet (negaNorm q D)) {S : Finset (NegaQ q D)} (hSC : S ⊆ Ch.C) {d γ : ℕ}
    (hd : 1 ≤ d) (hcard : d < S.card) (hcardt : 2 ^ t - 1 < S.card) (hn : n + ν ≤ 2 ^ t)
    (hdeg : ∀ i, ((ncCoeffVerifier (κ := κ) (negaCoeffRep q D) bE (negaCtTwist E D) b SE idx
      pos).gated f i).totalDegree ≤ d)
    (inp : StepInput (NegaQ q D) κ (ℓ₁ * ν + ν + 1) t k)
    (P : StepProver (NegaQ q D) n' t k (NCPath E (ℓ₀ + ℓ₁))
      (NCCoeffProver (NegaQ q D) E (ℓ₀ + ℓ₁) ν)) :=
  step_sound_for (k := k) Ch _ (ncCoeffGated_digit (negaCoeffRep q D) bE (negaCtTwist E D)
    (by have := NeZero.ne D; omega) hM negaNorm_norm_le_iff hb hcardE idx pos A f (2 * γ)
    (2 * Ch.T)).2 hSC hd hcard hcardt hn hdeg le_rfl le_rfl (inp := inp) (P := P)

/-! ## 2. Sub-digits -/

/-- Balanced sub-digits over the integers (DR-004 item 1). For `0 < B_s ≤ 2B_d + 1`, every
integer `x` with `|x| ≤ B_d ∑_{i<s} B_s^i` is `∑_{i<s} B_s^i d_i` with every `|d_i| ≤ B_d`, and
no integer of larger absolute value is. At v1, `B_s = 25 = 2 · 12 + 1` and the digits of norm at
most `b − 1 = 303 ≤ 12 · (1 + 25) = 312` split into two of them. -/
def BalancedDigits : Prop :=
  (∀ Bs Bd s : ℕ, 0 < Bs → Bs ≤ 2 * Bd + 1 → ∀ x : ℤ,
      |x| ≤ (Bd : ℤ) * ∑ i ∈ range s, (Bs : ℤ) ^ i →
      ∃ d : Fin s → ℤ, (∀ i, |d i| ≤ Bd) ∧ x = ∑ i : Fin s, (Bs : ℤ) ^ (i : ℕ) * d i) ∧
    (∀ Bs Bd s : ℕ, ∀ d : Fin s → ℤ, (∀ i, |d i| ≤ Bd) →
      |∑ i : Fin s, (Bs : ℤ) ^ (i : ℕ) * d i| ≤ (Bd : ℤ) * ∑ i ∈ range s, (Bs : ℤ) ^ i) ∧
    v1Boot.Bs = 2 * v1Boot.Bd + 1 ∧ v1Boot.b - 1 = 303 ∧ v1Boot.Bd * (1 + v1Boot.Bs) = 312 ∧
    v1Boot.b - 1 ≤ v1Boot.Bd * ∑ i ∈ range v1Boot.s, v1Boot.Bs ^ i

theorem balancedDigits : BalancedDigits :=
  ⟨fun _ _ _ hBs0 hBs _ hx => Int.exists_balancedDigits hBs0 hBs hx,
    fun _ _ _ _ hd => Int.abs_sum_balancedDigits_le hd, by decide, by decide, by decide, by decide⟩

/-- Balanced sub-digits in `ℤ_q[X]/(X^D + 1)` (DR-004 items 1 and 5): if every centred
coefficient of `x = ∑_i c_i θ^i` has absolute value at most `γ ≤ B_d ∑_{i<s} B_s^i` and
`0 < B_s ≤ 2B_d + 1`, then `x = ∑_{i<s} B_s^i x_i` where every `x_i` has centred coefficients of
absolute value at most `B_d`. -/
def NegaBalancedSubDigits : Prop :=
  ∀ (q D : ℕ) [Fact (1 < q)] [NeZero D] (γ Bs Bd s : ℕ) (c : Fin D → ZMod q),
    (∀ i, (c i).valMinAbs.natAbs ≤ γ) → 0 < Bs → Bs ≤ 2 * Bd + 1 →
    γ ≤ Bd * ∑ i ∈ range s, Bs ^ i →
    ∃ d : Fin s → Fin D → ZMod q, (∀ j i, (d j i).valMinAbs.natAbs ≤ Bd) ∧
      elN (ZMod q) D c = ∑ j : Fin s, (Bs : PolyN (ZMod q) D) ^ (j : ℕ) * elN (ZMod q) D (d j)

theorem negaBalancedSubDigits : NegaBalancedSubDigits := by
  intro q D _ _ γ Bs Bd s c hc hBs0 hBs hγ
  have hx : negaInfNorm ((Nega.cf (ZMod q) D).symm c) ≤ γ := by
    rw [negaInfNorm_cf_symm]
    exact Finset.sup_le fun i _ => hc i
  obtain ⟨xs, hxs, hnorm⟩ := exists_balancedDigits_basis hBs0 hBs hx hγ
  refine ⟨fun j => Nega.cf (ZMod q) D (xs j), fun j i => ?_, ?_⟩
  · exact (negaInfNorm_le_iff.mp (hnorm j)) i
  · rw [elN_eq_cf_symm]
    simp only [LinearEquiv.symm_apply_apply]
    exact hxs

/-- The recombination check on honest sub-digit commitments (DR-004 item 1). For digits
`w_j = ∑_{i<s} B_s^i w_{j,i}`, list the commitments `A w_{j,i}` digit by digit, entry `j s + i`
(the library's `subDigitList`). The list has `(k + 1)s` entries, entry `j s + i` is `A w_{j,i}`,
and `∑_{i<s} B_s^i t_{j s + i} = A w_j`, which is the verifier's check (`recombine`). -/
def SubDigitRecombination : Prop :=
  ∀ (R : Type u) [CommRing R] (κ m k s Bs : ℕ) (A : Matrix (Fin κ) (Fin m) R)
    (ws : Fin (k + 1) → Fin m → R) (sd : Fin (k + 1) → Fin s → Fin m → R),
    (∀ j, ∑ i : Fin s, (Bs : R) ^ (i : ℕ) • sd j i = ws j) →
    let L : List (Fin κ → R) := List.ofFn fun p : Fin ((k + 1) * s) =>
      A *ᵥ sd (finProdFinEquiv.symm p).1 (finProdFinEquiv.symm p).2
    L.length = (k + 1) * s ∧
      (∀ (j : Fin (k + 1)) (i : Fin s), L.getD ((j : ℕ) * s + i) 0 = A *ᵥ sd j i) ∧
      ∀ j : Fin (k + 1), ∑ i : Fin s, (Bs : R) ^ (i : ℕ) • L.getD ((j : ℕ) * s + i) 0 = A *ᵥ ws j

theorem subDigitRecombination : SubDigitRecombination.{u} := by
  intro R _ κ m k s Bs A ws sd h L
  refine ⟨length_subDigitList (k := k) s fun j i => A *ᵥ sd j i,
    fun j i => getD_subDigitList (fun j i => A *ᵥ sd j i) 0 j i, fun j => ?_⟩
  exact recombine_commit (R := R) A Bs h j

/-! ## 3. Completeness of the repaired schedule -/

/-- The repaired state machine against P3's (`Spec.Folding.V1.Schedule`, pinned by
`ScheduleFoldStep` and `ScheduleBootStep`), for an accumulator `a` with pending sub-digits.
1. A fold is P3's fold, and leaves the pending sub-digits alone.
2. A boot is P3's boot. It leaves pending the sub-digits `w_{j,i} = sDigits (wDigits w j) i` of
   the digits of `a`'s witness, with their commitments `A w_{j,i}`, entry `j s + i`. Its check is
   P3's and the recombination check: `(k + 1)s` commitments with
   `∑_{i<s} B_s^i t_{j s + i} = A w_j`, the digit commitment of P3's honest message.
3. A sub-digit fold with the pending `(t, w_d)` first runs `V_d` on `t` along `ρ` and then P3's
   fold of the fresh instance `(t, x_RP(t, P_d, ρ))` with witness `w_d`, with growth `T B_d`. Its
   check is `V_d`'s acceptance and P3's fold check.
4. With nothing pending a sub-digit fold fails its check. -/
def RepairedSteps : Prop :=
  ∀ (R : Type u) [CommRing R] (κ m mRP n t k : ℕ) (Path Prover : Type v) (nD : ℕ)
    (S : RScheme R κ m mRP n k Path Prover nD) (a : RState R κ m mRP t),
    let sd : Fin ((k + 1) * S.s) → Fin m → R := fun p =>
      S.sDigits (S.wDigits a.w (finProdFinEquiv.symm p).1) (finProdFinEquiv.symm p).2
    (∀ (fresh : FoldInst R κ mRP) (w : Fin m → R) (δ α c : R),
      S.step a (.fold fresh w δ α c) = ⟨S.toScheme.step a.toAccState (.fold fresh w δ α c), a.pend⟩ ∧
        (S.checks a (.fold fresh w δ α c) ↔
          S.toScheme.checks a.toAccState (.fold fresh w δ α c))) ∧
    (∀ y : Fin k → R,
      S.step a (.boot y) =
          ⟨S.toScheme.step a.toAccState (.boot y), List.ofFn fun p => (S.A *ᵥ sd p, sd p)⟩ ∧
        (S.checks a (.boot y) ↔ S.toScheme.checks a.toAccState (.boot y) ∧
          (List.ofFn fun p => S.A *ᵥ sd p).length = (k + 1) * S.s ∧
          ∀ j : Fin (k + 1), ∑ i : Fin S.s, (S.Bs : R) ^ (i : ℕ) •
            (List.ofFn fun p => S.A *ᵥ sd p).getD ((j : ℕ) * S.s + i) 0 = S.A *ᵥ S.wDigits a.w j)) ∧
    (∀ (ρ : Path) (δ α c : R) (cm : Fin κ → R) (wd : Fin m → R)
        (rest : List ((Fin κ → R) × (Fin m → R))), a.pend = (cm, wd) :: rest →
      S.step a (.dfold ρ δ α c) =
          ⟨⟨(S.toScheme.step a.toAccState (.fold ⟨cm, S.Vd.xRP cm (S.hd cm wd) ρ⟩ wd δ α c)).inst,
            (S.toScheme.step a.toAccState (.fold ⟨cm, S.Vd.xRP cm (S.hd cm wd) ρ⟩ wd δ α c)).w,
            a.bound + S.T * S.Bd⟩, rest⟩ ∧
        (S.checks a (.dfold ρ δ α c) ↔ S.Vd.accepts cm (S.hd cm wd) ρ ∧
          S.toScheme.checks a.toAccState (.fold ⟨cm, S.Vd.xRP cm (S.hd cm wd) ρ⟩ wd δ α c))) ∧
    ∀ (ρ : Path) (δ α c : R), a.pend = [] → ¬ S.checks a (.dfold ρ δ α c)

theorem repairedSteps : RepairedSteps.{u, v} := by
  intro R _ κ m mRP n t k Path Prover nD S a sd
  refine ⟨fun fresh w δ α c => ⟨rfl, Iff.rfl⟩, fun y => ⟨rfl, ?_⟩, fun ρ δ α c cm wd rest h => ?_,
    fun ρ δ α c h => ?_⟩
  · have hmap : (S.subPend a.w).map Prod.fst = List.ofFn fun p => S.A *ᵥ sd p := by
      rw [RScheme.subPend, map_subDigitList]
      rfl
    simp only [RScheme.checks, hmap]
    rfl
  · obtain ⟨a, pend⟩ := a
    simp only at h
    subst h
    exact ⟨rfl, Iff.rfl⟩
  · obtain ⟨a, pend⟩ := a
    simp only at h
    subst h
    exact id

/-- The repaired run claim for one scheme `S`, run length `L` and ceiling `γ_max`. Start from an
accumulator `a₀` with nothing pending, valid with its tracked bound, at most
`(2Tk + 1)(b − 1) + (k + 1)s T B_d`. Run a schedule `l` in which every `L + 1` consecutive steps
contain a boot, each boot repaired (`repair`) with its `(k + 1)s` sub-digit folds at the paths and
challenges `dch`, with honest fresh inputs and challenges from `C`. Then every accumulator of the
run, `a₀` and the output of each step, is valid with its tracked bound, that bound is at most
`γ_max`, every pending sub-digit opens its commitment with norm at most `B_d`, and every check of
the run passes. -/
def RepairedScheduleRun {R : Type u} [CommRing R] (N : NormModel R) (Ch : ChallengeSet N)
    {κ m mRP n k : ℕ} {Path Prover : Type v} {nD : ℕ} (S : RScheme R κ m mRP n k Path Prover nD)
    (t L γmax : ℕ) : Prop :=
  ∀ (a₀ : RState R κ m mRP t) (l : List (Step R κ m mRP k))
    (dch : ℕ → Fin ((k + 1) * S.s) → Path × R × R × R),
    a₀.pend = [] → a₀.bound ≤ (2 * S.T * k + 1) * (S.b - 1) + (k + 1) * S.s * (S.T * S.Bd) →
    AccValid N S.toScheme a₀.bound a₀.toAccState →
    (∀ l' : List (Step R κ m mRP k), l' <:+: l → L < l'.length → ∃ y, Step.boot y ∈ l') →
    (∀ st ∈ l, match st with
      | .fold fresh w _ _ c => S.A *ᵥ w = fresh.cm ∧ (∀ i, N.norm (w i) ≤ S.B) ∧
          (∀ i, eval (Sum.elim fresh.x w) (S.f i) = 0) ∧ c ∈ Ch.C
      | .boot y => ∀ j, y j ∈ Ch.C) →
    (∀ i j, (dch i j).2.2.2 ∈ Ch.C) →
    (∀ a ∈ S.run a₀ (repair ((k + 1) * S.s) dch 0 l), a.bound ≤ γmax ∧
      AccValid N S.toScheme a.bound a.toAccState ∧
      ∀ x ∈ a.pend, S.A *ᵥ x.2 = x.1 ∧ ∀ i, N.norm (x.2 i) ≤ S.Bd) ∧
      S.Accepts a₀ (repair ((k + 1) * S.s) dch 0 l)

/-- Completeness of every repaired schedule for one ring, norm model and challenge set `C` with
expansion factor `T_C`. Let `1 ≤ T_C ≤ T`, `deg f_i ≤ d` and `f(0) = 0` for the fold system, let
the sub-digits' range proof `V_d` be complete for `A w = t`, `‖w‖ ≤ B_d` into `Ξ^fold_f`, and let
DR-004's budget `(2Tk + 1)(b − 1) + (k + 1)s T B_d + L T B ≤ γ_max` hold. Let the prover's digit
map give digits `w = ∑_j b^j w_j`, `‖w_j‖ ≤ b − 1`, of every witness of norm at most `γ_max`, the
verifier's digit map reassemble every `x_RP`, and the prover's sub-digit map split every digit of
norm at most `b − 1` into `w = ∑_{i<s} B_s^i w_i` with `‖w_i‖ ≤ B_d`. Then `RepairedScheduleRun`
holds. -/
def RepairedScheduleCompleteAt (R : Type u) [CommRing R] (N : NormModel R) (Ch : ChallengeSet N) :
    Prop :=
  ∀ (κ m mRP n t k : ℕ) (Path Prover : Type v) (nD : ℕ)
    (S : RScheme R κ m mRP n k Path Prover nD) (L γmax : ℕ),
    1 ≤ Ch.T → Ch.T ≤ S.T → (∀ i, (S.f i).totalDegree ≤ S.d) → (∀ i, eval 0 (S.f i) = 0) →
    (∀ (cm : Fin κ → R) (w : Fin m → R), S.A *ᵥ w = cm → (∀ i, N.norm (w i) ≤ S.Bd) →
      ∀ ρ : Path, S.Vd.accepts cm (S.hd cm w) ρ ∧
        ∀ i, eval (Sum.elim (S.Vd.xRP cm (S.hd cm w) ρ) w) (S.f i) = 0) →
    (2 * S.T * k + 1) * (S.b - 1) + (k + 1) * S.s * (S.T * S.Bd) + L * S.T * S.B ≤ γmax →
    (∀ w : Fin m → R, (∀ i, N.norm (w i) ≤ γmax) →
      ∑ j : Fin (k + 1), (S.b : R) ^ (j : ℕ) • S.wDigits w j = w ∧
        ∀ j i, N.norm (S.wDigits w j i) ≤ S.b - 1) →
    (∀ x : Fin mRP → R, ∑ j : Fin (k + 1), (S.b : R) ^ (j : ℕ) • S.xDigits x j = x) →
    (∀ w : Fin m → R, (∀ i, N.norm (w i) ≤ S.b - 1) →
      ∑ i : Fin S.s, (S.Bs : R) ^ (i : ℕ) • S.sDigits w i = w ∧
        ∀ i j, N.norm (S.sDigits w i j) ≤ S.Bd) →
    RepairedScheduleRun N Ch S t L γmax

/-- Completeness of every repaired schedule (item 3 of the R1 brief, DR-002 item 1 under DR-004),
over every commutative ring with a norm model and a challenge set. -/
def RepairedScheduleComplete : Prop :=
  ∀ (R : Type u) [CommRing R] (N : NormModel R) (Ch : ChallengeSet N),
    RepairedScheduleCompleteAt.{u, v} R N Ch

/-- The steps of a repaired schedule are honest when its fresh inputs and challenges are. -/
theorem honest_repair {R : Type u} [CommRing R] {N : NormModel R} {Ch : ChallengeSet N}
    {κ m mRP n k : ℕ} {Path Prover : Type v} {nD : ℕ} (S : RScheme R κ m mRP n k Path Prover nD)
    {np : ℕ} {dch : ℕ → Fin np → Path × R × R × R} (hdch : ∀ i j, (dch i j).2.2.2 ∈ Ch.C) :
    ∀ (l : List (Step R κ m mRP k)) (i : ℕ), (∀ st ∈ l, S.toScheme.Honest N Ch st) →
      ∀ x ∈ repair np dch i l, S.Honest N Ch x
  | [], _, _, x, hx => absurd hx List.not_mem_nil
  | .fold fresh w δ α c :: l, i, hh, x, hx => by
    rcases List.mem_cons.mp hx with rfl | hx
    · exact hh _ List.mem_cons_self
    · exact honest_repair S hdch l i (fun st h => hh st (List.mem_cons_of_mem _ h)) x hx
  | .boot y :: l, i, hh, x, hx => by
    rcases List.mem_cons.mp hx with rfl | hx
    · exact hh _ List.mem_cons_self
    rcases List.mem_append.mp hx with hx | hx
    · obtain ⟨j, rfl⟩ := List.mem_ofFn.mp hx
      exact hdch i j
    · exact honest_repair S hdch l (i + 1) (fun st h => hh st (List.mem_cons_of_mem _ h)) x hx

theorem repairedScheduleComplete : RepairedScheduleComplete.{u, v} := by
  intro R _ N Ch κ m mRP n t k Path Prover nD S L γmax hT1 hT hdeg hf0 hVd hbud hwd hxd hsd a₀ l
    dch hp₀ hb₀ h₀ hwin hhon hdch
  have hVd' : S.Vd.CompleteFor S.hd N S.A ![] S.f S.Bd := fun cm w hw ρ => by
    obtain ⟨hA, hn, -⟩ := hw
    obtain ⟨h1, h2⟩ := hVd cm w hA (N.vecNorm_le_iff.mp hn) ρ
    exact ⟨h1, N.opNorm_one_le, hA, by rw [one_smul]; exact hn, h2⟩
  have hdig : S.DigitsCorrect N γmax := ⟨fun w hw => by
    obtain ⟨hs, hn⟩ := hwd w (N.vecNorm_le_iff.mp hw)
    exact ⟨hs, fun j => N.vecNorm_le_iff.mpr (hn j)⟩, hxd⟩
  have hsub : S.SubDigitsCorrect N := fun w hw => by
    obtain ⟨hs, hn⟩ := hsd w (N.vecNorm_le_iff.mp hw)
    exact ⟨hs, fun i => N.vecNorm_le_iff.mpr (hn i)⟩
  have hh : ∀ st ∈ l, S.toScheme.Honest N Ch st := fun st hst => by
    have h := hhon st hst
    cases st with
    | fold fresh w δ α c =>
      obtain ⟨hA, hn, hf, hc⟩ := h
      exact ⟨⟨N.opNorm_one_le, hA, by rw [one_smul]; exact N.vecNorm_le_iff.mpr hn, hf⟩, hc⟩
    | boot y => exact h
  have hv₀ : S.Valid N a₀ :=
    ⟨accValid_iff.mp h₀, fun x hx => absurd (hp₀ ▸ hx) List.not_mem_nil⟩
  obtain ⟨hall, hacc⟩ := S.run_complete Ch hT1 hT hdeg hf0 hVd' hbud hdig hsub hv₀ hp₀ hb₀
    (rFoldsWithin_repair dch l 0 0 (foldsWithin_of_window hwin)) (honest_repair S hdch l 0 hh)
  exact ⟨fun a ha => ⟨(hall a ha).2, accValid_iff.mpr (hall a ha).1.1, fun x hx =>
    ⟨((hall a ha).1.2 x hx).1, N.vecNorm_le_iff.mp ((hall a ha).1.2 x hx).2⟩⟩, hacc⟩

/-- Completeness of every repaired schedule over v1's ring `F_q[X]/(X^64 + 1)` at
`q = 2^64 − 59` (DR-022). The norm model with the centred norms and the challenge set
`[−2, 2]^64` with `T_C = 128` satisfy `RepairedScheduleRun` for every repaired scheme with
`T ≥ 128`, `deg f_i ≤ d`, `f(0) = 0` and `V_d` complete for sub-digit claims, under DR-004's
budget, `γ_max + 1 ≤ b^{k+1}`, `0 < B_s ≤ 2B_d + 1` and `b − 1 ≤ B_d ∑_{i<s} B_s^i`. The prover's
digit and sub-digit maps need only find digits and sub-digits whenever some exist; they then do
(`NegaSignedDigits`, `NegaBalancedSubDigits`). -/
def V1RepairedScheduleComplete : Prop :=
  ∃ (M : NormModel (PolyN (ZMod (2 ^ 64 - 59)) 64)) (Ch : ChallengeSet M),
    (∀ c, M.norm (elN (ZMod (2 ^ 64 - 59)) 64 c) =
      univ.sup fun i => (c i).valMinAbs.natAbs) ∧
    (∀ x, x ∈ Ch.C ↔ ∃ c : Fin 64 → ℤ, (∀ i, -2 ≤ c i ∧ c i ≤ 2) ∧
      x = elN (ZMod (2 ^ 64 - 59)) 64 fun i => (c i : ZMod (2 ^ 64 - 59))) ∧
    Ch.T = 128 ∧
    ∀ (κ m mRP n t k : ℕ) (Path Prover : Type v) (nD : ℕ)
      (S : RScheme (PolyN (ZMod (2 ^ 64 - 59)) 64) κ m mRP n k Path Prover nD)
      (L γmax : ℕ),
      128 ≤ S.T → (∀ i, (S.f i).totalDegree ≤ S.d) → (∀ i, eval 0 (S.f i) = 0) →
      (∀ (cm : Fin κ → PolyN (ZMod (2 ^ 64 - 59)) 64)
          (w : Fin m → PolyN (ZMod (2 ^ 64 - 59)) 64),
        S.A *ᵥ w = cm → (∀ i, M.norm (w i) ≤ S.Bd) → ∀ ρ : Path, S.Vd.accepts cm (S.hd cm w) ρ ∧
          ∀ i, eval (Sum.elim (S.Vd.xRP cm (S.hd cm w) ρ) w) (S.f i) = 0) →
      (2 * S.T * k + 1) * (S.b - 1) + (k + 1) * S.s * (S.T * S.Bd) + L * S.T * S.B ≤ γmax →
      γmax + 1 ≤ S.b ^ (k + 1) → 0 < S.Bs → S.Bs ≤ 2 * S.Bd + 1 →
      S.b - 1 ≤ S.Bd * ∑ i ∈ range S.s, S.Bs ^ i →
      (∀ (w : Fin m → PolyN (ZMod (2 ^ 64 - 59)) 64)
          (ws : Fin (k + 1) → Fin m → PolyN (ZMod (2 ^ 64 - 59)) 64),
        ∑ j : Fin (k + 1), (S.b : PolyN (ZMod (2 ^ 64 - 59)) 64) ^ (j : ℕ) • ws j = w →
        (∀ j i, M.norm (ws j i) ≤ S.b - 1) →
        ∑ j : Fin (k + 1), (S.b : PolyN (ZMod (2 ^ 64 - 59)) 64) ^ (j : ℕ) •
            S.wDigits w j = w ∧
          ∀ j i, M.norm (S.wDigits w j i) ≤ S.b - 1) →
      (∀ x, ∑ j : Fin (k + 1), (S.b : PolyN (ZMod (2 ^ 64 - 59)) 64) ^ (j : ℕ) •
        S.xDigits x j = x) →
      (∀ (w : Fin m → PolyN (ZMod (2 ^ 64 - 59)) 64)
          (ws : Fin S.s → Fin m → PolyN (ZMod (2 ^ 64 - 59)) 64),
        ∑ i : Fin S.s, (S.Bs : PolyN (ZMod (2 ^ 64 - 59)) 64) ^ (i : ℕ) • ws i = w →
        (∀ i j, M.norm (ws i j) ≤ S.Bd) →
        ∑ i : Fin S.s, (S.Bs : PolyN (ZMod (2 ^ 64 - 59)) 64) ^ (i : ℕ) •
            S.sDigits w i = w ∧
          ∀ i j, M.norm (S.sDigits w i j) ≤ S.Bd) →
      RepairedScheduleRun M Ch S t L γmax

theorem v1RepairedScheduleComplete : V1RepairedScheduleComplete.{v} := by
  rw [V1RepairedScheduleComplete, ← v1Modulus_eq]
  refine ⟨negaNorm v1Modulus 64, nega64ChallengeSet, fun c => ?_, fun x => ?_,
    nega64ChallengeSet_T, ?_⟩
  · rw [elN_eq_cf_symm, negaNorm_norm, negaInfNorm_cf_symm]
    rfl
  · rw [nega64ChallengeSet_C, elN_eq_cf_symm]
    exact mem_negaChallenges_iff_cf_symm
  intro κ m mRP n t k Path Prover nD S L γmax hT hdeg hf0 hVd hbud hbpow hBs0 hBs hBd hwd hxd hsd
  have hT1 : 1 ≤ nega64ChallengeSet.T := by rw [nega64ChallengeSet_T]; norm_num
  refine repairedScheduleComplete.{0, v} _ (negaNorm v1Modulus 64) nega64ChallengeSet κ
    m mRP n t k Path Prover nD S L γmax hT1 (by rw [nega64ChallengeSet_T]; exact hT) hdeg hf0
    hVd hbud (fun w hw => ?_) hxd (fun w hw => ?_)
  · obtain ⟨ws, hws, hn⟩ := exists_vec_signedDigits_basis
      (b := Nega.basis (ZMod v1Modulus) 64)
      ((negaNorm v1Modulus 64).vecNorm_le_iff.mpr hw) hbpow
    exact hwd w ws hws fun j => (negaNorm v1Modulus 64).vecNorm_le_iff.mp (hn j)
  · obtain ⟨ws, hws, hn⟩ := exists_vec_balancedDigits_basis
      (b := Nega.basis (ZMod v1Modulus) 64) hBs0 hBs
      ((negaNorm v1Modulus 64).vecNorm_le_iff.mpr hw) hBd
    exact hsd w ws hws fun i => (negaNorm v1Modulus 64).vecNorm_le_iff.mp (hn i)

/-- The sub-digit hypothesis can be met over every ring: some map finds sub-digits whenever they
exist (by choice). -/
def SubDigitMapsExist : Prop :=
  ∀ (R : Type u) [CommRing R] (N : NormModel R) (Bs Bd s m : ℕ),
    ∃ sd : (Fin m → R) → Fin s → Fin m → R, ∀ (w : Fin m → R) (ws : Fin s → Fin m → R),
      ∑ i : Fin s, (Bs : R) ^ (i : ℕ) • ws i = w → (∀ i j, N.norm (ws i j) ≤ Bd) →
      ∑ i : Fin s, (Bs : R) ^ (i : ℕ) • sd w i = w ∧ ∀ i j, N.norm (sd w i j) ≤ Bd

theorem subDigitMapsExist : SubDigitMapsExist.{u} := by
  intro R _ N Bs Bd s m
  refine ⟨subDigitsOf N Bs Bd, fun w ws hs hn => ?_⟩
  obtain ⟨h1, h2⟩ := isSubDigits_subDigitsOf ⟨ws, hs, fun i => N.vecNorm_le_iff.mpr (hn i)⟩
  exact ⟨h1, fun i => N.vecNorm_le_iff.mp (h2 i)⟩

/-! ## 4. Non-vacuity of the repaired chain -/

/-- The honest prover's tree over every repaired schedule is accepted (`Chain.Accepts`, the
premise of `ChainExtraction` about the transcripts; DR-004 had this as inferred). Setting: a chain
whose grid lies in `C`, `1 ≤ T_C ≤ T`, `deg f_i ≤ d` and `f(0) = 0` for its fold system; fresh
inputs `(t; w)` with `A w = t`, `‖w‖ ≤ B` and `f'(w) = 0` for constraints `f'` with `f'(0) = 0`;
range proofs complete into the fold system, `V` for fresh inputs and `V_d` for sub-digit claims
(`A w = t`, `‖w‖ ≤ B_d`); DR-004's budget `(2Tk + 1)(b − 1) + (k + 1)s T B_d + L T B ≤ γ_max`;
digit maps correct up to `γ_max`; and a sub-digit map that splits every digit of norm at most
`b − 1` into sub-digits of norm at most `B_d`. For every schedule in which every `L + 1`
consecutive steps contain a boot, every list of honest fresh inputs and every valid accumulator of
bound at most `(2Tk + 1)(b − 1) + (k + 1)s T B_d`, the verifier accepts the honest tree
`Chain.honestTree` of shape `repairKinds s l`, from nothing pending. -/
def HonestChainAccepts : Prop :=
  ∀ (R : Type u) [CommRing R] (κ m mRP n t k nV nD : ℕ) (Path Prover : Type v)
    (C : Chain R κ m mRP n k Path Prover nV nD) (Ch : ChallengeSet C.N) (n' : ℕ)
    (f' : Fin n' → MvPolynomial (Fin m) R) (honV honD : (Fin κ → R) → (Fin m → R) → Prover)
    (sDig : (Fin m → R) → Fin C.s → Fin m → R) (L : ℕ),
    C.grid ⊆ Ch.C → 1 ≤ Ch.T → Ch.T ≤ C.S.T → (∀ i, (C.S.f i).totalDegree ≤ C.S.d) →
    (∀ i, eval 0 (C.S.f i) = 0) → (∀ i, eval 0 (f' i) = 0) →
    (∀ (cm : Fin κ → R) (w : Fin m → R), C.S.A *ᵥ w = cm → (∀ i, C.N.norm (w i) ≤ C.S.B) →
      (∀ i, eval w (f' i) = 0) → ∀ ρ : Path, C.V.accepts cm (honV cm w) ρ ∧
        ∀ i, eval (Sum.elim (C.V.xRP cm (honV cm w) ρ) w) (C.S.f i) = 0) →
    (∀ (cm : Fin κ → R) (w : Fin m → R), C.S.A *ᵥ w = cm → (∀ i, C.N.norm (w i) ≤ C.Bd) →
      ∀ ρ : Path, C.Vd.accepts cm (honD cm w) ρ ∧
        ∀ i, eval (Sum.elim (C.Vd.xRP cm (honD cm w) ρ) w) (C.S.f i) = 0) →
    (2 * C.S.T * k + 1) * (C.S.b - 1) + (k + 1) * C.s * (C.S.T * C.Bd) + L * C.S.T * C.S.B ≤
      C.γmax →
    (∀ w : Fin m → R, (∀ i, C.N.norm (w i) ≤ C.γmax) →
      ∑ j : Fin (k + 1), (C.S.b : R) ^ (j : ℕ) • C.S.wDigits w j = w ∧
        ∀ j i, C.N.norm (C.S.wDigits w j i) ≤ C.S.b - 1) →
    (∀ x : Fin mRP → R, ∑ j : Fin (k + 1), (C.S.b : R) ^ (j : ℕ) • C.S.xDigits x j = x) →
    (∀ w : Fin m → R, (∀ i, C.N.norm (w i) ≤ C.S.b - 1) →
      ∑ i : Fin C.s, (C.Bs : R) ^ (i : ℕ) • sDig w i = w ∧ ∀ i j, C.N.norm (sDig w i j) ≤ C.Bd) →
    ∀ (l : List (Step R κ m mRP k)) (fr : List ((Fin κ → R) × (Fin m → R)))
      (inst : HAccInst R κ mRP t) (w : Fin m → R) (γ₀ : ℕ),
      (∀ l' : List (Step R κ m mRP k), l' <:+: l → L < l'.length → ∃ y, Step.boot y ∈ l') →
      (∀ x ∈ fr, C.S.A *ᵥ x.2 = x.1 ∧ (∀ i, C.N.norm (x.2 i) ≤ C.S.B) ∧ ∀ i, eval x.2 (f' i) = 0) →
      γ₀ ≤ (2 * C.S.T * k + 1) * (C.S.b - 1) + (k + 1) * C.s * (C.S.T * C.Bd) →
      AccValid C.N C.S γ₀ ⟨inst, w, γ₀⟩ →
      C.Accepts [] inst (C.honestTree honV honD sDig (repairKinds C.s l) fr [] inst w)

theorem honestChainAccepts : HonestChainAccepts.{u, v} := by
  intro R _ κ m mRP n t k nV nD Path Prover C Ch n' f' honV honD sDig L hSC hT1 hT hdeg hf0 hf'0
    hV hVd hbud hwd hxd hsd l fr inst w γ₀ hwin hfr hγ₀ hacc
  have hV' : C.V.CompleteFor honV C.N C.S.A f' C.S.f C.S.B := fun cm w hw ρ => by
    obtain ⟨hA, hn, hf⟩ := hw
    obtain ⟨h1, h2⟩ := hV cm w hA (C.N.vecNorm_le_iff.mp hn) hf ρ
    exact ⟨h1, C.N.opNorm_one_le, hA, by rw [one_smul]; exact hn, h2⟩
  have hVd' : C.Vd.CompleteFor honD C.N C.S.A ![] C.S.f C.Bd := fun cm w hw ρ => by
    obtain ⟨hA, hn, -⟩ := hw
    obtain ⟨h1, h2⟩ := hVd cm w hA (C.N.vecNorm_le_iff.mp hn) ρ
    exact ⟨h1, C.N.opNorm_one_le, hA, by rw [one_smul]; exact hn, h2⟩
  have hdig : C.S.DigitsCorrect C.N C.γmax := ⟨fun w hw => by
    obtain ⟨hs, hn⟩ := hwd w (C.N.vecNorm_le_iff.mp hw)
    exact ⟨hs, fun j => C.N.vecNorm_le_iff.mpr (hn j)⟩, hxd⟩
  refine C.honestTree_accepts Ch hSC hT1 hT hdeg hf0 hf'0 hV' hVd' hbud hdig (fun w hw => ?_)
    (repairKinds C.s l) 0 0 fr [] inst w γ₀
    (Chain.plan_repairKinds l 0 (foldsWithin_of_window hwin)) (Nat.zero_le _) rfl
    (fun x hx => ⟨(hfr x hx).1, C.N.vecNorm_le_iff.mpr (hfr x hx).2.1, (hfr x hx).2.2⟩)
    (fun x hx => absurd hx List.not_mem_nil) (accValid_iff.mp hacc) (by omega)
  obtain ⟨hs, hn⟩ := hsd w (C.N.vecNorm_le_iff.mp hw)
  exact ⟨hs, fun i => C.N.vecNorm_le_iff.mpr (hn i)⟩

section V1Instance

/-! The fixed instance of `RepairedChainNonVacuous`: v1's ring `F_q[X]/(X^64 + 1)` with
`q = 2^64 − 59`, the challenges `[−2, 2]^64`, a one-entry witness (`m = 1`) with the row
`f'(w) = w² − w`, and Π_NC over `E = ℤ_q` (`ν = 1`, `ℓ₀ = 6`, the 64 coefficients in 64 slots,
`ℓ₁ = 0`) with challenges from all of `ℤ_q`, at range `B + 1 = 2` for fresh inputs and
`B_d + 1 = 13` for sub-digits. The scheme has the deferred boot's `T = 128`, `B = 1`, `b = 304`,
`k' = 2`, `s = 2`, `B_s = 25`, `B_d = 12`, `L = 64` and `γ_max = 92207`, and the fold degree
`3 = max(deg f' + 1, ℓ₁ + 1)`. -/

/-- `ℤ_q` as Π_NC's field, with the basis `1`. -/
noncomputable def bE₁ : Module.Basis (Fin 1) (ZMod v1Modulus) (ZMod v1Modulus) :=
  Module.Basis.singleton (Fin 1) _

/-- The coefficient slots `{0,1}^6 ≃ Fin 64`. -/
noncomputable def idx₆ : (Fin 6 → Bool) ≃ Fin 64 :=
  Fintype.equivFinOfCardEq (by simp)

/-- The position of a one-entry witness. -/
def pos₀ : (Fin 0 → Bool) ≃ Fin 1 :=
  Equiv.ofUnique _ _

/-- Π_NC at range `b` on a one-entry witness, with challenges from all of `ℤ_q`. -/
noncomputable def ncV (b : ℕ) :
    RangeVerifier (NegaQ v1Modulus 64) 1 1 (0 * 1 + 1) 1
      (NCPath (ZMod v1Modulus) (6 + 0))
      (NCCoeffProver (NegaQ v1Modulus 64) (ZMod v1Modulus) (6 + 0) 1) :=
  ncCoeffVerifier (negaCoeffRep v1Modulus 64) bE₁ (negaCtTwist (ZMod v1Modulus) 64) b
    Finset.univ idx₆ pos₀

/-- The fresh constraint `w² − w`. -/
noncomputable def boolRow : Fin 1 → MvPolynomial (Fin 1) (NegaQ v1Modulus 64) :=
  fun _ => X 0 * X 0 - X 0

/-- The challenge set `[−2, 2]^64` of v1's ring, `T = 128`. It is irreducible: unfolding it during
unification makes the elaborator evaluate its `5^64` elements. -/
@[irreducible] noncomputable def v1Ch : ChallengeSet (negaNorm v1Modulus 64) :=
  nega64ChallengeSet

/-- The chain at the deferred boot's DR-004 parameters, with Π_NC on the gated system. -/
noncomputable def v1Chain : Chain (NegaQ v1Modulus 64) 1 1 (0 * 1 + 1 + 1) (1 + 1) 1
    (NCPath (ZMod v1Modulus) (6 + 0))
    (NCCoeffProver (NegaQ v1Modulus 64) (ZMod v1Modulus) (6 + 0) 1) 1 1 where
  S := ⟨1, (ncV 2).gated boolRow, 3, 304, signedDigitsOf (negaNorm v1Modulus 64) 304,
    headDigits, 128, 1⟩
  N := negaNorm v1Modulus 64
  grid := v1Ch.C
  V := (ncV 2).withSel 1
  Vd := (ncV 13).withSel 0
  Bd := 12
  s := 2
  Bs := 25
  γmax := 92207

/-- The schedule fold, boot, fold. -/
noncomputable def v1Sched : List (Step (NegaQ v1Modulus 64) 1 1 (0 * 1 + 1 + 1) 1) :=
  [.fold ⟨0, 0⟩ 0 0 0 0, .boot 0, .fold ⟨0, 0⟩ 0 0 0 0]

/-- The initial accumulator, witness `0`. -/
noncomputable def v1Inst : HAccInst (NegaQ v1Modulus 64) 1 (0 * 1 + 1 + 1) 1 :=
  ⟨⟨(1 : Matrix (Fin 1) (Fin 1) (NegaQ v1Modulus 64)) *ᵥ 0, 0, 0,
    ∑ i : Fin (1 + 1), pow (0 : Fin 1 → NegaQ v1Modulus 64) i *
      eval (Option.elim' 1 (Sum.elim 0 0)) (homogenize 3 (v1Chain.S.f i))⟩, 1⟩

/-- The fresh witness `1`, which satisfies `w² − w = 0` with `‖1‖ = 1`. -/
noncomputable def one₁ : Fin 1 → NegaQ v1Modulus 64 := fun _ => 1

/-- The honest prover's tree over the schedule under `repairKinds`: fold, repaired boot, four digit
folds, fold. -/
noncomputable def v1Tree : Tree (NegaQ v1Modulus 64) 1 1 (0 * 1 + 1 + 1) 1 1
    (NCPath (ZMod v1Modulus) (6 + 0))
    (NCCoeffProver (NegaQ v1Modulus 64) (ZMod v1Modulus) (6 + 0) 1)
    (repairKinds 2 v1Sched) :=
  v1Chain.honestTree (fun _ w => ncCoeffHonest (negaCoeffRep v1Modulus 64) bE₁ 2 idx₆ pos₀ w)
    (fun _ w => ncCoeffHonest (negaCoeffRep v1Modulus 64) bE₁ 13 idx₆ pos₀ w)
    (subDigitsOf (negaNorm v1Modulus 64) 25 12)
    (repairKinds 2 v1Sched) [(1 *ᵥ one₁, one₁), (1 *ᵥ one₁, one₁)] [] v1Inst 0

theorem card_univ_zmod_v1 :
    (Finset.univ : Finset (ZMod v1Modulus)).card = v1Modulus := by
  rw [Finset.card_univ, ZMod.card]

theorem v1Ch_T : v1Ch.T = 128 := by
  unfold v1Ch
  exact nega64ChallengeSet_T

theorem card_v1Ch : v1Ch.C.card = 5 ^ 64 := by
  unfold v1Ch
  exact nega64ChallengeSet_C ▸ card_nega64Challenges

theorem card_v1Chain_grid : v1Chain.grid.card = 5 ^ 64 :=
  card_v1Ch

/-- Two distinct challenges. They are taken from the cardinality: a membership statement about a
named element would make the elaborator evaluate the `5^64`-element set. -/
theorem exists_two_chal : ∃ a ∈ v1Ch.C, ∃ b ∈ v1Ch.C, a ≠ b :=
  Finset.one_lt_card.mp (by rw [card_v1Ch]; norm_num)

theorem totalDegree_boolRow (i : Fin 1) : (boolRow i).totalDegree ≤ 2 := by
  refine (totalDegree_sub _ _).trans (max_le ((totalDegree_mul _ _).trans ?_)
    ((MvPolynomial.totalDegree_X_le _).trans (by norm_num)))
  have := MvPolynomial.totalDegree_X_le (R := NegaQ v1Modulus 64) (0 : Fin 1)
  omega

theorem v1Chain_shape (i : Fin (1 + 1)) :
    (v1Chain.S.f i).totalDegree ≤ 3 ∧ eval 0 (v1Chain.S.f i) = 0 := by
  obtain ⟨h1, h2⟩ := ncCoeffGated_shape (negaCoeffRep v1Modulus 64) bE₁
    (negaCtTwist (ZMod v1Modulus) 64) (κ := 1) (b := 2) (S := Finset.univ) idx₆ pos₀
    totalDegree_boolRow i
  exact ⟨h1.trans (by norm_num), h2⟩

theorem one₁_fresh :
    FreshRel (negaNorm v1Modulus 64) (1 : Matrix (Fin 1) (Fin 1) (NegaQ v1Modulus 64))
      boolRow 1 (1 *ᵥ one₁) one₁ := by
  refine ⟨rfl, (negaNorm v1Modulus 64).vecNorm_le_iff.mpr fun _ =>
    negaInfNorm_le_iff.mpr fun j => ?_, fun _ => by simp [boolRow, one₁]⟩
  show cabs (Nega.cf (ZMod v1Modulus) 64 1 j) ≤ 1
  rw [Nega.cf_one]
  dsimp only
  split_ifs
  · exact cabs_one_le
  · rw [cabs_zero]
    exact zero_le_one

theorem v1Tree_accepts : v1Chain.Accepts [] v1Inst v1Tree := by
  have hE2 : 2 * 2 < (Finset.univ : Finset (ZMod v1Modulus)).card := by
    rw [card_univ_zmod_v1]
    decide
  have hE13 : 2 * 13 < (Finset.univ : Finset (ZMod v1Modulus)).card := by
    rw [card_univ_zmod_v1]
    decide
  have hV : v1Chain.V.CompleteFor
      (fun _ w => ncCoeffHonest (negaCoeffRep v1Modulus 64) bE₁ 2 idx₆ pos₀ w) v1Chain.N
      v1Chain.S.A boolRow v1Chain.S.f v1Chain.S.B :=
    (ncCoeffGated_fresh (negaCoeffRep v1Modulus 64) bE₁
      (negaCtTwist (ZMod v1Modulus) 64) (by norm_num) (by norm_num) negaNorm_norm_le_iff
      (κ := 1) (b := 2) (by norm_num) hE2 idx₆ pos₀ 1 boolRow 0 0).1
  have hVd : v1Chain.Vd.CompleteFor
      (fun _ w => ncCoeffHonest (negaCoeffRep v1Modulus 64) bE₁ 13 idx₆ pos₀ w) v1Chain.N
      v1Chain.S.A ![] v1Chain.S.f v1Chain.Bd :=
    (ncCoeffGated_digit (negaCoeffRep v1Modulus 64) bE₁
      (negaCtTwist (ZMod v1Modulus) 64) (by norm_num) (by norm_num) negaNorm_norm_le_iff
      (κ := 1) (b := 13) (by norm_num) hE13 idx₆ pos₀ 1 boolRow 0 0).1
  have hdig : v1Chain.S.DigitsCorrect v1Chain.N v1Chain.γmax :=
    Scheme.digitsCorrect_nega v1Chain.S (show 92207 + 1 ≤ 304 ^ (1 + 1) by norm_num)
      (fun _ ws hws => isDigits_signedDigitsOf ⟨ws, hws⟩) (sum_headDigits 304)
  have hsub : ∀ w : Fin 1 → NegaQ v1Modulus 64, v1Chain.N.vecNorm w ≤ v1Chain.S.b - 1 →
      ∑ i : Fin v1Chain.s, (v1Chain.Bs : NegaQ v1Modulus 64) ^ (i : ℕ) •
          subDigitsOf (negaNorm v1Modulus 64) 25 12 w i = w ∧
        ∀ i, v1Chain.N.vecNorm (subDigitsOf (negaNorm v1Modulus 64) 25 12 w i) ≤
          v1Chain.Bd :=
    fun w hw => isSubDigits_subDigitsOf (exists_vec_balancedDigits_basis
      (b := Nega.basis (ZMod v1Modulus) 64) (Bs := 25) (Bd := 12) (s := 2) (γ := 303)
      (by norm_num) (by norm_num) hw (by decide))
  refine v1Chain.honestTree_accepts v1Ch (subset_refl _) (by rw [v1Ch_T]; norm_num)
    (by rw [v1Ch_T]; exact le_rfl)
    (fun i => (v1Chain_shape i).1) (fun i => (v1Chain_shape i).2) (n' := 1) (f' := boolRow)
    (fun _ => by simp [boolRow]) hV hVd (L := 64)
    (show (2 * 128 * 1 + 1) * (304 - 1) + (1 + 1) * 2 * (128 * 12) + 64 * 128 * 1 ≤ 92207 by
      norm_num) hdig hsub
    (repairKinds 2 v1Sched) 0 0 [(1 *ᵥ one₁, one₁), (1 *ᵥ one₁, one₁)] [] v1Inst 0 0
    (Chain.plan_repairKinds v1Sched 0 ⟨by norm_num, by norm_num, trivial⟩) (Nat.zero_le _) rfl
    (fun x hx => ?_) (fun x hx => absurd hx List.not_mem_nil) ?_ (Nat.zero_le _)
  · simp only [List.mem_cons, List.not_mem_nil, or_false, or_self] at hx
    rw [hx]
    exact one₁_fresh
  · refine ⟨(negaNorm v1Modulus 64).opNorm_one_le, rfl, ?_, rfl⟩
    rw [one_smul]
    exact (negaNorm v1Modulus 64).vecNorm_le_iff.mpr fun i =>
      (negaNorm v1Modulus 64).norm_zero.le

end V1Instance

/-- `ChainExtraction`'s hypotheses hold together on a repaired run with a boot (DR-004 had this as
inferred), at v1's ring `F_q[X]/(X^64 + 1)` with `q = 2^64 − 59`, challenges with
`T = 128` on a grid of `5^64` elements, and the deferred boot's DR-004 parameters `b = 304`,
`s = 2`, `B_s = 25`, `B_d = 12`: the grid conditions, range proofs tight from every relaxed bound
and slack, a digit map that reassembles every `x_RP`, a valid strategy, and a tree of shape
`repairKinds s l`, for a schedule `l` with a boot, that the verifier accepts. The witness is the
honest prover's tree, on a one-entry witness with one constraint row. The `example` after it feeds
the hypotheses to `chainExtraction`. -/
def RepairedChainNonVacuous : Prop :=
  ∃ (κ m mRP n t nV nD : ℕ) (Path Prover : Type)
    (C : Chain (NegaQ v1Modulus 64) κ m mRP n 1 Path Prover nV nD) (Ch : ChallengeSet C.N)
    (Z : ℕ) (st : Strategy (NegaQ v1Modulus 64) Path 1)
    (sched : List (Step (NegaQ v1Modulus 64) κ m mRP 1))
    (tr : Tree (NegaQ v1Modulus 64) κ m mRP t 1 Path Prover (repairKinds C.s sched))
    (inst : HAccInst (NegaQ v1Modulus 64) κ mRP t),
    (∃ y, Step.boot y ∈ sched) ∧ C.S.b = 304 ∧ C.s = 2 ∧ C.Bs = 25 ∧ C.Bd = 12 ∧ Ch.T = 128 ∧
    C.grid.card = 5 ^ 64 ∧
    C.grid ⊆ Ch.C ∧ 1 ≤ Ch.T ∧ 2 ≤ C.S.d ∧ C.S.d < C.grid.card ∧ 2 ^ t - 1 < C.grid.card ∧
    n ≤ 2 ^ t ∧ (∀ i, (C.S.f i).totalDegree ≤ C.S.d) ∧
    (∀ Bext ϱ, RangeTightFor C.N C.S.A C.S.f C.S.B Bext ϱ C.V.grid C.V.accepts C.V.xRP) ∧
    (∀ Bext ϱ, RangeTightFor C.N C.S.A C.S.f C.Bd Bext ϱ C.Vd.grid C.Vd.accepts C.Vd.xRP) ∧
    (∀ x, ∑ j : Fin (1 + 1), (C.S.b : NegaQ v1Modulus 64) ^ (j : ℕ) • C.S.xDigits x j = x) ∧
    (∀ h, (∀ j, (st.fold h).ρ j ∈ C.V.grid) ∧ (st.fold h).δ ∈ C.grid ∧
      (st.fold h).α ∈ C.grid ∧ (∀ j, (st.fold h).c j ∈ C.grid) ∧ (∀ j, (st.fold h).c' j ∈ C.grid) ∧
      (∀ j, (st.fold h).c j ≠ (st.fold h).c' j) ∧
      ∀ j, C.N.opNorm ((st.fold h).c j - (st.fold h).c' j) ≤ Z) ∧
    (∀ h, (∀ j, (st.dfold h).ρ j ∈ C.Vd.grid) ∧ (st.dfold h).δ ∈ C.grid ∧
      (st.dfold h).α ∈ C.grid ∧ (∀ j, (st.dfold h).c j ∈ C.grid) ∧
      (∀ j, (st.dfold h).c' j ∈ C.grid) ∧ (∀ j, (st.dfold h).c j ≠ (st.dfold h).c' j) ∧
      ∀ j, C.N.opNorm ((st.dfold h).c j - (st.dfold h).c' j) ≤ Z) ∧
    (∀ h, (∀ j, (st.boot h).1 j ∈ C.grid) ∧ (∀ j, (st.boot h).2 j ∈ C.grid) ∧
      (∀ j, (st.boot h).1 j ≠ (st.boot h).2 j) ∧
      ∀ j, C.N.opNorm ((st.boot h).1 j - (st.boot h).2 j) ≤ Z) ∧
    C.Accepts [] inst tr

theorem repairedChainNonVacuous : RepairedChainNonVacuous := by
  have hE2 : 2 * 2 < (Finset.univ : Finset (ZMod v1Modulus)).card := by
    rw [card_univ_zmod_v1]
    decide
  have hE13 : 2 * 13 < (Finset.univ : Finset (ZMod v1Modulus)).card := by
    rw [card_univ_zmod_v1]
    decide
  obtain ⟨c₀, hc₀, c₁, hc₁, hne⟩ := exists_two_chal
  have hgap : (negaNorm v1Modulus 64).opNorm (c₀ - c₁) ≤ 2 * v1Ch.T :=
    v1Ch.opNorm_sub_le hc₀ hc₁
  have hρ : ((fun _ => 0, 0, fun _ => 0) : NCPath (ZMod v1Modulus) (6 + 0)) ∈
      (ncV 2).grid :=
    ⟨fun _ => mem_univ _, mem_univ _, fun _ => mem_univ _⟩
  have hρ' : ((fun _ => 0, 0, fun _ => 0) : NCPath (ZMod v1Modulus) (6 + 0)) ∈
      (ncV 13).grid :=
    ⟨fun _ => mem_univ _, mem_univ _, fun _ => mem_univ _⟩
  refine ⟨1, 1, 0 * 1 + 1 + 1, 1 + 1, 1, 1, 1, _, _, v1Chain, v1Ch, 2 * v1Ch.T,
    ⟨fun _ => ⟨fun _ => (fun _ => 0, 0, fun _ => 0), c₀, c₀, fun _ => c₀, fun _ => c₁⟩,
      fun _ => ⟨fun _ => (fun _ => 0, 0, fun _ => 0), c₀, c₀, fun _ => c₀, fun _ => c₁⟩,
      fun _ => (fun _ => c₀, fun _ => c₁)⟩, v1Sched, v1Tree, v1Inst,
    ⟨0, List.mem_cons_of_mem _ List.mem_cons_self⟩, rfl, rfl, rfl, rfl, v1Ch_T, card_v1Chain_grid,
    subset_refl _, by rw [v1Ch_T]; norm_num, by decide, by rw [card_v1Chain_grid]; decide,
    by rw [card_v1Chain_grid]; decide,
    by decide, fun i => (v1Chain_shape i).1, fun Bext ϱ => ?_, fun Bext ϱ => ?_,
    sum_headDigits 304, fun _ => ⟨fun _ => hρ, hc₀, hc₀, fun _ => hc₀, fun _ => hc₁,
      fun _ => hne, fun _ => hgap⟩, fun _ => ⟨fun _ => hρ', hc₀, hc₀, fun _ => hc₀,
      fun _ => hc₁, fun _ => hne, fun _ => hgap⟩,
    fun _ => ⟨fun _ => hc₀, fun _ => hc₁, fun _ => hne, fun _ => hgap⟩, v1Tree_accepts⟩
  · exact rangeTightFor_of_rpSoundFor (rpSoundFor_of
      (ncCoeffGated_fresh (negaCoeffRep v1Modulus 64) bE₁
        (negaCtTwist (ZMod v1Modulus) 64) (by norm_num) (by norm_num) negaNorm_norm_le_iff
        (κ := 1) (b := 2) (by norm_num) hE2 idx₆ pos₀ 1 boolRow Bext ϱ).2)
  · exact rangeTightFor_of_rpSoundFor (rpSoundFor_of
      (ncCoeffGated_digit (negaCoeffRep v1Modulus 64) bE₁
        (negaCtTwist (ZMod v1Modulus) 64) (by norm_num) (by norm_num) negaNorm_norm_le_iff
        (κ := 1) (b := 13) (by norm_num) hE13 idx₆ pos₀ 1 boolRow Bext ϱ).2)

example (h : RepairedChainNonVacuous) : True := by
  obtain ⟨κ, m, mRP, n, t, nV, nD, Path, Prover, C, Ch, Z, st, sched, tr, inst, -, -, -, -, -, -, -,
    hSC, hT1, hd, hcard, hcardt, hn, hdeg, hV, hVd, hxd, hfold, hdfold, hboot, hA⟩ := h
  exact (fun _ => trivial) (chainExtraction.{0, 0} _ κ m mRP n t 1 nV nD Path Prover C Ch Z st hSC
    hT1 hd hcard hcardt hn hdeg hV hVd hxd hfold hdfold hboot _ tr [] [] inst hA)

/-! ## 5. v1's profile under DR-004 -/

/-- The deferred boot's profile is the protocol DR-004 adopts (`Params.v1Boot`): `s = 2` sub-digits
of base `B_s = 25 = 2 · 12 + 1` with `B_d = 12` per digit, base `b = 304`, `k' = 2`, and the checks
pass. A digit of norm at most `b − 1 = 303 ≤ 12 · (1 + 25) = 312` splits. DR-004's budget holds
with `γ_max` the largest accumulator bound `92207`: the boot's `(2T + 1)(b − 1) = 77871`, the
`k' s = 4` sub-digit folds' `k' s T B_d = 6144` and `L = 64` folds' `L T B = 8192` sum to it,
and `92207 + 1 ≤ 304^2 = 92416`. So `V1RepairedScheduleComplete` applies with `k = k' − 1`. The
selector raises the claim rows' degree from `d = 24` to `25`, and the fold's degree is
`max(25, log m + 1) = 25`. -/
def V1RepairedProfile : Prop :=
  v1Boot.s = 2 ∧ v1Boot.Bs = 25 ∧ v1Boot.Bd = 12 ∧ v1Boot.b = 304 ∧ v1Boot.k' = 2 ∧
    v1Boot.Checks ∧ v1Boot.Bs = 2 * v1Boot.Bd + 1 ∧
    v1Boot.b - 1 ≤ v1Boot.Bd * ∑ i ∈ range v1Boot.s, v1Boot.Bs ^ i ∧
    v1Boot.Bd * ∑ i ∈ range v1Boot.s, v1Boot.Bs ^ i = 312 ∧
    (2 * v1Boot.T * (v1Boot.k' - 1) + 1) * (v1Boot.b - 1) +
        (v1Boot.k' - 1 + 1) * v1Boot.s * (v1Boot.T * v1Boot.Bd) + v1Boot.L * v1Boot.T * v1Boot.B =
      v1Boot.foldOut ∧
    v1Boot.foldOut = 92207 ∧ v1Boot.foldOut + 1 ≤ v1Boot.b ^ (v1Boot.k' - 1 + 1) ∧
    v1Boot.b ^ v1Boot.k' = 92416 ∧
    (2 * v1Boot.T * (v1Boot.k' - 1) + 1) * (v1Boot.b - 1) = 77871 ∧
    v1Boot.k' * v1Boot.s * (v1Boot.T * v1Boot.Bd) = 6144 ∧ v1Boot.L * v1Boot.T * v1Boot.B = 8192 ∧
    max (v1Boot.d + 1) (Nat.log2 v1Boot.m + 1) = 25 ∧ v1Boot.foldDegree = 25

theorem v1RepairedProfile : V1RepairedProfile := by
  refine ⟨rfl, rfl, rfl, rfl, rfl, v1Boot_checks, ?_⟩
  unfold v1Boot
  decide

/-- `Params`' DR-004 quantities are the bounds and sizes of the theorems they come from, with
`k' = kb + 1`: the accumulator bound after `i` folds is the boot's output, the `k' s` sub-digit
folds of growth `T B_d` and `i` folds of growth `kTB` (`RScheme.run_complete`); the recombined
digit bound is `B_d ∑_{i<s} B_s^i` (`recombine_open`); the chain's bound is
`RepairedChainBounded`'s with `Z = 2T`, `γ_max` the largest accumulator bound and
`Γ = max(γ_max, B_dig ∑_{j<k'} b^j) + L T B + k' s T B_d`; per boot the proof adds `k' s` Π_NC
transcripts at range `B_d + 1` over `⌈log₂ N⌉ + log₂ m` rounds and fold messages (`t + d_fold − 1` ring elements at `k = 1`), and
the commitments `k' s` sub-digit commitments; a cycle is `L` folds, the boot and its sub-digit
folds; `x_RP` gains the selector exactly when `s ≥ 1`. -/
def RepairedBoundFormulas : Prop :=
  ∀ (p : Params) (i kb : ℕ), p.k' = kb + 1 →
    p.accBound i =
        (2 * p.T * kb + 1) * (p.b - 1) + p.k' * p.s * (p.T * p.Bd) + i * (p.k * p.T * p.B) ∧
      p.digitBound = p.Bd * ∑ j ∈ range p.s, p.Bs ^ j ∧
      p.chainMSIS =
        max (2 * (2 * p.T + 2 * p.T) * (max p.foldOut (p.digitBound * ∑ j ∈ range p.k', p.b ^ j) +
            p.L * p.T * p.B + p.k' * p.s * (p.T * p.Bd)))
          (max p.foldOut (p.digitBound * ∑ j ∈ range p.k', p.b ^ j) + p.L * p.T * p.B +
            p.k' * p.s * (p.T * p.Bd) + (2 * p.T * kb + 1) * p.digitBound) ∧
      p.repairProofBits = p.k' * p.s * (2 * (p.Bd + 1) * (Params.clog2 p.N + Nat.log2 p.m) * p.ν *
        p.coeffBits + p.ν * p.ringBits + (p.t + p.foldDegree - 1) * p.ringBits) ∧
      p.repairCommitBits = p.k' * p.s * (p.κ * p.ringBits) ∧
      p.cycleProofBits = p.L * p.bootFoldProofBits + p.bootProofBits + p.repairProofBits ∧
      p.mRP = p.ν * (Nat.log2 p.m + 1) + (if p.s = 0 then 0 else 1)

theorem repairedBoundFormulas : RepairedBoundFormulas := by
  intro p i kb hk
  refine ⟨?_, rfl, ?_, rfl, rfl, rfl, rfl⟩
  · simp only [accBound, repairOut, bootOut, digitFolds, digitFoldGrowth, foldGrowth, hk,
      Nat.add_sub_cancel]
  · simp only [Params.chainMSIS, Params.chainGamma, Params.reconBound, Params.digitFolds,
      Params.digitFoldGrowth, hk, Nat.add_sub_cancel]

/-- The deferred boot's MSIS instance is the repaired chain's (`V1RepairedChain`). For every
schedule in which every `L + 1 = 65` consecutive steps contain a boot, repaired as DR-004 says
(`repairKinds`), the extraction keeps slack `1` and every node's MSIS bound, with any distinct
rewinding pairs (`Z = 2T`), is at most `v1Boot.chainMSIS = 112123904`; that is the
instance `msis .chain`, the largest bound `MSISHardFor` names, and it lies below `q/2`. -/
def V1ChainInstance : Prop :=
  (∀ (R : Type u) (κ m mRP : ℕ) (l : List (Step R κ m mRP (v1Boot.k' - 1))),
      (∀ l' : List (Step R κ m mRP (v1Boot.k' - 1)), l' <:+: l → v1Boot.L < l'.length →
        ∃ y, Step.boot y ∈ l') →
      (chainBound (v1Boot.k' - 1) (2 * v1Boot.T) v1Boot.T v1Boot.B v1Boot.Bd (v1Boot.Bd * ∑ i ∈ range v1Boot.s, v1Boot.Bs ^ i)
          v1Boot.b v1Boot.foldOut (repairKinds v1Boot.s l)).1 = 1 ∧
        chainMSIS (v1Boot.k' - 1) (2 * v1Boot.T) v1Boot.T v1Boot.B v1Boot.Bd (v1Boot.Bd * ∑ i ∈ range v1Boot.s, v1Boot.Bs ^ i)
          v1Boot.b v1Boot.foldOut (repairKinds v1Boot.s l) ≤ v1Boot.chainMSIS) ∧
    v1Boot.chainMSIS = 112123904 ∧
    v1Boot.msis .chain = ⟨16, 2 ^ 20, 64, 2 ^ 64 - 59, 112123904⟩ ∧
    v1Boot.largestMSIS = .chain ∧ (∀ u, (v1Boot.msis u).β ≤ v1Boot.chainMSIS) ∧ 2 * v1Boot.chainMSIS < v1Boot.q

theorem v1ChainInstance : V1ChainInstance.{u} := by
  refine ⟨fun R κ m mRP l hwin => ?_, (v1Boot_repair_bounds).2.2.2.2.2.2.1,
    (v1Modulus_eq ▸ (v1Boot_msis).2.2.1), (v1Boot_msis).2.2.2, fun u => ?_,
    v1Boot_checks.noWrap _ (by simp [normBounds])⟩
  · obtain ⟨h1, h2⟩ := repairedChainBounded.{u} R κ m mRP (v1Boot.k' - 1) v1Boot.s (2 * v1Boot.T) v1Boot.T v1Boot.B
      v1Boot.Bd (v1Boot.Bd * ∑ i ∈ range v1Boot.s, v1Boot.Bs ^ i) v1Boot.b v1Boot.foldOut v1Boot.L l hwin
    refine ⟨h1, h2.trans (le_of_eq ?_)⟩
    unfold v1Boot
    decide
  · have h := msis_beta_le_largest (p := v1Boot) u
    rwa [(v1Boot_msis).2.2.2] at h

/-- The deferred boot's sizes under DR-004 (`Spec.Parameters.Profile`'s size functions). Per sub-digit: Π_NC
at range `13` (`94720` bits), the fold's `28` ring elements (`114688` bits) and one commitment
(`65536` bits). Per boot, four sub-digits: `837632` bits of proof and `262144` bits of
commitments, `1099776` bits or `137472` bytes in all, S1's `V1RepairCost`. The boot's proof grows
from `204800` to `1042432` bits and its commitments from `131072` to `393216`. A cycle of `64`
folds and a boot with its sub-digit folds is `13166592` bits, `1645824` bytes of proof: the cycle
before DR-004 (`1507328` bytes, `Params.v1NoRepair`), the sub-digits' proof, and one ring element
more per fold and per quotient of the boot, since the selector raises the fold's degree from `24`
to `25`. -/
def V1RepairedSizes : Prop :=
  v1Boot.digitNCBits = 94720 ∧ v1Boot.digitFoldMsgs = 28 ∧
    v1Boot.digitFoldMsgs * v1Boot.ringBits = 114688 ∧ v1Boot.digitCommitBits = 65536 ∧
    v1Boot.digitProofBits = 209408 ∧ v1Boot.repairProofBits = 837632 ∧
    v1Boot.repairCommitBits = 262144 ∧ v1Boot.repairProofBits + v1Boot.repairCommitBits = 1099776 ∧
    (v1Boot.repairProofBits + v1Boot.repairCommitBits) / 8 = 137472 ∧
    v1Boot.bootProofBits + v1Boot.repairProofBits = 1042432 ∧
    v1Boot.bootCommitBits + v1Boot.repairCommitBits = 393216 ∧
    v1Boot.cycleProofBits = v1NoRepair.cycleProofBits + v1Boot.repairProofBits +
      (v1Boot.L + v1Boot.bootQuotients) * v1Boot.ringBits ∧
    v1Boot.cycleProofBits / 8 = 1645824 ∧ v1NoRepair.cycleProofBits / 8 = 1507328

theorem v1RepairedSizes : V1RepairedSizes := by
  unfold V1RepairedSizes
  decide

/-- The knowledge-error rounds of DR-004's new step at the deferred boot's profile
(`Spec.Parameters.Knowledge`). The gated system has the same `n + ν` rows as v1's and degree `25`, one more
than v1's fold. A sub-digit fold step runs Π_NC on the sub-digit at range
`B_d + 1 = 13`, the batching round of arity `1`, `26` zero-check rounds of arity `2` and `26`
sumcheck rounds of arity `27`, out of `|E| = q^2`, then the fold. Π_NC's
`Er = 1 − (1 − 1/q²)^{26}(1 − 26/q²)^{26}` lies between `2^{−119}` and `2^{−118}`, below DR-012's
120-bit target, and the step's below `2^{−118}`: the boot needs its own parameters when it comes
back. The trees have `54^{26}` (between `2^{149}` and `2^{150}`) and `54^{26} · 1300` (between
`2^{159}` and `2^{160}`) leaves. -/
def V1DigitKnowledge : Prop :=
  let q2 : ℚ := ((2 ^ 64 - 59 : ℕ) : ℚ) ^ 2
  v1Boot.digitNCRoundList = [(1, (2 ^ 64 - 59) ^ 2)] ++
      List.replicate 26 (2, (2 ^ 64 - 59) ^ 2) ++
      List.replicate 26 (27, (2 ^ 64 - 59) ^ 2) ∧
    RoK.knowledgeError v1Boot.digitNCRoundList = 1 - (1 - 1 / q2) ^ 26 * (1 - 26 / q2) ^ 26 ∧
    1 / 2 ^ 119 < RoK.knowledgeError v1Boot.digitNCRoundList ∧
    RoK.knowledgeError v1Boot.digitNCRoundList < 1 / 2 ^ 118 ∧
    RoK.knowledgeError (v1Boot.digitNCRoundList ++ v1Boot.foldRounds) < 1 / 2 ^ 118 ∧
    RoK.treeSize v1Boot.digitNCRoundList = 54 ^ 26 ∧ 2 ^ 149 < 54 ^ 26 ∧ 54 ^ 26 < 2 ^ 150 ∧
    RoK.treeSize (v1Boot.digitNCRoundList ++ v1Boot.foldRounds) = 54 ^ 26 * 1300 ∧
    2 ^ 159 < 54 ^ 26 * 1300 ∧ 54 ^ 26 * 1300 < 2 ^ 160

theorem v1DigitKnowledge : V1DigitKnowledge := by
  unfold V1DigitKnowledge
  intro q2
  obtain ⟨he, he1, he2, he3⟩ := v1_digit_knowledgeError
  obtain ⟨ht, -, -, ht2, -, -⟩ := v1_digit_treeSize
  have hr := v1_digit_rounds.1
  rw [v1Modulus_eq] at he hr
  refine ⟨hr, he, he1, he2, he3, ht, by norm_num, by norm_num, ht2, by norm_num, by norm_num⟩

/-! ## Axiom audit: targets, helpers, and every library theorem added for DR-004 -/

#audit_axioms ProtogaLattice.Tests.Repaired.gatedSystem
#audit_axioms ProtogaLattice.Tests.Repaired.rpCompleteFor_of
#audit_axioms ProtogaLattice.Tests.Repaired.rpSoundFor_of
#audit_axioms ProtogaLattice.Tests.Repaired.gatedRangeProof
#audit_axioms ProtogaLattice.Tests.Repaired.gatedNC
#audit_axioms ProtogaLattice.Tests.Repaired.rangeTightFor_of_rpSoundFor
#audit_axioms ProtogaLattice.Tests.Repaired.gatedSteps
#audit_axioms ProtogaLattice.Tests.Repaired.balancedDigits
#audit_axioms ProtogaLattice.Tests.Repaired.negaBalancedSubDigits
#audit_axioms ProtogaLattice.Tests.Repaired.subDigitRecombination
#audit_axioms ProtogaLattice.Tests.Repaired.repairedSteps
#audit_axioms ProtogaLattice.Tests.Repaired.honest_repair
#audit_axioms ProtogaLattice.Tests.Repaired.repairedScheduleComplete
#audit_axioms ProtogaLattice.Tests.Repaired.v1RepairedScheduleComplete
#audit_axioms ProtogaLattice.Tests.Repaired.subDigitMapsExist
#audit_axioms ProtogaLattice.Tests.Repaired.honestChainAccepts
#audit_axioms ProtogaLattice.Tests.Repaired.card_univ_zmod_v1
#audit_axioms ProtogaLattice.Tests.Repaired.v1Ch_T
#audit_axioms ProtogaLattice.Tests.Repaired.card_v1Ch
#audit_axioms ProtogaLattice.Tests.Repaired.card_v1Chain_grid
#audit_axioms ProtogaLattice.Tests.Repaired.exists_two_chal
#audit_axioms ProtogaLattice.Tests.Repaired.totalDegree_boolRow
#audit_axioms ProtogaLattice.Tests.Repaired.v1Chain_shape
#audit_axioms ProtogaLattice.Tests.Repaired.one₁_fresh
#audit_axioms ProtogaLattice.Tests.Repaired.v1Tree_accepts
#audit_axioms ProtogaLattice.Tests.Repaired.repairedChainNonVacuous
#audit_axioms ProtogaLattice.Tests.Repaired.v1RepairedProfile
#audit_axioms ProtogaLattice.Tests.Repaired.repairedBoundFormulas
#audit_axioms ProtogaLattice.Tests.Repaired.v1ChainInstance
#audit_axioms ProtogaLattice.Tests.Repaired.v1RepairedSizes
#audit_axioms ProtogaLattice.Tests.Repaired.v1DigitKnowledge

-- Proofs.Security.Oracle.RangeProof and Spec.Folding.V1.Step
#audit_axioms ProtogaLattice.Protocols.step_complete_for
#audit_axioms ProtogaLattice.Protocols.step_sound_for
-- Proofs.Security.Oracle.Gated
#audit_axioms ProtogaLattice.RoK.eval_gatedRP_castAdd
#audit_axioms ProtogaLattice.RoK.eval_gatedRP_natAdd
#audit_axioms ProtogaLattice.RoK.eval_gatedRP_of_one
#audit_axioms ProtogaLattice.RoK.eval_gatedRP_eq_zero_iff_of_one
#audit_axioms ProtogaLattice.RoK.eval_gatedRP_eq_zero_iff_of_zero
#audit_axioms ProtogaLattice.RoK.eval_zero_gatedRP
#audit_axioms ProtogaLattice.RoK.totalDegree_gatedRP_le
#audit_axioms ProtogaLattice.RoK.RangeVerifier.eval_selFRP
#audit_axioms ProtogaLattice.RoK.RangeVerifier.withSel_xRP_last
#audit_axioms ProtogaLattice.RoK.RangeVerifier.eval_gated_one_iff
#audit_axioms ProtogaLattice.RoK.RangeVerifier.eval_gated_zero_iff
#audit_axioms ProtogaLattice.RoK.RangeVerifier.eval_zero_gated
#audit_axioms ProtogaLattice.RoK.RangeVerifier.totalDegree_gated_le
#audit_axioms ProtogaLattice.RoK.RangeVerifier.completeFor_withSel_one
#audit_axioms ProtogaLattice.RoK.RangeVerifier.soundFor_withSel_one
#audit_axioms ProtogaLattice.RoK.RangeVerifier.completeFor_withSel_zero
#audit_axioms ProtogaLattice.RoK.RangeVerifier.soundFor_withSel_zero
-- Proofs.Folding.V1.Gated
#audit_axioms ProtogaLattice.Protocols.rangeTight_of_soundFor
#audit_axioms ProtogaLattice.Protocols.eval_zero_ncFRP
#audit_axioms ProtogaLattice.Protocols.ncCoeffGated_fresh
#audit_axioms ProtogaLattice.Protocols.ncCoeffGated_digit
#audit_axioms ProtogaLattice.Protocols.ncCoeffGated_shape
-- Math.Digits and Foundations.Norms.BasisDigits: balanced sub-digits
#audit_axioms Int.mul_sum_range_succ_pow
#audit_axioms Int.exists_balancedDigits
#audit_axioms Int.abs_sum_balancedDigits_le
#audit_axioms ProtogaLattice.Math.exists_balancedDigits_basis
#audit_axioms ProtogaLattice.Math.exists_vec_balancedDigits_basis
-- Implementation.Folding.V1.RepairedSchedule
#audit_axioms ProtogaLattice.Protocols.length_subDigitList
#audit_axioms ProtogaLattice.Protocols.getD_subDigitList
#audit_axioms ProtogaLattice.Protocols.mem_subDigitList
#audit_axioms ProtogaLattice.Protocols.map_subDigitList
#audit_axioms ProtogaLattice.Protocols.recombine_subDigitList
#audit_axioms ProtogaLattice.Protocols.recombine_commit
#audit_axioms ProtogaLattice.Protocols.isSubDigits_subDigitsOf
#audit_axioms ProtogaLattice.Protocols.rFoldsWithin_dfolds
#audit_axioms ProtogaLattice.Protocols.rFoldsWithin_repair
#audit_axioms ProtogaLattice.Protocols.RScheme.dfoldAcc_complete
#audit_axioms ProtogaLattice.Protocols.RScheme.step_boot_complete
#audit_axioms ProtogaLattice.Protocols.RScheme.run_complete_from
#audit_axioms ProtogaLattice.Protocols.RScheme.run_complete
#audit_axioms ProtogaLattice.Protocols.RScheme.subDigitsCorrect_nega
#audit_axioms ProtogaLattice.Protocols.RScheme.run_complete_nega
-- Proofs.Folding.V1.HonestChain
#audit_axioms ProtogaLattice.Protocols.Chain.plan_replicate_dfold
#audit_axioms ProtogaLattice.Protocols.Chain.plan_repairKinds
#audit_axioms ProtogaLattice.Protocols.Chain.foldHonestAt_complete
#audit_axioms ProtogaLattice.Protocols.Chain.bootHonestMsg_complete
#audit_axioms ProtogaLattice.Protocols.Chain.honestTree_accepts

end ProtogaLattice.Tests.Repaired
