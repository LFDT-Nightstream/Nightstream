import ProtogaLattice.Spec.Parameters.V1
import ProtogaLattice.Proofs.Folding.V1.Chain
import tests.Meta.AxiomAudit
import tests.V1.SlackFold

/-!
# S1 targets: does extraction compose across a schedule?

The paper claims that PGL-Boot "unlock[s] unbounded-depth folding composition for IVC" (lines 94,
106–107, 515). Knowledge soundness of a run is argued backwards from the final accumulator, so each
step's extractor must accept what the later steps' extractors return. Theorem 3 (line 725) and
`BootExtraction` return PGL-Boot's input only as a relaxed opening, while Corollary 1 (lines
366–378) and `StepSound` need outputs with slack `1`. These targets settle what composes.

1. Relaxed outputs, one step at a time. `RelStepSound` is Corollary 1's step (`StepSound`) and
   `RelHBootExtraction` is PGL-Boot on the homogenized accumulator (`BootExtraction`, `HBootSound`)
   when every accepted output is a relaxed opening `(w, σ)` with a unit slack, `‖σ‖_op ≤ ϱ` and
   `‖σ w‖ ≤ γ`, and the rewinding pairs are any distinct challenges with gaps of operator norm at
   most `Z`. `Z = 2T` holds for every pair of distinct challenges. The fold keeps the main branch's
   slack; the boot multiplies slacks, to operator norm `Z^k ϱ^{k+1}`.
2. A chain over a schedule. `ChainExtraction` is the induction over a deterministic prover's tree
   (`Proofs.Folding.V1.Chain`), with bounds `chainBound` pinned by `ChainBoundEqs`, and the extractor and
   the collisions pinned by `ChainNodes`. `ChainBoundClosed` gives the bounds in closed form in the
   numbers of folds and boots.
3. The boot as printed (`Params.v1NoRepair`). `V1ChainThreshold`: with any distinct rewinding
   pairs, the largest MSIS bound of the chain is below `q/2` for at most one boot and at least
   `q/2` from two boots on. `V1ChainThresholdChosenGaps`: if the extractor could pick gaps of
   operator norm `1`, which a deterministic grid allows but a random extractor does not, the
   threshold is four boots. The chosen-gap version is an artifact of the deterministic model.
4. The repair (DR-004). `BootRPReconstruction`: tight openings of PGL-Boot's digits reconstruct
   its input with slack `1`, whatever the outputs' slack. `RepairedChainBounded`: with a range proof
   on the digits or their sub-digits, every node's MSIS bound is at most a constant independent of
   the schedule's length. `V1RepairedChain` and `V1RepairCost` evaluate it at the deferred boot's
   profile (`Params.v1Boot`).
5. v1, which has no boot (DR-002). Its own runs, of DR-030's folds on the lane cube, are in
   `tests/V1/LaneRun.lean` (`V1LaneFoldChain`).

Conventions. The per-step targets use Mathlib notions only, apart from `NormModel` and
`ChallengeSet`, in the conventions of `tests/V1/Corollary1.lean` and `tests/Paper/Extraction.lean`. The chain
targets name the library's model, as `tests/V1/Schedule.lean` does: `Tree`, `Chain`, `Strategy`,
`Chain.Accepts`, `Chain.ext`, `Chain.AllZero`, `Chain.CollOK`, `Chain.FreshOK`, `foldNext`,
`chainBound`, `nodeMSIS`, `chainMSIS`, `cycleKinds` and `repairKinds`. `ChainNodes` and
`ChainBoundEqs` pin them to explicit formulas. A break of binding is a vector computed from the
transcripts. Paper line numbers refer to
`docs/ProtogaLattice-Lattice-based-Algebraic-Folding_2026-1317.md`.
-/

namespace ProtogaLattice.Tests.Chain

open MvPolynomial Finset ProtogaLattice.Math ProtogaLattice.Algebra ProtogaLattice.Relations
  ProtogaLattice.RoK ProtogaLattice.Protocols ProtogaLattice.Tests.Notation ProtogaLattice.Params
open scoped Matrix

universe u v

/-! ## Relaxed outputs: Corollary 1's step -/

/-- Definition 7's soundness for a fold system `g`, as the extraction uses it: one opening `w̄` of
`t` with slack `s`, `‖s‖_op ≤ ϱ` and `‖s w̄‖ ≤ B_ext`, that satisfies every row of `g` at
`x_RP(t, P, ρ)` on every path of the grid where the prover `P` is accepted, has `‖w̄‖ ≤ B`. -/
def RangeTightFor {R : Type u} [CommRing R] (N : NormModel R) {κ m mRP nG : ℕ}
    (A : Matrix (Fin κ) (Fin m) R) (g : Fin nG → MvPolynomial (Fin mRP ⊕ Fin m) R)
    (B Bext ϱ : ℕ) {Path Prover : Type v} (grid : Set Path)
    (accepts : (Fin κ → R) → Prover → Path → Prop)
    (xRP : (Fin κ → R) → Prover → Path → Fin mRP → R) : Prop :=
  ∀ (cm : Fin κ → R) (P : Prover) (wbar : Fin m → R) (s : R),
    (∀ ρ ∈ grid, accepts cm P ρ ∧ N.opNorm s ≤ ϱ ∧ A *ᵥ wbar = cm ∧
      (∀ i, N.norm ((s • wbar) i) ≤ Bext) ∧ ∀ i, eval (Sum.elim (xRP cm P ρ) wbar) (g i) = 0) →
    ∀ i, N.norm (wbar i) ≤ B

/-- Corollary 1's special soundness from relaxed outputs (lines 366–378), for one
fold system `g` (the rows of `(f, f_RP)` or any other) and one range proof
`(grid, accepts, x_RP)`. Hypotheses: `S ⊆ C`, `1 ≤ d`, `d < |S|`, `2^t − 1 < |S|`, `n_g ≤ 2^t`
and `deg g_i ≤ d`. The step is accepted on the product grid, where now every output is a relaxed
opening: at every path tuple `ρ` and every `δ, α ∈ S` and `c ∈ S^k`, every range proof accepts,
`G(ρ, δ, α)` passes the three checks, and the output `(w*, σ*)(ρ, δ, α, c)` has a unit slack with
`‖σ*‖_op ≤ ϱ`, opens `t* = t_0 + ∑_j c_j t_j`, has `‖σ* w*‖ ≤ γ`, and satisfies the output
equation.

The extractor rewinds at `ρ_0, δ_0, α_0` and any `c, c'` with `c_j ≠ c'_j` and
`‖c_j − c'_j‖_op ≤ Z`: `w̄_j = (c_j − c'_j)⁻¹ (w*(c) − w*(c[j ↦ c'_j]))`,
`w̄_0 = w*(c) − ∑_j c_j w̄_j` and `ζ_j = (c_j − c'_j) σ*(c[j ↦ c'_j])`, at `(ρ_0, δ_0, α_0)`. The
collision at `(ρ, δ, α, c'')` is `v = σ*(c) σ*(ρ, δ, α, c'') (∏_j ζ_j)(w*(ρ, δ, α, c'') − w̄_0 −
∑_j c''_j w̄_j)`.

Claim. Every `v` is `0` or a nonzero kernel vector of `A` of norm at most
`(Zϱ)^k (2ϱγ) + k(2T)(Zϱ)^{k−1} ϱ(2ϱγ)`. If every `v` is `0`, each fresh input has the tight
opening `w̄_j` satisfying every row of `g` at its `x_RP`, and the accumulator has the relaxed
opening `(w̄_0, σ*(c))` with `‖σ*(c)‖_op ≤ ϱ`, `‖σ*(c) w̄_0‖ ≤ γ + kTϱB` and the input equation.
At `ϱ = 1`, `σ* = 1` and `Z = 2T` this is `StepSound`. -/
def RelStepSoundFor {R : Type u} [CommRing R] (N : NormModel R) (Ch : ChallengeSet N)
    (S : Finset R) {κ m mRP nG : ℕ} (t k d γ ϱ Z B : ℕ) (A : Matrix (Fin κ) (Fin m) R)
    (g : Fin nG → MvPolynomial (Fin mRP ⊕ Fin m) R) {Path Prover : Type v} (grid : Set Path)
    (accepts : (Fin κ → R) → Prover → Path → Prop)
    (xRP : (Fin κ → R) → Prover → Path → Fin mRP → R) : Prop :=
  S ⊆ Ch.C → 1 ≤ d → d < S.card → 2 ^ t - 1 < S.card → nG ≤ 2 ^ t →
    (∀ i, (g i).totalDegree ≤ d) →
    let pw : (Fin t → R) → ℕ → R := fun β i => ∏ l : Fin t, if i.testBit l then β l else 1
    let fh : Fin nG → MvPolynomial (Option (Fin mRP ⊕ Fin m)) R := fun i =>
      ∑ l ∈ range (d + 1), X none ^ (d - l) * rename some (homogeneousComponent l (g i))
    ∀ (cms : Fin (k + 1) → Fin κ → R) (x0 : Fin mRP → R) (u : R) (β : Fin t → R) (e : R)
      (rp : Fin k → Prover) (F : (Fin k → Path) → R → Fin t → R)
      (G : (Fin k → Path) → R → R → MvPolynomial (Fin k) R)
      (w : (Fin k → Path) → R → R → (Fin k → R) → Fin m → R)
      (σ : (Fin k → Path) → R → R → (Fin k → R) → R),
      (∀ ρ : Fin k → Path, (∀ j, ρ j ∈ grid) → ∀ δ ∈ S, ∀ α ∈ S, ∀ c : Fin k → R,
        (∀ j, c j ∈ S) →
        (∀ j, accepts (cms j.succ) (rp j) (ρ j)) ∧
          (G ρ δ α).totalDegree ≤ d ∧ (G ρ δ α).coeff 0 = 0 ∧
          (∀ j, (G ρ δ α).coeff (Finsupp.single j d) = 0) ∧
          IsUnit (σ ρ δ α c) ∧ N.opNorm (σ ρ δ α c) ≤ ϱ ∧
          A *ᵥ w ρ δ α c = cms 0 + ∑ j, c j • cms j.succ ∧
          (∀ i, N.norm ((σ ρ δ α c • w ρ δ α c) i) ≤ γ) ∧
          ∑ i : Fin nG, pw (fun l => β l + α * δ ^ 2 ^ (l : ℕ)) i *
              eval (Option.elim' (u + ∑ j, c j)
                (Sum.elim (x0 + ∑ j, c j • xRP (cms j.succ) (rp j) (ρ j)) (w ρ δ α c))) (fh i) =
            e + ∑ i : Fin t, F ρ δ i * α ^ ((i : ℕ) + 1) + eval c (G ρ δ α)) →
      ∀ ρ₀ : Fin k → Path, (∀ j, ρ₀ j ∈ grid) → ∀ δ₀ ∈ S, ∀ α₀ ∈ S, ∀ c c' : Fin k → R,
        (∀ j, c j ∈ S) → (∀ j, c' j ∈ S) → (∀ j, c j ≠ c' j) →
        (∀ j, N.opNorm (c j - c' j) ≤ Z) →
        let wbar : Fin k → Fin m → R := fun j =>
          Ring.inverse (c j - c' j) • (w ρ₀ δ₀ α₀ c - w ρ₀ δ₀ α₀ (Function.update c j (c' j)))
        let wbar0 : Fin m → R := w ρ₀ δ₀ α₀ c - ∑ j, c j • wbar j
        let ζ : Fin k → R := fun j => (c j - c' j) * σ ρ₀ δ₀ α₀ (Function.update c j (c' j))
        let v : (Fin k → Path) → R → R → (Fin k → R) → Fin m → R := fun ρ δ α c'' =>
          (σ ρ₀ δ₀ α₀ c * σ ρ δ α c'' * ∏ j, ζ j) •
            (w ρ δ α c'' - (wbar0 + ∑ j, c'' j • wbar j))
        (∀ ρ : Fin k → Path, (∀ j, ρ j ∈ grid) → ∀ δ ∈ S, ∀ α ∈ S, ∀ c'' : Fin k → R,
          (∀ j, c'' j ∈ S) →
          v ρ δ α c'' = 0 ∨ (v ρ δ α c'' ≠ 0 ∧ A *ᵥ v ρ δ α c'' = 0 ∧
            ∀ i, N.norm (v ρ δ α c'' i) ≤
              (Z * ϱ) ^ k * (2 * ϱ * γ) + k * (2 * Ch.T) * (Z * ϱ) ^ (k - 1) * (ϱ * (2 * ϱ * γ)))) ∧
          ((∀ ρ : Fin k → Path, (∀ j, ρ j ∈ grid) → ∀ δ ∈ S, ∀ α ∈ S, ∀ c'' : Fin k → R,
              (∀ j, c'' j ∈ S) → v ρ δ α c'' = 0) →
            (∀ j, A *ᵥ wbar j = cms j.succ ∧ (∀ i, N.norm (wbar j i) ≤ B) ∧
              ∀ i, eval (Sum.elim (xRP (cms j.succ) (rp j) (ρ₀ j)) (wbar j)) (g i) = 0) ∧
            IsUnit (σ ρ₀ δ₀ α₀ c) ∧ N.opNorm (σ ρ₀ δ₀ α₀ c) ≤ ϱ ∧ A *ᵥ wbar0 = cms 0 ∧
            (∀ i, N.norm ((σ ρ₀ δ₀ α₀ c • wbar0) i) ≤ γ + k * Ch.T * ϱ * B) ∧
            ∑ i : Fin nG, pw β i * eval (Option.elim' u (Sum.elim x0 wbar0)) (fh i) = e)

/-- Corollary 1's step from relaxed outputs: `RelStepSoundFor` holds for every norm model, strong
sampling set `C`, key, fold system and range proof that makes openings tight from relaxed bound
`2ϱγ` and slack bound `Zϱ²`. Π_NC through DR-003's embedding is tight from every relaxed bound and
slack (`ncRq_sound`). -/
def RelStepSound : Prop :=
  ∀ (R : Type u) [CommRing R] (N : NormModel R) (Ch : ChallengeSet N) (S : Finset R)
    (κ m mRP nG t k d γ ϱ Z B : ℕ) (A : Matrix (Fin κ) (Fin m) R)
    (g : Fin nG → MvPolynomial (Fin mRP ⊕ Fin m) R) (Path Prover : Type v) (grid : Set Path)
    (accepts : (Fin κ → R) → Prover → Path → Prop)
    (xRP : (Fin κ → R) → Prover → Path → Fin mRP → R),
    RangeTightFor N A g B (2 * ϱ * γ) (Z * ϱ ^ 2) grid accepts xRP →
      RelStepSoundFor N Ch S t k d γ ϱ Z B A g grid accepts xRP

theorem rangeTight_of_for {R : Type u} [CommRing R] {N : NormModel R} {κ m mRP nG nR : ℕ}
    {A : Matrix (Fin κ) (Fin m) R} {g : Fin nG → MvPolynomial (Fin mRP ⊕ Fin m) R}
    {B Bext ϱ : ℕ} {Path Prover : Type v} {V : RangeVerifier R κ m mRP nR Path Prover}
    (h : RangeTightFor N A g B Bext ϱ V.grid V.accepts V.xRP) : RangeTight N A g V B Bext ϱ :=
  fun cm P wbar s hP => N.vecNorm_le_iff.mpr (h cm P wbar s fun ρ hρ => by
    obtain ⟨h1, h2, h3, h4, h5⟩ := hP ρ hρ
    exact ⟨h1, h2, h3, N.vecNorm_le_iff.mp h4, h5⟩)

theorem relStepSound : RelStepSound.{u, v} := by
  intro R _ N Ch S κ m mRP nG t k d γ ϱ Z B A g Path Prover grid accepts xRP hRP hSC hd hcard
    hcardt hn hdeg pw fh cms x0 u β e rp F G w σ hacc ρ₀ hρ₀ δ₀ hδ₀ α₀ hα₀ c c' hc hc' hne hZ
    wbar wbar0 ζ v
  let V : RangeVerifier R κ m mRP 0 Path Prover := ⟨Fin.elim0, grid, accepts, xRP⟩
  let inp : StepInput R κ mRP t k := ⟨⟨⟨cms 0, x0, β, e⟩, u⟩, fun j => cms j.succ⟩
  let P : StepProver R m t k Path Prover :=
    ⟨rp, fun ρ => ⟨F ρ, G ρ, fun δ α c => ⟨w ρ δ α c, σ ρ δ α c⟩⟩⟩
  have hacc' : ∀ ρ : Fin k → Path, (∀ j, ρ j ∈ V.grid) → ∀ δ ∈ S, ∀ α ∈ S, ∀ c : Fin k → R,
      (∀ j, c j ∈ S) → StepAcceptsRel N A g V d γ ϱ inp P ρ δ α c :=
    fun ρ hρ δ hδ α hα c hc => by
      obtain ⟨h0, hG1, hG2, hG3, hu, hop, hA, hnorm, he⟩ := hacc ρ hρ δ hδ α hα c hc
      exact ⟨h0, ⟨hG1, hG2, hG3⟩, hu, hop, hA, N.vecNorm_le_iff.mpr hnorm, he⟩
  obtain ⟨hcoll, hvalid⟩ := step_sound_rel Ch V (rangeTight_of_for (V := V) hRP) hSC hd hcard
    hcardt hn hdeg le_rfl le_rfl hacc' hρ₀ hδ₀ hα₀ hc hc' hne hZ
  refine ⟨fun ρ hρ δ hδ α hα c'' hc'' => ?_, fun hzero => ?_⟩
  · rcases hcoll ρ hρ δ hδ α hα c'' hc'' with h | ⟨h1, h2, h3⟩
    · exact Or.inl h
    · exact Or.inr ⟨h1, h2, (N.vecNorm_le_iff.mp h3)⟩
  · obtain ⟨hfr, hu, hop, hA0, hn0, he0⟩ := hvalid hzero
    refine ⟨fun j => ?_, hu, hop, hA0, N.vecNorm_le_iff.mp hn0, he0⟩
    obtain ⟨hAj, hnj, hfj⟩ := hfr j
    exact ⟨hAj, N.vecNorm_le_iff.mp hnj, hfj⟩

/-! ## Relaxed outputs: PGL-Boot on the homogenized accumulator

The conventions of `BootExtraction` and `HBootSound`: `L_j` with `L_0 = Y_0` and
`L_j = Y_j − Y_{j−1}`, `D_j = ∑_{i ≤ j} b^i`, `Q(K, y) = ∑_{r ≤ s} K_rs(y) Z_rs(y)`, and `f^h` over
`Option σ` with the slack `u` at `none`, the same `u` before and after the boot. -/

/-- PGL-Boot's knowledge soundness from relaxed outputs (Theorem 3, lines 719–725; D.5, lines
1395–1437). Setting: a norm model, a strong sampling set `C`, `S ⊆ C` with `d < |S|`, `2 ≤ d`, a
key `A` and a system `g`. The message `(t_j, e_j, K_rs)` passes Figure 3's three checks with the
public digits `∑_j b^j x_j = x`, and at every `y ∈ S^k` the output `(w*, σ*)(y)` has a unit slack
with `‖σ*‖_op ≤ ϱ`, opens `∑_j L_j(1, y) t_j`, has `‖σ* w*‖ ≤ γ` and satisfies the output
equation with the input's `u`.

The extractor rewinds at any `y, y'` with `y_i ≠ y'_i` and `‖y_i − y'_i‖_op ≤ Z`:
`Δ_i = (y_i − y'_i)⁻¹ (w*(y) − w*(y[i ↦ y'_i]))`, the digit openings
`w̄_{j+1} = ∑_{i ≥ j} Δ_i`, `w̄_0 = w*(y) − ∑_{j ≥ 1} L_j(1, y) w̄_j`,
`ζ_i = (y_i − y'_i) σ*(y[i ↦ y'_i])`, the slack `s = σ*(y) ∏_i ζ_i` and the input witness
`w̄ = ∑_j b^j w̄_j`. The collision at `y''` is
`v = σ*(y) σ*(y'') (∏_i ζ_i)(w*(y'') − ∑_j L_j(1, y'') w̄_j)`.

Claim. `s` is a unit and `A w̄_j = t_j`. Every `v` is `0` or a nonzero kernel vector of `A` of
norm at most `(Zϱ)^k (2ϱγ) + k(2T)(Zϱ)^{k−1} ϱ(2ϱγ)`. If every `v` is `0`, then
`‖s‖_op ≤ Z^k ϱ^{k+1}`, `A w̄ = t`,
`‖s w̄‖ ≤ (Zϱ)^k γ + (kT + ∑_{l=1}^{k} D_l)(Zϱ)^{k−1}(2ϱγ)`, and
`∑_i pow_i(β) g_i^h(u, x, w̄) = e`. The input slack's bound is the square of the outputs' bound
times `Z^k` at `k = 1`: slacks multiply across the rewound branches. -/
def RelHBootExtraction : Prop :=
  ∀ (R : Type u) [CommRing R] (N : NormModel R) (Ch : ChallengeSet N) (S : Finset R)
    (κ m mRP nG t k d γ ϱ Z b : ℕ) (A : Matrix (Fin κ) (Fin m) R)
    (g : Fin nG → MvPolynomial (Fin mRP ⊕ Fin m) R),
    S ⊆ Ch.C → 2 ≤ d → d < S.card →
    let pw : (Fin t → R) → ℕ → R := fun β i => ∏ l : Fin t, if i.testBit l then β l else 1
    let fh : Fin nG → MvPolynomial (Option (Fin mRP ⊕ Fin m)) R := fun i =>
      ∑ l ∈ range (d + 1), X none ^ (d - l) * rename some (homogeneousComponent l (g i))
    let L : ℕ → MvPolynomial (Fin (k + 1)) R :=
      fun j => if j = 0 then Yv R (k + 1) 0 else Yv R (k + 1) j - Yv R (k + 1) (j - 1)
    let D : Fin (k + 1) → R := fun j => ∑ i ∈ range (j + 1), (b : R) ^ i
    let Q : (Fin (k + 1) → Fin (k + 1) → MvPolynomial (Fin (k + 1)) R) → (Fin (k + 1) → R) → R :=
      fun K y => ∑ r, ∑ s, if r ≤ s then eval y (K r s) * (y r * (y s - 1)) else 0
    ∀ (cm : Fin κ → R) (x : Fin mRP → R) (u : R) (β : Fin t → R) (e : R)
      (xs : Fin (k + 1) → Fin mRP → R) (cms : Fin (k + 1) → Fin κ → R) (es : Fin (k + 1) → R)
      (K : Fin (k + 1) → Fin (k + 1) → MvPolynomial (Fin (k + 1)) R)
      (w : (Fin k → R) → Fin m → R) (σ : (Fin k → R) → R),
      ∑ j : Fin (k + 1), (b : R) ^ (j : ℕ) • xs j = x →
      (∀ r s, r ≤ s → (K r s).totalDegree ≤ d - 2) →
      ∑ j : Fin (k + 1), (b : R) ^ (j : ℕ) • cms j = cm →
      ∑ j : Fin (k + 1), (b : R) ^ (j : ℕ) * es j = e - Q K D →
      (∀ y : Fin k → R, (∀ j, y j ∈ S) →
        IsUnit (σ y) ∧ N.opNorm (σ y) ≤ ϱ ∧
          A *ᵥ w y = ∑ j : Fin (k + 1), eval (Fin.cons 1 y) (L j) • cms j ∧
          (∀ i, N.norm ((σ y • w y) i) ≤ γ) ∧
          ∑ i : Fin nG, pw β i * eval (Option.elim' u
              (Sum.elim (∑ j : Fin (k + 1), eval (Fin.cons 1 y) (L j) • xs j) (w y))) (fh i) =
            Q K (Fin.cons 1 y) + ∑ j : Fin (k + 1), eval (Fin.cons 1 y) (L j) * es j) →
      ∀ y y' : Fin k → R, (∀ j, y j ∈ S) → (∀ j, y' j ∈ S) → (∀ j, y j ≠ y' j) →
        (∀ j, N.opNorm (y j - y' j) ≤ Z) →
        let Δ : Fin k → Fin m → R := fun i =>
          Ring.inverse (y i - y' i) • (w y - w (Function.update y i (y' i)))
        let wbar : Fin (k + 1) → Fin m → R :=
          Fin.cons (w y - ∑ j : Fin k, eval (Fin.cons 1 y) (L ((j : ℕ) + 1)) •
              ∑ i ∈ univ.filter (j ≤ ·), Δ i)
            fun j => ∑ i ∈ univ.filter (j ≤ ·), Δ i
        let ζ : Fin k → R := fun i => (y i - y' i) * σ (Function.update y i (y' i))
        let s : R := σ y * ∏ i, ζ i
        let wext : Fin m → R := ∑ j : Fin (k + 1), (b : R) ^ (j : ℕ) • wbar j
        let v : (Fin k → R) → Fin m → R := fun y'' =>
          (σ y * σ y'' * ∏ i, ζ i) •
            (w y'' - ∑ j : Fin (k + 1), eval (Fin.cons 1 y'') (L j) • wbar j)
        IsUnit s ∧ (∀ j, A *ᵥ wbar j = cms j) ∧
          (∀ y'' : Fin k → R, (∀ j, y'' j ∈ S) →
            v y'' = 0 ∨ (v y'' ≠ 0 ∧ A *ᵥ v y'' = 0 ∧
              ∀ i, N.norm (v y'' i) ≤
                (Z * ϱ) ^ k * (2 * ϱ * γ) + k * (2 * Ch.T) * (Z * ϱ) ^ (k - 1) *
                  (ϱ * (2 * ϱ * γ)))) ∧
          ((∀ y'' : Fin k → R, (∀ j, y'' j ∈ S) → v y'' = 0) →
            N.opNorm s ≤ Z ^ k * ϱ ^ (k + 1) ∧ A *ᵥ wext = cm ∧
            (∀ i, N.norm ((s • wext) i) ≤ (Z * ϱ) ^ k * γ +
              (k * Ch.T + ∑ l : Fin k, ∑ j ∈ range (l + 2), b ^ j) * (Z * ϱ) ^ (k - 1) *
                (2 * ϱ * γ)) ∧
            ∑ i : Fin nG, pw β i * eval (Option.elim' u (Sum.elim x wext)) (fh i) = e)

theorem relHBootExtraction : RelHBootExtraction.{u} := by
  intro R _ N Ch S κ m mRP nG t k d γ ϱ Z b A g hSC hd hcard pw fh L D Q cm x u β e xs cms es K w σ
    hxs hK hcm hDc hacc y y' hy hy' hne hZ Δ wbar ζ s wext v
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
  have hQ : ∀ K y, Q K y = eval y (quotPart K) := fun K y => (eval_quotPart y K).symm
  let inp : HAccInst R κ mRP t := ⟨⟨cm, x, β, e⟩, u⟩
  let msg : BootMsg R κ k := ⟨cms, es, K⟩
  let W : (Fin k → R) → RelWit R m := fun y => ⟨w y, σ y⟩
  have hacc' : ∀ y : Fin k → R, (∀ j, y j ∈ S) →
      HBootAcceptsRel N A g d γ ϱ (b : R) inp xs msg y (W y) := fun y hy => by
    obtain ⟨hu, hop, hA, hn, he⟩ := hacc y hy
    refine ⟨⟨hK, hcm, by rw [← hQ]; exact hDc⟩, hu, hop, ?_, N.vecNorm_le_iff.mpr hn, ?_⟩
    · show A *ᵥ w y = fig2Comb (fig2Point y) cms
      rw [← hcomb]
      exact hA
    · show ∑ i : Fin nG, pow β i * eval (Option.elim' u (Sum.elim (fig2Comb (fig2Point y) xs)
          (w y))) (homogenize d (g i)) = eval (fig2Point y) (quotPart K) +
          ∑ j : Fin (k + 1), eval (fig2Point y) (lagrange R (k + 1) j.castSucc) * es j
      rw [← hcomb, ← hQ]
      simp only [hcj] at he ⊢
      exact he
  obtain ⟨hs, hopen, hcoll, hvalid⟩ :=
    hboot_extract_rel Ch hSC hd hcard (b := b) (inp := inp) hxs (msg := msg) hacc' hy hy' hne hZ
  have hwbar : wbar = bootExtract w y y' :=
    cons_sum_filter_eq_bootExtract w y y' _ fun j => hcj y j.succ
  have hv : ∀ y'', v y'' = relCollision W y y' y'' (W y'') := fun y'' => by
    show (σ y * σ y'' * ∏ i, ζ i) •
        (w y'' - ∑ j : Fin (k + 1), eval (Fin.cons 1 y'') (L j) • wbar j) = _
    rw [hcomb, hwbar, fig2Comb_bootExtract]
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

/-! ## The repaired boot: reconstruction from tight digits -/

/-- PGL-Boot from tight digit openings (DR-004; Corollary 1's reconstruction, lines 354–378,
applied to PGL-Boot). Setting as in `RelHBootExtraction`, with `1 ≤ T`. The message passes the
three checks, the digit commitments have openings `ŵ_j` with `‖ŵ_j‖ ≤ B_d`, and at every
`y ∈ S^k` the output `(w*, σ*)(y)` has a unit slack with `‖σ*‖_op ≤ ϱ`, opens
`∑_j L_j(1, y) t_j`, has `‖σ* w*‖ ≤ γ` and satisfies the output equation. The collision at `y` is
`v = σ*(y)(w*(y) − ∑_j L_j(1, y) ŵ_j)`.

Claim. Every `v` is `0` or a nonzero kernel vector of `A` of norm at most
`γ + ϱ(2Tk + 1)B_d`. If every `v` is `0`, the input accumulator has the witness `∑_j b^j ŵ_j`
with slack `1`: it opens `t`, has norm at most `B_d ∑_{j ≤ k} b^j`, and satisfies
`∑_i pow_i(β) g_i^h(u, x, ∑_j b^j ŵ_j) = e`. No challenge is rewound, and neither `γ` nor `ϱ`
enters the input's bound. -/
def BootRPReconstruction : Prop :=
  ∀ (R : Type u) [CommRing R] (N : NormModel R) (Ch : ChallengeSet N) (S : Finset R)
    (κ m mRP nG t k d γ ϱ Bd b : ℕ) (A : Matrix (Fin κ) (Fin m) R)
    (g : Fin nG → MvPolynomial (Fin mRP ⊕ Fin m) R),
    1 ≤ Ch.T → S ⊆ Ch.C → 2 ≤ d → d < S.card →
    let pw : (Fin t → R) → ℕ → R := fun β i => ∏ l : Fin t, if i.testBit l then β l else 1
    let fh : Fin nG → MvPolynomial (Option (Fin mRP ⊕ Fin m)) R := fun i =>
      ∑ l ∈ range (d + 1), X none ^ (d - l) * rename some (homogeneousComponent l (g i))
    let L : ℕ → MvPolynomial (Fin (k + 1)) R :=
      fun j => if j = 0 then Yv R (k + 1) 0 else Yv R (k + 1) j - Yv R (k + 1) (j - 1)
    let D : Fin (k + 1) → R := fun j => ∑ i ∈ range (j + 1), (b : R) ^ i
    let Q : (Fin (k + 1) → Fin (k + 1) → MvPolynomial (Fin (k + 1)) R) → (Fin (k + 1) → R) → R :=
      fun K y => ∑ r, ∑ s, if r ≤ s then eval y (K r s) * (y r * (y s - 1)) else 0
    ∀ (cm : Fin κ → R) (x : Fin mRP → R) (u : R) (β : Fin t → R) (e : R)
      (xs : Fin (k + 1) → Fin mRP → R) (cms : Fin (k + 1) → Fin κ → R) (es : Fin (k + 1) → R)
      (K : Fin (k + 1) → Fin (k + 1) → MvPolynomial (Fin (k + 1)) R)
      (wd : Fin (k + 1) → Fin m → R) (w : (Fin k → R) → Fin m → R) (σ : (Fin k → R) → R),
      ∑ j : Fin (k + 1), (b : R) ^ (j : ℕ) • xs j = x →
      (∀ r s, r ≤ s → (K r s).totalDegree ≤ d - 2) →
      ∑ j : Fin (k + 1), (b : R) ^ (j : ℕ) • cms j = cm →
      ∑ j : Fin (k + 1), (b : R) ^ (j : ℕ) * es j = e - Q K D →
      (∀ j, A *ᵥ wd j = cms j ∧ ∀ i, N.norm (wd j i) ≤ Bd) →
      (∀ y : Fin k → R, (∀ j, y j ∈ S) →
        IsUnit (σ y) ∧ N.opNorm (σ y) ≤ ϱ ∧
          A *ᵥ w y = ∑ j : Fin (k + 1), eval (Fin.cons 1 y) (L j) • cms j ∧
          (∀ i, N.norm ((σ y • w y) i) ≤ γ) ∧
          ∑ i : Fin nG, pw β i * eval (Option.elim' u
              (Sum.elim (∑ j : Fin (k + 1), eval (Fin.cons 1 y) (L j) • xs j) (w y))) (fh i) =
            Q K (Fin.cons 1 y) + ∑ j : Fin (k + 1), eval (Fin.cons 1 y) (L j) * es j) →
      let v : (Fin k → R) → Fin m → R := fun y =>
        σ y • (w y - ∑ j : Fin (k + 1), eval (Fin.cons 1 y) (L j) • wd j)
      let wrec : Fin m → R := ∑ j : Fin (k + 1), (b : R) ^ (j : ℕ) • wd j
      (∀ y : Fin k → R, (∀ j, y j ∈ S) →
        v y = 0 ∨ (v y ≠ 0 ∧ A *ᵥ v y = 0 ∧
          ∀ i, N.norm (v y i) ≤ γ + ϱ * ((2 * Ch.T * k + 1) * Bd))) ∧
        ((∀ y : Fin k → R, (∀ j, y j ∈ S) → v y = 0) →
          A *ᵥ wrec = cm ∧ (∀ i, N.norm (wrec i) ≤ Bd * ∑ j ∈ range (k + 1), b ^ j) ∧
          ∑ i : Fin nG, pw β i * eval (Option.elim' u (Sum.elim x wrec)) (fh i) = e)

theorem bootRPReconstruction : BootRPReconstruction.{u} := by
  intro R _ N Ch S κ m mRP nG t k d γ ϱ Bd b A g hT hSC hd hcard pw fh L D Q cm x u β e xs cms es
    K wd w σ hxs hK hcm hDc hwd hacc v wrec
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
  have hQ : ∀ K y, Q K y = eval y (quotPart K) := fun K y => (eval_quotPart y K).symm
  let inp : HAccInst R κ mRP t := ⟨⟨cm, x, β, e⟩, u⟩
  let msg : BootMsg R κ k := ⟨cms, es, K⟩
  let W : (Fin k → R) → RelWit R m := fun y => ⟨w y, σ y⟩
  have hW : ∀ y : Fin k → R, (∀ j, y j ∈ S) →
      IsUnit (W y).s ∧ HAccRel N A g d γ ϱ (hbootVerifier inp xs msg y) (W y) := fun y hy => by
    obtain ⟨hu, hop, hA, hn, he⟩ := hacc y hy
    refine ⟨hu, hop, ?_, N.vecNorm_le_iff.mpr hn, ?_⟩
    · show A *ᵥ w y = fig2Comb (fig2Point y) cms
      rw [← hcomb]
      exact hA
    · show ∑ i : Fin nG, pow β i * eval (Option.elim' u (Sum.elim (fig2Comb (fig2Point y) xs)
          (w y))) (homogenize d (g i)) = eval (fig2Point y) (quotPart K) +
          ∑ j : Fin (k + 1), eval (fig2Point y) (lagrange R (k + 1) j.castSucc) * es j
      rw [← hcomb, ← hQ]
      simp only [hcj] at he ⊢
      exact he
  obtain ⟨hcoll, hvalid⟩ := hboot_reconstruct Ch hT hSC hd hcard (b := b) (Bd := Bd) (inp := inp)
    hxs (msg := msg) ⟨hK, hcm, by rw [← hQ]; exact hDc⟩
    (fun j => ⟨(hwd j).1, N.vecNorm_le_iff.mpr (hwd j).2⟩) hW
  have hv : ∀ y, v y = bootRPCollision W wd y := fun y => by
    show σ y • (w y - ∑ j : Fin (k + 1), eval (Fin.cons 1 y) (L j) • wd j) = _
    rw [hcomb]
    rfl
  refine ⟨fun y hy => ?_, fun hzero => ?_⟩
  · rw [hv]
    rcases hcoll y hy with h | ⟨h1, h2, h3⟩
    · exact Or.inl h
    · exact Or.inr ⟨h1, h2, N.vecNorm_le_iff.mp h3⟩
  · obtain ⟨-, hA, hn, he⟩ := hvalid fun y hy => (hv y).symm.trans (hzero y hy)
    rw [one_smul] at hn
    exact ⟨hA, N.vecNorm_le_iff.mp hn, he⟩

/-! ## The chain over a schedule

A deterministic prover over a schedule is a `Tree` indexed by the schedule's shape: a node per step
whose children are the continuations at that step's challenges (`Proofs.Folding.V1.Chain`). `ChainSteps`
pins the instances the verifier passes to the children, `ChainExt` the extractor at each node,
`ChainCollisions` the collisions and the predicates `AllZero` and `CollOK` built from them, and
`ChainBoundEqs` the bounds. `L_j` and `Q` are as in `RelHBootExtraction`. -/

/-- The instance a child receives (DR-001's verifier with `k = 1`, Figure 3's verifier). A fold
of the commitment `t` with the range proof `V` at `(ρ, δ, α, c)` outputs
`(t_0 + c t, x_0 + c x_RP(t, P, ρ), β + α δ⃗, e + ∑_i F_i α^i + G(c), u + c)`. A boot at `y`
outputs `(∑_j L_j(1, y) t_j, ∑_j L_j(1, y) x_j, β, Q(K, (1, y)) + ∑_j L_j(1, y) e_j, u)` with the
verifier's digits `x_j` of `x`. -/
def ChainSteps : Prop :=
  ∀ (R : Type u) [CommRing R] (κ m mRP n t k nV nD : ℕ) (Path Prover : Type v)
    (C : Chain R κ m mRP n k Path Prover nV nD) (inst : HAccInst R κ mRP t) (cm : Fin κ → R)
    (rp : Prover) (F : (Fin 1 → Path) → R → Fin t → R)
    (G : (Fin 1 → Path) → R → R → MvPolynomial (Fin 1) R) (ρ : Fin 1 → Path) (δ α : R)
    (c : Fin 1 → R) (msg : BootMsg R κ k) (y : Fin k → R),
    let L : ℕ → MvPolynomial (Fin (k + 1)) R :=
      fun j => if j = 0 then Yv R (k + 1) 0 else Yv R (k + 1) j - Yv R (k + 1) (j - 1)
    let Q : (Fin (k + 1) → Fin (k + 1) → MvPolynomial (Fin (k + 1)) R) → (Fin (k + 1) → R) → R :=
      fun K y => ∑ r, ∑ s, if r ≤ s then eval y (K r s) * (y r * (y s - 1)) else 0
    foldNext C.V inst cm rp F G ρ δ α c =
        ⟨⟨inst.cm + ∑ j, c j • cm, inst.x + ∑ j, c j • C.V.xRP cm rp (ρ j),
          fun l => inst.β l + α * δ ^ 2 ^ (l : ℕ),
          inst.e + ∑ i : Fin t, F ρ δ i * α ^ ((i : ℕ) + 1) + eval c (G ρ δ α)⟩,
          inst.u + ∑ j, c j⟩ ∧
      C.bootNext inst msg y =
        ⟨⟨∑ j : Fin (k + 1), eval (Fin.cons 1 y) (L j) • msg.cms j,
          ∑ j : Fin (k + 1), eval (Fin.cons 1 y) (L j) • C.S.xDigits inst.x j, inst.β,
          Q msg.K (Fin.cons 1 y) + ∑ j : Fin (k + 1), eval (Fin.cons 1 y) (L j) * msg.es j⟩,
          inst.u⟩

/-- The extractor at each node, from what it returns for the children. Write `W(·)` for the
witnesses it returns for the children on the strategy's main branch.
* A fold with choice `(ρ_0, δ_0, α_0, c, c')`: `w̄_1 = (c − c')⁻¹(w(c) − w(c'))` and the input
  witness `(w(c) − c w̄_1, σ(c))`.
* A boot with choice `(y, y')`: D.4's digit openings `w̄_j` from
  `Δ_i = (y_i − y'_i)⁻¹(w(y) − w(y[i ↦ y'_i]))`, and the input witness
  `(∑_j b^j w̄_j, σ(y) ∏_i (y_i − y'_i) σ(y[i ↦ y'_i]))`.
* A repaired boot with main branch `y_0`: the sub-digit openings `D` returned at `y_0`, the digits
  `ŵ_j = ∑_{i < s} B_s^i D_{j s + i}`, and the input witness `(∑_j b^j ŵ_j, 1)`.
* A digit fold of the pending commitment `t`: as a fold, and it puts its `w̄_1` in front of the
  openings its main branch returns. -/
def ChainExt : Prop :=
  ∀ (R : Type u) [CommRing R] (κ m mRP n t k nV nD : ℕ) (Path Prover : Type v)
    (C : Chain R κ m mRP n k Path Prover nV nD) (st : Strategy R Path k)
    (h : List (Chal R Path k)) (inst : HAccInst R κ mRP t) (l : List Kind),
    let L : ℕ → MvPolynomial (Fin (k + 1)) R :=
      fun j => if j = 0 then Yv R (k + 1) 0 else Yv R (k + 1) j - Yv R (k + 1) (j - 1)
    (∀ (cm : Fin κ → R) (rp : Prover) (F : (Fin 1 → Path) → R → Fin t → R)
        (G : (Fin 1 → Path) → R → R → MvPolynomial (Fin 1) R)
        (next : (Fin 1 → Path) → R → R → (Fin 1 → R) → Tree R κ m mRP t k Path Prover l),
      let p := st.fold h
      let W : (Fin 1 → R) → RelWit R m := fun c =>
        (C.ext st (.inl (p.ρ, p.δ, p.α, c) :: h) [] (foldNext C.V inst cm rp F G p.ρ p.δ p.α c)
          (next p.ρ p.δ p.α c)).1
      let wbar : Fin 1 → Fin m → R := fun j =>
        Ring.inverse (p.c j - p.c' j) • ((W p.c).w - (W (Function.update p.c j (p.c' j))).w)
      C.ext st h [] inst (.fold cm rp F G next) = (⟨(W p.c).w - ∑ j, p.c j • wbar j, (W p.c).s⟩, [])) ∧
    (∀ (msg : BootMsg R κ k) (next : (Fin k → R) → Tree R κ m mRP t k Path Prover l),
      let p := st.boot h
      let W : (Fin k → R) → RelWit R m := fun y =>
        (C.ext st (.inr y :: h) [] (C.bootNext inst msg y) (next y)).1
      let Δ : Fin k → Fin m → R := fun i =>
        Ring.inverse (p.1 i - p.2 i) • ((W p.1).w - (W (Function.update p.1 i (p.2 i))).w)
      let wbar : Fin (k + 1) → Fin m → R :=
        Fin.cons ((W p.1).w - ∑ j : Fin k, eval (Fin.cons 1 p.1) (L ((j : ℕ) + 1)) •
            ∑ i ∈ univ.filter (j ≤ ·), Δ i)
          fun j => ∑ i ∈ univ.filter (j ≤ ·), Δ i
      C.ext st h [] inst (.boot msg next) =
        (⟨∑ j : Fin (k + 1), (C.S.b : R) ^ (j : ℕ) • wbar j,
          (W p.1).s * ∏ i, ((p.1 i - p.2 i) * (W (Function.update p.1 i (p.2 i))).s)⟩, [])) ∧
    (∀ (msg : BootMsg R κ k) (sub : List (Fin κ → R))
        (next : (Fin k → R) → Tree R κ m mRP t k Path Prover l),
      let D := (C.ext st (.inr (st.boot h).1 :: h) sub (C.bootNext inst msg (st.boot h).1)
        (next (st.boot h).1)).2
      C.ext st h [] inst (.bootRP msg sub next) =
        (⟨∑ j : Fin (k + 1), (C.S.b : R) ^ (j : ℕ) •
          ∑ i : Fin C.s, (C.Bs : R) ^ (i : ℕ) • D.getD ((j : ℕ) * C.s + i) 0, 1⟩, [])) ∧
    (∀ (cm : Fin κ → R) (rest : List (Fin κ → R)) (rp : Prover)
        (F : (Fin 1 → Path) → R → Fin t → R) (G : (Fin 1 → Path) → R → R → MvPolynomial (Fin 1) R)
        (next : (Fin 1 → Path) → R → R → (Fin 1 → R) → Tree R κ m mRP t k Path Prover l),
      let p := st.dfold h
      let X : (Fin 1 → R) → RelWit R m × List (Fin m → R) := fun c =>
        C.ext st (.inl (p.ρ, p.δ, p.α, c) :: h) rest (foldNext C.Vd inst cm rp F G p.ρ p.δ p.α c)
          (next p.ρ p.δ p.α c)
      let wbar : Fin 1 → Fin m → R := fun j =>
        Ring.inverse (p.c j - p.c' j) • ((X p.c).1.w - (X (Function.update p.c j (p.c' j))).1.w)
      C.ext st h (cm :: rest) inst (.dfold rp F G next) =
        (⟨(X p.c).1.w - ∑ j, p.c j • wbar j, (X p.c).1.s⟩, wbar 0 :: (X p.c).2))

/-- The collisions, and the predicates built from them. At a fold node with choice
`(ρ_0, δ_0, α_0, c, c')`, the collision at `(ρ, δ, α, c'')` is
`σ(c) σ'' (c − c') σ(c') (w'' − w̄_0 − c'' w̄_1)` for the child's witness `(w'', σ'')` there. At a
boot with choice `(y, y')` it is `σ(y) σ'' ∏_i ζ_i (w'' − ∑_j L_j(1, y'') w̄_j)` at `y''`. At a
repaired boot it is `σ(y)(w(y) − ∑_j L_j(1, y) ŵ_j)`. `AllZero` says that every collision of the
node and of its subtrees is `0`. `CollOK` says that at every node whose subtrees have only zero
collisions, each collision of the node is `0` or a nonzero kernel vector of norm at most
`nodeMSIS`. -/
def ChainCollisions : Prop :=
  ∀ (R : Type u) [CommRing R] (κ m mRP n t k nV nD : ℕ) (Path Prover : Type v)
    (C : Chain R κ m mRP n k Path Prover nV nD) (st : Strategy R Path k) (Z T : ℕ)
    (h : List (Chal R Path k)) (inst : HAccInst R κ mRP t) (l : List Kind),
    let L : ℕ → MvPolynomial (Fin (k + 1)) R :=
      fun j => if j = 0 then Yv R (k + 1) 0 else Yv R (k + 1) j - Yv R (k + 1) (j - 1)
    let Bdig := C.Bd * ∑ i ∈ range C.s, C.Bs ^ i
    (∀ (cm : Fin κ → R) (rp : Prover) (F : (Fin 1 → Path) → R → Fin t → R)
        (G : (Fin 1 → Path) → R → R → MvPolynomial (Fin 1) R)
        (next : (Fin 1 → Path) → R → R → (Fin 1 → R) → Tree R κ m mRP t k Path Prover l),
      let p := st.fold h
      let Wf : (Fin 1 → Path) → R → R → (Fin 1 → R) → RelWit R m := fun ρ δ α c =>
        (C.ext st (.inl (ρ, δ, α, c) :: h) [] (foldNext C.V inst cm rp F G ρ δ α c)
          (next ρ δ α c)).1
      let wbar : Fin 1 → Fin m → R := fun j =>
        Ring.inverse (p.c j - p.c' j) • ((Wf p.ρ p.δ p.α p.c).w -
          (Wf p.ρ p.δ p.α (Function.update p.c j (p.c' j))).w)
      let wbar0 : Fin m → R := (Wf p.ρ p.δ p.α p.c).w - ∑ j, p.c j • wbar j
      let v : (Fin 1 → Path) → R → R → (Fin 1 → R) → Fin m → R := fun ρ δ α c'' =>
        ((Wf p.ρ p.δ p.α p.c).s * (Wf ρ δ α c'').s *
            ∏ j, ((p.c j - p.c' j) * (Wf p.ρ p.δ p.α (Function.update p.c j (p.c' j))).s)) •
          ((Wf ρ δ α c'').w - (wbar0 + ∑ j, c'' j • wbar j))
      (C.AllZero st h [] inst (.fold cm rp F G next) ↔
        ∀ ρ : Fin 1 → Path, (∀ j, ρ j ∈ C.V.grid) → ∀ δ ∈ C.grid, ∀ α ∈ C.grid,
          ∀ c : Fin 1 → R, (∀ j, c j ∈ C.grid) → v ρ δ α c = 0 ∧
            C.AllZero st (.inl (ρ, δ, α, c) :: h) [] (foldNext C.V inst cm rp F G ρ δ α c)
              (next ρ δ α c)) ∧
      (C.CollOK st Z T h [] inst (.fold cm rp F G next) ↔
        ((∀ ρ : Fin 1 → Path, (∀ j, ρ j ∈ C.V.grid) → ∀ δ ∈ C.grid, ∀ α ∈ C.grid,
            ∀ c : Fin 1 → R, (∀ j, c j ∈ C.grid) →
            C.AllZero st (.inl (ρ, δ, α, c) :: h) [] (foldNext C.V inst cm rp F G ρ δ α c)
              (next ρ δ α c)) →
          ∀ ρ : Fin 1 → Path, (∀ j, ρ j ∈ C.V.grid) → ∀ δ ∈ C.grid, ∀ α ∈ C.grid,
            ∀ c : Fin 1 → R, (∀ j, c j ∈ C.grid) → v ρ δ α c = 0 ∨
              (v ρ δ α c ≠ 0 ∧ C.S.A *ᵥ v ρ δ α c = 0 ∧
                C.N.vecNorm (v ρ δ α c) ≤ nodeMSIS k Z T C.S.B C.Bd Bdig C.S.b C.γmax .fold l)) ∧
        ∀ ρ : Fin 1 → Path, (∀ j, ρ j ∈ C.V.grid) → ∀ δ ∈ C.grid, ∀ α ∈ C.grid,
          ∀ c : Fin 1 → R, (∀ j, c j ∈ C.grid) →
          C.CollOK st Z T (.inl (ρ, δ, α, c) :: h) [] (foldNext C.V inst cm rp F G ρ δ α c)
            (next ρ δ α c))) ∧
    (∀ (msg : BootMsg R κ k) (next : (Fin k → R) → Tree R κ m mRP t k Path Prover l),
      let p := st.boot h
      let W : (Fin k → R) → RelWit R m := fun y =>
        (C.ext st (.inr y :: h) [] (C.bootNext inst msg y) (next y)).1
      let Δ : Fin k → Fin m → R := fun i =>
        Ring.inverse (p.1 i - p.2 i) • ((W p.1).w - (W (Function.update p.1 i (p.2 i))).w)
      let wbar : Fin (k + 1) → Fin m → R :=
        Fin.cons ((W p.1).w - ∑ j : Fin k, eval (Fin.cons 1 p.1) (L ((j : ℕ) + 1)) •
            ∑ i ∈ univ.filter (j ≤ ·), Δ i)
          fun j => ∑ i ∈ univ.filter (j ≤ ·), Δ i
      let v : (Fin k → R) → Fin m → R := fun y =>
        ((W p.1).s * (W y).s * ∏ i, ((p.1 i - p.2 i) * (W (Function.update p.1 i (p.2 i))).s)) •
          ((W y).w - ∑ j : Fin (k + 1), eval (Fin.cons 1 y) (L j) • wbar j)
      (C.AllZero st h [] inst (.boot msg next) ↔
        ∀ y : Fin k → R, (∀ j, y j ∈ C.grid) → v y = 0 ∧
          C.AllZero st (.inr y :: h) [] (C.bootNext inst msg y) (next y)) ∧
      (C.CollOK st Z T h [] inst (.boot msg next) ↔
        ((∀ y : Fin k → R, (∀ j, y j ∈ C.grid) →
            C.AllZero st (.inr y :: h) [] (C.bootNext inst msg y) (next y)) →
          ∀ y : Fin k → R, (∀ j, y j ∈ C.grid) → v y = 0 ∨
            (v y ≠ 0 ∧ C.S.A *ᵥ v y = 0 ∧
              C.N.vecNorm (v y) ≤ nodeMSIS k Z T C.S.B C.Bd Bdig C.S.b C.γmax .boot l)) ∧
        ∀ y : Fin k → R, (∀ j, y j ∈ C.grid) →
          C.CollOK st Z T (.inr y :: h) [] (C.bootNext inst msg y) (next y))) ∧
    (∀ (msg : BootMsg R κ k) (sub : List (Fin κ → R))
        (next : (Fin k → R) → Tree R κ m mRP t k Path Prover l),
      let W : (Fin k → R) → RelWit R m := fun y =>
        (C.ext st (.inr y :: h) sub (C.bootNext inst msg y) (next y)).1
      let D := (C.ext st (.inr (st.boot h).1 :: h) sub (C.bootNext inst msg (st.boot h).1)
        (next (st.boot h).1)).2
      let wd : Fin (k + 1) → Fin m → R := fun j =>
        ∑ i : Fin C.s, (C.Bs : R) ^ (i : ℕ) • D.getD ((j : ℕ) * C.s + i) 0
      let v : (Fin k → R) → Fin m → R := fun y =>
        (W y).s • ((W y).w - ∑ j : Fin (k + 1), eval (Fin.cons 1 y) (L j) • wd j)
      (C.AllZero st h [] inst (.bootRP msg sub next) ↔
        ∀ y : Fin k → R, (∀ j, y j ∈ C.grid) → v y = 0 ∧
          C.AllZero st (.inr y :: h) sub (C.bootNext inst msg y) (next y)) ∧
      (C.CollOK st Z T h [] inst (.bootRP msg sub next) ↔
        ((∀ y : Fin k → R, (∀ j, y j ∈ C.grid) →
            C.AllZero st (.inr y :: h) sub (C.bootNext inst msg y) (next y)) →
          ∀ y : Fin k → R, (∀ j, y j ∈ C.grid) → v y = 0 ∨
            (v y ≠ 0 ∧ C.S.A *ᵥ v y = 0 ∧
              C.N.vecNorm (v y) ≤ nodeMSIS k Z T C.S.B C.Bd Bdig C.S.b C.γmax .bootRP l)) ∧
        ∀ y : Fin k → R, (∀ j, y j ∈ C.grid) →
          C.CollOK st Z T (.inr y :: h) sub (C.bootNext inst msg y) (next y)))

/-- The bounds of the chain, backwards from the final witness `(1, γ_max)`: a fold adds `TϱB` and
a digit fold `TϱB_d`, a boot maps `(ϱ, γ)` to `(Z^k ϱ^{k+1}, (Zϱ)^k γ + (kT + ∑_{l=1}^k D_l)
(Zϱ)^{k−1}(2ϱγ))`, and a repaired boot resets to `(1, B_dig ∑_{j ≤ k} b^j)`. A fold or digit fold
node whose children have bounds `(ϱ, γ)` has MSIS bound `2ϱ²γ(Z + 2T)`, a boot node
`(Zϱ)^k (2ϱγ) + k(2T)(Zϱ)^{k−1} ϱ(2ϱγ)`, and a repaired boot node `γ + ϱ(2Tk + 1)B_dig`.
`chainMSIS` is the largest node bound. -/
def ChainBoundEqs : Prop :=
  ∀ (k Z T B Bd Bdig b γmax : ℕ) (l : List Kind),
    let cb := chainBound k Z T B Bd Bdig b γmax
    cb [] = (1, γmax) ∧
      cb (.fold :: l) = ((cb l).1, (cb l).2 + T * (cb l).1 * B) ∧
      cb (.dfold :: l) = ((cb l).1, (cb l).2 + T * (cb l).1 * Bd) ∧
      cb (.boot :: l) = (Z ^ k * (cb l).1 ^ (k + 1), (Z * (cb l).1) ^ k * (cb l).2 +
        (k * T + ∑ i : Fin k, ∑ j ∈ range (i + 2), b ^ j) * (Z * (cb l).1) ^ (k - 1) *
          (2 * (cb l).1 * (cb l).2)) ∧
      cb (.bootRP :: l) = (1, Bdig * ∑ j ∈ range (k + 1), b ^ j) ∧
      nodeMSIS k Z T B Bd Bdig b γmax .fold l = 2 * (cb l).1 ^ 2 * (cb l).2 * (Z + 2 * T) ∧
      nodeMSIS k Z T B Bd Bdig b γmax .dfold l = 2 * (cb l).1 ^ 2 * (cb l).2 * (Z + 2 * T) ∧
      nodeMSIS k Z T B Bd Bdig b γmax .boot l = (Z * (cb l).1) ^ k * (2 * (cb l).1 * (cb l).2) +
        k * (2 * T) * (Z * (cb l).1) ^ (k - 1) * ((cb l).1 * (2 * (cb l).1 * (cb l).2)) ∧
      nodeMSIS k Z T B Bd Bdig b γmax .bootRP l = (cb l).2 + (cb l).1 * ((2 * T * k + 1) * Bdig) ∧
      chainMSIS k Z T B Bd Bdig b γmax [] = 0 ∧
      ∀ x : Kind, chainMSIS k Z T B Bd Bdig b γmax (x :: l) =
        max (nodeMSIS k Z T B Bd Bdig b γmax x l) (chainMSIS k Z T B Bd Bdig b γmax l)

/-- Extraction backwards over a schedule (items 2 and 3 of the S1 brief). Setting: a chain
(`Chain`: scheme, norm model, grid `S`, range proofs `V` for fresh inputs and `V_d` for the
repaired boot's sub-digits, `B_d`, `s`, `B_s`, `γ_max`), a strong sampling set `C ⊇ S` with
`1 ≤ T`, `2 ≤ d`, `d < |S|`, `2^t − 1 < |S|`, `n ≤ 2^t`, `deg f_i ≤ d`, range proofs tight from
every relaxed bound and slack with bounds `B` and `B_d`, a digit map that reassembles every
`x_RP`, and a strategy whose rewinding pairs are distinct with gaps of operator norm at most `Z`,
in the grids. For every tree `tr` of shape `l` accepted from the pending sub-digit commitments
`pend` and the instance `inst`:
* `CollOK`: at every node whose subtrees have only zero collisions, every collision of the node is
  `0` or a nonzero kernel vector of `A` of norm at most the node's `nodeMSIS`;
* if every collision is `0`, the extracted witness `(w, σ)` has a unit slack, `‖σ‖_op ≤ ϱ`,
  `A w = t`, `‖σ w‖ ≤ γ` and the homogenized equation, with `(ϱ, γ) = chainBound l` for
  `B_dig = B_d ∑_{i < s} B_s^i`; the extracted openings of `pend` open them with norm at most
  `B_d`; and every fresh input of every fold node has a tight opening (`FreshOK`). -/
def ChainExtraction : Prop :=
  ∀ (R : Type u) [CommRing R] (κ m mRP n t k nV nD : ℕ) (Path Prover : Type v)
    (C : Chain R κ m mRP n k Path Prover nV nD) (Ch : ChallengeSet C.N) (Z : ℕ)
    (st : Strategy R Path k),
    C.grid ⊆ Ch.C → 1 ≤ Ch.T → 2 ≤ C.S.d → C.S.d < C.grid.card → 2 ^ t - 1 < C.grid.card →
    n ≤ 2 ^ t → (∀ i, (C.S.f i).totalDegree ≤ C.S.d) →
    (∀ Bext ϱ, RangeTightFor C.N C.S.A C.S.f C.S.B Bext ϱ C.V.grid C.V.accepts C.V.xRP) →
    (∀ Bext ϱ, RangeTightFor C.N C.S.A C.S.f C.Bd Bext ϱ C.Vd.grid C.Vd.accepts C.Vd.xRP) →
    (∀ x, ∑ j : Fin (k + 1), (C.S.b : R) ^ (j : ℕ) • C.S.xDigits x j = x) →
    (∀ h, (∀ j, (st.fold h).ρ j ∈ C.V.grid) ∧ (st.fold h).δ ∈ C.grid ∧
      (st.fold h).α ∈ C.grid ∧ (∀ j, (st.fold h).c j ∈ C.grid) ∧ (∀ j, (st.fold h).c' j ∈ C.grid) ∧
      (∀ j, (st.fold h).c j ≠ (st.fold h).c' j) ∧
      ∀ j, C.N.opNorm ((st.fold h).c j - (st.fold h).c' j) ≤ Z) →
    (∀ h, (∀ j, (st.dfold h).ρ j ∈ C.Vd.grid) ∧ (st.dfold h).δ ∈ C.grid ∧
      (st.dfold h).α ∈ C.grid ∧ (∀ j, (st.dfold h).c j ∈ C.grid) ∧
      (∀ j, (st.dfold h).c' j ∈ C.grid) ∧ (∀ j, (st.dfold h).c j ≠ (st.dfold h).c' j) ∧
      ∀ j, C.N.opNorm ((st.dfold h).c j - (st.dfold h).c' j) ≤ Z) →
    (∀ h, (∀ j, (st.boot h).1 j ∈ C.grid) ∧ (∀ j, (st.boot h).2 j ∈ C.grid) ∧
      (∀ j, (st.boot h).1 j ≠ (st.boot h).2 j) ∧
      ∀ j, C.N.opNorm ((st.boot h).1 j - (st.boot h).2 j) ≤ Z) →
    ∀ (l : List Kind) (tr : Tree R κ m mRP t k Path Prover l) (h : List (Chal R Path k))
      (pend : List (Fin κ → R)) (inst : HAccInst R κ mRP t), C.Accepts pend inst tr →
      let pw : (Fin t → R) → ℕ → R := fun β i => ∏ l : Fin t, if i.testBit l then β l else 1
      let fh : Fin n → MvPolynomial (Option (Fin mRP ⊕ Fin m)) R := fun i =>
        ∑ l ∈ range (C.S.d + 1), X none ^ (C.S.d - l) * rename some (homogeneousComponent l (C.S.f i))
      let bd := chainBound k Z Ch.T C.S.B C.Bd (C.Bd * ∑ i ∈ range C.s, C.Bs ^ i) C.S.b C.γmax l
      let W := (C.ext st h pend inst tr).1
      C.CollOK st Z Ch.T h pend inst tr ∧
        (C.AllZero st h pend inst tr →
          IsUnit W.s ∧ C.N.opNorm W.s ≤ bd.1 ∧ C.S.A *ᵥ W.w = inst.cm ∧
          (∀ i, C.N.norm ((W.s • W.w) i) ≤ bd.2) ∧
          ∑ i : Fin n, pw inst.β i * eval (Option.elim' inst.u (Sum.elim inst.x W.w)) (fh i) =
            inst.e ∧
          List.Forall₂ (fun w cm => C.S.A *ᵥ w = cm ∧ ∀ i, C.N.norm (w i) ≤ C.Bd)
            (C.ext st h pend inst tr).2 pend ∧
          C.FreshOK st h pend inst tr)

theorem chainSteps : ChainSteps.{u, v} := by
  intro R _ κ m mRP n t k nV nD Path Prover C inst cm rp F G ρ δ α c msg y L Q
  have hL : ∀ j : Fin (k + 1), L j = lagrange R (k + 1) j.castSucc := fun j => by
    rw [lagrange_eq, Fin.val_castSucc]
  have hcomb : ∀ (M : ℕ) (u : Fin (k + 1) → Fin M → R),
      ∑ j : Fin (k + 1), eval (Fin.cons 1 y) (L j) • u j = fig2Comb (fig2Point y) u :=
    fun M u => by
    rw [fig2Comb_eq_sum]
    exact sum_congr rfl fun j _ => by rw [hL]; rfl
  have hQ : Q msg.K (Fin.cons 1 y) = eval (fig2Point y) (quotPart msg.K) :=
    (eval_quotPart _ msg.K).symm
  refine ⟨rfl, ?_⟩
  rw [hcomb, hcomb, hQ]
  have he : ∑ j : Fin (k + 1), eval (Fin.cons 1 y) (L j) * msg.es j =
      ∑ j : Fin (k + 1), eval (fig2Point y) (lagrange R (k + 1) j.castSucc) * msg.es j :=
    sum_congr rfl fun j _ => by rw [hL]; rfl
  rw [he]
  rfl

theorem chainExt : ChainExt.{u, v} := by
  intro R _ κ m mRP n t k nV nD Path Prover C st h inst l L
  have hL : ∀ j : Fin (k + 1), L j = lagrange R (k + 1) j.castSucc := fun j => by
    rw [lagrange_eq, Fin.val_castSucc]
  refine ⟨fun cm rp F G next => rfl, fun msg next => ?_, fun msg sub next => rfl,
    fun cm rest rp F G next => rfl⟩
  simp only [Chain.ext]
  rw [← cons_sum_filter_eq_bootExtract _ _ _
    (fun j : Fin k => eval (Fin.cons 1 (st.boot h).1) (L ((j : ℕ) + 1))) fun j => by
      rw [show (j : ℕ) + 1 = ((j.succ : Fin (k + 1)) : ℕ) from (Fin.val_succ j).symm, hL]
      rfl]
  rfl

theorem chainCollisions : ChainCollisions.{u, v} := by
  intro R _ κ m mRP n t k nV nD Path Prover C st Z T h inst l L Bdig
  have hL : ∀ j : Fin (k + 1), L j = lagrange R (k + 1) j.castSucc := fun j => by
    rw [lagrange_eq, Fin.val_castSucc]
  have hcomb : ∀ (y : Fin k → R) (M : ℕ) (u : Fin (k + 1) → Fin M → R),
      ∑ j : Fin (k + 1), eval (Fin.cons 1 y) (L j) • u j = fig2Comb (fig2Point y) u :=
    fun y M u => by
    rw [fig2Comb_eq_sum]
    exact sum_congr rfl fun j _ => by rw [hL]; rfl
  refine ⟨fun cm rp F G next => ⟨Iff.rfl, Iff.rfl⟩, fun msg next => ?_,
    fun msg sub next => ?_⟩
  · have hwbar := cons_sum_filter_eq_bootExtract
      (fun y => (C.ext st (.inr y :: h) [] (C.bootNext inst msg y) (next y)).1.w)
      (st.boot h).1 (st.boot h).2
      (fun j : Fin k => eval (Fin.cons 1 (st.boot h).1) (L ((j : ℕ) + 1))) fun j => by
        rw [show (j : ℕ) + 1 = ((j.succ : Fin (k + 1)) : ℕ) from (Fin.val_succ j).symm, hL]
        rfl
    have hv : ∀ y, ((C.ext st (.inr (st.boot h).1 :: h) [] (C.bootNext inst msg (st.boot h).1)
          (next (st.boot h).1)).1.s * (C.ext st (.inr y :: h) [] (C.bootNext inst msg y)
          (next y)).1.s * ∏ i, (((st.boot h).1 i - (st.boot h).2 i) *
          (C.ext st (.inr (Function.update (st.boot h).1 i ((st.boot h).2 i)) :: h) []
            (C.bootNext inst msg (Function.update (st.boot h).1 i ((st.boot h).2 i)))
            (next (Function.update (st.boot h).1 i ((st.boot h).2 i)))).1.s)) •
        ((C.ext st (.inr y :: h) [] (C.bootNext inst msg y) (next y)).1.w -
          ∑ j : Fin (k + 1), eval (Fin.cons 1 y) (L j) •
            (Fin.cons ((C.ext st (.inr (st.boot h).1 :: h) [] (C.bootNext inst msg (st.boot h).1)
                (next (st.boot h).1)).1.w -
              ∑ j : Fin k, eval (Fin.cons 1 (st.boot h).1) (L ((j : ℕ) + 1)) •
                ∑ i ∈ univ.filter (j ≤ ·), Ring.inverse ((st.boot h).1 i - (st.boot h).2 i) •
                  ((C.ext st (.inr (st.boot h).1 :: h) [] (C.bootNext inst msg (st.boot h).1)
                    (next (st.boot h).1)).1.w -
                  (C.ext st (.inr (Function.update (st.boot h).1 i ((st.boot h).2 i)) :: h) []
                    (C.bootNext inst msg (Function.update (st.boot h).1 i ((st.boot h).2 i)))
                    (next (Function.update (st.boot h).1 i ((st.boot h).2 i)))).1.w))
              fun j => ∑ i ∈ univ.filter (j ≤ ·), Ring.inverse ((st.boot h).1 i - (st.boot h).2 i) •
                ((C.ext st (.inr (st.boot h).1 :: h) [] (C.bootNext inst msg (st.boot h).1)
                  (next (st.boot h).1)).1.w -
                (C.ext st (.inr (Function.update (st.boot h).1 i ((st.boot h).2 i)) :: h) []
                  (C.bootNext inst msg (Function.update (st.boot h).1 i ((st.boot h).2 i)))
                  (next (Function.update (st.boot h).1 i ((st.boot h).2 i)))).1.w) :
              Fin (k + 1) → Fin m → R) j) =
        relCollision (fun y => (C.ext st (.inr y :: h) [] (C.bootNext inst msg y) (next y)).1)
          (st.boot h).1 (st.boot h).2 y
          (C.ext st (.inr y :: h) [] (C.bootNext inst msg y) (next y)).1 := fun y => by
      rw [hcomb]
      simp only [relCollision, relExtract]
      rw [← fig2Comb_bootExtract, ← hwbar]
      rfl
    simp only [hv]
    exact ⟨Iff.rfl, Iff.rfl⟩
  · simp only [hcomb]
    exact ⟨Iff.rfl, Iff.rfl⟩

theorem chainBoundEqs : ChainBoundEqs := by
  intro k Z T B Bd Bdig b γmax l cb
  refine ⟨rfl, rfl, rfl, rfl, rfl, ?_, ?_, rfl, rfl, rfl, fun x => rfl⟩ <;>
  · show relCollBound 1 Z T _ _ = _
    simp only [relCollBound, pow_one, pow_zero, Nat.sub_self]
    ring

theorem chainExtraction : ChainExtraction.{u, v} := by
  intro R _ κ m mRP n t k nV nD Path Prover C Ch Z st hSC hT1 hd hcard hcardt hn hdeg hV hVd hxd
    hfold hdfold hboot l tr h pend inst hA pw fh bd W
  have hst : C.ValidStrategy Z st := ⟨hfold, hdfold, hboot⟩
  obtain ⟨hcoll, hvalid⟩ := Chain.extract C Ch hSC hT1 hd hcard hcardt hn hdeg
    (fun Bext ϱ => rangeTight_of_for (V := C.V) (hV Bext ϱ))
    (fun Bext ϱ => rangeTight_of_for (V := C.Vd) (hVd Bext ϱ)) hxd hst tr h pend inst hA
  refine ⟨hcoll, fun hzero => ?_⟩
  obtain ⟨hu, ⟨hop, hAw, hn', he⟩, hdig, hfr⟩ := hvalid hzero
  exact ⟨hu, hop, hAw, C.N.vecNorm_le_iff.mp hn', he,
    hdig.imp fun w cm h => ⟨h.1, C.N.vecNorm_le_iff.mp h.2⟩, hfr⟩

/-- What the chain's verifier checks at each node, with Figure 3's checks written out. The leaf is
a witness with slack `1` and bound `γ_max`. A fold or boot node needs no pending sub-digit
commitments, accepts on every branch of its grids, and passes DR-001's or Figure 3's checks. A
repaired boot also checks that it sent `(k + 1)s` sub-digit commitments with
`∑_{i < s} B_s^i t_{j,i} = t_j`, which become pending for its children. A digit fold folds the
first pending commitment with the range proof `V_d`. -/
def ChainAccepts : Prop :=
  ∀ (R : Type u) [CommRing R] (κ m mRP n t k nV nD : ℕ) (Path Prover : Type v)
    (C : Chain R κ m mRP n k Path Prover nV nD) (inst : HAccInst R κ mRP t) (l : List Kind),
    let pw : (Fin t → R) → ℕ → R := fun β i => ∏ l : Fin t, if i.testBit l then β l else 1
    let fh : Fin n → MvPolynomial (Option (Fin mRP ⊕ Fin m)) R := fun i =>
      ∑ l ∈ range (C.S.d + 1), X none ^ (C.S.d - l) * rename some (homogeneousComponent l (C.S.f i))
    let D : Fin (k + 1) → R := fun j => ∑ i ∈ range (j + 1), (C.S.b : R) ^ i
    let Q : (Fin (k + 1) → Fin (k + 1) → MvPolynomial (Fin (k + 1)) R) → (Fin (k + 1) → R) → R :=
      fun K y => ∑ r, ∑ s, if r ≤ s then eval y (K r s) * (y r * (y s - 1)) else 0
    let bootOK : BootMsg R κ k → Prop := fun msg =>
      (∀ r s, r ≤ s → (msg.K r s).totalDegree ≤ C.S.d - 2) ∧
        ∑ j : Fin (k + 1), (C.S.b : R) ^ (j : ℕ) • msg.cms j = inst.cm ∧
        ∑ j : Fin (k + 1), (C.S.b : R) ^ (j : ℕ) * msg.es j = inst.e - Q msg.K D
    (∀ (pend : List (Fin κ → R)) (W : RelWit R m),
      C.Accepts pend inst (.leaf W) ↔ pend = [] ∧ W.s = 1 ∧ C.N.opNorm W.s ≤ 1 ∧
        C.S.A *ᵥ W.w = inst.cm ∧ C.N.vecNorm (W.s • W.w) ≤ C.γmax ∧
        ∑ i : Fin n, pw inst.β i * eval (Option.elim' inst.u (Sum.elim inst.x W.w)) (fh i) =
          inst.e) ∧
    (∀ (pend : List (Fin κ → R)) (cm : Fin κ → R) (rp : Prover)
        (F : (Fin 1 → Path) → R → Fin t → R) (G : (Fin 1 → Path) → R → R → MvPolynomial (Fin 1) R)
        (next : (Fin 1 → Path) → R → R → (Fin 1 → R) → Tree R κ m mRP t k Path Prover l),
      C.Accepts pend inst (.fold cm rp F G next) ↔ pend = [] ∧
        ∀ ρ : Fin 1 → Path, (∀ j, ρ j ∈ C.V.grid) → ∀ δ ∈ C.grid, ∀ α ∈ C.grid, ∀ c : Fin 1 → R,
          (∀ j, c j ∈ C.grid) → (∀ j, C.V.accepts cm rp (ρ j)) ∧
            ((G ρ δ α).totalDegree ≤ C.S.d ∧ (G ρ δ α).coeff 0 = 0 ∧
              ∀ j, (G ρ δ α).coeff (Finsupp.single j C.S.d) = 0) ∧
            C.Accepts [] (foldNext C.V inst cm rp F G ρ δ α c) (next ρ δ α c)) ∧
    (∀ (pend : List (Fin κ → R)) (msg : BootMsg R κ k)
        (next : (Fin k → R) → Tree R κ m mRP t k Path Prover l),
      C.Accepts pend inst (.boot msg next) ↔ pend = [] ∧ bootOK msg ∧
        ∀ y : Fin k → R, (∀ j, y j ∈ C.grid) → C.Accepts [] (C.bootNext inst msg y) (next y)) ∧
    (∀ (pend : List (Fin κ → R)) (msg : BootMsg R κ k) (sub : List (Fin κ → R))
        (next : (Fin k → R) → Tree R κ m mRP t k Path Prover l),
      C.Accepts pend inst (.bootRP msg sub next) ↔ pend = [] ∧ bootOK msg ∧
        sub.length = (k + 1) * C.s ∧
        (∀ j : Fin (k + 1),
          ∑ i : Fin C.s, (C.Bs : R) ^ (i : ℕ) • sub.getD ((j : ℕ) * C.s + i) 0 = msg.cms j) ∧
        ∀ y : Fin k → R, (∀ j, y j ∈ C.grid) → C.Accepts sub (C.bootNext inst msg y) (next y)) ∧
    (∀ (rp : Prover) (F : (Fin 1 → Path) → R → Fin t → R)
        (G : (Fin 1 → Path) → R → R → MvPolynomial (Fin 1) R)
        (next : (Fin 1 → Path) → R → R → (Fin 1 → R) → Tree R κ m mRP t k Path Prover l),
      ¬ C.Accepts [] inst (.dfold rp F G next) ∧
      ∀ (cm : Fin κ → R) (rest : List (Fin κ → R)),
        C.Accepts (cm :: rest) inst (.dfold rp F G next) ↔
          ∀ ρ : Fin 1 → Path, (∀ j, ρ j ∈ C.Vd.grid) → ∀ δ ∈ C.grid, ∀ α ∈ C.grid,
            ∀ c : Fin 1 → R, (∀ j, c j ∈ C.grid) → (∀ j, C.Vd.accepts cm rp (ρ j)) ∧
              ((G ρ δ α).totalDegree ≤ C.S.d ∧ (G ρ δ α).coeff 0 = 0 ∧
                ∀ j, (G ρ δ α).coeff (Finsupp.single j C.S.d) = 0) ∧
              C.Accepts rest (foldNext C.Vd inst cm rp F G ρ δ α c) (next ρ δ α c))

theorem chainAccepts : ChainAccepts.{u, v} := by
  intro R _ κ m mRP n t k nV nD Path Prover C inst l pw fh D Q bootOK
  have hQ : ∀ K y, Q K y = eval y (quotPart K) := fun K y => (eval_quotPart y K).symm
  have hboot : ∀ msg : BootMsg R κ k, bootChecks C.S.d (C.S.b : R) inst.toAccInst msg ↔ bootOK msg :=
    fun msg => by
      show _ ↔ _ ∧ _ ∧ _ = inst.e - Q msg.K D
      rw [hQ]
      rfl
  refine ⟨fun pend W => Iff.rfl, fun pend cm rp F G next => Iff.rfl, fun pend msg next => ?_,
    fun pend msg sub next => ?_, fun rp F G next => ⟨fun h => h, fun cm rest => Iff.rfl⟩⟩
  · simp only [Chain.Accepts, hboot]
  · simp only [Chain.Accepts, hboot, recombine]

/-! ## Bounds in closed form -/

/-- Closed forms over a schedule as v1 runs it (`stepKinds`: every boot is PGL-Boot extracted by
rewinding), with `n_b` boots and `n_f` folds and `M = Z + 2(kT + ∑_{l=1}^k D_l)`, for `k ≥ 1`:
the slack bound is `Z^{(k+1)^{n_b} − 1}`, doubly exponential in the number of boots, and
`γ Z^{n_b} ≤ ϱ M^{n_b}(γ_max + n_f T B)`; with `Z ≥ 1`,
`γ ≤ Z^{(k+1)^{n_b} − 1 − n_b} M^{n_b}(γ_max + n_f T B)`. With `Z = 1` the slack stays `1` but
`γ` still grows by the factor `M = 1 + 2(kT + ∑_l D_l)` per boot. -/
def ChainBoundClosed : Prop :=
  ∀ (R : Type u) (κ m mRP k : ℕ) (Z T B Bd Bdig b γmax : ℕ) (l : List (Step R κ m mRP k)),
    1 ≤ k →
    let M := Z + 2 * (k * T + ∑ i : Fin k, ∑ j ∈ range (i + 2), b ^ j)
    let nb := (stepKinds l).count .boot
    let nf := (stepKinds l).count .fold
    let bd := chainBound k Z T B Bd Bdig b γmax (stepKinds l)
    bd.1 = Z ^ ((k + 1) ^ nb - 1) ∧ bd.2 * Z ^ nb ≤ bd.1 * M ^ nb * (γmax + nf * T * B) ∧
      (1 ≤ Z → bd.2 ≤ Z ^ ((k + 1) ^ nb - 1 - nb) * M ^ nb * (γmax + nf * T * B))

theorem chainBoundClosed : ChainBoundClosed.{u} := by
  intro R κ m mRP k Z T B Bd Bdig b γmax l hk M nb nf bd
  obtain ⟨h1, h2⟩ := chainBound_closed hk Z T B Bd Bdig b γmax (stepKinds l)
    (stepKinds_fold_or_boot l)
  exact ⟨h1, h2, fun hZ => chainBound_le_closed hk hZ T B Bd Bdig b γmax (stepKinds l)
    (stepKinds_fold_or_boot l)⟩

/-- The repaired chain (DR-004) has a bound independent of the schedule's length. For every
schedule in which every `L + 1` consecutive steps contain a boot, run with each boot repaired
(`repairKinds s`: the repaired boot and its `(k + 1)s` digit folds), the slack bound is `1`
throughout, and every node's MSIS bound is at most `max(2(Z + 2T)Γ, Γ + (2Tk + 1)B_dig)` with
`Γ = max(γ_max, B_dig ∑_{i ≤ k} b^i) + L T B + (k + 1)s T B_d`. -/
def RepairedChainBounded : Prop :=
  ∀ (R : Type u) (κ m mRP k : ℕ) (s Z T B Bd Bdig b γmax L : ℕ) (l : List (Step R κ m mRP k)),
    (∀ l' : List (Step R κ m mRP k), l' <:+: l → L < l'.length → ∃ y, Step.boot y ∈ l') →
    let Γ := max γmax (Bdig * ∑ i ∈ range (k + 1), b ^ i) + L * T * B + (k + 1) * s * (T * Bd)
    (chainBound k Z T B Bd Bdig b γmax (repairKinds s l)).1 = 1 ∧
      chainMSIS k Z T B Bd Bdig b γmax (repairKinds s l) ≤
        max (2 * (Z + 2 * T) * Γ) (Γ + (2 * T * k + 1) * Bdig)

theorem relCollBound_one_one (Z T Γ : ℕ) : relCollBound 1 Z T 1 Γ = 2 * (Z + 2 * T) * Γ := by
  simp only [relCollBound, pow_one, pow_zero, Nat.sub_self]
  ring

theorem repairedChainBounded : RepairedChainBounded.{u} := by
  intro R κ m mRP k s Z T B Bd Bdig b γmax L l hwin Γ
  have hl := foldsWithin_of_window hwin
  refine ⟨(chainBound_repair s Z T B Bd Bdig b γmax L l 0 hl).1, ?_⟩
  have h := chainMSIS_repair_le s Z T B Bd Bdig b γmax L l 0 hl
  rwa [relCollBound_one_one] at h

/-! ## v1 -/

/-- The deferred boot's chain before DR-004 (`Params.v1NoRepair`: `T = 128`, `k' = 2`, `b = 285`,
`L = 64`, `B = 1`, final bound `γ_max = 81180`, `q = 2^64 − 59`), with any distinct rewinding
pairs (`Z = 2T`), over `cycleKinds 64 j`: `j` times `L` folds and a boot, then `L` folds. Writing
`M_j` for the largest MSIS bound of its nodes:
1. `M_0 = 91385856`, above that profile's per-fold MSIS bound `83128320`: extraction backwards
   over `L` folds meets the bound `γ_max + (L − 1)TB`, not `γ_max`;
2. after one boot the slack bound is `2T = 256` and `M_1 = 6639994743554048`; after two it is
   `256^3`;
3. the needed MSIS bound reaches `q/2` exactly from two boots on: `q ≤ 2 M_j ↔ 2 ≤ j`. -/
def V1ChainThreshold : Prop :=
  let p := v1NoRepair
  let M : ℕ → ℕ := fun j =>
    chainMSIS (p.k' - 1) (2 * p.T) p.T p.B 0 0 p.b p.foldOut (cycleKinds p.L j)
  M 0 = 91385856 ∧ p.foldMSIS < M 0 ∧
    (chainBound (p.k' - 1) (2 * p.T) p.T p.B 0 0 p.b p.foldOut (cycleKinds p.L 1)).1 =
      256 ∧ M 1 = 6639994743554048 ∧
    (chainBound (p.k' - 1) (2 * p.T) p.T p.B 0 0 p.b p.foldOut (cycleKinds p.L 2)).1 =
      256 ^ 3 ∧
    ∀ j, p.q ≤ 2 * M j ↔ 2 ≤ j

/-- An artifact of the deterministic model, for comparison only. If the extractor could pick every
rewinding gap with operator norm `1` (Section 6.1's challenges contain pairs that differ by `±1`),
the slack would stay `1`, but the extracted bound still grows by
`M = 1 + 2(T + 1 + b) = 829` per boot, and the needed MSIS bound reaches `q/2` from four boots
on. A knowledge extractor gets its sibling challenges at random and cannot pick them, so this
threshold does not apply to it (`V1ChainThreshold` does). -/
def V1ChainThresholdChosenGaps : Prop :=
  let p := v1NoRepair
  let M : ℕ → ℕ := fun j =>
    chainMSIS (p.k' - 1) 1 p.T p.B 0 0 p.b p.foldOut (cycleKinds p.L j)
  (chainBound (p.k' - 1) 1 p.T p.B 0 0 p.b p.foldOut (cycleKinds p.L 4)).1 = 1 ∧
    M 3 = 26174371512870168 ∧ ∀ j, p.q ≤ 2 * M j ↔ 4 ≤ j

/-- The threshold argument: `M` grows with `j` (`chainMSIS_cycleKinds_mono`), so it suffices to
evaluate it at `j_0 − 1` and `j_0`. -/
theorem threshold_of_mono {M : ℕ → ℕ} {q j₀ : ℕ} (hmono : ∀ {i j}, i ≤ j → M i ≤ M j)
    (hlo : 2 * M (j₀ - 1) < q) (hhi : q ≤ 2 * M j₀) (hj₀ : 1 ≤ j₀) :
    ∀ j, q ≤ 2 * M j ↔ j₀ ≤ j := by
  intro j
  constructor
  · intro h
    by_contra hlt
    have := hmono (show j ≤ j₀ - 1 by omega)
    omega
  · intro h
    have := hmono h
    omega

theorem v1ChainThreshold : V1ChainThreshold := by
  unfold V1ChainThreshold
  intro p M
  have hmono : ∀ {i j}, i ≤ j → M i ≤ M j := fun h => chainMSIS_cycleKinds_mono _ _ _ _ _ _ _ _ _ h
  refine ⟨by decide +kernel, by decide +kernel, by decide +kernel, by decide +kernel,
    by decide +kernel, threshold_of_mono hmono (j₀ := 2) (by decide +kernel) (by decide +kernel)
      (by omega)⟩

theorem v1ChainThresholdChosenGaps : V1ChainThresholdChosenGaps := by
  unfold V1ChainThresholdChosenGaps
  intro p M
  have hmono : ∀ {i j}, i ≤ j → M i ≤ M j := fun h => chainMSIS_cycleKinds_mono _ _ _ _ _ _ _ _ _ h
  refine ⟨by decide +kernel, by decide +kernel,
    threshold_of_mono hmono (j₀ := 4) (by decide +kernel) (by decide +kernel) (by omega)⟩

/-- DR-004 at the deferred boot's profile (`T = 128`, `k' = 2`, `L = 64`, `B = 1`, `Z = 2T`).
`budget b s B_d` is the repaired run's largest honest bound, `(2T(k' − 1) + 1)(b − 1)` after the
boot, plus `k' s T B_d` for the sub-digit folds, plus `L T B`; this is `RepairBudget` for the
repaired schedule, whose completeness `RScheme.run_complete` proves (`tests/V1/Repaired.lean`).
`β b s B_d B_dig` is `RepairedChainBounded`'s bound at `γ_max = budget b s B_d`, and the deferred
boot's profile adopts the first (`Params.v1Boot`, `v1Boot.chainMSIS = 112123904`).
1. Sub-digits, `s = 2` of base `B_s = 25` with range proofs for `|·| ≤ B_d = 12`: the digits of
   norm at most `b − 1` decompose since `b − 1 ≤ 12 · 26`, the smallest base is `b = 304`, and every
   node of every repaired schedule has MSIS bound at most `112123904`, below `q/2`.
2. Range proofs on the digits themselves, `s = 1` and `B_d = b − 1`: the smallest base is
   `b = 528`, with bound `432012288`. -/
def V1RepairedChain : Prop :=
  let k := v1Boot.k' - 1
  let budget : ℕ → ℕ → ℕ → ℕ := fun b s Bd =>
    (2 * v1Boot.T * k + 1) * (b - 1) + (k + 1) * s * v1Boot.T * Bd + v1Boot.L * v1Boot.T * v1Boot.B
  let β : ℕ → ℕ → ℕ → ℕ → ℕ := fun b s Bd Bdig =>
    max (2 * (2 * v1Boot.T + 2 * v1Boot.T) * (max (budget b s Bd) (Bdig * ∑ i ∈ range (k + 1), b ^ i) +
        v1Boot.L * v1Boot.T * v1Boot.B + (k + 1) * s * (v1Boot.T * Bd)))
      (max (budget b s Bd) (Bdig * ∑ i ∈ range (k + 1), b ^ i) + v1Boot.L * v1Boot.T * v1Boot.B +
        (k + 1) * s * (v1Boot.T * Bd) + (2 * v1Boot.T * k + 1) * Bdig)
  (budget 304 2 12 + 1 ≤ 304 ^ (k + 1) ∧ 304 - 1 ≤ 12 * (1 + 25) ∧
      (∀ b' < 304, b' ^ (k + 1) < budget b' 2 12 + 1) ∧
      β 304 2 12 (12 * (1 + 25)) = 112123904 ∧ 2 * 112123904 < v1Boot.q) ∧
    (budget 528 1 527 + 1 ≤ 528 ^ (k + 1) ∧
      (∀ b' < 528, b' ^ (k + 1) < budget b' 1 (b' - 1) + 1) ∧
      β 528 1 527 527 = 432012288 ∧ 2 * 432012288 < v1Boot.q)

theorem v1RepairedChain : V1RepairedChain := by
  unfold V1RepairedChain
  intro k budget β
  refine ⟨⟨by decide +kernel, by decide, by decide +kernel, by decide +kernel, by decide +kernel⟩,
    by decide +kernel, by decide +kernel, by decide +kernel, by decide +kernel⟩

/-- DR-004's cost at v1, from `Params`' size functions (`Spec.Parameters.Profile`), per boot, with one
Π_NC run per sub-digit as the chain folds them (each in its own step, as v1's step runs Π_NC on
its fresh input). A sub-digit costs its Π_NC transcript at range `B_d` (`ncProofBits` with
`B := B_d`), one fold's messages (`foldMsgs` ring elements) and one commitment (`κ` ring
elements).
1. Sub-digits (`s = 2`, `B_d = 12`, four per boot): `94720` bits of Π_NC each, `1099776` bits
   or `137472` bytes in all with the sub-digits' commitments, against the `1507328` bytes of proof
   per cycle of `64` folds and a boot before DR-004 (`Params.v1NoRepair`), which count no
   commitments, so between 9% and 10% more (`V1RepairedSizes` in `tests/V1/Repaired.lean` counts
   the proof alone).
2. Digits themselves (`B_d = 527`, two per boot, no new commitments): `3522560` bits of Π_NC
   each, `7274496` bits, `909312` bytes.
3. The fold's degree rises by one: the selector that switches `f` off for digit claims raises
   `deg f` by one, and v1's `max(d + 1, log m + 1) = 25` exceeds the `max(d, log m + 1) = 24` of
   the profile before DR-004. -/
def V1RepairCost : Prop :=
  ({ v1Boot with B := 12 }).ncProofBits = 94720 ∧
    2 * v1Boot.k' * (({ v1Boot with B := 12 }).ncProofBits + v1Boot.foldMsgs * v1Boot.ringBits +
      v1Boot.κ * v1Boot.ringBits) = 1099776 ∧ 1099776 / 8 = 137472 ∧
    v1NoRepair.cycleProofBits / 8 = 1507328 ∧ 9 * 1507328 < 100 * 137472 ∧
    100 * 137472 < 10 * 1507328 ∧
    ({ v1Boot with B := 527 }).ncProofBits = 3522560 ∧
    v1Boot.k' * (({ v1Boot with B := 527 }).ncProofBits + v1Boot.foldMsgs * v1Boot.ringBits) = 7274496 ∧
    7274496 / 8 = 909312 ∧
    v1Boot.foldDegree = v1NoRepair.foldDegree + 1 ∧ v1Boot.foldDegree = 25

theorem v1RepairCost : V1RepairCost := by
  unfold V1RepairCost
  decide

/-! ## Axiom audit: targets, helpers, and every library theorem of `Proofs.Folding.V1.Relaxed`,
`Proofs.Folding.V1.BootRepair` and `Proofs.Folding.V1.Chain` -/

#audit_axioms ProtogaLattice.Tests.Chain.rangeTight_of_for
#audit_axioms ProtogaLattice.Tests.Chain.relStepSound
#audit_axioms ProtogaLattice.Tests.Chain.relHBootExtraction
#audit_axioms ProtogaLattice.Tests.Chain.bootRPReconstruction
#audit_axioms ProtogaLattice.Tests.Chain.chainSteps
#audit_axioms ProtogaLattice.Tests.Chain.chainExt
#audit_axioms ProtogaLattice.Tests.Chain.chainCollisions
#audit_axioms ProtogaLattice.Tests.Chain.chainBoundEqs
#audit_axioms ProtogaLattice.Tests.Chain.chainExtraction
#audit_axioms ProtogaLattice.Tests.Chain.chainAccepts
#audit_axioms ProtogaLattice.Tests.Chain.chainBoundClosed
#audit_axioms ProtogaLattice.Tests.Chain.relCollBound_one_one
#audit_axioms ProtogaLattice.Tests.Chain.repairedChainBounded
#audit_axioms ProtogaLattice.Tests.Chain.threshold_of_mono
#audit_axioms ProtogaLattice.Tests.Chain.v1ChainThreshold
#audit_axioms ProtogaLattice.Tests.Chain.v1ChainThresholdChosenGaps
#audit_axioms ProtogaLattice.Tests.Chain.v1RepairedChain
#audit_axioms ProtogaLattice.Tests.Chain.v1RepairCost

#audit_axioms ProtogaLattice.Protocols.relCollBound_one
#audit_axioms ProtogaLattice.Protocols.relBootBound_one
#audit_axioms ProtogaLattice.Protocols.isUnit_relGapSlack
#audit_axioms ProtogaLattice.Protocols.opNorm_relGapSlack_le
#audit_axioms ProtogaLattice.Protocols.vecNorm_mul_smul_sub_le
#audit_axioms ProtogaLattice.Protocols.mulVec_relExtract
#audit_axioms ProtogaLattice.Protocols.relGapSlack_smul
#audit_axioms ProtogaLattice.Protocols.relFreshSlack_smul
#audit_axioms ProtogaLattice.Protocols.vecNorm_relSlack_smul_le
#audit_axioms ProtogaLattice.Protocols.isUnit_relSlack
#audit_axioms ProtogaLattice.Protocols.opNorm_relSlack_le
#audit_axioms ProtogaLattice.Protocols.relCollision_eq_zero_iff
#audit_axioms ProtogaLattice.Protocols.relCollision_spec
#audit_axioms ProtogaLattice.Protocols.rangeTight_of_sound
#audit_axioms ProtogaLattice.Protocols.vecNorm_smul_sub_sum_le
#audit_axioms ProtogaLattice.Protocols.step_sound_rel
#audit_axioms ProtogaLattice.Protocols.isRelAffOpening_of_hboot
#audit_axioms ProtogaLattice.Protocols.hboot_extract_rel
#audit_axioms ProtogaLattice.Protocols.vecNorm_sum_pow_smul_le
#audit_axioms ProtogaLattice.Protocols.mulVec_fig2Comb
#audit_axioms ProtogaLattice.Protocols.hboot_reconstruct
#audit_axioms ProtogaLattice.Protocols.nodeMSIS_le_chainMSIS
#audit_axioms ProtogaLattice.Protocols.chainMSIS_le_append
#audit_axioms ProtogaLattice.Protocols.forall₂_getD
#audit_axioms ProtogaLattice.Protocols.recombine_open
#audit_axioms ProtogaLattice.Protocols.Chain.extract
#audit_axioms ProtogaLattice.Protocols.relBootBound_eq
#audit_axioms ProtogaLattice.Protocols.le_bootGrowth
#audit_axioms ProtogaLattice.Protocols.chainBound_closed
#audit_axioms ProtogaLattice.Protocols.chainBound_le_closed
#audit_axioms ProtogaLattice.Protocols.stepKinds_fold_or_boot
#audit_axioms ProtogaLattice.Protocols.relCollBound_mono
#audit_axioms ProtogaLattice.Protocols.chainBound_replicate_dfold
#audit_axioms ProtogaLattice.Protocols.chainMSIS_replicate_dfold_le
#audit_axioms ProtogaLattice.Protocols.chainBound_repair
#audit_axioms ProtogaLattice.Protocols.chainMSIS_repair_le
#audit_axioms ProtogaLattice.Protocols.chainMSIS_cycleKinds_mono

end ProtogaLattice.Tests.Chain
