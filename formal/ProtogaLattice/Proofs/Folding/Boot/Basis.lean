import ProtogaLattice.Foundations.Polynomials.SliceBasis
import ProtogaLattice.Proofs.Folding.Boot.Homog
import ProtogaLattice.Proofs.Folding.Boot.Extract

/-!
# PGL-Boot with the quotient part sent in a basis

Paper: Figure 3 (lines 640–715), Theorem 3 (line 719), Appendix D.5 (lines 1385–1436) and Table 4's
PGL-Boot prover messages (line 769) of
`docs/ProtogaLattice-Lattice-based-Algebraic-Folding_2026-1317.md`. Conventions of
`Spec.Folding.Boot.Basic`: `k' = k + 1` digits, challenges `y_1, …, y_k` and the point `(1, y)`.

Figure 3's verifier reads the quotients `K_rs` only through `Q = ∑_{r ≤ s} K_rs Z_rs` at points
whose first coordinate is `1`: the challenge points `(1, y)` (`bootVerifier`) and `D`, whose
`D_0 = 1` (`bootChecks`). So it reads only the slice `Q(1, y)`, which lies in `V_{k,d}`
(`Foundations.Polynomials.SliceBasis`). `BootBasisMsg` replaces `K` by the coefficients `q` of `Q(1, y)` in the
basis `{y^a − 1 : 1 ≤ |a| ≤ d}`. `bootBasisChecks` drops the degree check, which the basis builds
in, and evaluates `sliceEnc q` at `(D_1, …, D_k)` (`bootSlicePoint`); `bootBasisVerifier` and
`hbootBasisVerifier` evaluate it at `y`.

The transfer, for every message:

* a basis message `msg` and the quotient message `msg.toQuot`, with `K = sliceQuot (sliceEnc q)`,
  have the same checks and the same outputs (`bootChecks_toQuot_iff`, `bootVerifier_toQuot`,
  `hbootVerifier_toQuot`);
* a quotient message `msg` that passes the degree check, for `d ≥ 2`, and the basis message
  `msg.toBasis d` of the coefficients of `Q(1, y)` have the same checks and outputs
  (`bootBasisChecks_toBasis_iff`, `bootBasisVerifier_toBasis`, `hbootBasisVerifier_toBasis`).

The honest basis prover `bootBasisHonest` sends the coefficients of the slice of Theorem 1's
defect, with no division (`bootBasisHonest_eq_toBasis`). Completeness, deterministic soundness and
extraction transfer from `boot_complete`, `boot_sound` and `boot_extract`, and on DR-001's
homogenized accumulator from `hboot_complete` and `hboot_sound` (`hbootBasis_complete`,
`hbootBasis_sound`, `hbootBasis_extract`). The extraction's openings, collisions and bounds are
those of `boot_extract`, including the MSIS bound `2k'(2T)^{k'−1}γ`, since they depend on the
output witnesses and the commitments only.

The honest prover may need every element of `V_{k,d}`: for `d ≥ 2` each one is the slice of the
honest quotient part for some constraint map of degree at most `d` with no constant term
(`exists_sliceOne_bootDefect_eq`). So a message from which the verifier recovers that slice for
every such map needs `binom(k + d, d) − 1` ring elements (`card_sliceExps_le_of_bootDefect`).
-/

namespace ProtogaLattice.Protocols

open MvPolynomial Finset ProtogaLattice.Math ProtogaLattice.Algebra ProtogaLattice.Relations
open scoped Matrix

variable {R : Type*} [CommRing R] {κ k d : ℕ}

/-- Figure 3's message with the quotient part in the basis of `V_{k,d}`: commitments `t_j`, errors
`e_j`, and the coefficients `q_a` of `Q(1, y) = ∑_a q_a (y^a − 1)` for `1 ≤ |a| ≤ d`. -/
structure BootBasisMsg (R : Type*) [CommRing R] (κ k d : ℕ) where
  cms : Fin (k + 1) → Fin κ → R
  es : Fin (k + 1) → R
  q : sliceExps k d → R

/-- `(D_1, …, D_k)`, Section 5.3's `D` without `D_0 = 1`. -/
def bootSlicePoint (b : R) (k : ℕ) : Fin k → R :=
  Fin.tail (bootPoint b (k + 1))

theorem fig2Point_bootSlicePoint (b : R) :
    fig2Point (bootSlicePoint b k) = bootPoint b (k + 1) := by
  rw [fig2Point, bootSlicePoint, ← Fin.cons_self_tail (bootPoint b (k + 1))]
  simp [bootPoint]

/-- A point with first coordinate `1` sees only the slice. -/
theorem eval_fig2Point (y : Fin k → R) (P : MvPolynomial (Fin (k + 1)) R) :
    eval (fig2Point y) P = eval y (sliceOne R k P) :=
  (eval_sliceOne y P).symm

/-- Figure 3's checks for a basis message: `∑_j b^j t_j = t` and
`∑_j b^j e_j = e − Q(D)` with `Q(1, y) = sliceEnc q`. The degree check is built into the basis. -/
def bootBasisChecks {mRP t : ℕ} (b : R) (inp : AccInst R κ mRP t) (msg : BootBasisMsg R κ k d) :
    Prop :=
  ∑ j : Fin (k + 1), b ^ (j : ℕ) • msg.cms j = inp.cm ∧
    ∑ j : Fin (k + 1), b ^ (j : ℕ) * msg.es j = inp.e - eval (bootSlicePoint b k) (sliceEnc msg.q)

/-- Figure 3's verifier output for a basis message: as `bootVerifier`, with
`e* = Q(1, y) + ∑_j L_j(1, y) e_j` and `Q(1, y) = sliceEnc q`. -/
noncomputable def bootBasisVerifier {mRP t : ℕ} (inp : AccInst R κ mRP t)
    (xs : Fin (k + 1) → Fin mRP → R) (msg : BootBasisMsg R κ k d) (y : Fin k → R) :
    AccInst R κ mRP t where
  cm := fig2Comb (fig2Point y) msg.cms
  x := fig2Comb (fig2Point y) xs
  β := inp.β
  e := eval y (sliceEnc msg.q) +
    ∑ j : Fin (k + 1), eval (fig2Point y) (lagrange R (k + 1) j.castSucc) * msg.es j

/-- `bootBasisVerifier`'s output on a homogenized accumulator, with the input's slack `u`. -/
noncomputable def hbootBasisVerifier {mRP t : ℕ} (inp : HAccInst R κ mRP t)
    (xs : Fin (k + 1) → Fin mRP → R) (msg : BootBasisMsg R κ k d) (y : Fin k → R) :
    HAccInst R κ mRP t :=
  ⟨bootBasisVerifier inp.toAccInst xs msg y, inp.u⟩

/-- The quotient message of a basis message: the slice quotients of `sliceEnc q`. -/
noncomputable def BootBasisMsg.toQuot (msg : BootBasisMsg R κ k d) : BootMsg R κ k :=
  ⟨msg.cms, msg.es, sliceQuot (sliceEnc msg.q)⟩

/-- The basis message of a quotient message: the coefficients of `Q(1, y)`. -/
noncomputable def BootMsg.toBasis (d : ℕ) (msg : BootMsg R κ k) : BootBasisMsg R κ k d :=
  ⟨msg.cms, msg.es, sliceDec d (sliceOne R k (quotPart msg.K))⟩

theorem sliceOne_quotPart_toQuot (msg : BootBasisMsg R κ k d) :
    sliceOne R k (quotPart msg.toQuot.K) = sliceEnc msg.q :=
  sliceOne_quotPart_sliceQuot (eval_one_sliceEnc msg.q)

theorem totalDegree_toQuot_le (msg : BootBasisMsg R κ k d) (r s : Fin (k + 1)) :
    (msg.toQuot.K r s).totalDegree ≤ d - 2 :=
  (totalDegree_sliceQuot_le _ r s).trans (Nat.sub_le_sub_right (totalDegree_sliceEnc_le _) 2)

/-- A basis message passes the basis checks exactly when its quotient message passes Figure 3's. -/
theorem bootChecks_toQuot_iff {mRP t : ℕ} (b : R) (inp : AccInst R κ mRP t)
    (msg : BootBasisMsg R κ k d) : bootChecks d b inp msg.toQuot ↔ bootBasisChecks b inp msg := by
  rw [bootChecks, bootBasisChecks, ← fig2Point_bootSlicePoint, eval_fig2Point,
    sliceOne_quotPart_toQuot]
  exact ⟨fun h => h.2, fun h => ⟨fun r s _ => totalDegree_toQuot_le msg r s, h⟩⟩

/-- A basis message and its quotient message give the same verifier output at every challenge. -/
theorem bootVerifier_toQuot {mRP t : ℕ} (inp : AccInst R κ mRP t) (xs : Fin (k + 1) → Fin mRP → R)
    (msg : BootBasisMsg R κ k d) (y : Fin k → R) :
    bootVerifier inp xs msg.toQuot y = bootBasisVerifier inp xs msg y := by
  rw [bootVerifier, bootBasisVerifier, eval_fig2Point, sliceOne_quotPart_toQuot]
  rfl

theorem hbootVerifier_toQuot {mRP t : ℕ} (inp : HAccInst R κ mRP t)
    (xs : Fin (k + 1) → Fin mRP → R) (msg : BootBasisMsg R κ k d) (y : Fin k → R) :
    hbootVerifier inp xs msg.toQuot y = hbootBasisVerifier inp xs msg y := by
  rw [hbootVerifier, hbootBasisVerifier, bootVerifier_toQuot]

theorem sliceEnc_toBasis {msg : BootMsg R κ k}
    (hdeg : (sliceOne R k (quotPart msg.K)).totalDegree ≤ d) :
    sliceEnc (msg.toBasis d).q = sliceOne R k (quotPart msg.K) :=
  sliceEnc_sliceDec hdeg (eval_one_sliceOne_quotPart msg.K)

/-- When the slice has degree at most `d`, a quotient message's basis message passes the basis
checks exactly when the quotient message passes Figure 3's checks other than the degree check. -/
theorem bootBasisChecks_toBasis_iff_of_le {mRP t : ℕ} (b : R) (inp : AccInst R κ mRP t)
    {msg : BootMsg R κ k} (hdeg : (sliceOne R k (quotPart msg.K)).totalDegree ≤ d) :
    bootBasisChecks b inp (msg.toBasis d) ↔
      ∑ j : Fin (k + 1), b ^ (j : ℕ) • msg.cms j = inp.cm ∧
        ∑ j : Fin (k + 1), b ^ (j : ℕ) * msg.es j =
          inp.e - eval (bootPoint b (k + 1)) (quotPart msg.K) := by
  rw [bootBasisChecks, sliceEnc_toBasis hdeg, ← eval_fig2Point, fig2Point_bootSlicePoint]
  rfl

/-- A quotient message that passes the degree check, for `d ≥ 2`, passes Figure 3's checks exactly
when its basis message passes the basis checks. -/
theorem bootBasisChecks_toBasis_iff {mRP t : ℕ} (hd : 2 ≤ d) (b : R) (inp : AccInst R κ mRP t)
    {msg : BootMsg R κ k} (hK : ∀ r s, r ≤ s → (msg.K r s).totalDegree ≤ d - 2) :
    bootBasisChecks b inp (msg.toBasis d) ↔ bootChecks d b inp msg := by
  rw [bootBasisChecks_toBasis_iff_of_le b inp (totalDegree_sliceOne_quotPart_le hd hK), bootChecks]
  exact ⟨fun h => ⟨hK, h⟩, fun h => h.2⟩

/-- The output of a quotient message's basis message, when the slice has degree at most `d`. -/
theorem bootBasisVerifier_toBasis_of_le {mRP t : ℕ} (inp : AccInst R κ mRP t)
    (xs : Fin (k + 1) → Fin mRP → R) {msg : BootMsg R κ k}
    (hdeg : (sliceOne R k (quotPart msg.K)).totalDegree ≤ d) (y : Fin k → R) :
    bootBasisVerifier inp xs (msg.toBasis d) y = bootVerifier inp xs msg y := by
  rw [bootVerifier, bootBasisVerifier, sliceEnc_toBasis hdeg, ← eval_fig2Point]
  rfl

/-- A quotient message that passes the degree check, for `d ≥ 2`, and its basis message give the
same verifier output at every challenge. -/
theorem bootBasisVerifier_toBasis {mRP t : ℕ} (hd : 2 ≤ d) (inp : AccInst R κ mRP t)
    (xs : Fin (k + 1) → Fin mRP → R) {msg : BootMsg R κ k}
    (hK : ∀ r s, r ≤ s → (msg.K r s).totalDegree ≤ d - 2) (y : Fin k → R) :
    bootBasisVerifier inp xs (msg.toBasis d) y = bootVerifier inp xs msg y :=
  bootBasisVerifier_toBasis_of_le inp xs (totalDegree_sliceOne_quotPart_le hd hK) y

theorem hbootBasisVerifier_toBasis {mRP t : ℕ} (hd : 2 ≤ d) (inp : HAccInst R κ mRP t)
    (xs : Fin (k + 1) → Fin mRP → R) {msg : BootMsg R κ k}
    (hK : ∀ r s, r ≤ s → (msg.K r s).totalDegree ≤ d - 2) (y : Fin k → R) :
    hbootBasisVerifier inp xs (msg.toBasis d) y = hbootVerifier inp xs msg y := by
  rw [hbootVerifier, hbootBasisVerifier, bootBasisVerifier_toBasis hd inp.toAccInst xs hK]

/-! ## The honest prover, completeness and soundness -/

/-- The honest basis prover: `t_j = A w_j`, `e_j = Φ(ω_j)`, and the coefficients of the slice of
Theorem 1's defect `H − ∑_j L_j e_j`, read off directly with no division. -/
noncomputable def bootBasisHonest {m mRP n t : ℕ} (d : ℕ) (A : Matrix (Fin κ) (Fin m) R)
    (β : Fin t → R) (f : Fin n → MvPolynomial (Fin mRP ⊕ Fin m) R)
    (xs : Fin (k + 1) → Fin mRP → R) (ws : Fin (k + 1) → Fin m → R) : BootBasisMsg R κ k d where
  cms j := A *ᵥ ws j
  es j := eval (Sum.elim (xs j) (ws j)) (bootPhi β f)
  q := sliceDec d (sliceOne R k (bootDefect (bootPhi β f) fun j => Sum.elim (xs j) (ws j)))

theorem bootBasisHonest_eq_toBasis {m mRP n t : ℕ} (d : ℕ) (A : Matrix (Fin κ) (Fin m) R)
    (β : Fin t → R) (f : Fin n → MvPolynomial (Fin mRP ⊕ Fin m) R)
    (xs : Fin (k + 1) → Fin mRP → R) (ws : Fin (k + 1) → Fin m → R) :
    bootBasisHonest d A β f xs ws = (bootHonest A β f xs ws).toBasis d := by
  rw [bootBasisHonest, BootMsg.toBasis, bootHonest]
  dsimp only
  rw [quotPart_divQuot (bootDefect_mem _ _)]

/-- The defect of a map of degree at most `d` with no constant term has degree at most `d`. -/
theorem totalDegree_bootDefect_le_of_eval_zero {σ : Type*} {Φ : MvPolynomial σ R}
    (hΦ : Φ.totalDegree ≤ d) (hΦ0 : eval 0 Φ = 0) (ω : Fin k → σ → R) :
    (bootDefect Φ ω).totalDegree ≤ d := by
  rcases Nat.eq_zero_or_pos d with rfl | hd
  · have hC := totalDegree_eq_zero_iff_eq_C.mp (Nat.le_zero.mp hΦ)
    have h0 : Φ = 0 := by
      rw [hC, eval_C] at hΦ0
      rw [hC, hΦ0, map_zero]
    simp [h0, bootDefect, interpolationDefect]
  · exact (totalDegree_bootDefect_le Φ ω).trans (max_le hΦ hd)

theorem totalDegree_sliceOne_bootHonest_le {m mRP n t : ℕ} {A : Matrix (Fin κ) (Fin m) R}
    (β : Fin t → R) {f : Fin n → MvPolynomial (Fin mRP ⊕ Fin m) R}
    (hdeg : ∀ i, (f i).totalDegree ≤ d) (hf0 : ∀ i, eval 0 (f i) = 0)
    (xs : Fin (k + 1) → Fin mRP → R) (ws : Fin (k + 1) → Fin m → R) :
    (sliceOne R k (quotPart (bootHonest A β f xs ws).K)).totalDegree ≤ d := by
  have hΦ0 : eval 0 (bootPhi β f) = 0 := by
    rw [eval_bootPhi]
    exact sum_eq_zero fun i _ => by rw [hf0 i, mul_zero]
  rw [bootHonest]
  dsimp only
  rw [quotPart_divQuot (bootDefect_mem _ _)]
  exact (totalDegree_sliceOne_le _).trans
    (totalDegree_bootDefect_le_of_eval_zero (totalDegree_bootPhi_le β hdeg) hΦ0 _)

/-- PGL-Boot completeness with basis messages, from `boot_complete`: the honest basis message
passes the basis checks, and at every challenge the output lies in `Ξ^acc` with norm bound
`(2Tk + 1)(b − 1)`. -/
theorem bootBasis_complete {m mRP n t b γ' : ℕ} {N : NormModel R} (Ch : ChallengeSet N)
    (hT : 1 ≤ Ch.T) {A : Matrix (Fin κ) (Fin m) R} {f : Fin n → MvPolynomial (Fin mRP ⊕ Fin m) R}
    (hdeg : ∀ i, (f i).totalDegree ≤ d) (hf0 : ∀ i, eval 0 (f i) = 0)
    {inp : AccInst R κ mRP t} {w : Fin m → R} (hacc : AccRel N A f γ' 1 inp ⟨w, 1⟩)
    {xs : Fin (k + 1) → Fin mRP → R} {ws : Fin (k + 1) → Fin m → R}
    (hxs : ∑ j : Fin (k + 1), (b : R) ^ (j : ℕ) • xs j = inp.x)
    (hws : ∑ j : Fin (k + 1), (b : R) ^ (j : ℕ) • ws j = w)
    (hnorm : ∀ j, N.vecNorm (ws j) ≤ b - 1) :
    bootBasisChecks (b : R) inp (bootBasisHonest d A inp.β f xs ws) ∧
      ∀ y : Fin k → R, (∀ j, y j ∈ Ch.C) →
        AccRel N A f ((2 * Ch.T * k + 1) * (b - 1)) 1
          (bootBasisVerifier inp xs (bootBasisHonest d A inp.β f xs ws) y)
          ⟨fig2Comb (fig2Point y) ws, 1⟩ := by
  obtain ⟨hchk, hout⟩ := boot_complete Ch hT hdeg hf0 hacc hxs hws hnorm
  have hsl := totalDegree_sliceOne_bootHonest_le (A := A) inp.β hdeg hf0 xs ws
  rw [bootBasisHonest_eq_toBasis]
  refine ⟨(bootBasisChecks_toBasis_iff_of_le _ inp hsl).mpr hchk.2, fun y hy => ?_⟩
  rw [bootBasisVerifier_toBasis_of_le inp xs hsl y]
  exact hout y hy

/-- PGL-Boot soundness with basis messages, deterministic algebraic core, from `boot_sound`. -/
theorem bootBasis_sound {m mRP n t : ℕ} {S : Finset R}
    (hS : ∀ c ∈ S, ∀ c' ∈ S, c ≠ c' → c - c' ∈ nonZeroDivisors R) (hd : 2 ≤ d)
    (hcard : d < S.card) {A : Matrix (Fin κ) (Fin m) R}
    {f : Fin n → MvPolynomial (Fin mRP ⊕ Fin m) R} (hdeg : ∀ i, (f i).totalDegree ≤ d) {b : R}
    {inp : AccInst R κ mRP t} {xs : Fin (k + 1) → Fin mRP → R}
    (hxs : ∑ j : Fin (k + 1), b ^ (j : ℕ) • xs j = inp.x) {msg : BootBasisMsg R κ k d}
    (hchk : bootBasisChecks b inp msg) {wbar : Fin (k + 1) → Fin m → R}
    (hopen : ∀ j, A *ᵥ wbar j = msg.cms j)
    (hout : ∀ y : Fin k → R, (∀ j, y j ∈ S) →
      ∑ i : Fin n, pow inp.β i *
          eval (Sum.elim (bootBasisVerifier inp xs msg y).x (fig2Comb (fig2Point y) wbar)) (f i) =
        (bootBasisVerifier inp xs msg y).e) :
    A *ᵥ (∑ j : Fin (k + 1), b ^ (j : ℕ) • wbar j) = inp.cm ∧
      ∑ i : Fin n, pow inp.β i *
          eval (Sum.elim inp.x (∑ j : Fin (k + 1), b ^ (j : ℕ) • wbar j)) (f i) = inp.e :=
  boot_sound hS hd hcard hdeg hxs ((bootChecks_toQuot_iff b inp msg).mpr hchk) hopen
    fun y hy => by rw [bootVerifier_toQuot]; exact hout y hy

/-- PGL-Boot completeness with basis messages on DR-001's homogenized accumulator, from
`hboot_complete`. -/
theorem hbootBasis_complete {m mRP n t b γ' : ℕ} {N : NormModel R} (Ch : ChallengeSet N)
    (hT : 1 ≤ Ch.T) {A : Matrix (Fin κ) (Fin m) R} {f : Fin n → MvPolynomial (Fin mRP ⊕ Fin m) R}
    (hf0 : ∀ i, eval 0 (f i) = 0) {inp : HAccInst R κ mRP t} {w : Fin m → R}
    (hacc : HAccRel N A f d γ' 1 inp ⟨w, 1⟩) {xs : Fin (k + 1) → Fin mRP → R}
    {ws : Fin (k + 1) → Fin m → R} (hxs : ∑ j : Fin (k + 1), (b : R) ^ (j : ℕ) • xs j = inp.x)
    (hws : ∑ j : Fin (k + 1), (b : R) ^ (j : ℕ) • ws j = w)
    (hnorm : ∀ j, N.vecNorm (ws j) ≤ b - 1) :
    bootBasisChecks (b : R) inp.toAccInst
        (bootBasisHonest d A inp.β (fun i => homogAt d inp.u (f i)) xs ws) ∧
      ∀ y : Fin k → R, (∀ j, y j ∈ Ch.C) →
        HAccRel N A f d ((2 * Ch.T * k + 1) * (b - 1)) 1
          (hbootBasisVerifier inp xs
            (bootBasisHonest d A inp.β (fun i => homogAt d inp.u (f i)) xs ws) y)
          ⟨fig2Comb (fig2Point y) ws, 1⟩ := by
  obtain ⟨hchk, hout⟩ := hboot_complete Ch hT hf0 hacc hxs hws hnorm
  have hsl := totalDegree_sliceOne_bootHonest_le (A := A) inp.β
    (fun i => totalDegree_homogAt_le d inp.u (f i)) (fun i => eval_zero_homogAt (hf0 i) d inp.u)
    xs ws
  rw [bootBasisHonest_eq_toBasis]
  refine ⟨(bootBasisChecks_toBasis_iff_of_le _ _ hsl).mpr hchk.2, fun y hy => ?_⟩
  rw [hbootBasisVerifier, bootBasisVerifier_toBasis_of_le _ xs hsl y]
  exact hout y hy

/-- PGL-Boot soundness with basis messages on DR-001's homogenized accumulator, deterministic
algebraic core, from `hboot_sound`. -/
theorem hbootBasis_sound {m mRP n t : ℕ} {S : Finset R}
    (hS : ∀ c ∈ S, ∀ c' ∈ S, c ≠ c' → c - c' ∈ nonZeroDivisors R) (hd : 2 ≤ d)
    (hcard : d < S.card) {A : Matrix (Fin κ) (Fin m) R}
    {f : Fin n → MvPolynomial (Fin mRP ⊕ Fin m) R} {b : R} {inp : HAccInst R κ mRP t}
    {xs : Fin (k + 1) → Fin mRP → R} (hxs : ∑ j : Fin (k + 1), b ^ (j : ℕ) • xs j = inp.x)
    {msg : BootBasisMsg R κ k d} (hchk : bootBasisChecks b inp.toAccInst msg)
    {wbar : Fin (k + 1) → Fin m → R} (hopen : ∀ j, A *ᵥ wbar j = msg.cms j)
    (hout : ∀ y : Fin k → R, (∀ j, y j ∈ S) →
      HAccEq f d (hbootBasisVerifier inp xs msg y) (fig2Comb (fig2Point y) wbar)) :
    A *ᵥ (∑ j : Fin (k + 1), b ^ (j : ℕ) • wbar j) = inp.cm ∧
      HAccEq f d inp (∑ j : Fin (k + 1), b ^ (j : ℕ) • wbar j) :=
  hboot_sound hS hd hcard hxs ((bootChecks_toQuot_iff b inp.toAccInst msg).mpr hchk) hopen
    fun y hy => by rw [hbootVerifier_toQuot]; exact hout y hy

/-! ## The honest prover may need every element of `V_{k,d}` -/

/-- `∑_{j ≤ c} L_j = Y_c`: the digits `ω_j = (1_{j ≤ c})_c` fold to the point `(Y_0, …, Y_k)`. -/
theorem sum_ite_le_lagrange (c : Fin (k + 1)) :
    ∑ j : Fin (k + 1), (if j ≤ c then lagrange R (k + 1) j.castSucc else 0) = X c := by
  induction c using Fin.induction with
  | zero =>
    rw [sum_eq_single (0 : Fin (k + 1)) (fun j _ hj => ite_eq_right fun h => hj (Fin.le_zero_iff.mp h))
      (fun h => absurd (mem_univ _) h), ite_eq_left le_rfl, Fin.castSucc_zero, lagrange_zero,
      show (0 : Fin (k + 2)) = (0 : Fin (k + 1)).castSucc from rfl, yVar_castSucc]
  | succ c ih =>
    have hsplit : ∀ j : Fin (k + 1), (if j ≤ c.succ then lagrange R (k + 1) j.castSucc else 0) =
        (if j ≤ c.castSucc then lagrange R (k + 1) j.castSucc else 0) +
          if j = c.succ then lagrange R (k + 1) j.castSucc else 0 := fun j => by
      rcases lt_trichotomy j c.succ with h | rfl | h
      · simp [h.le, Fin.le_castSucc_iff.mpr h, h.ne]
      · simp [Fin.le_castSucc_iff]
      · simp [not_le.mpr h, not_le.mpr (Fin.castSucc_lt_succ.trans h), h.ne']
    rw [sum_congr rfl fun j _ => hsplit j, sum_add_distrib, ih, sum_ite_eq' univ c.succ,
      ite_eq_left (mem_univ _), ← Fin.succ_castSucc, lagrange_succ, Fin.succ_castSucc, yVar_castSucc,
      yVar_castSucc]
    ring

/-- With the digits `ω_j = (1_{j ≤ c})_c`, Figure 3's `H = Φ(∑_j L_j ω_j)` is `Φ` itself. -/
theorem bootH_cumulative (Φ : MvPolynomial (Fin (k + 1)) R) :
    bootH Φ (fun j c => if j ≤ c then (1 : R) else 0) = Φ := by
  have h : (fun c => ∑ j : Fin (k + 1), lagrange R (k + 1) j.castSucc *
      C (if j ≤ c then (1 : R) else 0)) = X := by
    funext c
    rw [← sum_ite_le_lagrange c]
    exact sum_congr rfl fun j _ => by split_ifs <;> simp
  rw [bootH, h, aeval_X_left_apply]

/-- Every `P ∈ V_{k,d}`, for `d ≥ 2`, is the slice of the honest prover's quotient part
`H − ∑_j L_j e_j` (Figure 3, line 664) for a constraint map `Φ` of degree at most `d` with
`Φ(0) = 0`: take `Φ = ∑_{r ≤ s} Z_rs K_rs` with `K = sliceQuot P`, which lies in the ideal, and the
digits `ω_j = (1_{j ≤ c})_c`, which are the interpolation points. -/
theorem exists_sliceOne_bootDefect_eq (hd : 2 ≤ d) {P : MvPolynomial (Fin k) R}
    (hdeg : P.totalDegree ≤ d) (h1 : eval (fun _ => 1) P = 0) :
    ∃ Φ : MvPolynomial (Fin (k + 1)) R, Φ.totalDegree ≤ d ∧ eval 0 Φ = 0 ∧
      sliceOne R k (bootDefect Φ fun j c => if j ≤ c then (1 : R) else 0) = P := by
  set Φ := quotPart (sliceQuot P) with hΦ
  have hmem : Φ ∈ vanishingIdeal R (k + 1) := quotPart_mem _
  have hpt : ∀ j : Fin (k + 1),
      (fun c : Fin (k + 1) => if j ≤ c then (1 : R) else 0) = pt R (k + 1) j.castSucc := fun j => by
    funext c
    simp [pt, Fin.castSucc_le_castSucc_iff]
  have h0 : eval 0 Φ = 0 := by
    have h := eval_pt_of_mem hmem (Fin.last (k + 1))
    rwa [show pt R (k + 1) (Fin.last (k + 1)) = 0 by
      funext c
      simp [pt, not_le.mpr (Fin.castSucc_lt_last c)]] at h
  refine ⟨Φ, totalDegree_quotPart_le hd fun r s _ => (totalDegree_sliceQuot_le P r s).trans
    (Nat.sub_le_sub_right hdeg 2), h0, ?_⟩
  have hH := bootH_eq h0 fun j c => if j ≤ c then (1 : R) else 0
  rw [bootH_cumulative] at hH
  have hzero : ∑ j : Fin (k + 1), lagrange R (k + 1) j.castSucc *
      C (eval (fun c => if j ≤ c then (1 : R) else 0) Φ) = 0 :=
    sum_eq_zero fun j _ => by rw [hpt j, eval_pt_of_mem hmem, map_zero, mul_zero]
  rw [hzero, zero_add] at hH
  rw [← hH, hΦ]
  exact sliceOne_quotPart_sliceQuot h1

/-- Exactness for PGL-Boot. Over a finite ring with at least two elements, a message of `n` ring
elements from which the verifier recovers the slice `Q(1, y)` of the honest quotient part, for
every constraint map of degree at most `d ≥ 2` with no constant term and all digits, has
`n ≥ binom(k + d, d) − 1`. -/
theorem card_sliceExps_le_of_bootDefect [Fintype R] [Nontrivial R] (hd : 2 ≤ d) {n : ℕ}
    (g : (Fin n → R) → MvPolynomial (Fin k) R)
    (hg : ∀ Φ : MvPolynomial (Fin (k + 1)) R, Φ.totalDegree ≤ d → eval 0 Φ = 0 →
      ∀ ω : Fin (k + 1) → Fin (k + 1) → R, ∃ x, g x = sliceOne R k (bootDefect Φ ω)) :
    (k + d).choose d - 1 ≤ n :=
  card_sliceExps_le g fun _ hdeg h1 => by
    obtain ⟨Φ, hΦd, hΦ0, hP⟩ := exists_sliceOne_bootDefect_eq hd hdeg h1
    obtain ⟨x, hx⟩ := hg Φ hΦd hΦ0 _
    exact ⟨x, hx.trans hP⟩

/-! ## Extraction -/

/-- PGL-Boot's verifier accepts the basis message `msg` and the output witness `w` at `y` with
output bound `γ`. -/
def BootBasisAccepts {m n mRP t : ℕ} (N : NormModel R) (A : Matrix (Fin κ) (Fin m) R)
    (f : Fin n → MvPolynomial (Fin mRP ⊕ Fin m) R) (γ : ℕ) (b : R) (inp : AccInst R κ mRP t)
    (xs : Fin (k + 1) → Fin mRP → R) (msg : BootBasisMsg R κ k d) (y : Fin k → R)
    (w : Fin m → R) : Prop :=
  bootBasisChecks b inp msg ∧ AccRel N A f γ 1 (bootBasisVerifier inp xs msg y) ⟨w, 1⟩

/-- The same on DR-001's homogenized accumulator. -/
def HBootBasisAccepts {m n mRP t : ℕ} (N : NormModel R) (A : Matrix (Fin κ) (Fin m) R)
    (f : Fin n → MvPolynomial (Fin mRP ⊕ Fin m) R) (γ : ℕ) (b : R) (inp : HAccInst R κ mRP t)
    (xs : Fin (k + 1) → Fin mRP → R) (msg : BootBasisMsg R κ k d) (y : Fin k → R)
    (w : Fin m → R) : Prop :=
  bootBasisChecks b inp.toAccInst msg ∧ HAccRel N A f d γ 1 (hbootBasisVerifier inp xs msg y) ⟨w, 1⟩

theorem bootAccepts_toQuot_iff {m n mRP t γ : ℕ} {N : NormModel R}
    {A : Matrix (Fin κ) (Fin m) R} {f : Fin n → MvPolynomial (Fin mRP ⊕ Fin m) R} {b : R}
    {inp : AccInst R κ mRP t} {xs : Fin (k + 1) → Fin mRP → R} {msg : BootBasisMsg R κ k d}
    {y : Fin k → R} {w : Fin m → R} :
    BootAccepts N A f d γ b inp xs msg.toQuot y w ↔ BootBasisAccepts N A f γ b inp xs msg y w := by
  rw [BootAccepts, BootBasisAccepts, bootChecks_toQuot_iff, bootVerifier_toQuot]

theorem hbootBasisAccepts_iff {m n mRP t γ : ℕ} {N : NormModel R}
    {A : Matrix (Fin κ) (Fin m) R} {f : Fin n → MvPolynomial (Fin mRP ⊕ Fin m) R} {b : R}
    {inp : HAccInst R κ mRP t} {xs : Fin (k + 1) → Fin mRP → R} {msg : BootBasisMsg R κ k d}
    {y : Fin k → R} {w : Fin m → R} :
    HBootBasisAccepts N A f γ b inp xs msg y w ↔
      BootBasisAccepts N A (fun i => homogAt d inp.u (f i)) γ b inp.toAccInst xs msg y w := by
  rw [HBootBasisAccepts, BootBasisAccepts, hAccRel_iff]
  rfl

/-- PGL-Boot extraction with basis messages, from `boot_extract`. The openings `bootExtract`, the
slack `rewindSlack`, the collisions `bootCollision` and every bound are those of `boot_extract`:
they depend on the output witnesses and the commitments only. In particular the binding break is
`0` or a solution of `MSIS_{2k'(2T)^{k'−1}γ}`. -/
theorem bootBasis_extract {m n mRP t γ b : ℕ} {N : NormModel R} (Ch : ChallengeSet N)
    {S : Finset R} (hSC : S ⊆ Ch.C) (hd : 2 ≤ d) (hcard : d < S.card)
    {A : Matrix (Fin κ) (Fin m) R} {f : Fin n → MvPolynomial (Fin mRP ⊕ Fin m) R}
    (hdeg : ∀ i, (f i).totalDegree ≤ d) {inp : AccInst R κ mRP t}
    {xs : Fin (k + 1) → Fin mRP → R} (hxs : ∑ j : Fin (k + 1), (b : R) ^ (j : ℕ) • xs j = inp.x)
    {msg : BootBasisMsg R κ k d} {w : (Fin k → R) → Fin m → R}
    (hacc : ∀ y : Fin k → R, (∀ j, y j ∈ S) → BootBasisAccepts N A f γ (b : R) inp xs msg y (w y))
    {y y' : Fin k → R} (hy : ∀ j, y j ∈ S) (hy' : ∀ j, y' j ∈ S) (hne : ∀ j, y j ≠ y' j) :
    IsUnit (rewindSlack y y') ∧ (∀ j, A *ᵥ bootExtract w y y' j = msg.cms j) ∧
      (∀ y'' : Fin k → R, (∀ j, y'' j ∈ S) →
        bootCollision w y y' y'' = 0 ∨
          IsMSISSolution N A (2 * (k + 1) * (2 * Ch.T) ^ k * γ) (bootCollision w y y' y'')) ∧
      ((∀ y'' : Fin k → R, (∀ j, y'' j ∈ S) → bootCollision w y y' y'' = 0) →
        AccRel N A f (bootExtBound k Ch.T γ b) ((2 * Ch.T) ^ k) inp
          ⟨∑ j : Fin (k + 1), (b : R) ^ (j : ℕ) • bootExtract w y y' j, rewindSlack y y'⟩) :=
  boot_extract (msg := msg.toQuot) Ch hSC hd hcard hdeg hxs
    (fun y hy => bootAccepts_toQuot_iff.mpr (hacc y hy)) hy hy' hne

/-- PGL-Boot extraction with basis messages on DR-001's homogenized accumulator: `boot_extract`
for `f_u`, through `bootBasis_extract`, with the same openings, collisions and bounds. -/
theorem hbootBasis_extract {m n mRP t γ b : ℕ} {N : NormModel R} (Ch : ChallengeSet N)
    {S : Finset R} (hSC : S ⊆ Ch.C) (hd : 2 ≤ d) (hcard : d < S.card)
    {A : Matrix (Fin κ) (Fin m) R} {f : Fin n → MvPolynomial (Fin mRP ⊕ Fin m) R}
    {inp : HAccInst R κ mRP t} {xs : Fin (k + 1) → Fin mRP → R}
    (hxs : ∑ j : Fin (k + 1), (b : R) ^ (j : ℕ) • xs j = inp.x) {msg : BootBasisMsg R κ k d}
    {w : (Fin k → R) → Fin m → R}
    (hacc : ∀ y : Fin k → R, (∀ j, y j ∈ S) → HBootBasisAccepts N A f γ (b : R) inp xs msg y (w y))
    {y y' : Fin k → R} (hy : ∀ j, y j ∈ S) (hy' : ∀ j, y' j ∈ S) (hne : ∀ j, y j ≠ y' j) :
    IsUnit (rewindSlack y y') ∧ (∀ j, A *ᵥ bootExtract w y y' j = msg.cms j) ∧
      (∀ y'' : Fin k → R, (∀ j, y'' j ∈ S) →
        bootCollision w y y' y'' = 0 ∨
          IsMSISSolution N A (2 * (k + 1) * (2 * Ch.T) ^ k * γ) (bootCollision w y y' y'')) ∧
      ((∀ y'' : Fin k → R, (∀ j, y'' j ∈ S) → bootCollision w y y' y'' = 0) →
        HAccRel N A f d (bootExtBound k Ch.T γ b) ((2 * Ch.T) ^ k) inp
          ⟨∑ j : Fin (k + 1), (b : R) ^ (j : ℕ) • bootExtract w y y' j, rewindSlack y y'⟩) := by
  obtain ⟨h1, h2, h3, h4⟩ := bootBasis_extract (f := fun i => homogAt d inp.u (f i)) Ch hSC hd
    hcard (fun i => totalDegree_homogAt_le d inp.u (f i)) hxs
    (fun y hy => hbootBasisAccepts_iff.mp (hacc y hy)) hy hy' hne
  exact ⟨h1, h2, h3, fun h => (hAccRel_iff N A f d _ _ inp _).mpr (h4 h)⟩

end ProtogaLattice.Protocols
