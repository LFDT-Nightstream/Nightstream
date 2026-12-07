import ProtogaLattice.Spec.Parameters.V1
import ProtogaLattice.Proofs.Folding.Boot.Basis
import ProtogaLattice.Proofs.Folding.PGLFold.RewindShape
import tests.Meta.AxiomAudit
import tests.Paper.Extraction
import tests.Paper.Counterexamples

/-!
# Two improvements to the paper: quotients in a basis, a smaller MSIS bound

Each `def … : Prop` states a claim with Mathlib notions only, in the conventions of
`tests/Paper/Claims.lean` and `tests/Paper/Extraction.lean` (whose `Yv` and `lagrange_eq` this file reuses).
The exceptions are the norm model, as there, and the parameter targets, which read
`Params.v1Boot`: the profile with the boot that v1 has since deferred (DR-002). Each `theorem`
proves its target from the library (`Foundations.Polynomials.SliceBasis`, `Proofs.Folding.Boot.Basis`,
`Proofs.Folding.PGLFold.RewindShape`) or from earlier targets. Paper line numbers refer to
`docs/ProtogaLattice-Lattice-based-Algebraic-Folding_2026-1317.md`.

Item 1. Figures 2 and 3 send quotients `K_rs` with `deg K_rs ≤ d − 2`, but the verifiers use only
`Q = ∑_{r ≤ s} K_rs Z_rs` at points with `y_0 = 1`. On that slice `Q(1, y)` ranges over
`V_{k,d} = {P ∈ R[y_1, …, y_k] : deg P ≤ d, P(1, …, 1) = 0}` (`SliceDecomposition`). Sending
`Q(1, y)` in the basis `{y^a − 1 : 1 ≤ |a| ≤ d}` costs `binom(k + d, d) − 1` ring elements,
which is the minimum for any encoding of `V_{k,d}` by ring elements.

Item 2. Compare every accepted output with the extracted openings directly: the binding break
`v = s (ω'' − ∑_j L_j(1, y'') ω̄_j)`, `s = ∏_j z_j`, is a combination of accepted outputs with
products of challenges and gaps as coefficients, so `‖v‖ ≤ 2(k + 1)(2T)^k γ'` and binding needs
only `MSIS` at that bound (`FoldCommitmentExtraction`), not D.4's `2ϱB_ext`. The limits of that
argument are stated next to it.
-/

namespace ProtogaLattice.Tests.AuthorPoints

open MvPolynomial Finset ProtogaLattice.Math ProtogaLattice.Algebra ProtogaLattice.Relations
  ProtogaLattice.Protocols ProtogaLattice.Tests.Claims ProtogaLattice.Params ProtogaLattice.Tests.Notation
open scoped Matrix

universe u

/-! ## Item 1 (a): the basis of `V_{k,d}` and its count -/

/-- `A_{k,d}`: the exponents `a ∈ ℕ^k` with `1 ≤ |a| ≤ d`, the finitely supported
`a : Fin k →₀ ℕ` with `∑_i a_i = n` for some `n ∈ [1, d]`. -/
noncomputable abbrev Av (k d : ℕ) : Finset (Fin k →₀ ℕ) :=
  (Icc 1 d).biUnion fun n => (univ : Finset (Fin k)).finsuppAntidiag n

/-- The encoding `enc q = ∑_{a ∈ A_{k,d}} q_a (y^a − 1)`, where `monomial a 1` is `y^a`. -/
noncomputable abbrev encV (R : Type u) [CommRing R] (k d : ℕ) (q : Av k d → R) :
    MvPolynomial (Fin k) R :=
  ∑ a : Av k d, C (q a) * (monomial (a : Fin k →₀ ℕ) 1 - 1)

/-- The basis of `V_{k,d}`, over any commutative ring:
1. `a ∈ A_{k,d}` exactly when `1 ≤ |a| ≤ d`;
2. `|A_{k,d}| = binom(k + d, d) − 1`;
3. the coefficient of `y^a` in `enc q` is `q_a`, so `enc` is injective;
4. the image of `enc` is `V_{k,d}`: every `P` with `deg P ≤ d` and `P(1, …, 1) = 0` is
   `∑_{a ∈ A_{k,d}} coeff_a(P) (y^a − 1)`, and every `enc q` is such a `P`. -/
def SliceBasis : Prop :=
  ∀ (R : Type u) [CommRing R] (k d : ℕ),
    (∀ a : Fin k →₀ ℕ, a ∈ Av k d ↔ 1 ≤ (a.sum fun _ e => e) ∧ (a.sum fun _ e => e) ≤ d) ∧
      (Av k d).card = (k + d).choose d - 1 ∧
      (∀ (q : Av k d → R) (a : Av k d), (encV R k d q).coeff (a : Fin k →₀ ℕ) = q a) ∧
      Function.Injective (encV R k d) ∧
      Set.range (encV R k d) = {P | P.totalDegree ≤ d ∧ eval (fun _ => 1) P = 0}

theorem sliceBasis : SliceBasis.{u} := fun _ _ k d =>
  ⟨fun _ => mem_sliceExps, card_sliceExps k d, fun q a => congrFun (sliceDec_sliceEnc q) a,
    sliceEnc_injective, range_sliceEnc⟩

/-! ## Item 1 (b): the basis sees exactly what the quotients show -/

/-- With `SliceDecomposition`'s notation (`sl` is `Y_0 ↦ 1`, `Y_j ↦ y_j`), for `d ≥ 2` the slices
`∑_{0 ≤ r ≤ s ≤ k} sl(K_rs) sl(Z_rs)` with `deg K_rs ≤ d − 2` are exactly the polynomials `enc q`.
A verifier that evaluates `Q` only on the slice therefore receives the same set of polynomials
from basis coefficients as from quotients. -/
def BasisSeesQuotients : Prop :=
  ∀ (R : Type u) [CommRing R] (k d : ℕ), 2 ≤ d →
    let sl : MvPolynomial (Fin (k + 1)) R →ₐ[R] MvPolynomial (Fin k) R :=
      aeval (Fin.cons 1 X : Fin (k + 1) → MvPolynomial (Fin k) R)
    {P | ∃ K : Fin (k + 1) → Fin (k + 1) → MvPolynomial (Fin (k + 1)) R,
        (∀ r s, r ≤ s → (K r s).totalDegree ≤ d - 2) ∧
          P = ∑ r, ∑ s, if r ≤ s then sl (K r s) * sl (X r * (X s - 1)) else 0} =
      Set.range (encV R k d)

theorem basisSeesQuotients : BasisSeesQuotients.{u} := by
  intro R _ k d hd sl
  rw [(sliceBasis R k d).2.2.2.2]
  ext P
  exact (sliceDecomposition R k d hd P).symm

/-! ## Item 1 (c): the count is the minimum -/

/-- Exactness. Over a finite commutative ring with at least two elements, every map from `n`
ring elements whose image contains `V_{k,d}` has `n ≥ binom(k + d, d) − 1`. So no encoding of
the slice polynomials, linear or not, uses fewer ring elements than the basis. -/
def BasisMinimal : Prop :=
  ∀ (R : Type u) [CommRing R] [Fintype R] [Nontrivial R] (k d n : ℕ)
    (g : (Fin n → R) → MvPolynomial (Fin k) R),
    (∀ P : MvPolynomial (Fin k) R, P.totalDegree ≤ d → eval (fun _ => 1) P = 0 → ∃ x, g x = P) →
    (k + d).choose d - 1 ≤ n

theorem basisMinimal : BasisMinimal.{u} := fun _ _ _ _ _ _ _ g hg => card_sliceExps_le g hg

/-- Exactness for PGL-Boot (Figure 3, line 664). Write `Φ = ∑_i pow_i(β) f_i` as one map of
degree at most `d` with `Φ(0) = 0` on `k + 1` coordinates, and `ω_0, …, ω_k` for the digits. The
honest prover's quotient part is `H − ∑_j L_j e_j` with `H = Φ(∑_j L_j ω_j)` and `e_j = Φ(ω_j)`,
and the verifier reads it only through its slice `sl(H − ∑_j L_j e_j)`. Claim: over a finite
commutative ring with at least two elements and for `d ≥ 2`, every map from `n` ring elements
whose image contains that slice for every such `Φ` and all digits has `n ≥ binom(k + d, d) − 1`.
The reason is that every element of `V_{k,d}` is such a slice (`exists_sliceOne_bootDefect_eq`).
Not proved here: a verifier that computes `e*` from the message at every challenge of a grid
`C^k` with `|C| > d` determines the slice, by `GridVanishing`. Granting that step, the claim
bounds every message format that is complete for all constraint maps of degree at most `d`. -/
def BootMessageMinimal : Prop :=
  ∀ (R : Type u) [CommRing R] [Fintype R] [Nontrivial R] (k d n : ℕ), 2 ≤ d →
    let L : ℕ → MvPolynomial (Fin (k + 1)) R :=
      fun j => if j = 0 then Yv R (k + 1) 0 else Yv R (k + 1) j - Yv R (k + 1) (j - 1)
    let sl : MvPolynomial (Fin (k + 1)) R →ₐ[R] MvPolynomial (Fin k) R :=
      aeval (Fin.cons 1 X : Fin (k + 1) → MvPolynomial (Fin k) R)
    ∀ g : (Fin n → R) → MvPolynomial (Fin k) R,
      (∀ (Φ : MvPolynomial (Fin (k + 1)) R) (ω : Fin (k + 1) → Fin (k + 1) → R),
        Φ.totalDegree ≤ d → eval 0 Φ = 0 →
        ∃ x, g x = sl (aeval (fun c => ∑ j : Fin (k + 1), L j * C (ω j c)) Φ -
          ∑ j : Fin (k + 1), L j * C (eval (ω j) Φ))) →
      (k + d).choose d - 1 ≤ n

theorem bootMessageMinimal : BootMessageMinimal.{u} := by
  intro R _ _ _ k d n hd L sl g hg
  refine card_sliceExps_le_of_bootDefect hd g fun Φ hΦd hΦ0 ω => ?_
  obtain ⟨x, hx⟩ := hg Φ ω hΦd hΦ0
  refine ⟨x, hx.trans ?_⟩
  have hL : ∀ j : Fin (k + 1), L j = lagrange R (k + 1) j.castSucc := fun j => by
    rw [lagrange_eq, Fin.val_castSucc]
  have hP : aeval (fun c => ∑ j : Fin (k + 1), L j * C (ω j c)) Φ -
      ∑ j : Fin (k + 1), L j * C (eval (ω j) Φ) = bootDefect Φ ω := by
    simp only [hL]
    show bootH Φ ω - _ = _
    rw [bootH_eq hΦ0 ω, add_sub_cancel_left]
  rw [hP]
  rfl

/-! ## Item 1 (d): PGL-Boot with basis messages

The conventions of the Boot targets in `tests/Paper/Claims.lean` and of `tests/V1/SlackFold.lean`:
`k' = k + 1` digits, challenges `y_1, …, y_k` numbered `0, …, k − 1`, `L j` is
`L_j = Y_j − Y_{j−1}` (`L_0 = Y_0`), `D_j = ∑_{i ≤ j} b^i`, `Q K y = ∑_{r ≤ s} K_rs(y) Z_rs(y)`,
`f^h` written out over `Option σ` with `none` the slack `u`. A basis message replaces `K` by
coefficients `q : A_{k,d} → R`, and `enc q` stands for `Q(1, y)`. Since `D_0 = 1`,
`Q(D) = enc q (D_1, …, D_k)`. -/

/-- The transfer between quotient and basis messages for Figure 3 (lines 660–701), with
ERR-PGL-001's index set and ERR-PGL-004's sign. A message is `(t_j, e_j)_j` with quotients `K_rs`
or with coefficients `q`. Figure 3's checks are `deg K_rs ≤ d − 2`, `∑_j b^j t_j = t` and
`∑_j b^j e_j = e − Q(K, D)` for quotients, and `∑_j b^j t_j = t` and
`∑_j b^j e_j = e − enc q (D_1, …, D_k)` for coefficients, with no degree check. The output `e*` at
`(1, y)` is `Q(K, (1, y)) + ∑_j L_j(1, y) e_j`, or `enc q (y) + ∑_j L_j(1, y) e_j`. The other
outputs, `t* = ∑_j L_j(1, y) t_j`, `x* = ∑_j L_j(1, y) x_j` and `β`, read neither `K` nor `q`.
Claims:
1. for every `q` some `K` has the same checks, for every `(t, e, t_j, e_j)`, and the same `e*` at
   every `y`;
2. for `d ≥ 2`, for every `K` that passes the degree check, some `q` has the same checks and the
   same `e*`. -/
def BootBasisTransfer : Prop :=
  ∀ (R : Type u) [CommRing R] (κ k d : ℕ) (b : R),
    let L : ℕ → MvPolynomial (Fin (k + 1)) R :=
      fun j => if j = 0 then Yv R (k + 1) 0 else Yv R (k + 1) j - Yv R (k + 1) (j - 1)
    let D : Fin (k + 1) → R := fun j => ∑ i ∈ range (j + 1), b ^ i
    let D' : Fin k → R := fun j => ∑ i ∈ range (j + 2), b ^ i
    let Q : (Fin (k + 1) → Fin (k + 1) → MvPolynomial (Fin (k + 1)) R) → (Fin (k + 1) → R) → R :=
      fun K y => ∑ r, ∑ s, if r ≤ s then eval y (K r s) * (y r * (y s - 1)) else 0
    let checksQ : (Fin κ → R) → R → (Fin (k + 1) → Fin κ → R) → (Fin (k + 1) → R) →
        (Fin (k + 1) → Fin (k + 1) → MvPolynomial (Fin (k + 1)) R) → Prop :=
      fun cm e cms es K => (∀ r s, r ≤ s → (K r s).totalDegree ≤ d - 2) ∧
        ∑ j : Fin (k + 1), b ^ (j : ℕ) • cms j = cm ∧
        ∑ j : Fin (k + 1), b ^ (j : ℕ) * es j = e - Q K D
    let checksB : (Fin κ → R) → R → (Fin (k + 1) → Fin κ → R) → (Fin (k + 1) → R) →
        (Av k d → R) → Prop :=
      fun cm e cms es q => ∑ j : Fin (k + 1), b ^ (j : ℕ) • cms j = cm ∧
        ∑ j : Fin (k + 1), b ^ (j : ℕ) * es j = e - eval D' (encV R k d q)
    let outQ : (Fin (k + 1) → Fin (k + 1) → MvPolynomial (Fin (k + 1)) R) → (Fin (k + 1) → R) →
        (Fin k → R) → R :=
      fun K es y => Q K (Fin.cons 1 y) + ∑ j : Fin (k + 1), eval (Fin.cons 1 y) (L j) * es j
    let outB : (Av k d → R) → (Fin (k + 1) → R) → (Fin k → R) → R :=
      fun q es y => eval y (encV R k d q) + ∑ j : Fin (k + 1), eval (Fin.cons 1 y) (L j) * es j
    (∀ q : Av k d → R, ∃ K : Fin (k + 1) → Fin (k + 1) → MvPolynomial (Fin (k + 1)) R,
      ∀ cm e cms es, (checksQ cm e cms es K ↔ checksB cm e cms es q) ∧
        ∀ y, outQ K es y = outB q es y) ∧
    (2 ≤ d → ∀ K : Fin (k + 1) → Fin (k + 1) → MvPolynomial (Fin (k + 1)) R,
      (∀ r s, r ≤ s → (K r s).totalDegree ≤ d - 2) →
      ∃ q : Av k d → R, ∀ cm e cms es, (checksB cm e cms es q ↔ checksQ cm e cms es K) ∧
        ∀ y, outB q es y = outQ K es y)

theorem bootSlicePoint_eq {R : Type u} [CommRing R] (b : R) (k : ℕ) :
    bootSlicePoint b k = fun j : Fin k => ∑ i ∈ range (j + 2), b ^ i := by
  funext j
  simp [bootSlicePoint, bootPoint, Fin.tail]

theorem eval_cons_L {R : Type u} [CommRing R] {k : ℕ} (y : Fin k → R) (j : Fin (k + 1)) :
    eval (Fin.cons 1 y)
        (if (j : ℕ) = 0 then Yv R (k + 1) 0 else Yv R (k + 1) j - Yv R (k + 1) ((j : ℕ) - 1)) =
      eval (fig2Point y) (lagrange R (k + 1) j.castSucc) := by
  rw [lagrange_eq, Fin.val_castSucc]
  rfl

theorem bootBasisTransfer : BootBasisTransfer.{u} := by
  intro R _ κ k d b L D D' Q checksQ checksB outQ outB
  have hQ : ∀ K y, Q K y = eval y (quotPart K) := fun K y => (eval_quotPart y K).symm
  have hD' : D' = bootSlicePoint b k := (bootSlicePoint_eq b k).symm
  have hL : ∀ (y : Fin k → R) (j : Fin (k + 1)),
      eval (Fin.cons 1 y) (L j) = eval (fig2Point y) (lagrange R (k + 1) j.castSucc) :=
    fun y j => eval_cons_L y j
  let inp : (Fin κ → R) → R → AccInst R κ 0 0 := fun cm e => ⟨cm, 0, 0, e⟩
  have hchkQ : ∀ cm e cms es K,
      checksQ cm e cms es K ↔ bootChecks d b (inp cm e) ⟨cms, es, K⟩ := fun cm e cms es K => by
    simp only [checksQ, bootChecks, hQ]
    rfl
  have hchkB : ∀ cm e cms es q, checksB cm e cms es q ↔
      bootBasisChecks b (inp cm e) (⟨cms, es, q⟩ : BootBasisMsg R κ k d) := fun cm e cms es q => by
    simp only [checksB, bootBasisChecks, hD']
    rfl
  have houtQ : ∀ K es y, outQ K es y = (bootVerifier (inp 0 0) (fun _ => 0) ⟨0, es, K⟩ y).e :=
    fun K es y => by
      simp only [outQ, bootVerifier, hQ, hL]
      rfl
  have houtB : ∀ q es y, outB q es y =
      (bootBasisVerifier (inp 0 0) (fun _ => 0) (⟨0, es, q⟩ : BootBasisMsg R κ k d) y).e :=
    fun q es y => by
      simp only [outB, bootBasisVerifier, hL]
      rfl
  refine ⟨fun q => ⟨(⟨0, 0, q⟩ : BootBasisMsg R κ k d).toQuot.K, fun cm e cms es =>
    ⟨?_, fun y => ?_⟩⟩, fun hd K hK => ⟨((⟨0, 0, K⟩ : BootMsg R κ k).toBasis d).q,
    fun cm e cms es => ⟨?_, fun y => ?_⟩⟩⟩
  · rw [hchkQ, hchkB]
    exact bootChecks_toQuot_iff b (inp cm e) ⟨cms, es, q⟩
  · rw [houtQ, houtB]
    exact congrArg AccInst.e (bootVerifier_toQuot (inp 0 0) (fun _ => 0) ⟨0, es, q⟩ y)
  · erw [hchkB, hchkQ]
    exact bootBasisChecks_toBasis_iff hd b (inp cm e) (msg := ⟨cms, es, K⟩) hK
  · erw [houtB, houtQ]
    exact congrArg AccInst.e
      (bootBasisVerifier_toBasis hd (inp 0 0) (fun _ => 0) (msg := ⟨0, es, K⟩) hK y)

/-- PGL-Boot completeness with basis messages on DR-001's homogenized accumulator (Theorem 3,
D.5 "Correctness"), in the setting of `HBootComplete` (`tests/V1/SlackFold.lean`): some coefficients `q`
pass the two basis checks, and at every challenge the output, with the input's `u`, lies in the
homogenized relation with norm bound `(2Tk + 1)(b − 1)`, where `e* = enc q (y) + ∑_j c_j e_j`.
The honest prover reads `q` off the slice of Theorem 1's defect, with no division
(`bootBasisHonest`). As in `HBootComplete`, neither `deg f_i ≤ d` nor `d ≥ 2` is assumed. -/
def HBootBasisComplete : Prop :=
  ∀ (R : Type u) [CommRing R] (N : NormModel R) (Ch : ChallengeSet N)
    (κ m mRP n t k d b : ℕ) (A : Matrix (Fin κ) (Fin m) R)
    (f : Fin n → MvPolynomial (Fin mRP ⊕ Fin m) R),
    1 ≤ Ch.T → (∀ i, eval 0 (f i) = 0) →
    let pw : (Fin t → R) → ℕ → R := fun β i => ∏ l : Fin t, if i.testBit l then β l else 1
    let fh : Fin n → MvPolynomial (Option (Fin mRP ⊕ Fin m)) R := fun i =>
      ∑ l ∈ range (d + 1), X none ^ (d - l) * rename some (homogeneousComponent l (f i))
    let L : ℕ → MvPolynomial (Fin (k + 1)) R :=
      fun j => if j = 0 then Yv R (k + 1) 0 else Yv R (k + 1) j - Yv R (k + 1) (j - 1)
    let D' : Fin k → R := fun j => ∑ i ∈ range (j + 2), (b : R) ^ i
    ∀ (cm : Fin κ → R) (x : Fin mRP → R) (u : R) (β : Fin t → R) (e : R) (w : Fin m → R)
      (xs : Fin (k + 1) → Fin mRP → R) (ws : Fin (k + 1) → Fin m → R),
      A *ᵥ w = cm → ∑ i : Fin n, pw β i * eval (Option.elim' u (Sum.elim x w)) (fh i) = e →
      ∑ j : Fin (k + 1), (b : R) ^ (j : ℕ) • xs j = x →
      ∑ j : Fin (k + 1), (b : R) ^ (j : ℕ) • ws j = w → (∀ j c, N.norm (ws j c) ≤ b - 1) →
      let es : Fin (k + 1) → R :=
        fun j => ∑ i : Fin n, pw β i * eval (Option.elim' u (Sum.elim (xs j) (ws j))) (fh i)
      ∃ q : Av k d → R,
        ∑ j : Fin (k + 1), (b : R) ^ (j : ℕ) • (A *ᵥ ws j) = cm ∧
        ∑ j : Fin (k + 1), (b : R) ^ (j : ℕ) * es j = e - eval D' (encV R k d q) ∧
        ∀ y : Fin k → R, (∀ j, y j ∈ Ch.C) →
          let c : Fin (k + 1) → R := fun j => eval (Fin.cons 1 y) (L j)
          A *ᵥ (∑ j, c j • ws j) = ∑ j, c j • (A *ᵥ ws j) ∧
            (∀ i, N.norm ((∑ j, c j • ws j) i) ≤ (2 * Ch.T * k + 1) * (b - 1)) ∧
            ∑ i : Fin n, pw β i *
                eval (Option.elim' u (Sum.elim (∑ j, c j • xs j) (∑ j, c j • ws j))) (fh i) =
              eval y (encV R k d q) + ∑ j, c j * es j

theorem hbootBasisComplete : HBootBasisComplete.{u} := by
  intro R _ N Ch κ m mRP n t k d b A f hT hf0 pw fh L D' cm x u β e w xs ws hA he hxs hws hnorm
    es
  set fu : Fin n → MvPolynomial (Fin mRP ⊕ Fin m) R := fun i => homogAt d u (f i) with hfu
  have hD' : D' = bootSlicePoint (b : R) k := (bootSlicePoint_eq (b : R) k).symm
  have hes : ∀ j, es j = (bootBasisHonest d A β fu xs ws).es j := fun j => by
    show es j = eval (Sum.elim (xs j) (ws j)) (bootPhi β fu)
    rw [eval_bootPhi, hfu]
    simp only [eval_homogAt]
    rfl
  have hacc : HAccRel N A f d (N.vecNorm w) 1 ⟨⟨cm, x, β, e⟩, u⟩ ⟨w, 1⟩ :=
    ⟨N.opNorm_one_le, hA, by rw [one_smul], he⟩
  obtain ⟨⟨hcm, hDc⟩, hout⟩ := hbootBasis_complete Ch hT hf0 hacc hxs hws
    (fun j => N.vecNorm_le_iff.mpr (hnorm j))
  refine ⟨(bootBasisHonest d A β fu xs ws).q, hcm, ?_, fun y hy => ?_⟩
  · simp only [hes, hD']
    exact hDc
  · obtain ⟨-, hAy, hny, hey⟩ := hout y hy
    dsimp only [HAccEq, hbootBasisVerifier, bootBasisVerifier, bootBasisHonest] at hAy hny hey
    rw [one_smul] at hny
    intro c
    have hcj : ∀ j, c j = eval (fig2Point y) (lagrange R (k + 1) j.castSucc) := fun j =>
      eval_cons_L y j
    have hc : ∀ (M : ℕ) (v : Fin (k + 1) → Fin M → R),
        ∑ j : Fin (k + 1), c j • v j = fig2Comb (fig2Point y) v := fun M v => by
      rw [fig2Comb_eq_sum]
      exact sum_congr rfl fun j _ => by rw [hcj]
    refine ⟨?_, ?_, ?_⟩
    · rw [hc, hc]
      exact hAy
    · rw [hc]
      exact N.vecNorm_le_iff.mp hny
    · rw [hc, hc]
      have hsum : ∑ j : Fin (k + 1), c j * es j = ∑ j : Fin (k + 1),
          eval (fig2Point y) (lagrange R (k + 1) j.castSucc) *
            eval (Sum.elim (xs j) (ws j)) (bootPhi β fu) :=
        sum_congr rfl fun j _ => by rw [hcj, hes]; rfl
      rw [hsum]
      exact hey

/-- PGL-Boot soundness with basis messages on DR-001's homogenized accumulator, deterministic
algebraic core (Theorem 3, D.5 "Soundness"), in the setting of `HBootSound`
(`tests/V1/SlackFold.lean`). If the coefficients `q` pass the two basis checks and openings `w̄_j` of the
`t_j` satisfy the homogenized output equation with `e* = enc q (y) + ∑_j c_j e_j` at every
challenge in `S^k`, then `w̄ = ∑_j b^j w̄_j` opens `t` and satisfies the input's homogenized
accumulator equation. -/
def HBootBasisSound : Prop :=
  ∀ (R : Type u) [CommRing R] (S : Finset R) (κ m mRP n t k d : ℕ) (b : R)
    (A : Matrix (Fin κ) (Fin m) R) (f : Fin n → MvPolynomial (Fin mRP ⊕ Fin m) R),
    (∀ a ∈ S, ∀ a' ∈ S, a ≠ a' → a - a' ∈ nonZeroDivisors R) → 2 ≤ d → d < S.card →
    let pw : (Fin t → R) → ℕ → R := fun β i => ∏ l : Fin t, if i.testBit l then β l else 1
    let fh : Fin n → MvPolynomial (Option (Fin mRP ⊕ Fin m)) R := fun i =>
      ∑ l ∈ range (d + 1), X none ^ (d - l) * rename some (homogeneousComponent l (f i))
    let L : ℕ → MvPolynomial (Fin (k + 1)) R :=
      fun j => if j = 0 then Yv R (k + 1) 0 else Yv R (k + 1) j - Yv R (k + 1) (j - 1)
    let D' : Fin k → R := fun j => ∑ i ∈ range (j + 2), b ^ i
    ∀ (cm : Fin κ → R) (x : Fin mRP → R) (u : R) (β : Fin t → R) (e : R)
      (xs : Fin (k + 1) → Fin mRP → R) (cms : Fin (k + 1) → Fin κ → R) (es : Fin (k + 1) → R)
      (q : Av k d → R) (wbar : Fin (k + 1) → Fin m → R),
      ∑ j : Fin (k + 1), b ^ (j : ℕ) • xs j = x →
      ∑ j : Fin (k + 1), b ^ (j : ℕ) • cms j = cm →
      ∑ j : Fin (k + 1), b ^ (j : ℕ) * es j = e - eval D' (encV R k d q) →
      (∀ j, A *ᵥ wbar j = cms j) →
      (∀ y : Fin k → R, (∀ j, y j ∈ S) →
        let c : Fin (k + 1) → R := fun j => eval (Fin.cons 1 y) (L j)
        ∑ i : Fin n, pw β i *
            eval (Option.elim' u (Sum.elim (∑ j, c j • xs j) (∑ j, c j • wbar j))) (fh i) =
          eval y (encV R k d q) + ∑ j, c j * es j) →
      A *ᵥ (∑ j : Fin (k + 1), b ^ (j : ℕ) • wbar j) = cm ∧
        ∑ i : Fin n, pw β i *
            eval (Option.elim' u (Sum.elim x (∑ j : Fin (k + 1), b ^ (j : ℕ) • wbar j))) (fh i) =
          e

theorem hbootBasisSound : HBootBasisSound.{u} := by
  intro R _ S κ m mRP n t k d b A f hS hd hcard pw fh L D' cm x u β e xs cms es q wbar hxs hcm hD
    hopen hout
  have hD' : D' = bootSlicePoint b k := (bootSlicePoint_eq b k).symm
  refine hbootBasis_sound (inp := ⟨⟨cm, x, β, e⟩, u⟩) (msg := ⟨cms, es, q⟩) hS hd hcard hxs
    ⟨hcm, by rw [← hD']; exact hD⟩ hopen fun y hy => ?_
  have h := hout y hy
  have hcj : ∀ j : Fin (k + 1), eval (Fin.cons 1 y) (L j) =
      eval (fig2Point y) (lagrange R (k + 1) j.castSucc) := fun j => eval_cons_L y j
  simp only [hcj] at h
  dsimp only [HAccEq, hbootBasisVerifier, bootBasisVerifier]
  rw [fig2Comb_eq_sum, fig2Comb_eq_sum]
  exact h

/-- PGL-Boot knowledge soundness without probability with basis messages, on DR-001's homogenized
accumulator (Theorem 3; D.5 "Soundness"), in the setting of `BootExtraction`
(`tests/Paper/Extraction.lean`): the message `(t_j, e_j)_j, q` passes the two basis checks, and at
every `y ∈ S^k` the output witness `w*(y)` opens `∑_j c_j t_j`, has norm at most `γ`, and
satisfies `∑_i pow_i(β) f_i^h(u, ∑_j c_j x_j, w*(y)) = enc q (y) + ∑_j c_j e_j`.

The extractor, the openings `w̄_j`, the slack `s`, the input witness `w̄` and the collision `v` are
`BootExtraction`'s, and so are the claims: `s` is a unit, `A w̄_j = t_j`, every `v` is `0` or a
nonzero kernel vector of `A` of norm at most `2k'(2T)^{k'−1}γ`, and if every `v` is `0` then
`(w̄, s)` lies in the homogenized relation with `‖s‖_op ≤ (2T)^k` and
`γ_ext = (2T)^k γ + (kT + ∑_{l=1}^{k} D_l)(2T)^{k−1}(2γ)`. The MSIS bound is unchanged. -/
def HBootBasisExtraction : Prop :=
  ∀ (R : Type u) [CommRing R] (N : NormModel R) (Ch : ChallengeSet N) (S : Finset R)
    (κ m mRP n t k d γ b : ℕ) (A : Matrix (Fin κ) (Fin m) R)
    (f : Fin n → MvPolynomial (Fin mRP ⊕ Fin m) R),
    S ⊆ Ch.C → 2 ≤ d → d < S.card →
    let pw : (Fin t → R) → ℕ → R := fun β i => ∏ l : Fin t, if i.testBit l then β l else 1
    let fh : Fin n → MvPolynomial (Option (Fin mRP ⊕ Fin m)) R := fun i =>
      ∑ l ∈ range (d + 1), X none ^ (d - l) * rename some (homogeneousComponent l (f i))
    let L : ℕ → MvPolynomial (Fin (k + 1)) R :=
      fun j => if j = 0 then Yv R (k + 1) 0 else Yv R (k + 1) j - Yv R (k + 1) (j - 1)
    let D' : Fin k → R := fun j => ∑ i ∈ range (j + 2), (b : R) ^ i
    ∀ (cm : Fin κ → R) (x : Fin mRP → R) (u : R) (β : Fin t → R) (e : R)
      (xs : Fin (k + 1) → Fin mRP → R) (cms : Fin (k + 1) → Fin κ → R) (es : Fin (k + 1) → R)
      (q : Av k d → R) (w : (Fin k → R) → Fin m → R),
      ∑ j : Fin (k + 1), (b : R) ^ (j : ℕ) • xs j = x →
      ∑ j : Fin (k + 1), (b : R) ^ (j : ℕ) • cms j = cm →
      ∑ j : Fin (k + 1), (b : R) ^ (j : ℕ) * es j = e - eval D' (encV R k d q) →
      (∀ y : Fin k → R, (∀ j, y j ∈ S) →
        A *ᵥ w y = ∑ j : Fin (k + 1), eval (Fin.cons 1 y) (L j) • cms j ∧
          (∀ i, N.norm (w y i) ≤ γ) ∧
          ∑ i : Fin n, pw β i * eval (Option.elim' u
              (Sum.elim (∑ j : Fin (k + 1), eval (Fin.cons 1 y) (L j) • xs j) (w y))) (fh i) =
            eval y (encV R k d q) + ∑ j : Fin (k + 1), eval (Fin.cons 1 y) (L j) * es j) →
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
            ∑ i : Fin n, pw β i * eval (Option.elim' u (Sum.elim x wext)) (fh i) = e)

theorem hbootBasisExtraction : HBootBasisExtraction.{u} := by
  intro R _ N Ch S κ m mRP n t k d γ b A f hSC hd hcard pw fh L D' cm x u β e xs cms es q w hxs
    hcm hDc hacc y y' hy hy' hne z Δ wbar s wext v
  have hD' : D' = bootSlicePoint (b : R) k := (bootSlicePoint_eq (b : R) k).symm
  have hcj : ∀ (y : Fin k → R) (j : Fin (k + 1)),
      eval (Fin.cons 1 y) (L j) = eval (fig2Point y) (lagrange R (k + 1) j.castSucc) :=
    fun y j => eval_cons_L y j
  have hcomb : ∀ (y : Fin k → R) (M : ℕ) (u : Fin (k + 1) → Fin M → R),
      ∑ j : Fin (k + 1), eval (Fin.cons 1 y) (L j) • u j = fig2Comb (fig2Point y) u :=
    fun y M u => by
    rw [fig2Comb_eq_sum]
    exact sum_congr rfl fun j _ => by rw [hcj]
  let inp : HAccInst R κ mRP t := ⟨⟨cm, x, β, e⟩, u⟩
  let msg : BootBasisMsg R κ k d := ⟨cms, es, q⟩
  have hacc' : ∀ y : Fin k → R, (∀ j, y j ∈ S) →
      HBootBasisAccepts N A f γ (b : R) inp xs msg y (w y) := fun y hy => by
    obtain ⟨hA, hn, he⟩ := hacc y hy
    refine ⟨⟨hcm, by rw [← hD']; exact hDc⟩, N.opNorm_one_le, ?_,
      by rw [one_smul]; exact N.vecNorm_le_iff.mpr hn, ?_⟩
    · show A *ᵥ w y = fig2Comb (fig2Point y) cms
      rw [← hcomb]
      exact hA
    · show ∑ i : Fin n, pow β i * eval (Option.elim' u
          (Sum.elim (fig2Comb (fig2Point y) xs) (w y))) (homogenize d (f i)) =
        eval y (sliceEnc q) +
          ∑ j : Fin (k + 1), eval (fig2Point y) (lagrange R (k + 1) j.castSucc) * es j
      rw [← hcomb]
      simp only [hcj] at he ⊢
      exact he
  obtain ⟨hs, hopen, hcoll, hvalid⟩ := hbootBasis_extract Ch hSC hd hcard hxs hacc' hy hy' hne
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

/-! ## Item 1 (e): the counts -/

/-- Prover ring elements for the quotient part with `k` fresh inputs and degree `d`, after
`y_0 = 1`, and the basis count. `corrected` is Figure 2 with ERR-PGL-002's index set
`0 ≤ r ≤ s ≤ k` without `K_00`, whose `Z_00` vanishes at `y_0 = 1`, each `K_rs` of degree at most
`d − 2` in `k` variables; `printed` is Table 4's `k(k + 1)/2 · binom(k + d − 2, k)` (line 769);
`basis` is `|A_{k,d}|`; `dr001` is DR-001's `binom(k + d, d) − 1 − k`. Claims: at `d = 2` the
corrected count equals the basis count for every `k`, so the basis gains nothing there; the table
at `(k, d) ∈ {(1, 2), (2, 2), (3, 2), (1, 5), (2, 5), (3, 5)}`; and `basis = |A_{k,d}|`. -/
def QuotientCounts : Prop :=
  let corrected : ℕ → ℕ → ℕ := fun k d => ((k + 1) * (k + 2) / 2 - 1) * (k + d - 2).choose k
  let printed : ℕ → ℕ → ℕ := fun k d => k * (k + 1) / 2 * (k + d - 2).choose k
  let basis : ℕ → ℕ → ℕ := fun k d => (k + d).choose d - 1
  let dr001 : ℕ → ℕ → ℕ := fun k d => (k + d).choose d - 1 - k
  (∀ k, corrected k 2 = basis k 2) ∧
    [(1, 2), (2, 2), (3, 2), (1, 5), (2, 5), (3, 5)].map
        (fun p : ℕ × ℕ => (corrected p.1 p.2, printed p.1 p.2, basis p.1 p.2, dr001 p.1 p.2)) =
      [(2, 1, 2, 1), (5, 3, 5, 3), (9, 6, 9, 6), (8, 4, 5, 4), (50, 30, 20, 18),
        (180, 120, 55, 52)] ∧
    ∀ k d, basis k d = (Av k d).card

theorem quotientCounts : QuotientCounts := by
  refine ⟨fun k => ?_, by decide, fun k d => (card_sliceExps k d).symm⟩
  simp only [Nat.add_sub_cancel, Nat.choose_self, mul_one, Nat.choose_two_right,
    show k + 2 - 1 = k + 1 by omega]
  rw [Nat.mul_comm (k + 2)]

/-- PGL-Boot with `k'` digits, as Figure 2 with `k = k' − 1` challenges: the quotient count
`(k'(k' + 1)/2 − 1) · binom(k' − 1 + d − 2, k' − 1)` against the basis count
`binom(k' − 1 + d, d) − 1`, and Table 4's printed PGL-Boot count
`k'(k' − 1)/2 · binom(k' + d − 3, k' − 1)` (line 769). At `d = 2` the two counts agree for every
`k' ≥ 1`. At `v1Boot` (`k' = 2`, `d = d_fold = 25`):
`48` quotient coefficients against `25` basis coefficients (Table 4 prints `24`, below the
minimum of `BasisMinimal`, as ERR-PGL-002's index set is incomplete). With the `k'` errors `e_j`,
v1's boot message shrinks from `50` to `27` ring elements of `4096` bits, `25600` to `13824`
bytes; the quotient part alone from `24576` to `12800` bytes. The `16384` bytes of commitments do
not change. -/
def V1BootBasis : Prop :=
  let quot : ℕ → ℕ → ℕ := fun k' d => (k' * (k' + 1) / 2 - 1) * (k' - 1 + d - 2).choose (k' - 1)
  let basis : ℕ → ℕ → ℕ := fun k' d => (k' - 1 + d).choose d - 1
  let printed : ℕ → ℕ → ℕ := fun k' d => k' * (k' - 1) / 2 * (k' + d - 3).choose (k' - 1)
  (∀ k', 1 ≤ k' → quot k' 2 = basis k' 2) ∧ v1Boot.k' = 2 ∧ v1Boot.foldDegree = 25 ∧
    v1Boot.ringBits = 4096 ∧
    quot v1Boot.k' v1Boot.foldDegree = 48 ∧
    quot v1Boot.k' v1Boot.foldDegree = v1Boot.bootQuotients * v1Boot.bootQuotCoeffs ∧
    basis v1Boot.k' v1Boot.foldDegree = 25 ∧
    basis v1Boot.k' v1Boot.foldDegree = (Av (v1Boot.k' - 1) v1Boot.foldDegree).card ∧
    printed v1Boot.k' v1Boot.foldDegree = 24 ∧
    v1Boot.bootMsgs = quot v1Boot.k' v1Boot.foldDegree + v1Boot.k' ∧ v1Boot.bootProofBits / 8 = 25600 ∧
    (basis v1Boot.k' v1Boot.foldDegree + v1Boot.k') * v1Boot.ringBits / 8 = 13824 ∧
    quot v1Boot.k' v1Boot.foldDegree * v1Boot.ringBits / 8 = 24576 ∧
    basis v1Boot.k' v1Boot.foldDegree * v1Boot.ringBits / 8 = 12800 ∧ v1Boot.bootCommitBits / 8 = 16384

theorem v1BootBasis : V1BootBasis := by
  obtain ⟨-, -, -, -, -, h1, -⟩ := v1Boot_shape
  refine ⟨fun k' hk => ?_, rfl, h1, by decide, by rw [h1]; decide, by rw [h1]; decide,
    by rw [h1]; decide, (card_sliceExps _ _).symm, by rw [h1]; decide, by decide, by decide,
    by rw [h1]; decide, by rw [h1]; decide, by rw [h1]; decide, by decide⟩
  obtain ⟨k, rfl⟩ : ∃ k, k' = k + 1 := ⟨k' - 1, by omega⟩
  simp only [Nat.add_sub_cancel, Nat.choose_self, mul_one, Nat.choose_two_right,
    show k + 2 - 2 = k by omega, show k + 2 = k + 1 + 1 by omega]
  rw [Nat.mul_comm (k + 1 + 1)]

/-! ## Item 2 (f): the bit sizes of the two MSIS bounds -/

/-- Table 5's setting for ERR-PGL-009: `T = 480`, `B = 1` and `γ' = 64(2kT + 1)B`. The new bound
`2(k + 1)(2T)^k γ'` (`FoldCommitmentExtraction`) lies between `2^27` and `2^28`, `2^39` and `2^40`,
`2^50` and `2^51` for `k = 1, 2, 3`. D.4's `2ϱB_ext = 2(2T)^k · (2T)^k (k² + k + 1) γ'`
(`RelaxedOpeningCollision`) lies between `2^38` and `2^39`, `2^60` and `2^61`, `2^81` and
`2^82`. The gain is more than `10`, `21` and `31` bits and less than `11`, `22` and `32`: the
ratio is `(2T)^k (k² + k + 1)/(k + 1)`, that is `1440`, `2150400` and `2875392000`. -/
def MSISBitSizes : Prop :=
  let T := 480
  let B := 1
  let γ' : ℕ → ℕ := fun k => 64 * (2 * k * T + 1) * B
  let new : ℕ → ℕ := fun k => 2 * (k + 1) * (2 * T) ^ k * γ' k
  let old : ℕ → ℕ := fun k => 2 * (2 * T) ^ k * ((2 * T) ^ k * (k ^ 2 + k + 1) * γ' k)
  (2 ^ 27 < new 1 ∧ new 1 < 2 ^ 28) ∧ (2 ^ 39 < new 2 ∧ new 2 < 2 ^ 40) ∧
    (2 ^ 50 < new 3 ∧ new 3 < 2 ^ 51) ∧
    (2 ^ 38 < old 1 ∧ old 1 < 2 ^ 39) ∧ (2 ^ 60 < old 2 ∧ old 2 < 2 ^ 61) ∧
    (2 ^ 81 < old 3 ∧ old 3 < 2 ^ 82) ∧
    (2 ^ 10 * new 1 < old 1 ∧ old 1 < 2 ^ 11 * new 1) ∧
    (2 ^ 21 * new 2 < old 2 ∧ old 2 < 2 ^ 22 * new 2) ∧
    (2 ^ 31 * new 3 < old 3 ∧ old 3 < 2 ^ 32 * new 3) ∧
    old 1 = 1440 * new 1 ∧ old 2 = 2150400 * new 2 ∧ old 3 = 2875392000 * new 3

theorem msisBitSizes : MSISBitSizes := by
  unfold MSISBitSizes
  norm_num

/-! ## Item 2 (g): PGL-Boot does not limit the gain -/

/-- `BootExtraction`'s MSIS bound with `k'` digits is `2k'(2T)^{k'−1}γ`, the fold's shape
`2(k + 1)(2T)^k γ` at `k = k' − 1`. With the same `γ`:
1. at `k' = 2` it equals the new fold bound at `k = 1`;
2. it is below the new fold bound for every `k ≥ 2`, `T ≥ 1`, `γ ≥ 1`;
3. at `T = 480` it is more than `10` and less than `11` bits below D.5's
   `2ϱB_ext = 2(2T)^{k'−1} · (2T)^{k'−1}((k' − 1)² + k')γ = 6(2T)²γ` (lines 1395–1399), by the
   factor `3T = 1440`;
4. at the deferred boot's profile (`T = 128`, `b = 304`) the boot's bound `79739904` at its
   output bound is below the fold's `94419968` at the largest accumulator bound. -/
def BootDoesNotLimit : Prop :=
  (∀ T γ : ℕ, 2 * 2 * (2 * T) ^ (2 - 1) * γ = 2 * (1 + 1) * (2 * T) ^ 1 * γ) ∧
    (∀ k T γ : ℕ, 2 ≤ k → 1 ≤ T → 1 ≤ γ →
      2 * 2 * (2 * T) ^ (2 - 1) * γ < 2 * (k + 1) * (2 * T) ^ k * γ) ∧
    (∀ γ : ℕ, 1 ≤ γ →
      let T := 480
      let d5 := 2 * (2 * T) ^ (2 - 1) * ((2 * T) ^ (2 - 1) * ((2 - 1) ^ 2 + 2) * γ)
      d5 = 6 * (2 * T) ^ 2 * γ ∧ 2 ^ 10 * (2 * 2 * (2 * T) ^ (2 - 1) * γ) < d5 ∧
        d5 < 2 ^ 11 * (2 * 2 * (2 * T) ^ (2 - 1) * γ) ∧
        d5 = 1440 * (2 * 2 * (2 * T) ^ (2 - 1) * γ)) ∧
    v1Boot.bootMSIS = 2 * v1Boot.k' * (2 * v1Boot.T) ^ (v1Boot.k' - 1) * v1Boot.bootOut ∧
    v1Boot.foldMSIS = 2 * (v1Boot.k + 1) * (2 * v1Boot.T) ^ v1Boot.k * v1Boot.foldOut ∧
    v1Boot.bootMSIS = 79739904 ∧ v1Boot.foldMSIS = 94419968 ∧ v1Boot.bootMSIS < v1Boot.foldMSIS

theorem bootDoesNotLimit : BootDoesNotLimit := by
  refine ⟨fun T γ => by norm_num, fun k T γ hk hT hγ => ?_, fun γ hγ => ?_, rfl, rfl, by decide,
    by decide, by decide⟩
  · have h2T : 2 ≤ 2 * T := by omega
    have hpow : 2 * T * 2 ≤ (2 * T) ^ k :=
      calc 2 * T * 2 ≤ 2 * T * 2 * T := Nat.le_mul_of_pos_right _ (by omega)
        _ = (2 * T) ^ 2 := by ring
        _ ≤ (2 * T) ^ k := Nat.pow_le_pow_right (by omega) hk
    have h3 : 2 * 2 * (2 * T) * γ < 2 * (k + 1) * (2 * T) ^ k * γ := by
      have h : 2 * 2 * (2 * T) < 2 * (k + 1) * (2 * T) ^ k := by nlinarith
      exact Nat.mul_lt_mul_of_pos_right h (by omega)
    simpa using h3
  · intro T d5
    refine ⟨by simp only [d5, T]; ring, ?_, ?_, by simp only [d5, T]; ring⟩ <;>
      · simp only [d5, T]
        norm_num
        omega

/-! ## Item 2 (h): the limits, next to `FoldCommitmentExtraction`

`FoldCommitmentExtraction` (`tests/Paper/Extraction.lean`) is the commitment half of D.4 for Figure 2
with `y_0 ← 1`, with D.4's extractor written out: gaps `z_i = y_i − y'_i`, openings
`w̄_{j+1} = ∑_{i ≥ j} z_i⁻¹ (w*(y) − w*(y[i ↦ y'_i]))` and
`w̄_0 = w*(y) − ∑_{j ≥ 1} L_j(1, y) w̄_j`, slacks `s_{j+1} = ∏_{i ≥ j} z_i` and
`s_0 = ∏_i z_i`, and the collision `v = s_0 (w*(δ, α, y'') − ∑_j L_j(1, y'') w̄_j)`. -/

/-- (h1) The binding break of `FoldCommitmentExtraction` as a combination of accepted outputs.
In its notation, with every gap a unit, the collision at a transcript `(δ, α, y'')` is
`s_0 (w*(δ, α, y'') − w*(δ_0, α_0, y)) + ∑_i (y_i − y''_i)(∏_{l ≠ i} z_l) Δw_i` with
`Δw_i = w*(δ_0, α_0, y) − w*(δ_0, α_0, y[i ↦ y'_i])`, a difference of two accepted outputs.
No inverse appears, so its bound `(2T)^k (2γ') + k · 2T (2T)^{k−1} (2γ') = 2(k + 1)(2T)^k γ'`
uses only `‖z_l‖_op ≤ 2T`, `‖y_i − y''_i‖_op ≤ 2T` and the outputs' bound `γ'`. -/
def FoldCollisionInverseFree : Prop :=
  ∀ (R : Type u) [CommRing R] (m k : ℕ),
    let L : ℕ → MvPolynomial (Fin (k + 1)) R :=
      fun j => if j = 0 then Yv R (k + 1) 0 else Yv R (k + 1) j - Yv R (k + 1) (j - 1)
    ∀ (w : R → R → (Fin k → R) → Fin m → R) (δ₀ α₀ : R) (y y' : Fin k → R),
      (∀ i, IsUnit (y i - y' i)) →
      let z : Fin k → R := fun i => y i - y' i
      let Δ : Fin k → Fin m → R := fun i =>
        Ring.inverse (z i) • (w δ₀ α₀ y - w δ₀ α₀ (Function.update y i (y' i)))
      let wbar : Fin (k + 1) → Fin m → R :=
        Fin.cons (w δ₀ α₀ y - ∑ j : Fin k, eval (Fin.cons 1 y) (L ((j : ℕ) + 1)) •
            ∑ i ∈ univ.filter (j ≤ ·), Δ i)
          fun j => ∑ i ∈ univ.filter (j ≤ ·), Δ i
      let s0 : R := ∏ i, z i
      ∀ (δ α : R) (y'' : Fin k → R),
        s0 • (w δ α y'' - ∑ j : Fin (k + 1), eval (Fin.cons 1 y'') (L j) • wbar j) =
          s0 • (w δ α y'' - w δ₀ α₀ y) +
            ∑ i, (y i - y'' i) • ((∏ l ∈ univ.erase i, z l) •
              (w δ₀ α₀ y - w δ₀ α₀ (Function.update y i (y' i))))

theorem foldCollisionInverseFree : FoldCollisionInverseFree.{u} := by
  intro R _ m k L w δ₀ α₀ y y' hz z Δ wbar s0 δ α y''
  have hwbar : wbar = bootExtract (w δ₀ α₀) y y' :=
    cons_sum_filter_eq_bootExtract (w δ₀ α₀) y y' _ fun j => eval_cons_L y j.succ
  have hcomb : ∑ j : Fin (k + 1), eval (Fin.cons 1 y'') (L j) • wbar j =
      fig2Comb (fig2Point y'') wbar := by
    rw [fig2Comb_eq_sum]
    exact sum_congr rfl fun j _ => by
      rw [show eval (Fin.cons 1 y'') (L j) = _ from eval_cons_L y'' j]
  rw [hcomb, hwbar, fig2Comb_bootExtract]
  exact rewindCollision_eq_sum hz y'' (w δ α y'')

/-- (h1) The shape of `FoldCommitmentExtraction`: every norm bound it states is on a vector
multiplied by a product of gaps, `s_{j+1} w̄_{j+1}`, `s_0 w̄_0` or `v = s_0 (…)`, and it bounds no
`‖w̄_j‖`. The bound on `v` needs no norm of an inverse (`FoldCollisionInverseFree`). -/
def FoldExtractionShape : Prop :=
  Extraction.FoldCommitmentExtraction.{u} ∧ FoldCollisionInverseFree.{u}

theorem foldExtractionShape : FoldExtractionShape.{u} :=
  ⟨Extraction.foldCommitmentExtraction, foldCollisionInverseFree⟩

/-- `C = {0, 2}` in `ZMod 11` with `T = 2`, for the norm model `toyNorm` of
`tests/Paper/Counterexamples.lean`. Its gaps `±2` are units with inverses `±6`, of norm 5. -/
def gapC : ChallengeSet Counterexamples.toyNorm where
  C := {0, 2}
  T := 2
  opNorm_le := by decide
  isUnit_sub := fun _ _ _ _ h => (sub_ne_zero.mpr h).isUnit

/-- (h1) Rewinding certifies only relaxed openings. An instance of `FoldCommitmentExtraction` with
`k = 1`, over `ZMod 11` with `toyNorm`, `C = S = {0, 2}`, `T = 2`, `A = I` and both commitments
`t_0 = t_1 = 6`, whose prover answers `w*(δ, α, y) = 6 + (y_1 − 1) · 6` (the honest fold of the
openings `6, 6`):
1. the hypothesis of `FoldCommitmentExtraction` holds with `γ' = 1`: every output opens
   `t_0 + (y_1 − 1) t_1` and has norm at most 1 (it is `0` at `y_1 = 0` and `1` at `y_1 = 2`);
2. `6` is the only opening of each `t_j`, and it has norm `5 > 2γ'`, so no extractor can output
   openings of norm at most `2γ'`;
3. the relaxed openings `(6, z)` with `z = ±2` have `‖z · 6‖ = 1 ≤ 2γ'`, as the theorem says;
4. the openings that `FoldCommitmentExtraction`'s extractor computes at `y = (2)`, `y' = (0)`
   have norm 5.
So no bound on `w̄_j` in terms of `γ'` and `T` follows from accepting outputs alone; tight
openings need the range proof. The instance's challenge set has no gap whose inverse is short.
Section 6.1's has (`c − c' = ±1` for constant challenges), so an extractor that may choose its
challenges, as here where the verifier accepts on the whole grid, could avoid the slack there; a
probabilistic extractor, which cannot choose its gaps, is not modelled. -/
def RewindingSlackNeeded : Prop :=
  let N := Counterexamples.toyNorm
  let A := Counterexamples.toyA
  let L : ℕ → MvPolynomial (Fin 2) (ZMod 11) :=
    fun j => if j = 0 then Yv (ZMod 11) 2 0 else Yv (ZMod 11) 2 j - Yv (ZMod 11) 2 (j - 1)
  let cms : Fin 2 → Fin 1 → ZMod 11 := fun _ => ![6]
  let w : ZMod 11 → ZMod 11 → (Fin 1 → ZMod 11) → Fin 1 → ZMod 11 :=
    fun _ _ y => ![6 + (y 0 - 1) * 6]
  let y : Fin 1 → ZMod 11 := ![2]
  let y' : Fin 1 → ZMod 11 := ![0]
  let Δ : Fin 1 → Fin 1 → ZMod 11 := fun i =>
    Ring.inverse (y i - y' i) • (w 0 0 y - w 0 0 (Function.update y i (y' i)))
  let wbar : Fin 2 → Fin 1 → ZMod 11 :=
    Fin.cons (w 0 0 y - ∑ j : Fin 1, eval (Fin.cons 1 y) (L ((j : ℕ) + 1)) •
        ∑ i ∈ univ.filter (j ≤ ·), Δ i)
      fun j => ∑ i ∈ univ.filter (j ≤ ·), Δ i
  gapC.C = {0, 2} ∧ gapC.T = 2 ∧
    (∀ δ ∈ gapC.C, ∀ α ∈ gapC.C, ∀ y : Fin 1 → ZMod 11, (∀ j, y j ∈ gapC.C) →
      A *ᵥ w δ α y = ∑ j : Fin 2, eval (Fin.cons 1 y) (L j) • cms j ∧
        ∀ i, N.norm (w δ α y i) ≤ 1) ∧
    (∀ (j : Fin 2) (v : Fin 1 → ZMod 11), A *ᵥ v = cms j → v = ![6]) ∧ N.norm 6 = 5 ∧
    (∀ c ∈ gapC.C, ∀ c' ∈ gapC.C, c ≠ c' → N.norm ((c - c') * 6) ≤ 2 * 1) ∧
    ∀ (j : Fin 2) (i : Fin 1), N.norm (wbar j i) = 5

theorem rewindingSlackNeeded : RewindingSlackNeeded := by
  unfold RewindingSlackNeeded
  intro N A L cms w y y' Δ wbar
  have hout : ∀ δ ∈ gapC.C, ∀ α ∈ gapC.C, ∀ y : Fin 1 → ZMod 11, (∀ j, y j ∈ gapC.C) →
      A *ᵥ w δ α y = ∑ j : Fin 2, eval (Fin.cons 1 y) (L j) • cms j ∧
        ∀ i, N.norm (w δ α y i) ≤ 1 := fun δ _ α _ y hy => by
    refine ⟨?_, fun i => ?_⟩
    · funext c
      fin_cases c
      simp [A, Counterexamples.toyA, w, cms, L, Yv, Fin.sum_univ_two]
    · fin_cases i
      have h : ∀ c ∈ gapC.C, Counterexamples.cnorm (6 + (c - 1) * 6) ≤ 1 := by decide
      exact h _ (hy 0)
  have huniq : ∀ (j : Fin 2) (v : Fin 1 → ZMod 11), A *ᵥ v = cms j → v = ![6] := fun j v hv => by
    simpa [A, Counterexamples.toyA, cms] using hv
  have hext := Extraction.foldCommitmentExtraction (ZMod 11) N gapC gapC.C 1 1 1 1 A
    (subset_refl _) cms w hout 0 (by decide) 0 (by decide) y y' (fun i => by fin_cases i; decide)
    (fun i => by fin_cases i; decide) (fun i => by fin_cases i; decide)
  have hnorm : N.norm 6 = 5 := by decide
  refine ⟨rfl, rfl, hout, huniq, hnorm, by decide, fun j i => ?_⟩
  rw [huniq j (wbar j) (hext.2.2.1 j)]
  fin_cases i
  exact hnorm

/-- (h2) The factor that remains is the slack's operator norm, `‖s_0‖_op ≤ (2T)^k`
(`opNorm_prod_le_pow`), and the new bound is exactly `k + 1` terms of `(2T)^k (2γ')`: the term
`s_0 (w'' − w(y))`, and for each `i` the term `(y_i − y''_i)(∏_{l ≠ i} z_l)(w(y) − w(y[i ↦ y'_i]))`
with `‖y_i − y''_i‖_op ≤ 2T` in place of `‖z_i‖_op`. -/
def SlackFactorRemains : Prop :=
  (∀ (R : Type u) [CommRing R] (N : NormModel R) (Ch : ChallengeSet N) (k : ℕ)
      (y y' : Fin k → R), (∀ j, y j ∈ Ch.C) → (∀ j, y' j ∈ Ch.C) →
      N.opNorm (∏ j, (y j - y' j)) ≤ (2 * Ch.T) ^ k) ∧
    ∀ k T γ : ℕ, 1 ≤ k →
      2 * (k + 1) * (2 * T) ^ k * γ =
        (2 * T) ^ k * (2 * γ) + k * (2 * T * ((2 * T) ^ (k - 1) * (2 * γ)))

theorem slackFactorRemains : SlackFactorRemains.{u} := by
  refine ⟨fun R _ N Ch k y y' hy hy' => ?_, fun k T γ hk => ?_⟩
  · have h := opNorm_prod_le_pow (N := N) (s := univ) (z := fun j => y j - y' j) (T := 2 * Ch.T)
      fun j _ => Ch.opNorm_sub_le (hy j) (hy' j)
    rwa [card_univ, Fintype.card_fin] at h
  · obtain ⟨k, rfl⟩ : ∃ k', k = k' + 1 := ⟨k - 1, by omega⟩
    simp only [Nat.add_sub_cancel, pow_succ]
    ring

/-- (h3) For Figure 2 with `y_0 ← 1` the constraint half of the extraction fails whatever the MSIS
bound: Theorem 2's knowledge soundness is false for every `B_ext` and `ϱ`, hence for every bound
`2ϱB_ext` (`theorem2Soundness_false`), because quotients of degree at most `d − 2` absorb
`f(w*(1, y)) − F(α)` for every input (`Fig2CheatIdentity`). DR-001's fold has the whole
statement, constraint half included, with the same bound shape `2(k + 1)(2T)^k γ`
(`HFoldExtraction`). -/
def ConstraintHalfNeedsRepair : Prop :=
  ¬ Counterexamples.Theorem2Soundness ∧ Fig2CheatIdentity.{u, u} ∧ Extraction.HFoldExtraction.{u}

theorem constraintHalfNeedsRepair : ConstraintHalfNeedsRepair.{u} :=
  ⟨Counterexamples.theorem2Soundness_false, fig2CheatIdentity, Extraction.hfoldExtraction⟩

/-! ## Axiom audit: targets and every exported library theorem -/

#audit_axioms ProtogaLattice.Tests.AuthorPoints.sliceBasis
#audit_axioms ProtogaLattice.Tests.AuthorPoints.basisSeesQuotients
#audit_axioms ProtogaLattice.Tests.AuthorPoints.basisMinimal
#audit_axioms ProtogaLattice.Tests.AuthorPoints.bootMessageMinimal
#audit_axioms ProtogaLattice.Tests.AuthorPoints.bootSlicePoint_eq
#audit_axioms ProtogaLattice.Tests.AuthorPoints.eval_cons_L
#audit_axioms ProtogaLattice.Tests.AuthorPoints.bootBasisTransfer
#audit_axioms ProtogaLattice.Tests.AuthorPoints.hbootBasisComplete
#audit_axioms ProtogaLattice.Tests.AuthorPoints.hbootBasisSound
#audit_axioms ProtogaLattice.Tests.AuthorPoints.hbootBasisExtraction
#audit_axioms ProtogaLattice.Tests.AuthorPoints.quotientCounts
#audit_axioms ProtogaLattice.Tests.AuthorPoints.v1BootBasis
#audit_axioms ProtogaLattice.Tests.AuthorPoints.msisBitSizes
#audit_axioms ProtogaLattice.Tests.AuthorPoints.bootDoesNotLimit
#audit_axioms ProtogaLattice.Tests.AuthorPoints.foldCollisionInverseFree
#audit_axioms ProtogaLattice.Tests.AuthorPoints.foldExtractionShape
#audit_axioms ProtogaLattice.Tests.AuthorPoints.rewindingSlackNeeded
#audit_axioms ProtogaLattice.Tests.AuthorPoints.slackFactorRemains
#audit_axioms ProtogaLattice.Tests.AuthorPoints.constraintHalfNeedsRepair

-- Foundations.Polynomials.SliceBasis
#audit_axioms ProtogaLattice.Algebra.mem_sliceExps
#audit_axioms ProtogaLattice.Algebra.ne_zero_of_mem_sliceExps
#audit_axioms ProtogaLattice.Algebra.one_le_sum_of_ne_zero
#audit_axioms ProtogaLattice.Algebra.sum_Icc_choose
#audit_axioms ProtogaLattice.Algebra.card_sliceExps
#audit_axioms ProtogaLattice.Algebra.coeff_sliceEnc
#audit_axioms ProtogaLattice.Algebra.sliceDec_sliceEnc
#audit_axioms ProtogaLattice.Algebra.sliceEnc_injective
#audit_axioms ProtogaLattice.Algebra.totalDegree_sliceEnc_le
#audit_axioms ProtogaLattice.Algebra.eval_one_sliceEnc
#audit_axioms ProtogaLattice.Algebra.eval_one_eq_sum_coeff
#audit_axioms ProtogaLattice.Algebra.sliceEnc_sliceDec
#audit_axioms ProtogaLattice.Algebra.range_sliceEnc
#audit_axioms ProtogaLattice.Algebra.range_sliceEnc_eq
#audit_axioms ProtogaLattice.Algebra.card_sliceExps_le

-- Proofs.Folding.Boot.Basis
#audit_axioms ProtogaLattice.Protocols.fig2Point_bootSlicePoint
#audit_axioms ProtogaLattice.Protocols.eval_fig2Point
#audit_axioms ProtogaLattice.Protocols.sliceOne_quotPart_toQuot
#audit_axioms ProtogaLattice.Protocols.totalDegree_toQuot_le
#audit_axioms ProtogaLattice.Protocols.bootChecks_toQuot_iff
#audit_axioms ProtogaLattice.Protocols.bootVerifier_toQuot
#audit_axioms ProtogaLattice.Protocols.hbootVerifier_toQuot
#audit_axioms ProtogaLattice.Protocols.sliceEnc_toBasis
#audit_axioms ProtogaLattice.Protocols.bootBasisChecks_toBasis_iff_of_le
#audit_axioms ProtogaLattice.Protocols.bootBasisChecks_toBasis_iff
#audit_axioms ProtogaLattice.Protocols.bootBasisVerifier_toBasis_of_le
#audit_axioms ProtogaLattice.Protocols.bootBasisVerifier_toBasis
#audit_axioms ProtogaLattice.Protocols.hbootBasisVerifier_toBasis
#audit_axioms ProtogaLattice.Protocols.bootBasisHonest_eq_toBasis
#audit_axioms ProtogaLattice.Protocols.totalDegree_bootDefect_le_of_eval_zero
#audit_axioms ProtogaLattice.Protocols.totalDegree_sliceOne_bootHonest_le
#audit_axioms ProtogaLattice.Protocols.bootBasis_complete
#audit_axioms ProtogaLattice.Protocols.bootBasis_sound
#audit_axioms ProtogaLattice.Protocols.hbootBasis_complete
#audit_axioms ProtogaLattice.Protocols.hbootBasis_sound
#audit_axioms ProtogaLattice.Protocols.sum_ite_le_lagrange
#audit_axioms ProtogaLattice.Protocols.bootH_cumulative
#audit_axioms ProtogaLattice.Protocols.exists_sliceOne_bootDefect_eq
#audit_axioms ProtogaLattice.Protocols.card_sliceExps_le_of_bootDefect
#audit_axioms ProtogaLattice.Protocols.bootAccepts_toQuot_iff
#audit_axioms ProtogaLattice.Protocols.hbootBasisAccepts_iff
#audit_axioms ProtogaLattice.Protocols.bootBasis_extract
#audit_axioms ProtogaLattice.Protocols.hbootBasis_extract

-- Proofs.Folding.PGLFold.RewindShape
#audit_axioms ProtogaLattice.Protocols.rewindSlack_smul_rewindOpening
#audit_axioms ProtogaLattice.Protocols.rewindCollision_eq_sum

end ProtogaLattice.Tests.AuthorPoints
