import ProtogaLattice.Proofs.Folding.Range.Nega
import tests.Meta.AxiomAudit

/-!
# Appendix C: the sumcheck, Π_NC and the Neo embedding

Each `def … : Prop` states a claim about the sumcheck, Appendix C's range proof Π_NC, or DR-003's
Neo embedding, using Mathlib notions only, so the claim can be read without trusting the
library's definitions. Each `theorem` proves its target from the library. Paper line numbers refer
to `docs/ProtogaLattice-Lattice-based-Algebraic-Folding_2026-1317.md`; DR-003 is
`paper/decisions/DR-003-range-proof-embedding.md`.

Shared notation. A bit string `x : Fin ℓ → Bool` names the point `(if x j then 1 else 0)_j` of
`{0,1}^ℓ`. For such `x` and a point `r`, `eq(r, x) = ∏_j (r_j if x_j = 1, else 1 − r_j)`, and
`eq(r, α) = ∏_j (α_j r_j + (1 − α_j)(1 − r_j))` for a general `α`. A sumcheck prover is a function
`P : (i : Fin ℓ) → (Fin i → R) → Polynomial R`, so round `i`'s message depends only on the
challenges `r_0, …, r_{i−1}`, which the verifier passes as `Fin.take i _ r`. The verifier's
running claims are `c = Fin.cons claim (fun i => g_i(r_i))`. It checks `deg g_i ≤ D` and
`g_i(0) + g_i(1) = c_i`, and its output claim is `Q(r) = c_ℓ`. Soundness is deterministic. Its
hypothesis is that the verifier accepts every challenge path drawn from a finite sampling set `S`.
-/

namespace ProtogaLattice.Tests.RangeProof

open MvPolynomial Finset ProtogaLattice.Math ProtogaLattice.RoK ProtogaLattice.Protocols

universe u

/-! ## The sumcheck over a commutative ring -/

/-- Sumcheck completeness (Appendix C.2, step 2). Let `Q` have degree at most `D` in each
variable. The honest round-`i` message is
`g_i(X) = ∑_x Q(r_0, …, r_{i−1}, X, x_{i+1}, …, x_{ℓ−1})`, over the bit strings `x` with
`x_0 = … = x_i = 0`, and it uses `r_j` only for `j < i`. On every challenge path `r`, with the
true claim `∑_{x ∈ {0,1}^ℓ} Q(x)`, it passes every round check, and the output claim
`Q(r) = c_ℓ` holds. -/
def SumcheckComplete : Prop :=
  ∀ (R : Type u) [CommRing R] (ℓ D : ℕ) (Q : MvPolynomial (Fin ℓ) R),
    (∀ i, Q.degreeOf i ≤ D) → ∀ r : Fin ℓ → R,
      let g : Fin ℓ → Polynomial R := fun i =>
        ∑ x ∈ univ.filter (fun x : Fin ℓ → Bool => ∀ j, j ≤ i → x j = false),
          aeval (fun j => if j < i then Polynomial.C (r j) else if j = i then Polynomial.X
            else Polynomial.C (if x j then 1 else 0)) Q
      let c : Fin (ℓ + 1) → R :=
        Fin.cons (∑ x : Fin ℓ → Bool, eval (fun j => if x j then 1 else 0) Q)
          fun i => (g i).eval (r i)
      (∀ i, (g i).natDegree ≤ D ∧ (g i).eval 0 + (g i).eval 1 = c i.castSucc) ∧
        c (Fin.last ℓ) = eval r Q

theorem sumcheckComplete : SumcheckComplete.{u} := by
  intro R _ ℓ D Q hQ r g c
  have hg : (honest Q).msgs r = g := funext fun i => honest_msgs_eq Q r i
  have h := sumcheck_complete hQ r
  rw [hg] at h
  exact h

/-- Sumcheck soundness without probability, over any commutative ring. Let `S` be a finite
sampling set (differences of distinct elements are non-zero-divisors) with `D < |S|`, and let `Q`
have degree at most `D` in each variable. If a prover `P` passes every round check for the claim
`c` and the output claim `Q(r) = c_ℓ` holds on every challenge path `r ∈ S^ℓ`, then
`c = ∑_{x ∈ {0,1}^ℓ} Q(x)`. -/
def SumcheckSound : Prop :=
  ∀ (R : Type u) [CommRing R] (S : Finset R) (ℓ D : ℕ) (Q : MvPolynomial (Fin ℓ) R) (c : R)
    (P : (i : Fin ℓ) → (Fin i → R) → Polynomial R),
    (∀ a ∈ S, ∀ a' ∈ S, a ≠ a' → a - a' ∈ nonZeroDivisors R) → D < S.card →
    (∀ i, Q.degreeOf i ≤ D) →
    (∀ r : Fin ℓ → R, (∀ i, r i ∈ S) →
      let g : Fin ℓ → Polynomial R := fun i => P i (Fin.take i i.isLt.le r)
      let v : Fin (ℓ + 1) → R := Fin.cons c fun i => (g i).eval (r i)
      (∀ i, (g i).natDegree ≤ D ∧ (g i).eval 0 + (g i).eval 1 = v i.castSucc) ∧
        v (Fin.last ℓ) = eval r Q) →
    c = ∑ x : Fin ℓ → Bool, eval (fun j => if x j then 1 else 0) Q

theorem sumcheckSound : SumcheckSound.{u} := by
  intro R _ S ℓ D Q c P hS hcard hQ h
  exact sumcheck_sound hS hcard hQ P h

/-! ## Π_NC (Appendix C) -/

/-- Equation (5) (line 1000): for a prime `q`, `x ∈ ZMod q` has centred representative of absolute
value below `b` iff `∏_{a=−b+1}^{b−1} (x − a) = 0`. The paper assumes `q > 2b − 1`; the claim
holds without it. -/
def NormIdentity : Prop :=
  ∀ (q : ℕ) [Fact q.Prime] (b : ℕ) (x : ZMod q),
    x.valMinAbs.natAbs < b ↔ ∏ a ∈ Ioo (-(b : ℤ)) b, (x - a) = 0

theorem normIdentity : NormIdentity := fun _ _ b x => natAbs_valMinAbs_lt_iff b x

/-- The zero-check (C.2, "a standard zero-check"). Over a field, for a finite `S` with `1 < |S|`,
a function on `{0,1}^ℓ` vanishes iff `∑_x eq(α, x) f(x) = 0` at every `α ∈ S^ℓ`. -/
def ZeroCheck : Prop :=
  ∀ (E : Type u) [Field E] (S : Finset E) (ℓ : ℕ), 1 < S.card → ∀ f : (Fin ℓ → Bool) → E,
    (∀ x, f x = 0) ↔ ∀ α : Fin ℓ → E, (∀ j, α j ∈ S) →
      ∑ x : Fin ℓ → Bool, (∏ j, if x j then α j else 1 - α j) * f x = 0

theorem zeroCheck : ZeroCheck.{u} := by
  intro E _ S ℓ hS f
  refine ⟨fun h α _ => by simp [h], fun h x => eq_zero_of_zeroCheck hS (fun α hα => ?_) x⟩
  rw [← h α hα]
  exact sum_congr rfl fun y _ => by rw [eqVal_comm, eqVal_cube]

/-- The `γ`-batching (C.2, "batched with powers of a single challenge"). Over a field, for a
finite `S` with `k ≤ |S|`, `c_0, …, c_{k−1}` all vanish iff `∑_i γ^i c_i = 0` at every `γ ∈ S`. -/
def GammaBatching : Prop :=
  ∀ (E : Type u) [Field E] (S : Finset E) (k : ℕ), k ≤ S.card → ∀ c : Fin k → E,
    (∀ i, c i = 0) ↔ ∀ γ ∈ S, ∑ i : Fin k, γ ^ (i : ℕ) * c i = 0

theorem gammaBatching : GammaBatching.{u} := by
  intro E _ S k hk c
  exact ⟨fun h γ _ => by simp [h], fun h i => eq_zero_of_batch hk h i⟩

/-- Π_NC completeness (C.2). Base field `K`, extension `E`, witnesses `w_0, …, w_{k−1}` on
`{0,1}^ℓ` with every coordinate in `{−b+1, …, b−1}`. For every `α, γ, r'`, take
`w̃_i(X) = ∑_x eq(X, x) w_i(x)`, `NC(X) = ∑_i γ^i ∏_{a=−b+1}^{b−1} (w̃_i(X) − a)` (equation (6)),
`Q = eq(X, α) · NC(X)`, the honest sumcheck messages for `Q`, and `y'_i = w̃_i(r')`. Then every
round check passes for the claim `0` with degree bound `2b`, and step 4's check
`c_ℓ = eq(r', α) · ∑_i γ^i ∏_a (y'_i − a)` holds. The output claims `y'_i = w̃_i(r')` hold by
construction; the commitments pass through unchanged and are omitted. -/
def NCComplete : Prop :=
  ∀ (K E : Type u) [Field K] [Field E] [Algebra K E] (ℓ k b : ℕ)
    (w : Fin k → (Fin ℓ → Bool) → K),
    (∀ i x, ∃ a ∈ Ioo (-(b : ℤ)) b, w i x = a) →
    ∀ (α : Fin ℓ → E) (γ : E) (r : Fin ℓ → E),
      let mle : ((Fin ℓ → Bool) → K) → MvPolynomial (Fin ℓ) E := fun v =>
        ∑ x, C (algebraMap K E (v x)) * ∏ j, (if x j then X j else 1 - X j)
      let Q : MvPolynomial (Fin ℓ) E := (∏ j, (C (α j) * X j + (1 - C (α j)) * (1 - X j))) *
        ∑ i : Fin k, C (γ ^ (i : ℕ)) * ∏ a ∈ Ioo (-(b : ℤ)) b, (mle (w i) - C (a : E))
      let g : Fin ℓ → Polynomial E := fun i =>
        ∑ x ∈ univ.filter (fun x : Fin ℓ → Bool => ∀ j, j ≤ i → x j = false),
          aeval (fun j => if j < i then Polynomial.C (r j) else if j = i then Polynomial.X
            else Polynomial.C (if x j then 1 else 0)) Q
      let y : Fin k → E := fun i => eval r (mle (w i))
      let c : Fin (ℓ + 1) → E := Fin.cons 0 fun i => (g i).eval (r i)
      (∀ i, (g i).natDegree ≤ 2 * b ∧ (g i).eval 0 + (g i).eval 1 = c i.castSucc) ∧
        c (Fin.last ℓ) = (∏ j, (α j * r j + (1 - α j) * (1 - r j))) *
          ∑ i : Fin k, γ ^ (i : ℕ) * ∏ a ∈ Ioo (-(b : ℤ)) b, (y i - a)

theorem ncComplete : NCComplete.{u} := by
  intro K E _ _ _ ℓ k b w hw α γ r mleT Q g y c
  have hmle : ∀ v, (mle v : MvPolynomial (Fin ℓ) E) = mleT v := fun v => by
    simp only [mle, eqPoly_cube, mleT]
  have hQ : ncQ b α γ w = Q := by
    simp only [ncQ, ncPoly, hmle]
    rfl
  obtain ⟨⟨hc, hv⟩, -⟩ := nc_complete (E := E) (com := fun _ => ()) (t := fun _ => ())
    (fun i => ⟨rfl, hw i⟩) α γ r
  have hg : ((ncHonest (E := E) b w).sc α γ).msgs r = g := funext fun i => by
    show (honest (ncQ b α γ w)).msgs r i = _
    rw [hQ, honest_msgs_eq]
    rfl
  have hy : (ncHonest (E := E) b w).y α γ r = y := funext fun i => by
    show eval r (mle (w i)) = _
    rw [hmle]
  rw [hg] at hc hv
  rw [hy] at hv
  exact ⟨hc, hv⟩

/-- Π_NC soundness without probability (C.2). Base field `K`, extension `E`, a finite `S ⊆ E`
with `1 ≤ b`, `2b < |S|` and `k ≤ |S|`, and witnesses `w_0, …, w_{k−1}` on `{0,1}^ℓ`. Take any
prover: sumcheck messages `g(α, γ)` and claims `y'(α, γ, r')`. Suppose that on every path
`α ∈ S^ℓ`, `γ ∈ S`, `r' ∈ S^ℓ` the verifier accepts (the round checks for the claim `0` with degree
bound `2b`, and step 4's check `c_ℓ = eq(r', α) · ∑_i γ^i ∏_a (y'_i − a)`) and the output claims
`y'_i = w̃_i(r')` hold. Then every coordinate of every `w_i` is in `{−b+1, …, b−1}`.

The bound has three parts: `2b < |S|` for the sumcheck, `1 < |S|` for the zero-check in `α` (it
follows from `1 ≤ b`), and `k ≤ |S|` for the batching in `γ`. On grids `ℓ` does not enter; a
probabilistic version would lose `2bℓ/|S|`, `ℓ/|S|` and `(k − 1)/|S|`. -/
def NCSound : Prop :=
  ∀ (K E : Type u) [Field K] [Field E] [Algebra K E] (S : Finset E) (ℓ k b : ℕ),
    1 ≤ b → 2 * b < S.card → k ≤ S.card →
    ∀ (w : Fin k → (Fin ℓ → Bool) → K)
      (g : (Fin ℓ → E) → E → (i : Fin ℓ) → (Fin i → E) → Polynomial E)
      (y : (Fin ℓ → E) → E → (Fin ℓ → E) → Fin k → E),
      (∀ α : Fin ℓ → E, (∀ j, α j ∈ S) → ∀ γ ∈ S, ∀ r : Fin ℓ → E, (∀ j, r j ∈ S) →
        let gs : Fin ℓ → Polynomial E := fun i => g α γ i (Fin.take i i.isLt.le r)
        let c : Fin (ℓ + 1) → E := Fin.cons 0 fun i => (gs i).eval (r i)
        ((∀ i, (gs i).natDegree ≤ 2 * b ∧ (gs i).eval 0 + (gs i).eval 1 = c i.castSucc) ∧
          c (Fin.last ℓ) = (∏ j, (α j * r j + (1 - α j) * (1 - r j))) *
            ∑ i : Fin k, γ ^ (i : ℕ) * ∏ a ∈ Ioo (-(b : ℤ)) b, (y α γ r i - a)) ∧
        ∀ i, y α γ r i =
          ∑ x : Fin ℓ → Bool, algebraMap K E (w i x) * ∏ j, (if x j then r j else 1 - r j)) →
      ∀ i x, ∃ a ∈ Ioo (-(b : ℤ)) b, w i x = a

theorem ncSound : NCSound.{u} := by
  intro K E _ _ _ S ℓ k b hb hcard hk w g y h i x
  refine ((nc_sound (com := fun _ => ()) (t := fun _ => ()) hb hcard hk ⟨g, y⟩
    fun α hα γ hγ r hr => ⟨(h α hα γ hγ r hr).1, fun i => ⟨rfl, ?_⟩⟩) i).2 x
  rw [eval_mle]
  exact (h α hα γ hγ r hr).2 i

/-- Π_NC soundness over `F_q` (C.1's `Ξ_norm`): in the setting of `NCSound` with `K = ZMod q`,
`q` prime, every coordinate of every `w_i` has centred representative of absolute value below
`b`, the paper's `‖w_i‖_∞ < b`. -/
def NCSoundZMod : Prop :=
  ∀ (q : ℕ) [Fact q.Prime] (E : Type u) [Field E] [Algebra (ZMod q) E] (S : Finset E)
    (ℓ k b : ℕ), 1 ≤ b → 2 * b < S.card → k ≤ S.card →
    ∀ (w : Fin k → (Fin ℓ → Bool) → ZMod q)
      (g : (Fin ℓ → E) → E → (i : Fin ℓ) → (Fin i → E) → Polynomial E)
      (y : (Fin ℓ → E) → E → (Fin ℓ → E) → Fin k → E),
      (∀ α : Fin ℓ → E, (∀ j, α j ∈ S) → ∀ γ ∈ S, ∀ r : Fin ℓ → E, (∀ j, r j ∈ S) →
        let gs : Fin ℓ → Polynomial E := fun i => g α γ i (Fin.take i i.isLt.le r)
        let c : Fin (ℓ + 1) → E := Fin.cons 0 fun i => (gs i).eval (r i)
        ((∀ i, (gs i).natDegree ≤ 2 * b ∧ (gs i).eval 0 + (gs i).eval 1 = c i.castSucc) ∧
          c (Fin.last ℓ) = (∏ j, (α j * r j + (1 - α j) * (1 - r j))) *
            ∑ i : Fin k, γ ^ (i : ℕ) * ∏ a ∈ Ioo (-(b : ℤ)) b, (y α γ r i - a)) ∧
        ∀ i, y α γ r i =
          ∑ x : Fin ℓ → Bool, algebraMap (ZMod q) E (w i x) *
            ∏ j, (if x j then r j else 1 - r j)) →
      ∀ i x, (w i x).valMinAbs.natAbs < b

theorem ncSoundZMod : NCSoundZMod.{u} := by
  intro q _ E _ _ S ℓ k b hb hcard hk w g y h i x
  refine nc_sound_zmod (com := fun _ => ()) (t := fun _ => ()) hb hcard hk ⟨g, y⟩
    (fun α hα γ hγ r hr => ⟨(h α hα γ hγ r hr).1, fun i => ⟨rfl, ?_⟩⟩) i x
  rw [eval_mle]
  exact (h α hα γ hγ r hr).2 i

/-! ## DR-003: the Neo embedding

`R_E = E[X]/(X^N + 1)`, v1's ring at `N = 64` (DR-022), with ring elements written as
polynomials of degree below `N`. The constant coefficient of `p` in `R_E` is
`(p %ₘ (X^N + 1)).coeff 0`. For `c : ℕ → E`, `twist N c` is SuperNeo's `Emb(T^{−1} c)` for this
modulus (`docs/SuperNeo.pdf.md`, Lemmas 5–6). Coefficient positions are laid out in `M ≥ N`
slots, the ones from `N` on holding zero (`M = N = 64` at v1). -/

/-- `ĉ = ∑_{i<N} t_i X^i`, with `t_0 = c_0` and `t_i = −c_{N−i}` for `0 < i < N`. -/
noncomputable def twist {E : Type u} [CommRing E] (N : ℕ) (c : ℕ → E) : Polynomial E :=
  ∑ i ∈ range N, Polynomial.C (if i = 0 then c 0 else -c (N - i)) * Polynomial.X ^ i

theorem twist_eq {E : Type u} [Field E] (N : ℕ) (c : ℕ → E) : twist N c = negaTwist N c :=
  rfl

/-- DR-003's key lemma, the constant-term identity (SuperNeo's Lemma 6 for `X^N + 1`): for every
`a` of degree below `N`, `ct(ĉ · a) = ∑_{t<N} c_t a_t`. -/
def ConstantTermIdentity : Prop :=
  ∀ (E : Type u) [Field E] (N : ℕ), 0 < N → ∀ (c : ℕ → E) (a : Polynomial E),
    a.natDegree < N →
      ((twist N c * a) %ₘ (Polynomial.X ^ N + 1)).coeff 0 = ∑ t ∈ range N, c t * a.coeff t

theorem constantTermIdentity : ConstantTermIdentity.{u} := by
  intro E _ N hN c a ha
  have : NeZero N := ⟨by omega⟩
  rw [twist_eq]
  exact ct_negaTwist_mul c ha

/-- DR-003's evaluation form (SuperNeo's Theorem 10 with `B = F`, for `X^N + 1`). Let `w` be a
vector of ring elements over `K` indexed by `{0,1}^{ℓ₁}`, of degree below `N`, and let `idx` be
any bijection from `{0,1}^{ℓ₀}` to `M ≥ N` slots. Π_NC's field witness `cf(w)` sends `(x₀, x₁)`
to coefficient `idx(x₀)` of `w(x₁)`, zero in the slots past `N`. With
`ŷ = ∑_j eq(r₁, j) w_j`, the ring-level evaluation over `E`, and `c_t = eq(r₀, idx⁻¹(t))`, the
constant coefficient of `ĉ · ŷ` is the field evaluation
`∑_{x₀, x₁} eq(r₀, x₀) eq(r₁, x₁) cf(w)(x₀, x₁)`. -/
def NeoEmbeddingEval : Prop :=
  ∀ (K E : Type u) [Field K] [Field E] [Algebra K E] (ℓ₀ ℓ₁ N M : ℕ), 0 < N → N ≤ M →
    ∀ (idx : (Fin ℓ₀ → Bool) ≃ Fin M) (w : (Fin ℓ₁ → Bool) → Polynomial K),
      (∀ j, (w j).natDegree < N) → ∀ (r₀ : Fin ℓ₀ → E) (r₁ : Fin ℓ₁ → E),
        let c : ℕ → E := fun t =>
          if h : t < M then ∏ s, (if idx.symm ⟨t, h⟩ s then r₀ s else 1 - r₀ s) else 0
        let yhat : Polynomial E := ∑ j : Fin ℓ₁ → Bool,
          Polynomial.C (∏ s, (if j s then r₁ s else 1 - r₁ s)) * (w j).map (algebraMap K E)
        ((twist N c * yhat) %ₘ (Polynomial.X ^ N + 1)).coeff 0 =
          ∑ x₀ : Fin ℓ₀ → Bool, ∑ x₁ : Fin ℓ₁ → Bool,
            (∏ s, (if x₀ s then r₀ s else 1 - r₀ s)) * (∏ s, (if x₁ s then r₁ s else 1 - r₁ s)) *
              algebraMap K E ((w x₁).coeff (idx x₀))

theorem neoEmbeddingEval : NeoEmbeddingEval.{u} := by
  intro K E _ _ _ ℓ₀ ℓ₁ N M hN hM idx w hw r₀ r₁ c yhat
  have : NeZero N := ⟨by omega⟩
  have hc : eqLo idx r₀ = c := funext fun t => by
    simp only [eqLo, eqVal_cube, c]
  have hy : ringEval w r₁ = yhat := by
    simp only [ringEval, eqVal_cube, yhat]
  have h := ct_tw_ringEval (negaCtTwist E N) (by omega) hM idx hw r₀ r₁
  rw [eval_mle_cfVec, hc, hy] at h
  simp only [eqVal_cube] at h
  rw [twist_eq]
  exact h

/-- DR-003's range proof, soundness without probability: Π_NC run on coefficient vectors with
ring-valued answers. Ring witnesses `w_i : {0,1}^{ℓ₁} → K[X]` have degree below `N`; Π_NC runs on
`cf(w_i)` over `{0,1}^{ℓ₀+ℓ₁}`. After the sumcheck the prover sends `ŷ_i ∈ E[X]`, and the verifier
derives `y'_i = ct(ĉ · ŷ_i)` with `c_t = eq(r'_lo, idx⁻¹(t))`, where `r'_lo` and `r'_hi` are the
first `ℓ₀` and last `ℓ₁` challenges, then runs step 4 on `y'`. Suppose every path accepts and the
ring claims `ŷ_i = ∑_j eq(r'_hi, j) w_{i,j}` hold, which are linear in the ring witness. Then
every coefficient of every `w_{i,j}` is in `{−b+1, …, b−1}`. -/
def NCRingSound : Prop :=
  ∀ (K E : Type u) [Field K] [Field E] [Algebra K E] (S : Finset E) (ℓ₀ ℓ₁ N M k b : ℕ),
    0 < N → N ≤ M → 1 ≤ b → 2 * b < S.card → k ≤ S.card →
    ∀ (idx : (Fin ℓ₀ → Bool) ≃ Fin M) (w : Fin k → (Fin ℓ₁ → Bool) → Polynomial K),
      (∀ i j, (w i j).natDegree < N) →
    ∀ (g : (Fin (ℓ₀ + ℓ₁) → E) → E → (i : Fin (ℓ₀ + ℓ₁)) → (Fin i → E) → Polynomial E)
      (yhat : (Fin (ℓ₀ + ℓ₁) → E) → E → (Fin (ℓ₀ + ℓ₁) → E) → Fin k → Polynomial E),
      (∀ α : Fin (ℓ₀ + ℓ₁) → E, (∀ j, α j ∈ S) → ∀ γ ∈ S, ∀ r : Fin (ℓ₀ + ℓ₁) → E,
        (∀ j, r j ∈ S) →
        let gs : Fin (ℓ₀ + ℓ₁) → Polynomial E := fun i => g α γ i (Fin.take i i.isLt.le r)
        let c : Fin (ℓ₀ + ℓ₁ + 1) → E := Fin.cons 0 fun i => (gs i).eval (r i)
        let e : ℕ → E := fun t => if h : t < M then
          ∏ s, (if idx.symm ⟨t, h⟩ s then r (Fin.castAdd ℓ₁ s) else 1 - r (Fin.castAdd ℓ₁ s))
          else 0
        let y : Fin k → E := fun i =>
          ((twist N e * yhat α γ r i) %ₘ (Polynomial.X ^ N + 1)).coeff 0
        ((∀ i, (gs i).natDegree ≤ 2 * b ∧ (gs i).eval 0 + (gs i).eval 1 = c i.castSucc) ∧
          c (Fin.last _) = (∏ j, (α j * r j + (1 - α j) * (1 - r j))) *
            ∑ i : Fin k, γ ^ (i : ℕ) * ∏ a ∈ Ioo (-(b : ℤ)) b, (y i - a)) ∧
        ∀ i, yhat α γ r i = ∑ j : Fin ℓ₁ → Bool,
          Polynomial.C (∏ s, (if j s then r (Fin.natAdd ℓ₀ s) else 1 - r (Fin.natAdd ℓ₀ s))) *
            (w i j).map (algebraMap K E)) →
      ∀ i j (t : Fin M), ∃ a ∈ Ioo (-(b : ℤ)) b, (w i j).coeff t = a

theorem ncRingSound : NCRingSound.{u} := by
  intro K E _ _ _ S ℓ₀ ℓ₁ N M k b hN hM hb hcard hk idx w hw g yhat h
  have : NeZero N := ⟨by omega⟩
  refine ncRing_sound (negaCtTwist E N) (by omega) hM idx hb hcard hk hw g yhat
    fun α hα γ hγ r hr => ?_
  have hc : eqLo idx (fun t => r (Fin.castAdd ℓ₁ t)) = fun t => if h : t < M then
      ∏ s, (if idx.symm ⟨t, h⟩ s then r (Fin.castAdd ℓ₁ s) else 1 - r (Fin.castAdd ℓ₁ s))
      else 0 := funext fun t => by
    simp only [eqLo, eqVal_cube]
  obtain ⟨hacc, hy⟩ := h α hα γ hγ r hr
  refine ⟨?_, fun i => ?_⟩
  · rw [hc]
    simp only [twist_eq] at hacc
    exact hacc
  · rw [hy i]
    simp only [ringEval, eqVal_cube]

/-- DR-003, option (ii): a range check on CRT slot values is neither sound nor complete for the
coefficient norm. In `(ZMod 5)[X]/(X^2 + 1)`, `X^2 + 1 = (X − 2)(X − 3)`, so the two slots are
`a ↦ a(2)` and `a ↦ a(3)`. With `b = 2` (range `{−1, 0, 1}`), `3 + 4X` has both slot values in
range but coefficient `3 = −2`, and `1 + X` has both coefficients in range but slot value
`3 = −2`. -/
def SlotRangeNotNorm : Prop :=
  let a : Polynomial (ZMod 5) := Polynomial.C 3 + Polynomial.C 4 * Polynomial.X
  let a' : Polynomial (ZMod 5) := Polynomial.C 1 + Polynomial.C 1 * Polynomial.X
  (Polynomial.X ^ 2 + 1 : Polynomial (ZMod 5)) =
      (Polynomial.X - Polynomial.C 2) * (Polynomial.X - Polynomial.C 3) ∧
    (a.eval 2).valMinAbs.natAbs ≤ 1 ∧ (a.eval 3).valMinAbs.natAbs ≤ 1 ∧
    (a.coeff 0).valMinAbs.natAbs = 2 ∧
    (a'.coeff 0).valMinAbs.natAbs ≤ 1 ∧ (a'.coeff 1).valMinAbs.natAbs ≤ 1 ∧
    (a'.eval 2).valMinAbs.natAbs = 2

theorem slotRangeNotNorm : SlotRangeNotNorm := by
  unfold SlotRangeNotNorm
  intro a a'
  refine ⟨?_, ?_, ?_, ?_, ?_, ?_, ?_⟩
  · have h5 : (Polynomial.C 5 : Polynomial (ZMod 5)) = Polynomial.C 2 + Polynomial.C 3 := by
      rw [← Polynomial.C_add]
      rfl
    have h6 : (Polynomial.C 6 : Polynomial (ZMod 5)) = Polynomial.C 2 * Polynomial.C 3 := by
      rw [← Polynomial.C_mul]
      rfl
    have h5' : (Polynomial.C 5 : Polynomial (ZMod 5)) = 0 := by
      rw [show (5 : ZMod 5) = 0 from rfl, Polynomial.C_0]
    have h6' : (Polynomial.C 6 : Polynomial (ZMod 5)) = 1 := by
      rw [show (6 : ZMod 5) = 1 from rfl, Polynomial.C_1]
    calc (Polynomial.X ^ 2 + 1 : Polynomial (ZMod 5))
        = Polynomial.X ^ 2 - Polynomial.C 5 * Polynomial.X + Polynomial.C 6 := by
          rw [h5', h6']
          ring
      _ = (Polynomial.X - Polynomial.C 2) * (Polynomial.X - Polynomial.C 3) := by
          rw [h5, h6]
          ring
  all_goals simp [a, a', Polynomial.coeff_one, Polynomial.coeff_X_one, Polynomial.coeff_X_zero]
  all_goals decide

/-! ## Axiom audit -/

#audit_axioms ProtogaLattice.Tests.RangeProof.sumcheckComplete
#audit_axioms ProtogaLattice.Tests.RangeProof.sumcheckSound
#audit_axioms ProtogaLattice.Tests.RangeProof.normIdentity
#audit_axioms ProtogaLattice.Tests.RangeProof.zeroCheck
#audit_axioms ProtogaLattice.Tests.RangeProof.gammaBatching
#audit_axioms ProtogaLattice.Tests.RangeProof.ncComplete
#audit_axioms ProtogaLattice.Tests.RangeProof.ncSound
#audit_axioms ProtogaLattice.Tests.RangeProof.ncSoundZMod
#audit_axioms ProtogaLattice.Tests.RangeProof.twist_eq
#audit_axioms ProtogaLattice.Tests.RangeProof.constantTermIdentity
#audit_axioms ProtogaLattice.Tests.RangeProof.neoEmbeddingEval
#audit_axioms ProtogaLattice.Tests.RangeProof.ncRingSound
#audit_axioms ProtogaLattice.Tests.RangeProof.slotRangeNotNorm

-- Foundations.Sumcheck.Protocol
#audit_axioms ProtogaLattice.RoK.SumcheckProver.msgs_zero
#audit_axioms ProtogaLattice.RoK.SumcheckProver.tail_msgs
#audit_axioms ProtogaLattice.RoK.tail_claims
#audit_axioms ProtogaLattice.RoK.roundChecks_succ
#audit_axioms ProtogaLattice.RoK.reducedClaim_zero
#audit_axioms ProtogaLattice.RoK.reducedClaim_succ
#audit_axioms ProtogaLattice.RoK.cube_cons
#audit_axioms ProtogaLattice.RoK.cubeSum_zero
#audit_axioms ProtogaLattice.RoK.eval_fixFirst
#audit_axioms ProtogaLattice.RoK.degreeOf_fixFirst_le
#audit_axioms ProtogaLattice.RoK.eval_firstMsg
#audit_axioms ProtogaLattice.RoK.natDegree_firstMsg_le
#audit_axioms ProtogaLattice.RoK.cubeSum_succ
#audit_axioms ProtogaLattice.RoK.honest_msgs_zero
#audit_axioms ProtogaLattice.RoK.honest_tail
#audit_axioms ProtogaLattice.RoK.aeval_cons
#audit_axioms ProtogaLattice.RoK.aeval_cons_X
#audit_axioms ProtogaLattice.RoK.aeval_cons_C
#audit_axioms ProtogaLattice.RoK.roundPt_cons_zero
#audit_axioms ProtogaLattice.RoK.roundPt_cons_succ
#audit_axioms ProtogaLattice.RoK.sum_filter_cons_false
#audit_axioms ProtogaLattice.RoK.honest_msgs_eq
#audit_axioms ProtogaLattice.RoK.sumcheck_complete
#audit_axioms ProtogaLattice.RoK.sumcheck_sound

-- Proofs.Folding.Range.NC
#audit_axioms ProtogaLattice.Protocols.natAbs_valMinAbs_lt_iff
#audit_axioms ProtogaLattice.Protocols.eval_eqPoly
#audit_axioms ProtogaLattice.Protocols.eqVal_comm
#audit_axioms ProtogaLattice.Protocols.eqVal_cube
#audit_axioms ProtogaLattice.Protocols.eqVal_cube_cube
#audit_axioms ProtogaLattice.Protocols.eqPoly_cube
#audit_axioms ProtogaLattice.Protocols.eval_mle
#audit_axioms ProtogaLattice.Protocols.eval_cube_mle
#audit_axioms ProtogaLattice.Protocols.eval_ncPoly
#audit_axioms ProtogaLattice.Protocols.eval_cube_ncPoly
#audit_axioms ProtogaLattice.Protocols.degreeOf_eqPoly_le
#audit_axioms ProtogaLattice.Protocols.degreeOf_mle_le
#audit_axioms ProtogaLattice.Protocols.degreeOf_ncQ_le
#audit_axioms ProtogaLattice.Protocols.eq_zero_of_zeroCheck
#audit_axioms ProtogaLattice.Protocols.eq_zero_of_batch
#audit_axioms ProtogaLattice.Protocols.nc_complete
#audit_axioms ProtogaLattice.Protocols.nc_sound
#audit_axioms ProtogaLattice.Protocols.nc_sound_zmod

-- Proofs.Folding.Range.Embed
#audit_axioms ProtogaLattice.Protocols.natDegree_ringEval_lt
#audit_axioms ProtogaLattice.Protocols.eval_mle_cfVec
#audit_axioms ProtogaLattice.Protocols.ct_tw_ringEval
#audit_axioms ProtogaLattice.Protocols.ncRing_sound

end ProtogaLattice.Tests.RangeProof
