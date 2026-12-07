import Mathlib.Algebra.Field.ZMod
import ProtogaLattice.Proofs.Folding.Boot.Homog
import ProtogaLattice.Spec.Folding.SlackFold.Basic
import tests.Meta.AxiomAudit
import tests.Meta.Notation

/-!
# DR-001: the slack-variable fold, and PGL-Boot on its accumulator

DR-001 (`paper/decisions/DR-001-homogenized-fold.md`) adds a slack `u` to the accumulator, whose
equation becomes `∑_i pow_i(β) f_i^h(u, x, w) = e`. Item 8 claims that PGL-Boot (Figure 3) needs no
change: with `u` fixed, `f_u = f^h(u, ·)` is a polynomial map of degree at most `d` with no
constant term when `f(0) = 0`, so Boot's argument applies to `f_u`, and the output keeps `u`.

The conventions are those of `tests/Paper/Claims.lean`: Mathlib notions only, apart from `NormModel` and
`ChallengeSet`, with `Yv`, `L_j`, `D_j` and `Q(K, y) = ∑_{r ≤ s} K_rs(y) Z_rs(y)` written out as in
`BootComplete` and `BootSound`. `f^h` is `∑_{l ≤ d} u^{d − l} f_l(ω)` over `Option σ`, whose variable
`none` is `u`, and the point `(u, ω)` is `Option.elim' u ω`. `f_u` substitutes the constant `u` for
`none`. Each `theorem` proves its target from the library theorems of `Proofs.Folding.Boot.Homog`.
-/

namespace ProtogaLattice.Tests.SlackFold
open MvPolynomial Finset ProtogaLattice.Math ProtogaLattice.Algebra ProtogaLattice.Relations
  ProtogaLattice.Protocols ProtogaLattice.Tests.Notation
open scoped Matrix

universe u v

/-! ## DR-001: PGL-Fold with a homogenizing slack

DR-001 (`paper/decisions/DR-001-homogenized-fold.md`) is this project's candidate repair of
ERR-PGL-003. The paper's authors have not agreed to it. It keeps Figure 2's rounds 1 and 2 and the
accumulator coefficient `1`, adds a slack `u` to the accumulator instance, and tests each fresh
witness through the top-degree coefficient of the homogenized constraints. `f^h` is written out
as `∑_{l ≤ d} u^{d − l} f_l(ω)` with `f_l = homogeneousComponent l f`, a polynomial over
`Option σ` whose variable `none` is `u`. The point `(u, ω)` is `Option.elim' u ω`. Round 3's
message is a polynomial `G` in `c_1, …, c_k`, numbered `0, …, k − 1`. The verifier checks that
`deg G ≤ d`, that `G` has no constant term and that `G` has no pure power `c_j^d`. It outputs
`t* = t_0 + ∑_j c_j t_j`, `x* = x_0 + ∑_j c_j x_j`, `u* = u + ∑_j c_j`, `β*_ℓ = β_ℓ + α δ^{2^ℓ}`
and `e* = e + ∑_{i=1}^t F_i α^i + G(c)`. -/

/-- DR-001 item 1. For `f` of total degree at most `d`, over any commutative ring:
1. `f^h` is homogeneous of degree `d`;
2. `f^h(1, ω) = f(ω)`;
3. if `f(0) = 0`, then `f^h(u, 0) = 0` for every `u`;
4. for `u_0` and `ω_0, …, ω_k`, the polynomial `P(c) = f^h(u_0 + ∑_j c_j, ω_0 + ∑_j c_j ω_j)` in
   `c_1, …, c_k` has total degree at most `d` and constant coefficient `f^h(u_0, ω_0)`, and its
   coefficient at the pure power `c_j^d` is `f(ω_j)`. This is how round 3 tests each fresh
   witness. -/
def Homogenization : Prop :=
  ∀ (R : Type u) [CommRing R] (σ : Type v) (d : ℕ) (f : MvPolynomial σ R), f.totalDegree ≤ d →
    let fh : MvPolynomial (Option σ) R :=
      ∑ l ∈ range (d + 1), X none ^ (d - l) * rename some (homogeneousComponent l f)
    fh.IsHomogeneous d ∧ (∀ ω : σ → R, eval (Option.elim' 1 ω) fh = eval ω f) ∧
      (eval 0 f = 0 → ∀ u : R, eval (Option.elim' u 0) fh = 0) ∧
      ∀ (k : ℕ) (u₀ : R) (ω : Fin (k + 1) → σ → R),
        let P : MvPolynomial (Fin k) R :=
          aeval (Option.elim' (C u₀ + ∑ j : Fin k, X j) fun v =>
            C (ω 0 v) + ∑ j : Fin k, X j * C (ω j.succ v)) fh
        P.totalDegree ≤ d ∧ P.coeff 0 = eval (Option.elim' u₀ (ω 0)) fh ∧
          ∀ j, P.coeff (Finsupp.single j d) = eval (ω j.succ) f

/-- The substitution `u ↦ u_0 + ∑_j c_j`, `v ↦ ω_0 v + ∑_j c_j ω_j v` is `affSubst` at
`a = (u_0, ω_0)` and `b_j = (1, ω_j)`. -/
theorem aeval_elim_eq_affSubst {R : Type u} [CommRing R] {σ : Type v} {k : ℕ} (u₀ : R)
    (ω : Fin (k + 1) → σ → R) :
    aeval (R := R) (Option.elim' (C u₀ + ∑ j : Fin k, X j) fun v =>
        C (ω 0 v) + ∑ j : Fin k, X j * C (ω j.succ v)) =
      affSubst (Option.elim' u₀ (ω 0)) fun j => Option.elim' 1 (ω j.succ) := by
  rw [affSubst]
  congr 1
  funext o
  cases o <;> simp

theorem homogenization : Homogenization.{u, v} := by
  intro R _ σ d f hf fh
  refine ⟨isHomogeneous_homogenize d f, eval_homogenize_one hf,
    fun h0 u => eval_homogenize_zero h0 d u, fun k u₀ ω => ?_⟩
  intro P
  have hP : P = affSubst (Option.elim' u₀ (ω 0)) (fun j => Option.elim' 1 (ω j.succ))
      (homogenize d f) := by
    show aeval _ _ = _
    rw [aeval_elim_eq_affSubst]
    rfl
  rw [hP]
  exact ⟨(totalDegree_affSubst_le _ _ _).trans (totalDegree_homogenize_le d f),
    coeff_zero_affSubst _ _ _, fun j => by
      rw [coeff_single_affSubst (isHomogeneous_homogenize d f), eval_homogenize_one hf]⟩

/-- D.4's last step (lines 1376–1383, "by identifying each coefficient"), which DR-001 item 6
also uses. Over any commutative ring, let `S` be a finite sampling set with `2^t − 1 < |S|`, and
let `n ≤ 2^t`. If `∑_i pow_i(β + α δ⃗) v_i = 0` for all `δ, α ∈ S`, with `δ⃗_ℓ = δ^{2^ℓ}`, then
every `v_i` is zero. The sum has degree at most `t` in `α` and at most `2^t − 1` in `δ`
(ERR-PGL-006), so the grid lemma makes it the zero polynomial in both. The library then peels the
top bit of the row index (`Proofs.Folding.PGLFold.Seed`). -/
def SeedCoefficients : Prop :=
  ∀ (R : Type u) [CommRing R] (S : Finset R) (n t : ℕ),
    (∀ a ∈ S, ∀ b ∈ S, a ≠ b → a - b ∈ nonZeroDivisors R) → n ≤ 2 ^ t → 2 ^ t - 1 < S.card →
    let pw : (Fin t → R) → ℕ → R := fun β i => ∏ l : Fin t, if i.testBit l then β l else 1
    ∀ (β : Fin t → R) (v : Fin n → R),
      (∀ δ ∈ S, ∀ α ∈ S, ∑ i : Fin n, pw (fun l => β l + α * δ ^ 2 ^ (l : ℕ)) i * v i = 0) →
      ∀ i, v i = 0

theorem seedCoefficients : SeedCoefficients.{u} :=
  fun _ _ _ _ _ hS hn hcard β _ h => eq_zero_of_pow_seed hS hn hcard β h

/-- DR-001 completeness (item 5). Setting: a norm model, a strong sampling set `C` with expansion
factor `T`, a key `A`, and constraints `f_i` of total degree at most `d`. The inputs have
commitments `t_j = A w_j`. The accumulator `((t_0, x_0, u, β, e); w_0)` has `‖w_0‖ ≤ γ` and
`∑_i pow_i(β) f_i^h(u, x_0, w_0) = e`. Each fresh input `((t_j, x_j); w_j)` has `‖w_j‖ ≤ B` and
`f(x_j, w_j) = 0`.

Claim, for every `δ`. The prover's `F(X) = ∑_i pow_i(β + X δ⃗) f_i^h(u, x_0, w_0)` has degree at
most `t` and `F(0) = e`; `F_i` is its coefficient of `X^i`. For every `α`, the prover's
`G(c) = ∑_i pow_i(β*) f_i^h(u + ∑_j c_j, ω_0 + ∑_j c_j ω_j) − F(α)`, with `ω_j = (x_j, w_j)`,
passes the three checks. At every `c ∈ C^k` the folded witness `w* = w_0 + ∑_j c_j w_j` opens
`t*`, has `‖w*‖ ≤ γ + kTB`, and satisfies `∑_i pow_i(β*) f_i^h(u*, x*, w*) = e*`. So the output with
slack `1` lies in the homogenized relation with bound `γ + kTB`, and the accumulator's coefficient
stays `1`. `f(0) = 0` is not assumed, and `δ` and `α` need not be challenges. -/
def HFoldComplete : Prop :=
  ∀ (R : Type u) [CommRing R] (N : NormModel R) (Ch : ChallengeSet N)
    (κ m mRP n t k d γ B : ℕ) (A : Matrix (Fin κ) (Fin m) R)
    (f : Fin n → MvPolynomial (Fin mRP ⊕ Fin m) R),
    (∀ i, (f i).totalDegree ≤ d) →
    let pw : (Fin t → R) → ℕ → R := fun β i => ∏ l : Fin t, if i.testBit l then β l else 1
    let fh : Fin n → MvPolynomial (Option (Fin mRP ⊕ Fin m)) R := fun i =>
      ∑ l ∈ range (d + 1), X none ^ (d - l) * rename some (homogeneousComponent l (f i))
    ∀ (cms : Fin (k + 1) → Fin κ → R) (xs : Fin (k + 1) → Fin mRP → R) (u : R) (β : Fin t → R)
      (e : R) (ws : Fin (k + 1) → Fin m → R),
      (∀ j, A *ᵥ ws j = cms j) → (∀ c, N.norm (ws 0 c) ≤ γ) →
      ∑ i : Fin n, pw β i * eval (Option.elim' u (Sum.elim (xs 0) (ws 0))) (fh i) = e →
      (∀ j : Fin k, (∀ c, N.norm (ws j.succ c) ≤ B) ∧
        ∀ i, eval (Sum.elim (xs j.succ) (ws j.succ)) (f i) = 0) →
      ∀ δ : R,
        let F : Polynomial R := ∑ i : Fin n,
          (∏ l : Fin t, if (i : ℕ).testBit l then
            Polynomial.C (β l) + Polynomial.X * Polynomial.C (δ ^ 2 ^ (l : ℕ)) else 1) *
          Polynomial.C (eval (Option.elim' u (Sum.elim (xs 0) (ws 0))) (fh i))
        F.natDegree ≤ t ∧ F.eval 0 = e ∧
        ∀ α : R,
          let βs : Fin t → R := fun l => β l + α * δ ^ 2 ^ (l : ℕ)
          let G : MvPolynomial (Fin k) R :=
            aeval (Option.elim' (C u + ∑ j : Fin k, X j) fun v =>
                C (Sum.elim (xs 0) (ws 0) v) +
                  ∑ j : Fin k, X j * C (Sum.elim (xs j.succ) (ws j.succ) v))
              (∑ i : Fin n, C (pw βs i) * fh i) - C (F.eval α)
          G.totalDegree ≤ d ∧ G.coeff 0 = 0 ∧ (∀ j, G.coeff (Finsupp.single j d) = 0) ∧
          ∀ c : Fin k → R, (∀ j, c j ∈ Ch.C) →
            let w : Fin m → R := ws 0 + ∑ j, c j • ws j.succ
            let x : Fin mRP → R := xs 0 + ∑ j, c j • xs j.succ
            A *ᵥ w = cms 0 + ∑ j, c j • cms j.succ ∧ (∀ i, N.norm (w i) ≤ γ + k * Ch.T * B) ∧
              ∑ i : Fin n, pw βs i * eval (Option.elim' (u + ∑ j, c j) (Sum.elim x w)) (fh i) =
                e + ∑ i : Fin t, F.coeff ((i : ℕ) + 1) * α ^ ((i : ℕ) + 1) + eval c G

theorem hfoldComplete : HFoldComplete.{u} := by
  intro R _ N Ch κ m mRP n t k d γ B A f hdeg pw fh cms xs u β e ws hA hn0 he hfresh δ F
  set inp : HFoldInput R κ mRP t k :=
    ⟨⟨⟨cms 0, xs 0, β, e⟩, u⟩, fun j => ⟨cms j.succ, xs j.succ⟩⟩
  have hacc : HAccRel N A f d γ 1 inp.acc ⟨ws 0, 1⟩ :=
    ⟨N.opNorm_one_le, hA 0, by rw [one_smul]; exact N.vecNorm_le_iff.mpr hn0, he⟩
  have hfr : ∀ j, FoldRel N A f B 1 (inp.fresh j) ⟨ws j.succ, 1⟩ := fun j =>
    ⟨N.opNorm_one_le, hA j.succ, by rw [one_smul]; exact N.vecNorm_le_iff.mpr (hfresh j).1,
      (hfresh j).2⟩
  have hF : F = foldF β fh (Option.elim' u (Sum.elim (xs 0) (ws 0))) δ := rfl
  refine ⟨?_, ?_, fun α => ?_⟩
  · rw [hF]
    exact natDegree_foldF_le _ _ _ δ
  · rw [hF, eval_foldF]
    simp only [zero_mul, add_zero]
    exact he
  intro βs G
  have hG : G = (hfoldHonest d f inp ws).G δ α := by
    show aeval _ _ - _ = _
    rw [aeval_elim_eq_affSubst u fun j => Sum.elim (xs j) (ws j)]
    rfl
  obtain ⟨⟨hGd, hG0, hGj⟩, hout⟩ := hfold_complete Ch hdeg hacc hfr δ α
  rw [hG]
  refine ⟨hGd, hG0, hGj, fun c hc => ?_⟩
  obtain ⟨-, hAy, hny, hey⟩ := hout c hc
  dsimp only [hfoldHonest] at hny
  rw [one_smul] at hny
  exact ⟨hAy, N.vecNorm_le_iff.mp hny, hey⟩

/-- DR-001 soundness, deterministic algebraic core (item 6, with D.4's `(α, δ)` step). Let `S`
be a finite sampling set with `d < |S|` and `2^t − 1 < |S|`, and let `1 ≤ d`, `n ≤ 2^t` and
`deg f_i ≤ d`. Take an accumulator instance `(t_0, x_0, u, β, e)`, fresh instances `(t_j, x_j)`,
prover messages `F(δ)` and `G(δ, α)`, and openings `w̄_0, …, w̄_k` with `A w̄_j = t_j`. Suppose that
`G(δ, α)` passes the three checks at every `δ, α ∈ S`. Suppose also that at every `δ, α ∈ S` and
`c ∈ S^k` the output equation `∑_i pow_i(β*) f_i^h(u*, x*, w̄*) = e*` holds for
`w̄* = w̄_0 + ∑_j c_j w̄_j`. Then every fresh opening satisfies every row, `f(x_j, w̄_j) = 0`, and
the accumulator opening satisfies `∑_i pow_i(β) f_i^h(u, x_0, w̄_0) = e`. The inputs lie in their
relations without the norm bounds.

The openings are the same at every challenge, which D.4 and DR-001 item 7 obtain from MSIS
binding. The norm bounds of the extraction are not modelled. The bound `t < |S|` for the grid
lemma in `α` follows from `2^t − 1 < |S|`. -/
def HFoldSound : Prop :=
  ∀ (R : Type u) [CommRing R] (S : Finset R) (κ m mRP n t k d : ℕ)
    (A : Matrix (Fin κ) (Fin m) R) (f : Fin n → MvPolynomial (Fin mRP ⊕ Fin m) R),
    (∀ a ∈ S, ∀ a' ∈ S, a ≠ a' → a - a' ∈ nonZeroDivisors R) → 1 ≤ d → d < S.card →
    2 ^ t - 1 < S.card → n ≤ 2 ^ t → (∀ i, (f i).totalDegree ≤ d) →
    let pw : (Fin t → R) → ℕ → R := fun β i => ∏ l : Fin t, if i.testBit l then β l else 1
    let fh : Fin n → MvPolynomial (Option (Fin mRP ⊕ Fin m)) R := fun i =>
      ∑ l ∈ range (d + 1), X none ^ (d - l) * rename some (homogeneousComponent l (f i))
    ∀ (cms : Fin (k + 1) → Fin κ → R) (xs : Fin (k + 1) → Fin mRP → R) (u : R) (β : Fin t → R)
      (e : R) (F : R → Fin t → R) (G : R → R → MvPolynomial (Fin k) R)
      (wbar : Fin (k + 1) → Fin m → R),
      (∀ j, A *ᵥ wbar j = cms j) →
      (∀ δ ∈ S, ∀ α ∈ S, (G δ α).totalDegree ≤ d ∧ (G δ α).coeff 0 = 0 ∧
        ∀ j, (G δ α).coeff (Finsupp.single j d) = 0) →
      (∀ δ ∈ S, ∀ α ∈ S, ∀ c : Fin k → R, (∀ j, c j ∈ S) →
        let w : Fin m → R := wbar 0 + ∑ j, c j • wbar j.succ
        let x : Fin mRP → R := xs 0 + ∑ j, c j • xs j.succ
        ∑ i : Fin n, pw (fun l => β l + α * δ ^ 2 ^ (l : ℕ)) i *
            eval (Option.elim' (u + ∑ j, c j) (Sum.elim x w)) (fh i) =
          e + ∑ i : Fin t, F δ i * α ^ ((i : ℕ) + 1) + eval c (G δ α)) →
      (A *ᵥ wbar 0 = cms 0 ∧
        ∑ i : Fin n, pw β i * eval (Option.elim' u (Sum.elim (xs 0) (wbar 0))) (fh i) = e) ∧
      ∀ j : Fin k, A *ᵥ wbar j.succ = cms j.succ ∧
        ∀ i, eval (Sum.elim (xs j.succ) (wbar j.succ)) (f i) = 0

theorem hfoldSound : HFoldSound.{u} := by
  intro R _ S κ m mRP n t k d A f hS hd hcard hcardt hn hdeg pw fh cms xs u β e F G wbar hopen
    hchk hout
  exact hfold_sound (inp := ⟨⟨⟨cms 0, xs 0, β, e⟩, u⟩, fun j => ⟨cms j.succ, xs j.succ⟩⟩)
    (P := ⟨F, G, fun _ _ _ => ⟨0, 1⟩⟩) hS hd hcard hcardt hn hdeg hchk
    ⟨hopen 0, fun j => hopen j.succ⟩ hout

/-- DR-001 on the input that fools Figure 2 (ERR-PGL-003). The model is the toy of
`theorem2Soundness_false`, section (h) of `tests/Paper/Counterexamples.lean`: `ZMod 11`,
`C = {−1, 0, 1}`, the key `A = I`, no `x_RP`, one row `f(w) = w² − w` (so `t = 0`, `pow` is `1`
and there are no `F_i`), `k = 1` and `d = 2`. The accumulator `t_0 = 2` with `u = 1` and
`e = f(2) = 2` is valid, with witness `w_0 = 2`. The fresh commitment `t_1 = −1` opens only to
`w_1 = −1`, and `f(−1) = 2 ≠ 0`. Claim: no prover passes at every challenge. Whatever messages
`G(δ, α)` and output witnesses `w*(δ, α, c)` it sends, at some `δ, α, c ∈ C` either `G` fails a
check, or `w*` does not open `t* = t_0 + c t_1`, or `f^h(1 + c, w*) ≠ e + G(c)`. The norm clause is
not used. Figure 2's verifier, which has no `u`, accepts the same input at every challenge
(`toy_accepts`). -/
def HFoldRejectsCheat : Prop :=
  let S : Finset (ZMod 11) := {-1, 0, 1}
  let f : MvPolynomial (Fin 0 ⊕ Fin 1) (ZMod 11) := X (Sum.inr 0) ^ 2 - X (Sum.inr 0)
  let fh : MvPolynomial (Option (Fin 0 ⊕ Fin 1)) (ZMod 11) :=
    ∑ l ∈ range 3, X none ^ (2 - l) * rename some (homogeneousComponent l f)
  ∀ (G : ZMod 11 → ZMod 11 → MvPolynomial (Fin 1) (ZMod 11))
    (w : ZMod 11 → ZMod 11 → (Fin 1 → ZMod 11) → Fin 1 → ZMod 11),
    ¬ ∀ δ ∈ S, ∀ α ∈ S, ∀ c : Fin 1 → ZMod 11, c 0 ∈ S →
      (G δ α).totalDegree ≤ 2 ∧ (G δ α).coeff 0 = 0 ∧ (G δ α).coeff (Finsupp.single 0 2) = 0 ∧
        (1 : Matrix (Fin 1) (Fin 1) (ZMod 11)) *ᵥ w δ α c = ![2] + c 0 • ![-1] ∧
        eval (Option.elim' (1 + c 0) (Sum.elim ![] (w δ α c))) fh = 2 + eval c (G δ α)

theorem hfoldRejectsCheat : HFoldRejectsCheat := by
  unfold HFoldRejectsCheat
  intro S f fh G w hacc
  have hS : ∀ a ∈ S, ∀ b ∈ S, a ≠ b → a - b ∈ nonZeroDivisors (ZMod 11) := by
    have : Fact (Nat.Prime 11) := ⟨Nat.prime_eleven⟩
    exact fun _ _ _ _ h => mem_nonZeroDivisors_of_ne_zero (sub_ne_zero.mpr h)
  have hfh : fh = homogenize 2 f := rfl
  have hcard : S.card = 3 := by decide
  have hX := MvPolynomial.totalDegree_X_le (R := ZMod 11) (Sum.inr 0 : Fin 0 ⊕ Fin 1)
  have hdeg : f.totalDegree ≤ 2 :=
    (totalDegree_sub _ _).trans (max_le ((totalDegree_pow _ _).trans (by omega)) (by omega))
  set ws : Fin 2 → Fin 1 → ZMod 11 := ![![2], ![-1]]
  have hsound := hfold_sound (S := S) (A := 1) (f := fun _ : Fin 1 => f)
    (inp := ⟨⟨⟨![2], ![], ![], 2⟩, 1⟩, fun _ => ⟨![-1], ![]⟩⟩)
    (P := ⟨fun _ => ![], G, fun δ α c => ⟨w δ α c, 1⟩⟩) (ws := ws) hS (by norm_num)
    (by omega) (by simp [hcard]) (by norm_num) (fun _ => hdeg)
    (fun δ hδ α hα => by
      obtain ⟨h1, h2, h3, -⟩ := hacc δ hδ α hα (fun _ => 0) (by simp [S])
      exact ⟨h1, h2, fun j => by fin_cases j; exact h3⟩)
    ⟨by simp [ws], fun j => by fin_cases j; simp [ws]⟩
    (fun δ hδ α hα c hcS => by
      obtain ⟨-, -, -, hA, he⟩ := hacc δ hδ α hα c (hcS 0)
      rw [Matrix.one_mulVec] at hA
      have hw : ws 0 + ∑ j, c j • ws j.succ = w δ α c := by
        rw [hA]
        simp [ws]
      rw [HAccEq, hw]
      rw [hfh] at he
      simpa [hfoldVerifier, Relations.pow] using he)
  have h := (hsound.2 0).2 0
  revert h
  simp [ws, f]
  decide

/-! ## DR-001 item 8: PGL-Boot on the homogenized accumulator -/

/-- DR-001 item 8, the specialization. Over any commutative ring, for every `f`, degree `d` and
slack `u`, let `f_u = f^h(u, ·)`. Then:
1. `f_u` has total degree at most `d`, whatever the degree of `f`;
2. `f_u(ω) = f^h(u, ω)` for every `ω`, so the homogenized accumulator equation with slack `u` is
   Definition 6's equation for the constraints `f_u`;
3. if `f(0) = 0`, then `f_u(0) = 0`.
These are Boot's two hypotheses on its constraints. -/
def HomogSlackFixed : Prop :=
  ∀ (R : Type u) [CommRing R] (σ : Type v) (d : ℕ) (u : R) (f : MvPolynomial σ R),
    let fh : MvPolynomial (Option σ) R :=
      ∑ l ∈ range (d + 1), X none ^ (d - l) * rename some (homogeneousComponent l f)
    let fu : MvPolynomial σ R := aeval (Option.elim' (C u) X) fh
    fu.totalDegree ≤ d ∧ (∀ ω : σ → R, eval ω fu = eval (Option.elim' u ω) fh) ∧
      (eval 0 f = 0 → eval 0 fu = 0)

theorem homogSlackFixed : HomogSlackFixed.{u, v} := fun _ _ _ d u f =>
  ⟨totalDegree_homogAt_le d u f, eval_homogAt d u f, fun h0 => eval_zero_homogAt h0 d u⟩

/-- PGL-Boot completeness on the homogenized accumulator (DR-001 item 8; Theorem 3, D.5
"Correctness"). Setting: a norm model, a strong sampling set `C` with expansion factor `T ≥ 1`,
a key `A`, and constraints `f_i` with `f(0) = 0`. Let `((t, x, u, β, e); w)` satisfy `A w = t` and
`∑_i pow_i(β) f_i^h(u, x, w) = e`, and let `w = ∑_j b^j w_j` with every `‖w_j‖ ≤ b − 1` and
`x = ∑_j b^j x_j`. The digit errors are `e_j = ∑_i pow_i(β) f_i^h(u, x_j, w_j)`, at the same `u`.
Claim: some `K_rs` pass Figure 3's three checks, and at every challenge `y = (1, y_1, …, y_k)` with
`y_j ∈ C`, with `c_j = L_j(y)`, the folded witness `w* = ∑_j c_j w_j` opens `t* = ∑_j c_j t_j`,
has `‖w*‖ ≤ (2Tk + 1)(b − 1)`, and satisfies `∑_i pow_i(β) f_i^h(u, x*, w*) = e*` with the input's
`u`, `x* = ∑_j c_j x_j` and `e* = ∑_{r ≤ s} K_rs(y) Z_rs(y) + ∑_j c_j e_j`. `deg f_i ≤ d` is not
assumed. -/
def HBootComplete : Prop :=
  ∀ (R : Type u) [CommRing R] (N : NormModel R) (Ch : ChallengeSet N)
    (κ m mRP n t k d b : ℕ) (A : Matrix (Fin κ) (Fin m) R)
    (f : Fin n → MvPolynomial (Fin mRP ⊕ Fin m) R),
    1 ≤ Ch.T → (∀ i, eval 0 (f i) = 0) →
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
      let es : Fin (k + 1) → R :=
        fun j => ∑ i : Fin n, pw β i * eval (Option.elim' u (Sum.elim (xs j) (ws j))) (fh i)
      ∃ K : Fin (k + 1) → Fin (k + 1) → MvPolynomial (Fin (k + 1)) R,
        (∀ r s, r ≤ s → (K r s).totalDegree ≤ d - 2) ∧
        ∑ j : Fin (k + 1), (b : R) ^ (j : ℕ) • (A *ᵥ ws j) = cm ∧
        ∑ j : Fin (k + 1), (b : R) ^ (j : ℕ) * es j = e - Q K D ∧
        ∀ y : Fin k → R, (∀ j, y j ∈ Ch.C) →
          let c : Fin (k + 1) → R := fun j => eval (Fin.cons 1 y) (L j)
          A *ᵥ (∑ j, c j • ws j) = ∑ j, c j • (A *ᵥ ws j) ∧
            (∀ i, N.norm ((∑ j, c j • ws j) i) ≤ (2 * Ch.T * k + 1) * (b - 1)) ∧
            ∑ i : Fin n, pw β i *
                eval (Option.elim' u (Sum.elim (∑ j, c j • xs j) (∑ j, c j • ws j))) (fh i) =
              Q K (Fin.cons 1 y) + ∑ j, c j * es j

theorem hbootComplete : HBootComplete.{u} := by
  intro R _ N Ch κ m mRP n t k d b A f hT hf0 pw fh L D Q cm x u β e w xs ws hA he hxs hws hnorm
    es
  set fu : Fin n → MvPolynomial (Fin mRP ⊕ Fin m) R := fun i => homogAt d u (f i) with hfu
  have hL : ∀ j : Fin (k + 1), L j = lagrange R (k + 1) j.castSucc := fun j => by
    rw [lagrange_eq, Fin.val_castSucc]
  have hQ : ∀ K y, Q K y = eval y (quotPart K) := fun K y => (eval_quotPart y K).symm
  have hes : ∀ j, es j = (bootHonest A β fu xs ws).es j := fun j => by
    show es j = eval (Sum.elim (xs j) (ws j)) (bootPhi β fu)
    rw [eval_bootPhi, hfu]
    simp only [eval_homogAt]
    rfl
  have hacc : HAccRel N A f d (N.vecNorm w) 1 ⟨⟨cm, x, β, e⟩, u⟩ ⟨w, 1⟩ :=
    ⟨N.opNorm_one_le, hA, by rw [one_smul], he⟩
  obtain ⟨⟨hK, hcm, hDc⟩, hout⟩ := hboot_complete Ch hT hf0 hacc hxs hws
    (fun j => N.vecNorm_le_iff.mpr (hnorm j))
  refine ⟨(bootHonest A β fu xs ws).K, hK, hcm, ?_, fun y hy => ?_⟩
  · simp only [hes, hQ]
    exact hDc
  · obtain ⟨-, hAy, hny, hey⟩ := hout y hy
    dsimp only [HAccEq, hbootVerifier, bootVerifier, bootHonest] at hAy hny hey
    rw [one_smul] at hny
    intro c
    have hcj : ∀ j, c j = eval (fig2Point y) (lagrange R (k + 1) j.castSucc) := fun j => by
      show eval (Fin.cons 1 y) (L j) = _
      rw [hL]
      rfl
    have hc : ∀ (M : ℕ) (v : Fin (k + 1) → Fin M → R),
        ∑ j : Fin (k + 1), c j • v j = fig2Comb (fig2Point y) v := fun M v => by
      rw [fig2Comb_eq_sum]
      exact sum_congr rfl fun j _ => by rw [hcj]
    refine ⟨?_, ?_, ?_⟩
    · rw [hc, hc]
      exact hAy
    · rw [hc]
      exact N.vecNorm_le_iff.mp hny
    · rw [hc, hc, hQ]
      have hsum : ∑ j : Fin (k + 1), c j * es j = ∑ j : Fin (k + 1),
          eval (fig2Point y) (lagrange R (k + 1) j.castSucc) *
            eval (Sum.elim (xs j) (ws j)) (bootPhi β fu) :=
        sum_congr rfl fun j _ => by rw [hcj, hes]; rfl
      rw [hsum]
      exact hey

/-- PGL-Boot soundness on the homogenized accumulator, deterministic algebraic core (DR-001
item 8; Theorem 3, D.5 "Soundness"), with `b` any ring element. Let `S` be a finite sampling set
with `d < |S|`, and let `d ≥ 2`. Take an accumulator instance `(t, x, u, β, e)`, public digits
`x = ∑_j b^j x_j`, and a message `(t_j, e_j)_j, (K_rs)_{r ≤ s}` that passes the three checks.
Suppose openings `w̄_j` of the `t_j` satisfy the homogenized output equation
`∑_i pow_i(β) f_i^h(u, x*, ∑_j c_j w̄_j) = e*`, with the input's `u`, at every challenge
`y = (1, y_1, …, y_k)` with `y_j ∈ S`. Then `w̄ = ∑_j b^j w̄_j` satisfies `A w̄ = t` and
`∑_i pow_i(β) f_i^h(u, x, w̄) = e`, the input relation without its norm bound. `deg f_i ≤ d` is
not assumed.

As in `BootSound`, the openings are the same at every challenge, and the norm bounds of the
extraction are not modelled. -/
def HBootSound : Prop :=
  ∀ (R : Type u) [CommRing R] (S : Finset R) (κ m mRP n t k d : ℕ) (b : R)
    (A : Matrix (Fin κ) (Fin m) R) (f : Fin n → MvPolynomial (Fin mRP ⊕ Fin m) R),
    (∀ a ∈ S, ∀ a' ∈ S, a ≠ a' → a - a' ∈ nonZeroDivisors R) → 2 ≤ d → d < S.card →
    let pw : (Fin t → R) → ℕ → R := fun β i => ∏ l : Fin t, if i.testBit l then β l else 1
    let fh : Fin n → MvPolynomial (Option (Fin mRP ⊕ Fin m)) R := fun i =>
      ∑ l ∈ range (d + 1), X none ^ (d - l) * rename some (homogeneousComponent l (f i))
    let L : ℕ → MvPolynomial (Fin (k + 1)) R :=
      fun j => if j = 0 then Yv R (k + 1) 0 else Yv R (k + 1) j - Yv R (k + 1) (j - 1)
    let D : Fin (k + 1) → R := fun j => ∑ i ∈ range (j + 1), b ^ i
    let Q : (Fin (k + 1) → Fin (k + 1) → MvPolynomial (Fin (k + 1)) R) → (Fin (k + 1) → R) → R :=
      fun K y => ∑ r, ∑ s, if r ≤ s then eval y (K r s) * (y r * (y s - 1)) else 0
    ∀ (cm : Fin κ → R) (x : Fin mRP → R) (u : R) (β : Fin t → R) (e : R)
      (xs : Fin (k + 1) → Fin mRP → R) (cms : Fin (k + 1) → Fin κ → R) (es : Fin (k + 1) → R)
      (K : Fin (k + 1) → Fin (k + 1) → MvPolynomial (Fin (k + 1)) R)
      (wbar : Fin (k + 1) → Fin m → R),
      ∑ j : Fin (k + 1), b ^ (j : ℕ) • xs j = x →
      (∀ r s, r ≤ s → (K r s).totalDegree ≤ d - 2) →
      ∑ j : Fin (k + 1), b ^ (j : ℕ) • cms j = cm →
      ∑ j : Fin (k + 1), b ^ (j : ℕ) * es j = e - Q K D →
      (∀ j, A *ᵥ wbar j = cms j) →
      (∀ y : Fin k → R, (∀ j, y j ∈ S) →
        let c : Fin (k + 1) → R := fun j => eval (Fin.cons 1 y) (L j)
        ∑ i : Fin n, pw β i *
            eval (Option.elim' u (Sum.elim (∑ j, c j • xs j) (∑ j, c j • wbar j))) (fh i) =
          Q K (Fin.cons 1 y) + ∑ j, c j * es j) →
      A *ᵥ (∑ j : Fin (k + 1), b ^ (j : ℕ) • wbar j) = cm ∧
        ∑ i : Fin n, pw β i *
            eval (Option.elim' u (Sum.elim x (∑ j : Fin (k + 1), b ^ (j : ℕ) • wbar j))) (fh i) =
          e

theorem hbootSound : HBootSound.{u} := by
  intro R _ S κ m mRP n t k d b A f hS hd hcard pw fh L D Q cm x u β e xs cms es K wbar hxs hK
    hcm hD hopen hout
  have hL : ∀ j : Fin (k + 1), L j = lagrange R (k + 1) j.castSucc := fun j => by
    rw [lagrange_eq, Fin.val_castSucc]
  have hQ : ∀ K y, Q K y = eval y (quotPart K) := fun K y => (eval_quotPart y K).symm
  refine hboot_sound (inp := ⟨⟨cm, x, β, e⟩, u⟩) (msg := ⟨cms, es, K⟩) hS hd hcard hxs
    ⟨hK, hcm, by rw [← hQ]; exact hD⟩ hopen fun y hy => ?_
  have h := hout y hy
  have hcj : ∀ j : Fin (k + 1), eval (Fin.cons 1 y) (L j) =
      eval (fig2Point y) (lagrange R (k + 1) j.castSucc) := fun j => by
    rw [hL]
    rfl
  simp only [hQ, hcj] at h
  dsimp only [HAccEq, hbootVerifier, bootVerifier]
  rw [fig2Comb_eq_sum, fig2Comb_eq_sum]
  exact h

/-! ## Axiom audit: targets and every exported library theorem of `Proofs.Folding.Boot.Homog` -/

#audit_axioms ProtogaLattice.Tests.SlackFold.homogSlackFixed
#audit_axioms ProtogaLattice.Tests.SlackFold.hbootComplete
#audit_axioms ProtogaLattice.Tests.SlackFold.hbootSound

#audit_axioms ProtogaLattice.Protocols.eval_homogAt
#audit_axioms ProtogaLattice.Protocols.totalDegree_homogAt_le
#audit_axioms ProtogaLattice.Protocols.eval_zero_homogAt
#audit_axioms ProtogaLattice.Protocols.hAccEq_iff
#audit_axioms ProtogaLattice.Protocols.hAccRel_iff
#audit_axioms ProtogaLattice.Protocols.hboot_complete
#audit_axioms ProtogaLattice.Protocols.hboot_sound

-- DR-001 items 1-6, from the paper claims file
#audit_axioms ProtogaLattice.Tests.SlackFold.homogenization
#audit_axioms ProtogaLattice.Tests.SlackFold.aeval_elim_eq_affSubst
#audit_axioms ProtogaLattice.Tests.SlackFold.seedCoefficients
#audit_axioms ProtogaLattice.Tests.SlackFold.hfoldComplete
#audit_axioms ProtogaLattice.Tests.SlackFold.hfoldSound
#audit_axioms ProtogaLattice.Tests.SlackFold.hfoldRejectsCheat

end ProtogaLattice.Tests.SlackFold