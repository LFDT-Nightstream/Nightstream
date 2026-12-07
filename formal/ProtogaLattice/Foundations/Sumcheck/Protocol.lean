import PGLToMathlib.Algebra.MvPolynomial.Grid
import Mathlib.Data.Fin.Tuple.Take

/-!
# The sumcheck protocol over a commutative ring

Paper: Appendix C.2, step 2 of Π_NC (`SumCheck(0; Q)`, line 1019) of
`docs/ProtogaLattice-Lattice-based-Algebraic-Folding_2026-1317.md`, which defers to [NS26].

`R` is a commutative ring, `Q ∈ R[X_0, …, X_{ℓ−1}]` has degree at most `D` in each variable, and
the claim is `c = ∑_{x ∈ {0,1}^ℓ} Q(x)`. A bit string `x : Fin ℓ → Bool` names the point `cube x`
of the cube.

* A prover (`SumcheckProver`) sends in round `i` a univariate polynomial `g_i`. Its type makes
  `g_i` a function of the earlier challenges `r_0, …, r_{i−1}` only.
* The verifier is a pure function of the claim, the messages and the challenges. `RoundChecks`
  checks `deg g_i ≤ D`, `g_0(0) + g_0(1) = c` and `g_{i+1}(0) + g_{i+1}(1) = g_i(r_i)`.
  `reducedClaim` is its output `v = g_{ℓ−1}(r_{ℓ−1})` (the claim itself when `ℓ = 0`). The paper's
  final check `v = Q(r)` is the output claim: the sumcheck reduces `∑_x Q(x) = c` to `Q(r) = v`.
* `sumcheck_complete`: the honest prover (`honest`) passes the round checks on every challenge
  path, and its output claim holds. `honest_msgs_eq` writes its messages in closed form,
  `g_i(X) = ∑_x Q(r_0, …, r_{i−1}, X, x_{i+1}, …, x_{ℓ−1})`.
* `sumcheck_sound`: let `S` be a finite sampling set with `D < |S|`. If every challenge path in
  `S^ℓ` passes the round checks with a true output claim, then `c = ∑_x Q(x)`. Each round uses
  the univariate grid lemma (`Polynomial.eq_zero_of_eval_eq_zero`); the proof is by induction on `ℓ`.
-/

namespace ProtogaLattice.RoK

open MvPolynomial Finset

variable {R : Type*} [CommRing R]

/-- The point of `{0, 1}^ℓ` that the bit string `x` names. -/
def cube {ℓ : ℕ} (x : Fin ℓ → Bool) : Fin ℓ → R :=
  fun i => if x i then 1 else 0

/-- `∑_{x ∈ {0,1}^ℓ} Q(x)`. -/
noncomputable def cubeSum {ℓ : ℕ} (Q : MvPolynomial (Fin ℓ) R) : R :=
  ∑ x : Fin ℓ → Bool, eval (cube x) Q

/-- A prover for `ℓ` rounds of the sumcheck. Round `i`'s message is a function of the challenges
`r_0, …, r_{i−1}`. -/
abbrev SumcheckProver (R : Type*) [CommRing R] (ℓ : ℕ) : Type _ :=
  (i : Fin ℓ) → (Fin i → R) → Polynomial R

namespace SumcheckProver

/-- The messages `g_0, …, g_{ℓ−1}` that `P` sends on the challenge path `r`. -/
def msgs {ℓ : ℕ} (P : SumcheckProver R ℓ) (r : Fin ℓ → R) : Fin ℓ → Polynomial R :=
  fun i => P i (Fin.take i i.isLt.le r)

/-- The prover for the rounds after the first, once the first challenge is `a`. -/
def tail {ℓ : ℕ} (P : SumcheckProver R (ℓ + 1)) (a : R) : SumcheckProver R ℓ :=
  fun i pre => P i.succ (Fin.cons a pre)

/-- The first message does not depend on the challenge path. -/
theorem msgs_zero {ℓ : ℕ} (P : SumcheckProver R (ℓ + 1)) (r r' : Fin (ℓ + 1) → R) :
    P.msgs r 0 = P.msgs r' 0 :=
  congrArg (P 0) (funext fun j => absurd j.isLt (by simp))

theorem tail_msgs {ℓ : ℕ} (P : SumcheckProver R (ℓ + 1)) (r : Fin (ℓ + 1) → R) :
    Fin.tail (P.msgs r) = (P.tail (r 0)).msgs (Fin.tail r) := by
  funext i
  refine congrArg (P i.succ) (funext fun j => ?_)
  refine Fin.cases rfl (fun j => ?_) j
  simp only [Fin.take_apply, Fin.cons_succ, Fin.tail]
  congr 1

end SumcheckProver

/-- The verifier's running claims: `c_0` is the claim and `c_{i+1} = g_i(r_i)`. -/
def claims {ℓ : ℕ} (c : R) (g : Fin ℓ → Polynomial R) (r : Fin ℓ → R) : Fin (ℓ + 1) → R :=
  Fin.cons c fun i => (g i).eval (r i)

/-- The verifier's round checks on the challenge path `r`: `deg g_i ≤ D` and
`g_i(0) + g_i(1) = c_i`. -/
def RoundChecks (D : ℕ) {ℓ : ℕ} (c : R) (g : Fin ℓ → Polynomial R) (r : Fin ℓ → R) : Prop :=
  ∀ i, (g i).natDegree ≤ D ∧ (g i).eval 0 + (g i).eval 1 = claims c g r i.castSucc

/-- The verifier's output `v = c_ℓ`. The sumcheck reduces `∑_x Q(x) = c` to the claim `Q(r) = v`. -/
def reducedClaim {ℓ : ℕ} (c : R) (g : Fin ℓ → Polynomial R) (r : Fin ℓ → R) : R :=
  claims c g r (Fin.last ℓ)

theorem tail_claims {ℓ : ℕ} (c : R) (g : Fin (ℓ + 1) → Polynomial R) (r : Fin (ℓ + 1) → R) :
    Fin.tail (claims c g r) = claims ((g 0).eval (r 0)) (Fin.tail g) (Fin.tail r) := by
  funext j
  refine Fin.cases rfl (fun j => ?_) j
  rfl

theorem roundChecks_succ {D ℓ : ℕ} {c : R} {g : Fin (ℓ + 1) → Polynomial R}
    {r : Fin (ℓ + 1) → R} :
    RoundChecks D c g r ↔ (g 0).natDegree ≤ D ∧ (g 0).eval 0 + (g 0).eval 1 = c ∧
      RoundChecks D ((g 0).eval (r 0)) (Fin.tail g) (Fin.tail r) := by
  rw [RoundChecks, Fin.forall_fin_succ, RoundChecks, ← tail_claims, and_assoc]
  rfl

theorem reducedClaim_zero (c : R) (g : Fin 0 → Polynomial R) (r : Fin 0 → R) :
    reducedClaim c g r = c :=
  rfl

theorem reducedClaim_succ {ℓ : ℕ} (c : R) (g : Fin (ℓ + 1) → Polynomial R) (r : Fin (ℓ + 1) → R) :
    reducedClaim c g r = reducedClaim ((g 0).eval (r 0)) (Fin.tail g) (Fin.tail r) := by
  rw [reducedClaim, reducedClaim, ← tail_claims, ← Fin.succ_last]
  rfl

theorem cube_cons {n : ℕ} (b : Bool) (x : Fin n → Bool) :
    (cube (Fin.cons b x : Fin (n + 1) → Bool) : Fin (n + 1) → R) =
      Fin.cons (if b then 1 else 0) (cube x) := by
  funext i
  refine Fin.cases rfl (fun i => ?_) i
  rfl

theorem cubeSum_zero (Q : MvPolynomial (Fin 0) R) (r : Fin 0 → R) : cubeSum Q = eval r Q := by
  rw [cubeSum, Fintype.sum_unique]
  exact congrArg (eval · Q) (Subsingleton.elim _ _)

/-- `Q(a, X_1, …, X_n)`: the first variable fixed to `a`. -/
noncomputable def fixFirst {n : ℕ} (Q : MvPolynomial (Fin (n + 1)) R) (a : R) :
    MvPolynomial (Fin n) R :=
  (finSuccEquiv R n Q).eval (C a)

theorem eval_fixFirst {n : ℕ} (Q : MvPolynomial (Fin (n + 1)) R) (a : R) (s : Fin n → R) :
    eval s (fixFirst Q a) = eval (Fin.cons a s) Q := by
  rw [eval_eq_eval_mv_eval', Polynomial.eval_map, fixFirst, ← Polynomial.eval₂_at_apply, eval_C]

theorem degreeOf_fixFirst_le {n : ℕ} (Q : MvPolynomial (Fin (n + 1)) R) (a : R) (j : Fin n) :
    (fixFirst Q a).degreeOf j ≤ Q.degreeOf j.succ := by
  rw [fixFirst, Polynomial.eval_eq_sum_range]
  refine (degreeOf_sum_le _ _ _).trans (Finset.sup_le fun k _ => ?_)
  refine (degreeOf_mul_le _ _ _).trans ?_
  rw [← C_pow, degreeOf_C, add_zero]
  exact degreeOf_coeff_finSuccEquiv Q j k

/-- The honest first message `X ↦ ∑_{x ∈ {0,1}^n} Q(X, x)`. -/
noncomputable def firstMsg {n : ℕ} (Q : MvPolynomial (Fin (n + 1)) R) : Polynomial R :=
  ∑ x : Fin n → Bool, (finSuccEquiv R n Q).map (eval (cube x))

theorem eval_firstMsg {n : ℕ} (Q : MvPolynomial (Fin (n + 1)) R) (a : R) :
    (firstMsg Q).eval a = cubeSum (fixFirst Q a) := by
  simp only [firstMsg, cubeSum, Polynomial.eval_finsetSum, eval_fixFirst, eval_eq_eval_mv_eval']

theorem natDegree_firstMsg_le {n : ℕ} (Q : MvPolynomial (Fin (n + 1)) R) :
    (firstMsg Q).natDegree ≤ Q.degreeOf 0 :=
  Polynomial.natDegree_sum_le_of_forall_le _ _ fun _ _ =>
    Polynomial.natDegree_map_le.trans (natDegree_finSuccEquiv Q).le

theorem cubeSum_succ {n : ℕ} (Q : MvPolynomial (Fin (n + 1)) R) :
    cubeSum Q = (firstMsg Q).eval 0 + (firstMsg Q).eval 1 := by
  have hcons : ∀ b (x : Fin n → Bool), (Fin.consEquiv fun _ => Bool) (b, x) = Fin.cons b x :=
    fun _ _ => rfl
  rw [cubeSum, ← (Fin.consEquiv fun _ => Bool).sum_comp, Fintype.sum_prod_type, Fintype.sum_bool,
    add_comm]
  simp only [hcons, cube_cons, firstMsg, Polynomial.eval_finsetSum, eval_eq_eval_mv_eval',
    Bool.false_eq_true, ite_false, ite_true]

/-- The honest prover: round `i` sends `X ↦ ∑_{x ∈ {0,1}^{ℓ−i−1}} Q(r_0, …, r_{i−1}, X, x)`. -/
noncomputable def honest : {ℓ : ℕ} → MvPolynomial (Fin ℓ) R → SumcheckProver R ℓ
  | 0, _, i, _ => i.elim0
  | _ + 1, Q, ⟨0, _⟩, _ => firstMsg Q
  | _ + 1, Q, ⟨i + 1, h⟩, pre =>
    honest (fixFirst Q (pre 0)) ⟨i, Nat.lt_of_succ_lt_succ h⟩ (Fin.tail pre)

theorem honest_msgs_zero {n : ℕ} (Q : MvPolynomial (Fin (n + 1)) R) (r : Fin (n + 1) → R) :
    (honest Q).msgs r 0 = firstMsg Q :=
  rfl

theorem honest_tail {n : ℕ} (Q : MvPolynomial (Fin (n + 1)) R) (a : R) :
    (honest Q).tail a = honest (fixFirst Q a) := by
  funext i pre
  rfl

/-- Substituting `X_0 = y` and `X_{j+1} = g_j` into `Q`, through `finSuccEquiv`. -/
theorem aeval_cons {A : Type*} [CommRing A] [Algebra R A] {n : ℕ} (y : A) (g : Fin n → A)
    (Q : MvPolynomial (Fin (n + 1)) R) :
    aeval (Fin.cons y g : Fin (n + 1) → A) Q =
      ((finSuccEquiv R n Q).map (aeval (R := R) g).toRingHom).eval y := by
  induction Q using MvPolynomial.induction_on with
  | C a => simp [finSuccEquiv_apply]
  | add p q hp hq => simp [hp, hq]
  | mul_X p i hp =>
    refine Fin.cases ?_ (fun j => ?_) i
    · simp [hp, finSuccEquiv_X_zero]
    · simp [hp, finSuccEquiv_X_succ]

theorem aeval_cons_X {n : ℕ} (Q : MvPolynomial (Fin (n + 1)) R) (s : Fin n → R) :
    aeval (Fin.cons Polynomial.X fun j => Polynomial.C (s j) : Fin (n + 1) → Polynomial R) Q =
      (finSuccEquiv R n Q).map (eval s) := by
  have h : (aeval (R := R) fun j => Polynomial.C (s j)).toRingHom = Polynomial.C.comp (eval s) := by
    ext p
    · simp
    · simp
  rw [aeval_cons, h, ← Polynomial.map_map, Polynomial.eval_map, Polynomial.eval₂_C_X]

theorem aeval_cons_C {n : ℕ} (Q : MvPolynomial (Fin (n + 1)) R) (a : R)
    (g : Fin n → Polynomial R) :
    aeval (Fin.cons (Polynomial.C a) g : Fin (n + 1) → Polynomial R) Q =
      aeval g (fixFirst Q a) := by
  rw [aeval_cons, fixFirst, Polynomial.eval_map,
    show (Polynomial.C a : Polynomial R) = (aeval (R := R) g).toRingHom (C a) by simp,
    Polynomial.eval₂_at_apply]
  rfl

/-- The substitution in the honest round-`i` message: `r_j` for `j < i`, `X` for `j = i`, and the
bit `x_j` for `j > i`. -/
noncomputable def roundPt {ℓ : ℕ} (r : Fin ℓ → R) (x : Fin ℓ → Bool) (i : Fin ℓ) :
    Fin ℓ → Polynomial R :=
  fun j => if j < i then Polynomial.C (r j) else if j = i then Polynomial.X
    else Polynomial.C (cube x j)

theorem roundPt_cons_zero {n : ℕ} (r : Fin (n + 1) → R) (y : Fin n → Bool) :
    roundPt r (Fin.cons false y) 0 = Fin.cons Polynomial.X fun j => Polynomial.C (cube y j) := by
  funext j
  refine Fin.cases ?_ (fun j => ?_) j
  · simp [roundPt]
  · simp [roundPt, Fin.succ_ne_zero, cube]

theorem roundPt_cons_succ {n : ℕ} (r : Fin (n + 1) → R) (y : Fin n → Bool) (i : Fin n) :
    roundPt r (Fin.cons false y) i.succ =
      Fin.cons (Polynomial.C (r 0)) (roundPt (Fin.tail r) y i) := by
  funext j
  refine Fin.cases ?_ (fun j => ?_) j
  · simp [roundPt, Fin.succ_pos]
  · simp [roundPt, cube, Fin.tail]

/-- A sum over the bit strings with `x_0 = 0`, as a sum over their tails. -/
theorem sum_filter_cons_false {M : Type*} [AddCommMonoid M] {n : ℕ} (P : (Fin n → Bool) → Prop)
    [DecidablePred P] (F : (Fin (n + 1) → Bool) → M) :
    ∑ x ∈ univ.filter (fun x : Fin (n + 1) → Bool => x 0 = false ∧ P (Fin.tail x)), F x =
      ∑ y ∈ univ.filter P, F (Fin.cons false y) := by
  refine sum_nbij' Fin.tail (fun y => (Fin.cons false y : Fin (n + 1) → Bool)) (fun x hx => ?_)
    (fun y hy => ?_) (fun x hx => ?_) (fun y _ => Fin.tail_cons _ _) (fun x hx => ?_)
  · simp only [mem_filter, mem_univ, true_and] at hx ⊢
    exact hx.2
  · simp only [mem_filter, mem_univ, true_and, Fin.cons_zero, Fin.tail_cons] at hy ⊢
    exact hy
  · simp only [mem_filter, mem_univ, true_and] at hx
    rw [← hx.1, Fin.cons_self_tail]
  · simp only [mem_filter, mem_univ, true_and] at hx
    rw [← hx.1, Fin.cons_self_tail]

/-- The honest messages in closed form: `g_i(X) = ∑_x Q(r_0, …, r_{i−1}, X, x_{i+1}, …, x_{ℓ−1})`,
over the bit strings `x` with `x_0 = … = x_i = 0`. -/
theorem honest_msgs_eq : ∀ {ℓ : ℕ} (Q : MvPolynomial (Fin ℓ) R) (r : Fin ℓ → R) (i : Fin ℓ),
    (honest Q).msgs r i =
      ∑ x ∈ univ.filter (fun x : Fin ℓ → Bool => ∀ j, j ≤ i → x j = false), aeval (roundPt r x i) Q
  | 0, _, _, i => i.elim0
  | n + 1, Q, r, i => by
    refine Fin.cases ?_ (fun i => ?_) i
    · have hP : ∀ x ∈ (univ : Finset (Fin (n + 1) → Bool)),
          (∀ j, j ≤ 0 → x j = false) ↔ (x 0 = false ∧ True) := fun x _ => by
        simp only [Fin.le_zero_iff, forall_eq, and_true]
      rw [honest_msgs_zero, firstMsg, filter_congr hP, sum_filter_cons_false (fun _ => True),
        filter_true]
      exact sum_congr rfl fun y _ => by rw [roundPt_cons_zero, aeval_cons_X]
    · have hP : ∀ x ∈ (univ : Finset (Fin (n + 1) → Bool)),
          (∀ j, j ≤ i.succ → x j = false) ↔ (x 0 = false ∧ ∀ j, j ≤ i → Fin.tail x j = false) :=
        fun x _ => by
          rw [Fin.forall_fin_succ]
          simp only [Fin.zero_le, true_implies, Fin.succ_le_succ_iff, Fin.tail]
      have hmsg : (honest Q).msgs r i.succ = (honest (fixFirst Q (r 0))).msgs (Fin.tail r) i := by
        rw [← honest_tail, ← SumcheckProver.tail_msgs]
        rfl
      rw [hmsg, honest_msgs_eq, filter_congr hP,
        sum_filter_cons_false (fun y => ∀ j, j ≤ i → y j = false)]
      exact sum_congr rfl fun y _ => by rw [roundPt_cons_succ, aeval_cons_C]

/-- Completeness: if `Q` has degree at most `D` in each variable, the honest prover passes the
round checks for the true claim `∑_x Q(x)` on every challenge path `r`, and the output claim
`Q(r) = v` holds. -/
theorem sumcheck_complete {D : ℕ} :
    ∀ {ℓ : ℕ} {Q : MvPolynomial (Fin ℓ) R}, (∀ i, Q.degreeOf i ≤ D) → ∀ r : Fin ℓ → R,
      RoundChecks D (cubeSum Q) ((honest Q).msgs r) r ∧
        reducedClaim (cubeSum Q) ((honest Q).msgs r) r = eval r Q
  | 0, Q, _, r => ⟨fun i => i.elim0, cubeSum_zero Q r⟩
  | n + 1, Q, hQ, r => by
    have htail : Fin.tail ((honest Q).msgs r) = (honest (fixFirst Q (r 0))).msgs (Fin.tail r) := by
      rw [SumcheckProver.tail_msgs, honest_tail]
    obtain ⟨hc, hv⟩ := sumcheck_complete (Q := fixFirst Q (r 0))
      (fun j => (degreeOf_fixFirst_le Q _ j).trans (hQ _)) (Fin.tail r)
    rw [roundChecks_succ, reducedClaim_succ, honest_msgs_zero, htail, ← cubeSum_succ,
      eval_firstMsg]
    refine ⟨⟨(natDegree_firstMsg_le Q).trans (hQ 0), rfl, hc⟩, ?_⟩
    rw [hv, eval_fixFirst, Fin.cons_self_tail]

/-- Deterministic soundness. Let `S` be a finite sampling set (differences of distinct elements are
non-zero-divisors) with `D < |S|`, and let `Q` have degree at most `D` in each variable. If, on
every challenge path `r ∈ S^ℓ`, the prover `P` passes the round checks for the claim `c` and the
output claim `Q(r) = v` holds, then `c = ∑_x Q(x)`. -/
theorem sumcheck_sound {D : ℕ} {S : Finset R}
    (hS : ∀ a ∈ S, ∀ b ∈ S, a ≠ b → a - b ∈ nonZeroDivisors R) (hcard : D < S.card) :
    ∀ {ℓ : ℕ} {Q : MvPolynomial (Fin ℓ) R}, (∀ i, Q.degreeOf i ≤ D) →
      ∀ {c : R} (P : SumcheckProver R ℓ),
        (∀ r : Fin ℓ → R, (∀ i, r i ∈ S) →
          RoundChecks D c (P.msgs r) r ∧ reducedClaim c (P.msgs r) r = eval r Q) →
        c = cubeSum Q
  | 0, Q, _, c, P, h => by
    have hv := (h Fin.elim0 fun i => i.elim0).2
    rw [reducedClaim_zero] at hv
    rw [hv, cubeSum_zero]
  | n + 1, Q, hQ, c, P, h => by
    obtain ⟨a₀, ha₀⟩ : S.Nonempty := card_pos.mp (by omega)
    set g := P.msgs (fun _ => a₀) 0 with hg_def
    have hg : ∀ r, P.msgs r 0 = g := fun r => P.msgs_zero r _
    have hrest : ∀ a ∈ S, g.eval a = cubeSum (fixFirst Q a) := fun a ha =>
      sumcheck_sound hS hcard (fun j => (degreeOf_fixFirst_le Q a j).trans (hQ _)) (P.tail a)
        fun r hr => by
          obtain ⟨hc, hv⟩ := h (Fin.cons a r) (Fin.forall_fin_succ.mpr ⟨ha, hr⟩)
          rw [roundChecks_succ, hg, SumcheckProver.tail_msgs, Fin.cons_zero, Fin.tail_cons] at hc
          rw [reducedClaim_succ, hg, SumcheckProver.tail_msgs, Fin.cons_zero, Fin.tail_cons,
            ← eval_fixFirst] at hv
          exact ⟨hc.2.2, hv⟩
    obtain ⟨hgdeg, hgsum⟩ := ((h (fun _ => a₀) fun _ => ha₀).1 0)
    rw [← hg_def] at hgdeg hgsum
    have heq : g = firstMsg Q := by
      refine sub_eq_zero.mp (Polynomial.eq_zero_of_eval_eq_zero hS ?_ fun a ha => ?_)
      · exact (Polynomial.natDegree_sub_le _ _).trans_lt (max_lt (hgdeg.trans_lt hcard)
          (((natDegree_firstMsg_le Q).trans (hQ 0)).trans_lt hcard))
      · rw [Polynomial.eval_sub, hrest a ha, eval_firstMsg, sub_self]
    rw [Fin.castSucc_zero, claims, Fin.cons_zero] at hgsum
    rw [← hgsum, heq, cubeSum_succ]

end ProtogaLattice.RoK
