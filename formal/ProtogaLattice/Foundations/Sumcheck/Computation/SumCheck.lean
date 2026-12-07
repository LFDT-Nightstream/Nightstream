import ProtogaLattice.Foundations.Polynomials.Computation.UPoly
import ProtogaLattice.Foundations.Sumcheck.Protocol
import Mathlib.Data.List.GetD

/-!
# The sumcheck protocol, executable

Paper: Appendix C.2, step 2 of Π_NC (`SumCheck(0; Q)`, line 1019) of
`docs/ProtogaLattice-Lattice-based-Algebraic-Folding_2026-1317.md`. The spec is `Foundations.Sumcheck.Protocol`:
the honest prover `honest Q` of an `MvPolynomial`, and the verifier's `RoundChecks` and
`reducedClaim`. Here every function is computable, over any commutative ring `R`.

The polynomial. `VPoly R n` is a polynomial in `n` variables built from constants and multilinear
extensions of tables `T : {0,1}^n → R` by `+` and `·`. A table denotes
`tabPoly T = ∑_x T(x) ∏_j (X_j if x_j, else 1 − X_j)`, and `toMv` gives the `MvPolynomial`.

The prover. `prover e` follows `honest`'s recursion. Round 0 sends `firstMsg e`, the sum over
`y ∈ {0,1}^{n−1}` of `line y e`, the polynomial `X ↦ e(X, y)` as a coefficient list: a table
contributes `T(0, y) + X (T(1, y) − T(0, y))`. Later rounds recurse on `fold a e`, which fixes the
first variable to the challenge `a`: a table becomes `y ↦ (1 − a) T(0, y) + a T(1, y)`, computed
once into an array (`withCubeTab`), so a later round reads it in constant time.

* `toMv_fold`: `fold a e` denotes `fixFirst (toMv e) a`.
* `toPoly_line`, `toPoly_firstMsg`: the messages denote the spec's.
* `toSpec_prover`: the executable prover denotes `honest (toMv e)`, round by round, on every
  challenge path.

The verifier. A message is a `UPoly`. `degLe D p` checks that every coefficient past `D` is zero,
which is `natDegree ≤ D` (`degLe_iff`) whatever the list's length. `roundChecksC` and
`reducedClaimC` are `RoundChecks` and `reducedClaim` on the denoted polynomials
(`roundChecksC_iff`, `reducedClaimC_eq`). `prover_complete` transfers `sumcheck_complete`.
-/

namespace ProtogaLattice.Exec

open MvPolynomial Finset ProtogaLattice.RoK

universe u v

/-! ## Sums over the cube -/

/-- `∑_{x ∈ {0,1}^n} f(x)`, split on the first coordinate. -/
def sumCube {α : Type*} [Add α] : (n : ℕ) → ((Fin n → Bool) → α) → α
  | 0, f => f Fin.elim0
  | n + 1, f => sumCube n (fun y => f (Fin.cons false y)) + sumCube n fun y => f (Fin.cons true y)

/-- A map that preserves `+` carries `sumCube` to the `Finset` sum. -/
theorem map_sumCube {α M : Type*} [Add α] [AddCommMonoid M] (φ : α → M)
    (hφ : ∀ a b, φ (a + b) = φ a + φ b) : ∀ (n : ℕ) (f : (Fin n → Bool) → α),
      φ (sumCube n f) = ∑ x, φ (f x)
  | 0, f => by
    rw [sumCube, Fintype.sum_unique]
    exact congrArg (fun x => φ (f x)) (Subsingleton.elim _ _)
  | n + 1, f => by
    rw [sumCube, hφ, map_sumCube φ hφ n, map_sumCube φ hφ n,
      ← (Fin.consEquiv fun _ => Bool).sum_comp, Fintype.sum_prod_type, Fintype.sum_bool, add_comm]
    rfl

theorem sumCube_eq {M : Type*} [AddCommMonoid M] (n : ℕ) (f : (Fin n → Bool) → M) :
    sumCube n f = ∑ x, f x :=
  map_sumCube id (fun _ _ => rfl) n f

/-! ## Tables on the cube -/

/-- The binary order of `{0,1}^n`: `x ↦ ∑_s x_s 2^s` (`val_binEquiv`), v1's `idx` and `pos`. -/
def binEquiv (n : ℕ) : (Fin n → Bool) ≃ Fin (2 ^ n) :=
  (Equiv.arrowCongr (Equiv.refl (Fin n)) finTwoEquiv.symm).trans finFunctionFinEquiv

theorem val_binEquiv (n : ℕ) (x : Fin n → Bool) :
    (binEquiv n x : ℕ) = ∑ s, if x s then 2 ^ (s : ℕ) else 0 := by
  rw [binEquiv, Equiv.trans_apply, finFunctionFinEquiv_apply]
  refine sum_congr rfl fun s _ => ?_
  cases h : x s <;> simp [Equiv.arrowCongr_apply, finTwoEquiv, h]

/-- A table on `{0,1}^n` stored as an array in the binary order. -/
def cubeFn {α : Type u} {n : ℕ} (a : Array α) (h : a.size = 2 ^ n) (x : Fin n → Bool) : α :=
  a[(binEquiv n x).val]'(by rw [h]; exact (binEquiv n x).isLt)

theorem cubeFn_ofFn {α : Type u} {n : ℕ} (T : (Fin n → Bool) → α) :
    cubeFn (Array.ofFn fun i => T ((binEquiv n).symm i)) Array.size_ofFn = T := by
  funext x
  simp [cubeFn]

/-- `k T`. Compiled code hands `k` the table `T` computed once, as an array (`withCubeTabImpl`);
as a closure, `T`'s entries would be recomputed at every read (`Foundations.Polynomials.Computation.Tabulate`). -/
def withCubeTab {α : Type u} {γ : Sort v} {n : ℕ} (T : (Fin n → Bool) → α)
    (k : ((Fin n → Bool) → α) → γ) : γ :=
  k T

/-- `k` applied to `T` tabulated. -/
def withCubeTabImpl {α : Type u} {γ : Sort v} {n : ℕ} (T : (Fin n → Bool) → α)
    (k : ((Fin n → Bool) → α) → γ) : γ :=
  k (cubeFn (Array.ofFn fun i => T ((binEquiv n).symm i)) Array.size_ofFn)

@[csimp] theorem withCubeTab_eq : @withCubeTab = @withCubeTabImpl := by
  funext α γ n T k
  rw [withCubeTab, withCubeTabImpl, cubeFn_ofFn]

/-- An executable sumcheck prover: round `i`'s message, a coefficient list, from the challenges
`r_0, …, r_{i−1}`. -/
abbrev SumcheckProverC (R : Type u) (ℓ : ℕ) : Type u :=
  (i : Fin ℓ) → (Fin i → R) → UPoly R

/-! ## Polynomials from tables -/

/-- A polynomial in `n` variables: constants and multilinear extensions of tables on `{0,1}^n`,
combined by `+` and `·`. -/
inductive VPoly (R : Type u) (n : ℕ) : Type u where
  | const : R → VPoly R n
  | tab : ((Fin n → Bool) → R) → VPoly R n
  | add : VPoly R n → VPoly R n → VPoly R n
  | mul : VPoly R n → VPoly R n → VPoly R n

namespace VPoly

variable {R : Type u} [CommRing R]

/-- The multilinear extension of `T`: `∑_x T(x) ∏_j (X_j if x_j, else 1 − X_j)`. -/
noncomputable def tabPoly {n : ℕ} (T : (Fin n → Bool) → R) : MvPolynomial (Fin n) R :=
  ∑ x, C (T x) * ∏ j, (if x j then X j else 1 - X j)

/-- The polynomial that `e` denotes. -/
noncomputable def toMv {n : ℕ} : VPoly R n → MvPolynomial (Fin n) R
  | const c => C c
  | tab T => tabPoly T
  | add e f => toMv e + toMv f
  | mul e f => toMv e * toMv f

@[simp] theorem toMv_const {n : ℕ} (c : R) : toMv (const c : VPoly R n) = C c :=
  rfl

@[simp] theorem toMv_tab {n : ℕ} (T : (Fin n → Bool) → R) : toMv (tab T) = tabPoly T :=
  rfl

@[simp] theorem toMv_add {n : ℕ} (e f : VPoly R n) : toMv (add e f) = toMv e + toMv f :=
  rfl

@[simp] theorem toMv_mul {n : ℕ} (e f : VPoly R n) : toMv (mul e f) = toMv e * toMv f :=
  rfl

/-- `∏_j (z_j if x_j, else 1 − z_j)`, the weight of the cube point `x` at `z`. -/
def weight {n : ℕ} (x : Fin n → Bool) (z : Fin n → R) : R :=
  ∏ j, if x j then z j else 1 - z j

/-- The value of `e` at `z ∈ R^n`. -/
def evalAt {n : ℕ} (z : Fin n → R) : VPoly R n → R
  | const c => c
  | tab T => sumCube n fun x => T x * weight x z
  | add e f => evalAt z e + evalAt z f
  | mul e f => evalAt z e * evalAt z f

/-- `e` with its first variable fixed to `a`. -/
def fold {n : ℕ} (a : R) : VPoly R (n + 1) → VPoly R n
  | const c => const c
  | tab T => withCubeTab (fun y => (1 - a) * T (Fin.cons false y) + a * T (Fin.cons true y)) tab
  | add e f => add (fold a e) (fold a f)
  | mul e f => mul (fold a e) (fold a f)

/-- `X ↦ e(X, y)` as a coefficient list. -/
def line {n : ℕ} (y : Fin n → Bool) : VPoly R (n + 1) → UPoly R
  | const c => UPoly.C c
  | tab T => ⟨[T (Fin.cons false y), T (Fin.cons true y) - T (Fin.cons false y)]⟩
  | add e f => line y e + line y f
  | mul e f => line y e * line y f

/-- The first message `X ↦ ∑_{y ∈ {0,1}^{n}} e(X, y)`. -/
def firstMsg {n : ℕ} (e : VPoly R (n + 1)) : UPoly R :=
  sumCube n fun y => line y e

/-- The sumcheck prover for `e`: round `i` sends `X ↦ ∑_x e(r_0, …, r_{i−1}, X, x)`. -/
def prover : {n : ℕ} → VPoly R n → SumcheckProverC R n
  | 0, _, i, _ => i.elim0
  | _ + 1, e, ⟨0, _⟩, _ => firstMsg e
  | _ + 1, e, ⟨i + 1, h⟩, pre =>
    prover (fold (pre 0) e) ⟨i, Nat.lt_of_succ_lt_succ h⟩ (Fin.tail pre)

/-! ## The denoted polynomials -/

theorem aeval_tabPoly {A : Type*} [CommRing A] [Algebra R A] {n : ℕ} (φ : Fin n → A)
    (T : (Fin n → Bool) → R) :
    aeval φ (tabPoly T) = ∑ x, algebraMap R A (T x) * ∏ j, (if x j then φ j else 1 - φ j) := by
  simp only [tabPoly, map_sum, map_mul, aeval_C, map_prod, apply_ite (aeval φ), aeval_X, map_sub,
    map_one]

theorem aeval_cons_tabPoly {A : Type*} [CommRing A] [Algebra R A] {n : ℕ} (ψ : A)
    (φ : Fin n → A) (T : (Fin (n + 1) → Bool) → R) :
    aeval (Fin.cons ψ φ : Fin (n + 1) → A) (tabPoly T) =
      ∑ y, (algebraMap R A (T (Fin.cons false y)) * (1 - ψ) +
        algebraMap R A (T (Fin.cons true y)) * ψ) * ∏ j, (if y j then φ j else 1 - φ j) := by
  have hcons : ∀ b (y : Fin n → Bool), (Fin.consEquiv fun _ => Bool) (b, y) = Fin.cons b y :=
    fun _ _ => rfl
  rw [aeval_tabPoly, ← (Fin.consEquiv fun _ => Bool).sum_comp, Fintype.sum_prod_type,
    Fintype.sum_bool, ← sum_add_distrib]
  refine sum_congr rfl fun y _ => ?_
  simp only [hcons, Fin.prod_univ_succ, Fin.cons_zero, Fin.cons_succ, ite_true,
    Bool.false_eq_true, ite_false]
  ring

theorem eval_toMv {n : ℕ} (z : Fin n → R) : ∀ e : VPoly R n, eval z (toMv e) = evalAt z e
  | const c => eval_C c
  | tab T => by
    rw [toMv, evalAt, sumCube_eq]
    simp only [tabPoly, weight, map_sum, map_mul, eval_C, map_prod, apply_ite (eval z), eval_X,
      map_sub, map_one]
  | add e f => by rw [toMv, evalAt, map_add, eval_toMv z e, eval_toMv z f]
  | mul e f => by rw [toMv, evalAt, map_mul, eval_toMv z e, eval_toMv z f]

/-- `fixFirst Q a` substitutes `X_0 ↦ a` and `X_{j+1} ↦ X_j`. -/
theorem fixFirst_eq_aeval {n : ℕ} (Q : MvPolynomial (Fin (n + 1)) R) (a : R) :
    fixFirst Q a = aeval (Fin.cons (C a) X : Fin (n + 1) → MvPolynomial (Fin n) R) Q := by
  rw [aeval_cons, aeval_X_left]
  show _ = Polynomial.eval (C a) (Polynomial.map (RingHom.id _) (finSuccEquiv R n Q))
  rw [Polynomial.map_id]
  rfl

theorem toMv_fold {n : ℕ} (a : R) : ∀ e : VPoly R (n + 1), toMv (fold a e) = fixFirst (toMv e) a
  | const c => by
    rw [fold, toMv, toMv, fixFirst_eq_aeval, aeval_C]
    rfl
  | tab T => by
    rw [fold, withCubeTab, toMv, toMv, fixFirst_eq_aeval, aeval_cons_tabPoly, tabPoly]
    refine sum_congr rfl fun y _ => ?_
    rw [MvPolynomial.algebraMap_eq, map_add, map_mul, map_mul, map_sub, map_one]
    ring
  | add e f => by
    rw [fold, toMv, toMv, toMv_fold a e, toMv_fold a f, fixFirst_eq_aeval, fixFirst_eq_aeval,
      fixFirst_eq_aeval, map_add]
  | mul e f => by
    rw [fold, toMv, toMv, toMv_fold a e, toMv_fold a f, fixFirst_eq_aeval, fixFirst_eq_aeval,
      fixFirst_eq_aeval, map_mul]

theorem prod_cube_eq {n : ℕ} (x y : Fin n → Bool) :
    (∏ j, if x j then (Polynomial.C (cube y j) : Polynomial R) else 1 - Polynomial.C (cube y j)) =
      if x = y then 1 else 0 := by
  have h : ∀ j, (if x j then (Polynomial.C (cube y j) : Polynomial R)
      else 1 - Polynomial.C (cube y j)) = if x j = y j then 1 else 0 := fun j => by
    simp only [cube]
    cases x j <;> cases y j <;> simp
  simp only [h, prod_boole, mem_univ, true_implies, funext_iff]

theorem toPoly_line {n : ℕ} (y : Fin n → Bool) : ∀ e : VPoly R (n + 1),
    (line y e).toPoly =
      aeval (Fin.cons Polynomial.X fun j => Polynomial.C (cube y j) : Fin (n + 1) → Polynomial R)
        (toMv e)
  | const c => by
    rw [line, UPoly.toPoly_C, toMv, aeval_C]
    rfl
  | tab T => by
    rw [line, toMv, aeval_cons_tabPoly]
    simp only [prod_cube_eq, mul_ite, mul_one, mul_zero, sum_ite_eq', mem_univ, ite_true,
      Polynomial.algebraMap_eq, UPoly.toPoly_cons, UPoly.toPoly_nil, map_sub]
    ring
  | add e f => by rw [line, UPoly.toPoly_add, toPoly_line y e, toPoly_line y f, toMv, map_add]
  | mul e f => by rw [line, UPoly.toPoly_mul, toPoly_line y e, toPoly_line y f, toMv, map_mul]

theorem toPoly_firstMsg {n : ℕ} (e : VPoly R (n + 1)) :
    (firstMsg e).toPoly = RoK.firstMsg (toMv e) := by
  rw [firstMsg, map_sumCube UPoly.toPoly UPoly.toPoly_add, RoK.firstMsg]
  exact sum_congr rfl fun y _ => by rw [toPoly_line, aeval_cons_X]

theorem toPoly_prover : ∀ {n : ℕ} (e : VPoly R n) (i : Fin n) (pre : Fin i → R),
    (prover e i pre).toPoly = honest (toMv e) i pre
  | 0, _, i, _ => i.elim0
  | _ + 1, e, ⟨0, _⟩, _ => toPoly_firstMsg e
  | _ + 1, e, ⟨i + 1, h⟩, pre => by
    show (prover (fold (pre 0) e) ⟨i, Nat.lt_of_succ_lt_succ h⟩ (Fin.tail pre)).toPoly =
      honest (fixFirst (toMv e) (pre 0)) ⟨i, Nat.lt_of_succ_lt_succ h⟩ (Fin.tail pre)
    rw [toPoly_prover, toMv_fold]

end VPoly

/-! ## Provers and the verifier -/

variable {R : Type u} [CommRing R]

namespace SumcheckProverC

/-- The messages on the challenge path `r`. -/
def msgs {ℓ : ℕ} (P : SumcheckProverC R ℓ) (r : Fin ℓ → R) : Fin ℓ → UPoly R :=
  fun i => P i (Fin.take i i.isLt.le r)

/-- The spec's prover that `P` denotes. -/
noncomputable def toSpec {ℓ : ℕ} (P : SumcheckProverC R ℓ) : SumcheckProver R ℓ :=
  fun i pre => (P i pre).toPoly

theorem toSpec_msgs {ℓ : ℕ} (P : SumcheckProverC R ℓ) (r : Fin ℓ → R) :
    P.toSpec.msgs r = fun i => (P.msgs r i).toPoly :=
  rfl

end SumcheckProverC

/-- The executable prover denotes the spec's honest prover. -/
theorem toSpec_prover {n : ℕ} (e : VPoly R n) :
    SumcheckProverC.toSpec (VPoly.prover e) = honest (VPoly.toMv e) :=
  funext fun i => funext fun pre => VPoly.toPoly_prover e i pre

/-- The verifier's running claims: `c_0 = c` and `c_{i+1} = g_i(r_i)`. -/
def claimsC {ℓ : ℕ} (c : R) (g : Fin ℓ → UPoly R) (r : Fin ℓ → R) : Fin (ℓ + 1) → R :=
  Fin.cons c fun i => (g i).eval (r i)

theorem claimsC_eq {ℓ : ℕ} (c : R) (g : Fin ℓ → UPoly R) (r : Fin ℓ → R) :
    claimsC c g r = claims c (fun i => (g i).toPoly) r := by
  simp only [claimsC, claims, UPoly.eval_toPoly]

/-- The verifier's output `v = c_ℓ`. -/
def reducedClaimC {ℓ : ℕ} (c : R) (g : Fin ℓ → UPoly R) (r : Fin ℓ → R) : R :=
  claimsC c g r (Fin.last ℓ)

theorem reducedClaimC_eq {ℓ : ℕ} (c : R) (g : Fin ℓ → UPoly R) (r : Fin ℓ → R) :
    reducedClaimC c g r = reducedClaim c (fun i => (g i).toPoly) r := by
  rw [reducedClaimC, reducedClaim, claimsC_eq]

variable [DecidableEq R]

/-- `deg p ≤ D`: every coefficient past `D` is zero. -/
def degLe (D : ℕ) (p : UPoly R) : Bool :=
  decide (∀ k : Fin p.coeffs.length, D < k.val → p.coeffs[k] = 0)

theorem degLe_iff (D : ℕ) (p : UPoly R) : degLe D p = true ↔ p.toPoly.natDegree ≤ D := by
  rw [degLe, decide_eq_true_iff, Polynomial.natDegree_le_iff_coeff_eq_zero]
  constructor
  · intro h k hk
    rw [UPoly.coeff_toPoly, UPoly.coeff]
    by_cases hl : k < p.coeffs.length
    · rw [List.getD_eq_getElem _ _ hl]
      exact h ⟨k, hl⟩ hk
    · rw [List.getD_eq_default _ _ (by omega)]
  · intro h k hk
    have hk' := h k hk
    rwa [UPoly.coeff_toPoly, UPoly.coeff, List.getD_eq_getElem _ _ k.isLt] at hk'

/-- The round checks: `deg g_i ≤ D` and `g_i(0) + g_i(1) = c_i`. -/
def roundChecksC (D : ℕ) {ℓ : ℕ} (c : R) (g : Fin ℓ → UPoly R) (r : Fin ℓ → R) : Bool :=
  decide (∀ i : Fin ℓ, degLe D (g i) = true ∧
    (g i).eval 0 + (g i).eval 1 = claimsC c g r i.castSucc)

theorem roundChecksC_iff (D : ℕ) {ℓ : ℕ} (c : R) (g : Fin ℓ → UPoly R) (r : Fin ℓ → R) :
    roundChecksC D c g r = true ↔ RoundChecks D c (fun i => (g i).toPoly) r := by
  simp only [roundChecksC, decide_eq_true_iff, RoundChecks, degLe_iff, UPoly.eval_toPoly,
    claimsC_eq]

/-- Completeness of the executable pair, by `sumcheck_complete`: if `e` has degree at most `D` in
each variable, the executable prover passes the executable round checks for the true claim on
every challenge path, and the output claim is `e(r)`. -/
theorem prover_complete {D n : ℕ} {e : VPoly R n} (hD : ∀ i, (VPoly.toMv e).degreeOf i ≤ D)
    (r : Fin n → R) :
    roundChecksC D (cubeSum (VPoly.toMv e)) ((VPoly.prover e).msgs r) r = true ∧
      reducedClaimC (cubeSum (VPoly.toMv e)) ((VPoly.prover e).msgs r) r = VPoly.evalAt r e := by
  have h := sumcheck_complete hD r
  rw [← toSpec_prover, SumcheckProverC.toSpec_msgs] at h
  rw [roundChecksC_iff, reducedClaimC_eq, ← VPoly.eval_toMv]
  exact h

end ProtogaLattice.Exec
