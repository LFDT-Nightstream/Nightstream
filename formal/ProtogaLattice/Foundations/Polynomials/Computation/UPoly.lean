import Mathlib.Algebra.Polynomial.Coeff
import Mathlib.Algebra.Polynomial.Eval.Defs

/-!
# Dense univariate polynomials as coefficient lists

`UPoly R` is a computable polynomial over a commutative semiring: its list of coefficients,
constant first. The operations act on the lists:

* `p + q` adds coefficientwise, padding the shorter list with zeros;
* `p * q` multiplies by `(a + X p') q = a q + X (p' q)`;
* `a • p` scales every coefficient;
* `C a` is the constant `a`, `sum`, `prod` and `pow` fold `+` and `*` over lists;
* `eval x p` is Horner's rule and `coeff p n` reads entry `n` (`0` past the end).

`toPoly` maps a list `[a_0, …, a_k]` to Mathlib's `∑_n a_n X^n`, and it carries each operation
to Mathlib's (`toPoly_add`, `toPoly_mul`, `toPoly_smul`, `toPoly_C`, `toPoly_sum`, `toPoly_prod`,
`toPoly_pow`, `eval_toPoly`, `coeff_toPoly`). Trailing zeros are allowed, so `toPoly` is not
injective: two lists are the same polynomial when their images are equal.
-/

namespace ProtogaLattice.Exec

/-- A univariate polynomial as its coefficient list, constant first. -/
structure UPoly (R : Type*) where
  coeffs : List R

namespace UPoly

variable {R : Type*} [CommSemiring R]

/-- Coefficientwise sum of two coefficient lists. -/
def addCoeffs : List R → List R → List R
  | [], q => q
  | a :: p, [] => a :: p
  | a :: p, b :: q => (a + b) :: addCoeffs p q

/-- Product of two coefficient lists, by `(a + X p) q = a q + X (p q)`. -/
def mulCoeffs : List R → List R → List R
  | [], _ => []
  | a :: p, q => addCoeffs (q.map (a * ·)) (0 :: mulCoeffs p q)

instance : Zero (UPoly R) := ⟨⟨[]⟩⟩
instance : Add (UPoly R) := ⟨fun p q => ⟨addCoeffs p.coeffs q.coeffs⟩⟩
instance : Mul (UPoly R) := ⟨fun p q => ⟨mulCoeffs p.coeffs q.coeffs⟩⟩
instance : SMul R (UPoly R) := ⟨fun a p => ⟨p.coeffs.map (a * ·)⟩⟩

/-- The constant polynomial `a`. -/
def C (a : R) : UPoly R := ⟨[a]⟩

instance : One (UPoly R) := ⟨C 1⟩

/-- `∑_j p_j`. -/
def sum (ps : List (UPoly R)) : UPoly R := ps.foldr (· + ·) 0

/-- `∏_j p_j`. -/
def prod (ps : List (UPoly R)) : UPoly R := ps.foldr (· * ·) 1

/-- `p^k`. -/
def pow (p : UPoly R) (k : ℕ) : UPoly R := prod (List.replicate k p)

/-- `p(x)` by Horner's rule. -/
def eval (x : R) (p : UPoly R) : R := p.coeffs.foldr (fun a acc => a + x * acc) 0

/-- The coefficient of `X^n`. -/
def coeff (p : UPoly R) (n : ℕ) : R := p.coeffs.getD n 0

/-- The Mathlib polynomial `∑_n p_n X^n`. -/
noncomputable def toPoly (p : UPoly R) : Polynomial R :=
  p.coeffs.foldr (fun a acc => Polynomial.C a + Polynomial.X * acc) 0

@[simp] theorem toPoly_nil : toPoly (⟨[]⟩ : UPoly R) = 0 := rfl

@[simp] theorem toPoly_cons (a : R) (p : List R) :
    toPoly ⟨a :: p⟩ = Polynomial.C a + Polynomial.X * toPoly ⟨p⟩ := rfl

@[simp] theorem toPoly_zero : toPoly (0 : UPoly R) = 0 := rfl

theorem toPoly_addCoeffs (p q : List R) :
    toPoly ⟨addCoeffs p q⟩ = toPoly ⟨p⟩ + toPoly ⟨q⟩ := by
  induction p generalizing q with
  | nil => simp [addCoeffs]
  | cons a p ih =>
    cases q with
    | nil => simp [addCoeffs]
    | cons b q =>
      simp only [addCoeffs, toPoly_cons, ih, map_add]
      ring

@[simp] theorem toPoly_add (p q : UPoly R) : toPoly (p + q) = toPoly p + toPoly q :=
  toPoly_addCoeffs p.coeffs q.coeffs

theorem toPoly_map_mul (a : R) (p : List R) :
    toPoly ⟨p.map (a * ·)⟩ = Polynomial.C a * toPoly ⟨p⟩ := by
  induction p with
  | nil => simp
  | cons b p ih =>
    simp only [List.map_cons, toPoly_cons, ih, map_mul]
    ring

@[simp] theorem toPoly_smul (a : R) (p : UPoly R) :
    toPoly (a • p) = Polynomial.C a * toPoly p :=
  toPoly_map_mul a p.coeffs

theorem toPoly_mulCoeffs (p q : List R) :
    toPoly ⟨mulCoeffs p q⟩ = toPoly ⟨p⟩ * toPoly ⟨q⟩ := by
  induction p with
  | nil => simp [mulCoeffs]
  | cons a p ih =>
    simp only [mulCoeffs, toPoly_addCoeffs, toPoly_map_mul, toPoly_cons, ih, map_zero]
    ring

@[simp] theorem toPoly_mul (p q : UPoly R) : toPoly (p * q) = toPoly p * toPoly q :=
  toPoly_mulCoeffs p.coeffs q.coeffs

@[simp] theorem toPoly_C (a : R) : toPoly (C a) = Polynomial.C a := by
  simp [C]

@[simp] theorem toPoly_one : toPoly (1 : UPoly R) = 1 := by
  rw [show (1 : UPoly R) = C 1 from rfl, toPoly_C, map_one]

theorem toPoly_sum (ps : List (UPoly R)) : toPoly (sum ps) = (ps.map toPoly).sum := by
  induction ps with
  | nil => rfl
  | cons p ps ih => simp [sum, ← ih]

theorem toPoly_prod (ps : List (UPoly R)) : toPoly (prod ps) = (ps.map toPoly).prod := by
  induction ps with
  | nil => exact toPoly_one
  | cons p ps ih => simp [prod, ← ih]

theorem toPoly_pow (p : UPoly R) (k : ℕ) : toPoly (pow p k) = toPoly p ^ k := by
  simp [pow, toPoly_prod, List.map_replicate, List.prod_replicate]

theorem eval_toPoly (x : R) (p : UPoly R) : (toPoly p).eval x = p.eval x := by
  obtain ⟨l⟩ := p
  induction l with
  | nil => simp [eval]
  | cons a l ih =>
    simp only [toPoly_cons, Polynomial.eval_add, Polynomial.eval_C, Polynomial.eval_mul,
      Polynomial.eval_X, ih]
    rfl

theorem coeff_toPoly (p : UPoly R) (n : ℕ) : (toPoly p).coeff n = p.coeff n := by
  obtain ⟨l⟩ := p
  induction l generalizing n with
  | nil => simp [coeff]
  | cons a l ih =>
    cases n with
    | zero => simp [coeff]
    | succ n =>
      rw [toPoly_cons, Polynomial.coeff_add, Polynomial.coeff_C_succ, Polynomial.coeff_X_mul,
        zero_add, ih]
      rfl

end UPoly

end ProtogaLattice.Exec
