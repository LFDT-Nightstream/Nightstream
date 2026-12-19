import W24ErrorTable

namespace ProtogaLattice.Akita.Fresh24.Moments

namespace Interpolate

abbrev Coeffs := List ℤ

def mulScalar (c : ℤ) (p : Coeffs) := p.map (c * ·)

def plus : Coeffs → Coeffs → Coeffs
  | [], q => q
  | p, [] => p
  | x :: p, y :: q => (x+y) :: plus p q

def mul (p q : Coeffs) : Coeffs :=
  p.foldr (fun x v => plus (mulScalar x q) (0 :: v)) []

def value (p : Coeffs) (x : ℤ) := p.foldr (fun c v => c+x*v) 0

def compose (p q : Coeffs) := p.foldr (fun c v => plus [c] (mul q v)) []

def divide (p : Coeffs) (h : ℤ) : Coeffs :=
  (p.foldr (fun c v => (c+h*(v.headD 0)) :: v) []).drop 1

def step (a : Coeffs) (state : ℤ × Coeffs × Coeffs × Coeffs) (h : ℤ) :
    ℤ × Coeffs × Coeffs × Coeffs :=
  let (d,b,r,s) := state
  let ah := value a h
  let sh := value s h
  (d*ah, mul b [-h,1], plus (mulScalar ah r) (mulScalar sh b),
    divide (plus (mulScalar ah s) (mulScalar (-sh) a)) h)

/-- Generate a candidate majorant of the step at `cut/20` in Akita (293).
Hermite interpolation imposes double zeros below the cut and double contacts with one
above it. The output contains the denominator, numerator and two cofactors. The
`majorant64` and `majorant128` identities verify the inequalities over all nonnegative reals. -/
def hermite (cut : ℤ) (low high : Coeffs) : ℤ × Coeffs × Coeffs × Coeffs :=
  let a := (low ++ low).foldl (fun p l => mul p [cut-20*l,1]) [cut,1]
  let (d,_,r,s) := (0 :: (high ++ high).map (fun h => 20*h-cut)).foldl (step a) (1,[1],[],[1])
  (d, (compose (mul a r) [-cut,20]).dropLast, (compose r [0,-1]).dropLast, mulScalar (-1) s)

end Interpolate

def poly64 : ℤ × List ℤ × List ℤ × List ℤ :=
  eval% Interpolate.hermite 6479 [25,86,185] [504,730,1013]

def poly128 : ℤ × List ℤ × List ℤ × List ℤ :=
  eval% Interpolate.hermite 3379 [23,78] [308]

def evaluate (p : List ℤ) (x : ℝ) := p.foldr (fun c v => (c : ℝ)+x*v) 0

theorem evaluate_sum (p : List ℤ) (x : ℝ) :
    evaluate p x = ∑ i ∈ Finset.range p.length, (p[i]?.getD 0 : ℝ) * x^i := by
  induction p with
  | nil => simp [evaluate]
  | cons c p ih =>
    rw [show evaluate (c :: p) x = c + x*evaluate p x from rfl,
      ih, List.length_cons, Finset.sum_range_succ', Finset.mul_sum]
    simp only [List.getElem?_cons_succ, List.getElem?_cons_zero, Option.getD_some, pow_zero,
      mul_one, pow_succ']
    rw [add_comm]
    exact congrArg (· + _) (Finset.sum_congr rfl fun i _ => by ring)

theorem evaluate_nonneg {p : List ℤ} {x : ℝ} (check : p.all (fun c => decide (0 ≤ c)))
    (hx : 0 ≤ x) : 0 ≤ evaluate p x := by
  induction p with
  | nil => exact le_rfl
  | cons c p ih =>
    simp only [List.all_cons, Bool.and_eq_true, decide_eq_true_eq] at check
    exact add_nonneg (by exact_mod_cast check.1) (mul_nonneg hx (ih check.2))

set_option maxHeartbeats 1000000 in
theorem majorant128 {x : ℝ} (hx : 0 ≤ x) :
    (if 3379 ≤ 20*x then (poly128.1 : ℝ) else 0) ≤ evaluate poly128.2.1 x := by
  split
  · rename_i h
    have eq : evaluate poly128.2.1 x - poly128.1 =
        (20*x - 3379) * (20*x-6160)^2 * evaluate poly128.2.2.2 (20*x-3379) := by
      norm_num [poly128, evaluate]
      ring
    rw [← sub_nonneg, eq]
    exact mul_nonneg (mul_nonneg (sub_nonneg.mpr h) (sq_nonneg _))
      (evaluate_nonneg (by decide) (sub_nonneg.mpr h))
  · rename_i h
    have eq : evaluate poly128.2.1 x =
        20*x * (20*x-460)^2 * (20*x-1560)^2 * evaluate poly128.2.2.1 (3379-20*x) := by
      norm_num [poly128, evaluate]
      ring
    rw [eq]
    exact mul_nonneg (by positivity) (evaluate_nonneg (by decide) (by linarith))

set_option maxHeartbeats 2000000 in
theorem majorant64 {x : ℝ} (hx : 0 ≤ x) :
    (if 6479 ≤ 20*x then (poly64.1 : ℝ) else 0) ≤ evaluate poly64.2.1 x := by
  split
  · rename_i h
    have eq : evaluate poly64.2.1 x - poly64.1 =
        (20*x - 6479) * (20*x-10080)^2 * (20*x-14600)^2 * (20*x-20260)^2 *
          evaluate poly64.2.2.2 (20*x-6479) := by
      norm_num [poly64, evaluate]
      ring
    rw [← sub_nonneg, eq]
    have pos := sub_nonneg.mpr h
    exact mul_nonneg (by positivity) (evaluate_nonneg (by decide) pos)
  · rename_i h
    have eq : evaluate poly64.2.1 x =
        20*x * (20*x-500)^2 * (20*x-1720)^2 * (20*x-3700)^2 *
          evaluate poly64.2.2.1 (6479-20*x) := by
      norm_num [poly64, evaluate]
      ring
    rw [eq]
    exact mul_nonneg (by positivity) (evaluate_nonneg (by decide) (by linarith))

end ProtogaLattice.Akita.Fresh24.Moments
