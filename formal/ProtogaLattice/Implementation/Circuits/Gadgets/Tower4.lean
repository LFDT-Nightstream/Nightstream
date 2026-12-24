import ProtogaLattice.Implementation.Circuits.Gadgets.Gadgets
import ProtogaLattice.Foundations.Field.Fq4.Field
import ProtogaLattice.Foundations.Polynomials.Computation.UPoly

/-!
# Arithmetic in `K = F_{q^2}[v]/(v² − u)` as formal circuits

Roadmap of variant R, unit U2. The compiled accumulation verifier
(`Spec.Accumulation.Hash.Compiled`) adds, multiplies and compares elements of a field `K` of
degree 4 over `F_q`, and never divides. In a circuit `K` is `Exec.Fq4`.

* `KLin`: an element of `K` as two elements of `E` (`ELin`), four linear forms on the basis
  `1, u, v, u v`. Sums, differences, products with a constant of `F_q` and the embeddings of
  `F_q` and `E` are linear and take no row.
* `kMulFC r x y`: the product, in 7 columns and 7 rows. `K` is `F_q[v]/(v⁴ − r)`, so with
  `x = X(v)` and `y = Y(v)` of degree 3 the product is `X Y = C` of degree 6 reduced by
  `v⁴ = r`. Columns `n, …, n + 3` hold the product's coordinates and `n + 4, n + 5, n + 6` the
  coefficients `c₄, c₅, c₆` of `C`. Row `t`, for `t = 0, …, 5`, is `X(t) · Y(t) = C(t)`, and the
  last row is `x₃ · y₃ = c₆`. Seven values determine `C`, since `0, …, 5` are distinct modulo a
  prime `q > 5` (`cubic_solve`). The product has bilinear rank 7 over `F_q`, so no gadget of
  one product a row takes fewer rows.
* `kScaleFC e x`: `e · x` for a form `e` of `F_q`, 4 columns and 4 rows.
* `kEScaleFC r e x`: `e · x` for `e` in `E`, two products in `E`, 6 columns and 6 rows.
* `kEqFC x y`: `x = y`, 4 rows and no column.
* `kHornerFC r x as`: `UPoly.eval` at `x` of the coefficients `as`, constant first, by Horner's
  rule, `k − 1` products for `k` coefficients.
-/

namespace ProtogaLattice.Exec.Circuit

open Fin.CommRing

variable {q : ℕ} [NeZero q]

/-- An element of `K` as two elements of `E`. -/
structure KLin (q : ℕ) where
  lo : ELin q
  hi : ELin q

namespace KLin

/-- The element's value at `env`. -/
def eval {r : ℕ} (x : KLin q) (env : Env q) : Fq4 q r :=
  ⟨x.lo.eval env, x.hi.eval env⟩

/-- The sum, with no row. -/
def add (x y : KLin q) : KLin q :=
  ⟨x.lo.add y.lo, x.hi.add y.hi⟩

/-- The difference, with no row. -/
def sub (x y : KLin q) : KLin q :=
  ⟨x.lo.sub y.lo, x.hi.sub y.hi⟩

/-- The constant `0`. -/
def zero : KLin q :=
  ⟨ELin.zero, ELin.zero⟩

/-- The constant `1`. -/
def one : KLin q :=
  ⟨ELin.one, ELin.zero⟩

/-- An element of `E` in `K`, with no row. -/
def ofE (x : ELin q) : KLin q :=
  ⟨x, ELin.zero⟩

/-- An element of `F_q` in `K`, with no row. -/
def ofBase (f : Lin q) : KLin q :=
  ⟨⟨f, 0⟩, ELin.zero⟩

/-- The product with the constant `a` of `F_q`, with no row. -/
def smul (a : Fin q) (x : KLin q) : KLin q :=
  ⟨⟨Lin.smul a x.lo.re, Lin.smul a x.lo.im⟩, ⟨Lin.smul a x.hi.re, Lin.smul a x.hi.im⟩⟩

/-- All four forms depend only on the columns below `n`. -/
def DependsBelow (x : KLin q) (n : ℕ) : Prop :=
  x.lo.DependsBelow n ∧ x.hi.DependsBelow n

variable {r : ℕ} (env : Env q)

theorem eval_add (x y : KLin q) : ((add x y).eval env : Fq4 q r) = x.eval env + y.eval env := by
  simp only [eval, add, ELin.eval_add]
  rfl

theorem eval_sub (x y : KLin q) : ((sub x y).eval env : Fq4 q r) = x.eval env - y.eval env := by
  simp only [eval, sub, ELin.eval_sub]
  rfl

theorem eval_zero : ((zero : KLin q).eval env : Fq4 q r) = 0 := by
  simp only [eval, zero, ELin.eval_zero]
  rfl

theorem eval_one : ((one : KLin q).eval env : Fq4 q r) = 1 := by
  simp only [eval, one, ELin.eval_one, ELin.eval_zero]
  rfl

theorem eval_ofE (x : ELin q) : ((ofE x).eval env : Fq4 q r) = Fq4.ofE (x.eval env) := by
  simp only [eval, ofE, ELin.eval_zero]
  rfl

theorem eval_ofBase (f : Lin q) :
    ((ofBase f).eval env : Fq4 q r) = Fq4.ofE (Fq2.ofBase (f.eval env)) := by
  simp only [eval, ofBase, ELin.eval, Lin.eval_zero]
  rfl

theorem eval_smul (a : Fin q) (x : KLin q) :
    ((smul a x).eval env : Fq4 q r) = Fq4.scale a (x.eval env) := by
  simp only [eval, smul, ELin.eval, Lin.eval_smul, Fq4.scale]

theorem DependsBelow.mono {x : KLin q} {n m : ℕ} (h : x.DependsBelow n) (hm : n ≤ m) :
    x.DependsBelow m :=
  ⟨h.1.mono hm, h.2.mono hm⟩

theorem DependsBelow.add {x y : KLin q} {n : ℕ} (hx : x.DependsBelow n) (hy : y.DependsBelow n) :
    (add x y).DependsBelow n :=
  ⟨hx.1.add hy.1, hx.2.add hy.2⟩

theorem DependsBelow.sub {x y : KLin q} {n : ℕ} (hx : x.DependsBelow n) (hy : y.DependsBelow n) :
    (sub x y).DependsBelow n :=
  ⟨hx.1.sub hy.1, hx.2.sub hy.2⟩

theorem DependsBelow.smul {x : KLin q} {n : ℕ} (a : Fin q) (hx : x.DependsBelow n) :
    (smul a x).DependsBelow n :=
  ⟨⟨hx.1.1.smul a, hx.1.2.smul a⟩, ⟨hx.2.1.smul a, hx.2.2.smul a⟩⟩

theorem dependsBelow_zero (n : ℕ) : (zero : KLin q).DependsBelow n :=
  ⟨ELin.dependsBelow_zero n, ELin.dependsBelow_zero n⟩

theorem dependsBelow_one (n : ℕ) : (one : KLin q).DependsBelow n :=
  ⟨ELin.dependsBelow_one n, ELin.dependsBelow_zero n⟩

theorem dependsBelow_ofE {x : ELin q} {n : ℕ} (hx : x.DependsBelow n) : (ofE x).DependsBelow n :=
  ⟨hx, ELin.dependsBelow_zero n⟩

theorem dependsBelow_ofBase {f : Lin q} {n : ℕ} (hf : f.DependsBelow n) :
    (ofBase f).DependsBelow n :=
  ⟨⟨hf, Lin.dependsBelow_zero n⟩, ELin.dependsBelow_zero n⟩

end KLin

/-! ## A cubic at a point -/

/-- `a₀ + t a₁ + t² a₂ + t³ a₃`. -/
def cubic {R : Type*} [CommRing R] (t a₀ a₁ a₂ a₃ : R) : R :=
  a₀ + t * a₁ + t ^ 2 * a₂ + t ^ 3 * a₃

/-- **Seven values determine a product modulo `v⁴ − ρ`.** If `X(t) Y(t) = C(t)` at
`t = 0, …, 5` and the top coefficients agree, where `C = Z + (v⁴ − ρ) H` with `Z` and `H` of
degrees 3 and 2, then `Z` is `X Y` reduced by `v⁴ = ρ`. The points are distinct where
`120 = 5!` is not zero. -/
theorem cubic_solve {F : Type*} [Field F] (h120 : (120 : F) ≠ 0)
    {ρ x₀ x₁ x₂ x₃ y₀ y₁ y₂ y₃ z₀ z₁ z₂ z₃ h₀ h₁ h₂ : F}
    (he : ∀ t : ℕ, t < 6 → cubic (t : F) x₀ x₁ x₂ x₃ * cubic (t : F) y₀ y₁ y₂ y₃ =
      cubic (t : F) z₀ z₁ z₂ z₃ + (t : F) ^ 4 * cubic (t : F) h₀ h₁ h₂ 0 -
        ρ * cubic (t : F) h₀ h₁ h₂ 0)
    (hinf : x₃ * y₃ = h₂) :
    z₀ = x₀ * y₀ + ρ * (x₁ * y₃ + x₂ * y₂ + x₃ * y₁) ∧
      z₁ = x₀ * y₁ + x₁ * y₀ + ρ * (x₂ * y₃ + x₃ * y₂) ∧
      z₂ = x₀ * y₂ + x₁ * y₁ + x₂ * y₀ + ρ * (x₃ * y₃) ∧
      z₃ = x₀ * y₃ + x₁ * y₂ + x₂ * y₁ + x₃ * y₀ := by
  have e0 := he 0 (by norm_num)
  have e1 := he 1 (by norm_num)
  have e2 := he 2 (by norm_num)
  have e3 := he 3 (by norm_num)
  have e4 := he 4 (by norm_num)
  have e5 := he 5 (by norm_num)
  simp only [cubic, Nat.cast_zero, Nat.cast_one, Nat.cast_ofNat] at e0 e1 e2 e3 e4 e5
  refine ⟨?_, ?_, ?_, ?_⟩ <;> refine sub_eq_zero.mp (mul_left_cancel₀ h120 ?_) <;> rw [mul_zero]
  · linear_combination (-120 + ρ * (-15)) * e0 + (ρ * 70) * e1 + (ρ * (-130)) * e2 +
      (ρ * 120) * e3 + (ρ * (-55)) * e4 + (ρ * 10) * e5 + (ρ * (-10200)) * hinf
  · linear_combination (274 + ρ) * e0 + (-600 + ρ * (-5)) * e1 + (600 + ρ * 10) * e2 +
      (-400 + ρ * (-10)) * e3 + (150 + ρ * 5) * e4 + (-24 + ρ * (-1)) * e5 +
      (14400 + ρ * 1800) * hinf
  · linear_combination (-225) * e0 + 770 * e1 + (-1070) * e2 + 780 * e3 + (-305) * e4 + 50 * e5 +
      (-32880 - 120 * ρ) * hinf
  · linear_combination 85 * e0 + (-355) * e1 + 590 * e2 + (-490) * e3 + 205 * e4 + (-35) * e5 +
      27000 * hinf

omit [NeZero q] in
/-- `120 = 5!` is not zero modulo a prime above 5. -/
theorem natCast_120_ne_zero [Fact q.Prime] (hq : 5 < q) : (120 : ZMod q) ≠ 0 := by
  have h : ((120 : ℕ) : ZMod q) ≠ 0 := by
    rw [Ne, ZMod.natCast_eq_zero_iff]
    intro hd
    have hp : q.Prime := Fact.out
    rcases (Nat.Prime.dvd_mul hp).mp (show q ∣ 2 ^ 3 * 3 * 5 from hd) with h | h
    · rcases (Nat.Prime.dvd_mul hp).mp h with h | h
      · have := Nat.le_of_dvd (by norm_num) (hp.dvd_of_dvd_pow h)
        omega
      · have := Nat.le_of_dvd (by norm_num) h
        omega
    · have := Nat.le_of_dvd (by norm_num) h
      omega
  exact_mod_cast h

/-- The form `a₀ + t a₁ + t² a₂ + t³ a₃`. -/
def cubicAt (t : ℕ) (a₀ a₁ a₂ a₃ : Lin q) : Lin q :=
  a₀ + Lin.smul (Fin.ofNat q t) a₁ + Lin.smul (Fin.ofNat q (t ^ 2)) a₂ +
    Lin.smul (Fin.ofNat q (t ^ 3)) a₃

theorem toZ_eval_cubicAt (t : ℕ) (a₀ a₁ a₂ a₃ : Lin q) (env : Env q) :
    toZ ((cubicAt t a₀ a₁ a₂ a₃).eval env) = cubic (t : ZMod q) (toZ (a₀.eval env))
      (toZ (a₁.eval env)) (toZ (a₂.eval env)) (toZ (a₃.eval env)) := by
  simp only [cubicAt, cubic, Lin.eval_add, Lin.eval_smul, toZ_add, toZ_mul, toZ_ofNat,
    Nat.cast_pow]

theorem cubicAt_depends {t n : ℕ} {a₀ a₁ a₂ a₃ : Lin q} (h₀ : a₀.DependsBelow n)
    (h₁ : a₁.DependsBelow n) (h₂ : a₂.DependsBelow n) (h₃ : a₃.DependsBelow n) :
    (cubicAt t a₀ a₁ a₂ a₃).DependsBelow n :=
  ((h₀.add (h₁.smul _)).add (h₂.smul _)).add (h₃.smul _)

/-! ## The product -/

section Mul

variable (r : ℕ) (x y : KLin q) (n : ℕ)

/-- `X(t)` for `x = X(v)`: the coordinates in the order `1, v, v², v³`. -/
def KLin.at (x : KLin q) (t : ℕ) : Lin q :=
  cubicAt t x.lo.re x.hi.re x.lo.im x.hi.im

/-- `C(t) = Z(t) + (t⁴ − r) H(t)` from the columns: `Z`'s coordinates at `n, …, n + 3` on the
basis `1, u, v, u v`, and `H`'s coefficients at `n + 4, n + 5, n + 6`. -/
def kMulAt (t : ℕ) : Lin q :=
  cubicAt t (.var n) (.var (n + 2)) (.var (n + 1)) (.var (n + 3)) +
    Lin.smul (Fin.ofNat q (t ^ 4)) (cubicAt t (.var (n + 4)) (.var (n + 5)) (.var (n + 6)) 0) -
    Lin.smul (Fin.ofNat q r) (cubicAt t (.var (n + 4)) (.var (n + 5)) (.var (n + 6)) 0)

/-- The seven rows: `X(t) · Y(t) = C(t)` at `t = 0, …, 5`, and `x₃ · y₃ = c₆`. -/
def kMulRows : List (Row q) :=
  (List.range 6).map (fun t => Row.product (x.at t) (y.at t) (kMulAt r n t)) ++
    [Row.product x.hi.im y.hi.im (.var (n + 6))]

/-- The prover's seven values for the factors `X` and `Y`: the product's coordinates on the basis
`1, u, v, u v`, then the coefficients of `v⁴`, `v⁵` and `v⁶` of the product before reduction. -/
def kMulWitness {r : ℕ} (X Y : Fq4 q r) (j : ℕ) : Fin q :=
  if j = 0 then (X * Y).lo.re
  else if j = 1 then (X * Y).lo.im
  else if j = 2 then (X * Y).hi.re
  else if j = 3 then (X * Y).hi.im
  else if j = 4 then X.hi.re * Y.hi.im + X.lo.im * Y.lo.im + X.hi.im * Y.hi.re
  else if j = 5 then X.lo.im * Y.hi.im + X.hi.im * Y.lo.im
  else X.hi.im * Y.hi.im

/-- `Fq2.mul` on pairs of expressions. -/
def eMulExpr (a b : Expr q × Expr q) : Expr q × Expr q :=
  (.add (.mul a.1 b.1) (.mul (.const (Fin.ofNat q r)) (.mul a.2 b.2)),
    .add (.mul a.1 b.2) (.mul a.2 b.1))

/-- The prover's values as expressions. -/
def kMulExprs (j : ℕ) : Expr q :=
  let xl : Expr q × Expr q := (.lin x.lo.re, .lin x.lo.im)
  let xh : Expr q × Expr q := (.lin x.hi.re, .lin x.hi.im)
  let yl : Expr q × Expr q := (.lin y.lo.re, .lin y.lo.im)
  let yh : Expr q × Expr q := (.lin y.hi.re, .lin y.hi.im)
  if j = 0 then .add (eMulExpr r xl yl).1 (.mul (.const (Fin.ofNat q r)) (eMulExpr r xh yh).2)
  else if j = 1 then .add (eMulExpr r xl yl).2 (eMulExpr r xh yh).1
  else if j = 2 then .add (eMulExpr r xl yh).1 (eMulExpr r xh yl).1
  else if j = 3 then .add (eMulExpr r xl yh).2 (eMulExpr r xh yl).2
  else if j = 4 then .add (.add (.mul xh.1 yh.2) (.mul xl.2 yl.2)) (.mul xh.2 yh.1)
  else if j = 5 then .add (.mul xl.2 yh.2) (.mul xh.2 yl.2)
  else .mul xh.2 yh.2

theorem kMulExprs_eval (env : Env q) (j : ℕ) :
    (kMulExprs r x y j).eval env = kMulWitness (x.eval env : Fq4 q r) (y.eval env) j := by
  unfold kMulExprs kMulWitness
  split_ifs <;> rfl

/-- The product in `K`: seven columns and seven rows, the result in the first four columns. -/
def kMul : Program q (KLin q) :=
  Program.batch (fun _ => 7) (.exprs (kMulExprs r x y)) (kMulRows r x y)
    (fun n => ⟨⟨.var n, .var (n + 1)⟩, ⟨.var (n + 2), .var (n + 3)⟩⟩)

theorem rows_kMul : rows ((kMul r x y).ops n) = kMulRows r x y n := rows_batch _ _ _ _ n

theorem width_kMul : width ((kMul r x y).ops n) = 7 := width_batch _ _ _ _ n

/-- The prover's assignment: `kMulWitness` in the gadget's seven columns. -/
theorem fill_kMul (env : Env q) (i : ℕ) : fill ((kMul r x y).ops n) env i =
    if n ≤ i ∧ i < n + 7 then kMulWitness (x.eval env : Fq4 q r) (y.eval env) (i - n)
    else env i := by
  refine (fill_batch _ _ _ _ n env i).trans ?_
  rw [Recipe.values_exprs, kMulExprs_eval]

theorem kMulRows_hold_iff (env : Env q) : RowsHold env (kMulRows r x y n) ↔
    (∀ t < 6, (x.at t).eval env * (y.at t).eval env = (kMulAt r n t).eval env) ∧
      x.hi.im.eval env * y.hi.im.eval env = env (n + 6) := by
  have hmap : RowsHold env ((List.range 6).map fun t =>
      Row.product (x.at t) (y.at t) (kMulAt r n t)) ↔
      ∀ t < 6, (Row.product (x.at t) (y.at t) (kMulAt r n t)).Holds env := by
    simp only [RowsHold, List.mem_map, List.mem_range, forall_exists_index, and_imp,
      forall_apply_eq_imp_iff₂]
  rw [kMulRows, rowsHold_append, hmap]
  simp only [rowsHold_cons, rowsHold_nil, and_true, Row.product_holds, Lin.eval_var]

theorem toZ_eval_kMulAt (env : Env q) (t : ℕ) : toZ ((kMulAt r n t : Lin q).eval env) =
    cubic (t : ZMod q) (toZ (env n)) (toZ (env (n + 2))) (toZ (env (n + 1))) (toZ (env (n + 3))) +
      (t : ZMod q) ^ 4 *
        cubic (t : ZMod q) (toZ (env (n + 4))) (toZ (env (n + 5))) (toZ (env (n + 6))) 0 -
      r * cubic (t : ZMod q) (toZ (env (n + 4))) (toZ (env (n + 5))) (toZ (env (n + 6))) 0 := by
  simp only [kMulAt, Lin.eval_add, Lin.eval_sub, Lin.eval_smul, toZ_add, toZ_sub, toZ_mul,
    toZ_ofNat, toZ_eval_cubicAt, Lin.eval_var, Lin.eval_zero, toZ_zero, Nat.cast_pow]

/-- The rows give the product in `K`. -/
theorem kMul_sound [Fact q.Prime] (hq : 5 < q) (env : Env q)
    (h : RowsHold env (kMulRows r x y n)) :
    (((kMul r x y).output n).eval env : Fq4 q r) = x.eval env * y.eval env := by
  obtain ⟨ht, hinf⟩ := (kMulRows_hold_iff r x y n env).mp h
  obtain ⟨h₀, h₁, h₂, h₃⟩ := cubic_solve (natCast_120_ne_zero hq) (ρ := (r : ZMod q))
    (fun t ht' => by
      have e := congrArg toZ (ht t ht')
      rwa [toZ_mul, KLin.at, KLin.at, toZ_eval_cubicAt, toZ_eval_cubicAt, toZ_eval_kMulAt] at e)
    (by rw [← toZ_mul, hinf])
  obtain ⟨m₀, m₁, m₂, m₃⟩ := Fq4.mul_coord (x.eval env : Fq4 q r) (y.eval env)
  rw [show (kMul r x y).output n = ⟨⟨.var n, .var (n + 1)⟩, ⟨.var (n + 2), .var (n + 3)⟩⟩ from rfl]
  simp only [KLin.eval, ELin.eval, Lin.eval_var]
  exact Fq4.ext' (Fq2.ext' (toZ_injective (h₀.trans m₀.symm)) (toZ_injective (h₂.trans m₂.symm)))
    (Fq2.ext' (toZ_injective (h₁.trans m₁.symm)) (toZ_injective (h₃.trans m₃.symm)))

/-- The rows hold at an assignment whose seven columns are `kMulWitness` of the factors'
values. -/
theorem kMulRows_of_witness (env : Env q)
    (hcol : ∀ j < 7, env (n + j) = kMulWitness (x.eval env : Fq4 q r) (y.eval env) j) :
    RowsHold env (kMulRows r x y n) := by
  have c₀ := hcol 0 (by norm_num)
  have c₁ := hcol 1 (by norm_num)
  have c₂ := hcol 2 (by norm_num)
  have c₃ := hcol 3 (by norm_num)
  have c₄ := hcol 4 (by norm_num)
  have c₅ := hcol 5 (by norm_num)
  have c₆ := hcol 6 (by norm_num)
  rw [Nat.add_zero] at c₀
  obtain ⟨m₀, m₁, m₂, m₃⟩ := Fq4.mul_coord (x.eval env : Fq4 q r) (y.eval env)
  simp only [kMulWitness, ite_true, OfNat.ofNat_ne_zero, OfNat.ofNat_ne_one, one_ne_zero,
    ite_false, Nat.reduceEqDiff] at c₀ c₁ c₂ c₃ c₄ c₅ c₆
  refine (kMulRows_hold_iff r x y n env).mpr ⟨fun t _ => toZ_injective ?_, ?_⟩
  · rw [toZ_mul, KLin.at, KLin.at, toZ_eval_cubicAt, toZ_eval_cubicAt, toZ_eval_kMulAt, c₀, c₁,
      c₂, c₃, c₄, c₅, c₆, m₀, m₁, m₂, m₃]
    simp only [KLin.eval, ELin.eval, cubic, toZ_add, toZ_mul]
    ring
  · rw [c₆]
    rfl

/-- The product's parts read only its own first four columns. -/
theorem kMul_output_depends : ((kMul r x y).output n).DependsBelow (n + 7) :=
  ⟨⟨Lin.dependsBelow_var (by omega), Lin.dependsBelow_var (by omega)⟩,
    ⟨Lin.dependsBelow_var (by omega), Lin.dependsBelow_var (by omega)⟩⟩

theorem kMulRows_depends (hx : x.DependsBelow n) (hy : y.DependsBelow n) :
    ∀ row ∈ kMulRows r x y n, row.DependsBelow (n + 7) := by
  have hx' := hx.mono (Nat.le_add_right n 7)
  have hy' := hy.mono (Nat.le_add_right n 7)
  have hv : ∀ j < 7, (Lin.var (n + j) : Lin q).DependsBelow (n + 7) := fun j hj =>
    Lin.dependsBelow_var (by omega)
  have hh : ∀ t, (cubicAt t (.var (n + 4)) (.var (n + 5)) (.var (n + 6)) 0 : Lin q).DependsBelow
      (n + 7) := fun _ => cubicAt_depends (hv 4 (by norm_num)) (hv 5 (by norm_num))
    (hv 6 (by norm_num)) (Lin.dependsBelow_zero (n + 7))
  intro row hrow
  simp only [kMulRows, List.mem_append, List.mem_map, List.mem_range, List.mem_singleton] at hrow
  rcases hrow with ⟨t, -, rfl⟩ | rfl
  · exact Row.product_dependsBelow (cubicAt_depends hx'.1.1 hx'.2.1 hx'.1.2 hx'.2.2)
      (cubicAt_depends hy'.1.1 hy'.2.1 hy'.1.2 hy'.2.2)
      (((cubicAt_depends (hv 0 (by norm_num)) (hv 2 (by norm_num)) (hv 1 (by norm_num))
        (hv 3 (by norm_num))).add ((hh t).smul _)).sub ((hh t).smul _))
  · exact Row.product_dependsBelow hx'.2.2 hy'.2.2 (hv 6 (by norm_num))

end Mul

/-- The product in `K` as a formal circuit, for factors depending only on the columns below its
start: 7 columns and 7 rows, complete from every assignment by `kMulWitness`. -/
def kMulFC [Fact q.Prime] [hq : Fact (5 < q)] (r : ℕ) (x y : KLin q) : FormalCircuit q (KLin q) where
  main := kMul r x y
  Assumptions n := x.DependsBelow n ∧ y.DependsBelow n
  Spec n env := (((kMul r x y).output n).eval env : Fq4 q r) = x.eval env * y.eval env
  next_eq n := next_batch _ _ _ _ n
  sound n env _ h := kMul_sound r x y n hq.out env (by rwa [rows_kMul] at h)
  complete n env ha _ := by
    refine ⟨agreesOutside_batch _ _ _ _ n env, ?_⟩
    have hag : ∀ i < n, fill ((kMul r x y).ops n) env i = env i := fun i hi => by
      rw [fill_kMul, ite_eq_right (by omega)]
    have hx : (x.eval (fill ((kMul r x y).ops n) env) : Fq4 q r) = x.eval env := by
      simp only [KLin.eval, ELin.eval, ha.1.1.1 _ _ hag, ha.1.1.2 _ _ hag, ha.1.2.1 _ _ hag,
        ha.1.2.2 _ _ hag]
    have hy : (y.eval (fill ((kMul r x y).ops n) env) : Fq4 q r) = y.eval env := by
      simp only [KLin.eval, ELin.eval, ha.2.1.1 _ _ hag, ha.2.1.2 _ _ hag, ha.2.2.1 _ _ hag,
        ha.2.2.2 _ _ hag]
    rw [rows_kMul]
    refine kMulRows_of_witness r x y n _ fun j hj => ?_
    rw [hx, hy, fill_kMul, ite_eq_left (by omega), Nat.add_sub_cancel_left]
  rows_depend n ha := by
    rw [rows_kMul, width_kMul]
    exact kMulRows_depends r x y n ha.1 ha.2

section MulFacts

variable [Fact q.Prime] [Fact (5 < q)] (r : ℕ)

theorem kMulFC_next (x y : KLin q) (n : ℕ) : (kMulFC r x y).main.next n = n + 7 :=
  next_batch _ _ _ _ n

theorem kMulFC_rows_length (x y : KLin q) (n : ℕ) :
    (rows ((kMulFC r x y).main.ops n)).length = 7 := by
  rw [show (kMulFC r x y).main = kMul r x y from rfl, rows_kMul]
  rfl

/-- **Soundness of the product.** Where the gadget's rows hold, its result is the product in
`K` of its factors. -/
theorem kMulFC_sound {x y : KLin q} {m : ℕ} {env : Env q} (h : (kMulFC r x y).Spec m env) :
    (((kMulFC r x y).main.output m).eval env : Fq4 q r) = x.eval env * y.eval env :=
  h

theorem kMulFC_assumptions {x y : KLin q} {n : ℕ} (hx : x.DependsBelow n)
    (hy : y.DependsBelow n) :
    (kMulFC r x y).Assumptions n ∧
      ((kMulFC r x y).main.output n).DependsBelow ((kMulFC r x y).main.next n) := by
  refine ⟨⟨hx, hy⟩, ?_⟩
  rw [kMulFC_next]
  exact kMul_output_depends r x y n

theorem kMulFC_noPre (x y : KLin q) : (kMulFC r x y).NoPre := fun _ _ => trivial

end MulFacts

/-! ## Products with `F_q` and `E` -/

section Scale

variable {r : ℕ}

/-- `e · x` for a form `e` of `F_q`, one row a coordinate. -/
def kScaleFC (e : Lin q) (x : KLin q) : FormalCircuit q (KLin q) :=
  (eScaleFC e x.lo).andThen fun a => (eScaleFC e x.hi).mapOut fun b => ⟨a, b⟩

theorem kScaleFC_sound (e : Lin q) (x : KLin q) {m : ℕ} {env : Env q}
    (h : (kScaleFC e x).Spec m env) :
    (((kScaleFC e x).main.output m).eval env : Fq4 q r) =
      Fq4.scale (e.eval env) (x.eval env) := by
  obtain ⟨h₁, h₂⟩ := (FormalCircuit.andThen_spec _ _ m env).mp h
  have e₁ := eScaleFC_sound (r := r) e x.lo h₁
  have e₂ := eScaleFC_sound (r := r) e x.hi h₂
  simp only [kScaleFC, FormalCircuit.andThen_output, FormalCircuit.mapOut_output, KLin.eval]
  rw [e₁, e₂]
  rfl

theorem kScaleFC_assumptions {e : Lin q} {x : KLin q} {m : ℕ} (he : e.DependsBelow m)
    (hx : x.DependsBelow m) :
    (kScaleFC e x).Assumptions m ∧
      ((kScaleFC e x).main.output m).DependsBelow ((kScaleFC e x).main.next m) := by
  obtain ⟨ha, hd⟩ := eScaleFC_assumptions he hx.1
  have hle := (eScaleFC e x.lo).le_next m
  obtain ⟨hb, hd'⟩ := eScaleFC_assumptions (he.mono hle) (hx.2.mono hle)
  exact ⟨⟨ha, hb⟩, hd.mono ((eScaleFC e x.hi).le_next _), hd'⟩

theorem kScaleFC_noPre (e : Lin q) (x : KLin q) : (kScaleFC e x).NoPre :=
  FormalCircuit.andThen_noPre (eScaleFC_noPre e x.lo) fun _ => eScaleFC_noPre e x.hi

variable [Fact (Odd q)] (r)

/-- `e · x` for `e` in `E`, one product in `E` a coordinate. -/
def kEScaleFC (e : ELin q) (x : KLin q) : FormalCircuit q (KLin q) :=
  (eMulCircuit r e x.lo).andThen fun a => (eMulCircuit r e x.hi).mapOut fun b => ⟨a, b⟩

theorem kEScaleFC_sound (e : ELin q) (x : KLin q) {m : ℕ} {env : Env q}
    (h : (kEScaleFC r e x).Spec m env) :
    (((kEScaleFC r e x).main.output m).eval env : Fq4 q r) =
      Fq4.scaleE (e.eval env) (x.eval env) := by
  obtain ⟨h₁, h₂⟩ := (FormalCircuit.andThen_spec _ _ m env).mp h
  have e₁ : (((eMulCircuit r e x.lo).main.output m).eval env : Fq2 q r) = _ := h₁
  have e₂ : (((eMulCircuit r e x.hi).main.output ((eMulCircuit r e x.lo).main.next m)).eval env :
    Fq2 q r) = _ := h₂
  simp only [kEScaleFC, FormalCircuit.andThen_output, FormalCircuit.mapOut_output, KLin.eval]
  rw [e₁, e₂]
  rfl

theorem kEScaleFC_assumptions {e : ELin q} {x : KLin q} {m : ℕ} (he : e.DependsBelow m)
    (hx : x.DependsBelow m) :
    (kEScaleFC r e x).Assumptions m ∧
      ((kEScaleFC r e x).main.output m).DependsBelow ((kEScaleFC r e x).main.next m) := by
  have hle := (eMulCircuit r e x.lo).le_next m
  refine ⟨⟨⟨he, hx.1⟩, he.mono hle, hx.2.mono hle⟩, ?_, ?_⟩
  · show ((eMulCircuit r e x.lo).main.output m).DependsBelow
      ((eMulCircuit r e x.hi).main.next ((eMulCircuit r e x.lo).main.next m))
    rw [eMulCircuit_next, eMulCircuit_next]
    exact (eMul_output_depends r e x.lo m).mono (by omega)
  · show ((eMulCircuit r e x.hi).main.output ((eMulCircuit r e x.lo).main.next m)).DependsBelow
      ((eMulCircuit r e x.hi).main.next ((eMulCircuit r e x.lo).main.next m))
    rw [eMulCircuit_next]
    exact eMul_output_depends r e x.hi _

theorem kEScaleFC_noPre (e : ELin q) (x : KLin q) : (kEScaleFC r e x).NoPre :=
  FormalCircuit.andThen_noPre (fun _ _ => trivial) fun _ _ _ => trivial

end Scale

/-! ## Equality -/

section Eq

variable {r : ℕ}

/-- `x = y` in `K`: one row a coordinate. -/
def kEqFC (x y : KLin q) : FormalCircuit q Unit :=
  (eqCircuit x.lo.re y.lo.re).andThen fun _ => (eqCircuit x.lo.im y.lo.im).andThen fun _ =>
    (eqCircuit x.hi.re y.hi.re).andThen fun _ => eqCircuit x.hi.im y.hi.im

theorem kEqFC_sound {x y : KLin q} {m : ℕ} {env : Env q} (h : (kEqFC x y).Spec m env) :
    (x.eval env : Fq4 q r) = y.eval env :=
  Fq4.ext' (Fq2.ext' h.1 h.2.1) (Fq2.ext' h.2.2.1 h.2.2.2)

theorem kEqFC_assumptions {x y : KLin q} {m : ℕ} (hx : x.DependsBelow m)
    (hy : y.DependsBelow m) : (kEqFC x y).Assumptions m :=
  ⟨eqCircuit_assumptions hx.1.1 hy.1.1, eqCircuit_assumptions hx.1.2 hy.1.2,
    eqCircuit_assumptions hx.2.1 hy.2.1, eqCircuit_assumptions hx.2.2 hy.2.2⟩

/-- The equality is complete from an assignment at which the two sides are equal. -/
theorem kEqFC_pre {x y : KLin q} {m : ℕ} {env : Env q}
    (h : (x.eval env : Fq4 q r) = y.eval env) : (kEqFC x y).Pre m env :=
  ⟨congrArg (fun z : Fq4 q r => z.lo.re) h, congrArg (fun z : Fq4 q r => z.lo.im) h,
    congrArg (fun z : Fq4 q r => z.hi.re) h, congrArg (fun z : Fq4 q r => z.hi.im) h⟩

end Eq

/-! ## Horner's rule -/

section Horner

variable [Fact q.Prime] [Fact (5 < q)] (r : ℕ)

/-- `UPoly.eval` at `x` of the coefficients `as`, constant first: `a + x · (the rest's value)`.
The top coefficient takes no product. -/
def kHornerFC (x : KLin q) : List (KLin q) → FormalCircuit q (KLin q)
  | [] => FormalCircuit.pureFC KLin.zero
  | [a] => FormalCircuit.pureFC a
  | a :: b :: as =>
    (kHornerFC x (b :: as)).andThen fun acc => (kMulFC r x acc).mapOut (KLin.add a)

/-- **Soundness of Horner's rule.** Where the gadget's rows hold, its result is
`UPoly.eval` at `x` of its coefficients, `∑_i a_i x^i` in `K`. -/
theorem kHornerFC_sound (x : KLin q) : ∀ (as : List (KLin q)) (n : ℕ) (env : Env q),
    (kHornerFC r x as).Spec n env →
      (((kHornerFC r x as).main.output n).eval env : Fq4 q r) =
        UPoly.eval (x.eval env) ⟨as.map (·.eval env)⟩
  | [], _, env, _ => KLin.eval_zero env
  | [a], _, env, _ => by
    show (a.eval env : Fq4 q r) = a.eval env + x.eval env * 0
    rw [mul_zero, add_zero]
  | a :: b :: as, n, env, h => by
    rw [kHornerFC] at h ⊢
    obtain ⟨hrest, hmul⟩ := (FormalCircuit.andThen_spec _ _ n env).mp h
    rw [FormalCircuit.andThen_output, FormalCircuit.mapOut_output, KLin.eval_add,
      kMulFC_sound r hmul, kHornerFC_sound x (b :: as) n env hrest]
    rfl

theorem kHornerFC_assumptions (x : KLin q) : ∀ (as : List (KLin q)) (n : ℕ), x.DependsBelow n →
    (∀ a ∈ as, a.DependsBelow n) →
      (kHornerFC r x as).Assumptions n ∧
        ((kHornerFC r x as).main.output n).DependsBelow ((kHornerFC r x as).main.next n)
  | [], n, _, _ => ⟨trivial, KLin.dependsBelow_zero n⟩
  | [a], _, _, ha => ⟨trivial, ha a (List.mem_singleton_self a)⟩
  | a :: b :: as, n, hx, ha => by
    obtain ⟨hA, hD⟩ := kHornerFC_assumptions x (b :: as) n hx
      fun c hc => ha c (List.mem_cons_of_mem _ hc)
    have hle := (kHornerFC r x (b :: as)).le_next n
    rw [kHornerFC]
    refine ⟨⟨hA, hx.mono hle, hD⟩, ?_⟩
    rw [FormalCircuit.andThen_output, FormalCircuit.andThen_next, FormalCircuit.mapOut_output,
      FormalCircuit.mapOut_next, kMulFC_next]
    exact ((ha a (List.mem_cons_self ..)).mono (by omega)).add (kMul_output_depends r x _ _)

theorem kHornerFC_noPre (x : KLin q) : ∀ as : List (KLin q), (kHornerFC r x as).NoPre
  | [], _, _ => trivial
  | [_], _, _ => trivial
  | a :: b :: as, n, env => by
    rw [kHornerFC]
    exact ⟨kHornerFC_noPre x (b :: as) n env, trivial⟩

end Horner

end ProtogaLattice.Exec.Circuit
