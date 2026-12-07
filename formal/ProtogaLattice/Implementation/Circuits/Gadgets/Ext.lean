import ProtogaLattice.Implementation.Circuits.Assembly.Canonical
import ProtogaLattice.Foundations.Field.Fq2.Basic

/-!
# Arithmetic in `E = F_q[u]/(u² − r)` as a formal circuit

Decision record: `paper/decisions/DR-018-recursive-verifier.md`, Phase 3c. The merged sum-check's
challenges, round messages and claims lie in `E` (DR-003), so the in-circuit verifier adds and
multiplies elements of `E` (`Exec.Fq2`).

* `ELin`: an element of `E` as two linear forms, its real and imaginary parts; addition and
  subtraction are linear and take no row.
* `eMul r x y`: Karatsuba's product, `p₀ = x₀ y₀`, `p₁ = x₁ y₁` and `p₂ = (x₀ + x₁)(y₀ + y₁)`, with
  the result `(p₀ + r p₁, p₂ − p₀ − p₁)`. Each product is one row (`Row.product`, DR-032), so the
  gadget takes 3 rows and 3 columns, `paper/checks/recursion_costs.py`'s `E_MUL`.
* `eMulCircuit`: the formal circuit, for factors that depend only on the columns below its start.
  Its result evaluates to `Fq2.mul` of the factors' values.
-/

namespace ProtogaLattice.Exec.Circuit

open Fin.CommRing

variable {q : ℕ} [NeZero q]

/-- An element of `E` as two linear forms. -/
structure ELin (q : ℕ) where
  re : Lin q
  im : Lin q

namespace ELin

/-- The element's value at `env`. -/
def eval {r : ℕ} (x : ELin q) (env : Env q) : Fq2 q r :=
  ⟨x.re.eval env, x.im.eval env⟩

/-- The sum, with no row. -/
def add (x y : ELin q) : ELin q :=
  ⟨x.re + y.re, x.im + y.im⟩

/-- The difference, with no row. -/
def sub (x y : ELin q) : ELin q :=
  ⟨x.re - y.re, x.im - y.im⟩

/-- The constant `0`. -/
def zero : ELin q :=
  ⟨0, 0⟩

/-- The constant `1`. -/
def one : ELin q :=
  ⟨Lin.ofConst 1, 0⟩

/-- Both parts depend only on the columns below `n`. -/
def DependsBelow (x : ELin q) (n : ℕ) : Prop :=
  x.re.DependsBelow n ∧ x.im.DependsBelow n

variable {r : ℕ} (env : Env q)

theorem eval_add (x y : ELin q) : ((add x y).eval env : Fq2 q r) = x.eval env + y.eval env := by
  simp only [eval, add, Lin.eval_add]
  rfl

theorem eval_sub (x y : ELin q) : ((sub x y).eval env : Fq2 q r) = x.eval env - y.eval env := by
  simp only [eval, sub, Lin.eval_sub]
  rfl

theorem eval_zero : ((zero : ELin q).eval env : Fq2 q r) = 0 := by
  simp only [eval, zero, Lin.eval_zero]
  rfl

theorem eval_one : ((one : ELin q).eval env : Fq2 q r) = 1 := by
  simp only [eval, one, Lin.eval_ofConst, Lin.eval_zero]
  rfl

theorem DependsBelow.mono {x : ELin q} {n m : ℕ} (h : x.DependsBelow n) (hm : n ≤ m) :
    x.DependsBelow m :=
  ⟨h.1.mono hm, h.2.mono hm⟩

theorem DependsBelow.add {x y : ELin q} {n : ℕ} (hx : x.DependsBelow n) (hy : y.DependsBelow n) :
    (add x y).DependsBelow n :=
  ⟨hx.1.add hy.1, hx.2.add hy.2⟩

theorem DependsBelow.sub {x y : ELin q} {n : ℕ} (hx : x.DependsBelow n) (hy : y.DependsBelow n) :
    (sub x y).DependsBelow n :=
  ⟨hx.1.sub hy.1, hx.2.sub hy.2⟩

theorem dependsBelow_zero (n : ℕ) : (zero : ELin q).DependsBelow n :=
  ⟨Lin.dependsBelow_zero n, Lin.dependsBelow_zero n⟩

theorem dependsBelow_one (n : ℕ) : (one : ELin q).DependsBelow n :=
  ⟨Lin.dependsBelow_ofConst 1 n, Lin.dependsBelow_zero n⟩

end ELin

section Mul

variable (r : ℕ) (x y : ELin q) (n : ℕ)

/-- Karatsuba's three products, `p₀`, `p₁` and `p₂` in columns `n`, `n + 1` and `n + 2`, one row
each (`Row.product`). -/
def eMulRows : List (Row q) :=
  [Row.product x.re y.re (.var n), Row.product x.im y.im (.var (n + 1)),
    Row.product (x.re + x.im) (y.re + y.im) (.var (n + 2))]

/-- The prover's values: `p₀`, `p₁` and `p₂`. -/
def eMulValues (env : Env q) (j : ℕ) : Fin q :=
  if j = 0 then x.re.eval env * y.re.eval env
  else if j = 1 then x.im.eval env * y.im.eval env
  else (x.re.eval env + x.im.eval env) * (y.re.eval env + y.im.eval env)

/-- The prover's values as expressions. -/
def eMulExprs (j : ℕ) : Expr q :=
  if j = 0 then .mul (.lin x.re) (.lin y.re)
  else if j = 1 then .mul (.lin x.im) (.lin y.im)
  else .mul (.add (.lin x.re) (.lin x.im)) (.add (.lin y.re) (.lin y.im))

theorem eMulExprs_eval (env : Env q) (j : ℕ) : (eMulExprs x y j).eval env = eMulValues x y env j := by
  unfold eMulExprs eMulValues
  split_ifs <;> rfl

/-- The product in `E`: three columns, Karatsuba's three products, and the result
`(p₀ + r p₁, p₂ − p₀ − p₁)`. -/
def eMul : Program q (ELin q) :=
  Program.batch (fun _ => 3) (.exprs (eMulExprs x y)) (eMulRows x y)
    (fun n => ⟨.var n + Lin.smul (Fin.ofNat q r) (.var (n + 1)), .var (n + 2) - .var n - .var (n + 1)⟩)

theorem rows_eMul : rows ((eMul r x y).ops n) = eMulRows x y n := rows_batch _ _ _ _ n

theorem width_eMul : width ((eMul r x y).ops n) = 3 := width_batch _ _ _ _ n

theorem fill_eMul (env : Env q) (i : ℕ) : fill ((eMul r x y).ops n) env i =
    if n ≤ i ∧ i < n + 3 then eMulValues x y env (i - n) else env i := by
  refine (fill_batch _ _ _ _ n env i).trans ?_
  rw [Recipe.values_exprs, eMulExprs_eval]

/-- The rows give the product in `E`. -/
theorem eMul_sound (env : Env q) (h : RowsHold env (eMulRows x y n)) :
    (((eMul r x y).output n).eval env : Fq2 q r) = Fq2.mul (x.eval env) (y.eval env) := by
  simp only [eMulRows, rowsHold_cons, rowsHold_nil, and_true, Row.product_holds] at h
  obtain ⟨h₀, h₁, h₂⟩ := h
  simp only [Lin.eval_var, Lin.eval_add] at h₀ h₁ h₂
  rw [show (eMul r x y).output n = ⟨.var n + Lin.smul (Fin.ofNat q r) (.var (n + 1)),
    .var (n + 2) - .var n - .var (n + 1)⟩ from rfl]
  simp only [Lin.eval_add, Lin.eval_smul, Lin.eval_var, Lin.eval_sub, Fq2.mul, ELin.eval]
  rw [← h₀, ← h₁, ← h₂]
  congr 1
  ring

/-- The product's parts read only its own first three columns. -/
theorem eMul_output_depends : ((eMul r x y).output n).DependsBelow (n + 3) :=
  ⟨(Lin.dependsBelow_var (by omega)).add ((Lin.dependsBelow_var (by omega)).smul _),
    ((Lin.dependsBelow_var (by omega)).sub (Lin.dependsBelow_var (by omega))).sub
      (Lin.dependsBelow_var (by omega))⟩

theorem eMulRows_depends (hx : x.DependsBelow n) (hy : y.DependsBelow n) :
    ∀ row ∈ eMulRows x y n, row.DependsBelow (n + 3) := by
  have hx₀ := hx.1.mono (Nat.le_add_right n 3)
  have hx₁ := hx.2.mono (Nat.le_add_right n 3)
  have hy₀ := hy.1.mono (Nat.le_add_right n 3)
  have hy₁ := hy.2.mono (Nat.le_add_right n 3)
  intro row hrow
  simp only [eMulRows, List.mem_cons, List.not_mem_nil, or_false] at hrow
  rcases hrow with rfl | rfl | rfl
  · exact Row.product_dependsBelow hx₀ hy₀ (Lin.dependsBelow_var (by omega))
  · exact Row.product_dependsBelow hx₁ hy₁ (Lin.dependsBelow_var (by omega))
  · exact Row.product_dependsBelow (hx₀.add hx₁) (hy₀.add hy₁) (Lin.dependsBelow_var (by omega))

end Mul

/-- The product in `E` as a formal circuit, for factors depending only on the columns below its
start. -/
def eMulCircuit [Fact (Odd q)] (r : ℕ) (x y : ELin q) : FormalCircuit q (ELin q) where
  main := eMul r x y
  Assumptions n := x.DependsBelow n ∧ y.DependsBelow n
  Spec n env := (((eMul r x y).output n).eval env : Fq2 q r) = Fq2.mul (x.eval env) (y.eval env)
  next_eq n := next_batch _ _ _ _ n
  sound n env _ h := eMul_sound r x y n env (by rwa [rows_eMul] at h)
  complete n env ha _ := by
    refine ⟨agreesOutside_batch _ _ _ _ n env, ?_⟩
    have hag : ∀ i < n, fill ((eMul r x y).ops n) env i = env i := fun i hi => by
      rw [fill_eMul, ite_eq_right (by omega)]
    have hcol : ∀ j < 3, fill ((eMul r x y).ops n) env (n + j) = eMulValues x y env j := fun j hj => by
      rw [fill_eMul, ite_eq_left (by omega), Nat.add_sub_cancel_left]
    have h0 := hcol 0 (by norm_num)
    rw [Nat.add_zero] at h0
    rw [rows_eMul]
    simp only [eMulRows, rowsHold_cons, rowsHold_nil, and_true, Row.product_holds, Lin.eval_var,
      Lin.eval_add, ha.1.1 _ _ hag, ha.1.2 _ _ hag, ha.2.1 _ _ hag, ha.2.2 _ _ hag, h0,
      hcol 1 (by norm_num), hcol 2 (by norm_num)]
    simp [eMulValues]
  rows_depend n ha := by
    rw [rows_eMul, width_eMul]
    exact eMulRows_depends x y n ha.1 ha.2

theorem eMulCircuit_next [Fact (Odd q)] (r : ℕ) (x y : ELin q) (n : ℕ) :
    (eMulCircuit r x y).main.next n = n + 3 :=
  next_batch _ _ _ _ n

theorem eMulCircuit_rows_length [Fact (Odd q)] (r : ℕ) (x y : ELin q) (n : ℕ) :
    (rows ((eMulCircuit r x y).main.ops n)).length = 3 := by
  rw [show (eMulCircuit r x y).main = eMul r x y from rfl, rows_eMul]
  rfl

end ProtogaLattice.Exec.Circuit
