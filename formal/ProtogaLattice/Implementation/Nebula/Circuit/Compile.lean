import ProtogaLattice.Implementation.Nebula.Circuit.Basic
import ProtogaLattice.Proofs.Circuits.Rows.Claims
import ProtogaLattice.Implementation.Circuits.Gadgets.Gadgets

/-!
# The memory rows on rows `a · b + s⁷ = c`

Decision records: `paper/decisions/DR-029-starstream-prover.md`, unit S3, and
`paper/decisions/DR-032-superneo-gate.md`. SuperNeo's memory circuit states its rows as
polynomials (`Expr`) on its own circuit framework and lowers each to R1CS rows
(`NightstreamFPrime/Layout/R1CS.lean` at `2e4818e`: `lowerExpression`, `lowerAffine` and
`directConstraint`). v1's step has one row shape, SuperNeo's gate `a · b − c + s⁷ = 0`, so one
compiler, proved once, puts every polynomial on those rows, as SuperNeo's lowering does.

* `mulCircuit x y`: `x · y` in one column and one row (`Row.product`), SuperNeo's
  `lowerExpression` of a product.
* `exprCircuit wire e`: the polynomial `e` as a linear form, its variable `i` read as the form
  `wire i`. A sum is the forms' sum and a product by a constant on either side scales the form,
  both with no row. Any other product is `mulCircuit`. Its rows give the form the polynomial's
  value at the wires' values (`exprCircuit_sound`).
* `bilinearForm e`: `e` as `x · y + z` with linear `x`, `y` and `z`, when it has at most one
  product of two polynomials and that product's factors are linear. It reads more shapes than
  SuperNeo's `directConstraint`, which asks the product first in a sum.
* `zeroCircuit wire e`: `e = 0`. A polynomial `x · y + z` is one row `x · y = −z` with no column
  (`directCircuit`), and any other is its form and one more row (`Row.equal`).
* `constraintsCircuit wire es`: every polynomial of `es` is zero. Its rows give
  `ConstraintsHold` at the wires' values (`constraintsCircuit_sound`), and when that holds its
  prover's assignment makes its rows hold (`constraintsCircuit_pre`).
-/

namespace ProtogaLattice.Exec.Memory

open Circuit

local notation "Q" => fieldModulus

/-! ### One product -/

/-- `x · y` in one column: the product at `n`, and the row `x · y = z_n`. -/
def mulProgram (x y : Lin Q) : Program Q (Lin Q) :=
  Program.batch (fun _ => 1) (.exprs fun _ => .mul (.lin x) (.lin y))
    (fun n => [Row.product x y (.var n)]) (fun n => .var n)

theorem mulRows_depends {x y : Lin Q} {n : ℕ} (hx : x.DependsBelow n) (hy : y.DependsBelow n) :
    ∀ row ∈ [Row.product x y (.var n)], row.DependsBelow (n + 1) := fun row hrow => by
  rw [List.mem_singleton.mp hrow]
  exact Row.product_dependsBelow (hx.mono (by omega)) (hy.mono (by omega))
    (Lin.dependsBelow_var (by omega))

/-- `x · y` as a formal circuit, for factors that depend only on the columns below its start. -/
def mulCircuit (x y : Lin Q) : FormalCircuit Q (Lin Q) where
  main := mulProgram x y
  Assumptions n := x.DependsBelow n ∧ y.DependsBelow n
  Spec n env := ((mulProgram x y).output n).eval env = x.eval env * y.eval env
  next_eq n := next_batch _ _ _ _ n
  sound n env _ h := by
    rw [show rows ((mulProgram x y).ops n) = [Row.product x y (.var n)] from rows_batch _ _ _ _ n] at h
    exact ((Row.product_holds _ _ _ env).mp (h _ (List.mem_singleton_self _))).symm
  complete n env ha _ := by
    refine ⟨agreesOutside_batch _ _ _ _ n env, ?_⟩
    have below : ∀ i < n, fill ((mulProgram x y).ops n) env i = env i := fun i hi => by
      rw [mulProgram, fill_batch, ite_eq_right (by omega)]
    have col : fill ((mulProgram x y).ops n) env n = x.eval env * y.eval env := by
      rw [mulProgram, fill_batch, ite_eq_left (by omega), Recipe.values_exprs]
      rfl
    rw [show rows ((mulProgram x y).ops n) = [Row.product x y (.var n)] from rows_batch _ _ _ _ n]
    intro r hr
    rw [List.mem_singleton.mp hr, Row.product_holds, Lin.eval_var, col, ha.1 _ _ below,
      ha.2 _ _ below]
  rows_depend n ha := by
    rw [show rows ((mulProgram x y).ops n) = [Row.product x y (.var n)] from rows_batch _ _ _ _ n,
      show width ((mulProgram x y).ops n) = 1 from width_batch _ _ _ _ n]
    exact mulRows_depends ha.1 ha.2

theorem mulCircuit_output (x y : Lin Q) (n : ℕ) : (mulCircuit x y).main.output n = .var n := rfl

theorem mulCircuit_next (x y : Lin Q) (n : ℕ) : (mulCircuit x y).main.next n = n + 1 := rfl

/-! ### A polynomial -/

/-- The polynomial `e` as a linear form, its variable `i` read as `wire i`. -/
def exprCircuit (wire : ℕ → Lin Q) : Expr → FormalCircuit Q (Lin Q)
  | .var i => .pureFC (wire i)
  | .const v => .pureFC (.ofConst v)
  | .add a b => (exprCircuit wire a).andThen fun x => (exprCircuit wire b).mapOut (x + ·)
  | .mul (.const v) b => (exprCircuit wire b).mapOut (Lin.smul v)
  | .mul a (.const v) => (exprCircuit wire a).mapOut (Lin.smul v)
  | .mul a b => (exprCircuit wire a).andThen fun x =>
      (exprCircuit wire b).andThen fun y => mulCircuit x y

/-- The wires' values at an assignment. -/
def wireValues (wire : ℕ → Lin Q) (env : Circuit.Env Q) : Memory.Env := fun i => (wire i).eval env

variable (wire : ℕ → Lin Q)

/-- A product of two factors neither of which is a constant is one column and one row. -/
theorem exprCircuit_mul (a b : Expr) (left : ∀ v, a ≠ .const v) (right : ∀ v, b ≠ .const v) :
    exprCircuit wire (.mul a b) = (exprCircuit wire a).andThen fun x =>
      (exprCircuit wire b).andThen fun y => mulCircuit x y := by
  cases a with
  | const v => exact absurd rfl (left v)
  | _ =>
    cases b with
    | const v => exact absurd rfl (right v)
    | _ => rfl

theorem exprCircuit_mul_right (a : Expr) (v : F) (left : ∀ u, a ≠ .const u) :
    exprCircuit wire (.mul a (.const v)) = (exprCircuit wire a).mapOut (Lin.smul v) := by
  cases a with
  | const u => exact absurd rfl (left u)
  | _ => rfl

/-- With wires that depend only on the columns below `n`, the circuit's assumptions hold from `n`,
and its result depends only on the columns below its end. -/
theorem exprCircuit_assumptions (e : Expr) : ∀ n : ℕ, (∀ i, (wire i).DependsBelow n) →
    (exprCircuit wire e).Assumptions n ∧
      ((exprCircuit wire e).main.output n).DependsBelow ((exprCircuit wire e).main.next n) := by
  induction e with
  | var i => exact fun n hw => ⟨trivial, hw i⟩
  | const v => exact fun n _ => ⟨trivial, Lin.dependsBelow_ofConst v n⟩
  | add a b iha ihb =>
    intro n hw
    rw [exprCircuit]
    refine FormalCircuit.andThen_assume (D₁ := fun (x : Lin Q) m => x.DependsBelow m)
      (D₂ := fun (x : Lin Q) m => x.DependsBelow m) (iha n hw) fun x m hm hx => ?_
    obtain ⟨hA, hD⟩ := ihb m fun i => (hw i).mono hm
    exact ⟨hA, (hx.mono ((exprCircuit wire b).le_next m)).add hD⟩
  | mul a b iha ihb =>
    intro n hw
    by_cases isConst : ∃ v, a = .const v
    · obtain ⟨v, rfl⟩ := isConst
      rw [exprCircuit]
      obtain ⟨hA, hD⟩ := ihb n hw
      exact ⟨hA, hD.smul v⟩
    by_cases isConstR : ∃ v, b = .const v
    · obtain ⟨v, rfl⟩ := isConstR
      rw [exprCircuit_mul_right wire a v fun u h => isConst ⟨u, h⟩]
      obtain ⟨hA, hD⟩ := iha n hw
      exact ⟨hA, hD.smul v⟩
    rw [exprCircuit_mul wire a b (fun v h => isConst ⟨v, h⟩) fun v h => isConstR ⟨v, h⟩]
    refine FormalCircuit.andThen_assume (D₁ := fun (x : Lin Q) m => x.DependsBelow m)
      (D₂ := fun (x : Lin Q) m => x.DependsBelow m) (iha n hw) fun x m hm hx => ?_
    refine FormalCircuit.andThen_assume (D₁ := fun (y : Lin Q) k => y.DependsBelow k ∧ x.DependsBelow k)
      (D₂ := fun (z : Lin Q) k => z.DependsBelow k)
      ⟨(ihb m fun i => (hw i).mono hm).1, (ihb m fun i => (hw i).mono hm).2,
        hx.mono ((exprCircuit wire b).le_next m)⟩ fun y k _ hy => ?_
    exact ⟨⟨hy.2, hy.1⟩, Lin.dependsBelow_var (by rw [mulCircuit_next]; omega)⟩

/-- The rows give the result the polynomial's value at the wires' values. -/
theorem exprCircuit_sound (e : Expr) : ∀ (n : ℕ) (env : Circuit.Env Q), (exprCircuit wire e).Spec n env →
    ((exprCircuit wire e).main.output n).eval env = e.eval (wireValues wire env) := by
  induction e with
  | var i => exact fun _ _ _ => rfl
  | const v => exact fun _ env _ => Lin.eval_ofConst (env := env) v
  | add a b iha ihb =>
    intro n env h
    rw [exprCircuit] at h ⊢
    obtain ⟨ha, hb⟩ := (FormalCircuit.andThen_spec _ _ n env).mp h
    rw [FormalCircuit.andThen_output, FormalCircuit.mapOut_output, Lin.eval_add, iha n env ha,
      ihb _ env hb]
    rfl
  | mul a b iha ihb =>
    intro n env h
    by_cases isConst : ∃ v, a = .const v
    · obtain ⟨v, rfl⟩ := isConst
      rw [exprCircuit] at h ⊢
      rw [FormalCircuit.mapOut_output, Lin.eval_smul, ihb n env h]
      rfl
    by_cases isConstR : ∃ v, b = .const v
    · obtain ⟨v, rfl⟩ := isConstR
      rw [exprCircuit_mul_right wire a v fun u h => isConst ⟨u, h⟩] at h ⊢
      rw [FormalCircuit.mapOut_output, Lin.eval_smul, iha n env h, mul_comm]
      rfl
    rw [exprCircuit_mul wire a b (fun v h => isConst ⟨v, h⟩) fun v h => isConstR ⟨v, h⟩] at h ⊢
    obtain ⟨ha, hrest⟩ := (FormalCircuit.andThen_spec _ _ n env).mp h
    obtain ⟨hb, hm⟩ := (FormalCircuit.andThen_spec _ _ _ env).mp hrest
    rw [FormalCircuit.andThen_output, FormalCircuit.andThen_output]
    refine hm.trans ?_
    rw [iha n env ha, ihb _ env hb]
    rfl

/-- The circuit has no precondition. -/
theorem exprCircuit_noPre (e : Expr) : (exprCircuit wire e).NoPre := by
  induction e with
  | var _ => exact fun _ _ => trivial
  | const _ => exact fun _ _ => trivial
  | add a b iha ihb =>
    rw [exprCircuit]
    exact FormalCircuit.andThen_noPre iha fun _ => ihb
  | mul a b iha ihb =>
    by_cases isConst : ∃ v, a = .const v
    · obtain ⟨v, rfl⟩ := isConst
      rw [exprCircuit]
      exact ihb
    by_cases isConstR : ∃ v, b = .const v
    · obtain ⟨v, rfl⟩ := isConstR
      rw [exprCircuit_mul_right wire a v fun u h => isConst ⟨u, h⟩]
      exact iha
    rw [exprCircuit_mul wire a b (fun v h => isConst ⟨v, h⟩) fun v h => isConstR ⟨v, h⟩]
    exact FormalCircuit.andThen_noPre iha fun _ =>
      FormalCircuit.andThen_noPre ihb fun _ _ _ => trivial

/-! ### Constraints -/

/-- The form `x` is zero: one row. -/
def isZeroCircuit (x : Lin Q) : FormalCircuit Q Unit where
  main := Program.assertRow (Row.equal x 0)
  Assumptions n := x.DependsBelow n
  Spec _ env := x.eval env = 0
  Pre _ env := x.eval env = 0
  next_eq _ := rfl
  sound _ env _ h := by
    have row := h (Row.equal x 0) (List.mem_singleton_self _)
    rw [Row.equal_holds, Lin.eval_zero] at row
    exact row
  complete _ env _ hp := ⟨fun _ _ => rfl, fun r hr => by
    rw [List.mem_singleton.mp hr, Row.equal_holds, Lin.eval_zero]
    exact hp⟩
  rows_depend n ha r hr := by
    rw [List.mem_singleton.mp hr]
    exact (Row.equal_dependsBelow ha (Lin.dependsBelow_zero n)).mono (Nat.le_add_right _ _)

/-! ### A product of two linear forms that is zero -/

/-- A polynomial with no product of two polynomials, so a linear form. -/
def linear : Expr → Bool
  | .var _ => true
  | .const _ => true
  | .add a b => linear a && linear b
  | .mul (.const _) b => linear b
  | .mul a (.const _) => linear a
  | .mul _ _ => false

/-- The linear form of a polynomial with no product of two polynomials. -/
def linOf : Expr → Lin Q
  | .var i => wire i
  | .const v => .ofConst v
  | .add a b => linOf a + linOf b
  | .mul (.const v) b => Lin.smul v (linOf b)
  | .mul a (.const v) => Lin.smul v (linOf a)
  | .mul _ _ => 0

theorem linOf_mul_right (a : Expr) (v : F) (left : ∀ u, a ≠ .const u) :
    linOf wire (.mul a (.const v)) = Lin.smul v (linOf wire a) := by
  cases a with
  | const u => exact absurd rfl (left u)
  | _ => rfl

theorem linear_mul_right (a : Expr) (v : F) (left : ∀ u, a ≠ .const u) :
    linear (.mul a (.const v)) = linear a := by
  cases a with
  | const u => exact absurd rfl (left u)
  | _ => rfl

theorem linear_mul (a b : Expr) (left : ∀ v, a ≠ .const v) (right : ∀ v, b ≠ .const v) :
    linear (.mul a b) = false := by
  cases a with
  | const v => exact absurd rfl (left v)
  | _ =>
    cases b with
    | const v => exact absurd rfl (right v)
    | _ => rfl

/-- A linear polynomial's form takes the polynomial's value at the wires' values. -/
theorem linOf_eval {env : Circuit.Env Q} : ∀ e : Expr, linear e = true →
    (linOf wire e).eval env = e.eval (wireValues wire env)
  | .var _, _ => rfl
  | .const v, _ => Lin.eval_ofConst (env := env) v
  | .add a b, h => by
    simp only [linear, Bool.and_eq_true] at h
    rw [linOf, Lin.eval_add, linOf_eval a h.1, linOf_eval b h.2]
    rfl
  | .mul a b, h => by
    by_cases isConst : ∃ v, a = .const v
    · obtain ⟨v, rfl⟩ := isConst
      rw [linOf, Lin.eval_smul, linOf_eval b h]
      rfl
    by_cases isConstR : ∃ v, b = .const v
    · obtain ⟨v, rfl⟩ := isConstR
      rw [linear_mul_right a v fun u h => isConst ⟨u, h⟩] at h
      rw [linOf_mul_right wire a v fun u h => isConst ⟨u, h⟩, Lin.eval_smul, linOf_eval a h,
        mul_comm]
      rfl
    rw [linear_mul a b (fun v h => isConst ⟨v, h⟩) fun v h => isConstR ⟨v, h⟩] at h
    exact absurd h Bool.false_ne_true

/-- With wires that depend only on the columns below `n`, so does every form. -/
theorem linOf_dependsBelow {n : ℕ} (hw : ∀ i, (wire i).DependsBelow n) :
    ∀ e : Expr, (linOf wire e).DependsBelow n
  | .var i => hw i
  | .const v => Lin.dependsBelow_ofConst v n
  | .add a b => (linOf_dependsBelow hw a).add (linOf_dependsBelow hw b)
  | .mul a b => by
    by_cases isConst : ∃ v, a = .const v
    · obtain ⟨v, rfl⟩ := isConst
      exact (linOf_dependsBelow hw b).smul v
    by_cases isConstR : ∃ v, b = .const v
    · obtain ⟨v, rfl⟩ := isConstR
      rw [linOf_mul_right wire a v fun u h => isConst ⟨u, h⟩]
      exact (linOf_dependsBelow hw a).smul v
    cases a with
    | const v => exact absurd ⟨v, rfl⟩ isConst
    | _ =>
      cases b with
      | const v => exact absurd ⟨v, rfl⟩ isConstR
      | _ => exact Lin.dependsBelow_zero n

/-- `e` as `x · y + z` with linear `x`, `y` and `z`, when `e` has at most one product of two
polynomials and that product's factors are linear. -/
def bilinearForm : Expr → Option (Expr × Expr × Expr)
  | .add a b =>
    if linear a then (bilinearForm b).map fun p => (p.1, p.2.1, .add a p.2.2)
    else if linear b then (bilinearForm a).map fun p => (p.1, p.2.1, .add p.2.2 b)
    else none
  | .mul (.const v) b => (bilinearForm b).map fun p => (.mul (.const v) p.1, p.2.1, .mul (.const v) p.2.2)
  | .mul a (.const v) => (bilinearForm a).map fun p => (.mul (.const v) p.1, p.2.1, .mul (.const v) p.2.2)
  | .mul a b => if linear a && linear b then some (a, b, .const 0) else none
  | e => some (.const 0, .const 0, e)

theorem bilinearForm_mul_right (a : Expr) (v : F) (left : ∀ u, a ≠ .const u) :
    bilinearForm (.mul a (.const v)) =
      (bilinearForm a).map fun p => (.mul (.const v) p.1, p.2.1, .mul (.const v) p.2.2) := by
  cases a with
  | const u => exact absurd rfl (left u)
  | _ => rfl

theorem bilinearForm_mul (a b : Expr) (left : ∀ v, a ≠ .const v) (right : ∀ v, b ≠ .const v) :
    bilinearForm (.mul a b) = if linear a && linear b then some (a, b, .const 0) else none := by
  cases a with
  | const v => exact absurd rfl (left v)
  | _ =>
    cases b with
    | const v => exact absurd rfl (right v)
    | _ => rfl

open Fin.CommRing in
/-- The three polynomials are linear, and `e` is `x · y + z` at every assignment. -/
theorem bilinearForm_eq : ∀ {e x y z : Expr}, bilinearForm e = some (x, y, z) →
    linear x = true ∧ linear y = true ∧ linear z = true ∧
      ∀ env, e.eval env = x.eval env * y.eval env + z.eval env
  | .var _, x, y, z, h => by
    simp only [bilinearForm, Option.some.injEq, Prod.mk.injEq] at h
    obtain ⟨rfl, rfl, rfl⟩ := h
    exact ⟨rfl, rfl, rfl, fun env => by simp [Expr.eval]⟩
  | .const _, x, y, z, h => by
    simp only [bilinearForm, Option.some.injEq, Prod.mk.injEq] at h
    obtain ⟨rfl, rfl, rfl⟩ := h
    exact ⟨rfl, rfl, rfl, fun env => by simp [Expr.eval]⟩
  | .add a b, x, y, z, h => by
    simp only [bilinearForm] at h
    split_ifs at h with ha hb
    · obtain ⟨⟨x', y', z'⟩, hp, he⟩ := Option.map_eq_some_iff.mp h
      simp only [Prod.mk.injEq] at he
      obtain ⟨rfl, rfl, rfl⟩ := he
      obtain ⟨hx, hy, hz, hv⟩ := bilinearForm_eq hp
      refine ⟨hx, hy, by simp [linear, ha, hz], fun env => ?_⟩
      simp only [Expr.eval, hv env]
      ring
    · obtain ⟨⟨x', y', z'⟩, hp, he⟩ := Option.map_eq_some_iff.mp h
      simp only [Prod.mk.injEq] at he
      obtain ⟨rfl, rfl, rfl⟩ := he
      obtain ⟨hx, hy, hz, hv⟩ := bilinearForm_eq hp
      refine ⟨hx, hy, by simp [linear, hb, hz], fun env => ?_⟩
      simp only [Expr.eval, hv env]
      ring
  | .mul a b, x, y, z, h => by
    by_cases isConst : ∃ v, a = .const v
    · obtain ⟨v, rfl⟩ := isConst
      simp only [bilinearForm] at h
      obtain ⟨⟨x', y', z'⟩, hp, he⟩ := Option.map_eq_some_iff.mp h
      simp only [Prod.mk.injEq] at he
      obtain ⟨rfl, rfl, rfl⟩ := he
      obtain ⟨hx, hy, hz, hv⟩ := bilinearForm_eq hp
      refine ⟨by simpa [linear] using hx, hy, by simpa [linear] using hz, fun env => ?_⟩
      simp only [Expr.eval, hv env]
      ring
    by_cases isConstR : ∃ v, b = .const v
    · obtain ⟨v, rfl⟩ := isConstR
      rw [bilinearForm_mul_right a v fun u h => isConst ⟨u, h⟩] at h
      obtain ⟨⟨x', y', z'⟩, hp, he⟩ := Option.map_eq_some_iff.mp h
      simp only [Prod.mk.injEq] at he
      obtain ⟨rfl, rfl, rfl⟩ := he
      obtain ⟨hx, hy, hz, hv⟩ := bilinearForm_eq hp
      refine ⟨by simpa [linear] using hx, hy, by simpa [linear] using hz, fun env => ?_⟩
      simp only [Expr.eval, hv env]
      ring
    rw [bilinearForm_mul a b (fun v h => isConst ⟨v, h⟩) fun v h => isConstR ⟨v, h⟩] at h
    split_ifs at h with hl
    simp only [Option.some.injEq, Prod.mk.injEq] at h
    obtain ⟨rfl, rfl, rfl⟩ := h
    simp only [Bool.and_eq_true] at hl
    exact ⟨hl.1, hl.2, rfl, fun env => by simp [Expr.eval]⟩

/-- `x · y + z = 0`: one row `x · y = −z` (`Row.product`), with no column. -/
def directCircuit (x y z : Lin Q) : FormalCircuit Q Unit where
  main := Program.assertRow (Row.product x y (-z))
  Assumptions n := x.DependsBelow n ∧ y.DependsBelow n ∧ z.DependsBelow n
  Spec _ env := x.eval env * y.eval env + z.eval env = 0
  Pre _ env := x.eval env * y.eval env + z.eval env = 0
  next_eq _ := rfl
  sound _ env _ h := by
    have row := h (Row.product x y (-z)) (List.mem_singleton_self _)
    rw [Row.product_holds, Lin.eval_neg] at row
    rw [row, neg_add_cancel]
  complete _ env _ hp := ⟨fun _ _ => rfl, fun r hr => by
    rw [List.mem_singleton.mp hr, Row.product_holds, Lin.eval_neg]
    exact eq_neg_of_add_eq_zero_left hp⟩
  rows_depend n ha r hr := by
    rw [List.mem_singleton.mp hr]
    exact (Row.product_dependsBelow ha.1 ha.2.1 ha.2.2.neg).mono
      (Nat.le_add_right _ _)

/-- The polynomial `e` is zero at the wires' values. A polynomial `x · y + z` with linear `x`, `y`
and `z` is one row (`directCircuit`), and any other polynomial is its form (`exprCircuit`) and one
row. -/
def zeroCircuit (e : Expr) : FormalCircuit Q Unit :=
  match bilinearForm e with
  | some (x, y, z) => directCircuit (linOf wire x) (linOf wire y) (linOf wire z)
  | none => (exprCircuit wire e).andThen isZeroCircuit

/-- Every polynomial of `es` is zero at the wires' values. -/
def constraintsCircuit (es : List Expr) : FormalCircuit Q (List Unit) :=
  listFC (es.map (zeroCircuit wire))

theorem zeroCircuit_sound (e : Expr) {n : ℕ} {env : Circuit.Env Q} (h : (zeroCircuit wire e).Spec n env) :
    e.eval (wireValues wire env) = 0 := by
  cases h1 : bilinearForm e with
  | some xyz =>
    obtain ⟨x, y, z⟩ := xyz
    simp only [zeroCircuit, h1] at h
    obtain ⟨hx, hy, hz, hv⟩ := bilinearForm_eq h1
    rw [hv, ← linOf_eval wire x hx, ← linOf_eval wire y hy, ← linOf_eval wire z hz]
    exact h
  | none =>
    simp only [zeroCircuit, h1] at h
    obtain ⟨he, hz⟩ := (FormalCircuit.andThen_spec _ _ n env).mp h
    rw [← exprCircuit_sound wire e n env he]
    exact hz

theorem zeroCircuit_assumptions (e : Expr) {n : ℕ} (hw : ∀ i, (wire i).DependsBelow n) :
    (zeroCircuit wire e).Assumptions n := by
  cases h1 : bilinearForm e with
  | some xyz =>
    obtain ⟨x, y, z⟩ := xyz
    simp only [zeroCircuit, h1]
    exact ⟨linOf_dependsBelow wire hw _, linOf_dependsBelow wire hw _, linOf_dependsBelow wire hw _⟩
  | none =>
    simp only [zeroCircuit, h1]
    have h := exprCircuit_assumptions wire e n hw
    exact ⟨h.1, h.2⟩

/-- When `e` is zero at the wires' values, the circuit's precondition holds. -/
theorem zeroCircuit_pre (e : Expr) {n : ℕ} {env : Circuit.Env Q} (hw : ∀ i, (wire i).DependsBelow n)
    (hold : e.eval (wireValues wire env) = 0) : (zeroCircuit wire e).Pre n env := by
  cases h1 : bilinearForm e with
  | some xyz =>
    obtain ⟨x, y, z⟩ := xyz
    simp only [zeroCircuit, h1]
    obtain ⟨hx, hy, hz, hv⟩ := bilinearForm_eq h1
    show (linOf wire x).eval env * (linOf wire y).eval env + (linOf wire z).eval env = 0
    rw [linOf_eval wire x hx, linOf_eval wire y hy, linOf_eval wire z hz, ← hv]
    exact hold
  | none =>
    simp only [zeroCircuit, h1]
    refine FormalCircuit.andThen_pre_of (exprCircuit_assumptions wire e n hw).1
      (exprCircuit_noPre wire e n env) fun env' he agree => ?_
    show ((exprCircuit wire e).main.output n).eval env' = 0
    rw [exprCircuit_sound wire e n env' he]
    have same : wireValues wire env' = wireValues wire env := funext fun i => (hw i) _ _ agree
    rw [same]
    exact hold

theorem constraintsCircuit_sound (es : List Expr) {n : ℕ} {env : Circuit.Env Q}
    (h : (constraintsCircuit wire es).Spec n env) : ConstraintsHold (wireValues wire env) es := by
  intro e he
  obtain ⟨m, hm⟩ := listFC_spec (es.map (zeroCircuit wire)) h (zeroCircuit wire e)
    (List.mem_map_of_mem he)
  exact zeroCircuit_sound wire e hm

theorem constraintsCircuit_assumptions (es : List Expr) {n : ℕ}
    (hw : ∀ i, (wire i).DependsBelow n) : (constraintsCircuit wire es).Assumptions n := by
  refine (listFC_assumptions (fun _ _ => True) (fun _ _ _ _ _ => trivial) _ n fun c hc m hm => ?_).1
  obtain ⟨e, -, rfl⟩ := List.mem_map.mp hc
  exact ⟨zeroCircuit_assumptions wire e fun i => (hw i).mono hm, trivial⟩

/-- When every polynomial is zero at the wires' values, the prover's assignment makes the rows
hold: the precondition at any start below which the wires lie. -/
theorem constraintsCircuit_pre : ∀ (es : List Expr) {n : ℕ} {env : Circuit.Env Q},
    (∀ i, (wire i).DependsBelow n) → ConstraintsHold (wireValues wire env) es →
      (constraintsCircuit wire es).Pre n env
  | [], _, _, _, _ => trivial
  | e :: es, n, env, hw, hold => by
    have hA := zeroCircuit_assumptions wire e hw
    have hz := zeroCircuit_pre wire e hw (hold e (List.mem_cons_self ..))
    have agree := ((zeroCircuit wire e).complete n env hA hz).1
    have same : wireValues wire (fill ((zeroCircuit wire e).main.ops n) env) =
        wireValues wire env := funext fun i => (hw i) _ _ fun j hj => agree j (Or.inl hj)
    refine ⟨hz, ?_⟩
    exact constraintsCircuit_pre es (fun i => (hw i).mono ((zeroCircuit wire e).le_next n))
      (by rw [same]; exact fun e' he' => hold e' (List.mem_cons_of_mem _ he'))

end ProtogaLattice.Exec.Memory
