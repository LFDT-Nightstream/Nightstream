import Mathlib.Algebra.BigOperators.Ring.List
import Mathlib.Data.ZMod.Defs
import ProtogaLattice.Implementation.Transcript.Hash.Poseidon2Rounds

/-!
# Circuits with proved meanings, over rows `a · b + s⁷ = c`

Decision records: `paper/decisions/DR-018-recursive-verifier.md`, item 3 and Phase 2, and
`paper/decisions/DR-032-superneo-gate.md`, which chose the row: SuperNeo's gate
`a · b − c + s⁷ = 0` (`NightstreamFPrime/Spec/ProductionRelation/GatePolynomial.lean` at `2e4818e`).
Adapted from SuperNeo's `NightstreamFPrime/Circuit/Basic.lean` (nightstream-fprime at `9e59fd5`,
Apache-2.0; see `NOTICE`), whose design credits Clean (Verified-zkEVM, MIT). SuperNeo's
constraints are polynomials of any degree. v1's step circuit has one row shape (DR-032), so here a
constraint is a row `a · b + s⁷ = c` over linear forms, and the bridge to v1's CCS
(`Proofs.Circuits.Assembly.Bridge`) puts each row on one CCS row.

* `Env q`: an assignment, column `i` at `i`. A form's constant is its own field, and the bridge
  puts it on column `0`, which holds `1`.
* `Lin`: a linear form `c + Σ a_i z_i`; `Row`: `a · b + s⁷ = c`, which `Row.Holds` at an assignment.
* `Expr`, `Recipe`: the prover's values as data (DR-018, Phase 6a). An expression is a constant, a
  form, a sum, difference or product, a power, a finite sum, or `Fin.ofNat` of a natural number
  after divisions and remainders by constants: one value's, or the number whose base-`q` digits
  are several values (`ofLimbs`). A recipe is one expression per column, or
  Poseidon2's S-box trace on its input forms. Every value reads only the assignment before its
  batch, so a recipe is a function of that assignment (`Recipe.values`), and Lean can export it.
* `Op`: a recipe for new columns from the assignment so far (`witness`), or a row.
* `Program q α`: a program from the next free column to a result, the next free column and its
  operations; `witness`, `assertRow`.
* `rows`, `width`, `fill`: a program's rows, how many columns it allocates, and the prover's
  assignment, each witness's values written in turn.
* `FormalCircuit`: a program with assumptions on where it starts, a meaning, soundness (its rows
  imply the meaning), completeness (filling its witnesses makes its rows hold and changes no
  column outside its own) and locality (each of its rows reads only columns below its end, so its
  rows hold alike on assignments that agree there, `local_rows`).
* `FormalCircuit.andThen`: two formal circuits in sequence, the second built from the first's
  result, their steps one after the other. Locality is what keeps the first's rows holding while
  the second fills its columns.
-/

namespace ProtogaLattice.Exec.Circuit

variable {q : ℕ}

/-- An assignment: column `i` at `i`. -/
abbrev Env (q : ℕ) := ℕ → Fin q

/-- A linear form `c + Σ a_i z_i`: its constant and its terms `(i, a_i)`. -/
structure Lin (q : ℕ) where
  const : Fin q
  terms : List (ℕ × Fin q)

variable [NeZero q]

namespace Lin

/-- The form's value at `env`. -/
def eval (f : Lin q) (env : Env q) : Fin q :=
  f.const + (f.terms.map fun t => t.2 * env t.1).sum

instance : Zero (Lin q) := ⟨⟨0, []⟩⟩

instance : Add (Lin q) := ⟨fun f g => ⟨f.const + g.const, f.terms ++ g.terms⟩⟩

/-- `a f`. -/
def smul (a : Fin q) (f : Lin q) : Lin q :=
  ⟨a * f.const, f.terms.map fun t => (t.1, a * t.2)⟩

/-- Column `i`. -/
def var (i : ℕ) : Lin q :=
  ⟨0, [(i, 1)]⟩

/-- The constant `a`. -/
def ofConst (a : Fin q) : Lin q :=
  ⟨a, []⟩

instance : Neg (Lin q) := ⟨smul (-1)⟩

instance : Sub (Lin q) := ⟨fun f g => f + -g⟩

variable (env : Env q)

@[simp] theorem eval_zero : (0 : Lin q).eval env = 0 := by
  show (0 : Fin q) + (([] : List (ℕ × Fin q)).map fun t => t.2 * env t.1).sum = 0
  simp

@[simp] theorem eval_add (f g : Lin q) : (f + g).eval env = f.eval env + g.eval env := by
  show f.const + g.const + ((f.terms ++ g.terms).map fun t => t.2 * env t.1).sum = _
  rw [List.map_append, List.sum_append, eval, eval, add_add_add_comm]

@[simp] theorem eval_smul (a : Fin q) (f : Lin q) : (smul a f).eval env = a * f.eval env := by
  simp only [eval, smul, List.map_map, Function.comp_def, mul_add]
  rw [← List.sum_map_mul_left]
  simp only [mul_assoc]

@[simp] theorem eval_var (i : ℕ) : (var i : Lin q).eval env = env i := by
  simp [eval, var]

@[simp] theorem eval_ofConst (a : Fin q) : (ofConst a).eval env = a := by
  simp [eval, ofConst]

@[simp] theorem eval_neg (f : Lin q) : (-f).eval env = -f.eval env := by
  show (smul (-1) f).eval env = _
  rw [eval_smul, neg_one_mul]

@[simp] theorem eval_sub (f g : Lin q) : (f - g).eval env = f.eval env - g.eval env := by
  show (f + -g).eval env = _
  rw [eval_add, eval_neg, sub_eq_add_neg]

/-- `(i, a)` added to the terms `L`: into the term of column `i` if there is one. -/
def insertTerm (t : ℕ × Fin q) : List (ℕ × Fin q) → List (ℕ × Fin q)
  | [] => [t]
  | u :: us => if u.1 = t.1 then (u.1, u.2 + t.2) :: us else u :: insertTerm t us

theorem sum_insertTerm (t : ℕ × Fin q) : ∀ L : List (ℕ × Fin q),
    ((insertTerm t L).map fun u => u.2 * env u.1).sum = t.2 * env t.1 + (L.map fun u => u.2 * env u.1).sum
  | [] => by simp [insertTerm]
  | u :: us => by
    unfold insertTerm
    split_ifs with h
    · simp only [List.map_cons, List.sum_cons, h, add_mul]
      rw [add_assoc, add_left_comm]
    · simp only [List.map_cons, List.sum_cons, sum_insertTerm t us]
      rw [add_left_comm]

/-- The form with one term per column, the same value: products of forms stay small. -/
def compact (f : Lin q) : Lin q :=
  ⟨f.const, f.terms.foldr insertTerm []⟩

@[simp] theorem eval_compact (f : Lin q) : f.compact.eval env = f.eval env := by
  have h : ∀ L : List (ℕ × Fin q), ((L.foldr insertTerm []).map fun u => u.2 * env u.1).sum =
      (L.map fun u => u.2 * env u.1).sum := fun L => by
    induction L with
    | nil => rfl
    | cons t L ih => rw [List.foldr_cons, sum_insertTerm, ih, List.map_cons, List.sum_cons]
  rw [compact, eval, eval, h]

theorem map_eval_compact (L : List (Lin q)) :
    (L.map compact).map (fun f => f.eval env) = L.map fun f => f.eval env := by
  rw [List.map_map]
  exact List.map_congr_left fun f _ => eval_compact env f

/-- The form's value depends only on the columns below `n`. -/
def DependsBelow (f : Lin q) (n : ℕ) : Prop :=
  ∀ env env' : Env q, (∀ i < n, env i = env' i) → f.eval env = f.eval env'

/-- A form whose terms read only columns below `n` depends only on them. -/
theorem dependsBelow_of_terms {f : Lin q} {n : ℕ} (hf : ∀ t ∈ f.terms, t.1 < n) :
    f.DependsBelow n := fun env env' h => by
  unfold eval
  congr 2
  exact List.map_congr_left fun t ht => by rw [h t.1 (hf t ht)]

theorem DependsBelow.mono {f : Lin q} {n m : ℕ} (hf : f.DependsBelow n) (h : n ≤ m) :
    f.DependsBelow m :=
  fun env env' h' => hf env env' fun i hi => h' i (lt_of_lt_of_le hi h)

theorem DependsBelow.add {f g : Lin q} {n : ℕ} (hf : f.DependsBelow n) (hg : g.DependsBelow n) :
    (f + g).DependsBelow n := fun env env' h => by
  rw [eval_add, eval_add, hf env env' h, hg env env' h]

theorem DependsBelow.sub {f g : Lin q} {n : ℕ} (hf : f.DependsBelow n) (hg : g.DependsBelow n) :
    (f - g).DependsBelow n := fun env env' h => by
  rw [eval_sub, eval_sub, hf env env' h, hg env env' h]

theorem DependsBelow.neg {f : Lin q} {n : ℕ} (hf : f.DependsBelow n) : (-f).DependsBelow n :=
  fun env env' h => by rw [eval_neg, eval_neg, hf env env' h]

theorem DependsBelow.smul {f : Lin q} {n : ℕ} (a : Fin q) (hf : f.DependsBelow n) :
    (smul a f).DependsBelow n := fun env env' h => by
  rw [eval_smul, eval_smul, hf env env' h]

theorem dependsBelow_ofConst (a : Fin q) (n : ℕ) : (ofConst a).DependsBelow n :=
  fun env env' _ => by rw [eval_ofConst, eval_ofConst]

theorem dependsBelow_zero (n : ℕ) : (0 : Lin q).DependsBelow n :=
  fun env env' _ => by rw [eval_zero, eval_zero]

theorem DependsBelow.compact {f : Lin q} {n : ℕ} (hf : f.DependsBelow n) : f.compact.DependsBelow n :=
  fun env env' h => by rw [eval_compact, eval_compact, hf env env' h]

theorem dependsBelow_var {i n : ℕ} (h : i < n) : (var i : Lin q).DependsBelow n :=
  fun env env' h' => by rw [eval_var, eval_var, h' i h]

end Lin

/-- A row `a · b + s⁷ = c`. -/
structure Row (q : ℕ) where
  a : Lin q
  b : Lin q
  c : Lin q
  s : Lin q

/-- The row holds at `env`. -/
def Row.Holds (r : Row q) (env : Env q) : Prop :=
  r.a.eval env * r.b.eval env + r.s.eval env ^ 7 = r.c.eval env

/-- `r` holds at `env` exactly when `r'` holds at `env'`, when their forms' values agree. -/
theorem Row.holds_congr {r r' : Row q} {env env' : Env q} (ha : r.a.eval env = r'.a.eval env')
    (hb : r.b.eval env = r'.b.eval env') (hc : r.c.eval env = r'.c.eval env')
    (hs : r.s.eval env = r'.s.eval env') :
    r.Holds env ↔ r'.Holds env' := by
  rw [Row.Holds, Row.Holds, ha, hb, hc, hs]

/- From here on a proof reads a row through `Row.holds_congr` or through what `Implementation.Circuits.Rows.Rows` proves
of the row's builder, or it unfolds `Row.Holds` by name. -/
attribute [irreducible] Row.Holds

/-- Every row holds at `env`. -/
def RowsHold (env : Env q) (rows : List (Row q)) : Prop :=
  ∀ r ∈ rows, r.Holds env

@[simp] theorem rowsHold_nil (env : Env q) : RowsHold env [] := by
  simp [RowsHold]

@[simp] theorem rowsHold_cons (env : Env q) (r : Row q) (rows : List (Row q)) :
    RowsHold env (r :: rows) ↔ r.Holds env ∧ RowsHold env rows := by
  simp [RowsHold]

@[simp] theorem rowsHold_append (env : Env q) (a b : List (Row q)) :
    RowsHold env (a ++ b) ↔ RowsHold env a ∧ RowsHold env b := by
  simp only [RowsHold, List.mem_append]
  exact ⟨fun h => ⟨fun r hr => h r (Or.inl hr), fun r hr => h r (Or.inr hr)⟩,
    fun h r hr => hr.elim (h.1 r) (h.2 r)⟩

/-- Each of the row's four forms depends only on the columns below `n`. -/
def Row.DependsBelow (r : Row q) (n : ℕ) : Prop :=
  r.a.DependsBelow n ∧ r.b.DependsBelow n ∧ r.c.DependsBelow n ∧ r.s.DependsBelow n

theorem Row.DependsBelow.mono {r : Row q} {n m : ℕ} (hr : r.DependsBelow n) (h : n ≤ m) :
    r.DependsBelow m :=
  ⟨hr.1.mono h, hr.2.1.mono h, hr.2.2.1.mono h, hr.2.2.2.mono h⟩

/-- Rows whose forms depend only on the columns below `n` hold alike on assignments that agree
below `n`. -/
theorem rowsHold_congr {rows : List (Row q)} {n : ℕ} (hd : ∀ r ∈ rows, r.DependsBelow n)
    {env env' : Env q} (h : ∀ i < n, env i = env' i) : RowsHold env rows ↔ RowsHold env' rows := by
  have key : ∀ r ∈ rows, (r.Holds env ↔ r.Holds env') := fun r hr =>
    Row.holds_congr ((hd r hr).1 env env' h) ((hd r hr).2.1 env env' h) ((hd r hr).2.2.1 env env' h)
      ((hd r hr).2.2.2 env env' h)
  exact ⟨fun hr r hm => (key r hm).mp (hr r hm), fun hr r hm => (key r hm).mpr (hr r hm)⟩

/- From here on a proof that a row is local goes through `rowsHold_congr` and what `Implementation.Circuits.Rows.Rows`
proves of the row's builder. -/
attribute [irreducible] Row.DependsBelow

/-- A step on a value's natural number: division or remainder by a constant. -/
inductive NatOp
  | div (d : ℕ)
  | mod (d : ℕ)

/-- The step on `v`. -/
def NatOp.apply : NatOp → ℕ → ℕ
  | .div d, v => v / d
  | .mod d, v => v % d

/-- An expression for one column's value, over the assignment before its batch. -/
inductive Expr (q : ℕ)
  | const (c : Fin q)
  | lin (f : Lin q)
  | add (a b : Expr q)
  | sub (a b : Expr q)
  | mul (a b : Expr q)
  | pow (a : Expr q) (k : ℕ)
  | sum (n : ℕ) (f : Fin n → Expr q)
  | ofNat (a : Expr q) (ops : List NatOp)
  | ofLimbs (n : ℕ) (f : Fin n → Expr q) (ops : List NatOp)

/-- The expression's value at `env`: `ofNat a ops` applies `ops` in order to `a`'s value as a
natural number below `q`, and `ofLimbs n f ops` to the natural number whose base-`q` digits, least
significant first, are the values of `f`. -/
def Expr.eval : Expr q → Env q → Fin q
  | .const c, _ => c
  | .lin f, env => f.eval env
  | .add a b, env => a.eval env + b.eval env
  | .sub a b, env => a.eval env - b.eval env
  | .mul a b, env => a.eval env * b.eval env
  | .pow a k, env => a.eval env ^ k
  | .sum n f, env => Fin.foldl n (fun s i => s + (f i).eval env) 0
  | .ofNat a ops, env => Fin.ofNat q (ops.foldl (fun v o => o.apply v) (a.eval env).val)
  | .ofLimbs n f ops, env => Fin.ofNat q (ops.foldl (fun v o => o.apply v)
    (Fin.foldr n (fun i v => ((f i).eval env).val + q * v) 0))

/-- A batch's values: an expression per column, or Poseidon2's S-box trace on the forms `xs`, one
column `a³` per S-box in the order the run meets them. -/
inductive Recipe (q : ℕ)
  | exprs (e : ℕ → Expr q)
  | perm (P : Poseidon2.Params) (xs : List (Lin q))

/-- The recipe's value for column `i` of its batch, at the assignment before the batch. -/
def Recipe.values : Recipe q → Env q → ℕ → Fin q
  | .exprs e, env, i => (e i).eval env
  | .perm P xs, env, i =>
    (Poseidon2.traceRun P (xs.map (·.eval env))).2.getD i 0 ^ 7

@[simp] theorem Recipe.values_exprs (e : ℕ → Expr q) (env : Env q) (i : ℕ) :
    (Recipe.exprs e).values env i = (e i).eval env := rfl

/-- A step of a program: the prover's recipe for the `count` columns from `start`, over the
assignment so far, or a row. -/
inductive Op (q : ℕ) [NeZero q]
  | witness (start count : ℕ) (recipe : Recipe q)
  | row (r : Row q)

namespace Op

/-- The columns the step allocates. -/
def width : Op q → ℕ
  | .witness _ count _ => count
  | .row _ => 0

/-- The rows the step puts in the CCS. -/
def rows : Op q → List (Row q)
  | .witness .. => []
  | .row r => [r]

/-- The prover's assignment after the step: a witness writes its recipe's values over its columns. -/
def fill : Op q → Env q → Env q
  | .witness start count recipe, env => fun i =>
    if start ≤ i ∧ i < start + count then recipe.values env (i - start) else env i
  | .row _, env => env

end Op

/-- A program's rows. -/
def rows (ops : List (Op q)) : List (Row q) :=
  ops.flatMap Op.rows

/-- The columns a program allocates. -/
def width (ops : List (Op q)) : ℕ :=
  (ops.map Op.width).sum

/-- `width` as a left fold, which compiled code runs in constant stack. -/
def widthImpl (ops : List (Op q)) : ℕ :=
  ops.foldl (fun n o => n + o.width) 0

theorem foldl_width (ops : List (Op q)) (n : ℕ) :
    ops.foldl (fun n o => n + o.width) n = n + width ops := by
  induction ops generalizing n with
  | nil => simp [width]
  | cons o ops ih => simp [width, ih, Nat.add_assoc]

@[csimp] theorem width_eq : @width = @widthImpl := by
  funext q _ ops
  simp [widthImpl, foldl_width]

/-- The prover's assignment after a program. -/
def fill (ops : List (Op q)) (env : Env q) : Env q :=
  ops.foldl (fun e o => o.fill e) env

@[simp] theorem rows_nil : rows ([] : List (Op q)) = [] := rfl

@[simp] theorem rows_append (a b : List (Op q)) : rows (a ++ b) = rows a ++ rows b := by
  simp [rows]

@[simp] theorem width_nil : width ([] : List (Op q)) = 0 := rfl

@[simp] theorem width_append (a b : List (Op q)) : width (a ++ b) = width a + width b := by
  simp [width]

@[simp] theorem fill_nil (env : Env q) : fill [] env = env := rfl

@[simp] theorem fill_append (a b : List (Op q)) (env : Env q) :
    fill (a ++ b) env = fill b (fill a env) := by
  simp [fill, List.foldl_append]

/-- `after` equals `before` outside the `count` columns from `start`. -/
def AgreesOutside (before after : Env q) (start count : ℕ) : Prop :=
  ∀ i, i < start ∨ start + count ≤ i → after i = before i

omit [NeZero q] in
theorem AgreesOutside.trans {a b c : Env q} {start m k : ℕ} (h₁ : AgreesOutside a b start m)
    (h₂ : AgreesOutside b c (start + m) k) : AgreesOutside a c start (m + k) := by
  intro i hi
  rcases hi with hi | hi
  · rw [h₂ i (Or.inl (by omega)), h₁ i (Or.inl hi)]
  · rw [h₂ i (Or.inr (by omega)), h₁ i (Or.inr (by omega))]

/-- A program: from the next free column, its result, the next free column and its steps. -/
def Program (q : ℕ) [NeZero q] (α : Type) := ℕ → α × ℕ × List (Op q)

namespace Program

variable {α β : Type}

instance : Monad (Program q) where
  pure a := fun n => (a, n, [])
  bind c f := fun n =>
    let (a, n₁, ops₁) := c n
    let (b, n₂, ops₂) := f a n₁
    (b, n₂, ops₁ ++ ops₂)

/-- The program's result from `n`. -/
def output (c : Program q α) (n : ℕ) : α := (c n).1

/-- The next free column after the program, from `n`. -/
def next (c : Program q α) (n : ℕ) : ℕ := (c n).2.1

/-- The program's steps from `n`. -/
def ops (c : Program q α) (n : ℕ) : List (Op q) := (c n).2.2

/-- `count` new columns with the prover's recipe, as forms. -/
def witness (count : ℕ) (recipe : Recipe q) : Program q (ℕ → Lin q) := fun n =>
  (fun j => Lin.var (n + j), n + count, [.witness n count recipe])

/-- The row `r`. -/
def assertRow (r : Row q) : Program q Unit := fun n =>
  ((), n, [.row r])

@[simp] theorem pure_apply (a : α) (n : ℕ) : (pure a : Program q α) n = (a, n, []) := rfl

@[simp] theorem bind_apply (c : Program q α) (f : α → Program q β) (n : ℕ) :
    (c >>= f) n = ((f (c n).1 (c n).2.1).1, (f (c n).1 (c n).2.1).2.1,
      (c n).2.2 ++ (f (c n).1 (c n).2.1).2.2) := rfl

end Program

theorem rows_map_row (rs : List (Row q)) : rows (rs.map Op.row) = rs := by
  induction rs with
  | nil => rfl
  | cons r rs ih =>
    simp only [List.map_cons, rows, List.flatMap_cons, Op.rows] at ih ⊢
    rw [ih]
    rfl

theorem fill_map_row (rs : List (Row q)) (env : Env q) : fill (rs.map Op.row) env = env := by
  induction rs generalizing env with
  | nil => rfl
  | cons r rs ih => exact ih env

theorem width_map_row (rs : List (Row q)) : width (rs.map Op.row) = 0 := by
  induction rs with
  | nil => rfl
  | cons r rs ih =>
    simp only [List.map_cons, width, List.sum_cons, Op.width] at ih ⊢
    omega

/-- A program of one witness batch of `k n` columns from `n`, the prover's values from the recipe
`vals`, then the rows `rs n`, with the result `out n`. -/
def Program.batch {β : Type} (k : ℕ → ℕ) (vals : Recipe q) (rs : ℕ → List (Row q))
    (out : ℕ → β) : Program q β := fun n =>
  (out n, n + k n, .witness n (k n) vals :: (rs n).map .row)

section Batch

variable {β : Type} (k : ℕ → ℕ) (vals : Recipe q) (rs : ℕ → List (Row q)) (out : ℕ → β)
  (n : ℕ)

theorem rows_batch : rows ((Program.batch k vals rs out).ops n) = rs n := by
  show rows ([Op.witness n (k n) vals] ++ (rs n).map Op.row) = _
  rw [rows_append, rows_map_row]
  rfl

theorem width_batch : width ((Program.batch k vals rs out).ops n) = k n := by
  show width ([Op.witness n (k n) vals] ++ (rs n).map Op.row) = _
  rw [width_append, width_map_row]
  simp [width, Op.width]

theorem next_batch : (Program.batch k vals rs out).next n = n + width ((Program.batch k vals rs out).ops n) := by
  rw [width_batch]
  rfl

theorem fill_batch (env : Env q) (i : ℕ) :
    fill ((Program.batch k vals rs out).ops n) env i =
      if n ≤ i ∧ i < n + k n then vals.values env (i - n) else env i := by
  show fill ([Op.witness n (k n) vals] ++ (rs n).map Op.row) env i = _
  rw [fill_append, fill_map_row]
  rfl

/-- A batch's assignment agrees with the one it starts from outside its own columns. -/
theorem agreesOutside_batch (env : Env q) :
    AgreesOutside env (fill ((Program.batch k vals rs out).ops n) env) n
      (width ((Program.batch k vals rs out).ops n)) := fun i hi => by
  rw [fill_batch, ite_eq_right (by rw [width_batch] at hi; omega)]

end Batch

/-- A program with a proved meaning. `Assumptions n` is what it needs of its start `n`, such as its
inputs depending only on the columns below `n`; `Spec n env` its meaning at `env`. Sound: its rows imply the
meaning. Complete: from an assignment that meets `Pre`, filling its witnesses makes its rows hold
and changes no column outside its own. Local: each of its rows reads only the columns below its
end. -/
structure FormalCircuit (q : ℕ) [NeZero q] (β : Type) where
  main : Program q β
  Assumptions : ℕ → Prop
  Spec : ℕ → Env q → Prop
  /-- What completeness needs of the assignment it starts from, such as an asserted bit being a
  bit; nothing for a circuit that computes its results. -/
  Pre : ℕ → Env q → Prop := fun _ _ => True
  next_eq : ∀ n, main.next n = n + width (main.ops n)
  sound : ∀ n env, Assumptions n → RowsHold env (rows (main.ops n)) → Spec n env
  complete : ∀ n env, Assumptions n → Pre n env →
    AgreesOutside env (fill (main.ops n) env) n (width (main.ops n)) ∧
      RowsHold (fill (main.ops n) env) (rows (main.ops n))
  /-- Each of its rows reads only the columns below its end, so later columns cannot change it. -/
  rows_depend : ∀ n, Assumptions n → ∀ r ∈ rows (main.ops n), r.DependsBelow (n + width (main.ops n))

namespace FormalCircuit

variable {α β : Type}

/-- Its rows hold alike on assignments that agree below its end. -/
theorem local_rows (c : FormalCircuit q α) (n : ℕ) (ha : c.Assumptions n) (env env' : Env q)
    (h : ∀ i < n + width (c.main.ops n), env i = env' i) :
    RowsHold env (rows (c.main.ops n)) ↔ RowsHold env' (rows (c.main.ops n)) :=
  rowsHold_congr (c.rows_depend n ha) h

/-- A formal circuit with its result relabelled by `f`: the same steps and meaning. -/
def mapOut (c : FormalCircuit q α) (f : α → β) : FormalCircuit q β where
  main := fun n => let r := c.main n; (f r.1, r.2.1, r.2.2)
  Assumptions := c.Assumptions
  Spec := c.Spec
  Pre := c.Pre
  next_eq := c.next_eq
  sound := c.sound
  complete := c.complete
  rows_depend := c.rows_depend

/-- A circuit ends at or after its start. -/
theorem le_next (c : FormalCircuit q α) (n : ℕ) : n ≤ c.main.next n := by
  rw [c.next_eq]
  omega

@[simp] theorem mapOut_output (c : FormalCircuit q α) (f : α → β) (n : ℕ) :
    (c.mapOut f).main.output n = f (c.main.output n) := rfl

@[simp] theorem mapOut_next (c : FormalCircuit q α) (f : α → β) (n : ℕ) :
    (c.mapOut f).main.next n = c.main.next n := rfl

@[simp] theorem mapOut_ops (c : FormalCircuit q α) (f : α → β) (n : ℕ) :
    (c.mapOut f).main.ops n = c.main.ops n := rfl

/-- A result with no steps. -/
def pureFC (a : α) : FormalCircuit q α where
  main := pure a
  Assumptions _ := True
  Spec _ _ := True
  next_eq _ := rfl
  sound _ _ _ _ := trivial
  complete _ _ _ _ := ⟨fun _ _ => rfl, fun _ h => absurd h List.not_mem_nil⟩
  rows_depend _ _ _ h := absurd h List.not_mem_nil

/-- The program of `c₁` then `c₂` of its result: their steps in turn, so that a prover fills the
columns one batch after another. It runs each program once; reading each field by its own run would
cost a chain of `k` circuits about `3^k` runs. -/
def andThenMain (c₁ : FormalCircuit q α) (c₂ : α → FormalCircuit q β) : Program q β := fun n =>
  let r₁ := c₁.main n
  let r₂ := (c₂ r₁.1).main r₁.2.1
  (r₂.1, r₂.2.1, r₁.2.2 ++ r₂.2.2)

variable (c₁ : FormalCircuit q α) (c₂ : α → FormalCircuit q β) (n : ℕ)

theorem rows_andThenMain : rows ((andThenMain c₁ c₂).ops n) =
    rows (c₁.main.ops n) ++ rows ((c₂ (c₁.main.output n)).main.ops (c₁.main.next n)) :=
  rows_append _ _

theorem width_andThenMain : width ((andThenMain c₁ c₂).ops n) =
    width (c₁.main.ops n) + width ((c₂ (c₁.main.output n)).main.ops (c₁.main.next n)) :=
  width_append _ _

theorem fill_andThenMain (env : Env q) : fill ((andThenMain c₁ c₂).ops n) env =
    fill ((c₂ (c₁.main.output n)).main.ops (c₁.main.next n)) (fill (c₁.main.ops n) env) :=
  fill_append _ _ env

theorem next_andThenMain : (andThenMain c₁ c₂).next n =
    (c₂ (c₁.main.output n)).main.next (c₁.main.next n) := rfl

/-- Two formal circuits in sequence: `c₁`, then `c₂` of its result, from where `c₁` ends. It assumes
both circuits' assumptions at their starts, and means both meanings. -/
def andThen : FormalCircuit q β where
  main := andThenMain c₁ c₂
  Assumptions n := c₁.Assumptions n ∧ (c₂ (c₁.main.output n)).Assumptions (c₁.main.next n)
  Spec n env := c₁.Spec n env ∧ (c₂ (c₁.main.output n)).Spec (c₁.main.next n) env
  Pre n env := c₁.Pre n env ∧
    (c₂ (c₁.main.output n)).Pre (c₁.main.next n) (fill (c₁.main.ops n) env)
  next_eq n := by
    rw [next_andThenMain, width_andThenMain, (c₂ _).next_eq, c₁.next_eq]
    omega
  sound n env ha h := by
    rw [rows_andThenMain, rowsHold_append] at h
    exact ⟨c₁.sound n env ha.1 h.1, (c₂ _).sound _ env ha.2 h.2⟩
  complete n env ha hp := by
    obtain ⟨hag₁, hrows₁⟩ := c₁.complete n env ha.1 hp.1
    obtain ⟨hag₂, hrows₂⟩ :=
      (c₂ (c₁.main.output n)).complete (c₁.main.next n) (fill (c₁.main.ops n) env) ha.2 hp.2
    refine ⟨?_, ?_⟩
    · rw [fill_andThenMain, width_andThenMain]
      refine AgreesOutside.trans hag₁ ?_
      rw [← c₁.next_eq]
      exact hag₂
    · rw [rows_andThenMain, rowsHold_append, fill_andThenMain]
      refine ⟨(c₁.local_rows n ha.1 _ _ fun i hi => ?_).mp hrows₁, hrows₂⟩
      exact (hag₂ i (Or.inl (by rw [c₁.next_eq]; exact hi))).symm
  rows_depend n ha r hr := by
    rw [width_andThenMain]
    rw [rows_andThenMain, List.mem_append] at hr
    rcases hr with hr | hr
    · exact (c₁.rows_depend n ha.1 r hr).mono (by omega)
    · refine ((c₂ _).rows_depend _ ha.2 r hr).mono ?_
      rw [c₁.next_eq]
      omega

/-- A value through a sequence: from what `c₁`'s meaning says of its result, and what `c₂`'s says
of its own given that, at any start. -/
theorem andThen_value {c₁ : FormalCircuit q α} {c₂ : α → FormalCircuit q β} {n : ℕ} {env : Env q}
    {P : α → Prop} {Q : β → Prop}
    (h₁ : ∀ m, c₁.Spec m env → P (c₁.main.output m))
    (h₂ : ∀ a m, P a → (c₂ a).Spec m env → Q ((c₂ a).main.output m))
    (h : (c₁.andThen c₂).Spec n env) : Q ((c₁.andThen c₂).main.output n) :=
  h₂ _ _ (h₁ n h.1) h.2

/-- A conclusion from a sequence: from what `c₁`'s meaning says of its result, and the conclusion
from that and `c₂`'s meaning at any start. -/
theorem andThen_prop {c₁ : FormalCircuit q α} {c₂ : α → FormalCircuit q β} {n : ℕ} {env : Env q}
    {G : Prop} (P : α → Prop) (h₁ : ∀ m, c₁.Spec m env → P (c₁.main.output m))
    (h₂ : ∀ a m, P a → (c₂ a).Spec m env → G) (h : (c₁.andThen c₂).Spec n env) : G :=
  h₂ _ _ (h₁ n h.1) h.2

/-- Assumptions through a sequence: `c₁`'s at `n` with a property `D₁` of its result at its end,
and `c₂`'s at any later start from `D₁`. -/
theorem andThen_assume {c₁ : FormalCircuit q α} {c₂ : α → FormalCircuit q β} {n : ℕ}
    {D₁ : α → ℕ → Prop} {D₂ : β → ℕ → Prop}
    (h₁ : c₁.Assumptions n ∧ D₁ (c₁.main.output n) (c₁.main.next n))
    (h₂ : ∀ a m, n ≤ m → D₁ a m →
      (c₂ a).Assumptions m ∧ D₂ ((c₂ a).main.output m) ((c₂ a).main.next m)) :
    (c₁.andThen c₂).Assumptions n ∧
      D₂ ((c₁.andThen c₂).main.output n) ((c₁.andThen c₂).main.next n) :=
  have h := h₂ _ _ (c₁.le_next n) h₁.2
  ⟨⟨h₁.1, h.1⟩, h.2⟩

/-- No precondition at any start. -/
def NoPre {γ : Type} (c : FormalCircuit q γ) : Prop :=
  ∀ n env, c.Pre n env

theorem andThen_noPre {c₁ : FormalCircuit q α} {c₂ : α → FormalCircuit q β} (h₁ : c₁.NoPre)
    (h₂ : ∀ a, (c₂ a).NoPre) : (c₁.andThen c₂).NoPre :=
  fun n env => ⟨h₁ n env, h₂ _ _ _⟩

theorem rows_andThen (n : ℕ) : rows ((c₁.andThen c₂).main.ops n) =
    rows (c₁.main.ops n) ++ rows ((c₂ (c₁.main.output n)).main.ops (c₁.main.next n)) :=
  rows_andThenMain c₁ c₂ n

theorem andThen_output (n : ℕ) : (c₁.andThen c₂).main.output n =
    (c₂ (c₁.main.output n)).main.output (c₁.main.next n) := rfl

theorem andThen_next (n : ℕ) : (c₁.andThen c₂).main.next n =
    (c₂ (c₁.main.output n)).main.next (c₁.main.next n) := rfl

theorem andThen_spec (n : ℕ) (env : Env q) : (c₁.andThen c₂).Spec n env ↔
    c₁.Spec n env ∧ (c₂ (c₁.main.output n)).Spec (c₁.main.next n) env := Iff.rfl

theorem andThen_assumptions (n : ℕ) : (c₁.andThen c₂).Assumptions n ↔
    c₁.Assumptions n ∧ (c₂ (c₁.main.output n)).Assumptions (c₁.main.next n) := Iff.rfl

theorem andThen_pre (n : ℕ) (env : Env q) : (c₁.andThen c₂).Pre n env ↔
    c₁.Pre n env ∧ (c₂ (c₁.main.output n)).Pre (c₁.main.next n) (fill (c₁.main.ops n) env) := Iff.rfl

/-- A precondition through a sequence: `c₁`'s at `env`, and `c₂`'s at every assignment that meets
`c₁`'s meaning and agrees with `env` below the start, as `c₁`'s prover's assignment does. -/
theorem andThen_pre_of {c₁ : FormalCircuit q α} {c₂ : α → FormalCircuit q β} {n : ℕ} {env : Env q}
    (hA : c₁.Assumptions n) (h₁ : c₁.Pre n env)
    (h₂ : ∀ env', c₁.Spec n env' → (∀ i < n, env' i = env i) →
      (c₂ (c₁.main.output n)).Pre (c₁.main.next n) env') : (c₁.andThen c₂).Pre n env :=
  have hc := c₁.complete n env hA h₁
  ⟨h₁, h₂ _ (c₁.sound n _ hA hc.2) fun i hi => hc.1 i (Or.inl hi)⟩

end FormalCircuit

end ProtogaLattice.Exec.Circuit
