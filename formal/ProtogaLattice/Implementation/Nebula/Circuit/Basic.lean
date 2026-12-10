import Mathlib.Data.ZMod.Basic
import ProtogaLattice.Spec.Parameters.Modulus
import ProtogaLattice.Implementation.Transcript.Hash.Poseidon2

/-!
# The memory circuit's field, sponge and constraint language

Decision record: `paper/decisions/DR-029-starstream-prover.md`, unit S3. What SuperNeo's memory
circuit reads from the rest of its Lean at `4630ccf` (Apache-2.0; see `NOTICE`), over this
project's: the field `F_q` at v1's `q = 2^64 − 59`, which is SuperNeo's
(`NightstreamFPrime/Spec/Algebra.lean`); the sponge of `NightstreamFPrime/Spec/Poseidon2.lean` and
`Lifecycle/Transcript.lean` over DR-008's permutation `Poseidon2.v1`, whose width, S-box, rounds,
round constants and internal diagonal are SuperNeo's (`Exec.Poseidon2.v1`); `natWord` and the
length-prefixed `block` of `Lifecycle/XOut.lean`; the polynomial constraints of `Circuit/Basic.lean`
(`Expr`, `ConstraintsHold`) with their variable bounds of `Circuit/StraightLine.lean` and
`Circuit/VariableSupport.lean`, unchanged except for names. DR-033's memory check runs over `F`
alone, so SuperNeo's `K` and its expressions (`Circuit/Quadratic.lean`, `KExpr`) are not
ported.
-/

namespace ProtogaLattice.Exec.Memory

/-- SuperNeo's field modulus, v1's. -/
abbrev fieldModulus : ℕ := Params.v1Modulus

/-- The base field `F_q`. -/
abbrev F := Fin fieldModulus

namespace Poseidon2

/-- The sponge's state width. -/
def width : ℕ := 16

/-- The sponge's rate: the words one chunk adds to the state. -/
def rate : ℕ := 12

/-- A sponge state. -/
abbrev State := List F

/-- A natural number's word. -/
def ofNat (n : ℕ) : F := ⟨n % fieldModulus, Nat.mod_lt _ (by decide)⟩

/-- DR-008's permutation `Poseidon2.v1`, SuperNeo's. -/
def permute (s : State) : State := Exec.Poseidon2.permute Exec.Poseidon2.v1 s

/-- The all-zero state. -/
def zeroState : State := List.replicate width 0

/-- One chunk: add it to the state's first lanes, then permute. -/
def absorbBlock (s : State) (block : List F) : State :=
  permute ((List.range width).map fun i => s.getD i 0 + block.getD i 0)

end Poseidon2

namespace Transcript

/-- Absorb words in chunks of the rate. -/
def absorb (s : Poseidon2.State) (xs : List F) : Poseidon2.State :=
  let chunks := (List.range ((xs.length + Poseidon2.rate - 1) / Poseidon2.rate)).map
    (fun c => (xs.drop (c * Poseidon2.rate)).take Poseidon2.rate)
  chunks.foldl Poseidon2.absorbBlock s

/-- The transcript's initial state. -/
def initialState : Poseidon2.State := Poseidon2.zeroState

end Transcript

/-- A natural number as a word. -/
def natWord (n : ℕ) : F := Poseidon2.ofNat n

/-- A block: its length, then its words. -/
def block (xs : List F) : List F := natWord xs.length :: xs

@[simp] theorem block_length (xs : List F) : (block xs).length = xs.length + 1 := by
  simp [block]

/-! ### Polynomial constraints -/

/-- A polynomial over the variables `0, 1, …`. -/
inductive Expr where
  | var (index : ℕ)
  | const (value : F)
  | add (left right : Expr)
  | mul (left right : Expr)
deriving Repr, DecidableEq, Inhabited

/-- An assignment of the variables. -/
abbrev Env := ℕ → F

namespace Expr

/-- A polynomial's value at an assignment. -/
def eval (env : Env) : Expr → F
  | var i => env i
  | const v => v
  | add a b => a.eval env + b.eval env
  | mul a b => a.eval env * b.eval env

instance : Add Expr := ⟨Expr.add⟩
instance : Mul Expr := ⟨Expr.mul⟩
instance (n : ℕ) : OfNat Expr n := ⟨Expr.const (⟨n % fieldModulus, Nat.mod_lt _ (by decide)⟩)⟩

/-- `−e`. -/
def neg (e : Expr) : Expr := mul (const (-1)) e

/-- `a − b`. -/
def sub (a b : Expr) : Expr := add a (neg b)

instance : Neg Expr := ⟨Expr.neg⟩
instance : Sub Expr := ⟨Expr.sub⟩

@[simp] theorem eval_var (env : Env) (i : ℕ) : (var i).eval env = env i := rfl
@[simp] theorem eval_const (env : Env) (v : F) : (const v).eval env = v := rfl
@[simp] theorem eval_add (env : Env) (a b : Expr) : (add a b).eval env = a.eval env + b.eval env :=
  rfl
@[simp] theorem eval_mul (env : Env) (a b : Expr) : (mul a b).eval env = a.eval env * b.eval env :=
  rfl
@[simp] theorem eval_hadd (env : Env) (a b : Expr) : (a + b).eval env = a.eval env + b.eval env :=
  rfl
@[simp] theorem eval_hmul (env : Env) (a b : Expr) : (a * b).eval env = a.eval env * b.eval env :=
  rfl
@[simp] theorem eval_neg (env : Env) (a : Expr) : (-a).eval env = -(a.eval env) := by
  show (mul (const (-1)) a).eval env = _
  simp [eval]
@[simp] theorem eval_sub (env : Env) (a b : Expr) : (a - b).eval env = a.eval env - b.eval env := by
  show (add a (neg b)).eval env = _
  simp [eval, neg, sub_eq_add_neg]

end Expr

/-- Every constraint is zero at the assignment. -/
def ConstraintsHold (env : Env) (constraints : List Expr) : Prop :=
  ∀ e ∈ constraints, e.eval env = 0

namespace Expr

def VarsBelow (bound : Nat) : Expr → Prop
  | .var index => index < bound
  | .const _ => True
  | .add left right => left.VarsBelow bound ∧ right.VarsBelow bound
  | .mul left right => left.VarsBelow bound ∧ right.VarsBelow bound

theorem VarsBelow.add (left right : Expr) (bound : Nat)
    (leftBelow : left.VarsBelow bound)
    (rightBelow : right.VarsBelow bound) :
    (left + right).VarsBelow bound :=
  ⟨leftBelow, rightBelow⟩

theorem VarsBelow.mul (left right : Expr) (bound : Nat)
    (leftBelow : left.VarsBelow bound)
    (rightBelow : right.VarsBelow bound) :
    (left * right).VarsBelow bound :=
  ⟨leftBelow, rightBelow⟩

theorem VarsBelow.neg (expression : Expr) (bound : Nat)
    (below : expression.VarsBelow bound) :
    (-expression).VarsBelow bound :=
  ⟨trivial, below⟩

theorem VarsBelow.sub (left right : Expr) (bound : Nat)
    (leftBelow : left.VarsBelow bound)
    (rightBelow : right.VarsBelow bound) :
    (left - right).VarsBelow bound :=
  ⟨leftBelow, ⟨trivial, rightBelow⟩⟩

theorem eval_eq_of_agree_below (expression : Expr) (bound : Nat) (left right : Env)
    (hvars : expression.VarsBelow bound)
    (hagrees : ∀ index, index < bound → left index = right index) :
    expression.eval left = expression.eval right := by
  induction expression with
  | var index =>
      exact hagrees index hvars
  | const value =>
      rfl
  | add a b ha hb =>
      exact congrArg₂ (· + ·)
        (ha hvars.1) (hb hvars.2)
  | mul a b ha hb =>
      exact congrArg₂ (· * ·)
        (ha hvars.1) (hb hvars.2)

theorem VarsBelow.mono (expression : Expr) {lower upper : Nat}
    (hvars : expression.VarsBelow lower) (hle : lower ≤ upper) :
    expression.VarsBelow upper := by
  induction expression with
  | var index =>
      simp only [VarsBelow] at hvars ⊢
      omega
  | const value =>
      trivial
  | add left right hleft hright =>
      exact ⟨hleft hvars.1, hright hvars.2⟩
  | mul left right hleft hright =>
      exact ⟨hleft hvars.1, hright hvars.2⟩

def VarsSatisfy (allowed : Nat → Prop) : Expr → Prop
  | .var index => allowed index
  | .const _ => True
  | .add left right => left.VarsSatisfy allowed ∧ right.VarsSatisfy allowed
  | .mul left right => left.VarsSatisfy allowed ∧ right.VarsSatisfy allowed

namespace VarsSatisfy

theorem add (left right : Expr) (allowed : Nat → Prop)
    (leftSupported : left.VarsSatisfy allowed)
    (rightSupported : right.VarsSatisfy allowed) :
    (left + right).VarsSatisfy allowed :=
  ⟨leftSupported, rightSupported⟩

theorem mul (left right : Expr) (allowed : Nat → Prop)
    (leftSupported : left.VarsSatisfy allowed)
    (rightSupported : right.VarsSatisfy allowed) :
    (left * right).VarsSatisfy allowed :=
  ⟨leftSupported, rightSupported⟩

theorem neg (expression : Expr) (allowed : Nat → Prop)
    (supported : expression.VarsSatisfy allowed) :
    (-expression).VarsSatisfy allowed :=
  ⟨trivial, supported⟩

theorem sub (left right : Expr) (allowed : Nat → Prop)
    (leftSupported : left.VarsSatisfy allowed)
    (rightSupported : right.VarsSatisfy allowed) :
    (left - right).VarsSatisfy allowed :=
  ⟨leftSupported, ⟨trivial, rightSupported⟩⟩

theorem mono {allowed larger : Nat → Prop} (expression : Expr)
    (scope : expression.VarsSatisfy allowed)
    (includes : ∀ index, allowed index → larger index) :
    expression.VarsSatisfy larger := by
  induction expression with
  | var index => exact includes index scope
  | const value => trivial
  | add left right leftIH rightIH =>
      exact ⟨leftIH scope.1, rightIH scope.2⟩
  | mul left right leftIH rightIH =>
      exact ⟨leftIH scope.1, rightIH scope.2⟩

end VarsSatisfy

theorem varsSatisfy_lt_iff_varsBelow (expression : Expr) (bound : Nat) :
    expression.VarsSatisfy (fun index => index < bound) ↔
      expression.VarsBelow bound := by
  induction expression with
  | var index => rfl
  | const value => rfl
  | add left right leftIH rightIH =>
      simp only [VarsSatisfy, VarsBelow, leftIH, rightIH]
  | mul left right leftIH rightIH =>
      simp only [VarsSatisfy, VarsBelow, leftIH, rightIH]

theorem eval_eq_of_agree_satisfy (expression : Expr) (allowed : Nat → Prop)
    (left right : Env) (support : expression.VarsSatisfy allowed)
    (agrees : ∀ index, allowed index → left index = right index) :
    expression.eval left = expression.eval right := by
  induction expression with
  | var index => exact agrees index support
  | const value => rfl
  | add left right leftIH rightIH =>
      exact congrArg₂ (· + ·) (leftIH support.1) (rightIH support.2)
  | mul left right leftIH rightIH =>
      exact congrArg₂ (· * ·) (leftIH support.1) (rightIH support.2)

end Expr

/-- A natural value below `q` is its field word's value. -/
theorem natWord_val {n : ℕ} (small : n < fieldModulus) : (natWord n).val = n := by
  simp [natWord, Poseidon2.ofNat, Nat.mod_eq_of_lt small]

theorem natWord_of_val (x : F) : natWord x.val = x := by
  apply Fin.ext
  simp [natWord, Poseidon2.ofNat, Nat.mod_eq_of_lt x.isLt]

theorem natWord_zero : natWord 0 = 0 := rfl

theorem natWord_one : natWord 1 = 1 := rfl

end ProtogaLattice.Exec.Memory
