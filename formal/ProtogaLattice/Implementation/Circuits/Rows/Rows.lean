import ProtogaLattice.Implementation.Circuits.Rows.Basic
import ProtogaLattice.Foundations.Ring.Rq.Ring
import Mathlib.Algebra.Field.ZMod

/-!
# The rows the gadgets write

Decision record: `paper/decisions/DR-032-superneo-gate.md`. A row is `a · b + s⁷ = c` over four
linear forms, SuperNeo's gate `a · b − c + s⁷ = 0`. Every builder but `Row.pow7` sets `s = 0`,
so its row is `a · b = c` (`Row.holds_bilinear`). Every row a gadget writes comes from one builder
here. `Row.<kind>_holds` says what the row means at an assignment. `Row.<kind>_dependsBelow` says
that the row reads only the columns its forms read. `Row.output` has no such lemma, because no
gadget asks it. A gadget proves its meaning through these lemmas and never unfolds `Row.Holds` or
`Row.DependsBelow`, so a change of the row proves this file again and no gadget whose builders
keep their meaning.

| Builder | Row | Meaning |
|---|---|---|
| `Row.equal x y` | `(x − y) · 1 = 0` | `x = y` |
| `Row.output x y` | `0 · 0 = x − y` | `x = y` |
| `Row.bit x` | `x · x = x` | `x = 0` or `x = 1`, over a prime |
| `Row.zeroProduct a b` | `a · b = 0` | `a = 0` or `b = 0`, over a prime |
| `Row.product x y z` | `x · y = z` | `x · y = z` |
| `Row.pow7 x y` | `0 · 0 + x⁷ = y` | `x⁷ = y` |
| `Row.inverse x inv flag` | `inv · x = 1 − flag` | `inv · x = 1 − flag` |

A product of two forms is one row, `Row.product`. The selection by a bit `e` writes
`(x − y) · e = out − y` with it. The S-box writes `x⁷` in one row, `Row.pow7`.

`Row.equal` and `Row.output` mean the same and put their cells in different matrices.
`Row.output` is the row that `StepBuilder`'s `finish` writes for an output.

`Row.Holds` and `Row.DependsBelow` are irreducible outside `Circuit.Basic`, so a proof that reads
a row any other way does not compile. Besides this file, two proofs unfold `Row.Holds` by name,
because they relate rows to a CCS's matrices: `satC_compile_iff` and `Block.valid_ofCells`.
-/

namespace ProtogaLattice.Exec.Circuit

open Fin.CommRing

variable {q : ℕ} [NeZero q]

/-- Over a prime `q`, `Fin q` has no zero divisors. -/
theorem mul_eq_zero_fin [Fact q.Prime] {a b : Fin q} (h : a * b = 0) : a = 0 ∨ b = 0 := by
  have h' := congrArg toZ h
  rw [toZ_mul, toZ_zero] at h'
  rcases mul_eq_zero.mp h' with h₀ | h₀
  · exact Or.inl (toZ_injective (h₀.trans toZ_zero.symm))
  · exact Or.inr (toZ_injective (h₀.trans toZ_zero.symm))

namespace Row

variable (x y z a b inv flag : Lin q) (env : Env q) {n : ℕ}

/-- `x = y`, as `(x − y) · 1 = 0`. -/
def equal : Row q := ⟨x - y, Lin.ofConst 1, 0, 0⟩

/-- `x = y`, as `0 · 0 = x − y`. -/
def output : Row q := ⟨0, 0, x - y, 0⟩

/-- `x` is a bit, as `x · x = x`. -/
def bit : Row q := ⟨x, x, x, 0⟩

/-- `a = 0` or `b = 0`, as `a · b = 0`. -/
def zeroProduct : Row q := ⟨a, b, 0, 0⟩

/-- `x · y = z`. -/
def product : Row q := ⟨x, y, z, 0⟩

/-- `x⁷ = y`, as `0 · 0 + x⁷ = y`. -/
def pow7 : Row q := ⟨0, 0, y, x⟩

/-- `inv · x = 1 − flag`. With a zero product on `flag`, `flag` is `1` when `x = 0`, and `inv`
is the prover's hint, the inverse of `x`. -/
def inverse : Row q := ⟨inv, x, Lin.ofConst 1 - flag, 0⟩

/-- A row whose fourth form is `0` is `a · b = c`. -/
theorem holds_bilinear (c : Lin q) :
    (⟨a, b, c, 0⟩ : Row q).Holds env ↔ a.eval env * b.eval env = c.eval env := by
  rw [Holds, Lin.eval_zero, zero_pow (by norm_num), add_zero]

theorem equal_holds : (equal x y).Holds env ↔ x.eval env = y.eval env := by
  simp only [holds_bilinear, equal, Lin.eval_sub, Lin.eval_ofConst, mul_one, Lin.eval_zero, sub_eq_zero]

theorem output_holds : (output x y).Holds env ↔ x.eval env = y.eval env := by
  simp only [holds_bilinear, output, Lin.eval_zero, mul_zero, Lin.eval_sub]
  exact ⟨fun h => sub_eq_zero.mp h.symm, fun h => (sub_eq_zero.mpr h).symm⟩

theorem bit_holds [Fact q.Prime] : (bit x).Holds env ↔ x.eval env = 0 ∨ x.eval env = 1 := by
  simp only [holds_bilinear, bit]
  refine ⟨fun h => ?_, fun h => ?_⟩
  · have h' : x.eval env * (x.eval env - 1) = 0 := by linear_combination h
    exact (mul_eq_zero_fin h').imp_right sub_eq_zero.mp
  · rcases h with h | h
    · rw [h, zero_mul]
    · rw [h, mul_one]

theorem zeroProduct_holds [Fact q.Prime] :
    (zeroProduct a b).Holds env ↔ a.eval env = 0 ∨ b.eval env = 0 := by
  simp only [holds_bilinear, zeroProduct, Lin.eval_zero]
  refine ⟨fun h => mul_eq_zero_fin h, fun h => ?_⟩
  rcases h with h | h
  · rw [h, zero_mul]
  · rw [h, mul_zero]

theorem product_holds :
    (product x y z).Holds env ↔ x.eval env * y.eval env = z.eval env := by
  rw [product, holds_bilinear]

theorem pow7_holds : (pow7 x y).Holds env ↔ x.eval env ^ 7 = y.eval env := by
  rw [Holds, pow7, Lin.eval_zero, zero_mul, zero_add]

theorem inverse_holds :
    (inverse x inv flag).Holds env ↔ inv.eval env * x.eval env = 1 - flag.eval env := by
  simp only [holds_bilinear, inverse, Lin.eval_sub, Lin.eval_ofConst]

variable {x y z a b inv flag}

attribute [local semireducible] DependsBelow

theorem equal_dependsBelow (hx : x.DependsBelow n) (hy : y.DependsBelow n) :
    (equal x y).DependsBelow n :=
  ⟨hx.sub hy, Lin.dependsBelow_ofConst _ _, Lin.dependsBelow_zero _, Lin.dependsBelow_zero _⟩

theorem bit_dependsBelow (hx : x.DependsBelow n) : (bit x).DependsBelow n :=
  ⟨hx, hx, hx, Lin.dependsBelow_zero _⟩

theorem zeroProduct_dependsBelow (ha : a.DependsBelow n) (hb : b.DependsBelow n) :
    (zeroProduct a b).DependsBelow n :=
  ⟨ha, hb, Lin.dependsBelow_zero _, Lin.dependsBelow_zero _⟩

theorem product_dependsBelow (hx : x.DependsBelow n) (hy : y.DependsBelow n)
    (hz : z.DependsBelow n) : (product x y z).DependsBelow n :=
  ⟨hx, hy, hz, Lin.dependsBelow_zero _⟩

theorem pow7_dependsBelow (hx : x.DependsBelow n) (hy : y.DependsBelow n) :
    (pow7 x y).DependsBelow n :=
  ⟨Lin.dependsBelow_zero _, Lin.dependsBelow_zero _, hy, hx⟩

theorem inverse_dependsBelow (hx : x.DependsBelow n) (hinv : inv.DependsBelow n)
    (hflag : flag.DependsBelow n) : (inverse x inv flag).DependsBelow n :=
  ⟨hinv, hx, (Lin.dependsBelow_ofConst _ _).sub hflag, Lin.dependsBelow_zero _⟩

end Row

end ProtogaLattice.Exec.Circuit
