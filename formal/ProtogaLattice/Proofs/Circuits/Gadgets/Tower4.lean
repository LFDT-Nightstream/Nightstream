import ProtogaLattice.Implementation.Circuits.Gadgets.Tower4
import ProtogaLattice.Proofs.Circuits.Gadgets.GadgetSize

/-!
# The gadgets of `K = F_{q^4}`: sizes and products in the field

Roadmap of variant R, unit U2. The columns and rows of the gadgets of
`Implementation.Circuits.Gadgets.Tower4`, from any start and for any input forms, and their
results as products in the field `Fq4 q r`.

| gadget | columns | rows |
|---|---|---|
| `kMulFC r x y` | 7 | 7 |
| `kScaleFC e x` | 4 | 4 |
| `kEScaleFC r e x` | 6 | 6 |
| `kEqFC x y` | 0 | 4 |
| `kHornerFC r x as` | `7 (|as| − 1)` | `7 (|as| − 1)` |

* `kScaleFC_mul`, `kEScaleFC_mul`: the scalings are the products in `K` with the scalar's image.
* `fact_five_lt_v1`: v1's prime meets `kMulFC`'s `5 < q`.
* `kMulFC_complete`: from every assignment, the prover's values `kMulWitness` make the product's
  rows hold and change no column outside its seven.
-/

namespace ProtogaLattice.Exec.Circuit

open FormalCircuit

variable {q : ℕ} [NeZero q]

/-- v1's prime is above 5, as `kMulFC`'s six points need. -/
theorem fact_five_lt_v1 : Fact (5 < Params.v1Modulus) := ⟨by norm_num [Params.v1Modulus]⟩

section Mul

variable [Fact q.Prime] [Fact (5 < q)] (r : ℕ)

/-- The product in `K`: 7 columns and 7 rows. -/
theorem kMulFC_sized (x y : KLin q) : (kMulFC r x y).Sized 7 7 := fun n =>
  ⟨by have h := (kMulFC r x y).next_eq n; rw [kMulFC_next] at h; omega,
    kMulFC_rows_length r x y n⟩

/-- **Completeness of the product.** For factors depending only on the columns below `n`, and
from every assignment, writing `kMulWitness` of the factors' values in columns `n, …, n + 6`
makes the seven rows hold and changes no other column. -/
theorem kMulFC_complete {x y : KLin q} {n : ℕ} (hx : x.DependsBelow n) (hy : y.DependsBelow n)
    (env : Env q) :
    (∀ i, fill ((kMulFC r x y).main.ops n) env i =
        if n ≤ i ∧ i < n + 7 then kMulWitness (x.eval env : Fq4 q r) (y.eval env) (i - n)
        else env i) ∧
      RowsHold (fill ((kMulFC r x y).main.ops n) env) (rows ((kMulFC r x y).main.ops n)) :=
  ⟨fill_kMul r x y n env, ((kMulFC r x y).complete n env ⟨hx, hy⟩ trivial).2⟩

/-- Horner's rule in `K`: 7 columns and 7 rows a coefficient after the first. -/
theorem kHornerFC_sized (x : KLin q) : ∀ as : List (KLin q),
    (kHornerFC r x as).Sized (7 * (as.length - 1)) (7 * (as.length - 1))
  | [] => (pureFC_sized _).congr rfl rfl
  | [_] => (pureFC_sized _).congr rfl rfl
  | a :: b :: as => by
    rw [kHornerFC]
    refine ((kHornerFC_sized x (b :: as)).andThen (w₂ := 7) (k₂ := 7) fun n₀ => ?_).congr
      (by simp only [List.length_cons]; omega) (by simp only [List.length_cons]; omega)
    exact (kMulFC_sized r x _).mapOut _

end Mul

section Scale

variable {r : ℕ}

/-- The product with a form of `F_q`: 4 columns and 4 rows. -/
theorem kScaleFC_sized (e : Lin q) (x : KLin q) : (kScaleFC e x).Sized 4 4 := by
  unfold kScaleFC
  exact ((eScaleFC_sized e x.lo).andThen (w₂ := 1 + 1) (k₂ := 1 + 1) fun _ =>
    (eScaleFC_sized e x.hi).mapOut _).congr rfl rfl

/-- Where its rows hold, `kScaleFC e x` is the product in `K` of `e`'s value and `x`. -/
theorem kScaleFC_mul (e : Lin q) (x : KLin q) {m : ℕ} {env : Env q}
    (h : (kScaleFC e x).Spec m env) :
    (((kScaleFC e x).main.output m).eval env : Fq4 q r) =
      Fq4.ofE (Fq2.ofBase (e.eval env)) * x.eval env := by
  rw [kScaleFC_sound e x h, Fq4.ofBase_mul]

/-- The equality in `K`: 4 rows and no column. -/
theorem kEqFC_sized (x y : KLin q) : (kEqFC x y).Sized 0 4 := by
  unfold kEqFC
  refine (eqCircuit_sized _ _).andThen (w₂ := 0) (k₂ := 3) fun _ => ?_
  refine (eqCircuit_sized _ _).andThen (w₂ := 0) (k₂ := 2) fun _ => ?_
  exact (eqCircuit_sized _ _).andThen (w₂ := 0) (k₂ := 1) fun _ => eqCircuit_sized _ _

variable [Fact (Odd q)] (r)

/-- The product with an element of `E`: 6 columns and 6 rows. -/
theorem kEScaleFC_sized (e : ELin q) (x : KLin q) : (kEScaleFC r e x).Sized 6 6 := by
  unfold kEScaleFC
  exact ((eMulCircuit_sized r e x.lo).andThen (w₂ := 3) (k₂ := 3) fun _ =>
    (eMulCircuit_sized r e x.hi).mapOut _).congr rfl rfl

/-- Where its rows hold, `kEScaleFC r e x` is the product in `K` of `e`'s value and `x`. -/
theorem kEScaleFC_mul (e : ELin q) (x : KLin q) {m : ℕ} {env : Env q}
    (h : (kEScaleFC r e x).Spec m env) :
    (((kEScaleFC r e x).main.output m).eval env : Fq4 q r) =
      Fq4.ofE (e.eval env) * x.eval env := by
  rw [kEScaleFC_sound r e x h, Fq4.ofE_mul]

end Scale

end ProtogaLattice.Exec.Circuit
