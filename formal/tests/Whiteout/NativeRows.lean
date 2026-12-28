import tests.Whiteout.NativeBatch

/-! # Projection of application products with scalar left operands -/

namespace Whiteout.Native

open ProtogaLattice.Exec ProtogaLattice.Exec.IVC.Lane CompressedArgument
open ProtogaLattice.Math FiatShamir
attribute [local instance] Circuit.fact_nonSquare_v1 baseModule
noncomputable section

variable {n : ℕ}

def value (s : Vec n) (x : Term n) := ct (x (1,s))

def IsScalar (s : Vec n) (x : Term n) := x (1,s) = scalar (value s x)

theorem constant_value (s : Vec n) (a : E) : value s (constant a) = a := by
  rw [value,constant_apply,ct_scalar]

theorem value_add (s : Vec n) (x y : Term n) : value s (x+y) = value s x + value s y := by
  simp [value]

theorem value_sub (s : Vec n) (x y : Term n) : value s (x-y) = value s x - value s y := by
  simp [value]

theorem value_scale (s : Vec n) (k : E) (x : Term n) : value s (times k x) = k * value s x := by
  rw [value,times_apply,ct,coeff_scalar_mul]
  rfl

theorem masked_scalar {s : Vec n} {x : Term n} (ok : IsScalar s x) (k : E) :
    IsScalar s (constant k - x) := by
  rw [IsScalar,LinearMap.sub_apply,constant_apply,ok,value_sub,constant_value]
  unfold scalar
  rw [map_sub]

theorem product_ct {s : Vec n} {x : Term n} (ok : IsScalar s x) (y : Term n) :
    atWitness s (product x y) = value s x * value s y := by
  change coeff 0 (x (1,s) * y (1,s)) = _
  rw [ok,coeff_scalar_mul]
  rfl

theorem affine_ct (s : Vec n) (x : Term n) : atWitness s (affine x) = value s x := by
  change ct (affine x (1,s) (1,s)) = _
  rw [affine_apply]
  rfl

def pads (p : Slots (Term n)) (s : Vec n) : Slots E := fun i => value s (p i)

def linearRow (p : Slots (Term n)) (row : Residual.Affine E) : Term n :=
  constant row.constant + (row.terms.map (fun t => times t.2 (p t.1))).sum

theorem linear_value (p : Slots (Term n)) (s : Vec n) (row : Residual.Affine E) :
    value s (linearRow p row) = row.eval (pads p s) := by
  rw [linearRow,value_add,constant_value,Residual.Affine.eval]
  congr 1
  induction row.terms with
  | nil => simp [value]
  | cons t ts ih =>
    rw [List.map_cons,List.sum_cons,value_add,value_scale,ih,List.map_cons,List.sum_cons]
    rfl

def pairRow (p : Slots (Term n)) (q : Residual.ProductPair E) :=
  product (constant q.masked - p q.pad) (linearRow p q.y)

def productRow (p : Slots (Term n)) (row : Residual.ProductRow E) :=
  ((row.first :: row.rest).map (pairRow p)).sum - affine (linearRow p row.z)

def ScalarInputs (p : Slots (Term n)) (s : Vec n) (row : Residual.ProductRow E) :=
  ∀ q ∈ row.first :: row.rest, IsScalar s (p q.pad)

theorem product_value (p : Slots (Term n)) (s : Vec n) (row : Residual.ProductRow E)
    (ok : ScalarInputs p s row) :
    atWitness s (productRow p row) = row.eval (pads p s) := by
  rw [productRow, map_sub (atWitness s), map_list_sum (atWitness s), affine_ct, linear_value, Residual.ProductRow.eval]
  congr 1
  rw [List.map_map]
  apply congrArg List.sum
  apply List.map_congr_left
  intro q hq
  change atWitness s (pairRow p q) = _
  rw [pairRow,product_ct (masked_scalar (ok q hq) q.masked),linear_value,value_sub,constant_value]
  rfl

theorem rows_ok (p : Slots (Term n)) (s : Vec n) (rel : Residual.Relation E)
    (inputs : ∀ row ∈ rel.products, ScalarInputs p s row)
    (prod : ∀ row ∈ rel.products, atWitness s (productRow p row) = 0)
    (lin : atWitness s (affine (linearRow p rel.affine)) = 0) :
    rel.check (pads p s) = true := by
  rw [Residual.Relation.check,Bool.and_eq_true,decide_eq_true_eq,List.all_eq_true]
  rw [affine_ct,linear_value] at lin
  exact ⟨lin,fun row h => decide_eq_true ((product_value p s row (inputs row h)).symm.trans (prod row h))⟩

end
end Whiteout.Native
