import tests.Whiteout.Application

/-! # Evaluation of sparse affine rows and products -/

namespace Whiteout.Residual

structure Affine (K : Type) where
  constant : K
  terms : List (Fin 359 × K)

structure ProductPair (K : Type) where
  masked : K
  pad : Fin 359
  y : Affine K

structure ProductRow (K : Type) where
  first : ProductPair K
  rest : List (ProductPair K)
  z : Affine K

structure Relation (K : Type) where
  affine : Affine K
  products : List (ProductRow K)

variable {K : Type} [Field K]

def constant (k : K) : Affine K := ⟨k, []⟩

def slot (wire : Slots K) (i : Fin 359) : Affine K := ⟨wire i, [(i, -1)]⟩

def Affine.scale (x : Affine K) (k : K) : Affine K :=
  ⟨x.constant * k, x.terms.map fun t => (t.1, t.2 * k)⟩

def Affine.addScaled (x y : Affine K) (k : K) : Affine K :=
  let scaled := y.scale k
  ⟨x.constant + scaled.constant, x.terms ++ scaled.terms⟩

def pair (wire : Slots K) (i : Fin 359) (shift : K) (y : Affine K) : ProductPair K :=
  ⟨wire i + shift, i, y⟩

def Affine.eval (x : Affine K) (pads : Slots K) : K :=
  x.constant + (x.terms.map fun t => t.2 * pads t.1).sum

def ProductPair.eval (q : ProductPair K) (pads : Slots K) : K :=
  (q.masked - pads q.pad) * q.y.eval pads

def ProductRow.eval (q : ProductRow K) (pads : Slots K) : K :=
  ((q.first :: q.rest).map (fun t => t.eval pads)).sum - q.z.eval pads

def Relation.check [DecidableEq K] (rel : Relation K) (pads : Slots K) : Bool :=
  decide (rel.affine.eval pads = 0) && rel.products.all fun q => decide (q.eval pads = 0)

theorem eval_constant (k : K) (pads : Slots K) :
    (constant k).eval pads = k := by simp [constant, Affine.eval]

theorem eval_slot (wire : Slots K) (i : Fin 359) (pads : Slots K) :
    (slot wire i).eval pads = (wire - pads) i := by
  simp [slot, Affine.eval, sub_eq_add_neg]

theorem eval_pair (wire : Slots K) (i : Fin 359) (shift : K) (y : Affine K)
    (pads : Slots K) :
    (pair wire i shift y).eval pads = ((wire - pads) i + shift) * y.eval pads := by
  simp only [ProductPair.eval, pair, Pi.sub_apply]
  ring

theorem Affine.eval_scale (x : Affine K) (k : K) (pads : Slots K) :
    (x.scale k).eval pads = x.eval pads * k := by
  simp only [scale, eval, add_mul, List.map_map, Function.comp_def, ← List.sum_map_mul_right]
  simp only [mul_right_comm _ k]

theorem Affine.eval_addScaled (x y : Affine K) (k : K) (pads : Slots K) :
    (x.addScaled y k).eval pads = x.eval pads + y.eval pads * k := by
  rw [← eval_scale]
  simp only [addScaled, eval, List.map_append, List.sum_append]
  ring

def accumulate {n : ℕ} (init : Affine K) (step : Affine K → Fin n → Affine K) : Affine K :=
  (List.ofFn id).foldl step init

theorem eval_rounds {n : ℕ} (init : Affine K) (step : Affine K → Fin n → Affine K)
    (pads : Slots K) (r : Fin n → Round K)
    (h : ∀ a i, (step a i).eval pads = (r i).update (a.eval pads)) :
    (accumulate init step).eval pads = runRows (List.ofFn r) (init.eval pads) := by
  have hm : List.ofFn r = (List.ofFn id).map r := by rw [List.map_ofFn, Function.comp_id]
  change _ = (List.ofFn r).foldl (fun c m => m.update c) (init.eval pads)
  rw [accumulate, hm, List.foldl_map]
  exact (List.foldl_hom (fun a => a.eval pads) (g₁ := step)
    (g₂ := fun c i => (r i).update c) (fun a i => (h a i).symm)).symm

end Whiteout.Residual
