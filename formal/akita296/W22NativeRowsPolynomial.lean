import ProtogaLattice.Implementation.Nebula.Circuit.JointBlock

namespace ProtogaLattice.Exec.Memory.Joint.NativeRows

open Fin.CommRing

abbrev Term := List ℕ × F

def value (v : Env) (t : Term) : F := t.2 * (t.1.map v).prod

def product (t u : Term) : Term :=
  ((t.1 ++ u.1).insertionSort (· ≤ ·), t.2 * u.2)

theorem value_product (v : Env) (t u : Term) :
    value v (product t u) = value v t * value v u := by
  unfold value product
  dsimp only
  rw [((List.perm_insertionSort _ _).map v).prod_eq, List.map_append, List.prod_append]
  exact mul_mul_mul_comm ..

def expand : Expr → List Term
  | .var i => [([i], 1)]
  | .const c => if c = 0 then [] else [([], c)]
  | .add x y => expand x ++ expand y
  | .mul x y => (expand x).flatMap fun t => (expand y).map (product t)

theorem value_mul (v : Env) (xs ys : List Term) :
    ((xs.flatMap fun t => ys.map (product t)).map (value v)).sum =
      (xs.map (value v)).sum * (ys.map (value v)).sum := by
  induction xs with
  | nil => simp
  | cons t ts ih =>
    rw [List.flatMap_cons, List.map_append, List.sum_append, ih, List.map_cons, List.sum_cons,
      add_mul, List.map_map]
    simp only [Function.comp_def, value_product, List.sum_map_mul_left]

theorem value_expand (v : Env) (e : Expr) : ((expand e).map (value v)).sum = e.eval v := by
  induction e with
  | var i => simp [expand, value]
  | const c =>
    by_cases h : c = 0 <;> simp [expand, h, value]
  | add x y hx hy => simp [expand, hx, hy]
  | mul x y hx hy => rw [expand, value_mul, hx, hy, Expr.eval_mul]

def cancels (t : Term) : List Term → Bool
  | [] => t.2 == 0
  | u :: us =>
    if t.1 = u.1 then cancels (u.1, t.2 + u.2) us else t.2 == 0 && cancels u us

theorem cancels_sound (v : Env) (t : Term) (ts : List Term) (h : cancels t ts = true) :
    value v t + (ts.map (value v)).sum = 0 := by
  induction ts generalizing t with
  | nil =>
    simp only [cancels, beq_iff_eq] at h
    simp [value, h]
  | cons u us ih =>
    rw [List.map_cons, List.sum_cons]
    rw [cancels] at h
    split at h
    · next same =>
      specialize ih _ h
      simpa only [value, same, add_mul, add_assoc] using ih
    · obtain ⟨zero, rest⟩ := Bool.and_eq_true_iff.mp h
      rw [ih u rest, value, beq_iff_eq.mp zero, zero_mul, zero_add]

def ordered (ts : List Term) : List Term :=
  if ts.length ≤ 32 then ts.insertionSort (fun t u => t.1 ≤ u.1)
  else ts.mergeSort fun t u => decide (t.1 ≤ u.1)

theorem ordered_perm (ts : List Term) : (ordered ts).Perm ts := by
  unfold ordered
  split
  · exact List.perm_insertionSort _ _
  · exact List.mergeSort_perm _ _

def expansionBound : Expr → ℕ
  | .var _ => 1
  | .const c => if c = 0 then 0 else 1
  | .add a b => expansionBound a + expansionBound b
  | .mul a b =>
    let x := expansionBound a
    let y := expansionBound b
    max (x * y) (max x y)

def leaves : Expr → ℕ
  | .var _ | .const _ => 1
  | .add a b | .mul a b => leaves a + leaves b

def isZero (e : Expr) : Bool :=
  let n := expansionBound e
  (n ≤ 65536 || n ≤ 4 * leaves e) && cancels ([], 0) (ordered (expand e))

theorem isZero_sound (v : Env) {e : Expr} (h : isZero e = true) : e.eval v = 0 := by
  have sum := cancels_sound v _ _ (Bool.and_eq_true_iff.mp h).2
  rw [((ordered_perm _).map (value v)).sum_eq, value_expand] at sum
  simpa [value] using sum

end ProtogaLattice.Exec.Memory.Joint.NativeRows
