import ProtogaLattice.Proofs.Circuits.Lane.Size
import Mathlib.Tactic.FinCases
import Mathlib.Data.Fin.VecNotation

/-!
# Change of basis for Karatsuba witness coordinates
-/

namespace ProtogaLattice.Exec.Circuit.KaratsubaBasis
open Fin.CommRing
open scoped Matrix
variable {q : ℕ} [NeZero q]

structure Groups where
  atCol : ℕ → Option (ℕ × Fin 3)
  aligned : ∀ {i s k}, atCol i = some (s,k) → i = s+k.val
  block : ∀ {i s k}, atCol i = some (s,k) → ∀ j : Fin 3, atCol (s+j.val) = some (s,j)

def forward (r : Fin q) (v : Fin 3 → Fin q) : Fin 3 → Fin q :=
  ![v 0 + r*v 1, v 1, v 2-v 0-v 1]
def backward (r : Fin q) (v : Fin 3 → Fin q) : Fin 3 → Fin q :=
  ![v 0-r*v 1, v 1, v 2+v 0+(1-r)*v 1]

theorem roundtrip (r : Fin q) (v : Fin 3 → Fin q) :
    backward r (forward r v) = v ∧ forward r (backward r v) = v := by
  constructor <;> funext i <;> fin_cases i <;> simp [forward,backward] <;> ring

def change (g : Groups) (T : (Fin 3 → Fin q) → Fin 3 → Fin q) (z : Env q) (i : ℕ) : Fin q :=
  match g.atCol i with
  | none => z i
  | some (s,k) => T (fun j => z (s+j.val)) k

omit [NeZero q] in
theorem change_inverts (g : Groups) (A B : (Fin 3 → Fin q) → Fin 3 → Fin q)
    (h : ∀ x, A (B x) = x) (z : Env q) : change g A (change g B z) = z := by
  funext i
  cases hx : g.atCol i with
  | none => simp [change, hx]
  | some p =>
    rcases p with ⟨s,k⟩
    simp only [change, hx]
    have hb : (fun j : Fin 3 => change g B z (s+j.val)) = B (fun j => z (s+j.val)) := by
      funext j
      simp [change, g.block hx j]
    change A (fun j : Fin 3 => change g B z (s+j.val)) k = z i
    rw [hb,h, g.aligned hx]

def decodeForms (g : Groups) (r : Fin q) (i : ℕ) : Lin q :=
  match g.atCol i with
  | none => Lin.var i
  | some (s,k) =>
    ![Lin.var s - Lin.smul r (Lin.var (s+1)), Lin.var (s+1),
      Lin.var (s+2) + Lin.var s + Lin.smul (1-r) (Lin.var (s+1))] k

theorem decodeForms_eval (g : Groups) (r : Fin q) (z : Env q) (i : ℕ) :
    (decodeForms g r i).eval z = change g (backward r) z i := by
  cases hx : g.atCol i with
  | none => simp [decodeForms,change,hx]
  | some p =>
    rcases p with ⟨s,k⟩
    fin_cases k <;> simp [decodeForms, change, hx, backward]

def normalize (l : Lin q) : Lin q :=
  ⟨l.const,(l.terms.filter fun v => v.2 != 0).mergeSort (fun x y => x.1 ≤ y.1)⟩

theorem normalize_eval (l : Lin q) (z : Env q) : (normalize l).eval z = l.eval z := by
  rcases l with ⟨c,ts⟩
  unfold normalize Lin.eval
  congr 1
  let w := fun v : ℕ × Fin q => v.2 * z v.1
  calc
    _ = ((ts.filter (fun v => v.2 != 0)).map w).sum :=
      ((List.mergeSort_perm _ _).map w).sum_eq
    _ = _ := by
      induction ts with
      | nil => simp
      | cons v vs ih =>
        by_cases h : v.2 = 0
        · simpa [h,w] using ih
        · simp [h,ih,w]

def sub (m : ℕ → Lin q) (f : Lin q) : Lin q :=
  normalize (f.terms.foldr (fun p g => Lin.smul p.2 (m p.1) + g) (Lin.ofConst f.const)).compact

theorem sub_eval (m : ℕ → Lin q) (f : Lin q) (z : Env q) :
    (sub m f).eval z = f.eval (fun j => (m j).eval z) := by
  rw [sub,normalize_eval,Lin.eval_compact]
  rcases f with ⟨c,ts⟩
  change (ts.foldr (fun p g => Lin.smul p.2 (m p.1) + g) (Lin.ofConst c)).eval z = c + (ts.map (fun t => t.2 * (m t.1).eval z)).sum
  induction ts with
  | nil => simp
  | cons x ts ih =>
    simp only [List.foldr_cons,Lin.eval_add,Lin.eval_smul,ih,List.map_cons,List.sum_cons]
    ring

def substituteRow (m : ℕ → Lin q) (a : Row q) : Row q :=
  ⟨sub m a.a, sub m a.b, sub m a.c, sub m a.s⟩

theorem row_iff (g : Groups) (r : Fin q) (a : Row q) (z : Env q) :
    (substituteRow (decodeForms g r) a).Holds z ↔ a.Holds (change g (backward r) z) := by
  simp [Row.Holds, substituteRow, sub_eval, decodeForms_eval]

theorem rows_iff (g : Groups) (r : Fin q) (rows : List (Row q)) (z : Env q) :
    RowsHold z (rows.map (substituteRow (decodeForms g r))) ↔ RowsHold (change g (backward r) z) rows := by
  induction rows with
  | nil => simp
  | cons a rows ih => simp only [List.map_cons,rowsHold_cons,row_iff,ih]

theorem constraints_preserved (g : Groups) (r : Fin q) (rows : List (Row q)) (z : Env q) :
    RowsHold (change g (forward r) z) (rows.map (substituteRow (decodeForms g r))) ↔ RowsHold z rows := by
  rw [rows_iff,change_inverts g _ _ (fun x => (roundtrip r x).1)]

def validated (raw : ℕ → Option (ℕ × Fin 3)) (i : ℕ) : Option (ℕ × Fin 3) := do
  let (s,k) ← raw i
  if i = s+k.val ∧ ∀ j : Fin 3, raw (s+j.val) = some (s,j) then some (s,k) else none

def fromLookup (raw : ℕ → Option (ℕ × Fin 3)) : Groups where
  atCol := validated raw
  aligned := by
    intro i s k h
    cases hraw : raw i with
    | none => simp [validated,hraw] at h
    | some p =>
      rcases p with ⟨b,e⟩
      simp [validated,hraw] at h
      rcases h with ⟨hv,rfl,rfl⟩
      exact hv.1
  block := by
    intro i s k h
    cases hraw : raw i with
    | none => simp [validated,hraw] at h
    | some p =>
      rcases p with ⟨b,e⟩
      simp [validated,hraw] at h
      rcases h with ⟨hv,rfl,rfl⟩
      intro j
      simp [validated,hv.2 j,hv.2]

def subExpr (m : ℕ → Lin q) : Expr q → Expr q
  | .const c => .const c
  | .lin f => .lin (sub m f)
  | .add x y => .add (subExpr m x) (subExpr m y)
  | .sub x y => .sub (subExpr m x) (subExpr m y)
  | .mul x y => .mul (subExpr m x) (subExpr m y)
  | .pow x k => .pow (subExpr m x) k
  | .sum n f => .sum n (fun i => subExpr m (f i))
  | .ofNat x os => .ofNat (subExpr m x) os
  | .ofLimbs n f os => .ofLimbs n (fun i => subExpr m (f i)) os

theorem subExpr_eval (m : ℕ → Lin q) (e : Expr q) (z : Env q) :
    (subExpr m e).eval z = e.eval (fun j => (m j).eval z) := by
  induction e <;> simp_all [subExpr,Expr.eval,sub_eval]

def subRecipe (m : ℕ → Lin q) : Recipe q → Recipe q
  | .exprs f => .exprs (fun j => subExpr m (f j))
  | .perm P xs => .perm P (xs.map (sub m))

theorem subRecipe_eval (g : Groups) (r : Fin q) (p : Recipe q) (z : Env q) (j : ℕ) :
    (subRecipe (decodeForms g r) p).values z j = p.values (change g (backward r) z) j := by
  cases p <;> simp [subRecipe,Recipe.values,subExpr_eval,sub_eval,List.map_map,Function.comp_def,decodeForms_eval]

def forwardExpr (r : Fin q) (f : Fin 3 → Expr q) : Fin 3 → Expr q :=
  ![.add (f 0) (.mul (.const r) (f 1)), f 1, .sub (f 2) (.add (f 0) (f 1))]

theorem forwardExpr_eval (r : Fin q) (f : Fin 3 → Expr q) (z : Env q) (k : Fin 3) :
    (forwardExpr r f k).eval z = forward r (fun j => (f j).eval z) k := by
  fin_cases k <;> simp [forward,forwardExpr,Expr.eval]
  ring

def rewriteOp (g : Groups) (r : Fin q) : Op q → Op q
  | .row R => .row (substituteRow (decodeForms g r) R)
  | .witness start n rec =>
    let mapped := subRecipe (decodeForms g r) rec
    match mapped with
    | .perm P xs => .witness start n (.perm P xs)
    | .exprs es => .witness start n (.exprs fun i =>
      match g.atCol (start+i) with
      | none => es i
      | some (s,k) => forwardExpr r (fun j => es (s+j.val-start)) k)

theorem rewriteRows (g : Groups) (r : Fin q) (ops : List (Op q)) :
    rows (ops.map (rewriteOp g r)) = (rows ops).map (substituteRow (decodeForms g r)) := by
  induction ops with
  | nil => rfl
  | cons o os ih =>
    change (rewriteOp g r o).rows ++ rows (os.map _) = (o.rows ++ rows os).map _
    rw [ih,List.map_append]
    cases o with
    | row R => rfl
    | witness start n rec => cases rec <;> rfl

theorem rewriteWidth (g : Groups) (r : Fin q) (ops : List (Op q)) :
    width (ops.map (rewriteOp g r)) = width ops := by
  induction ops with
  | nil => rfl
  | cons o os ih =>
    change (rewriteOp g r o).width + width (os.map _) = o.width + width os
    rw [ih]
    cases o with
    | row R => rfl
    | witness start n rec => cases rec <;> rfl

theorem circuit_iff (g : Groups) (r : Fin q) (ops : List (Op q)) (z : Env q) :
    RowsHold (change g (forward r) z) (rows (ops.map (rewriteOp g r))) ↔ RowsHold z (rows ops) := by
  rw [rewriteRows,constraints_preserved]

def ofOps (beginCol endCol : ℕ) (ops : List (Op q)) : Groups :=
  let positions := ops.foldl (init := Array.replicate endCol (none : Option (ℕ × Fin 3))) fun a op =>
    match op with
    | .witness s 3 (.exprs _) =>
      ((a.setIfInBounds s (some (s,0))).setIfInBounds (s+1) (some (s,1))).setIfInBounds (s+2) (some (s,2))
    | _ => a
  fromLookup fun i => if beginCol ≤ i ∧ i < endCol then positions[i]?.join else none

theorem ofOps_outside (b e i : ℕ) (ops : List (Op q)) (h : i < b ∨ e ≤ i) :
    (ofOps b e ops).atCol i = none := by
  have hn : ¬ (b ≤ i ∧ i < e) := by omega
  simp [ofOps,fromLookup,validated,hn]

end ProtogaLattice.Exec.Circuit.KaratsubaBasis
