import scripts.Create.JointReady

namespace CreateHistory.JointCircuit.Lowering

open private Solved limit from scripts.Create.JointReady
open ProtogaLattice.Exec Circuit Memory
open private dot equation from scripts.Create.JointLoweringProof

private def indexCell (groups : Array (List Cell)) (c : Cell) :=
  groups.modify c.row (c :: ·)

private def value (z : Memory.Env) (cs : List Cell) :=
  (cs.map fun c => natWord c.value * z c.col).sum

private theorem index_sum (z : Memory.Env) (cs : List Cell) (groups : Array (List Cell))
    (i : ℕ) (h : i < groups.size) :
    value z ((cs.foldl indexCell groups)[i]?.getD []) = value z (groups[i]?.getD []) +
      (cs.map fun c => if c.row = i then natWord c.value * z c.col else 0).sum := by
  induction cs generalizing groups with
  | nil => simp
  | cons c cs ih =>
    rw [List.foldl_cons, ih _ (by simpa [indexCell] using h)]
    simp only [indexCell,Array.getElem?_modify,Array.getElem?_eq_getElem h,List.map_cons,
      List.sum_cons]
    split <;> simp [value,add_assoc,add_left_comm]

private def indexRows (n : ℕ) (cs : Array Cell) :=
  cs.foldl indexCell (Array.replicate n [])

private theorem indexRows_dot (z : Memory.Env) (cs : Array Cell) (n i : ℕ) (h : i < n) :
    value z ((indexRows n cs)[i]?.getD []) = dot z cs i := by
  rw [indexRows, ← Array.foldl_toList,index_sum _ _ _ _ (by simpa)]
  simp [value,dot,h]

private def earlier (r : Registration) (cs : Array Cell) :=
  cs.toList.all fun c => match r.defines[c.row]? with
    | some (some j) => j < 9 || c.col < j
    | _ => true

private theorem dot_congr {r : Registration} {cs : Array Cell} {i j : ℕ}
    (early : earlier r cs = true) (col : r.defines[i]? = some (some j)) (aux : 9 ≤ j)
    {x y : Memory.Env} (same : ∀ k < j, x k = y k) : dot x cs i = dot y cs i := by
  unfold dot
  congr 1
  refine List.map_congr_left fun c mem => ?_
  split
  · rename_i e
    have h := List.all_eq_true.mp early c mem
    simp only [e,col,Bool.or_eq_true,decide_eq_true_eq] at h
    rw [same _ (h.resolve_left (not_lt.mpr aux))]
  · rfl

private def rowOf (r : Registration) : Array ℕ :=
  (List.range r.defines.size).foldl (fun rows i =>
    match r.defines[i]? with
    | some (some j) => rows.modify j (fun _ => i)
    | _ => rows) (Array.replicate (9+r.spans.size) 0)

private def triangularRows (bound : ℕ) (r : Registration) (a b c s : Array Cell) : Bool :=
  let outputs := indexRows r.defines.size c
  let rows := rowOf r
  earlier r a && earlier r b && earlier r s &&
    (List.range r.defines.size).all fun i =>
      match r.defines[i]? with
      | some (some j) => j < 9 || (bound ≤ j && rows[j]? == some i &&
          outputs[i]? == some [⟨i,j,1⟩])
      | _ => true

private def triangularFrom (bound : ℕ) (r : Registration) : Bool :=
  match r.cells.toList with
  | [a,b,c,s] => triangularRows bound r a b c s
  | _ => false

private def triangular (l : Layout) (r : Registration) : Bool :=
  triangularFrom (limit l) r

private noncomputable def assign (bound : ℕ) (r : Registration) (a b s : Array Cell)
    (seed : Memory.Env) (j : ℕ) : F :=
  if j < bound then seed j else
    let z := fun k => if _h : k < j then assign bound r a b s seed k else 0
    let i := (rowOf r)[j]?.getD 0
    dot z a i * dot z b i + dot z s i ^ 7
termination_by j

private theorem solve_aux_from {start : ℕ} {r : Registration} (seed : Memory.Env)
    (checked : triangularFrom start r = true) :
    ∃ z : Memory.Env, (∀ j < start, z j = seed j) ∧ Solved z r := by
  unfold triangularFrom at checked
  split at checked
  case _ a b c s cells =>
    let z := assign start r a b s seed
    refine ⟨z, fun j lt => ?_, a, b, c, s, Array.toList_inj.mp cells, ?_⟩
    · unfold z
      rw [assign, ite_eq_left lt]
    simp only [triangularRows,Bool.and_eq_true,List.all_eq_true,List.mem_range] at checked
    obtain ⟨⟨⟨ha,hb⟩,hs⟩,defs⟩ := checked
    intro i j col aux
    have hi := (Array.getElem?_eq_some_iff.mp col).1
    have h := defs i hi
    simp only [col,Bool.or_eq_true,decide_eq_true_eq,Bool.and_eq_true,beq_iff_eq] at h
    obtain ⟨⟨bound,row⟩,output⟩ := h.resolve_left (not_lt.mpr aux)
    have hc : dot z c i = z j := by
      rw [← indexRows_dot _ _ _ _ hi,output]
      simp [value,natWord_one]
    unfold equation
    rw [hc]
    let prior := fun k => if k < j then z k else 0
    have agree : ∀ k < j, z k = prior k := fun k lt => (ite_eq_left lt).symm
    rw [dot_congr ha col aux agree, dot_congr hb col aux agree, dot_congr hs col aux agree]
    change _ = assign start r a b s seed j
    conv => rhs; rw [assign, ite_eq_right (not_lt.mpr bound),row]
    rfl
  · contradiction

private theorem solve_aux {l : Layout} {r : Registration} (seed : Memory.Env)
    (checked : triangular l r = true) :
    ∃ z : Memory.Env, (∀ j < limit l, z j = seed j) ∧ Solved z r :=
  solve_aux_from (start := limit l) seed checked

#audit_axioms CreateHistory.JointCircuit.Lowering.solve_aux private_in scripts.Create.JointSolve

end CreateHistory.JointCircuit.Lowering
