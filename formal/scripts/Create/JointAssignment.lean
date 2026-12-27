import scripts.Create.JointRefinement

namespace CreateHistory.JointCircuit.Native

open ProtogaLattice.Exec Memory Lowering
open private equation dot from scripts.Create.JointLoweringProof

def environment (assignment : Array ℕ) : Memory.Env :=
  fun col => natWord (assignment[col]?.getD 0)

private def addCell (z : Memory.Env) (values : Array F) (c : Cell) : Array F :=
  values.modify c.row (· + natWord c.value * z c.col)

private def evaluate (z : Memory.Env) (n : ℕ) (cs : Array Cell) : Array F :=
  cs.foldl (addCell z) (Array.replicate n 0)

private theorem sum_cells (z : Memory.Env) (cs : List Cell) (v : Array F)
    (i : ℕ) (h : i < v.size) :
    (cs.foldl (addCell z) v)[i]?.getD 0 =
      v[i]?.getD 0 + (cs.map fun c => if c.row = i then natWord c.value * z c.col else 0).sum := by
  induction cs generalizing v with
  | nil => simp
  | cons c cs ih =>
    rw [List.foldl_cons,ih _ (by simpa [addCell] using h)]
    simp only [addCell,Array.getElem?_modify,Array.getElem?_eq_getElem h,List.map_cons,
      List.sum_cons]
    split <;> simp [add_assoc]

private theorem evaluate_eq (z : Memory.Env) (n : ℕ) (cs : Array Cell) (i : ℕ) (h : i < n) :
    (evaluate z n cs)[i]?.getD 0 = dot z cs i := by
  rw [evaluate, ← Array.foldl_toList, sum_cells _ _ _ _ (by simpa)]
  simp [dot,h]

private def checkRows (z : Memory.Env) (n : ℕ) (a b c s : Array Cell) : Bool :=
  let x := evaluate z n a
  let y := evaluate z n b
  let out := evaluate z n c
  let w := evaluate z n s
  (List.range n).all fun i =>
    x[i]?.getD 0 * y[i]?.getD 0 + (w[i]?.getD 0) ^ 7 == out[i]?.getD 0

private theorem checkRows_iff (z : Memory.Env) (n : ℕ) (a b c s : Array Cell) :
    checkRows z n a b c s = true ↔ ∀ i < n, equation z a b c s i := by
  simp only [checkRows,List.all_eq_true,List.mem_range,beq_iff_eq]
  refine forall_congr' fun i => forall_congr' fun h => ?_
  simp only [equation,evaluate_eq z n _ i h]

def checkAssignment (r : Registration) (assignment : Array ℕ) : Bool :=
  let z := environment assignment
  match r.cells.toList with
  | [a,b,c,s] => z 0 == 1 && checkRows z r.defines.size a b c s
  | _ => false

theorem checkAssignment_iff (r : Registration) (assignment : Array ℕ) :
    checkAssignment r assignment = true ↔
      environment assignment 0 = 1 ∧ Satisfies (environment assignment) r := by
  simp only [checkAssignment,Satisfies,← Array.toList_inj]
  split
  · rename_i a b c s h
    simp [h,checkRows_iff]
  · rename_i h
    simp
    exact fun _ a b c s e => (h a b c s e).elim

#audit_axioms CreateHistory.JointCircuit.Native.checkAssignment_iff

def certify (l : Layout) (app : Fragment) (rom : Vector ℕ l.rom) (prior inputs : Array ℕ)
    (data trace : ByteArray) : Option (Registration × Array ℕ) := do
  let (r,z) ← validate l app rom prior inputs data trace
  guard (checkAssignment r z)
  return (r,z)

theorem certify_iff (l : Layout) (app : Fragment) (rom : Vector ℕ l.rom)
    (prior inputs : Array ℕ) (data trace : ByteArray) (r : Registration) (z : Array ℕ) :
    certify l app rom prior inputs data trace = some (r,z) ↔
      (checkRouting l = true ∧ decode data trace = some (r,z) ∧ register l app rom = .ok r ∧
        r.execute prior inputs = .ok z) ∧ environment z 0 = 1 ∧ Satisfies (environment z) r := by
  rw [← validate_iff, ← checkAssignment_iff]
  simp [certify, Option.bind_eq_some_iff, guard]

#audit_axioms CreateHistory.JointCircuit.Native.certify_iff

theorem certified {l : Layout} {app : Fragment} {rom : Vector ℕ l.rom} {prior inputs z : Array ℕ}
    {data trace : ByteArray} {r : Registration}
    (ok : certify l app rom prior inputs data trace = some (r,z)) :
    Relates (environment z) l app rom := by
  obtain ⟨⟨_,_,reg,_⟩,one,sat⟩ := (certify_iff ..).mp ok
  exact register_sound reg one sat

#audit_axioms CreateHistory.JointCircuit.Native.certified

theorem certified_execution {l : Layout} {app : Fragment} {rom : Vector ℕ l.rom}
    {prior inputs assignment : Array ℕ} {data trace : ByteArray} {r : Registration}
    {prog : Joint.Program}
    (ok : certify l app rom prior inputs data trace = some (r,assignment))
    (application : Implements l app prog) :
    let z := environment assignment
    ∃ image : Joint.Rom l.geometry, rom.toArray.toList = List.ofFn (fun i => (image i).val) ∧
      Admits l.mode prog image (fun i => z (1+i.val)) (fun i => z (5+i.val))
        (transaction z l) (Lowering.decode z l app image prog).ports ∧
      Executes l.mode prog image (fun i => z (1+i.val)) (fun i => z (5+i.val))
        (transaction z l) (Lowering.decode z l app image prog).ports := by
  obtain ⟨⟨route,_,reg,_⟩,one,sat⟩ := (certify_iff ..).mp ok
  obtain ⟨image,words,refines⟩ := register_refines reg route application
  exact ⟨image,words,refines _ one sat⟩

#audit_axioms CreateHistory.JointCircuit.Native.certified_execution

end CreateHistory.JointCircuit.Native
