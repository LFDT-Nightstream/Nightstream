import scripts.Create.JointOrderedBridge
import scripts.Create.JointOrderedSeed

namespace CreateHistory.JointCircuit

open ProtogaLattice.Exec Circuit Memory
open private ordered_extract ordered_bridge from scripts.Create.JointOrderedBridge
open private OrderedAdmits OrderedExecutes OrderedEndpoints ordered_refines ordered_admits_iff_executes
  ordered_covered from scripts.Create.JointOrderedSeed
open private geometry_bounds opStart from scripts.Create.JointRefinement

namespace Lowering

open ProtogaLattice.Protocols.Memory Unified
open private accesses from scripts.Create.JointLoweringProof

variable {l : Layout} {app : Fragment} {data : Vector ℕ l.rom} {r : Registration}
  {prog : Joint.Program} {prior inputs assignment : Array ℕ} {registration trace : ByteArray}

private def Refines (l : Layout) (app : Fragment) (data : Vector ℕ l.rom)
    (prog : Joint.Program) (r : Registration) : Prop :=
  ∃ rom : Joint.Rom l.geometry, data.toArray.toList = List.ofFn (fun i => (rom i).val) ∧
    ∀ z : Memory.Env, z 0 = 1 → Satisfies z r →
    OrderedAdmits prog rom (fun i => z (1+i.val)) (fun i => z (5+i.val))
      (decode z l app rom prog).ports ∧
    OrderedExecutes prog rom (fun i => z (1+i.val)) (fun i => z (5+i.val))
      (decode z l app rom prog).ports

private theorem register_refines (ok : registerOrdered l app data = .ok r)
    (route : Native.checkRouting l = true) (application : Implements l app prog) :
    Refines l app data prog r := by
  obtain ⟨output,width,fits,⟨rom,words⟩,_⟩ := ordered_extract ok
  have bounds := geometry_bounds l fits
  refine ⟨rom,words,fun z one sat => ?_⟩
  have run := ordered_refines words width output bounds fits route application one
    ((ordered_bridge ok route one).1 sat)
  exact ⟨run,(ordered_admits_iff_executes bounds fits).mp run⟩

private theorem validated_refines
    (ok : Native.validate l app data prior inputs registration trace = some (r,assignment))
    (application : Implements l app prog) : Refines l app data prog r := by
  obtain ⟨route,_,registered,_⟩ := (Native.validate_iff ..).mp ok
  exact register_refines registered route application

private def FragmentStep (l : Layout) (app : Fragment) (prog : Joint.Program) (rom : Joint.Rom l.geometry)
    (s : Fin prog.width → F) (ports : List (Option PortAccess)) (t : Fin prog.width → F) : Prop :=
  ∃ z : Memory.Env, z 0 = 1 ∧ RowsHold z app.gates.toList ∧
    Joint.Checked l.geometry 0 (accesses z l (opStart l) 0 l.slots) ∧
    let w := decode z l app rom prog
    w.input = s ∧ w.ports = ports ∧ w.output = t

private theorem validated_execution
    (ok : Native.validate l app data prior inputs registration trace = some (r,assignment)) :
    ∃ rom : Joint.Rom l.geometry, data.toArray.toList = List.ofFn (fun i => (rom i).val) ∧
      ∀ (prog : Joint.Program), l.width = prog.width → l.inputs = prog.inputWidth →
      ∀ z : Memory.Env, z 0 = 1 → Satisfies z r →
      let w := decode z l app rom prog
      RowsHold z app.gates.toList ∧ OrderedEndpoints z l app rom prog ∧
      Covered (ZMod fieldModulus) l.geometry (FragmentStep l app prog rom) w ∧
      ∀ real : Machine, image l.geometry w.before = image l.geometry real →
        ∃ next, accessAll l.geometry real (w.ports.filterMap id) = some next ∧
          image l.geometry next = image l.geometry w.after := by
  obtain ⟨route,_,registered,_⟩ := (Native.validate_iff ..).mp ok
  obtain ⟨output,width,fits,⟨rom,words⟩,_⟩ := ordered_extract registered
  refine ⟨rom,words,fun prog state input z one sat => ?_⟩
  have eq := (ordered_bridge registered route one).1 sat
  obtain ⟨endpoints,checked⟩ := ordered_covered words width output state input (geometry_bounds l fits)
    route eq (step := FragmentStep l app prog rom) ⟨z,one,eq.1,eq.2.2.1,rfl,rfl,rfl⟩
  exact ⟨eq.1,endpoints,checked,fun _ same => covered_step_sound fits checked same⟩

#audit_axioms CreateHistory.JointCircuit.Lowering.register_refines private_in scripts.Create.JointAssignment
#audit_axioms CreateHistory.JointCircuit.Lowering.validated_refines private_in scripts.Create.JointAssignment
#audit_axioms CreateHistory.JointCircuit.Lowering.validated_execution private_in scripts.Create.JointAssignment

end Lowering

namespace Native

open Lowering
open private OrderedRelates from scripts.Create.JointOrderedState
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
      (checkRouting l = true ∧ decode data trace = some (r,z) ∧ registerOrdered l app rom = .ok r ∧
        r.execute prior inputs = .ok z) ∧ environment z 0 = 1 ∧ Satisfies (environment z) r := by
  rw [← validate_iff, ← checkAssignment_iff]
  simp [certify, Option.bind_eq_some_iff, guard]

#audit_axioms CreateHistory.JointCircuit.Native.certify_iff

theorem certified {l : Layout} {app : Fragment} {rom : Vector ℕ l.rom} {prior inputs z : Array ℕ}
    {data trace : ByteArray} {r : Registration}
    (ok : certify l app rom prior inputs data trace = some (r,z)) :
    OrderedRelates (environment z) l app rom := by
  obtain ⟨⟨route,_,reg,_⟩,one,sat⟩ := (certify_iff ..).mp ok
  exact (ordered_bridge reg route one).1 sat

#audit_axioms CreateHistory.JointCircuit.Native.certified

theorem certified_execution {l : Layout} {app : Fragment} {rom : Vector ℕ l.rom}
    {prior inputs assignment : Array ℕ} {data trace : ByteArray} {r : Registration}
    {prog : Joint.Program}
    (ok : certify l app rom prior inputs data trace = some (r,assignment))
    (application : Implements l app prog) :
    let z := environment assignment
    ∃ image : Joint.Rom l.geometry, rom.toArray.toList = List.ofFn (fun i => (image i).val) ∧
      OrderedAdmits prog image (fun i => z (1+i.val)) (fun i => z (5+i.val))
        (Lowering.decode z l app image prog).ports ∧
      OrderedExecutes prog image (fun i => z (1+i.val)) (fun i => z (5+i.val))
        (Lowering.decode z l app image prog).ports := by
  obtain ⟨validated,one,sat⟩ := (certify_iff ..).mp ok
  obtain ⟨image,words,refines⟩ := validated_refines ((validate_iff ..).mpr validated) application
  exact ⟨image,words,refines _ one sat⟩

#audit_axioms CreateHistory.JointCircuit.Native.certified_execution

end Native

end CreateHistory.JointCircuit
