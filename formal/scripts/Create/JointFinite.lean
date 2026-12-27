import scripts.Create.JointCells
import scripts.Create.JointOrderedEquivalence
import Batteries.Tactic.OpenPrivate

namespace CreateHistory.JointCircuit.Lowering.Physical

open ProtogaLattice.Exec Circuit Memory
open ProtogaLattice.Protocols.Memory Unified
open private cells accept accepted from scripts.Create.JointCells
open private orderedLimit from scripts.Create.JointOrderedState
open private solve_aux_from from scripts.Create.JointSolve
open private geometry_bounds from scripts.Create.JointRefinement
open private routable_of_checkTopology from scripts.Create.JointRoutable
open private CompleteApp from scripts.Create.JointSeed
open private ordered_extract ordered_bridge from scripts.Create.JointOrderedBridge
open private OrderedExecutes ordered_admits_iff_executes ordered_seed_exists from scripts.Create.JointOrderedSeed
open private checkOrderedLayout ordered_iff_admits from scripts.Create.JointOrderedEquivalence

private theorem holds_of_agreement {C : CellBlock fieldModulus} (wf : C.WellFormed 4)
    {x y : Memory.Env} (same : ∀ j < 9 + C.k, x j = y j) (sat : C.Holds y) :
    C.Holds x := by
  have row (m : Fin 4) (i : ℕ) : C.rowValue m i x = C.rowValue m i y := by
    unfold CellBlock.rowValue
    apply congrArg List.sum
    apply List.map_congr_left
    intro t mem
    rw [same _ ((wf m).2 t (List.mem_filter.mp mem).1).2.1]
  intro i lt
  simp only [row]
  exact sat i lt

private theorem restrict_env (B : Circuit.Block fieldModulus 4)
    (z : Memory.Env) (one : z 0 = 1) (prior : Joint.Endpoints.Root)
    (input : (fun i : Fin 4 => z (1 + i.val)) = prior) :
    ∃ w, ∀ j < 9 + B.k, B.env prior w j = z j := by
  let w := fun j : Fin (4 + B.k) => z (5 + j.val)
  let x := fun j => if j < 9 + B.k then z j else 0
  have eq : x = B.env prior w := by
    refine B.env_eq prior w ?_ ?_ ?_ ?_
    · exact (ite_eq_left (by omega : 0 < 9 + B.k)).trans one
    · intro j
      exact (ite_eq_left (by omega : 1 + j.val < 9 + B.k)).trans (congrFun input j)
    · intro j
      exact ite_eq_left (by omega : 5 + j.val < 9 + B.k)
    · intro j hj
      exact ite_eq_right (Nat.not_lt.mpr hj)
  refine ⟨w,fun j hj => ?_⟩
  rw [← eq]
  exact ite_eq_left hj

private theorem read_step (B : Circuit.Block fieldModulus 4)
    (prior : Joint.Endpoints.Root) (w : Fin (4 + B.k) → F) :
    (fun i : Fin 4 => B.env prior w (5 + i.val)) = B.step prior w :=
  funext fun i => B.env_witness prior w (Fin.castAdd B.k i)

variable {l : Layout} {app : Fragment} {data : Vector ℕ l.rom} {r : Registration}
  {prog : Joint.Program} {rom : Joint.Rom l.geometry}
  {prior next : Joint.Endpoints.Root} {ports : List (Option PortAccess)}

local notation "B" => Circuit.Block.ofCells (zw := 4) (cells r)

private theorem finite_iff_executes (ok : registerOrdered l app data = .ok r)
    (layout : checkOrderedLayout l r = true) (sound : Implements l app prog)
    (appOk : CompleteApp l app prog)
    (image : data.toArray.toList = List.ofFn (fun i => (rom i).val))
    (physical : accept r = true) (room : orderedLimit l ≤ 9 + r.spans.size) :
    (∃ w, (B).valid prior w ∧ (B).step prior w = next ∧
      (decode ((B).env prior w) l app rom prog).ports = ports) ↔
    OrderedExecutes prog rom prior next ports := by
  obtain ⟨wf,_,_,_,_,sat⟩ := accepted physical
  obtain ⟨_,width,fits,_⟩ := ordered_extract ok
  have bounds := geometry_bounds l fits
  rw [← ordered_admits_iff_executes bounds fits]
  constructor
  · rintro ⟨w,valid,step,observed⟩
    exact (ordered_iff_admits ok layout sound appOk image).mp
      ⟨(B).env prior w, (B).env_zero prior w,
        (sat _).mpr ((Circuit.Block.valid_ofCells (zw := 4) (cells r) prior w).mp valid),
        funext ((B).env_state prior w), (read_step B prior w).trans step, observed⟩
  · intro run
    simp only [checkOrderedLayout,Bool.and_eq_true] at layout
    obtain ⟨⟨route,topology⟩,order⟩ := layout
    obtain ⟨seed,unit,fill⟩ := ordered_seed_exists image width bounds fits
      (routable_of_checkTopology topology) appOk run
    obtain ⟨z,same,aux⟩ := solve_aux_from seed order
    obtain ⟨ready,input,_⟩ := fill z same
    have one : z 0 = 1 := (same 0 (by simp [orderedLimit])).trans unit
    obtain ⟨w,agree⟩ := restrict_env B z one prior input
    have holds := (sat z).mp ((ordered_bridge ok route one).2 ready aux)
    have valid := (Circuit.Block.valid_ofCells (zw := 4) (cells r) prior w).mpr
      (holds_of_agreement wf agree holds)
    obtain ⟨_,_,output,observed⟩ := fill ((B).env prior w)
      (fun j hj => (agree j (hj.trans_le room)).trans (same j hj))
    exact ⟨w, valid, (read_step B prior w).symm.trans output, observed⟩

end CreateHistory.JointCircuit.Lowering.Physical

#audit_axioms CreateHistory.JointCircuit.Lowering.Physical.finite_iff_executes private_in scripts.Create.JointFinite
