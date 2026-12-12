import ProtogaLattice.Implementation.Nebula.Circuit.JointColumns

/-!
# Joint memory rows and exact routing

DR-038. The initial and final scans and the operation slots supply the two lists
of packed records for the permutation network.
-/

namespace ProtogaLattice.Exec.Memory.Joint

open ProtogaLattice.Protocols.Memory Unified
open Fin.CommRing

local notation "K" => ZMod fieldModulus
variable {p : Geometry} {a : AppShape} {prog : Program}

structure Inputs.Bits (x : Inputs p a) : Prop where
  initial : ∀ i k, IsBit (x.initial i k)
  ram : ∀ i k, IsBit (x.finalRam i k)
  stamp : ∀ i k, IsBit (x.stamp i k)

theorem Inputs.Bits.finalValue {x : Inputs p a} (h : x.Bits) (i : Fin p.cells) :
    ∀ k, IsBit (x.finalValue i k) := by
  unfold Inputs.finalValue
  split
  · exact h.initial _
  · exact h.ram _

structure Valid (prog : Program) (x : Inputs p prog.toAppShape) : Prop where
  bits : x.Bits
  ops : Checked p 0 x.accesses
  application : ConstraintsHold (appView p prog.toAppShape x.app.appIn x.app.appOut
      x.app.aux x.decode.ports).env prog.rows

def RoutedInputs (x : Inputs p a) : Prop :=
  Network (source K p x.before x.decode.slots) (target K p x.after x.decode.slots)

theorem Valid.holds {x : Inputs p prog.toAppShape} (h : Valid prog x)
    (bounds : GeometryBounds p) (route : RoutedInputs x) : Holds K p (prog.step p) x.decode := by
  refine rows_hold bounds ?_ ⟨?_,x.app.aux,h.application⟩ ?_ x.after_fits h.ops.slotRows route
  · simp [Inputs.decode,Inputs.slots_eq]
  · simp [Inputs.ports_eq]
  · intro i hi
    change image p x.before ⟨i,hi⟩ < _
    rw [Inputs.image_before]
    exact bitsNat_lt _

namespace Layout

variable (p a)

def bitRows {m n : ℕ} (f : Fin m → Fin n → Expr) : List Expr :=
  (List.finRange m).flatMap fun i => (List.ofFn (f i)).map bitRow

theorem bitRows_iff {m n : ℕ} (f : Fin m → Fin n → Expr) (v : Env) :
    ConstraintsHold v (bitRows f) ↔ ∀ i k, IsBit ((f i k).eval v) := by
  simp only [bitRows,hold_finRange,hold_bits]
  simp only [List.map_ofFn,List.forall_mem_ofFn_iff,Function.comp_apply]

def imageRows : List Expr :=
  bitRows (initial p a) ++ bitRows (finalRam p a) ++ bitRows (stamp p a)

theorem imageRows_iff (v : Env) :
    ConstraintsHold v (imageRows p a) ↔ (values p a v).Bits := by
  rw [imageRows,hold_append,hold_append,bitRows_iff,bitRows_iff,bitRows_iff]
  exact ⟨fun ⟨⟨i,r⟩,s⟩ => ⟨i,r,s⟩,fun h => ⟨⟨h.initial,h.ram⟩,h.stamp⟩⟩

def localRows (prog : Program) :=
  imageRows p prog.toAppShape ++ (operationRows 0 (operations p prog.toAppShape) ++
    prog.rows.map (Expr.subst (appWire p prog.toAppShape)))

theorem localRows_iff (prog : Program) (v : Env) (bounds : GeometryBounds p) :
    ConstraintsHold v (localRows p prog) ↔ Valid prog (values p prog.toAppShape v) := by
  rw [localRows,hold_append,hold_append,imageRows_iff,operationRows_iff _ v
    (show Expr.eval v 0 = natWord 0 from rfl),operations_values]
  have app (ok : Checked p 0 (values p prog.toAppShape v).accesses) :
      ConstraintsHold v (prog.rows.map (Expr.subst (appWire p prog.toAppShape))) ↔
      ConstraintsHold (appView p prog.toAppShape (values p prog.toAppShape v).app.appIn
        (values p prog.toAppShape v).app.appOut (values p prog.toAppShape v).app.aux
        (values p prog.toAppShape v).decode.ports).env prog.rows := by
    have wf := ok.wellFormed bounds (by simpa [Inputs.accesses] using bounds.room)
    have all : ∀ j, ((values p prog.toAppShape v).app.ops j).WellFormed := by
      intro j
      exact wf (_, (values p prog.toAppShape v).prior j) (List.mem_ofFn.mpr ⟨j,rfl⟩)
    rw [hold_map]
    simp only [Expr.eval_subst, appWire_value p prog.toAppShape v all, ConstraintsHold]
  exact ⟨fun ⟨i,o,c⟩ => ⟨i,o,(app o).mp c⟩,fun h => ⟨h.bits,h.ops,(app h.ops).mpr h.application⟩⟩

def firstCells : List Expr :=
  List.ofFn fun i : Fin p.cells => record p (.const (natWord i.val)) 0 (Expr.bits (initial p a i))

def lastCells : List Expr :=
  List.ofFn fun i : Fin p.cells => record p (.const (natWord i.val)) (Expr.bits (stamp p a i))
    (Expr.bits (finalValue p a i))

def sources : List Expr := firstCells p a ++ (operations p a).map fun x => x.1.packed true

def targets : List Expr := ((operations p a).map fun x => x.1.packed false) ++ lastCells p a

theorem sources_length : (sources p a).length = p.cells + p.bOps := by
  simp [sources,firstCells,operations]

theorem equal_length : (sources p a).length = (targets p a).length := by
  simp [sources_length,targets,operations,lastCells,Nat.add_comm]

theorem firstCells_values (v : Env) (bits : (values p a v).Bits) :
    (firstCells p a).map (evalZ v) =
      (cells p (reset (values p a v).before).memory).map fun t => (t.word p : K) := by
  apply List.ext_getElem (by simp [firstCells,cells])
  intro i hi _
  have h : i < p.cells := by simpa [firstCells] using hi
  simp only [firstCells,List.getElem_map,List.getElem_ofFn,cells,List.getElem_range,
    reset,Inputs.before,dite_eq_left h]
  refine record_value rfl (show Expr.eval v 0 = natWord 0 from rfl) ?_
  rw [Expr.eval_bits]
  exact bitsWord_eq (bits.initial _)

theorem lastCells_values (v : Env) (bits : (values p a v).Bits) :
    (lastCells p a).map (evalZ v) =
      (cells p (values p a v).after.memory).map fun t => (t.word p : K) := by
  apply List.ext_getElem (by simp [lastCells,cells])
  intro i hi _
  have h : i < p.cells := by simpa [lastCells] using hi
  simp only [lastCells,List.getElem_map,List.getElem_ofFn,cells,List.getElem_range,
    Inputs.after,dite_eq_left h]
  refine record_value rfl ?_ ?_
  · rw [Expr.eval_bits]
    exact bitsWord_eq (bits.stamp _)
  · rw [Expr.eval_bits,finalValue_values]
    exact bitsWord_eq (bits.finalValue _)

theorem records (v : Env) (bounds : GeometryBounds p)
    (bits : (values p a v).Bits) (ok : Checked p 0 (values p a v).accesses) :
    (sources p a).map (evalZ v) = source K p (values p a v).before (values p a v).decode.slots ∧
    (targets p a).map (evalZ v) = target K p (values p a v).after (values p a v).decode.slots := by
  have small : 0 + (operations p a).length < 2^p.wTs := by
    simpa [operations] using bounds.room
  rw [← operations_values] at ok
  simp only [sources,targets,List.map_append,firstCells_values p a v bits,lastCells_values p a v bits,
    operation_values true bounds small ok,operation_values false bounds small ok, operations_values]
  exact ⟨rfl,rfl⟩

def equations (prog : Program) :=
  localRows p prog ++ networkRows (switchBase p prog.toAppShape) (sources p prog.toAppShape)
    (targets p prog.toAppShape)

theorem equations_sound (prog : Program) (v : Env) (bounds : GeometryBounds p)
    (h : ConstraintsHold v (equations p prog)) :
    Valid prog (values p prog.toAppShape v) ∧ RoutedInputs (values p prog.toAppShape v) := by
  rw [equations,hold_append,localRows_iff p prog v bounds] at h
  have net := networkRows_sound (equal_length p _) h.2
  obtain ⟨src,dst⟩ := records p _ v bounds h.1.bits h.1.ops
  rw [src,dst] at net
  exact ⟨h.1,net⟩

def columnCount := switchBase p a + switchCount (p.cells+p.bOps)

theorem equations_complete (bounds : GeometryBounds p) {x : Inputs p prog.toAppShape}
    (h : Valid prog x) (route : RoutedInputs x) :
    ∃ v, (∀ i, columnCount p prog.toAppShape ≤ i → v i = (0:F)) ∧
      values p prog.toAppShape v = x ∧ ConstraintsHold v (equations p prog) := by
  let a := prog.toAppShape
  let base := switchBase p a
  have start : values p a (encode x) = x := values_encode x fun _ _ => rfl
  have evals : ∀ v, values p a v = x →
      (sources p a).map (evalZ v) = source K p x.before x.decode.slots ∧
      (targets p a).map (evalZ v) = target K p x.after x.decode.slots := by
    intro v eq
    have result := records p a v bounds (eq.symm ▸ h.bits) (eq.symm ▸ h.ops)
    rwa [eq] at result
  obtain ⟨s,t⟩ := evals (encode x) start
  obtain ⟨wiring,assign⟩ := networkRows_complete (offset := base)
    (xs := sources p a) (ys := targets p a) (env := encode x) (by rw [s,t]; exact route)
  let v : Env := fun i => if i < base then encode x i
    else if i < columnCount p a then wiring (i-base) else 0
  have read : values p a v = x := values_encode x fun _ hi => ite_eq_left hi
  refine ⟨v, ?_, read, (hold_append ..).mpr ⟨(localRows_iff p prog v bounds).mpr ?_, ?_⟩⟩
  · intro i hi
    have le : base ≤ columnCount p a := Nat.le_add_right _ _
    change columnCount p a ≤ i at hi
    simp [v,show ¬ i < base by omega,show ¬ i < columnCount p a by omega]
  · rw [read]; exact h
  · obtain ⟨s',t'⟩ := evals v read
    refine assign v (fun i hi => ?_) (s'.trans s.symm) (t'.trans t.symm)
    rw [sources_length] at hi
    have b : columnCount p a = base + switchCount (p.cells+p.bOps) := rfl
    simp [v,b,hi]

end Layout
end ProtogaLattice.Exec.Memory.Joint
