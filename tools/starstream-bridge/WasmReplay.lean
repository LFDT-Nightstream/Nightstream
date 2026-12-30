import WasmGates

open ProtogaLattice.Exec Memory CreateHistory JointCircuit Lowering.Starstream
open Circuit (RowsHold rowsHold_cons Row Lin)
open TraceRefinement IoRows

namespace JointBridge.Wasm

open private HostRow HostRow.mk HostRow.absorb HostRow.enter HostRow.exit HostRow.active
  HostRow.nextActive HostRow.chain HostRow.nextChain HostRow.saved HostRow.nextSaved
  HostRow.previous HostRow.block HostRow.sharedInput HostRow.sharedOutput hostColumns
  snapshot rowBase stepCount Lane Lane.layout Lane.plan Lane.z Lane.source sourceEnv
  applicationView project Projection.initial Projection.terminal Projection.steps from WasmProjection
open private Cursor Cursor.mk Cursor.chain Cursor.inside Cursor.saved vector before after carried
  message previous encode encode_injective checkRow checkRows canonicalRow from WasmEvents
open private H Step flag initialCursor finalCursor read4 sharedPrev sharedMsg sharedOut
  msg prev signals Signals.bits Signals.legal stepValues sharedValues stepOfTemplate from WasmGates
open private stateCols links pins checkPins found_sound checkTemplate from WasmTemplate
open private original column Source.rows from scripts.Create.StarstreamSource

private def pack {n : Nat} (v : Fin n → F) := (List.ofFn v).map Fin.val

private theorem unpack {n : Nat} (v : Fin n → F) : vector n (pack v) = v := by
  funext j
  simp only [vector, pack, List.getD_eq_getElem _ _ (by simp : j.val <
    ((List.ofFn v).map Fin.val).length), List.getElem_map, List.getElem_ofFn, natWord_of_val]

private theorem snapshotEq (z : Memory.Env) (i : Nat) :
    snapshot z i =
      HostRow.mk (z (rowBase i+465)).val (z (rowBase i+485)).val (z (rowBase i+502)).val
        (z (rowBase i+393)).val (z (rowBase i+394)).val
        (pack (Cursor.chain (initialCursor z i))) (pack (Cursor.chain (finalCursor z i)))
        (pack (Cursor.saved (initialCursor z i))) (pack (Cursor.saved (finalCursor z i)))
        (pack (prev z i)) (pack (msg z i))
        (pack (sharedPrev z i) ++ pack (sharedMsg z i)) (pack (sharedOut z i)) := by
  rfl

private theorem snapshotBefore (z : Memory.Env) (i : Nat) :
    before (snapshot z i) = initialCursor z i := by
  rw [snapshotEq]
  simp only [before, unpack]
  rfl

private theorem snapshotAfter (z : Memory.Env) (i : Nat) :
    after (snapshot z i) = finalCursor z i := by
  rw [snapshotEq]
  simp only [after, unpack]
  rfl

private theorem snapshotMessage (z : Memory.Env) (i : Nat) :
    message (snapshot z i) = msg z i := by
  rw [snapshotEq]
  exact unpack _

private theorem packedSmall {n : Nat} (v : Fin n → F) :
    (pack v).all (· < fieldModulus) = true := by
  simp [pack, List.all_eq_true]

private theorem canonical (z : Memory.Env) (i : Nat) : canonicalRow (snapshot z i) = true := by
  rw [snapshotEq]
  simp only [canonicalRow, hostColumns, List.all_append, List.all_cons, List.all_nil,
    packedSmall, decide_eq_true_eq, Bool.and_eq_true, beq_iff_eq]
  simp [pack]

private theorem rowOfStep {z : Memory.Env} {i : Nat} (h : Step z i) :
    checkRow (snapshot z i) = true := by
  have s := signals h.1
  obtain ⟨p, next⟩ := stepValues h
  unfold checkRow
  simp only [decide_eq_true_eq, snapshotBefore, snapshotAfter, snapshotMessage]
  refine ⟨canonical z i, ?_, ?_, ?_, ?_, ?_⟩
  · simp only [List.all_cons, List.all_nil]
    have bits := Signals.bits s
    simp only [List.all_cons, List.all_nil] at bits
    exact bits
  · rw [snapshotEq, p]
    rfl
  · intro on
    obtain ⟨a,b,c⟩ := sharedValues h on
    rw [snapshotEq, a, b, c]
    exact ⟨rfl, rfl⟩
  · exact Signals.legal s
  · exact congrArg encode next

private theorem linkEq {z : Memory.Env} {i : Nat} (h : H z (links i)) :
    finalCursor z i = initialCursor z (i+1) := by
  simp only [H, links, RowsHold, List.forall_mem_map, List.forall_mem_append, List.forall_mem_cons,
    List.forall_mem_ofFn_iff, List.not_mem_nil, false_implies, implies_true, and_true,
    Row.equal_holds, Lin.eval_var] at h
  obtain ⟨⟨a,c⟩,s⟩ := h
  simp only [finalCursor, initialCursor, a]
  have chain : read4 z (rowBase i+419) = read4 z (rowBase (i+1)+415) := by
    funext j
    simpa only [read4, Nat.add_assoc] using c j
  have saved : read4 z (rowBase i+399) = read4 z (rowBase (i+1)+395) := by
    funext j
    simpa only [read4, Nat.add_assoc] using s j
  rw [chain, saved]

private def atPin (z : Memory.Env) (base : Nat) :=
  Cursor.mk (read4 z (base + 22)) (read4 z (base + 39)) (flag (z (base + 30)))

private theorem pinEq {z : Memory.Env} (last : Bool) (h : H z (pins last)) :
    atPin z (if last then 466991 else 466944) =
      if last then finalCursor z (stepCount-1) else initialCursor z 0 := by
  cases last <;>
    simp only [H, pins, stateCols, Bool.false_eq_true, ↓reduceIte, RowsHold, List.forall_mem_map,
      List.forall_mem_append, List.forall_mem_cons, List.forall_mem_ofFn_iff, List.not_mem_nil,
      false_implies, implies_true, and_true, Row.product_holds, Lin.eval_var, Lin.eval_ofConst,
      mul_one] at h
  all_goals
    obtain ⟨⟨a,c⟩,s⟩ := h
    simp only [atPin, Bool.false_eq_true, ↓reduceIte, initialCursor, finalCursor, a]
    congr 1 <;> funext j
    · simpa only [read4, Nat.add_assoc] using c j
    · simpa only [read4, Nat.add_assoc] using s j

private theorem carriedAt {n : Nat} {v : Fin n → F} {z : Memory.Env} {base : Nat}
    (width : n = 47) (h : ∀ j : Fin n, z (base+j.val) = v j) :
    carried (pack v) = atPin z base := by
  subst n
  have eq : v = fun j => z (base+j.val) := funext fun j => (h j).symm
  rw [eq]
  unfold carried atPin
  congr 1
  all_goals
    funext j
    fin_cases j <;> exact natWord_of_val _

private theorem endpoints {g : Lane} (h : checkPins (Lane.layout g) (Lane.source g) = true) :
    carried (Projection.initial (project g)) = atPin (sourceEnv g) 466944 ∧
    carried (Projection.terminal (project g)) = atPin (sourceEnv g) 466991 := by
  simp only [checkPins, Bool.and_eq_true, beq_iff_eq, List.all_eq_true, List.mem_range] at h
  constructor
  · apply carriedAt (v := (applicationView g).appIn) h.1
    intro j
    unfold sourceEnv
    rw [Function.comp_apply, (h.2 j.val j.isLt).1]
    exact AppView.env_appIn _ _
  · apply carriedAt (v := (applicationView g).appOut) h.1
    intro j
    unfold sourceEnv
    rw [Function.comp_apply, (h.2 j.val j.isLt).2]
    exact AppView.env_appOut _ _

private theorem concatenate {a b c : Cursor} {xs ys : List HostRow}
    (l : checkRows a b xs = true) (r : checkRows b c ys = true) :
    checkRows a c (xs ++ ys) = true := by
  induction xs generalizing a with
  | nil =>
    simp only [checkRows, decide_eq_true_eq] at l
    rw [List.nil_append, encode_injective l]
    exact r
  | cons x xs ih =>
    simp only [List.cons_append, checkRows, Bool.and_eq_true] at l ⊢
    exact ⟨l.1, ih l.2⟩

private theorem singleton {z : Memory.Env} {i : Nat} (ok : checkRow (snapshot z i) = true) :
    checkRows (initialCursor z i) (finalCursor z i) [snapshot z i] = true := by
  simp [checkRows, snapshotBefore, snapshotAfter, ok]

set_option maxRecDepth 4096 in
private theorem projectSteps (g : Lane) : Projection.steps (project g) =
    (List.range stepCount).map (snapshot (sourceEnv g)) := by
  rfl

private theorem replayRows {g : Lane}
    (sat : RowsHold (sourceEnv g) ((Source.rows (Lane.source g)).toList.map original))
    (checked : checkTemplate (Source.rows (Lane.source g)) = true)
    (mapping : checkPins (Lane.layout g) (Lane.source g) = true) :
    checkRows (carried (Projection.initial (project g))) (carried (Projection.terminal (project g)))
      (Projection.steps (project g)) = true := by
  have step := fun i hi => rowOfStep (stepOfTemplate (i := i) checked sat hi)
  simp only [checkTemplate, Bool.and_eq_true] at checked
  obtain ⟨⟨⟨⟨first,last⟩,edges⟩,_⟩,_⟩ := checked
  have entry := pinEq false (found_sound first sat)
  have finish := pinEq true (found_sound last sat)
  simp only [Bool.false_eq_true, ↓reduceIte] at entry finish
  rw [(endpoints mapping).1, (endpoints mapping).2, entry, finish]
  rw [projectSteps]
  have chain (n : Nat) (hn : n < stepCount) :
      checkRows (initialCursor (sourceEnv g) 0) (finalCursor (sourceEnv g) n)
        ((List.range (n+1)).map (snapshot (sourceEnv g))) = true := by
    induction n with
    | zero =>
      exact singleton (step 0 hn)
    | succ n ih =>
      have edge := linkEq (i := n) (found_sound
        (List.all_eq_true.mp edges n (List.mem_range.mpr (by omega))) sat)
      rw [List.range_succ, List.map_append]
      apply concatenate (ih (by omega))
      rw [edge]
      exact singleton (step _ hn)
  exact chain (stepCount - 1) (by decide)

#print axioms rowOfStep
#print axioms replayRows

end JointBridge.Wasm
