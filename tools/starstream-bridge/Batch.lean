import Batteries.Tactic.OpenPrivate
import Certificate
import ProtogaLattice.Proofs.Nebula.Memory.Batch

open ProtogaLattice ProtogaLattice.Exec.Circuit StarstreamCircuit PGLApplication

namespace JointBridge

open private groups carryRows pins from Native
open private normalizeRow rename allColumns normalize_holds rename_holds placed sameColumns from Normalizer
open private links kept complete inputs omitted inputBit inputColumn stable movable
  kept_eq omitted_eq inputs_eq source_eq from Certificate

private abbrev R := Row Params.v1Modulus
private abbrev Values := Env Params.v1Modulus
private abbrev Step := circuit.Assignment
private def column (i c : Nat) := 100426 + i * 6318 + c

private def retainedRows (i : Nat) := if i < 15 then kept else complete
private def nativeRows :=
  (List.range 16).flatMap fun i => (retainedRows i).map (rename (column i))

private theorem complete_iff (r : R) : r ∈ complete ↔ r ∈ kept ∨ r ∈ omitted := by
  simp only [complete, kept, omitted, List.mem_flatMap, List.mem_append, and_or_left, exists_or]

private theorem stableKept (r : R) (h : r ∈ kept) : allColumns stable r = true := by
  obtain ⟨g, hg, hr⟩ := List.mem_flatMap.mp h
  exact List.all_eq_true.mp (List.all_eq_true.mp kept_eq g hg) r hr

private theorem inputKept (r : R) (h : r ∈ omitted) : rename inputColumn r ∈ kept := by
  have hi : rename inputColumn r ∈ inputs := inputs_eq ▸ List.mem_map_of_mem h
  obtain ⟨g, hg, hr⟩ := List.mem_flatMap.mp hi
  exact List.mem_flatMap.mpr ⟨g, (List.mem_filter.mp hg).1, hr⟩

private def carryRow (i : Nat) (link : Nat × Nat) : R :=
  Row.product ⟨0, [(column i link.1, 1), (column (i + 1) link.2, -1)]⟩ ⟨1, []⟩ ⟨0, []⟩

private def pin (state localCol : Nat) : R :=
  Row.product ⟨0, [(state, 1)]⟩ ⟨1, []⟩ ⟨0, [(localCol, 1)]⟩

private def pinPair (entry : (Nat × Nat) × Nat) : List R :=
  [pin (100352 + entry.2) (column 0 entry.1.2), pin (100389 + entry.2) (column 15 entry.1.1)]

private def oneRow : R := Row.product ⟨1, []⟩ ⟨1, []⟩ ⟨0, [(100426, 1)]⟩

set_option maxHeartbeats 2000000 in
private theorem carry_eq :
    carryRows = (List.range 15).map (fun i => links.map (carryRow i)) := by rfl

private theorem pins_eq : pins = oneRow :: links.zipIdx.flatMap pinPair := by rfl

private structure Batch where
  z : Values
  retained : RowsHold z nativeRows
  carry : RowsHold z carryRows.flatten
  boundary : RowsHold z pins

namespace Batch
variable (b : Batch)

private def shift (i c : Nat) := if c = 0 then 100426 else column i c
private def rawAt (z : Values) (i : Fin 16) : Step := fun c => z (shift i c.val)
private def raw := rawAt b.z

private def restored (i : Fin 16) (c : Nat) : F :=
  match inputBit c with
  | some d => if i.val < 15 then b.z (column (i.val + 1) d) else b.z (shift i c)
  | none => b.z (shift i c)

private def w (i : Fin 16) : Step := fun c => b.restored i c.val
private theorem width : circuit.columnCount = 6318 := by decide +kernel

private theorem env (i : Fin 16) (c : Nat) (hc : c < 6318) :
    circuit.env (b.w i) c = b.restored i c := by
  rw [Description.env, dite_eq_left (width.symm ▸ hc : c < circuit.columnCount)]
  rfl

private theorem unchanged (i : Fin 16) (c : Nat) (hc : c < 6318) (fixed : inputBit c = none) :
    circuit.env (b.w i) c = b.z (shift i c) := by
  rw [b.env i _ hc, restored, fixed]

private theorem publicInputs (i : Fin 16) :
    circuit.publicInputs (b.w i) = circuit.publicInputs (b.raw i) := by
  change [circuit.env (b.w i) 0] = [circuit.env (b.raw i) 0]
  rw [b.unchanged i 0 (by decide) (by rfl), Description.env,
    dite_eq_left (show 0 < circuit.columnCount by rw [width]; decide)]
  rfl

private theorem one (i : Fin 16) : circuit.env (b.w i) 0 = 1 := by
  rw [b.unchanged i 0 (by decide) (by rfl)]
  have h := b.boundary oneRow (by rw [pins_eq]; exact List.mem_cons_self)
  simp [oneRow, Row.product, Row.holds_bilinear, Lin.eval] at h
  exact h.symm

private theorem linkBounds (l : Nat × Nat) (hl : l ∈ links) :
    stable l.1 = true ∧ stable l.2 = true := by
  have good : links.all (fun e => stable e.1 && stable e.2) = true := by rfl
  exact Bool.and_eq_true_iff.mp (List.all_eq_true.mp good l hl)

private theorem fixed (i : Fin 16) (c : Nat) (hc : stable c = true) :
    circuit.env (b.w i) c = b.z (column i c) := by
  obtain ⟨pos, lt, same⟩ := of_decide_eq_true hc
  rw [b.unchanged i c lt same, shift, ite_eq_right (Nat.ne_of_gt pos)]

private theorem before (i : Fin 16) (l : Nat × Nat) (hl : l ∈ links) :
    circuit.env (b.w i) l.2 = b.z (column i l.2) :=
  b.fixed i _ (linkBounds l hl).2

private theorem after (i : Fin 16) (l : Nat × Nat) (hl : l ∈ links) :
    circuit.env (b.w i) l.1 = b.z (column i l.1) :=
  b.fixed i _ (linkBounds l hl).1

private def input := (List.range 37).map (fun i => b.z (100352 + i))
private def output := (List.range 37).map (fun i => b.z (100389 + i))
private def rows := List.ofFn b.w

private theorem carries (i : Nat) (hi : i < 15) (l : Nat × Nat) (hl : l ∈ links) :
    b.z (column i l.1) = b.z (column (i + 1) l.2) := by
  have mem : carryRow i l ∈ carryRows.flatten := by
    rw [carry_eq]
    exact List.mem_flatten.mpr ⟨_, List.mem_map.mpr ⟨i, List.mem_range.mpr hi, rfl⟩,
      List.mem_map_of_mem hl⟩
  have eq := b.carry _ mem
  simp [carryRow, Row.product, Row.holds_bilinear, Lin.eval, ← sub_eq_add_neg] at eq
  exact sub_eq_zero.mp eq

private theorem chained : b.rows.IsChain (fun a c => circuit.stateOut a = circuit.stateIn c) := by
  rw [rows, List.isChain_iff_getElem]
  intro i hi
  rw [List.getElem_ofFn, List.getElem_ofFn]
  rw [List.length_ofFn] at hi
  apply List.map_congr_left
  intro l hl
  rw [b.after _ l hl, b.before _ l hl]
  exact b.carries i (by omega) l hl

private theorem boundaryHolds (entry : (Nat × Nat) × Nat) (h : entry ∈ links.zipIdx) :
    b.z (100352 + entry.2) = circuit.env (b.w 0) entry.1.2 ∧
    b.z (100389 + entry.2) = circuit.env (b.w 15) entry.1.1 := by
  have hl : entry.1 ∈ links := List.zipIdx_map_fst 0 links ▸
    (List.mem_map_of_mem (f := Prod.fst) h)
  have pair : ∀ r ∈ pinPair entry, r.Holds b.z := by
    intro r hr
    apply b.boundary
    rw [pins_eq]
    exact List.mem_cons_of_mem _ (List.mem_flatMap.mpr ⟨entry, h, hr⟩)
  have left := pair _ List.mem_cons_self
  have right := pair _ (List.mem_cons_of_mem _ List.mem_cons_self)
  rw [b.before 0 _ hl, b.after 15 _ hl]
  simp [pin, Row.product, Row.holds_bilinear, Lin.eval] at left right
  exact ⟨left, right⟩

private theorem first : b.rows.head?.map circuit.stateIn = some b.input := by
  change some (circuit.stateIn (b.w 0)) = _
  apply congrArg some
  have h : links.map (fun l => circuit.env (b.w 0) l.2) =
      links.zipIdx.map (fun e => circuit.env (b.w 0) e.1.2) := by
    change _ = (links.zipIdx.map Prod.fst).map (fun l => circuit.env (b.w 0) l.2)
    rw [List.zipIdx_map_fst]
  refine h.trans ?_
  change _ = links.zipIdx.map (fun e => b.z (100352 + e.2))
  exact List.map_congr_left fun e he => (b.boundaryHolds e he).1.symm

private theorem last : b.rows.getLast?.map circuit.stateOut = some b.output := by
  change some (circuit.stateOut (b.w 15)) = _
  apply congrArg some
  have h : links.map (fun l => circuit.env (b.w 15) l.1) =
      links.zipIdx.map (fun e => circuit.env (b.w 15) e.1.1) := by
    change _ = (links.zipIdx.map Prod.fst).map (fun l => circuit.env (b.w 15) l.1)
    rw [List.zipIdx_map_fst]
  refine h.trans ?_
  change _ = links.zipIdx.map (fun e => b.z (100389 + e.2))
  exact List.map_congr_left fun e he => (b.boundaryHolds e he).2.symm

private theorem physical (i : Fin 16) (r : R) (hr : r ∈ retainedRows i) :
    r.Holds (b.z ∘ column i) := by
  apply (placed b.z (column i) r).mp
  exact b.retained _ (List.mem_flatMap.mpr
    ⟨i, List.mem_range.mpr i.isLt, List.mem_map_of_mem hr⟩)

private theorem common (i : Fin 16) (r : R) (hr : r ∈ kept) : r.Holds (b.z ∘ column i) := by
  apply b.physical
  unfold retainedRows
  split
  · exact hr
  · exact (complete_iff r).mpr (Or.inl hr)

private theorem copy (i : Fin 16) (hi : i.val < 15) (c : Nat) (hc : movable c = true) :
    b.z (column (i.val + 1) (inputColumn c)) = circuit.env (b.w i) c := by
  obtain ⟨pos, lt, kind⟩ := of_decide_eq_true hc
  rw [b.env i c lt, restored, inputColumn]
  cases h : inputBit c with
  | some d => simp only [Option.getD_some, ite_eq_left hi]
  | none =>
    have link := kind.resolve_left (not_not.mpr h)
    rw [shift, ite_eq_right (Nat.ne_of_gt pos)]
    exact (b.carries _ hi (c, c - 1) link).symm

private theorem missing (i : Fin 16) (r : R) (hr : r ∈ omitted) :
    r.Holds (circuit.env (b.w i)) := by
  have checked := List.all_eq_true.mp omitted_eq r hr
  by_cases hi : i.val < 15
  · let j : Fin 16 := ⟨i.val + 1, by omega⟩
    apply (rename_holds (z := b.z ∘ column j) (f := inputColumn) (b.copy i hi) r checked).mp
    exact b.common j _ (inputKept r hr)
  have agree (c : Nat) (hc : movable c = true) : circuit.env (b.w i) c = (b.z ∘ column i) c := by
    obtain ⟨pos, lt, _⟩ := of_decide_eq_true hc
    rw [b.env i c lt, restored]
    cases inputBit c <;> simp [hi, shift, Nat.ne_of_gt pos]
  apply (sameColumns agree r checked).mpr
  exact b.physical i r (by rw [retainedRows, ite_eq_right hi]; exact (complete_iff r).mpr (.inr hr))

private theorem sat (i : Fin 16) : circuit.Sat (b.w i) := by
  refine ⟨b.one i, ?_⟩
  intro r hr
  apply (normalize_holds _ (b.one i) r).mp
  have member : normalizeRow r ∈ complete := by
    rw [← source_eq]
    obtain ⟨t, ht, rfl⟩ := List.mem_map.mp hr
    exact List.mem_map_of_mem ht
  rcases (complete_iff _).mp member with commonRow | omittedRow
  · exact (sameColumns (b.fixed i) _ (stableKept _ commonRow)).mpr (b.common i _ commonRow)
  · exact b.missing i _ omittedRow

open ProtogaLattice.Protocols.Memory.MemoryTrace

private def witnessAt (z : Values) : Witness Params.v1Modulus where
  entries c := ⟨(z c).val, by omega, by exact_mod_cast (z c).isLt⟩

private def witness := witnessAt b.z

private theorem projected :
    HoldsRows circuit.catalog 16 shift b.witness (b.rows.map circuit.memoryWitness) := by
  have checked : circuit.catalog.all (fun m =>
      m.ports.all (fun p => p.columns.all (fun c => decide (c < 6318 ∧ inputBit c = none)))) = true := by decide
  refine ⟨by simp [rows], ?_⟩
  intro i hi m hm p hp c hc
  have small := of_decide_eq_true (List.all_eq_true.mp
    (List.all_eq_true.mp (List.all_eq_true.mp checked m hm) p hp) c hc)
  simp only [rows, List.getElem_map, List.getElem_ofFn]
  change ((b.z (shift i c)).val : ℤ) = ((circuit.env (b.w ⟨i, by simpa [rows] using hi⟩) c).val : ℤ)
  rw [b.unchanged _ c small.1 small.2]

#print axioms first
#print axioms last
#print axioms chained
#print axioms publicInputs
#print axioms missing
#print axioms sat
#print axioms projected

open ProtogaLattice.Protocols.Memory

private def packed := batchCatalog circuit.catalog 16 shift

private theorem boundedReorder {es order : List Event} (perm : Reorders es order)
    (bounded : Description.BoundedEvents order) : Description.BoundedEvents es := by
  obtain ⟨tagged, reorder, _, rfl⟩ := perm
  intro e he
  apply bounded e
  apply (reorder.map Prod.fst).symm.subset
  rwa [List.zipIdx_map_fst]

private theorem validRun {p : Plan} {binding : Binding} {initial : MemoryState}
    {slots : List (List Nat)} {accesses : List PortAccess} {final : Machine}
    (distinct : (circuit.catalog.map MemorySpec.memoryId).Nodup)
    (disjoint : binding.Disjoint circuit.catalog) (start : binding.Initial circuit.catalog p initial)
    (order : SlotOrder packed b.witness slots)
    (inRange : ∀ e ∈ slotEvents packed b.witness slots, binding.InRange e.memory e.address)
    (bound : List.Forall₂ (binding.Binds circuit.catalog) (slotEvents packed b.witness slots) accesses)
    (exec : accessAll p.toGeometry (initialMachine p) accesses = some final) :
    ∃ state, circuit.ValidRun b.input b.output initial state b.rows ∧
      Agrees p.toGeometry circuit.catalog binding state final.memory := by
  obtain ⟨state, replay, agree⟩ :=
    replay_of_agrees disjoint bound (agrees_initial start) inRange exec
  have bySlot := reorders_of_slotOrder order
  have byRow := (reorders_batchCatalog distinct b.projected).1
  have widths := boundedReorder byRow (boundedReorder bySlot
    (Description.boundedEvents_of_valid_accesses bound (accessAll_eq_some exec).2))
  refine ⟨state, ⟨b.first, b.last, ?_, b.chained,
    replay_of_reorders byRow (replay_of_reorders bySlot replay)⟩, agree⟩
  intro w hw
  constructor
  · obtain ⟨i, rfl⟩ := List.mem_ofFn.mp hw
    exact b.sat i
  · intro e he
    exact widths e (List.mem_flatMap.mpr ⟨circuit.memoryWitness w, List.mem_map_of_mem hw, he⟩)

#print axioms validRun

end Batch
end JointBridge
