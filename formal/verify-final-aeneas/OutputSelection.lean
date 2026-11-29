import NightstreamFPrime.Export.Generic.CircuitRelation

open NightstreamFPrime NightstreamFPrime.Circuit NightstreamFPrime.Layout
open NightstreamFPrime.Export.Generic

namespace Nightstream.OutputSelection

def applyBlock (column start position : Nat) (previous : Option (Nat × Nat)) : Option (Nat × Nat) :=
  if start + 1080 ≤ column ∧ column < start + 1096 then
    some (position, column - (start + 1080))
  else previous

def selectLanes (column start position lane : Nat) (previous : Option (Nat × Nat)) : Option (Nat × Nat) :=
  if start + 1080 + lane ≤ column ∧ column < start + 1096 then
    some (position, column - (start + 1080))
  else previous

theorem selectLanes_step (column start position lane : Nat) (previous : Option (Nat × Nat))
    (inside : lane < 16) :
    selectLanes column start position lane previous =
      selectLanes column start position (lane + 1)
        (if column = start + 1080 + lane then some (position,lane) else previous) := by
  unfold selectLanes
  by_cases hit : column = start + 1080 + lane
  · have here : start + 1080 + lane ≤ column ∧ column < start + 1096 := by omega
    have later : ¬(start + 1080 + (lane + 1) ≤ column ∧ column < start + 1096) := by omega
    rw [ite_eq_left here, ite_eq_right later, ite_eq_left hit]
    rw [show column - (start + 1080) = lane by omega]
  · have same : (start + 1080 + lane ≤ column ∧ column < start + 1096) ↔
        (start + 1080 + (lane + 1) ≤ column ∧ column < start + 1096) := by omega
    simp only [same, ite_eq_right hit]

theorem selectLanes_done (column start position lane : Nat) (previous : Option (Nat × Nat))
    (done : 16 ≤ lane) : selectLanes column start position lane previous = previous := by
  have empty : ¬(start + 1080 + lane ≤ column ∧ column < start + 1096) := by omega
  simp [selectLanes, empty]

theorem selectLanes_zero (column start position : Nat) (previous : Option (Nat × Nat)) :
    selectLanes column start position 0 previous = applyBlock column start position previous := by
  simp only [selectLanes, applyBlock, Nat.add_zero]

def select (starts : List Nat) (column : Nat) : Option (Nat × Nat) :=
  starts.zipIdx.foldl (fun previous p => applyBlock column p.1 p.2 previous) none

private def laneWrites (width sboxStart start position : Nat) : List (Nat × R1CS.LinearCombination) :=
  List.ofFn fun lane : Fin 16 =>
    (start + 1080 + lane.val, CircuitRelation.toCombination
      (CircuitRelation.outputStateAt (width := width) sboxStart position lane))

def selectedForm (width sboxStart : Nat) (p : Nat × Nat) : R1CS.LinearCombination :=
  CircuitRelation.toCombination
    (CircuitRelation.outputStateAt (width := width) sboxStart p.1 ⟨p.2 % 16, Nat.mod_lt _ (by decide)⟩)

private theorem blockLookup (width sboxStart start position column : Nat)
    (table : Array (Option R1CS.LinearCombination)) (bound : start + 1096 ≤ table.size)
    (prior : Option (Nat × Nat))
    (old : Substitute.lookup table column = prior.map (selectedForm width sboxStart)) :
    Substitute.lookup (Substitute.fill table (laneWrites width sboxStart start position)) column =
      (applyBlock column start position prior).map (selectedForm width sboxStart) := by
  unfold applyBlock
  split
  next inside =>
    let lane : Fin 16 := ⟨column - (start + 1080), by omega⟩
    have col : column = start + 1080 + lane.val := by dsimp [lane]; omega
    have mem : (column, CircuitRelation.toCombination
        (CircuitRelation.outputStateAt (width := width) sboxStart position lane)) ∈
        laneWrites width sboxStart start position := by
      apply List.mem_ofFn.mpr
      exact ⟨lane,Prod.ext col.symm rfl⟩
    have single : ∀ other ∈ laneWrites width sboxStart start position, other.1 = column →
        other = (column, CircuitRelation.toCombination
          (CircuitRelation.outputStateAt (width := width) sboxStart position lane)) := by
      intro other member key
      obtain ⟨otherLane,rfl⟩ := List.mem_ofFn.mp member
      simp only at key
      have eq : otherLane = lane := Fin.ext (by omega)
      subst otherLane
      exact Prod.ext col.symm rfl
    have val := Substitute.fill_present table _ _ mem (by simp only; omega) single
    change Substitute.lookup _ column = some (selectedForm width sboxStart (position, lane.val))
    have same (l : Fin 16) : selectedForm width sboxStart (position, l.val) =
        CircuitRelation.toCombination (CircuitRelation.outputStateAt (width := width) sboxStart position l) := by
      simp only [selectedForm, Nat.mod_eq_of_lt l.isLt]
    rw [same]
    exact val
  next outside =>
    rw [Substitute.fill_absent]
    · exact old
    · intro write member key
      obtain ⟨i,rfl⟩ := List.mem_ofFn.mp member
      simp only at key
      have := i.isLt
      omega

private theorem blocksLookup (width sboxStart column : Nat) (bs : List (Frame.Block × Nat))
    (table : Array (Option R1CS.LinearCombination)) (prior : Option (Nat × Nat))
    (bounds : ∀ e ∈ bs, e.1.start + 1096 ≤ table.size)
    (old : Substitute.lookup table column = prior.map (selectedForm width sboxStart)) :
    Substitute.lookup (Substitute.fill table (bs.flatMap fun p => laneWrites width sboxStart p.1.start p.2)) column =
      (bs.foldl (fun prev p => applyBlock column p.1.start p.2 prev) prior).map (selectedForm width sboxStart) := by
  induction bs generalizing table prior with
  | nil => exact old
  | cons b bs ih =>
    simp only [List.flatMap_cons, List.foldl_cons]
    rw [show ∀ a b c, Substitute.fill a (b ++ c) = Substitute.fill (Substitute.fill a b) c from
      fun a b c => List.foldl_append]
    exact ih _ _ (fun e h => by rw [Substitute.fill_size]; exact bounds e (List.mem_cons_of_mem _ h))
      (blockLookup _ _ _ _ _ _ (bounds _ List.mem_cons_self) _ old)

theorem lookup (width sboxStart column : Nat) (bs : List Frame.Block) :
    Substitute.lookup (CircuitRelation.outputTable width sboxStart bs) column =
      (select (bs.map Frame.Block.start) column).map (selectedForm width sboxStart) := by
  have h := blocksLookup width sboxStart column bs.zipIdx
    (Array.replicate (CircuitRelation.tableSize bs) none) none (by
      intro e he
      simp only [Array.size_replicate]
      apply (CircuitRelation.foldl_max_le bs 0).2
      exact List.mem_iff_getElem.mpr ⟨_, by have := (List.mem_zipIdx he).2.1; omega, (List.mem_zipIdx he).2.2.symm⟩) (by
      simp [Substitute.lookup, Array.getD_eq_getD_getElem?, Array.getElem?_replicate]
      split <;> rfl)
  simpa [CircuitRelation.outputTable, Substitute.table, CircuitRelation.outputWrites, laneWrites,
    select, List.zipIdx_map, List.foldl_map] using h

end Nightstream.OutputSelection
