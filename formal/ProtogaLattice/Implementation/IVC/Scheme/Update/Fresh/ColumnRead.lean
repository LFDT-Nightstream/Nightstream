import ProtogaLattice.Implementation.IVC.Scheme.Update.Fresh.CoefficientRead

/-!
# Single-scan DR-033 column input for the recursive update
-/

namespace ProtogaLattice.Exec.IVC.AdaptiveFoldGame.FreshColumnRead

open Protocols.IVC Circuit PhysicalOpeningParts PhysicalBitProgram PhysicalTapeUpdate FreshCoefficientRead
attribute [local instance] fact_nonSquare_v1

variable (a : Application) (c : Fin a.logCols → Bool)

abbrev layout := spanLayoutC a.logCols (2^19) 64 41 v1LaneFirstColumn a.spans

def start := 8 + vectorBits + 64*(spanPlace 41 v1LaneFirstColumn a.spans (binEquiv _ c)).1
def width := 64*((layout a).span.width c)

def packed (o : Opening (2^19)) := ((openingEncoding.encode o).drop (start a c)).take (width a c)

theorem width_bound : width a c ≤ 2624 := by
  by_cases h : 1 ≤ (layout a).span.width c
  · obtain full | ⟨_,_,single⟩ := spanLayoutC_width h
    · simp [width,full]
    · simp [width,single]
  · unfold width; omega

theorem packed_break (b : WitnessVector (2^19)) : packed a c (.inr b) = [] := by
  rw [packed,broken,List.drop_of_length_le (by rw [List.length_append,seedBits_length,vec_length]; unfold start; simp)]
  exact List.take_nil

theorem machine : width a c ≤ 2624 ∧ Nonempty (AffineMachine (3*(start a c+width a c+1)+26) 1 (width a c+2)
    openingEncoding raw (packed a c)) :=
  ⟨width_bound a c,scan_machine openingEncoding (packed a c) _ _ (fun _ => rfl)⟩

theorem digit_window (o : Opening (2^19)) (i : Fin ((layout a).span.width c)) :
    (((packed a c o).drop (64*i.val)).take 64) =
      field ((layout a).span.lane ⟨c,i⟩).1 ((layout a).span.lane ⟨c,i⟩).2 o := by
  have room : 64 ≤ width a c - 64*i.val := by unfold width; have := i.isLt; omega
  rw [packed,List.drop_take,List.take_take,Nat.min_eq_left room,List.drop_drop,← window]
  congr 2
  obtain ⟨r,j⟩ := spanLayoutC_lane (ℓz := a.logCols) (m := 2^19) (N := 64)
    (w := 41) (head := v1LaneFirstColumn) (spans := a.spans) ⟨c,i⟩
  unfold start skipBits byteOffset layout
  dsimp only at r j
  simp only [r,j]
  omega

def value (bits : List Bool) : Fin Params.v1Modulus :=
  if c = (fun _ => false) then 1 else
    sumFin fun i : Fin ((layout a).span.width c) =>
      Fin.ofNat _ (3 ^ i.val) * digit ((bits.drop (64*i.val)).take 64)

theorem assignment (seed : List UInt8) (W w : WitnessVector (2^19)) :
    value a c (packed a c (.inl (W,w))) = (a.lane seed).lay.decodeAt w c := by
  unfold value LaneLayoutC.decodeAt
  split
  · rfl
  · apply congrArg sumFin
    funext i
    rw [digit_window]
    exact congrArg (_ * ·) (decoded _)

def decodedAssignment (o : Opening (2^19)) (j : Fin (2^a.logCols)) : Fin Params.v1Modulus :=
  let col := (binEquiv a.logCols).symm j
  value a col (packed a col o)

theorem relation (seed : List UInt8) (W w : WitnessVector (2^19)) :
    (v1LaneLayout a.room seed a.block a.spans).read (decodedAssignment a (.inl (W,w))) =
      (a.relation seed).read w := by
  apply congrArg (v1LaneLayout a.room seed a.block a.spans).read
  funext j
  exact assignment a _ seed W w

end ProtogaLattice.Exec.IVC.AdaptiveFoldGame.FreshColumnRead
