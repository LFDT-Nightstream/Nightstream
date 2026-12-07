import ProtogaLattice.Implementation.IVC.Scheme.Update.Physical.InheritedUpdate
import Mathlib.Data.Fin.Tuple.Take

/-!
# Fresh witness elements used by the v1 recursive update

DR-033 places the 41-digit field columns and one-digit lane columns consecutively.
The augmented assignment reads only the ring elements occupied by those columns.
-/

namespace ProtogaLattice.Exec.IVC.AdaptiveFoldGame.FreshSpanPrefix

open Protocols.IVC Circuit PhysicalOpeningParts
attribute [local instance] fact_nonSquare_v1

def count (a : Application) := spanElements 64 41 v1LaneFirstColumn a.spans

theorem fits (a : Application) : count a ≤ 2^19 :=
  ((v1LaneFits_iff_first a.room a.block a.spans).mp a.fits).2.2.2

def clip (a : Application) (w : WitnessVector (2^19)) : WitnessVector (count a) :=
  Fin.take _ (fits a) w

def extend (a : Application) (w : WitnessVector (count a)) : WitnessVector (2^19) :=
  fun j => if h : j.val < count a then w ⟨j.val,h⟩ else 0

theorem used_lane (a : Application) (c : Fin a.logCols → Bool)
    (i : Fin ((spanLayoutC a.logCols (2^19) 64 41 v1LaneFirstColumn a.spans).span.width c)) :
    (((spanLayoutC a.logCols (2^19) 64 41 v1LaneFirstColumn a.spans).span.lane ⟨c,i⟩).1 : ℕ) < count a := by
  rw [(spanLayoutC_lane _).1]
  have hi := i.isLt
  change i.val < spanWidth _ _ _ _ _ _ c at hi
  have wi := hi.trans_le spanWidth_le
  have total := spanPlace_end_le (Nat.zero_lt_of_lt wi)
  dsimp only at *
  unfold count spanElements
  omega

theorem assignment (a : Application) (seed : List UInt8) (w : WitnessVector (2^19)) :
    (a.lane seed).lay.decodeLaneC (extend a (clip a w)) = (a.lane seed).lay.decodeLaneC w := by
  let L := spanLayoutC a.logCols (2^19) 64 41 v1LaneFirstColumn a.spans
  change L.decodeLaneC _ = L.decodeLaneC w
  funext j
  unfold LaneLayoutC.decodeLaneC LaneLayoutC.decodeAt
  split
  · rfl
  · apply congrArg sumFin
    funext i
    rw [show extend a (clip a w) (L.span.lane ⟨_,i⟩).1 = w (L.span.lane ⟨_,i⟩).1 by
      rw [extend,dite_eq_left (used_lane a _ i)]
      rfl]

theorem read (a : Application) (seed : List UInt8) (w : WitnessVector (2^19)) :
    (a.relation seed).read (extend a (clip a w)) = (a.relation seed).read w :=
  congrArg (v1LaneLayout a.room seed a.block a.spans).read (assignment a seed w)

def bits (a : Application) := 4096 * count a

theorem bytes (a : Application) (w : WitnessVector (2^19)) :
    (vecBytes w).take (bits a) = seedBits (RqC.encodeVec (clip a w)) := by
  let headBytes := RqC.encodeVec (clip a w)
  let suffix := ((List.ofFn w).drop (count a)).flatMap RqC.encode
  have split : RqC.encodeVec w = headBytes ++ suffix := by
    have encoded {n : Nat} (v : WitnessVector n) : RqC.encodeVec v = (List.ofFn v).flatMap RqC.encode := by
      simp only [RqC.encodeVec,encodeFn,List.flatMap_def,List.map_ofFn,Function.comp_def]
    simp only [headBytes,suffix,encoded,clip,Fin.ofFn_take_eq_take_ofFn,← List.flatMap_append,List.take_append_drop]
  have n : (seedBits headBytes).length = bits a := by
    rw [seedBits_length,RqC.length_encodeVec]
    unfold bits
    omega
  rw [vecBytes,split,← n]
  simp only [seedBits,List.flatMap_append,List.take_left,headBytes]

end ProtogaLattice.Exec.IVC.AdaptiveFoldGame.FreshSpanPrefix
