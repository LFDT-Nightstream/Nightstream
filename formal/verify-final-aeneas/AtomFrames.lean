import SlotDecoding
import AtomRender

open Aeneas Aeneas.Std Result compiler_delivery nightstream_fprime bounded_depth atoms CompressionTrace
open NightstreamFPrime.Export.Codec Nightstream.ReferencePackage Nightstream.SlotDecoding

namespace Nightstream.AtomParser

private theorem memberSize {n : Nat} {x : AtomValue} (xs : Aeneas.Data.ListN.ListN AtomValue n)
    (mem : x ∈ xs.toList) : sizeOf x < sizeOf xs := by
  induction xs with
  | nil => cases mem
  | cons hd tl ih =>
    change x ∈ hd :: tl.toList at mem
    rcases List.mem_cons.mp mem with rfl | later
    · simp +arith
    · have := ih later; simp +arith; omega

private theorem smaller {x : AtomValue} {xs : alloc.vec.Vec AtomValue} (mem : x ∈ xs.val) :
    sizeOf x < sizeOf (AtomValue.List xs) := by
  rcases xs with ⟨⟨n,list,bound⟩⟩
  have := memberSize list mem
  simp +arith; omega

def value : AtomValue → Value
  | .Word w => .atom w.val
  | .List xs => .array (xs.val.attach.map fun ⟨x,_⟩ => value x)
termination_by v => sizeOf v
decreasing_by exact smaller ‹_›

theorem represents (v : AtomValue) : Represents v (value v) := by
  cases v with
  | Word w => rw [value]; exact .atom rfl
  | List xs =>
    rw [value, List.attach_map_val]
    apply Represents.array (v := .List xs) rfl
    rw [List.forall₂_map_right_iff, List.forall₂_same]
    exact fun x mem => represents x
termination_by sizeOf v
decreasing_by exact smaller ‹_›

abbrev Frame := alloc.vec.Vec AtomValue
def frameValue (x : Frame) : List Value := x.val.map value

structure Matches (r : Reader) (s : State) : Prop where
  depth : r.depth.val = s.frames.length
  storage : ∃ room, r.stack.val.map frameValue = s.frames.reverse ++ List.replicate room []
  number : r.number.map UScalar.val = s.number
  done : r.done.map value = s.done

theorem cleared {r : Reader} {s : State} (m : Matches r s) :
    Matches {r with number := none} {s with number := none} := ⟨m.depth,m.storage,rfl,m.done⟩

theorem before {n : Usize} (pos : 0 < n.val) : (n.wrapping_sub 1#usize).val = n.val-1 := by
  have bound := n.hSize
  rw [Usize.wrapping_sub_val_eq, show (1#usize).val = 1 by rfl,
    show n.val + (UScalar.size .Usize - 1) = (n.val-1) + UScalar.size .Usize by omega,
    Nat.add_mod_right,Nat.mod_eq_of_lt (by omega)]

structure Top (head : List Value) (tail : List (List Value))
    (room : Nat) (entry : Frame) (back : Frame → alloc.vec.Vec Frame) : Prop where
  read : frameValue entry = head
  replace : ∀ next, (back next).val.map frameValue = tail.reverse ++ frameValue next :: List.replicate room []

theorem top {table : alloc.vec.Vec Frame} {i : Usize} {head : List Value} {tail : List (List Value)}
    {room : Nat} {entry : Frame} {back : Frame → alloc.vec.Vec Frame}
    (index : i.val = tail.length) (data : table.val.map frameValue = tail.reverse ++ head :: List.replicate room [])
    (read : table.index_mut (core.slice.index.SliceIndexUsizeSlice Frame) i = .ok (entry,back)) :
    Top head tail room entry back := by
  have size := congrArg List.length data
  simp only [List.length_map,List.length_append,List.length_reverse,List.length_cons,List.length_replicate] at size
  have lt : i.val < table.val.length := by omega
  rw [alloc.vec.Vec.index_mut_slice_index] at read
  have spec := alloc.vec.Vec.index_mut_usize_spec table i lt
  rw [read,WP.spec_ok] at spec
  obtain ⟨rfl,rfl⟩ := spec
  constructor
  · have get := congrArg (fun xs => xs[i.val]?) data
    simpa [index,List.getElem?_append_right, List.getElem?_eq_getElem (index ▸ lt)] using get
  · intro x
    rw [alloc.vec.Vec.set_val_eq,List.map_set,data,index,List.set_append_right _ _ (by simp),List.length_reverse,
      Nat.sub_self]
    rfl

theorem appended {r out : Reader} {s : State} (m : Matches r s) (empty : s.number = none) (x : AtomValue)
    (h : r.append x = .ok (.Ok (),out)) : Matches out (emit s (value x)) := by
  unfold Reader.append at h
  split at h
  next => cases Result.ok.injEq.mp h
  next go =>
    simp only [lift,bind_ok] at h
    obtain ⟨⟨v,back⟩,indexed,h⟩ := returned h
    obtain ⟨next,pushed,h⟩ := returned h
    cases Result.ok.injEq.mp h
    have pos : 0 < r.depth.val := Nat.pos_of_ne_zero (fun e => go (UScalar.eq_of_val_eq e))
    obtain ⟨depth,⟨room,storage⟩,num,done⟩ := m
    cases frames : s.frames with
    | nil => simp [frames] at depth; omega
    | cons head tail =>
      rw [frames,List.length_cons] at depth
      simp only [frames,List.reverse_cons,List.append_assoc,List.singleton_append] at storage
      have obs := top (by rw [before pos,depth]; omega) storage indexed
      have pushedValue : frameValue next = head ++ [value x] := by
        rw [frameValue,pushValue pushed,List.map_append,List.map_singleton,←obs.read]
        rfl
      simp only [emit,frames]
      refine ⟨depth,⟨room,?_⟩,num.trans empty,done⟩
      rw [obs.replace next,pushedValue,List.reverse_cons,List.append_assoc,List.singleton_append]

theorem flushed {r out : Reader} {s : State} (m : Matches r s)
    (h : r.finish_number = .ok (.Ok (),out)) : Matches out (flush s) := by
  unfold Reader.finish_number at h
  cases num : r.number with
  | none =>
    simp [core.option.Option.take,num] at h
    subst out
    have no : s.number = none := by rw [←m.number,num]; rfl
    rw [flush,no]
    exact ⟨m.depth,m.storage,no.symm,m.done⟩
  | some w =>
    simp only [core.option.Option.take,num] at h
    have yes : s.number = some w.val := by rw [←m.number,num]; rfl
    rw [flush,yes]
    have ok := appended (cleared m) rfl (.Word w) h
    simpa only [value, emit] using ok

end Nightstream.AtomParser
