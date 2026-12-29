import WasmTemplate
import WasmEvents

open ProtogaLattice.Exec Memory Circuit CreateHistory JointCircuit Lowering.Starstream
open TraceRefinement IoRows

namespace JointBridge.Wasm

open private rowBase groupBase stepCount from WasmProjection
open private Requests flags bit start tailStart inputs hashRows hashRequests payloadCol payload limb
  found found_sound checkTemplate from WasmTemplate
open private original from scripts.Create.StarstreamSource
open private eventCompress compression_sound EventPermutation.eval from EventCompression
open private Cursor Cursor.mk Cursor.chain Cursor.saved Cursor.inside advance previous from WasmEvents

private def flag (x : F) := x.val == 1
private def H (z : Memory.Env) (qs : Requests) := RowsHold z (qs.map Prod.snd)

private def read4 (z : Memory.Env) (base : Nat) : IoRows.Digest := fun j => z (base + j.val)
private def initialCursor (z : Memory.Env) (i : Nat) : Cursor :=
  Cursor.mk (read4 z (rowBase i + 415)) (read4 z (rowBase i + 395)) (flag (z (rowBase i + 393)))
private def finalCursor (z : Memory.Env) (i : Nat) : Cursor :=
  Cursor.mk (read4 z (rowBase i + 419)) (read4 z (rowBase i + 399)) (flag (z (rowBase i + 394)))

private theorem exit_inside {a x y u v w e : F}
    (ha : IsBit a) (hx : IsBit x) (hy : IsBit y) (hu : IsBit u) (hv : IsBit v) (hw : IsBit w)
    (inside : (x + y) * (a - 1) = 0) (sum : u + v + w + e = y) (exit : e = 1) : a = 1 := by
  subst e
  rcases ha with rfl | h
  · rcases hx with rfl | rfl <;> rcases hy with rfl | rfl
    · rcases hu with rfl | rfl <;> rcases hv with rfl | rfl <;> rcases hw with rfl | rfl <;>
        exact absurd sum (by decide)
    all_goals exact absurd inside (by decide)
  · exact h

private theorem enabled {x : F} (b : IsBit x) : flag x = true ↔ x = 1 := by
  rcases b with rfl | rfl <;> decide

private theorem disabled {x : F} (b : IsBit x) : flag x = false ↔ x = 0 := by
  rcases b with rfl | rfl <;> decide

private structure Signals (z : Memory.Env) (i : Nat) : Prop where
  bits : [485,502,465,393,394].all (fun k => (z (rowBase i + k)).val ≤ 1) = true
  enter : IsBit (z (rowBase i + 485))
  exit : IsBit (z (rowBase i + 502))
  absorb : IsBit (z (rowBase i + 465))
  legal : (flag (z (rowBase i + 485)) = true →
    Cursor.inside (initialCursor z i) = false ∧ flag (z (rowBase i + 465)) = false) ∧
    (flag (z (rowBase i + 502)) = true → Cursor.inside (initialCursor z i) = true)
  next : Cursor.inside (finalCursor z i) =
    (if flag (z (rowBase i + 485)) then true else
      Cursor.inside (initialCursor z i) && !flag (z (rowBase i + 502)))

private theorem small {x : F} (b : IsBit x) : x.val ≤ 1 := by
  rcases b with rfl | rfl <;> decide

private theorem toggle {a b en ex : F} (ha : IsBit a) (he : IsBit en) (hx : IsBit ex)
    (eq : b + ex = a + en) (enter : en = 1 → a = 0) (exit : ex = 1 → a = 1) :
    flag b = (if flag en then true else flag a && !flag ex) := by
  have next := eq_sub_of_add_eq eq
  subst b
  rcases ha with rfl | rfl <;> rcases he with rfl | rfl <;> rcases hx with rfl | rfl
  all_goals first | decide | exact absurd (enter rfl) (by decide) | exact absurd (exit rfl) (by decide)

private theorem signals {z : Memory.Env} {i : Nat} (h : H z (flags i)) : Signals z i := by
  simp only [H, flags, bit, List.map_cons, rowsHold_cons, Row.equal_holds, Row.product_holds,
    Lin.eval_var, Lin.eval_add, Lin.eval_ofConst, Lin.eval_zero, Lin.eval_sub, mul_sub_one_eq_zero_iff] at h
  obtain ⟨a,b,ab,en,x,y,u,v,w,ex,eq,h1,h2,h3,h4,_⟩ := h
  have enter := fun (e : z (rowBase i + 485) = 1) => by
    rw [e, one_mul] at h1
    exact h1
  have exit := exit_inside a x y u v w h2 h3
  refine ⟨?_, en, ex, ab, ⟨?_, ?_⟩, toggle a en ex eq enter exit⟩
  · simp [small en, small ex, small ab, small a, small b]
  · intro e
    have E := (enabled en).mp e
    rw [E, mul_one] at h4
    exact ⟨(disabled a).mpr (enter E), (disabled ab).mpr h4⟩
  · exact fun e => (enabled a).mpr (exit ((enabled ex).mp e))

private def msg (z : Memory.Env) (i : Nat) : IoRows.Block := fun k => z (payloadCol i k)
private def prev (z : Memory.Env) (i : Nat) := read4 z (rowBase i + 466)
private def sharedPrev (z : Memory.Env) (i : Nat) := read4 z (groupBase i)
private def sharedMsg (z : Memory.Env) (i : Nat) : IoRows.Block := fun k => z (groupBase i + 4 + k.val)
private def sharedOut (z : Memory.Env) (i : Nat) := read4 z (groupBase i + 724)

private theorem sharedHash {z : Memory.Env} {i : Nat} (sat : H z (hashRequests i)) :
    sharedOut z i = eventCompress (sharedPrev z i) (sharedMsg z i) := by
  have eq : (hashRequests i).map Prod.snd = hashRows i := by
    simp only [hashRequests, List.map_map, Function.comp_def, List.zipIdx_map_fst]
  unfold H at sat
  rw [eq] at sat
  have input : EventPermutation.eval z (inputs i) =
      List.ofFn (sharedPrev z i) ++ List.ofFn (sharedMsg z i) := by
    simp only [EventPermutation.eval, inputs, List.map_append, List.map_ofFn,
      Function.comp_def, Lin.eval_var]
    rfl
  exact funext (compression_sound (n := groupBase i + 12)
    (target := fun j => groupBase i + 724 + j.val) input sat)

private theorem limbValues {z : Memory.Env} {i : Nat} (j : Fin 4)
    (s : Signals z i) (h : H z (limb i j)) :
    prev z i j = previous (initialCursor z i) (flag (z (rowBase i + 502))) j ∧
    Cursor.saved (finalCursor z i) j =
      (if flag (z (rowBase i + 485)) then Cursor.chain (initialCursor z i)
        else Cursor.saved (initialCursor z i)) j ∧
    (flag (z (rowBase i + 465)) = true → sharedPrev z i j = prev z i j ∧
      sharedOut z i j = Cursor.chain (finalCursor z i) j) ∧
    (flag (z (rowBase i + 485)) = true → Cursor.chain (finalCursor z i) j = 0) ∧
    (flag (z (rowBase i + 485)) = false → flag (z (rowBase i + 465)) = false →
      Cursor.chain (finalCursor z i) j = prev z i j) := by
  simp only [H, limb, List.map_cons, rowsHold_cons, Row.product_holds,
    Lin.eval_var, Lin.eval_ofConst, Lin.eval_zero, Lin.eval_sub] at h
  obtain ⟨save, keep, choose, enter, hash, stay, copy, _⟩ := h
  simp only [prev, sharedOut, sharedPrev, previous, finalCursor, initialCursor, read4,
    Nat.add_assoc]
  simp only [Nat.add_assoc] at save keep choose enter hash stay copy
  refine ⟨?_, ?_, ?_, ?_, ?_⟩
  · split <;> simp only [read4, Nat.add_assoc]
    · rename_i exit
      rw [(enabled s.exit).mp exit, one_mul] at choose
      exact (sub_left_inj.mp choose).symm
    · rename_i no
      rw [(disabled s.exit).mp (Bool.eq_false_iff.mpr no), zero_mul] at choose
      exact sub_eq_zero.mp choose.symm
  · split <;> simp only [read4, Nat.add_assoc]
    · rename_i en
      rw [(enabled s.enter).mp en, one_mul] at save
      exact sub_eq_zero.mp save
    · rename_i no
      rw [(disabled s.enter).mp (Bool.eq_false_iff.mpr no), sub_zero, one_mul] at keep
      exact sub_eq_zero.mp keep
  · intro ab
    rw [(enabled s.absorb).mp ab, one_mul] at hash copy
    exact ⟨sub_eq_zero.mp copy, (sub_eq_zero.mp hash).symm⟩
  · intro en
    rwa [(enabled s.enter).mp en, one_mul] at enter
  · intro en ab
    rw [(disabled s.absorb).mp ab, (disabled s.enter).mp en, sub_zero, sub_zero, one_mul] at stay
    exact sub_eq_zero.mp stay

private def Step (z : Memory.Env) (i : Nat) : Prop :=
  H z (flags i) ∧ (∀ j, H z (limb i j)) ∧ (∀ k, H z (payload i k)) ∧ H z (hashRequests i)

private theorem sharedValues {z : Memory.Env} {i : Nat} (h : Step z i)
    (on : flag (z (rowBase i + 465)) = true) :
    sharedPrev z i = prev z i ∧ sharedMsg z i = msg z i ∧
    sharedOut z i = Cursor.chain (finalCursor z i) := by
  have gates := fun j => (limbValues j (signals h.1) (h.2.1 j)).2.2.1 on
  refine ⟨funext fun j => (gates j).1, ?_, funext fun j => (gates j).2⟩
  funext k
  have p := h.2.2.1 k
  simp only [H, payload, List.map_cons, rowsHold_cons, Row.product_holds, Lin.eval_var,
    Lin.eval_zero, Lin.eval_sub, (enabled (signals h.1).absorb).mp on, one_mul] at p
  exact sub_eq_zero.mp p.1

private theorem cursor_eq {s : Cursor} {c v : IoRows.Digest} {a : Bool}
    (hc : Cursor.chain s = c) (hv : Cursor.saved s = v) (ha : Cursor.inside s = a) :
    s = Cursor.mk c v a := by rw [← hc, ← hv, ← ha]

private theorem stepValues {z : Memory.Env} {i : Nat} (h : Step z i) :
    prev z i = previous (initialCursor z i) (flag (z (rowBase i + 502))) ∧
    finalCursor z i = advance (initialCursor z i) (flag (z (rowBase i + 485)))
      (flag (z (rowBase i + 502))) (flag (z (rowBase i + 465))) (msg z i) := by
  have s := signals h.1
  have gates := fun j => limbValues j s (h.2.1 j)
  have p := funext fun j => (gates j).1
  have saved := funext fun j => (gates j).2.1
  refine ⟨p, ?_⟩
  have n := s.next
  unfold advance
  split
  · rename_i en
    rw [ite_eq_left en] at saved n
    have zero : Cursor.chain (finalCursor z i) = zeroDigest :=
      funext fun j => (gates j).2.2.2.1 en
    exact cursor_eq zero saved n
  · rename_i no
    rw [ite_eq_right no] at saved n
    dsimp only
    rw [← p]
    refine cursor_eq ?_ saved n
    split
    · rename_i on
      obtain ⟨a,b,c⟩ := sharedValues h on
      rw [← c, sharedHash h.2.2.2, a, b]
    · rename_i off
      exact funext fun j => (gates j).2.2.2.2 (Bool.eq_false_iff.mpr no) (Bool.eq_false_iff.mpr off)

private theorem stepOfTemplate {rows : Rows} {z : Memory.Env} {i : Nat}
    (ok : checkTemplate rows = true) (sat : RowsHold z (rows.toList.map original))
    (hi : i < stepCount) : Step z i := by
  simp only [checkTemplate, Bool.and_eq_true] at ok
  have h := List.all_eq_true.mp ok.2 i (List.mem_range.mpr hi)
  simp only [Bool.and_eq_true] at h
  refine ⟨found_sound h.1.1 sat, fun j => found_sound (List.all_eq_true.mp h.1.2 j
    (List.mem_finRange j)) sat, fun k => found_sound (List.all_eq_true.mp h.2 k
    (List.mem_finRange k)) sat, ?_⟩
  have lt : i / 8 < stepCount / 8 := by unfold stepCount at *; omega
  have group := found_sound (List.all_eq_true.mp ok.1.2 (i/8) (List.mem_range.mpr lt)) sat
  unfold H
  simpa only [hashRequests, hashRows, inputs, groupBase, Nat.mul_div_cancel _ (by decide : 0 < 8)]
    using group

#print axioms stepValues
#print axioms stepOfTemplate

end JointBridge.Wasm
