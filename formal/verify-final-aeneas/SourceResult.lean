import Aeneas

open Aeneas Aeneas.Std

namespace CompressionTrace

theorem returned {α β : Type} {r : Result α} {k : α → Result β} {b : β}
    (h : (r >>= k) = .ok b) : ∃ a, r = .ok a ∧ k a = .ok b := by
  cases r with
  | ret a => exact ⟨a, rfl, by simpa using h⟩
  | div => simp at h
  | vis e k => simp at h

theorem pushValue {α : Type} {p next : alloc.vec.Vec α} {x : α} (h : p.push x = .ok next) :
    next.val = p.val ++ [x] := by
  unfold alloc.vec.Vec.push at h
  dsimp only at h
  split at h
  · cases Result.ok.injEq.mp h
    simp [List.concat_eq_append]
  · simp at h

theorem sliceNextIndex {α : Type} (s : Slice α) (i : Usize) (room : i.val < s.val.length) :
    (i.wrapping_add 1#usize).val = i.val + 1 := by
  rw [Usize.wrapping_add_val_eq, Nat.mod_eq_of_lt]
  · rfl
  · have lim := UScalar.hSize s.len
    change s.val.length < _ at lim
    change i.val + 1 < _
    omega

end CompressionTrace
