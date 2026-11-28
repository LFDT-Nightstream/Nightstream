import TerminalCountEquality

open NightstreamFPrime.Spec NightstreamFPrime.Spec.Compression
open scoped Production

noncomputable section
namespace Nightstream.BlockEquality

def partialRows (xs : List K) (x : K) (i room : ℕ) : List K :=
  ((xs.take i).map fun t => t-t*x) ++ (xs.drop i ++ ((xs.take (min i room)).map fun t => t*x))

theorem partialLength (xs : List K) (x : K) (i room : ℕ) (fit : i ≤ xs.length) :
    (partialRows xs x i room).length = xs.length + min i room := by
  simp [partialRows]
  omega

theorem partialRead (xs : List K) (x : K) (i room : ℕ) (h : i < xs.length) :
    (partialRows xs x i room)[i]? = some xs[i] := by
  unfold partialRows
  rw [List.getElem?_append_right (by simp), List.length_map, List.length_take, Nat.min_eq_left h.le, Nat.sub_self, List.drop_eq_getElem_cons h]
  rfl

theorem advance (xs : List K) (x : K) (i room : ℕ) (h : i < xs.length) :
    ((partialRows xs x i room).set i (xs[i] - xs[i]*x)) ++ (if i < room then [xs[i]*x] else []) =
      partialRows xs x (i+1) room := by
  unfold partialRows
  rw [List.drop_eq_getElem_cons h, List.set_append_right _ _ (by simp), List.take_succ_eq_append_getElem h]
  simp only [List.length_map, List.length_take, Nat.min_eq_left h.le, Nat.sub_self, List.cons_append,
    List.map_append, List.map_singleton, List.append_assoc]
  split
  next small =>
    rw [Nat.min_eq_left small.le, Nat.min_eq_left (by omega : i+1 ≤ room), List.take_succ_eq_append_getElem h]
    simp [List.append_assoc]
    rw [List.take_succ_eq_append_getElem (by simpa using h : i < (xs.map fun t => t*x).length), List.getElem_map]
  next full =>
    simp [Nat.min_eq_right (by omega : room ≤ i), Nat.min_eq_right (by omega : room ≤ i+1)]

theorem complete (xs : List K) (x : K) (n : ℕ) :
    partialRows (xs.take n) x (xs.take n).length (n - (xs.take n).length) =
      ((xs.map fun t => t-t*x) ++ (xs.map fun t => t*x)).take n := by
  have finish (ys : List K) (room : ℕ) : partialRows ys x ys.length room =
      (ys.map fun t => t-t*x) ++ ((ys.take room).map fun t => t*x) := by
    unfold partialRows
    rw [List.take_length, List.drop_length, List.nil_append]
    by_cases fits : ys.length ≤ room
    · rw [Nat.min_eq_left fits, List.take_length, List.take_of_length_le fits]
    · rw [Nat.min_eq_right (by omega)]
  rw [finish, List.take_append, List.length_map, List.map_take, List.take_take, List.map_take, List.length_take]
  congr 1
  by_cases fits : xs.length ≤ n
  · rw [Nat.min_eq_right fits, Nat.min_eq_left (by omega)]
  · have h : n ≤ xs.length := by omega
    simp [Nat.min_eq_left h, Nat.sub_eq_zero_of_le h]

end Nightstream.BlockEquality
