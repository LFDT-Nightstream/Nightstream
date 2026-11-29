import TerminalFactors
import NightstreamFPrime.Spec.Compression.Verifier.Pass

open Aeneas Aeneas.Std Result nightstream ns_compress CompressionTrace
open NightstreamFPrime.Spec NightstreamFPrime.Spec.Compression
open NightstreamFPrime.Export.BoundedDepth.OpeningRequestsRust
open scoped Production

namespace Nightstream.TerminalCounts

private abbrev Native := ClaimRows.Coord
private abbrev W := akita.requests.Word

noncomputable def table (xs : List K) (w : K) :=
  (List.range (2 ^ xs.length)).map fun i => w * Lib.eqAt xs i

private theorem table_append (xs : List K) (x w : K) :
    table (xs ++ [x]) w = table xs (w - w * x) ++ table xs (w * x) := by
  let N := 2 ^ xs.length
  have split (i : ℕ) := Verifier.eqAt_split xs.length (xs ++ [x]) i
  simp only [List.take_left, List.drop_left] at split
  unfold table
  simp only [List.length_append, List.length_singleton, pow_succ, Nat.mul_two, List.range_add,
    List.map_append, List.map_map]
  congr 1
  · apply List.map_congr_left
    intro j member
    have small := List.mem_range.mp member
    rw [← split j, Nat.mod_eq_of_lt small, Nat.div_eq_of_lt small]
    simp [Lib.eqAt]
    ring
  · apply List.map_congr_left
    intro j member
    have small := List.mem_range.mp member
    change w * Lib.eqAt _ (N + j) = _
    have pos : 0 < N := by positivity
    have mod' : (N + j) % N = j := by rw [Nat.add_mod_left, Nat.mod_eq_of_lt small]
    have div' : (N + j) / N = 1 := by rw [Nat.add_div_left _ pos, Nat.div_eq_of_lt small]
    rw [← split (N+j)]
    change w * (Lib.eqAt xs ((N+j)%N) * Lib.eqAt [x] ((N+j)/N)) = _
    rw [mod', div']
    simp [Lib.eqAt]
    ring

theorem expanded (xs : List K) (x w : K) :
    table (xs ++ [x]) w =
      ((table xs w).map fun t => t - t*x) ++ ((table xs w).map fun t => t*x) := by
  rw [table_append]
  unfold table
  simp only [List.map_map]
  congr 1 <;> apply List.map_congr_left <;> intro i _ <;> dsimp only [Function.comp_apply] <;> ring

private theorem take_both {α : Type} (a b : List α) (n : ℕ) :
    (a.take n ++ b).take n = (a ++ b).take n := by
  by_cases short : a.length ≤ n
  · rw [List.take_of_length_le short]
  · have h : n ≤ a.length := by omega
    rw [List.take_append_of_le_length (by simp [h] : n ≤ (a.take n).length),
      List.take_append_of_le_length h, List.take_take, Nat.min_self]

private theorem predecessor (i : Usize) (positive : 0 < i.val) :
    (i.wrapping_sub 1#usize).val + 1 = i.val := by
  rw [Usize.wrapping_sub_val_eq]
  have sz := i.hSize
  rw [show (1#usize).val = 1 by rfl,
    show i.val + (UScalar.size .Usize - 1) = (i.val - 1) + UScalar.size .Usize by omega,
    Nat.add_mod_right, Nat.mod_eq_of_lt (by omega)]
  omega

private theorem fill (p : Slice Native) (bits n : Usize) (w : W) (a b : alloc.vec.Vec W)
    (bitsBound : bits.val ≤ p.val.length) (room : a.val.length ≤ n.val)
    (run : weights.counts.equalities p bits n w a = .ok b) :
    b.val.map decode = (a.val.map decode ++ table ((p.val.take bits.val).map decodeNative) (decode w)).take n.val := by
  rw [weights.counts.equalities.eq_1] at run
  split at run
  next full =>
    cases Result.ok.injEq.mp run
    change n.val ≤ a.val.length at full
    have k : n.val = (a.val.map decode).length := by simp; omega
    rw [k, List.take_append_length]
  next notFull =>
    change ¬n.val ≤ a.val.length at notFull
    split at run
    next zero =>
      subst bits
      rw [pushValue run]
      simp only [List.map_append, List.map_cons, List.map_nil]
      have enough : (a.val.map decode ++ [decode w]).length ≤ n.val := by simp; omega
      simpa [table, Lib.eqAt] using (List.take_of_length_le enough).symm
    next positive =>
      have positive' : 0 < bits.val := by rw [UScalar.eq_equiv] at positive; change bits.val ≠ 0 at positive; omega
      let j := bits.wrapping_sub 1#usize
      have step : j.val + 1 = bits.val := predecessor bits positive'
      have inside : j.val < p.val.length := by omega
      simp only [lift, bind_ok, coordinate_projection] at run
      obtain ⟨x, atX, run⟩ := returned run
      obtain ⟨high, mul, run⟩ := returned run
      obtain ⟨low, sub, run⟩ := returned run
      obtain ⟨mid, left, run⟩ := returned run
      have ix := Slice.index_usize_spec p j inside
      rw [atX, WP.spec_ok] at ix
      have l := fill p j n low a mid inside.le room left
      have len := congrArg List.length l
      simp only [List.length_map, List.length_take] at len
      have r := fill p j n high mid b inside.le (by omega) run
      rw [r, l, take_both, List.append_assoc]
      rw [← step, List.take_succ_eq_append_getElem inside, List.map_append, List.map_singleton,
        table_append, ← ix]
      rw [decode_word_sub sub, decode_word_mul mul]
      rfl
termination_by bits.val
decreasing_by all_goals change j.val < bits.val; omega

theorem scaledEqualities {p : Slice Native} {n : Usize} {a b : alloc.vec.Vec W} {w : W}
    (run : weights.counts.equalities p p.len n w a = .ok b) (empty : a.val = []) :
    b.val.map decode = ((List.range (2 ^ p.val.length)).map
      fun j => decode w * Lib.eqAt (p.val.map decodeNative) j).take n.val := by
  have h := fill p p.len n w a b (by rfl) (by simp [empty]) run
  change _ = (_ ++ table ((p.val.take p.val.length).map decodeNative) _).take n.val at h
  simpa only [empty, List.map_nil, List.nil_append, List.take_length, table, List.length_map] using h

theorem equalities {p : Slice Native} {n : Usize} {a b : alloc.vec.Vec W}
    (run : weights.counts.equalities p p.len n akita.requests.Word.ONE a = .ok b)
    (empty : a.val = []) (full : b.val.length = n.val) :
    b.val.map decode = (List.range n.val).map (Lib.eqAt (p.val.map decodeNative)) := by
  have h := fill p p.len n akita.requests.Word.ONE a b (by rfl) (by simp [empty]) run
  change _ = (_ ++ table ((p.val.take p.val.length).map decodeNative) _).take n.val at h
  have one : decode akita.requests.Word.ONE = 1 := by unfold akita.requests.Word.ONE; rfl
  simp [empty, table, one, ← List.map_take] at h
  have len := congrArg List.length h
  simp only [List.length_map, List.length_range, full] at len
  simpa [← len] using h

end Nightstream.TerminalCounts
