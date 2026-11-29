import ResolvedRead
import SourceResult

open Aeneas Aeneas.Std Result ControlFlow CompressionTrace
open compiler_delivery compiler_delivery.nightstream_fprime bounded_depth expand
open Nightstream.ResolvedRead

namespace Nightstream.ResolvedInit

private theorem allocate {n : Usize} (bs : Buckets) {out : Buckets}
    (size : bs.val.length ≤ n.val) (clear : ∀ b ∈ bs.val, b.val = [])
    (h : empty_buckets_loop n bs = .ok out) :
    out.val.length = n.val ∧ ∀ b ∈ out.val, b.val = [] := by
  unfold empty_buckets_loop loop at h
  obtain ⟨step, tick, rest⟩ := returned h
  change empty_buckets_loop.body n bs = .ok step at tick
  unfold empty_buckets_loop.body at tick
  dsimp only at tick
  split at tick
  next room =>
    obtain ⟨next, pushed, tick⟩ := returned tick
    cases Result.ok.injEq.mp tick
    have eq := pushValue pushed
    have count : next.val.length = bs.val.length + 1 := by rw [eq]; simp
    have less : bs.val.length < n.val := room
    exact allocate next (by omega) (by
      intro b member
      rw [eq, List.mem_append, List.mem_singleton] at member
      rcases member with prior | rfl
      · exact clear _ prior
      · rfl) rest
  next done =>
    cases Result.ok.injEq.mp tick
    cases Result.ok.injEq.mp rest
    have endAt : ¬ bs.val.length < n.val := done
    exact ⟨by omega, clear⟩
termination_by n.val - bs.val.length

theorem empty {n : Usize} {bs : Buckets} (h : empty_buckets n = .ok bs) :
    bs.val.length = n.val ∧ ∀ b ∈ bs.val, b.val = [] :=
  allocate _ (Nat.zero_le _) (by simp [alloc.vec.Vec.new]) h

theorem first {sbox block f : Usize} (h : output_first sbox block = .ok (some f)) :
    f.val = sbox.val + block.val * 150 + 134 := by
  have offset : LAST_FULL_ROUND_SBOX_START = .ok 134#usize := by
    unfold LAST_FULL_ROUND_SBOX_START package.v1_2.SBOX_ROWS BLOCK_LANES
    have sub := Usize.sub_spec (x := 150#usize) (y := 16#usize) (by decide)
    cases eq : (150#usize - 16#usize : Result Usize) with
    | div => simp [eq] at sub
    | vis => simp [eq] at sub
    | ret v =>
      rw [eq, WP.spec_ok] at sub
      exact congrArg Result.ok (UScalar.eq_of_val_eq sub.1)
  simp only [output_first, package.v1_2.SBOX_ROWS, lift, bind_ok, offset] at h
  have mul := Usize.checked_mul_bv_spec block 150#usize
  cases m : block.checked_mul 150#usize with
  | none => simp [m] at h
  | some x =>
    rw [m] at mul
    simp only [m] at h
    have add := Usize.checked_add_bv_spec sbox x
    cases a : sbox.checked_add x with
    | none => simp [a] at h
    | some y =>
      rw [a] at add
      simp only [a, Result.ok.injEq] at h
      have final := Usize.checked_add_bv_spec y 134#usize
      rw [h] at final
      exact final.2.1.trans (by rw [add.2.1, mul.2.1]; rfl)

end Nightstream.ResolvedInit
