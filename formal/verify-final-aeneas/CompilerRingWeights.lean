import CompilerPush
import PortRows
import NightstreamFPrime.Spec.RingRelation.QuotientProduct

open Aeneas Aeneas.Std Result ControlFlow CompressionTrace
open nightstream_fprime bounded_depth.expand neo_math.field
open NightstreamFPrime.Spec NightstreamFPrime.Spec.RingRelation
open scoped NightstreamFPrime.Spec.Compression.Production

namespace Nightstream.CompilerRingWeights

def word (x : U64) : F := x.val

theorem multiplied {x y z : U64}
    (h : Fq.Insts.CoreOpsArithMulAssignFq.mul_assign x y = .ok z) :
    z.val < fieldModulus ∧ word z = word x * word y := by
  have v := CompilerPush.product h
  refine ⟨v ▸ Nat.mod_lt _ (by decide), ?_⟩
  unfold word
  rw [← Nat.cast_mul]
  apply Fin.ext
  change z.val % fieldModulus = (x.val * y.val) % fieldModulus
  rw [v, Nat.mod_mod]

private theorem powersLoop (p x : U64) (xs : alloc.vec.Vec U64)
    (canonical : x.val < fieldModulus) (limit : xs.val.length ≤ 64)
    (current : word x = word p ^ xs.val.length)
    (bounded : ∀ a ∈ xs.val, a.val < fieldModulus)
    (prior : xs.val.map word = (List.range xs.val.length).map ((word p) ^ ·))
    {y : U64} {ys : alloc.vec.Vec U64} (h : ring_weights_loop p x xs = .ok (y, ys)) :
    y.val < fieldModulus ∧ (∀ a ∈ ys.val, a.val < fieldModulus) ∧ word y = word p ^ 64 ∧ ys.val.map word = (List.range 64).map ((word p) ^ ·) := by
  unfold ring_weights_loop loop at h
  obtain ⟨outcome, tick, tail⟩ := returned h
  change ring_weights_loop.body p x xs = .ok outcome at tick
  unfold ring_weights_loop.body at tick
  dsimp only at tick
  split at tick
  next small =>
    unfold package.v1_2.RING_DEGREE neo_params.nightstream_p64_k14.D at small
    change xs.val.length < 64 at small
    obtain ⟨next, appended, tick⟩ := returned tick
    obtain ⟨product, mul, tick⟩ := returned tick
    cases Result.ok.injEq.mp tick
    obtain ⟨bound, val⟩ := multiplied mul
    have written := pushValue appended
    have length : next.val.length = xs.val.length + 1 := by simp [written]
    apply powersLoop p product next bound (by omega) _ _ _ tail
    · rw [length, pow_succ, ← current, val]
    · intro a mem
      rw [written, List.mem_append, List.mem_singleton] at mem
      exact mem.elim (bounded a) (fun same => same ▸ canonical)
    · rw [length, List.range_succ, written, List.map_append, List.map_append, prior, List.map_singleton, current]
      rfl
  next large =>
    unfold package.v1_2.RING_DEGREE neo_params.nightstream_p64_k14.D at large
    change ¬ xs.val.length < 64 at large
    cases Result.ok.injEq.mp tick
    cases Result.ok.injEq.mp tail
    have full : xs.val.length = 64 := by omega
    exact ⟨canonical, bounded, full ▸ current, full ▸ prior⟩
termination_by 64 - xs.val.length
decreasing_by omega

theorem weights {node : Usize} (small : node.val < 128) {ps : alloc.vec.Vec U64} {m : U64}
    (h : ring_weights node = .ok (ps, m)) :
    let point := QuotientProduct.node ⟨node.val, small⟩
    (∀ a ∈ ps.val, a.val < fieldModulus) ∧ ps.val.map word = (List.range 64).map (point ^ ·) ∧ word m = QuotientProduct.modulusValue point := by
  unfold ring_weights at h
  simp only [lift, bind_ok] at h
  obtain ⟨p, point, h⟩ := returned h
  obtain ⟨one, unit, h⟩ := returned h
  obtain ⟨⟨y, ys⟩, loopRun, h⟩ := returned h
  obtain ⟨z, plus, h⟩ := returned h
  cases Result.ok.injEq.mp h
  have val : (node.cast .U64).val = node.val := by
    rw [UScalar.cast_val_eq, Nat.mod_eq_of_lt]
    change node.val < 18446744073709551616
    omega
  have below : ¬ (node.cast .U64) >= neo_math.field.Q := by
    unfold neo_math.field.Q neo_params.nightstream_p64_k14.Q
    change ¬ (node.cast .U64).val ≥ 18446744073709551557
    omega
  simp only [Fq.new, ite_eq_right below] at point
  cases Result.ok.injEq.mp point
  have uno : Fq.new 1#u64 = .ok 1#u64 := by unfold Fq.new neo_math.field.Q neo_params.nightstream_p64_k14.Q; rfl
  have unit' : one = 1#u64 := Result.ok.injEq.mp (unit.symm.trans uno)
  subst one
  have start : word (1#u64) = 1 := rfl
  obtain ⟨bound, bounds, last, powers⟩ := powersLoop _ _ _ (by decide) (by decide) (by change word (1#u64) = _ ^ 0; simpa using start) (by intro a h; cases h) (by rfl) loopRun
  have eqPoint : word (node.cast .U64) = QuotientProduct.node ⟨node.val, small⟩ := by
    apply Fin.ext
    change (node.cast .U64).val % fieldModulus = node.val
    rw [val, Nat.mod_eq_of_lt (lt_trans small (by decide))]
  have added := PortRows.added bound (show (1#u64).val < fieldModulus by decide) plus
  refine ⟨bounds, eqPoint ▸ powers, ?_⟩
  calc
    word m = word y + (1 : F) := added.2
    _ = word (node.cast .U64) ^ 64 + 1 := congrArg (fun z : F => z + 1) last
    _ = QuotientProduct.node ⟨node.val, small⟩ ^ (64 : Nat) + 1 := congrArg (fun z : F => z ^ (64 : Nat) + 1) eqPoint
    _ = _ := rfl

end Nightstream.CompilerRingWeights
