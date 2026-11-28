import CompilerOrdinaryRows
import CompilerRingWeights

open Aeneas Aeneas.Std Result ControlFlow CompressionTrace
open nightstream_fprime bounded_depth bounded_depth.expand
open NightstreamFPrime.Spec NightstreamFPrime.Spec.RingRelation

namespace Nightstream.CompilerRingRows

inductive Walk (step : Nat → Builder → Builder → Prop) (finish : Nat) : Nat → Builder → Builder → Prop where
  | done (b) : Walk step finish finish b b
  | next {i b mid out} : i < finish → step i b mid → Walk step finish (i + 1) mid out →
      Walk step finish i b out

def Node (cells start quotient : Usize) (lanes : Slice Linear) (cell : Usize)
    (node : Nat) (b out : Builder) : Prop :=
  ∃ (inside : node < 128) (powers : alloc.vec.Vec U64) (modulus : U64) (row : Row),
    let p := QuotientProduct.node ⟨node, inside⟩
    powers.val.map CompilerRingWeights.word = (List.range 64).map (p ^ ·) ∧
    CompilerRingWeights.word modulus = QuotientProduct.modulusValue p ∧
    ring_row cells start quotient lanes cell powers.deref modulus = .ok row ∧
    CompilerOrdinaryRows.RowPorts b [row] out

def Cell (cells start quotient : Usize) (lanes : Slice Linear) (i : Nat) (b out : Builder) : Prop :=
  ∃ cell : Usize, cell.val = i ∧ Walk (Node cells start quotient lanes cell) 128 0 b out

attribute [local simp] core.result.Result.Insts.CoreOpsTry.branch
  core.result.Result.Insts.CoreOpsTry_traitFromResidualResult.from_residual

private theorem nodes {n : Usize} (h : package.v1_2.RING_NODES = .ok n) : n = 128#usize := by
  unfold package.v1_2.RING_NODES package.v1_2.RING_DEGREE neo_params.nightstream_p64_k14.D at h
  have spec := UScalar.mul_spec (x := 2#usize) (y := 64#usize) (by scalar_tac)
  rw [h, WP.spec_ok] at spec
  exact UScalar.eq_of_val_eq spec

private theorem nextVal (i n : Usize) (inside : i.val < n.val) :
    (i.wrapping_add 1#usize).val = i.val + 1 := by
  rw [Usize.wrapping_add_val_eq, Nat.mod_eq_of_lt]
  · rfl
  · have := n.hSize
    change i.val + 1 < _
    omega

private theorem nodeLoop {b out : Builder} (cells start quotient : Usize) (lanes : Slice Linear)
    (cell node : Usize) (bound : node.val ≤ 128)
    (h : Builder.push_ring_cell_loop b cells start quotient lanes cell node = .ok (.Ok (),out)) :
    Walk (Node cells start quotient lanes cell) 128 node.val b out := by
  unfold Builder.push_ring_cell_loop loop at h
  obtain ⟨outcome, tick, tail⟩ := returned h
  change Builder.push_ring_cell_loop.body cells start quotient lanes cell b node = .ok outcome at tick
  unfold Builder.push_ring_cell_loop.body at tick
  obtain ⟨n, count, tick⟩ := returned tick
  rw [nodes count] at tick
  split at tick
  next inside =>
    change node.val < 128 at inside
    obtain ⟨⟨powers, modulus⟩, weights, tick⟩ := returned tick
    obtain ⟨r, coefficientRow, tick⟩ := returned tick
    obtain ⟨⟨s, mid⟩, write, tick⟩ := returned tick
    cases s with
    | Err e => simp at tick; subst outcome; cases Result.ok.injEq.mp tail
    | Ok u =>
      cases u
      simp [lift] at tick
      subst outcome
      have next := nextVal node 128#usize inside
      obtain ⟨pow, mod⟩ := CompilerRingWeights.weights inside weights
      obtain ⟨a, bb, c, ha, hb, hc, close, _, _, cols, coeffs, offsets⟩ := CompilerRow.row write
      refine .next inside ⟨inside, powers, modulus, r, pow, mod, coefficientRow,
        .cons a bb c mid ha hb hc close cols coeffs offsets (.nil _)⟩ ?_
      rw [← next]
      exact nodeLoop cells start quotient lanes cell _ (by omega) tail
  next endOfCell =>
    cases Result.ok.injEq.mp tick
    cases Result.ok.injEq.mp tail
    change ¬ node.val < 128 at endOfCell
    rw [show node.val = 128 by omega]
    exact .done _
termination_by 128 - node.val
decreasing_by omega

private theorem cellLoop {b out : Builder} (cells start quotient : Usize) (lanes : Slice Linear)
    (cell : Usize) (bound : cell.val ≤ cells.val)
    (h : Builder.push_ring_loop b cells start quotient lanes cell = .ok (.Ok (),out)) :
    Walk (Cell cells start quotient lanes) cells.val cell.val b out := by
  unfold Builder.push_ring_loop loop at h
  obtain ⟨outcome, tick, tail⟩ := returned h
  change Builder.push_ring_loop.body cells start quotient lanes b cell = .ok outcome at tick
  unfold Builder.push_ring_loop.body at tick
  split at tick
  next inside =>
    obtain ⟨⟨s, mid⟩, write, tick⟩ := returned tick
    cases s with
    | Err e => simp at tick; subst outcome; cases Result.ok.injEq.mp tail
    | Ok u =>
      cases u
      simp [lift] at tick
      subst outcome
      have room : cell.val < cells.val := inside
      have next := nextVal cell cells room
      refine .next inside ⟨cell,rfl,nodeLoop _ _ _ _ _ 0#usize (by decide) write⟩ ?_
      rw [← next]
      exact cellLoop cells start quotient lanes _ (by change cell.val < cells.val at inside; omega) tail
  next endOfRing =>
    cases Result.ok.injEq.mp tick
    cases Result.ok.injEq.mp tail
    have endVal : cell.val = cells.val := Nat.le_antisymm bound (Nat.le_of_not_gt endOfRing)
    rw [endVal]
    exact .done _
termination_by cells.val - cell.val
decreasing_by
  omega

theorem traversal {b out : Builder} {cells start quotient : Usize} {lanes : Slice Linear}
    (h : Builder.push_ring b cells start quotient lanes = .ok (.Ok (),out)) :
    Walk (Cell cells start quotient lanes) cells.val 0 b out := by
  unfold Builder.push_ring at h
  simp only [lift, bind_ok] at h
  split at h
  · obtain ⟨_, _, h⟩ := returned h; cases Result.ok.injEq.mp h
  exact cellLoop cells start quotient lanes 0#usize (Nat.zero_le _) h

end Nightstream.CompilerRingRows
