import CompilerOrdinaryRows
import CompilerRingEquation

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
  ∃ (inside : node < 128) (row : Row),
    let p := QuotientProduct.node ⟨node, inside⟩
    (∀ w, CompilerRingEquation.Sums
      (CompilerRingEquation.contributions w (p ^ ·) (QuotientProduct.modulusValue p)
        cells.val start.val quotient.val cell.val (CompilerRingEquation.laneValue w lanes))
      64 w row.a row.b row.c) ∧ CompilerOrdinaryRows.RowPorts b [row] out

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
    (fit : CompilerRingEquation.Fits cells start quotient) (cell node : Usize) (cellIn : cell.val < cells.val)
    (bound : node.val ≤ 128)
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
      obtain ⟨canonical, pow, mod⟩ := CompilerRingWeights.weights inside weights
      obtain ⟨a, bb, c, ha, hb, hc, close, _, _, cols, coeffs, offsets⟩ := CompilerRow.row write
      refine .next inside ⟨inside, r, fun w => ?_,
        .cons a bb c mid ha hb hc close cols coeffs offsets (.nil _)⟩ ?_
      · rw [← mod]
        apply CompilerRingEquation.equation cellIn fit _ _ _ coefficientRow w
        · simpa [alloc.vec.Vec.deref, Slice.from_val] using pow
        · simpa [alloc.vec.Vec.deref, Slice.from_val] using canonical
      · rw [← next]
        exact nodeLoop cells start quotient lanes fit cell _ cellIn (by omega) tail
  next endOfCell =>
    cases Result.ok.injEq.mp tick
    cases Result.ok.injEq.mp tail
    change ¬ node.val < 128 at endOfCell
    rw [show node.val = 128 by omega]
    exact .done _
termination_by 128 - node.val
decreasing_by omega

private theorem cellLoop {b out : Builder} (cells start quotient : Usize) (lanes : Slice Linear)
    (fit : CompilerRingEquation.Fits cells start quotient) (cell : Usize) (bound : cell.val ≤ cells.val)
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
      refine .next inside ⟨cell,rfl,nodeLoop _ _ _ _ fit _ 0#usize room (by decide) write⟩ ?_
      rw [← next]
      exact cellLoop cells start quotient lanes fit _ (by change cell.val < cells.val at inside; omega) tail
  next endOfRing =>
    cases Result.ok.injEq.mp tick
    cases Result.ok.injEq.mp tail
    have endVal : cell.val = cells.val := Nat.le_antisymm bound (Nat.le_of_not_gt endOfRing)
    rw [endVal]
    exact .done _
termination_by cells.val - cell.val
decreasing_by
  omega

private theorem mulVal {x y z : Usize} (h : Usize.checked_mul x y = some z) : z.val = x.val * y.val := by
  have v := Usize.checked_mul_bv_spec x y
  rw [h] at v
  exact v.2.1

private theorem addVal {x y z : Usize} (h : Usize.checked_add x y = some z) : z.val = x.val + y.val := by
  have v := Usize.checked_add_bv_spec x y
  rw [h] at v
  exact v.2.1

private theorem dimensions {cells start quotient lanes : Usize}
    (h : ring_dimensions cells start quotient lanes = .ok true) : CompilerRingEquation.Fits cells start quotient := by
  unfold ring_dimensions at h
  simp only [lift, bind_ok] at h
  cases hw : Usize.checked_mul package.v1_2.RING_DEGREE cells with
  | none => simp [hw] at h
  | some words =>
    simp only [hw] at h
    cases hp : Usize.checked_mul words 2#usize with
    | none => simp [hp] at h
    | some pair =>
      simp only [hp] at h
      cases hc : Usize.checked_add pair package.v1_2.RING_DEGREE with
      | none => simp [hc] at h
      | some count =>
        simp only [hc] at h
        cases ho : Usize.checked_add start words with
        | none => simp [ho, core.option.Option.is_some] at h
        | some lastOutput =>
          cases hq : Usize.checked_add quotient words with
          | none => simp [ho, hq, core.option.Option.is_some] at h
          | some lastQuotient =>
            have deg : package.v1_2.RING_DEGREE.val = 64 := by unfold package.v1_2.RING_DEGREE neo_params.nightstream_p64_k14.D; rfl
            have w := mulVal hw
            have p := mulVal hp
            have c := addVal hc
            have o := addVal ho
            have q := addVal hq
            rw [deg] at w c
            change pair.val = words.val * 2 at p
            have := count.hSize
            have := lastOutput.hSize
            have := lastQuotient.hSize
            constructor <;> omega

theorem traversal {b out : Builder} {cells start quotient : Usize} {lanes : Slice Linear}
    (h : Builder.push_ring b cells start quotient lanes = .ok (.Ok (),out)) :
    Walk (Cell cells start quotient lanes) cells.val 0 b out := by
  unfold Builder.push_ring at h
  obtain ⟨valid, shape, h⟩ := returned h
  cases valid with
  | false => obtain ⟨_, _, h⟩ := returned h; cases Result.ok.injEq.mp h
  | true => exact cellLoop cells start quotient lanes (dimensions shape) 0#usize (Nat.zero_le _) h

open Lean Elab Command in
run_cmd do
  let core := [``propext, ``Classical.choice, ``Quot.sound]
  for thm in [``CompilerRingEquation.equation, ``CompilerRingWeights.weights] do
    let deps ← liftCoreM <| collectAxioms thm
    let extra := deps.toList.filter fun d => !core.contains d
    unless extra.isEmpty do throwError "{thm} has unexpected dependencies {extra}"

end Nightstream.CompilerRingRows
