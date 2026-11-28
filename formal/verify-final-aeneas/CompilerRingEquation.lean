import CompilerRingForms

open Aeneas Aeneas.Std Result ControlFlow CompressionTrace
open nightstream_fprime bounded_depth bounded_depth.expand
open NightstreamFPrime.Spec
open scoped NightstreamFPrime.Spec.Compression.Production

namespace Nightstream.CompilerRingEquation
open CompilerRingForms (value)
open CompilerRingWeights (word)

structure Fits (cells start quotient : Usize) : Prop where
  lanes : 64 + 128 * cells.val ≤ UScalar.size .Usize
  outputs : start.val + 64 * cells.val ≤ UScalar.size .Usize
  quotients : quotient.val + 64 * cells.val ≤ UScalar.size .Usize

private theorem readAt {α : Type} {s : Slice α} {i : Usize} {x : α}
    (h : s.index_usize i = .ok x) : s.val[i.val]? = some x := by
  unfold Slice.index_usize at h
  cases eq : s.val[i.val]? <;> simp_all

def laneValue (w : Nat → F) (lanes : Slice Linear) (i : Nat) : F :=
  (lanes.val[i]?.map (value w)).getD 0

structure Terms where
  a : Nat → F
  b : Nat → F
  c : Nat → F

def contributions (w : Nat → F) (power : Nat → F) (modulus : F) (n start quotient cell : Nat)
    (lane : Nat → F) : Terms where
  a j := power j * lane j
  b j := power j * lane (64 + j * n + cell)
  c j := power j * (w (start + j * n + cell) - lane (64 + 64 * n + j * n + cell)
           + modulus * w (quotient + cell * 64 + j))

structure Sums (t : Terms) (j : Nat) (w : Nat → F) (a b c : Linear) : Prop where
  a_eq : value w a = ∑ k ∈ Finset.range j, t.a k
  b_eq : value w b = ∑ k ∈ Finset.range j, t.b k
  c_eq : value w c = ∑ k ∈ Finset.range j, t.c k
  a_bound : a.constant.val < fieldModulus
  b_bound : b.constant.val < fieldModulus
  c_bound : c.constant.val < fieldModulus

private theorem add {a b : Usize} (h : a.val + b.val < UScalar.size .Usize) :
    (a.wrapping_add b).val = a.val + b.val := by rw [Usize.wrapping_add_val_eq, Nat.mod_eq_of_lt h]

private theorem mul {a b : Usize} (h : a.val * b.val < UScalar.size .Usize) :
    (a.wrapping_mul b).val = a.val * b.val := by rw [Usize.wrapping_mul_val_eq, Nat.mod_eq_of_lt h]

private theorem degree : package.v1_2.RING_DEGREE = 64#usize := by
  unfold package.v1_2.RING_DEGREE neo_params.nightstream_p64_k14.D
  rfl

private theorem scan (cells start quotient cell : Usize) (inside : cell.val < cells.val)
    (fit : Fits cells start quotient) (lanes : Slice Linear) (powers : Slice U64) (m : U64)
    (power : Nat → F) (ps : powers.val.map word = (List.range 64).map power)
    (canonical : ∀ k ∈ powers.val, k.val < fieldModulus) (w : Nat → F)
    (a b c : Linear) (j : Usize) (small : j.val ≤ 64) {outA outB outC : Linear}
    (prior : Sums (contributions w power (word m) cells.val start.val quotient.val cell.val (laneValue w lanes))
      j.val w a b c)
    (h : ring_row_loop cells start quotient lanes cell powers m a b c j = .ok (outA,outB,outC)) :
    Sums (contributions w power (word m) cells.val start.val quotient.val cell.val (laneValue w lanes))
      64 w outA outB outC := by
  unfold ring_row_loop loop at h
  obtain ⟨outcome, tick, tail⟩ := returned h
  change ring_row_loop.body cells start quotient lanes cell powers m a b c j = .ok outcome at tick
  unfold ring_row_loop.body at tick
  rw [degree] at tick
  split at tick
  next below =>
    change j.val < 64 at below
    simp only [lift, bind_ok] at tick
    obtain ⟨p, hp, tick⟩ := returned tick
    obtain ⟨left, hl, tick⟩ := returned tick
    obtain ⟨nextA, ha, tick⟩ := returned tick
    obtain ⟨right, hr, tick⟩ := returned tick
    obtain ⟨nextB, hb, tick⟩ := returned tick
    obtain ⟨prev, hprev, tick⟩ := returned tick
    obtain ⟨neg, hn, tick⟩ := returned tick
    obtain ⟨partC, hc, tick⟩ := returned tick
    obtain ⟨outTerm, hout, tick⟩ := returned tick
    obtain ⟨modPower, hm, tick⟩ := returned tick
    obtain ⟨quotTerm, hquot, tick⟩ := returned tick
    cases Result.ok.injEq.mp tick
    have np := readAt hp
    have hpBound := canonical p (List.mem_of_getElem? np)
    have pval : word p = power j.val := by
      have atJ := congrArg (fun arr : List F => arr[j.val]?) ps
      simpa [List.getElem?_map, np, List.getElem?_range, below] using atJ
    have size := fit.lanes
    have prodBound := Nat.mul_le_mul_right cells.val (show j.val + 1 ≤ 64 by omega)
    rw [Nat.add_mul, one_mul] at prodBound
    have blockBound := Nat.mul_le_mul_right 64 (show cell.val + 1 ≤ cells.val by omega)
    rw [Nat.add_mul, one_mul, Nat.mul_comm cells.val 64] at blockBound
    have d64 : (64#usize).val = 64 := rfl
    have off : ((j.wrapping_mul cells).wrapping_add cell).val = j.val * cells.val + cell.val := by
      rw [add, mul] <;> first | rw [mul] <;> omega | omega
    have ar := readAt hr
    have ap := readAt hprev
    have valueIdx : (Usize.wrapping_add 64#usize ((j.wrapping_mul cells).wrapping_add cell)).val =
        64 + j.val * cells.val + cell.val := by rw [add, d64, off] <;> omega
    have folded : (Usize.wrapping_mul 64#usize cells).val = 64 * cells.val := mul (by rw [d64]; omega)
    have priorBase : (Usize.wrapping_add 64#usize (Usize.wrapping_mul 64#usize cells)).val =
        64 + 64 * cells.val := by rw [add, d64, folded]; omega
    have priorIdx : ((Usize.wrapping_add 64#usize (Usize.wrapping_mul 64#usize cells)).wrapping_add
        ((j.wrapping_mul cells).wrapping_add cell)).val = 64 + 64 * cells.val + j.val * cells.val + cell.val := by
      rw [add, priorBase, off] <;> omega
    rw [valueIdx] at ar
    rw [priorIdx] at ap
    have lv : laneValue w lanes j.val = value w left := by simp [laneValue, readAt hl]
    have rv : laneValue w lanes (64 + j.val * cells.val + cell.val) = value w right := by simp [laneValue, ar]
    have pv : laneValue w lanes (64 + 64 * cells.val + j.val * cells.val + cell.val) = value w prev := by
      simp [laneValue, ap]
    have outBound := fit.outputs
    have quotBound := fit.quotients
    have oi : (start.wrapping_add ((j.wrapping_mul cells).wrapping_add cell)).val =
        start.val + j.val * cells.val + cell.val := by rw [add, off] <;> omega
    have cf : (cell.wrapping_mul 64#usize).val = cell.val * 64 := mul (by rw [d64]; omega)
    have qb : (quotient.wrapping_add (cell.wrapping_mul 64#usize)).val = quotient.val + cell.val * 64 := by
      rw [add, cf]; omega
    have qi : ((quotient.wrapping_add (cell.wrapping_mul 64#usize)).wrapping_add j).val =
        quotient.val + cell.val * 64 + j.val := by rw [add, qb]; omega
    obtain ⟨boundA, valA⟩ := CompilerRingForms.addScaled prior.a_bound ha
    obtain ⟨boundB, valB⟩ := CompilerRingForms.addScaled prior.b_bound hb
    obtain ⟨boundC, valC⟩ := CompilerRingForms.addScaled prior.c_bound hc
    have negVal := CompilerRingForms.negative hpBound hn
    have modVal := (CompilerRingForms.product hm).2
    have output := CompilerRingForms.pushTerm hout w
    have quotientTerm := CompilerRingForms.pushTerm (r := {partC with terms := outTerm}) hquot w
    have nj : (j.wrapping_add 1#usize).val = j.val + 1 := add (by
      change j.val + 1 < UScalar.size .Usize
      have bound : 64 < UScalar.size .Usize := (64#usize).hSize
      omega)
    refine scan cells start quotient cell inside fit lanes powers m power ps canonical w _ _ _ _ (by omega) ?_ tail
    rw [nj]
    refine ⟨?_, ?_, ?_, boundA, boundB, boundC⟩
    · rw [Finset.sum_range_succ, valA, prior.a_eq]
      simp only [contributions, lv, pval]
    · rw [Finset.sum_range_succ, valB, prior.b_eq]
      simp only [contributions, rv, pval]
    · rw [Finset.sum_range_succ]
      rw [quotientTerm, output, valC, prior.c_eq]
      simp only [contributions, pv, pval, negVal, modVal, oi, qi]
      ring
  next finished =>
    cases Result.ok.injEq.mp tick
    cases Result.ok.injEq.mp tail
    change ¬ j.val < 64 at finished
    exact (show j.val = 64 by omega) ▸ prior
termination_by 64 - j.val
decreasing_by omega

theorem equation {cells start quotient cell : Usize} (inside : cell.val < cells.val)
    (fit : Fits cells start quotient) {lanes : Slice Linear} {powers : Slice U64} {m : U64} {r : Row}
    (power : Nat → F) (ps : powers.val.map word = (List.range 64).map power)
    (canonical : ∀ k ∈ powers.val, k.val < fieldModulus)
    (run : ring_row cells start quotient lanes cell powers m = .ok r) (w : Nat → F) :
    Sums (contributions w power (word m) cells.val start.val quotient.val cell.val (laneValue w lanes))
      64 w r.a r.b r.c := by
  unfold ring_row ring_row.closure.Insts.CoreOpsFunctionFnTupleLinear.call at run
  have zero : neo_math.field.Fq.new 0#u64 = .ok 0#u64 := by
    unfold neo_math.field.Fq.new neo_math.field.Q neo_params.nightstream_p64_k14.Q
    rfl
  simp only [zero, bind_ok] at run
  obtain ⟨⟨a,b,c⟩, walk, run⟩ := returned run
  cases Result.ok.injEq.mp run
  exact scan cells start quotient cell inside fit lanes powers m power ps canonical w _ _ _ 0#usize
    (by decide) (by constructor <;> first | decide | simp [value, word, PortRows.input, alloc.vec.Vec.new]) walk

end Nightstream.CompilerRingEquation
