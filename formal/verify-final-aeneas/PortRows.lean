import SortPort
import PermutationReplay
import SourceResult
import NightstreamFPrime.Spec.Compression.Production

open Aeneas Aeneas.Std Result ControlFlow
open NightstreamFPrime.Spec
open CompressionTrace
open nightstream_fprime.bounded_depth.expand

open scoped NightstreamFPrime.Spec.Compression.Production

noncomputable section
namespace Nightstream.PortRows

private abbrev C := alloc.vec.Vec U32
private abbrev V := alloc.vec.Vec U64
private abbrev Entry := Usize × U64

def output (w : ℕ → F) (c : C) (v : V) : F :=
  ((c.val.zip v.val).map fun p => w p.1.val * (p.2.val : F)).sum

def input (w : ℕ → F) (xs : List Entry) : F :=
  (xs.map fun p => w p.1.val * (p.2.val : F)).sum

private def Extends (cs : C) (vs : V) (cs' : C) (vs' : V) : Prop :=
  cs.val.IsPrefix cs'.val ∧ vs.val.IsPrefix vs'.val

private def carry (w : ℕ → F) (p : Slice Entry) (i : Usize) (v : U64) : F :=
  ((p.val[i.val]?.map fun e => w e.1.val).getD 0) * (v.val : F)

private def Emit (column : Usize) (v : U64) (cs : C) (vs : V) : Result (C × V) :=
  if v != 0#u64 then do
    let cs' ← cs.push (column.cast .U32)
    let vs' ← vs.push v
    ok (cs',vs')
  else ok (cs,vs)

private theorem emitted {column : Usize} {v : U64} {cs cs' : C} {vs vs' : V}
    (small : column.val < 2^32) (size : cs.val.length = vs.val.length)
    (made : Emit column v cs vs = .ok (cs',vs')) :
    Extends cs vs cs' vs' ∧ cs'.val.length = vs'.val.length ∧
      ∀ w, output w cs' vs' = output w cs vs + w column.val * (v.val : F) := by
  unfold Emit at made
  split at made
  · obtain ⟨_, pushed, made⟩ := returned made
    obtain ⟨_, written, made⟩ := returned made
    cases Result.ok.injEq.mp made
    have narrow : (column.cast .U32).val = column.val := by
      rw [UScalar.cast_val_eq]
      exact Nat.mod_eq_of_lt small
    simp [Extends, pushValue pushed, pushValue written, size, List.zip_append, output, narrow]
  · rename_i zero
    cases Result.ok.injEq.mp made
    have z : v.val = 0 := by simpa using zero
    simp [Extends, z, size]

private theorem added {x y z : U64} (cx : x.val < fieldModulus) (cy : y.val < fieldModulus)
    (run : nightstream_fprime.neo_math.field.Fq.Insts.CoreOpsArithAddAssignFq.add_assign x y = .ok z) :
    z.val < fieldModulus ∧ (z.val : F) = (x.val : F) + (y.val : F) := by
  have same : nightstream.neo_math.field.Fq.Insts.CoreOpsArithAddFqFq.add x y = .ok z := by
    simpa only [nightstream_fprime.neo_math.field.Fq.Insts.CoreOpsArithAddAssignFq.add_assign,
      nightstream_fprime.neo_math.field.Fq.Insts.CoreOpsArithAddFqFq.add,
      nightstream.neo_math.field.Fq.Insts.CoreOpsArithAddFqFq.add,
      nightstream_fprime.neo_math.field.Q, nightstream.neo_math.field.Q,
      nightstream_fprime.neo_params.nightstream_p64_k14.Q, nightstream.neo_params.nightstream_p64_k14.Q] using run
  have val := PoseidonReplay.add_value _ _ _ cx cy same
  refine ⟨val ▸ Nat.mod_lt _ (by decide), ?_⟩
  rw [← Nat.cast_add]
  apply Fin.ext
  change z.val % fieldModulus = (x.val+y.val) % fieldModulus
  rw [val, Nat.mod_mod]

private theorem indexed {p : Slice Entry} {i : Usize} {e : Entry} (room : i.val < p.val.length)
    (read : p.index_usize i = .ok e) : p.val[i.val]? = some e := by
  have spec := Slice.index_usize_spec p i room
  rw [read, WP.spec_ok] at spec
  rw [List.getElem?_eq_getElem room, spec]

private def Fits (p : Slice Entry) : Prop :=
  ∀ e ∈ p.val, e.1.val < 2^32 ∧ e.2.val < fieldModulus

private theorem body {cs : C} {vs : V} {p : Slice Entry} {i : Usize} {acc : U64} {result}
    (size : cs.val.length = vs.val.length) (valid : Fits p) (ca : acc.val < fieldModulus)
    (room : i.val < p.val.length)
    (run : append_port_loop.body 0#u64 p cs vs i acc = .ok result) :
    ∃ column value cs' vs' acc',
      p.val[i.val]? = some (column,value) ∧
      result = .cont (cs',vs', i.wrapping_add 1#usize,acc') ∧
      Extends cs vs cs' vs' ∧ cs'.val.length = vs'.val.length ∧ acc'.val < fieldModulus ∧
      ∀ w, output w cs' vs' + carry w p (i.wrapping_add 1#usize) acc' =
        output w cs vs + carry w p i acc + w column.val * (value.val : F) := by
  unfold append_port_loop.body at run
  rw [ite_eq_left (show i < p.len from room)] at run
  obtain ⟨⟨column,value⟩, read, run⟩ := returned run
  obtain ⟨total, sum, run⟩ := returned run
  have he := indexed room read
  obtain ⟨fits, cv⟩ := valid _ (List.mem_of_getElem? he)
  obtain ⟨ct, ht⟩ := added ca cv sum
  let j := i.wrapping_add 1#usize
  refine ⟨column, value, ?_⟩
  simp only [nightstream_fprime.neo_math.field.Fq.canonical_word, lift, bind_ok] at run
  have flushed {outcome} (ok :
      (do
        let (afterC,afterV) ← Emit column total cs vs
        Result.ok (ControlFlow.cont (afterC,afterV,j,0#u64))) = .ok outcome) :
      ∃ cs' vs' acc', p.val[i.val]? = some (column,value) ∧
        outcome = (ControlFlow.cont (cs',vs',j,acc') : ControlFlow (C × V × Usize × U64) (C × V)) ∧
        Extends cs vs cs' vs' ∧ cs'.val.length = vs'.val.length ∧ acc'.val < fieldModulus ∧
        ∀ w, output w cs' vs' + carry w p j acc' =
          output w cs vs + carry w p i acc + w column.val * (value.val : F) := by
    obtain ⟨⟨cs',vs'⟩, written, ok⟩ := returned ok
    cases Result.ok.injEq.mp ok
    obtain ⟨kept, sizes, values⟩ := emitted fits size written
    refine ⟨cs',vs',0#u64,he,rfl,kept,sizes,by decide,?_⟩
    intro w
    simp only [values, carry, he, Option.map_some, Option.getD_some,
      show (0#u64).val = 0 from rfl, Nat.cast_zero, mul_zero, add_zero, ht, mul_add, add_assoc]
  split at run
  · exact flushed run
  · obtain ⟨⟨next,v⟩, readNext, run⟩ := returned run
    change (if (next != column) = true then do
        let (a,b) ← Emit column total cs vs
        Result.ok (ControlFlow.cont (a,b,j,0#u64))
      else .ok (ControlFlow.cont (cs,vs,j,total))) = .ok result at run
    by_cases different : (next != column) = true
    · rw [ite_eq_left different] at run
      exact flushed run
    · rw [ite_eq_right different] at run
      cases Result.ok.injEq.mp run
      have equal : next.val = column.val := by simpa using different
      have hj : j.val = i.val + 1 := sliceNextIndex _ _ room
      have nextRoom : j.val < p.val.length := by
        have b : i.val + 1 ≠ p.val.length := by
          intro stop
          apply ‹¬ i.wrapping_add 1#usize = p.len›
          exact UScalar.eq_of_val_eq (hj.trans stop)
        omega
      have hn := indexed nextRoom readNext
      refine ⟨cs,vs,total,he,rfl,by simp [Extends],size,ct,?_⟩
      intro w
      change output w cs vs + carry w p j total = _
      simp only [carry, he, hn, Option.map_some, Option.getD_some, equal, ht, mul_add, add_assoc]

private theorem loopValue {cs outC : C} {vs outV : V} {p : Slice Entry} (i : Usize) (acc : U64)
    (size : cs.val.length = vs.val.length) (valid : Fits p) (ca : acc.val < fieldModulus)
    (run : append_port_loop 0#u64 p cs vs i acc = .ok (outC,outV)) :
    Extends cs vs outC outV ∧ outC.val.length = outV.val.length ∧ ∀ w,
      output w outC outV = output w cs vs + carry w p i acc + input w (p.val.drop i.val) := by
  unfold append_port_loop loop at run
  obtain ⟨result, tick, tail⟩ := returned run
  by_cases room : i.val < p.val.length
  · obtain ⟨col,v,cs',vs',acc',head,step,kept,sizes,canon,transition⟩ := body size valid ca room tick
    subst result
    obtain ⟨remaining, endSize, later⟩ := loopValue (i.wrapping_add 1#usize) acc' sizes valid canon tail
    refine ⟨⟨kept.1.trans remaining.1, kept.2.trans remaining.2⟩, endSize, fun w => ?_⟩
    have current : p.val[i.val] = (col,v) := by simpa [List.getElem?_eq_getElem room] using head
    rw [later, transition, sliceNextIndex _ _ room, List.drop_eq_getElem_cons room, current]
    simp [input, add_assoc]
  · change append_port_loop.body 0#u64 p cs vs i acc = .ok result at tick
    unfold append_port_loop.body at tick
    rw [ite_eq_right (show ¬ i < p.len from room)] at tick
    cases Result.ok.injEq.mp tick
    cases Result.ok.injEq.mp tail
    simp [Extends, size, carry, input, List.getElem?_eq_none (Nat.le_of_not_lt room), List.drop_eq_nil_of_le (Nat.le_of_not_lt room)]
termination_by p.val.length - i.val
decreasing_by rw [sliceNextIndex _ _ room]; omega

theorem appendPort {cs outC : C} {vs outV : V} {p : Slice Entry}
    (size : cs.val.length = vs.val.length)
    (valid : ∀ e ∈ p.val, e.1.val < 2^32 ∧ e.2.val < fieldModulus)
    (run : append_port p cs vs = .ok (outC,outV)) :
    Extends cs vs outC outV ∧ outC.val.length = outV.val.length ∧ ∀ w : ℕ → F,
      output w outC outV = output w cs vs + input w p.val := by
  have zero : nightstream_fprime.neo_math.field.Fq.new 0#u64 = .ok 0#u64 := by
    unfold nightstream_fprime.neo_math.field.Fq.new nightstream_fprime.neo_math.field.Q
      nightstream_fprime.neo_params.nightstream_p64_k14.Q
    rfl
  simp only [append_port, zero, bind_ok] at run
  simpa [carry] using loopValue 0#usize 0#u64 size valid (by decide) run

theorem input_perm {xs ys : List Entry} (h : xs.Perm ys) (w : ℕ → F) :
    input w xs = input w ys :=
  (h.map _).sum_eq

private theorem finish {b result : Builder} (size : b.rows.columns.val.length = b.rows.coefficients.val.length)
    (valid : ∀ e ∈ b.port.val, e.1.val < 2^32 ∧ e.2.val < fieldModulus)
    (run : Builder.end_port b = .ok result) :
    Extends b.rows.columns b.rows.coefficients result.rows.columns result.rows.coefficients ∧
    result = { b with
      port := result.port
      rows := { b.rows with
        offsets := result.rows.offsets
        columns := result.rows.columns
        coefficients := result.rows.coefficients } } ∧
    result.port.val = [] ∧ result.rows.offsets.val = b.rows.offsets.val ++ [result.rows.columns.len] ∧
    result.rows.columns.val.length = result.rows.coefficients.val.length ∧ ∀ w : ℕ → F,
      output w result.rows.columns result.rows.coefficients =
        output w b.rows.columns b.rows.coefficients + input w b.port.val := by
  simp only [Builder.end_port, alloc.vec.Vec.deref_mut, alloc.vec.Vec.deref, lift, bind_ok] at run
  obtain ⟨sorted, permuted, run⟩ := returned run
  obtain ⟨⟨afterC,afterV⟩, written, run⟩ := returned run
  obtain ⟨zero, _, run⟩ := returned run
  obtain ⟨empty, reset, run⟩ := returned run
  obtain ⟨nextOffsets, stored, run⟩ := returned run
  cases Result.ok.injEq.mp run
  have perm := PortSort.permutation permuted
  simp only [alloc.vec.Vec.val, Slice.val_from] at written
  have canon : Fits sorted := fun e h => valid e (perm.mem_iff.mp h)
  obtain ⟨kept, sameSize, values⟩ := appendPort size canon written
  have resized := alloc.vec.Vec.resize_spec (BuiltinClone Entry) ⟨sorted⟩ 0#usize (0#usize,zero) rfl
  rw [reset, WP.spec_ok] at resized
  refine ⟨kept, rfl, ?_, pushValue stored, sameSize, fun w => ?_⟩
  · simpa [List.resize] using resized
  · rw [values, input_perm perm]; rfl

theorem finishPort {b result : Builder} (size : b.rows.columns.val.length = b.rows.coefficients.val.length)
    (valid : ∀ e ∈ b.port.val, e.1.val < 2^32 ∧ e.2.val < fieldModulus)
    (run : Builder.end_port b = .ok result) :
    result = { b with
      port := result.port
      rows := { b.rows with
        offsets := result.rows.offsets
        columns := result.rows.columns
        coefficients := result.rows.coefficients } } ∧
    result.port.val = [] ∧ result.rows.offsets.val = b.rows.offsets.val ++ [result.rows.columns.len] ∧
    result.rows.columns.val.length = result.rows.coefficients.val.length ∧ ∀ w : ℕ → F,
      output w result.rows.columns result.rows.coefficients =
        output w b.rows.columns b.rows.coefficients + input w b.port.val :=
  (finish size valid run).2

def suffix (w : ℕ → F) (c : List U32) (v : List U64) : F :=
  ((c.zip v).map fun p => w p.1.val * (p.2.val : F)).sum

theorem finishPortStorage {b result : Builder}
    (size : b.rows.columns.val.length = b.rows.coefficients.val.length)
    (valid : ∀ e ∈ b.port.val, e.1.val < 2^32 ∧ e.2.val < fieldModulus)
    (run : Builder.end_port b = .ok result) :
    ∃ columns coefficients,
      result.rows.columns.val = b.rows.columns.val ++ columns ∧
      result.rows.coefficients.val = b.rows.coefficients.val ++ coefficients ∧
      columns.length = coefficients.length ∧ ∀ w, suffix w columns coefficients = input w b.port.val := by
  obtain ⟨⟨⟨columns,hc⟩,⟨coefficients,hv⟩⟩, _, _, _, lens, values⟩ := finish size valid run
  refine ⟨columns,coefficients,hc.symm,hv.symm,?_,?_⟩
  · simpa [← hc, ← hv, size] using lens
  · intro w
    have whole := values w
    simp only [output, ← hc, ← hv, List.zip_append size, List.map_append, List.sum_append] at whole
    exact add_left_cancel whole

open Lean Elab Command in
run_cmd do
  let allowed := [``propext, ``Classical.choice, ``Quot.sound]
  for thm in [``appendPort, ``PortSort.permutation, ``finishPort, ``finishPortStorage] do
    let dataTypes := if thm == ``finishPort || thm == ``finishPortStorage then
        [``nightstream_fprime.std.collections.hash.map.HashMap, ``nightstream_fprime.std.hash.random.RandomState]
      else []
    let deps ← liftCoreM <| collectAxioms thm
    let extra := deps.toList.filter fun dep => !allowed.contains dep && !dataTypes.contains dep
    unless extra.isEmpty do throwError m!"Unexpected assumptions in {thm}: {extra}"

end Nightstream.PortRows
