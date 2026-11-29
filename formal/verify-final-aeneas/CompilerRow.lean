import CompilerPush
import CanonicalPort
import SourceResult
import SortPort

open compiler_delivery
open Nightstream.CompilerPush
open Aeneas Aeneas.Std Result ControlFlow CompressionTrace
open nightstream_fprime bounded_depth bounded_depth.expand

namespace Nightstream.CompilerRow

private abbrev Entry := Usize × neo_math.field.Fq

inductive Pushes : Builder → List Entry → Builder → Prop where
  | nil (b) : Pushes b [] b
  | cons {b next last column coefficient terms}
      (push : Builder.push b column coefficient = .ok (.Ok (), next))
      (rest : Pushes next terms last) : Pushes b ((column, coefficient) :: terms) last

def LinearPort (b : Builder) (linear : Linear) (out : Builder) : Prop :=
  ∃ before, Pushes b ((0#usize, linear.constant) :: linear.terms.val) before ∧
    Builder.end_port before = .ok out

attribute [local simp] core.result.Result.Insts.CoreOpsTry.branch
  core.result.Result.Insts.CoreOpsTry_traitFromResidualResult.from_residual

private theorem loopTerms (it : core.slice.iter.Iter Entry) {b out : Builder}
    (h : Builder.push_linear_loop it b = .ok (.Ok (), out)) :
    ∃ before, Pushes b (it.slice.val.drop it.i) before ∧ Builder.end_port before = .ok out := by
  unfold Builder.push_linear_loop loop at h
  obtain ⟨outcome, step, h⟩ := returned h
  change Builder.push_linear_loop.body it b = .ok outcome at step
  unfold Builder.push_linear_loop.body core.slice.iter.IteratorSliceIter.next at step
  by_cases room : it.i < it.slice.val.length
  · rw [dite_eq_left (show it.i < it.slice.len from room)] at step
    simp only [bind_ok] at step
    obtain ⟨⟨status, next⟩, push, step⟩ := returned step
    cases status with
    | Err e =>
      simp at step
      subst outcome
      cases Result.ok.injEq.mp h
    | Ok u =>
      cases u
      simp at step
      subst outcome
      obtain ⟨last, terms, finish⟩ := loopTerms { it with i := it.i + 1 } h
      rw [List.drop_eq_getElem_cons room]
      exact ⟨last, .cons push terms, finish⟩
  · rw [dite_eq_right (show ¬ it.i < it.slice.len from room)] at step
    simp only [bind_ok] at step
    obtain ⟨last, finish, step⟩ := returned step
    cases Result.ok.injEq.mp step
    cases Result.ok.injEq.mp h
    rw [List.drop_eq_nil_of_le (by omega : it.slice.val.length ≤ it.i)]
    exact ⟨b, .nil _, finish⟩
termination_by it.slice.val.length - it.i

private theorem passed
    {f : Result (core.result.Result Unit package.PackageError × Builder)}
    {k : (core.result.Result Unit package.PackageError × Builder) →
      Result (core.result.Result Unit package.PackageError × Builder)}
    {out : Builder} (h : (f >>= k) = .ok (.Ok (), out))
    (reject : ∀ e b, k (.Err e, b) = .ok (.Err e, b)) :
    ∃ b, f = .ok (.Ok (), b) ∧ k (.Ok (), b) = .ok (.Ok (), out) := by
  obtain ⟨⟨r, b⟩, hf, hk⟩ := returned h
  cases r with
  | Ok u => cases u; exact ⟨b, hf, hk⟩
  | Err e => rw [reject] at hk; cases Result.ok.injEq.mp hk

theorem linear {b out : Builder} {form : Linear}
    (h : Builder.push_linear b form = .ok (.Ok (), out)) : LinearPort b form out := by
  unfold Builder.push_linear at h
  obtain ⟨next, push, h⟩ := passed h (by intro e b; simp)
  simp [core.slice.Slice.iter] at h
  obtain ⟨before, rest, finish⟩ := loopTerms ⟨form.terms.deref, 0⟩ h
  exact ⟨before, .cons push (by simpa [alloc.vec.Vec.deref] using rest), finish⟩

theorem pushed {b out : Builder} {terms : List Entry} (writes : Pushes b terms out) :
    ∃ entries, substitute (lookup b) terms = .ok entries ∧ out = { b with port := out.port } ∧
      out.port.val = b.port.val ++ entries := by
  induction writes with
  | nil b => exact ⟨[], rfl, rfl, by simp⟩
  | @cons b next last column coefficient terms hp _ rest =>
    obtain ⟨_, form, looked, frame, appended⟩ := CompilerPush.push hp
    obtain ⟨tail, readTail, finalFrame, values⟩ := rest
    have same : lookup next = lookup b := by
      funext i
      unfold lookup
      have forms := congrArg Builder.forms frame
      change next.forms = b.forms at forms
      rw [forms]
    rw [same] at readTail
    refine ⟨expansion column coefficient form ++ tail, ?_, ?_, ?_⟩
    · simp [substitute, looked, readTail]
    · calc
        last = { next with port := last.port } := finalFrame
        _ = { b with port := last.port } := congrArg (fun x : Builder => { x with port := last.port }) frame
    · rw [values, appended, List.append_assoc]

theorem portInput {b out : Builder} {form : Linear} (h : LinearPort b form out) :
    ∃ entries before, substitute (lookup b) ((0#usize, form.constant) :: form.terms.val) = .ok entries ∧
      before = { b with port := before.port } ∧ before.port.val = b.port.val ++ entries ∧
      Builder.end_port before = .ok out := by
  obtain ⟨before, writes, finish⟩ := h
  obtain ⟨entries, read, frame, appended⟩ := pushed writes
  exact ⟨entries, before, read, frame, appended, finish⟩

def Fits (e : Entry) : Prop := e.1.val < 2^32 ∧ e.2.val < NightstreamFPrime.Spec.fieldModulus

structure InputBounds (b : Builder) : Prop where
  width : b.width.val ≤ 2^32
  mapped : ∀ col form, lookup b col = .ok (some form) → ∀ e ∈ form.val, e.1.val < 2^32
  pending : ∀ e ∈ b.port.val, Fits e

private theorem pushBounds {b out : Builder} {col : Usize} {coef : U64}
    (h : Builder.push b col coef = .ok (.Ok (),out)) (bounds : InputBounds b)
    (canonical : coef.val < NightstreamFPrime.Spec.fieldModulus) : InputBounds out := by
  obtain ⟨small, form, read, frame, entries⟩ := CompilerPush.push h
  have width := congrArg Builder.width frame
  have forms := congrArg Builder.forms frame
  change out.width = b.width at width
  change out.forms = b.forms at forms
  refine ⟨width ▸ bounds.width, ?_, ?_⟩
  · intro column terms known entry member
    apply bounds.mapped column terms _ entry member
    simpa only [lookup, forms] using known
  · intro entry has
    rw [entries] at has
    rcases List.mem_append.mp has with old | new
    · exact bounds.pending entry old
    · cases form with
      | none =>
        change entry ∈ [(col,coef)] at new
        obtain rfl := List.mem_singleton.mp new
        exact ⟨Nat.lt_of_lt_of_le small bounds.width, canonical⟩
      | some terms =>
        obtain ⟨base, member, rfl⟩ := List.mem_map.mp new
        exact ⟨bounds.mapped col terms read base member, Nat.mod_lt _ (by decide)⟩

private theorem pushedBounds {b out : Builder} {ts : List Entry}
    (writes : Pushes b ts out) (bounds : InputBounds b)
    (canonical : ∀ e ∈ ts, e.2.val < NightstreamFPrime.Spec.fieldModulus) : InputBounds out := by
  induction writes with
  | nil => exact bounds
  | @cons b next last col coef more hp _ rest =>
    exact rest (pushBounds hp bounds (canonical (col,coef) (by simp)))
      (fun e he => canonical e (List.mem_cons_of_mem _ he))

open NightstreamFPrime.Spec in
theorem portStorage {b out : Builder} {form : Linear} (h : LinearPort b form out)
    (bounds : InputBounds b) (size : b.rows.columns.val.length = b.rows.coefficients.val.length)
    (canonical : ∀ e ∈ (0#usize, form.constant) :: form.terms.val, e.2.val < fieldModulus) :
    ∃ entries columns coefficients,
      substitute (lookup b) ((0#usize, form.constant) :: form.terms.val) = .ok entries ∧
      out.rows.columns.val = b.rows.columns.val ++ columns ∧
      out.rows.coefficients.val = b.rows.coefficients.val ++ coefficients ∧
      columns.length = coefficients.length ∧
      ∀ w : Nat → F, PortRows.suffix w columns coefficients = PortRows.input w (b.port.val ++ entries) := by
  obtain ⟨before, writes, finish⟩ := h
  obtain ⟨entries, read, frame, appended⟩ := pushed writes
  have rows := congrArg Builder.rows frame
  change before.rows = b.rows at rows
  have safe := pushedBounds writes bounds canonical
  obtain ⟨columns, coefficients, a, v, size', weighted⟩ :=
    PortRows.finishPortStorage (by simpa only [rows] using size) safe.pending finish
  exact ⟨entries, columns, coefficients, read, by simpa only [rows] using a,
    by simpa only [rows] using v, size', by simpa only [appended] using weighted⟩

open NightstreamFPrime.Spec NightstreamFPrime.Export.BoundedDepth in
theorem portNormalized {b out : Builder} {form : Linear}
    (run : Builder.push_linear b form = .ok (.Ok (),out))
    (bounds : InputBounds b) (size : b.rows.columns.val.length = b.rows.coefficients.val.length)
    (canonical : ∀ e ∈ (0#usize, form.constant) :: form.terms.val, e.2.val < fieldModulus) :
    ∃ entries, substitute (lookup b) ((0#usize, form.constant) :: form.terms.val) = .ok entries ∧
      CanonicalPort.appended b out = ReferenceBlock.normalize (CanonicalPort.input (b.port.val ++ entries)) := by
  obtain ⟨before, writes, finish⟩ := linear run
  obtain ⟨entries,read,frame,appended⟩ := pushed writes
  have rows := congrArg Builder.rows frame
  change before.rows = b.rows at rows
  have valid := pushedBounds writes bounds canonical
  refine ⟨entries,read,?_⟩
  simpa only [CanonicalPort.appended,rows,appended] using
    CanonicalPort.finishPort (by simpa only [rows] using size) valid.pending finish

private theorem emptyAppend {p : Slice Entry} {cs cs' : alloc.vec.Vec U32}
    {vs vs' : alloc.vec.Vec neo_math.field.Fq} (empty : p.val = [])
    (h : append_port p cs vs = .ok (cs', vs')) : cs' = cs ∧ vs' = vs := by
  unfold append_port at h
  obtain ⟨zero, _, h⟩ := returned h
  unfold append_port_loop loop at h
  obtain ⟨step, tick, h⟩ := returned h
  change append_port_loop.body zero p cs vs 0#usize zero = .ok step at tick
  unfold append_port_loop.body at tick
  rw [ite_eq_right (show ¬ 0#usize < p.len by simp [Slice.len, empty])] at tick
  cases Result.ok.injEq.mp tick
  cases Result.ok.injEq.mp h
  exact ⟨rfl, rfl⟩

private theorem finished {b out : Builder} (h : Builder.end_port b = .ok out) :
    out.port.val = [] ∧ out.rows.offsets.val = b.rows.offsets.val ++ [out.rows.columns.len] ∧
    (b.port.val = [] → out.rows.columns = b.rows.columns ∧ out.rows.coefficients = b.rows.coefficients) := by
  simp only [Builder.end_port, alloc.vec.Vec.deref_mut, alloc.vec.Vec.deref, lift, bind_ok] at h
  obtain ⟨sorted, permuted, h⟩ := returned h
  obtain ⟨⟨columns, factors⟩, written, h⟩ := returned h
  obtain ⟨zero, _, h⟩ := returned h
  obtain ⟨empty, reset, h⟩ := returned h
  obtain ⟨offsets, stored, h⟩ := returned h
  cases Result.ok.injEq.mp h
  have resized := alloc.vec.Vec.resize_spec (BuiltinClone Entry) ⟨sorted⟩ 0#usize (0#usize,zero) rfl
  rw [reset, WP.spec_ok] at resized
  refine ⟨by simpa [List.resize] using resized, pushValue stored, fun clear => ?_⟩
  have same := PortSort.permutation permuted
  change sorted.val.Perm b.port.val at same
  have nil : sorted.val = [] := by simpa [clear] using same
  apply emptyAppend _ written
  simpa only [alloc.vec.Vec.val, Slice.val_from] using nil

private theorem nextOffset {b out : Builder} {form : Linear} (h : LinearPort b form out) :
    out.rows.offsets.val = b.rows.offsets.val ++ [out.rows.columns.len] := by
  obtain ⟨_, before, _, frame, _, closed⟩ := portInput h
  have rows := congrArg Builder.rows frame
  change before.rows = b.rows at rows
  simpa only [rows] using (finished closed).2.1

theorem row {b out : Builder} {r : Row} (h : Builder.push_row b r = .ok (.Ok (), out)) :
    ∃ a b' c, LinearPort b r.a a ∧ LinearPort a r.b b' ∧ LinearPort b' r.c c ∧
      Builder.end_port c = .ok out ∧ c.port.val = [] ∧ out.port.val = [] ∧
      out.rows.columns = c.rows.columns ∧ out.rows.coefficients = c.rows.coefficients ∧
      out.rows.offsets.val = b.rows.offsets.val ++
        [a.rows.columns.len, b'.rows.columns.len, c.rows.columns.len, c.rows.columns.len] := by
  unfold Builder.push_row at h
  obtain ⟨a, ra, h⟩ := passed h (by intro e b; simp)
  simp at h
  obtain ⟨mid, rb, h⟩ := passed h (by intro e b; simp)
  simp at h
  obtain ⟨c, rc, h⟩ := passed h (by intro e b; simp)
  simp at h
  obtain ⟨last, finish, h⟩ := returned h
  cases Result.ok.injEq.mp h
  have cPort := linear rc
  obtain ⟨_, _, closed⟩ := cPort
  have empty := (finished closed).1
  obtain ⟨clear, stored, lastPort⟩ := finished finish
  obtain ⟨columns, coefficients⟩ := lastPort empty
  refine ⟨a, mid, c, linear ra, linear rb, linear rc, finish, empty, clear, columns, coefficients, ?_⟩
  rw [stored, columns, nextOffset (linear rc), nextOffset (linear rb), nextOffset (linear ra)]
  simp only [List.append_assoc, List.cons_append, List.nil_append]

open Lean Elab Command in
run_cmd do
  let allowed := [``propext,
    ``Classical.choice,
    ``Quot.sound,
    ``nightstream_fprime.package.PackageError, ``nightstream_fprime.package.IdentityKind,
    ``compiler_delivery.serde_json.error.Error, ``compiler_delivery.core.io.error.Error,
    ``nightstream_fprime.bounded_depth.expand.COLUMN_OUTSIDE_PLAN,
    ``compiler_delivery.Usize.Insts.CoreHashHash.hash,
    ``compiler_delivery.std.hash.random.DefaultHasher,
    ``compiler_delivery.std.hash.random.RandomState,
    ``compiler_delivery.std.collections.hash.map.HashMap,
    ``compiler_delivery.std.collections.hash.map.HashMap.get,
    ``compiler_delivery.std.hash.random.DefaultHasher.Insts.CoreHashHasher.finish,
    ``compiler_delivery.std.hash.random.DefaultHasher.Insts.CoreHashHasher.write,
    ``compiler_delivery.std.hash.random.RandomState.Insts.CoreHashBuildHasherDefaultHasher.build_hasher]
  for thm in [``CompilerPush.push, ``portInput, ``portStorage, ``portNormalized, ``row] do
    let deps ← liftCoreM <| collectAxioms thm
    let extra := deps.toList.filter fun dep => !allowed.contains dep
    unless extra.isEmpty do throwError "{thm} has unexpected axiom dependencies {extra}"

end Nightstream.CompilerRow
