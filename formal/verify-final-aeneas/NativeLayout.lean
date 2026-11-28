import NightstreamFPrime.Export.BoundedDepth.SlotRuns
import NightstreamFPrime.Export.BoundedDepth.RowsParity
import CompilePackages
import SourceResult

open Aeneas Aeneas.Std Result CompressionTrace
open compiler_packages compiler_packages.nightstream_fprime compiler_packages.nightstream_fprime.bounded_depth.layout

open NightstreamFPrime.Export NightstreamFPrime.Export.Generic NightstreamFPrime.Export.BoundedDepth

namespace Nightstream.NativeSlotRuns

private theorem setVec {α : Type} {v : alloc.vec.Vec α} {i : Usize} {x : α} {back : α → alloc.vec.Vec α}
    (r : v.index_mut (core.slice.index.SliceIndexUsizeSlice α) i = .ok (x,back)) (z : α) :
    (back z).val = v.val.set i.val z := by
  rw [alloc.vec.Vec.index_mut_slice_index] at r
  unfold alloc.vec.Vec.index_mut_usize alloc.vec.Vec.index_usize at r
  split at r
  · simp at r
  · simp at r
    rcases r with ⟨rfl,rfl⟩
    exact alloc.vec.Vec.set_val_eq _ _ _

def digits : Kind → Usize
  | .Bit | .Centered => 1#usize
  | .Field => 41#usize

private theorem digitWidth (k : Kind) : k.width = .ok (digits k) := by
  cases k <;> simp only [Kind.width, digits, FIELD_DIGITS]

theorem putSlots {b next : LayoutBuilder} {i : Usize} {k : Kind}
    (run : b.put i k = .ok (.Complete, next)) :
    next.starts.val = b.starts.val.set i.val (UScalar.cast .U32 b.width) ∧
    next.widths.val = b.widths.val.set i.val (UScalar.cast .U8 (digits k)) ∧
    next.width = b.width.wrapping_add (digits k) := by
  unfold LayoutBuilder.put at run
  obtain ⟨x, _, run⟩ := returned run
  split at run
  · simp at run
  · simp only [lift, bind_ok] at run
    split at run
    · simp at run
    · obtain ⟨⟨_, back⟩, writeStart, run⟩ := returned run
      obtain ⟨⟨s, yes⟩, center, run⟩ := returned run
      have hs : s = back (UScalar.cast .U32 b.width) := by
        cases k <;> cases Result.ok.injEq.mp center <;> rfl
      obtain ⟨_, _, run⟩ := returned run
      rw [digitWidth, bind_ok] at run
      obtain ⟨⟨_, backWidth⟩, writeWidth, run⟩ := returned run
      cases Result.ok.injEq.mp run
      exact ⟨hs.symm ▸ setVec writeStart _, setVec writeWidth _, rfl⟩

structure Vectors where
  starts : List U32
  widths : List U8
  offset : Usize

def view (b : LayoutBuilder) : Vectors := ⟨b.starts.val, b.widths.val, b.width⟩

def write (v : Vectors) (i d : Usize) : Vectors :=
  ⟨v.starts.set i.val (UScalar.cast .U32 v.offset), v.widths.set i.val (UScalar.cast .U8 d),
    v.offset.wrapping_add d⟩

def writeRange : Nat → Vectors → Usize → Usize → Vectors
  | 0, v, _, _ => v
  | n+1, v, i, d => writeRange n (write v i d) (i.wrapping_add 1#usize) d

private theorem nextIndex (i stop : Usize) (lt : i < stop) :
    (i.wrapping_add 1#usize).val = i.val + 1 := by
  rw [Usize.wrapping_add_val_eq, Nat.mod_eq_of_lt]
  · rfl
  · have h := UScalar.hSize stop
    change i.val < stop.val at lt
    change i.val + 1 < _
    omega

private theorem putView {b b' : LayoutBuilder} {i : Usize} {k : Kind}
    (h : b.put i k = .ok (.Complete,b')) :
    view b' = write (view b) i (digits k) := by
  obtain ⟨s,w,d⟩ := putSlots h
  simp only [view, write, s,w,d]

theorem loopSlots (b out : LayoutBuilder) (start count : Usize) (k : Kind) (i : Usize)
    (status : WriteStatus) (run : b.push_loop start count k i status = .ok (.Complete,out)) :
    status = .Complete ∧ view out = writeRange ((start.wrapping_add count).val - i.val)
      (view b) i (digits k) := by
  unfold LayoutBuilder.push_loop loop at run
  obtain ⟨_, step, tail⟩ := returned run
  unfold LayoutBuilder.push_loop.body at step
  simp only [lift, bind_ok] at step
  split at step
  next active =>
    have advance := nextIndex i (start.wrapping_add count) active
    cases status <;> simp only [bind_ok, Bool.false_eq_true, ite_false, ite_true] at step
    all_goals try {cases Result.ok.injEq.mp step; simp at tail}
    obtain ⟨⟨s',b'⟩, put, step⟩ := returned step
    cases Result.ok.injEq.mp step
    obtain ⟨rfl, final⟩ := loopSlots b' out start count k (i.wrapping_add 1#usize) s' tail
    change i.val < (start.wrapping_add count).val at active
    rw [show (start.wrapping_add count).val - i.val =
      ((start.wrapping_add count).val - (i.wrapping_add 1#usize).val) + 1 from by omega,
      writeRange, ← putView put]
    exact ⟨rfl, final⟩
  next stop =>
    cases Result.ok.injEq.mp step
    cases Result.ok.injEq.mp tail
    change ¬ i.val < (start.wrapping_add count).val at stop
    rw [Nat.sub_eq_zero_of_le (by omega : (start.wrapping_add count).val ≤ i.val)]
    exact ⟨rfl,rfl⟩
termination_by (start.wrapping_add count).val - i.val
decreasing_by
  have lt : i.val < (start.wrapping_add count).val := by assumption
  rw [nextIndex i _ lt]
  omega

abbrev Run := Usize × Usize × U8

def codeDigits (c : U8) : Usize :=
  match c with
  | 0#uscalar | 1#uscalar => 1#usize
  | _ => 41#usize

private theorem decoded {c : U8} {k : Kind} (h : Kind.from_code c = .ok k) :
    digits k = codeDigits c := by
  unfold Kind.from_code at h
  unfold codeDigits
  split at h <;> cases Result.ok.injEq.mp h <;> first | rfl | (split <;> simp_all [digits])

def applyRun (v : Vectors) (r : Run) : Vectors :=
  writeRange ((r.1.wrapping_add r.2.1).val - r.1.val) v r.1 (codeDigits r.2.2)

theorem pushRun {b out : LayoutBuilder} {start count : Usize} {code : U8}
    (h : b.push start count code = .ok (.Complete,out)) : view out = applyRun (view b) (start,count,code) := by
  unfold LayoutBuilder.push at h
  obtain ⟨_, _, h⟩ := returned h
  split at h
  · simp at h
  · obtain ⟨k, kind, h⟩ := returned h
    split at h
    next zero =>
      cases Result.ok.injEq.mp h
      subst count
      unfold applyRun
      dsimp only
      have eq : (start.wrapping_add 0#usize).val = start.val := by
        rw [Usize.wrapping_add_val_eq]
        simpa only [show (0#usize).val = 0 by rfl, Nat.add_zero] using Nat.mod_eq_of_lt (UScalar.hSize start)
      rw [eq, Nat.sub_self, writeRange]
    next nonzero =>
      simp only [lift, bind_ok] at h
      split at h
      · simp at h
      · obtain ⟨runs, _, h⟩ := returned h
        obtain ⟨_, _, h⟩ := returned h
        obtain ⟨flags, _, h⟩ := returned h
        have final := (loopSlots { b with centered := flags, run_starts := runs } out start count k start .Complete h).2
        simpa only [applyRun, decoded kind, view] using final

private theorem readVec {α : Type} {v : alloc.vec.Vec α} {i : Usize} {x : α}
    (h : v.index (core.slice.index.SliceIndexUsizeSlice α) i = .ok x) : v.val[i.val]? = some x := by
  rw [alloc.vec.Vec.index_slice_index] at h
  unfold alloc.vec.Vec.index_usize at h
  split at h
  next => simp at h
  next hx => cases Result.ok.injEq.mp h; exact hx

theorem allRuns (v : alloc.vec.Vec Run) (b out : LayoutBuilder) (i : Usize) (status : WriteStatus)
    (h : StepPackage.layout_loop2 v b i status = .ok (out,.Complete)) :
    status = .Complete ∧ view out = (v.val.drop i.val).foldl applyRun (view b) := by
  unfold StepPackage.layout_loop2 loop at h
  obtain ⟨_, step, tail⟩ := returned h
  unfold StepPackage.layout_loop2.body at step
  dsimp only at step
  split at step
  next active =>
    change i.val < v.val.length at active
    have advance := nextIndex i v.len active
    change (i.wrapping_add 1#usize).val = i.val + 1 at advance
    cases status <;> simp only [bind_ok, Bool.false_eq_true, ite_false, ite_true] at step
    all_goals try {cases Result.ok.injEq.mp step; simp at tail}
    obtain ⟨⟨start,count,code⟩, read, step⟩ := returned step
    obtain ⟨⟨after,b'⟩, put, step⟩ := returned step
    simp only [lift, bind_ok] at step
    cases Result.ok.injEq.mp step
    obtain ⟨rfl, final⟩ := allRuns v b' out (i.wrapping_add 1#usize) after tail
    have entry := readVec read
    rw [List.getElem?_eq_getElem active, Option.some.injEq] at entry
    rw [List.drop_eq_getElem_cons active, entry, List.foldl_cons, ← pushRun put, ← advance]
    exact ⟨rfl,final⟩
  next stop =>
    cases Result.ok.injEq.mp step
    cases Result.ok.injEq.mp tail
    change ¬i.val < v.val.length at stop
    rw [List.drop_eq_nil_of_le (by omega : v.val.length ≤ i.val)]
    exact ⟨rfl,rfl⟩
termination_by v.val.length - i.val
decreasing_by
  have lt : i.val < v.val.length := by assumption
  have advance := nextIndex i v.len lt
  change (i.wrapping_add 1#usize).val = i.val + 1 at advance
  omega

private def highWater (size : Usize) (r : Run) : Usize :=
  core.cmp.impls.OrdUsize.max size (r.1.wrapping_add r.2.1)

private theorem arraySize (v : alloc.vec.Vec Run) (start i out : Usize)
    (h : StepPackage.layout_loop0 v start i = .ok out) :
    out = (v.val.drop i.val).foldl highWater start := by
  unfold StepPackage.layout_loop0 loop at h
  obtain ⟨_, step, tail⟩ := returned h
  unfold StepPackage.layout_loop0.body at step
  dsimp only at step
  split at step
  next active =>
    change i.val < v.val.length at active
    obtain ⟨⟨s,n,c⟩, got, step⟩ := returned step
    simp only [lift, bind_ok] at step
    cases Result.ok.injEq.mp step
    have advance := nextIndex i v.len active
    change (i.wrapping_add 1#usize).val = i.val + 1 at advance
    have final := arraySize v (highWater start (s,n,c)) (i.wrapping_add 1#usize) out tail
    have indexed := readVec got
    rw [List.getElem?_eq_getElem active, Option.some.injEq] at indexed
    rw [List.drop_eq_getElem_cons active, indexed, List.foldl_cons, ← advance]
    exact final
  next stop =>
    cases Result.ok.injEq.mp step
    cases Result.ok.injEq.mp tail
    change ¬i.val < v.val.length at stop
    rw [List.drop_eq_nil_of_le (by omega : v.val.length ≤ i.val)]
    rfl
termination_by v.val.length - i.val
decreasing_by
  have lt : i.val < v.val.length := by assumption
  have advance := nextIndex i v.len lt
  change (i.wrapping_add 1#usize).val = i.val + 1 at advance
  omega

abbrev Cells := List U32 × List U8

private def publicPrefix : Nat → Cells → Usize → Cells
  | 0, c, _ => c
  | n+1, c, i => publicPrefix n (c.1.set i.val (UScalar.cast .U32 i), c.2.set i.val 1#u8) (i.wrapping_add 1#usize)

private theorem publicWords {w : Usize} (h : package.v1_2.PUBLIC_WORDS = .ok w) : w = 320#usize := by
  unfold package.v1_2.PUBLIC_WORDS package.v1_2.PUBLIC_RING_COLUMNS package.v1_2.RING_DEGREE at h
  have m := UScalar.mul_spec (x := 5#usize) (y := 64#usize) (by scalar_tac)
  rw [h, WP.spec_ok] at m
  exact UScalar.eq_of_val_eq (by simpa using m)

private theorem arrayPrefix {size : Usize} (zs : alloc.vec.Vec U32) (ws : alloc.vec.Vec U8)
    (i : Usize) (outS : alloc.vec.Vec U32) (outW : alloc.vec.Vec U8)
    (h : StepPackage.layout_loop1 size zs ws i = .ok (outS,outW)) :
    (outS.val,outW.val) = publicPrefix (min size.val 320 - i.val) (zs.val,ws.val) i := by
  unfold StepPackage.layout_loop1 loop at h
  obtain ⟨_, step, tail⟩ := returned h
  unfold StepPackage.layout_loop1.body at step
  dsimp only at step
  obtain ⟨_, got, step⟩ := returned step
  rw [publicWords got] at step
  split at step
  next belowPublic =>
    change i.val < 320 at belowPublic
    split at step
    next active =>
      obtain ⟨⟨_,s⟩, wStart, step⟩ := returned step
      simp only [lift, bind_ok] at step
      obtain ⟨⟨_,w⟩, wWidth, step⟩ := returned step
      cases Result.ok.injEq.mp step
      have advance := nextIndex i size active
      change i.val < size.val at active
      have final := arrayPrefix (s (UScalar.cast .U32 i)) (w 1#u8) (i.wrapping_add 1#usize) outS outW tail
      rw [show min size.val 320 - i.val = (min size.val 320 - (i.wrapping_add 1#usize).val) + 1 by omega,
        publicPrefix, ← setVec wStart, ← setVec wWidth]
      exact final
    next stop =>
      cases Result.ok.injEq.mp step
      cases Result.ok.injEq.mp tail
      change ¬i.val < size.val at stop
      rw [Nat.sub_eq_zero_of_le (by omega : min size.val 320 ≤ i.val)]
      rfl
  next stop =>
    cases Result.ok.injEq.mp step
    cases Result.ok.injEq.mp tail
    change ¬i.val < 320 at stop
    rw [Nat.sub_eq_zero_of_le (by omega : min size.val 320 ≤ i.val)]
    rfl
termination_by size.val-i.val
decreasing_by
  have lt : i.val < size.val := by assumption
  rw [nextIndex i size lt]
  omega

def expandedVectors (runs : List Run) : Vectors :=
  let size := runs.foldl highWater (if runs.length = 0 then 320#usize else 0#usize)
  let source := publicPrefix (min size.val 320) (List.replicate size.val 0#u32, List.replicate size.val 0#u8) 0#usize
  runs.foldl applyRun ⟨source.1, source.2, 320#usize⟩

theorem fromLayout {pkg : bounded_depth.StepPackage} {out : LogicalLayout}
    (h : StepPackage.layout pkg = .ok (.Ok out)) :
    (⟨out.spans.starts.val, out.spans.widths.val, out.width⟩ : Vectors) = expandedVectors pkg.slots.val ∧
      out.spans.ratio = 3#u64 := by
  unfold StepPackage.layout at h
  rw [alloc.vec.Vec.is_empty, bind_ok] at h
  obtain ⟨base, initial, h⟩ := returned h
  have baseEq : base = if pkg.slots.val.length = 0 then 320#usize else 0#usize := by
    by_cases e : pkg.slots.val.length = 0
    · rw [ite_eq_left e]
      exact publicWords (by simpa only [show pkg.slots.length = 0 from e, decide_true, ite_true] using initial)
    · rw [ite_eq_right e]
      have no : ¬ pkg.slots.length = 0 := e
      simp only [no, decide_false, Bool.false_eq_true, ite_false, Result.ok.injEq] at initial
      exact initial.symm
  obtain ⟨size, measured, h⟩ := returned h
  have sizeEq := arraySize pkg.slots base 0#usize size measured
  rw [show (0#usize).val = 0 by rfl, List.drop_zero, baseEq] at sizeEq
  obtain ⟨zs, zed, h⟩ := returned h
  obtain ⟨ws, wed, h⟩ := returned h
  have zfill := alloc.vec.from_elem_global_spec core.clone.CloneU32 0#u32 size rfl
  have wfill := alloc.vec.from_elem_global_spec core.clone.CloneU8 0#u8 size rfl
  rw [zed, WP.spec_ok] at zfill
  rw [wed, WP.spec_ok] at wfill
  obtain ⟨⟨ss,sw⟩, init, h⟩ := returned h
  have filled := arrayPrefix zs ws 0#usize ss sw init
  rw [show (0#usize).val = 0 by rfl, Nat.sub_zero, zfill.1, wfill.1] at filled
  obtain ⟨n, publicSize, h⟩ := returned h
  obtain ⟨⟨builder,status⟩, ran, h⟩ := returned h
  cases status <;> try {simp at h}
  obtain ⟨ratio, ratioIs, h⟩ := returned h
  obtain ⟨_, _, h⟩ := returned h
  cases Result.ok.injEq.mp h
  constructor
  swap
  · change ratio = 3#u64
    unfold neo_math.field.Fq.new FIELD_RATIO at ratioIs
    have low : ¬ (3#u64 ≥ neo_math.field.Q) := by
      unfold neo_math.field.Q neo_params.nightstream_p64_k14.Q
      decide
    rw [ite_eq_right low] at ratioIs
    exact (Result.ok.injEq.mp ratioIs).symm
  have folded := (allRuns _ _ builder 0#usize .Complete ran).2
  rw [show (0#usize).val = 0 by rfl, List.drop_zero] at folded
  unfold expandedVectors
  rw [← sizeEq]
  dsimp only
  rw [← filled, ← publicWords publicSize]
  exact folded

def spanAt (v : Vectors) (c : Nat) : Nat × Nat :=
  (((v.starts[c]?).getD 0#u32).val, ((v.widths[c]?).getD 0#u8).val)

private theorem wordRoom : 2^32 ≤ UScalar.size .Usize := by
  rw [UScalar.size_def, UScalarTy.Usize_numBits_eq]
  rcases System.Platform.numBits_eq with bits | bits
  · rw [bits]
  · rw [bits]; decide

private theorem added (a d : Usize) (room : a.val + d.val < 2^32) :
    (a.wrapping_add d).val = a.val + d.val := by
  rw [Usize.wrapping_add_val_eq, Nat.mod_eq_of_lt (lt_of_lt_of_le room wordRoom)]

private theorem readWrite (v : Vectors) (i d : Usize) (c : Nat)
    (sx : i.val < v.starts.length) (wx : i.val < v.widths.length) (dx : d.val < 256)
    (ox : v.offset.val < 2^32) :
    spanAt (write v i d) c = if i.val = c then (v.offset.val,d.val) else spanAt v c := by
  unfold write spanAt
  by_cases eq : i.val = c
  · subst c
    simp only [List.getElem?_set_self sx, List.getElem?_set_self wx, Option.getD_some, ite_true,
      UScalar.cast_val_eq]
    change (v.offset.val % 2^32, d.val % 256) = _
    rw [Nat.mod_eq_of_lt ox, Nat.mod_eq_of_lt dx]
  · simp only [List.getElem?_set_ne eq, ite_eq_right eq]

private theorem rangeEffect (n : Nat) (v : Vectors) (i d : Usize)
    (sizes : i.val+n ≤ v.starts.length ∧ i.val+n ≤ v.widths.length ∧ i.val+n < 2^32)
    (room : v.offset.val + n*d.val < 2^32) (digitsFit : d.val < 256) :
    let out := writeRange n v i d
    out.starts.length = v.starts.length ∧ out.widths.length = v.widths.length ∧
    out.offset.val = v.offset.val + n*d.val ∧
    ∀ c, spanAt out c = if i.val ≤ c ∧ c < i.val+n then (v.offset.val+(c-i.val)*d.val, d.val)
                        else spanAt v c := by
  induction n generalizing i v with
  | zero =>
    simp only [writeRange, Nat.zero_mul, Nat.add_zero, true_and]
    intro c
    rw [ite_eq_right (by omega)]
  | succ n ih =>
    let next := write v i d
    have incNat : (i.wrapping_add 1#usize).val = i.val+1 := added i 1#usize (by change i.val+1 < _; omega)
    have less : v.offset.val + d.val < 2^32 := by rw [Nat.succ_mul] at room; omega
    have no : next.offset.val = v.offset.val + d.val := added _ _ less
    have sn : next.starts.length = v.starts.length := List.length_set ..
    have wn : next.widths.length = v.widths.length := List.length_set ..
    have tail := ih next (i.wrapping_add 1#usize) (by rw [incNat, sn, wn]; omega)
      (by rw [no, Nat.succ_mul] at *; omega)
    dsimp only at tail
    obtain ⟨s,w,off,read⟩ := tail
    dsimp only [writeRange]
    refine ⟨s.trans sn,w.trans wn, ?_, fun c => ?_⟩
    · rw [off, no, Nat.succ_mul]; omega
    · rw [read, incNat]
      have query := readWrite v i d c (by omega) (by omega) digitsFit (by omega)
      change spanAt next c = _ at query
      by_cases later : i.val+1 ≤ c ∧ c < i.val+1+n
      · rw [ite_eq_left later, ite_eq_left (by omega), no,
          show c - i.val = (c-(i.val+1))+1 by omega, Nat.succ_mul]
        congr 1
        omega
      · rw [ite_eq_right later, query]
        by_cases same : i.val=c
        · subst c
          simp only [ite_true, le_refl, Nat.sub_self, Nat.zero_mul, Nat.add_zero, true_and]
          rw [ite_eq_left (by omega)]
        · rw [ite_eq_right same, ite_eq_right (by omega)]

abbrev natRun (r : Run) : Nat × Nat × Nat := (r.1.val,r.2.1.val,r.2.2.val)

abbrev FitsRuns (width floor : Nat) (runs : List Run) : Prop := SlotRuns.FitsRuns width floor (runs.map natRun)

def cost (runs : List Run) : Nat := (runs.map fun r => r.2.1.val*(codeDigits r.2.2).val).sum

private theorem codeWidth (c : U8) :
    (SlotLayout.kindOf c.val).width = (codeDigits c).val ∧ (codeDigits c).val < 256 := by
  unfold codeDigits
  split
  next => decide
  next => decide
  next =>
    have nzero : c.val ≠ 0 := fun e => by apply ‹c ≠ 0#u8›; exact UScalar.eq_of_val_eq e
    have none : c.val ≠ 1 := fun e => by apply ‹c ≠ 1#u8›; exact UScalar.eq_of_val_eq e
    unfold SlotLayout.kindOf
    split <;> first | contradiction | decide

private theorem beforeRun {runs : List Run} {floor width off q : Nat} (fits : FitsRuns width floor runs)
    (early : q < floor) : RowsParity.runSpan width (runs.map natRun) off q = none := by
  induction runs generalizing floor off with
  | nil => rfl
  | cons r rs ih =>
    rw [List.map_cons, RowsParity.runSpan]
    rw [ite_eq_right (by have low := fits.1; omega)]
    exact ih fits.2.2 (by have low := fits.1; omega)

private theorem foldEffect (width floor : Nat) (runs : List Run) (v : Vectors)
    (wf : FitsRuns width floor runs) (small : width < 2^32)
    (capacity : ∀ r ∈ runs, r.1.val+r.2.1.val ≤ v.starts.length ∧ r.1.val+r.2.1.val ≤ v.widths.length)
    (room : v.offset.val + cost runs < 2^32) (q : Nat) :
    spanAt (runs.foldl applyRun v) q =
      (RowsParity.runSpan width (runs.map natRun) v.offset.val q).getD (spanAt v q) := by
  induction runs generalizing floor v with
  | nil => rfl
  | cons r rs ih =>
    obtain ⟨s,n,k⟩ := r
    obtain ⟨floorLow, high, restFits⟩ := wf
    change s.val+n.val ≤ width at high
    have ns := added s n (by omega)
    obtain ⟨digitEq,digitFit⟩ := codeWidth k
    have capacity0 := capacity (s,n,k) List.mem_cons_self
    change s.val+n.val ≤ _ ∧ s.val+n.val ≤ _ at capacity0
    have costEq : cost ((s,n,k)::rs) = n.val*(codeDigits k).val + cost rs := rfl
    rw [costEq] at room
    let next := applyRun v (s,n,k)
    have eqNext : next = writeRange n.val v s (codeDigits k) := by
      unfold next applyRun
      dsimp only
      rw [ns, Nat.add_sub_cancel_left]
    have eff := rangeEffect n.val v s (codeDigits k) ⟨capacity0.1,capacity0.2,by omega⟩ (by omega) digitFit
    dsimp only at eff
    rw [←eqNext] at eff
    obtain ⟨slen,wlen,off,read⟩ := eff
    have rem := ih (s.val+n.val) next restFits (fun b m => by
      rw [slen,wlen]; exact capacity b (List.mem_cons_of_mem _ m)) (by omega)
    rw [List.foldl_cons, List.map_cons, RowsParity.runSpan]
    dsimp only
    change spanAt (List.foldl applyRun next rs) q = _
    rw [rem, read, Nat.min_eq_left (by omega : n.val ≤ width-s.val), digitEq]
    by_cases hit : s.val ≤ q ∧ q < s.val+n.val
    · rw [ite_eq_left hit, ite_eq_left hit, beforeRun restFits hit.2]
      rfl
    · rw [ite_eq_right hit, ite_eq_right hit, off]

private theorem extent {width floor : Nat} (runs : List Run) (start : Usize) (fits : FitsRuns width floor runs)
    (small : width < 2^32) :
    start.val ≤ (runs.foldl highWater start).val ∧
    ∀ r ∈ runs, r.1.val+r.2.1.val ≤ (runs.foldl highWater start).val := by
  induction runs generalizing start floor with
  | nil => exact ⟨Nat.le_refl _, by simp⟩
  | cons r rs ih =>
    obtain ⟨_,hi,rest⟩ := fits
    have eq : (highWater start r).val = max start.val (r.1.val+r.2.1.val) := by
      rw [highWater, core.cmp.impls.OrdUsize.max_val, added _ _ (lt_of_le_of_lt hi small)]
    obtain ⟨base,more⟩ := ih (highWater start r) rest
    rw [eq] at base
    rw [List.foldl_cons]
    refine ⟨le_trans (le_max_left _ _) base, fun a mem => ?_⟩
    rcases List.mem_cons.mp mem with rfl | rem
    · exact le_trans (le_max_right _ _) base
    · exact more a rem

private theorem publicPrefix_range (n : Nat) (zs : List U32) (ws : List U8) (i : Usize) :
    publicPrefix n (zs,ws) i =
      let v := writeRange n ⟨zs,ws,i⟩ i 1#usize
      (v.starts,v.widths) := by
  induction n generalizing i zs ws with
  | zero => rfl
  | succ n ih =>
    have castOne : UScalar.cast .U8 1#usize = 1#u8 := by
      apply UScalar.eq_of_val_eq
      rw [UScalar.cast_val_eq]
      decide
    dsimp only [publicPrefix, writeRange, write]
    rw [castOne]
    exact ih _ _ _

theorem compiledSpans {pkg : bounded_depth.StepPackage} {out : LogicalLayout}
    (run : StepPackage.layout pkg = .ok (.Ok out)) (publicFits : 320 ≤ pkg.width.val)
    (widthFits : pkg.width.val < 2^32)
    (runsFit : FitsRuns pkg.width.val 320 pkg.slots.val)
    (offsetFits : 320 + cost pkg.slots.val < 2^32) (q : Nat) :
    spanAt ⟨out.spans.starts.val,out.spans.widths.val,out.width⟩ q =
      PackageRows.span (SlotLayout.runSlots pkg.width.val (pkg.slots.val.map natRun)) q := by
  rw [(fromLayout run).1, RowsParity.span_runSlots _ publicFits]
  let runs := pkg.slots.val
  let base : Usize := if runs.length = 0 then 320#usize else 0#usize
  let size := runs.foldl highWater base
  have cap := (extent runs base runsFit widthFits).2
  have cover : 320 ≤ size.val := by
    cases eq : runs with
    | nil => simp [size, base, eq]
    | cons r rs =>
      have item := cap r (eq ▸ List.mem_cons_self)
      have start : 320 ≤ r.1.val := (show FitsRuns pkg.width.val 320 (r::rs) from eq ▸ runsFit).1
      exact le_trans start (le_trans (Nat.le_add_right _ _) item)
  let zeros : Vectors := ⟨List.replicate size.val 0#u32, List.replicate size.val 0#u8, 0#usize⟩
  have effect := rangeEffect 320 zeros 0#usize 1#usize (by
    simpa only [zeros, List.length_replicate, show (0#usize).val = 0 by rfl] using (show 0+320 ≤ size.val ∧
      0+320 ≤ size.val ∧ 0+320 < 2^32 from ⟨cover,cover,by decide⟩)) (by change 0+320*1 < 2^32; decide) (by decide)
  dsimp only at effect
  generalize initialized : writeRange 320 zeros 0#usize 1#usize = initial at effect
  let seeded : Vectors := ⟨initial.starts,initial.widths,320#usize⟩
  have read : spanAt seeded q = if q < 320 then (q,1) else (0,0) := by
    change spanAt initial q = _
    rw [effect.2.2.2]
    change (if 0 ≤ q ∧ q < 0+320 then (0+(q-0)*1,1) else spanAt zeros q) = _
    have fill : spanAt zeros q = (0,0) := by
      simp only [zeros, spanAt, List.getElem?_replicate]
      split <;> rfl
    simp [fill]
  have output := foldEffect pkg.width.val 320 runs seeded runsFit widthFits (by
    intro r m
    change _ ≤ initial.starts.length ∧ _ ≤ initial.widths.length
    rw [effect.1, effect.2.1]
    simpa only [zeros,List.length_replicate] using And.intro (cap r m) (cap r m)) offsetFits q
  have publicCells : publicPrefix 320 (zeros.starts,zeros.widths) 0#usize =
      (initial.starts,initial.widths) := by
    exact (publicPrefix_range 320 zeros.starts zeros.widths 0#usize).trans
      (congrArg (fun v : Vectors => (v.starts,v.widths)) initialized)
  unfold expandedVectors
  change spanAt (runs.foldl applyRun ⟨(publicPrefix (min size.val 320) (zeros.starts,zeros.widths) 0#usize).1,
    (publicPrefix (min size.val 320) (zeros.starts,zeros.widths) 0#usize).2,320#usize⟩) q = _
  rw [Nat.min_eq_right cover, publicCells]
  change spanAt (runs.foldl applyRun seeded) q = _
  rw [output, read]
  change (RowsParity.runSpan pkg.width.val (runs.map natRun) 320 q).getD
    (if q < 320 then (q,1) else (0,0)) = if q < 320 then (q,1) else _
  by_cases hit : q < 320
  · rw [ite_eq_left hit, ite_eq_left hit, beforeRun runsFit hit]
    rfl
  · rw [ite_eq_right hit, ite_eq_right hit, NightstreamFPrime.Layout.ProductionAssignment.publicWidth_eq]

private theorem digitMax (k : U8) : (codeDigits k).val ≤ 41 := by
  unfold codeDigits
  split <;> decide

private theorem capacityCost {runs : List Run} {width floor : Nat} (wf : FitsRuns width floor runs) :
    cost runs ≤ (width-floor)*41 := by
  induction runs generalizing floor with
  | nil => exact Nat.zero_le _
  | cons r rs ih =>
    obtain ⟨s,n,k⟩ := r
    obtain ⟨low,high,rest⟩ := wf
    change floor ≤ s.val at low
    change s.val+n.val ≤ width at high
    have tail := ih rest
    change cost rs ≤ (width-(s.val+n.val))*41 at tail
    have num := Nat.mul_le_mul_left n.val (digitMax k)
    change n.val*(codeDigits k).val + cost rs ≤ _
    omega

theorem referenceSpans {pkg : bounded_depth.StepPackage} {out : LogicalLayout}
    {sboxStart : Nat} {pieces : List NightstreamFPrime.Export.BoundedDepth.StepPackage.PackagePiece} {bits : List Nat}
    (run : StepPackage.layout pkg = .ok (.Ok out))
    (width : pkg.width.val = 2^24)
    (input : pkg.slots.val.map natRun = NightstreamFPrime.Export.BoundedDepth.StepPackage.runsOf 320 sboxStart pieces bits)
    (room : SlotRuns.runsSize sboxStart pieces ≤ 2^24) (q : Nat) :
    spanAt ⟨out.spans.starts.val,out.spans.widths.val,out.width⟩ q =
      PackageRows.span (SlotLayout.runSlots (2^24) (NightstreamFPrime.Export.BoundedDepth.StepPackage.runsOf 320 sboxStart pieces bits)) q := by
  have emitted := SlotRuns.runsOf_ordered pieces bits (by decide : 320 ≤ 2^24) room
  rw [← input] at emitted
  have fits : FitsRuns pkg.width.val 320 pkg.slots.val := by
    rw [width]
    exact emitted
  have budget := capacityCost fits
  rw [width] at budget
  rw [compiledSpans run (width ▸ by decide) (width ▸ by decide) fits (by omega), width, input]

end Nightstream.NativeSlotRuns
