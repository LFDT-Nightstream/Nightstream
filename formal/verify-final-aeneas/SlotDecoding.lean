import ReferencePackageSelection
import NativeLayout
import NightstreamFPrime.Export.Codec

open Aeneas Aeneas.Std Result compiler_packages nightstream_fprime bounded_depth CompressionTrace
open NightstreamFPrime.Export
open Nightstream.ReferencePackage
namespace Nightstream.SlotDecoding
abbrev Json := serde_json.value.Value
abbrev Run := Nat × Nat × Nat
abbrev RustRun := Usize × Usize × U8

abbrev words (r : RustRun) : Run := (r.1.val,r.2.1.val,r.2.2.val)

inductive Represents : Json → Codec.Value → Prop where
  | atom {v : Json} {w : U64} (read : v.as_u64 = .ok (some w)) : Represents v (.atom w.val)
  | array {v : Json} {xs : alloc.vec.Vec Json} {ys : List Codec.Value}
      (read : v.as_array = .ok (some xs))
      (items : List.Forall₂ Represents xs.val ys) : Represents v (.array ys)

private def runFormat := Codec.pair Codec.nat (Codec.pair Codec.nat Codec.nat)

attribute [local simp] core.result.Result.Insts.CoreOpsTry.branch
  core.result.Result.Insts.CoreOpsTry_traitFromResidualResult.from_residual

theorem usizeWord {v : Json} {w : Usize} {loc : Str}
    (h : package.json.usize_atom v loc = .ok (.Ok w)) : Represents v (.atom w.val) := by
  unfold package.json.usize_atom at h
  obtain ⟨num,got,h⟩ := returned h
  cases num with
  | none => simp [core.option.Option.ok_or] at h
  | some n =>
    simp only [core.option.Option.ok_or, bind_ok, core.result.Result.Insts.CoreOpsTry.branch] at h
    unfold package.json.word_to_usize at h
    simp only [lift, bind_ok] at h
    split at h
    next => simp at h
    next small =>
      cases Result.ok.injEq.mp h
      have bounded : n.val < 2^UScalarTy.Usize.numBits := by
        have size := UScalar.hSize core.num.Usize.MAX
        rw [UScalar.size_def] at size
        change ¬ n.val > (UScalar.cast .U64 core.num.Usize.MAX).val at small
        rw [UScalar.cast_val_eq] at small
        have le := Nat.mod_le core.num.Usize.MAX.val (2^UScalarTy.U64.numBits)
        omega
      rw [UScalar.cast_val_eq, Nat.mod_eq_of_lt bounded]
      exact Represents.atom got

theorem jsonArray {v : Json} {xs : Slice Json} {loc : Str}
    (h : package.json.array v loc = .ok (.Ok xs)) :
    ∃ values, v.as_array = .ok (some values) ∧ values.val = xs.val := by
  unfold package.json.array at h
  obtain ⟨o,read,h⟩ := returned h
  cases o with
  | none => simp at h
  | some w =>
    cases Result.ok.injEq.mp h
    exact ⟨w,read, by simp [alloc.vec.Vec.deref, Slice.from_val]⟩

private theorem pairValue {v a b : Json} {x y : Codec.Value} {s : Slice Json}
    (h : package.json.exact_array v 2#usize (toStr "bounded-depth slot run") = .ok (.Ok s))
    (fst : s.index_usize 0#usize = .ok a) (snd : s.index_usize 1#usize = .ok b)
    (rx : Represents a x) (ry : Represents b y) : Represents v (.array [x,y]) := by
  unfold package.json.exact_array at h
  obtain ⟨xs, got, h⟩ := okBind h (by intro e; simp)
  simp only [core.result.Result.Insts.CoreOpsTry.branch, bind_ok] at h
  split at h
  · cases Result.ok.injEq.mp h
  rename_i room
  cases Result.ok.injEq.mp h
  obtain ⟨vs, anchor, rows⟩ := jsonArray got
  have size : s.val.length = 2 := by simpa [Slice.len] using room
  have first := readAt fst
  have second := readAt snd
  change s.val[0]? = some a at first
  change s.val[1]? = some b at second
  have cells : s.val = [a,b] := by
    apply List.ext_getElem?
    intro i
    rcases i with _ | _ | i
    · exact first
    · exact second
    · rw [List.getElem?_eq_none (by omega)]
      rfl
  apply Represents.array anchor
  rw [rows,cells]
  exact .cons rx (.cons ry .nil)

theorem one {v : Json} {r : RustRun} (h : decode_slot v = .ok (.Ok r)) :
    Represents v (runFormat.encode (words r)) := by
  unfold decode_slot at h
  obtain ⟨s, outer, h⟩ := okBind h (by intro e; simp)
  simp only [core.result.Result.Insts.CoreOpsTry.branch,bind_ok] at h
  obtain ⟨_,atTail,h⟩ := returned h
  obtain ⟨t,inner,h⟩ := okBind h (by intro e; simp)
  simp only [bind_ok] at h
  obtain ⟨_,atKind,h⟩ := returned h
  obtain ⟨k,kind,h⟩ := okBind h (by intro e; simp)
  simp only [bind_ok] at h
  obtain ⟨_,atStart,h⟩ := returned h
  obtain ⟨start,first,h⟩ := okBind h (by intro e; simp)
  simp only [bind_ok] at h
  obtain ⟨_,atCount,h⟩ := returned h
  obtain ⟨n,count,h⟩ := okBind h (by intro e; simp)
  simp only [bind_ok] at h
  split at h
  next => simp at h
  next small =>
    simp only [lift,bind_ok] at h
    cases Result.ok.injEq.mp h
    change Represents v (.array [.atom start.val,.array [.atom n.val,.atom (UScalar.cast .U8 k).val]])
    have bounded : k.val < 2^UScalarTy.U8.numBits := by
      change ¬ k.val > 2 at small
      change k.val < 256
      omega
    rw [UScalar.cast_val_eq, Nat.mod_eq_of_lt bounded]
    exact pairValue outer atStart atTail (usizeWord first)
      (pairValue inner atCount atKind (usizeWord count) (usizeWord kind))

private theorem walk (items : Slice Json) (done out : alloc.vec.Vec RustRun) (i : Usize)
    (inBounds : i.val ≤ items.val.length)
    (h : decode_slots_loop items done i = .ok (out,none)) :
    ∃ rs, out.val = done.val ++ rs ∧
      List.Forall₂ Represents (items.val.drop i.val) (rs.map (fun r => runFormat.encode (words r))) := by
  unfold decode_slots_loop loop at h
  obtain ⟨_,step,tail⟩ := returned h
  unfold decode_slots_loop.body at step
  dsimp only at step
  split at step
  next stop =>
    cases Result.ok.injEq.mp step
    cases Result.ok.injEq.mp tail
    have last : i.val = items.val.length := congrArg UScalar.val stop
    exact ⟨[],by simp, by rw [List.drop_eq_nil_of_le last.ge]; exact .nil⟩
  next cont =>
    have lt : i.val < items.val.length := by
      have different : i.val ≠ items.val.length := fun e => cont (UScalar.eq_of_val_eq e)
      omega
    obtain ⟨source,read,step⟩ := returned step
    obtain ⟨result,parse,step⟩ := returned step
    cases result with
    | Err _ =>
      cases Result.ok.injEq.mp step
      cases Result.ok.injEq.mp tail
    | Ok r =>
      obtain ⟨done',push,step⟩ := returned step
      simp only [lift,bind_ok] at step
      cases Result.ok.injEq.mp step
      have inc := sliceNextIndex items i lt
      obtain ⟨rs,final,agree⟩ := walk items done' out (i.wrapping_add 1#usize)
        (by rw [inc]; omega) tail
      rw [inc] at agree
      have indexed := readAt read
      rw [List.getElem?_eq_getElem lt, Option.some.injEq] at indexed
      refine ⟨r::rs,?_,?_⟩
      · rw [final,pushValue push, List.append_assoc]; rfl
      · rw [List.drop_eq_getElem_cons lt, indexed, List.map_cons]
        exact .cons (one parse) agree
termination_by items.val.length-i.val
decreasing_by rw [sliceNextIndex _ _ lt]; omega

theorem delivered {v : Json} {out : alloc.vec.Vec RustRun} (h : decode_slots v = .ok (.Ok out)) :
    Represents v ((Codec.list runFormat).encode (out.val.map words)) := by
  unfold decode_slots at h
  obtain ⟨items,read,h⟩ := okBind h (by intro e; simp)
  simp only [core.result.Result.Insts.CoreOpsTry.branch,bind_ok] at h
  obtain ⟨⟨last,err⟩, looped,h⟩ := returned h
  cases err with
  | some e => simp at h
  | none =>
    simp at h
    subst out
    obtain ⟨rs,final,repr⟩ := walk items _ last 0#usize (Nat.zero_le _) looped
    obtain ⟨source,anchor,vals⟩ := jsonArray read
    apply Represents.array anchor
    rw [vals,final]
    simpa only [alloc.vec.Vec.new, alloc.vec.Vec.from_val,
      List.nil_append, List.map_map, Function.comp_def, show (0#usize).val = 0 by rfl,
      List.drop_zero] using repr

theorem arrayRepr {v : Json} {ys : List Codec.Value} (p : Represents v (.array ys)) :
    ∃ xs, v.as_array = .ok (some xs) ∧ List.Forall₂ Represents xs.val ys := by
  cases p with | array a b => exact ⟨_,a,b⟩

theorem atomUnique {v : Json} {m n : Nat} (l : Represents v (.atom m)) (r : Represents v (.atom n)) :
    m = n := by
  cases l with | atom read =>
    cases r with | atom read' =>
      cases Result.ok.injEq.mp (read.symm.trans read')
      rfl

private theorem samePair {v : Json} {a b c d : Codec.Value} (l : Represents v (.array [a,b]))
    (r : Represents v (.array [c,d])) :
    ∃ x y, Represents x a ∧ Represents x c ∧ Represents y b ∧ Represents y d := by
  obtain ⟨left,read,p⟩ := arrayRepr l
  obtain ⟨right,read',q⟩ := arrayRepr r
  cases Result.ok.injEq.mp (read.symm.trans read')
  generalize left.val = xs at p q
  cases p with | cons p tail =>
    cases tail with | cons h _ =>
      cases q with | cons q tail =>
        cases tail with | cons j _ => exact ⟨_,_,p,q,h,j⟩

private theorem sameRun {v : Json} {a b : Run} (l : Represents v (runFormat.encode a))
    (r : Represents v (runFormat.encode b)) : a = b := by
  obtain ⟨_,_,s,t,h,j⟩ := samePair l r
  obtain ⟨_,_,n,m,k,y⟩ := samePair h j
  exact Prod.ext (atomUnique s t) (Prod.ext (atomUnique n m) (atomUnique k y))

private theorem sameList {xs : List Json} {rs ts : List Run} :
    List.Forall₂ Represents xs (rs.map runFormat.encode) →
    List.Forall₂ Represents xs (ts.map runFormat.encode) → rs = ts := by
  induction rs generalizing xs ts with
  | nil => intro h k; cases h; cases ts <;> cases k; rfl
  | cons r rs ih =>
    intro h k
    cases h with | cons u rest =>
      cases ts with
      | nil => cases k
      | cons t ts =>
        cases k with | cons v tail => exact congrArg₂ List.cons (sameRun u v) (ih rest tail)

theorem matchesEmission {v : Json} {out : alloc.vec.Vec RustRun} {rs : List Run}
    (h : decode_slots v = .ok (.Ok out))
    (input : Represents v ((Codec.list (Codec.pair Codec.nat (Codec.pair Codec.nat Codec.nat))).encode rs)) :
    out.val.map words = rs := by
  obtain ⟨a,see,p⟩ := arrayRepr (delivered h)
  obtain ⟨b,see',q⟩ := arrayRepr input
  cases Result.ok.injEq.mp (see.symm.trans see')
  exact sameList p q

theorem readRelated {xs : List Json} {ys : List Codec.Value} {i : Nat} {v : Json} {w : Codec.Value}
    (rel : List.Forall₂ Represents xs ys) (read : xs[i]? = some v) (entry : ys[i]? = some w) : Represents v w := by
  induction rel generalizing i with
  | nil => cases i <;> cases read
  | cons pair tail ih =>
    cases i with
    | zero => cases Option.some.inj read; cases Option.some.inj entry; exact pair
    | succ j => exact ih read entry

abbrev Manifest := NightstreamFPrime.Export.BoundedDepth.StepPackage.Package

theorem parsedSlots {v : Json} {pkg : StepPackage} (parse : StepPackage.decode v = .ok (.Ok pkg)) :
    ∃ fields slot, v.as_array = .ok (some fields) ∧ fields.val[7]? = some slot ∧
      Represents slot ((Codec.list runFormat).encode (pkg.slots.val.map words)) := by
  obtain ⟨raw,_,slot,_,array,_,_,seventh,_,slots,_⟩ := routed parse
  obtain ⟨fields,read,view⟩ := jsonArray array
  exact ⟨fields,slot,read,view ▸ seventh,delivered slots⟩

theorem inputs {v : Json} {pkg : StepPackage} {manifest : Manifest}
    (parse : StepPackage.decode v = .ok (.Ok pkg))
    (source : Represents v (NightstreamFPrime.Export.BoundedDepth.StepPackage.Package.format.encode manifest)) :
    pkg.width.val = manifest.width ∧ pkg.slots.val.map words = manifest.slots := by
  obtain ⟨raw,_,slot,width,array,_,_,seventh,_,slots,second,capacity,_⟩ := routed parse
  obtain ⟨fields,read,view⟩ := jsonArray array
  obtain ⟨actual,observed,items⟩ := arrayRepr source
  cases Result.ok.injEq.mp (read.symm.trans observed)
  rw [view] at items
  have input := readRelated items seventh (by rfl)
  have w := readRelated items second (by rfl)
  exact ⟨atomUnique (usizeWord capacity) w,matchesEmission slots input⟩

theorem expanded {pkg : StepPackage} {out : ExpandedPackage} (run : pkg.expand = .ok (.Ok out)) :
    bounded_depth.expand.StepPackage.plan_rows pkg = .ok (.Ok out.rows) ∧
    bounded_depth.layout.StepPackage.layout pkg = .ok (.Ok out.layout) ∧
    ∃ stored, out.package = .Owned stored ∧ stored.circuit = pkg.circuit ∧ stored.width = pkg.width := by
  unfold StepPackage.expand at run
  obtain ⟨r, assembled, run⟩ := returned run
  cases r with
  | Err e => simp at run
  | Ok data =>
    obtain ⟨rows, products, slots⟩ := data
    simp only [core.result.Result.Insts.CoreOpsTry.branch, bind_ok] at run
    obtain ⟨⟨_, _⟩, _, run⟩ := returned run
    obtain ⟨_, _, run⟩ := returned run
    obtain ⟨_, _, run⟩ := returned run
    obtain ⟨_, _, run⟩ := returned run
    cases Result.ok.injEq.mp run
    unfold StepPackage.compiled_rows at assembled
    obtain ⟨r, hrows, assembled⟩ := returned assembled
    obtain ⟨l, hlayout, assembled⟩ := returned assembled
    cases r <;> cases l <;> simp at assembled
    obtain ⟨_, _, assembled⟩ := returned assembled
    cases Result.ok.injEq.mp assembled
    exact ⟨hrows, hlayout, _, rfl, rfl, rfl⟩

theorem emittedSpans {v : Json} {pkg : StepPackage} {out : ExpandedPackage}
    {circuit next : Nat} {pieces : List NightstreamFPrime.Export.Generic.Pieces.Piece}
    {batches : List NightstreamFPrime.Circuit.WitnessBatch} {region : Nat × Nat × Nat × Nat × Nat}
    (parse : StepPackage.decode v = .ok (.Ok pkg))
    (source : Represents v (NightstreamFPrime.Export.BoundedDepth.StepPackage.Package.format.encode
      (NightstreamFPrime.Export.BoundedDepth.StepPackage.packageOf circuit 320 pieces next (2^24) batches region)))
    (built : pkg.expand = .ok (.Ok out))
    (room : NightstreamFPrime.Export.BoundedDepth.SlotRuns.runsSize
      (NightstreamFPrime.Export.Generic.CircuitRelation.sboxStart pieces next)
      (NightstreamFPrime.Export.BoundedDepth.StepPackage.packagePieces pieces next) ≤ 2^24)
    (column : Nat) :
    NativeSlotRuns.spanAt ⟨out.layout.spans.starts.val,out.layout.spans.widths.val,out.layout.width⟩ column =
      NightstreamFPrime.Export.Generic.PackageRows.span (NightstreamFPrime.Export.Generic.SlotLayout.runSlots (2^24)
        (NightstreamFPrime.Export.BoundedDepth.StepPackage.slotRuns 320 pieces next batches)) column := by
  obtain ⟨width,runs⟩ := inputs parse source
  exact NativeSlotRuns.referenceSpans (expanded built).2.1 width runs room column

end Nightstream.SlotDecoding
