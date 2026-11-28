import PieceArithmetic

open Aeneas Aeneas.Std Result compiler_packages nightstream_fprime bounded_depth CompressionTrace
open NightstreamFPrime NightstreamFPrime.Spec NightstreamFPrime.Circuit NightstreamFPrime.Export
open NightstreamFPrime.Export.Package NightstreamFPrime.Export.Generic.Pieces
open Nightstream.ReferencePackage Nightstream.SlotDecoding

namespace Nightstream.PieceDecoding

attribute [local simp] core.result.Result.Insts.CoreOpsTry.branch
  core.result.Result.Insts.CoreOpsTry_traitFromResidualResult.from_residual

theorem tagged {v : Json} {s : Slice Json} {loc : Str} {tag : U64} {args : List Codec.Value}
    (source : Represents v (.array (.atom tag.val :: args))) (read : package.json.array v loc = .ok (.Ok s)) :
    core.slice.Slice.is_empty s = .ok false ∧ s.len.val = args.length + 1 ∧
    List.Forall₂ Represents s.val (.atom tag.val :: args) ∧
    ∃ head, s.index_usize 0#usize = .ok head ∧ head.as_u64 = .ok (some tag) := by
  have items := arrayItems source read
  have n := items.length_eq
  have pos : 0 < s.val.length := by simp at n; omega
  let head := s.val[0]'pos
  have get : s.index_usize 0#usize = .ok head := by
    unfold Slice.index_usize
    simp [List.getElem?_eq_getElem pos, head]
  have isTag := fieldAt items get (by rfl : (.atom tag.val :: args)[(0#usize).val]? = some (.atom tag.val))
  refine ⟨?_, n, items, head, get, ?_⟩
  · simp [core.slice.Slice.is_empty, show s.length ≠ 0 from Nat.ne_of_gt pos]
  · generalize eq : Codec.Value.atom tag.val = node at isTag
    cases isTag with
    | atom see =>
      have words := Codec.Value.atom.inj eq
      rwa [UScalar.eq_of_val_eq words]
    | array => cases eq

theorem constantDecoded (e : Expr) {v : Json} {k : Option U64}
    (source : Represents v (exprFormat.encode e)) (h : constant_node v = .ok (.Ok k)) :
    k.map UScalar.val = (constant? e).map Fin.val := by
  unfold constant_node at h
  obtain ⟨s,read,h⟩ := okBind h (by intro _; simp)
  simp only [core.result.Result.Insts.CoreOpsTry.branch,bind_ok] at h
  cases e with
  | var col =>
    obtain ⟨_,n,_,tag,get,see⟩ := tagged (tag := 0#u64) source read
    have len : s.len = 2#usize := UScalar.eq_of_val_eq n
    simp [len, get, see] at h
    change Result.ok (core.result.Result.Ok none : core.result.Result (Option U64) package.PackageError) = _ at h
    cases Result.ok.injEq.mp h
    rfl
  | const f =>
    obtain ⟨_,n,items,tag,get,see⟩ := tagged (tag := 1#u64) source read
    have len : s.len = 2#usize := UScalar.eq_of_val_eq n
    simp [len,get,see] at h
    obtain ⟨_, index, h⟩ := returned h
    obtain ⟨w, value, h⟩ := okBind h (by intro _; simp)
    simp only [bind_ok] at h
    cases Result.ok.injEq.mp h
    exact congrArg some (fieldWord (fieldAt items index rfl) value)
  | add l r =>
    obtain ⟨_,n,_⟩ := tagged (tag := 2#u64) source read
    have len : s.len = 3#usize := UScalar.eq_of_val_eq n
    simp [len] at h
    subst k; rfl
  | mul l r =>
    obtain ⟨_,n,_⟩ := tagged (tag := 3#u64) source read
    have len : s.len = 3#usize := UScalar.eq_of_val_eq n
    simp [len] at h
    subst k; rfl

theorem laneDecoded (e : Expr) {v : Json} {out : Linear}
    (source : Represents v (exprFormat.encode e)) (h : decode_linear v = .ok (.Ok out)) :
    linear? e = some (sparse out) ∧ out.constant.val < fieldModulus := by
  induction e generalizing v out with
  | var col =>
    unfold decode_linear at h
    obtain ⟨s,read,h⟩ := okBind h (by intro _; simp)
    simp only [core.result.Result.Insts.CoreOpsTry.branch,bind_ok] at h
    obtain ⟨empty,n,items,tag,get,see⟩ := tagged (tag := 0#u64) source read
    have len : s.len.val = 2 := n
    simp only [empty,get,see,core.option.Option.ok_or,bind_ok,
      Bool.false_eq_true,↓reduceIte,len] at h
    have zero : neo_math.field.Fq.new 0#u64 = .ok 0#u64 := by
      unfold neo_math.field.Fq.new neo_math.field.Q neo_params.nightstream_p64_k14.Q
      rfl
    obtain ⟨_,initial,h⟩ := returned h
    rw [zero,Result.ok.injEq] at initial
    subst_vars
    obtain ⟨_,index,h⟩ := returned h
    obtain ⟨col',width,h⟩ := okBind h (by intro _; simp)
    simp only [bind_ok] at h
    have eq := atomUnique (usizeWord width) (fieldAt items index rfl)
    have one : neo_math.field.Fq.new 1#u64 = .ok 1#u64 := by
      unfold neo_math.field.Fq.new neo_math.field.Q neo_params.nightstream_p64_k14.Q
      rfl
    simp only [one,bind_ok] at h
    obtain ⟨terms,pushed,h⟩ := returned h
    cases Result.ok.injEq.mp h
    constructor
    · simp [sparse,termValue,linear?,pushValue pushed,alloc.vec.Vec.new,alloc.vec.Vec.from_val,eq]
    · exact (by decide : 0 < fieldModulus)
  | const f =>
    unfold decode_linear at h
    obtain ⟨s,read,h⟩ := okBind h (by intro _; simp)
    simp only [core.result.Result.Insts.CoreOpsTry.branch,bind_ok] at h
    obtain ⟨empty,n,items,tag,get,see⟩ := tagged (tag := 1#u64) source read
    have len : s.len.val = 2 := n
    simp only [empty,get,see,core.option.Option.ok_or,bind_ok,
      Bool.false_eq_true,↓reduceIte,len] at h
    obtain ⟨_,index,h⟩ := returned h
    obtain ⟨constant,value,h⟩ := okBind h (by intro _; simp)
    simp only [bind_ok] at h
    cases Result.ok.injEq.mp h
    have eq := fieldWord (fieldAt items index rfl) value
    exact ⟨by simp [linear?, sparse,eq,alloc.vec.Vec.new,alloc.vec.Vec.from_val],eq ▸ f.isLt⟩
  | add l r ihl ihr =>
    unfold decode_linear at h
    obtain ⟨s,read,h⟩ := okBind h (by intro _; simp)
    simp only [core.result.Result.Insts.CoreOpsTry.branch,bind_ok] at h
    obtain ⟨empty,n,items,tag,get,see⟩ := tagged (tag := 2#u64) source read
    have len : s.len.val = 3 := n
    simp only [empty,get,see,core.option.Option.ok_or,bind_ok,
      Bool.false_eq_true,↓reduceIte,len] at h
    obtain ⟨_,first,h⟩ := returned h
    obtain ⟨left,rl,h⟩ := okBind h (by intro _; simp)
    simp only [bind_ok] at h
    obtain ⟨_,second,h⟩ := returned h
    obtain ⟨right,rr,h⟩ := okBind h (by intro _; simp)
    simp only [bind_ok] at h
    obtain ⟨_,sum,h⟩ := returned h
    cases Result.ok.injEq.mp h
    obtain ⟨vl,cl⟩ := ihl (fieldAt items first rfl) rl
    obtain ⟨vr,cr⟩ := ihr (fieldAt items second rfl) rr
    obtain ⟨eq,canonical⟩ := added cl cr sum
    exact ⟨by simp [linear?,vl,vr,eq],canonical⟩
  | mul l r ihl ihr =>
    unfold decode_linear at h
    obtain ⟨s,read,h⟩ := okBind h (by intro _; simp)
    simp only [core.result.Result.Insts.CoreOpsTry.branch,bind_ok] at h
    obtain ⟨empty,n,items,tag,get,see⟩ := tagged (tag := 3#u64) source read
    have len : s.len.val = 3 := n
    simp only [empty,get,see,core.option.Option.ok_or,bind_ok,
      Bool.false_eq_true,↓reduceIte,len] at h
    obtain ⟨_,first,h⟩ := returned h
    obtain ⟨fl,kl,h⟩ := okBind h (by intro _; simp)
    simp only [bind_ok] at h
    obtain ⟨_,second,h⟩ := returned h
    obtain ⟨fr,kr,h⟩ := okBind h (by intro _; simp)
    simp only [bind_ok] at h
    have leftSource := fieldAt items first (by rfl : _ = some (exprFormat.encode l))
    have rightSource := fieldAt items second (by rfl : _ = some (exprFormat.encode r))
    have leftK := constantDecoded l leftSource kl
    have rightK := constantDecoded r rightSource kr
    cases fl with
    | some factor =>
      cases el : constant? l with
      | none => simp [el] at leftK
      | some f =>
        simp [el] at leftK
        obtain ⟨a,rr,h⟩ := okBind h (by intro _; simp)
        simp only [bind_ok] at h
        obtain ⟨_,prod,h⟩ := returned h
        cases Result.ok.injEq.mp h
        obtain ⟨vr,_⟩ := ihr rightSource rr
        obtain ⟨eq,canonical⟩ := scaled f leftK prod
        exact ⟨by simp [linear?,el,vr,eq],canonical⟩
    | none =>
      cases el : constant? l with
      | some f => simp [el] at leftK
      | none =>
        cases fr with
        | none => cases Result.ok.injEq.mp h
        | some factor =>
          cases er : constant? r with
          | none => simp [er] at rightK
          | some f =>
            simp [er] at rightK
            obtain ⟨a,rl,h⟩ := okBind h (by intro _; simp)
            simp only [bind_ok] at h
            obtain ⟨_,prod,h⟩ := returned h
            cases Result.ok.injEq.mp h
            obtain ⟨vl,_⟩ := ihl leftSource rl
            obtain ⟨eq,canonical⟩ := scaled f rightK prod
            exact ⟨by simp [linear?,el,er,vl,eq],canonical⟩

end Nightstream.PieceDecoding
