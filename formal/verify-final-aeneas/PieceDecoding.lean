import SlotDecoding

open Aeneas Aeneas.Std Result compiler_packages nightstream_fprime bounded_depth CompressionTrace
open NightstreamFPrime NightstreamFPrime.Export Nightstream.ReferencePackage Nightstream.SlotDecoding
open NightstreamFPrime.Export.BoundedDepth.StepPackage

namespace Nightstream.PieceDecoding

attribute [local simp] core.result.Result.Insts.CoreOpsTry.branch
  core.result.Result.Insts.CoreOpsTry_traitFromResidualResult.from_residual

theorem arrayItems {v : Json} {xs : Slice Json} {ys : List Codec.Value} {loc : Str}
    (repr : Represents v (.array ys)) (read : package.json.array v loc = .ok (.Ok xs)) :
    List.Forall₂ Represents xs.val ys := by
  obtain ⟨a, observe, items⟩ := arrayRepr repr
  obtain ⟨b, obs, eq⟩ := jsonArray read
  cases Result.ok.injEq.mp (observe.symm.trans obs)
  rwa [← eq]

private theorem exactItems {v : Json} {xs : Slice Json} {ys : List Codec.Value} {loc : Str} {n : Usize}
    (repr : Represents v (.array ys)) (read : package.json.exact_array v n loc = .ok (.Ok xs)) :
    List.Forall₂ Represents xs.val ys := by
  unfold package.json.exact_array at read
  obtain ⟨a, ha, read⟩ := okBind read (by intro e; simp)
  simp only [core.result.Result.Insts.CoreOpsTry.branch, bind_ok] at read
  split at read
  · cases Result.ok.injEq.mp read
  · cases Result.ok.injEq.mp read; exact arrayItems repr ha

theorem fieldAt {xs : Slice Json} {ys : List Codec.Value} {i : Usize} {v : Json} {y : Codec.Value}
    (items : List.Forall₂ Represents xs.val ys) (read : xs.index_usize i = .ok v)
    (entry : ys[i.val]? = some y) : Represents v y :=
  readRelated items (readAt read) entry


open NightstreamFPrime.Spec NightstreamFPrime.Layout

theorem fieldWord {v : Json} {w : U64} {loc : Str} {f : F}
    (source : Represents v (fieldFormat.encode f)) (read : field v loc = .ok (.Ok w)) : w.val = f.val := by
  unfold field at read
  obtain ⟨n, see, read⟩ := returned read
  cases n with
  | none => simp [core.option.Option.ok_or] at read
  | some u =>
    simp only [core.option.Option.ok_or, bind_ok, core.result.Result.Insts.CoreOpsTry.branch] at read
    split at read
    · cases Result.ok.injEq.mp read
    next small =>
      simp only [neo_math.field.Fq.new, ite_eq_right small, bind_ok] at read
      cases Result.ok.injEq.mp read
      exact atomUnique (.atom see) source

abbrev TermMatches (rust : Usize × U64) (term : Nat × F) : Prop :=
  rust.1.val = term.1 ∧ rust.2.val = term.2.val

private theorem termDecoded {v : Json} {r : Usize × U64} {t : Nat × F}
    (source : Represents v ((Codec.pair Codec.nat fieldFormat).encode t))
    (read : decode_term v = .ok (.Ok r)) : TermMatches r t := by
  unfold decode_term at read
  obtain ⟨s, fields, read⟩ := okBind read (by intro e; simp)
  simp only [core.result.Result.Insts.CoreOpsTry.branch, bind_ok] at read
  obtain ⟨_, atCol, read⟩ := returned read
  obtain ⟨_, col, read⟩ := okBind read (by intro e; simp)
  simp only [bind_ok] at read
  obtain ⟨_, atCoeff, read⟩ := returned read
  obtain ⟨_, coeff, read⟩ := okBind read (by intro e; simp)
  simp only [bind_ok] at read
  cases Result.ok.injEq.mp read
  have items := exactItems source fields
  exact ⟨atomUnique (usizeWord col) (fieldAt items atCol rfl), fieldWord (fieldAt items atCoeff rfl) coeff⟩

private theorem walk {α : Type} (d : PackageItem α) (items : Slice Json) (done out : alloc.vec.Vec α) (i : Usize)
    (inBounds : i.val ≤ items.val.length)
    (h : decode_list_loop d items done i = .ok (out,none)) :
    ∃ rs, out.val = done.val ++ rs ∧
      List.Forall₂ (fun v x => d.decode v = .ok (.Ok x)) (items.val.drop i.val) rs := by
  unfold decode_list_loop loop at h
  obtain ⟨_,step,tail⟩ := returned h
  unfold decode_list_loop.body at step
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
      obtain ⟨rs,final,agree⟩ := walk d items done' out (i.wrapping_add 1#usize)
        (by rw [inc]; omega) tail
      rw [inc] at agree
      have indexed := readAt read
      rw [List.getElem?_eq_getElem lt, Option.some.injEq] at indexed
      refine ⟨r::rs,?_,?_⟩
      · rw [final,pushValue push, List.append_assoc]; rfl
      · rw [List.drop_eq_getElem_cons lt, indexed]
        exact .cons parse agree
termination_by items.val.length-i.val
decreasing_by rw [sliceNextIndex _ _ lt]; omega

theorem listDecoded {α β : Type} {d : PackageItem α} {loc : Str}
    {v : Json} {out : alloc.vec.Vec α} {ys : List β} {f : Codec.Format β} {r : α → β → Prop}
    (item : ∀ {v x y}, Represents v (f.encode y) → d.decode v = .ok (.Ok x) → r x y)
    (source : Represents v ((Codec.list f).encode ys)) (h : decode_list d v loc = .ok (.Ok out)) :
    List.Forall₂ r out.val ys := by
  unfold decode_list at h
  obtain ⟨items,read,h⟩ := okBind h (by intro e; simp)
  simp only [core.result.Result.Insts.CoreOpsTry.branch, bind_ok] at h
  obtain ⟨⟨last,err⟩, looped,h⟩ := returned h
  cases err with
  | some e => simp at h
  | none =>
    simp at h
    subst out
    obtain ⟨rs,final,parsed⟩ := walk d items _ last 0#usize (Nat.zero_le _) looped
    have represented := arrayItems source read
    simp only [alloc.vec.Vec.new, alloc.vec.Vec.from_val, List.nil_append] at final
    rw [final]
    change List.Forall₂ _ (items.val.drop 0) rs at parsed
    rw [List.drop_zero] at parsed
    generalize items.val = zs at represented parsed
    clear final looped read source
    induction parsed generalizing ys with
    | nil => cases ys <;> cases represented; exact .nil
    | cons head tails ih =>
      cases ys with
      | nil => cases represented
      | cons y rest =>
        cases represented with | cons rep more => exact .cons (item rep head) (ih more)

def CombinationMatches (rust : Linear) (c : R1CS.LinearCombination) : Prop :=
  rust.constant.val = c.constant.val ∧ List.Forall₂ TermMatches rust.terms.val c.terms

theorem combinationDecoded {v : Json} {c : R1CS.LinearCombination} {r : Linear}
    (source : Represents v (combinationFormat.encode c)) (read : decode_combination v = .ok (.Ok r)) :
    CombinationMatches r c := by
  unfold decode_combination at read
  obtain ⟨s, fs, read⟩ := okBind read (by intro e; simp)
  simp only [core.result.Result.Insts.CoreOpsTry.branch, bind_ok] at read
  obtain ⟨_, atConst, read⟩ := returned read
  obtain ⟨_, cnst, read⟩ := okBind read (by intro e; simp)
  simp only [bind_ok] at read
  obtain ⟨_, atTerms, read⟩ := returned read
  obtain ⟨_, terms, read⟩ := okBind read (by intro e; simp)
  simp only [bind_ok] at read
  cases Result.ok.injEq.mp read
  have items := exactItems source fs
  exact ⟨fieldWord (fieldAt items atConst rfl) cnst, listDecoded (fun h p => termDecoded h p)
    (fieldAt items atTerms rfl) terms⟩

def RowMatches (rust : bounded_depth.Row) (r : R1CS.Row) : Prop :=
  CombinationMatches rust.a r.a ∧ CombinationMatches rust.b r.b ∧ CombinationMatches rust.c r.c

theorem rowDecoded {v : Json} {r : R1CS.Row} {out : bounded_depth.Row}
    (source : Represents v (rowFormat.encode r)) (read : decode_row v = .ok (.Ok out)) :
    RowMatches out r := by
  unfold decode_row at read
  obtain ⟨s, fs, read⟩ := okBind read (by intro e; simp)
  simp only [core.result.Result.Insts.CoreOpsTry.branch, bind_ok] at read
  obtain ⟨_, first, read⟩ := returned read
  obtain ⟨_, a, read⟩ := okBind read (by intro e; simp)
  simp only [bind_ok] at read
  obtain ⟨_, second, read⟩ := returned read
  obtain ⟨_, b, read⟩ := okBind read (by intro e; simp)
  simp only [bind_ok] at read
  obtain ⟨_, third, read⟩ := returned read
  obtain ⟨_, c, read⟩ := okBind read (by intro e; simp)
  simp only [bind_ok] at read
  cases Result.ok.injEq.mp read
  have items := exactItems source fs
  exact ⟨combinationDecoded (fieldAt items first rfl) a, combinationDecoded (fieldAt items second rfl) b,
    combinationDecoded (fieldAt items third rfl) c⟩

end Nightstream.PieceDecoding
