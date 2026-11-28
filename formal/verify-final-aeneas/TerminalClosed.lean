import TerminalPublicWeight
import TerminalPadding

open Aeneas Aeneas.Std Result ControlFlow nightstream ns_compress CompressionTrace
open NightstreamFPrime.Spec NightstreamFPrime.Spec.Compression
open NightstreamFPrime.Export.BoundedDepth.OpeningRequestsRust
open scoped Production

noncomputable section
namespace Nightstream.TerminalClosed

private abbrev Native := p3_field.extension.binomial_extension.BinomialExtensionField
  neo_math.field.Fq neo_math.field.Fq 2#usize
private abbrev W := akita.requests.Word
private abbrev CE := neo_ccs.relations.CeClaim neo_ajtai.types.Commitment neo_math.field.Fq Native

def counts (ch : weights.Challenges) (rho : Slice Native) (cells : layout.Cells)
    (k k' : Usize) (v : K) : Prop :=
  match cells.table with
  | none => k' = k ∧ v = 0
  | some (bound, slice) => ∃ lam result, ch.lambda.val[k.val]? = some lam ∧
      weights.closed_counts slice bound lam ch rho = .ok (.Ok result) ∧
      k'.val = k.val + 1 ∧ v = decodeNative result

def witness (ch : weights.Challenges) (rho : Slice Native) (form : Aeneas.Std.Array Native 64#usize) (ce : CE)
    (cells : layout.Cells) (u : weights.Use) : K :=
  decodeNative u.coefficient * (TerminalPadding.padding form (u.point.val.map decodeNative) u.blocks.val
    (ce.r.val.map decodeNative) (decodeNative ch.omega) + decodeNative ch.omega ^ (19 + ce.eval_a.val.length) *
      ∑ j ∈ Finset.range ce.m_in.val, Lib.eqAt ((rho.val.take cells.witness.vars.val).map decodeNative) j *
        decodeNative ch.gamma ^ j)

def Row (st : Slice Statement) (shape : layout.Layout) (ch : weights.Challenges)
    (uses : weights.Uses) (rho : Slice Native) (i k k' : Usize) (v : K) : Prop :=
  ∃ s cells u ce count, st.val[i.val]? = some s ∧ shape.cells.val[i.val]? = some cells ∧
    uses.claims.val[i.val]? = some u ∧ Statement.impl.claim s = .ok ce ∧ counts ch rho cells k k' count ∧
    v = witness ch rho uses.form ce cells u + count

private theorem indexed {T : Type} {x : T} {s : Slice T} {i : Usize} (h : s.index_usize i = .ok x) :
    s.val[i.val]? = some x := by
  unfold Slice.index_usize at h
  cases ix : s.val[i.val]? <;> simp_all

private theorem took {s v : Slice Native} {n : Usize}
    (h : core.slice.index.Slice.index (core.slice.index.SliceIndexRangeToUsizeSlice Native)
      s ⟨n⟩ = .ok v) : v.val = s.val.take n.val := by
  change core.slice.index.SliceIndexRangeToUsizeSlice.index ⟨n⟩ s = _ at h
  unfold core.slice.index.SliceIndexRangeToUsizeSlice.index at h
  split at h
  · cases Result.ok.injEq.mp h
    simp [List.slice]
  · exact (fail_not_ok h).elim

private theorem vecIndexed {T : Type} {x : T} {s : alloc.vec.Vec T} {i : Usize}
    (h : s.index (core.slice.index.SliceIndexUsizeSlice T) i = .ok x) : s.val[i.val]? = some x := by
  rw [alloc.vec.Vec.index_slice_index] at h
  exact indexed (s := s.slice) h

private theorem exponent (n : Usize) :
    (U128.wrapping_add (U128.wrapping_add (UScalar.cast .U128 18#usize) 1#u128)
      (UScalar.cast .U128 n)).val = 19 + n.val := by
  have small : n.val < 2^64 := by
    have bound := n.hSize
    rw [UScalar.size_def, UScalarTy.Usize_numBits_eq] at bound
    rcases System.Platform.numBits_eq with bits | bits <;> rw [bits] at bound <;> omega
  rw [U128.wrapping_add_val_eq, U128.wrapping_add_val_eq, UScalar.cast_val_eq, UScalar.cast_val_eq]
  rw [show (18#usize).val = 18 by decide, show (1#u128).val = 1 by rfl, UScalar.size_def]
  change ((18 % 2^128 + 1) % 2^128 + n.val % 2^128) % 2^128 = 19 + n.val
  rw [Nat.mod_eq_of_lt (by decide : 18 < 2^128), Nat.mod_eq_of_lt (by decide : 18 + 1 < 2^128),
    Nat.mod_eq_of_lt (by omega : n.val < 2^128), Nat.mod_eq_of_lt (by omega)]

private theorem row {st : Slice Statement} {shape : layout.Layout} {ch : weights.Challenges}
    {uses : weights.Uses} {rho : Slice Native} {i k k' : Usize} {total out : W}
    (run : weights.closed_row st shape ch uses rho i k total = .ok (.Ok (out,k'))) :
    Row st shape ch uses rho i k k' (decode out - decode total) := by
  unfold weights.closed_row at run
  obtain ⟨s, hs, run⟩ := returned run
  obtain ⟨cells, hc, run⟩ := returned run
  obtain ⟨u, hu, run⟩ := returned run
  obtain ⟨ce, he, run⟩ := returned run
  simp only [coordinate_projection, bind_ok] at run
  obtain ⟨pad, hp, run⟩ := returned run
  obtain ⟨low, hl, run⟩ := returned run
  obtain ⟨pub, hv, run⟩ := returned run
  simp only [TerminalPadding.kappa, lift, bind_ok] at run
  obtain ⟨pw, hpow, run⟩ := returned run
  obtain ⟨v, hm, run⟩ := returned run
  obtain ⟨w, ha, run⟩ := returned run
  obtain ⟨t, ht, run⟩ := returned run
  obtain ⟨initial, hi, run⟩ := returned run
  have padEq := TerminalPadding.value hp
  have pubEq := TerminalPublicWeight.weight hv
  have lowEq := took hl
  have wit : decode initial = decode total + witness ch rho uses.form ce cells u := by
    rw [decode_word_add hi, decode_word_mul ht, decode_word_add ha, decode_word_mul hm,
      decode_word_pow hpow, exponent, padEq]
    change _ + decodeNative u.coefficient * (_ + _ * decodeNative pub) = _
    rw [pubEq, lowEq]
    simp only [witness, alloc.vec.Vec.deref, Slice.from_val, alloc.vec.Vec.len,
      show decode (coordinateWord ch.omega) = decodeNative ch.omega by rfl]
    rfl
  have cellIx : shape.cells.val[i.val]? = some cells := vecIndexed hc
  have useIx : uses.claims.val[i.val]? = some u := vecIndexed hu
  split at run
  next hnone =>
    obtain ⟨rfl, rfl⟩ := Prod.mk.inj (core.result.Result.Ok.inj (Result.ok.injEq.mp run))
    refine ⟨s, cells, u, ce, 0, indexed hs, cellIx, useIx, he, ?_, ?_⟩
    · simp [counts, hnone]
    · rw [wit]; ring
  next v hsome =>
    obtain ⟨bound, slice⟩ := v
    obtain ⟨lam, readLam, run⟩ := returned run
    obtain ⟨result, computed, run⟩ := returned run
    cases result with
    | Err err => simp [core.result.Result.Insts.CoreOpsTry.branch,
        core.result.Result.Insts.CoreOpsTry_traitFromResidualResult.from_residual,
        bind_ok] at run
    | Ok count =>
      simp only [core.result.Result.Insts.CoreOpsTry.branch, bind_ok] at run
      obtain ⟨w, added, run⟩ := returned run
      obtain ⟨rfl, rfl⟩ := Prod.mk.inj (core.result.Result.Ok.inj (Result.ok.injEq.mp run))
      have lamIx : ch.lambda.val[k.val]? = some lam := vecIndexed readLam
      obtain ⟨inside, _⟩ := List.getElem?_eq_some_iff.mp lamIx
      refine ⟨s, cells, u, ce, decodeNative count, indexed hs, cellIx, useIx, he, ?_, ?_⟩
      · simp only [counts, hsome]
        exact ⟨lam,count,lamIx,computed,sliceNextIndex ch.lambda.slice k inside,rfl⟩
      · rw [decode_word_add added, wit]
        change _ + _ + decodeNative count - _ = _
        ring

inductive Rows (st : Slice Statement) (shape : layout.Layout) (ch : weights.Challenges)
    (uses : weights.Uses) (rho : Slice Native) : ℕ → Usize → List K → Prop
  | stop {i k} (endOfRows : i = st.val.length ∨ i = shape.cells.val.length ∨ i = uses.claims.val.length) :
      Rows st shape ch uses rho i k []
  | step {i k k' v vs} (current : Row st shape ch uses rho i k k' v)
      (tail : Rows st shape ch uses rho (i.val + 1) k' vs) :
      Rows st shape ch uses rho i.val k (v :: vs)

private theorem accumulated {st : Slice Statement} {shape : layout.Layout} {ch : weights.Challenges}
    {uses : weights.Uses} {rho : Slice Native} (i k : Usize) (total : W) {out : Native}
    (run : weights.closed_sum st shape ch uses rho i k total = .ok (.Ok out)) :
    ∃ vs, Rows st shape ch uses rho i.val k vs ∧ decodeNative out = decode total + vs.sum := by
  rw [weights.closed_sum.eq_1] at run
  dsimp only at run
  split at run
  next done =>
    obtain ⟨_, conv, run⟩ := returned run
    cases core.result.Result.Ok.inj (Result.ok.injEq.mp run)
    exact ⟨[], .stop (.inl (congrArg UScalar.val done)), by simpa using decode_coordinate conv⟩
  next _ =>
    split at run
    next done =>
      obtain ⟨_, conv, run⟩ := returned run
      cases core.result.Result.Ok.inj (Result.ok.injEq.mp run)
      exact ⟨[], .stop (.inr (.inl (congrArg UScalar.val done))), by simpa using decode_coordinate conv⟩
    next _ =>
      split at run
      next done =>
        obtain ⟨_, conv, run⟩ := returned run
        cases core.result.Result.Ok.inj (Result.ok.injEq.mp run)
        exact ⟨[], .stop (.inr (.inr (congrArg UScalar.val done))), by simpa using decode_coordinate conv⟩
      next _ =>
        obtain ⟨result, called, run⟩ := returned run
        cases result with
        | Err err => simp [core.result.Result.Insts.CoreOpsTry.branch,
            core.result.Result.Insts.CoreOpsTry_traitFromResidualResult.from_residual,
            bind_ok] at run
        | Ok pair =>
          obtain ⟨next, k'⟩ := pair
          simp only [core.result.Result.Insts.CoreOpsTry.branch, bind_ok, lift] at run
          have current := row called
          obtain ⟨s, _, _, _, _, atI, _⟩ := current
          obtain ⟨room, _⟩ := List.getElem?_eq_some_iff.mp atI
          have adv := sliceNextIndex st i room
          have dec : st.val.length - (i.wrapping_add 1#usize).val < st.val.length - i.val := by omega
          obtain ⟨vs, tail, value⟩ := accumulated (i.wrapping_add 1#usize) k' next run
          rw [adv] at tail
          refine ⟨_, .step (row called) tail, ?_⟩
          rw [value, List.sum_cons]
          ring
termination_by st.val.length - i.val
decreasing_by exact dec

theorem of_success {st : Slice Statement} {shape : layout.Layout} {ch : weights.Challenges}
    {uses : weights.Uses} {rho : Slice Native} {out : Native}
    (run : weights.closed_part st shape ch uses rho = .ok (.Ok out)) :
    ∃ vs, Rows st shape ch uses rho 0 0#usize vs ∧ decodeNative out = vs.sum := by
  obtain ⟨vs, rows, total⟩ := accumulated 0#usize 0#usize akita.requests.Word.ZERO run
  exact ⟨vs, rows, by simpa only [show decode akita.requests.Word.ZERO = 0 by unfold akita.requests.Word.ZERO; rfl,
    zero_add] using total⟩

open Lean Elab Command in
run_cmd do
  let allowed := [``propext, ``Classical.choice, ``Quot.sound, ``PhysicalRows, ``neo_reductions.superneo_eval.opening_columns.OpeningColumns, ``alloc.rcs.arc.Arc]
  let deps ← liftCoreM <| collectAxioms ``of_success
  let extra := deps.toList.filter (!allowed.contains ·)
  unless extra.isEmpty do throwError m!"Unexpected assumptions in closed_part: {extra}"

end Nightstream.TerminalClosed
