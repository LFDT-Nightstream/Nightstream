import SumcheckPolynomial
import NightstreamFPrime.Lifecycle.RandomOracle.ByteWords

open Aeneas Aeneas.Std Result ControlFlow Error nightstream
open CompressionTrace (returned pushValue)
set_option maxHeartbeats 1000000
set_option maxRecDepth 2048
noncomputable section

open neo_transcript neo_transcript.poseidon2

namespace Nightstream.ReadCoin

abbrev TranscriptState := Poseidon2Transcript
abbrev Coin := FoldCoin

private theorem indexValue (a : Aeneas.Std.Array U64 16#usize) (i : Usize)
    (h : i.val < 16) : a.index_usize i = .ok a.val[i.val]! := by
  have inside : i.val < a.val.length := by simpa using h
  simp [Aeneas.Std.Array.index_usize, getElem?_pos a.val i.val inside, getElem!_pos a.val i.val inside]

def position : CoinSlot → Nat
  | .First => 0
  | .Second => 1
  | .Third => 2
  | .Fourth => 3
  | .Fifth => 4
  | .Sixth => 5

theorem position_bound (slot : CoinSlot) : position slot < 6 := by
  cases slot <;> decide

theorem read_coin_at_cursor (s : Poseidon2Transcript) (coin : FoldCoin) (post : Poseidon2Transcript)
    (accepted : s.read_coin_v1_2 = .ok (coin, post)) :
    s.absorbed = 0#usize ∧ coin.value.val =
      [s.st.val[2 * position s.coin_slot]!, s.st.val[2 * position s.coin_slot + 1]!] ∧
    coin.absorbed_zero_chunk = decide (position s.coin_slot = 5) ∧ post.absorbed = 0#usize ∧
    position post.coin_slot = (position s.coin_slot + 1) % 6 ∧
    (if position s.coin_slot = 5 then neo_ccs.crypto.poseidon2.permute_state s.st = .ok post.st
     else post.st = s.st) := by
  let pair : Usize := IScalar.hcast .Usize (read_discriminant s.coin_slot)
  have ph : pair.val = position s.coin_slot := by
    cases s with | mk st absorbed slot =>
      rcases System.Platform.numBits_eq with bits | bits <;> cases slot <;>
        simp [pair, position, IScalar.hcast_val_eq, read_discriminant, CoinSlot.read_discriminant,
          UScalarTy.Usize_numBits_eq, bits]
  have bounds := position_bound s.coin_slot
  let i := Usize.wrapping_mul 2#usize pair
  let j := Usize.wrapping_add i 1#usize
  have room : 16 < UScalar.size .Usize := by
    rw [UScalar.size_def, UScalarTy.Usize_numBits_eq]
    rcases System.Platform.numBits_eq with h | h <;> rw [h] <;> decide
  have ih : i.val = 2 * position s.coin_slot := by
    change (Usize.wrapping_mul 2#usize pair).val = _
    rw [Usize.wrapping_mul_val_eq, ph, Nat.mod_eq_of_lt (by change 2 * position s.coin_slot < _; omega)]
    rfl
  have jh : j.val = 2 * position s.coin_slot + 1 := by
    change (Usize.wrapping_add i 1#usize).val = _
    rw [Usize.wrapping_add_val_eq, ih, Nat.mod_eq_of_lt (by change 2 * position s.coin_slot + 1 < _; omega)]
    rfl
  have ih' := indexValue s.st i (by omega)
  have jh' := indexValue s.st j (by omega)
  unfold Poseidon2Transcript.read_coin_v1_2 at accepted
  split at accepted
  · rename_i framed
    simp only [lift, bind_ok] at accepted
    obtain ⟨a, ha, accepted⟩ := returned accepted
    obtain ⟨b, hb, accepted⟩ := returned accepted
    change s.st.index_usize i = .ok a at ha
    change s.st.index_usize j = .ok b at hb
    rw [ih', Result.ok.injEq, ih] at ha
    rw [jh', Result.ok.injEq, jh] at hb
    subst a b
    cases h : s.coin_slot <;> simp [h, CoinSlot.next, position] at accepted
    all_goals first
      | obtain ⟨rfl, rfl⟩ := accepted
        simp [framed, position]
      | obtain ⟨permuted, perm, ret⟩ := returned accepted
        obtain ⟨rfl, rfl⟩ := Prod.mk.inj (Result.ok.injEq.mp ret)
        unfold Poseidon2Transcript.permute at perm
        obtain ⟨st, permuted, ret⟩ := returned perm
        cases Result.ok.injEq.mp ret
        simp [framed, position, permuted]
  · obtain ⟨_, _, impossible⟩ := returned accepted
    simp at impossible

open Lean Elab Command in
run_cmd do
  let axioms ← liftCoreM <| collectAxioms ``read_coin_at_cursor
  let allowed := [``propext, ``Classical.choice, ``Quot.sound, ``neo_ccs.crypto.poseidon2.permute_state]
  let extra := axioms.toList.filter (fun decl => !allowed.contains decl)
  unless extra.isEmpty do throwError m!"Unexpected assumptions in the source draw proof: {extra}"

#print axioms read_coin_at_cursor

end Nightstream.ReadCoin

namespace Nightstream.ReadCoin

open Aeneas.Std NightstreamFPrime.Spec NightstreamFPrime.Lifecycle
open RandomOracle.Sponge

def fieldLane (x : U64) : F := Poseidon2.ofNat x.val

theorem returned_coin_eq_readK (s : TranscriptState) (coin : Coin) (post : TranscriptState)
    (accepted : s.read_coin_v1_2 = .ok (coin, post)) :
    coin.value.val.map fieldLane =
      serializeK (readK (slotOf (position s.coin_slot)) (s.st.val.map fieldLane)) := by
  have values := (read_coin_at_cursor s coin post accepted).2.1
  rw [values]
  have bounds : (position s.coin_slot) < 6 := position_bound _
  have lo : 2 * (position s.coin_slot) < s.st.val.length := by simpa using (by omega : 2 * (position s.coin_slot) < 16)
  have hi : 2 * (position s.coin_slot) + 1 < s.st.val.length := by simpa using (by omega : 2 * (position s.coin_slot) + 1 < 16)
  simp [serializeK, readK, slotOf, Nat.mod_eq_of_lt bounds, List.getD_eq_getElem?_getD,
    List.getElem?_eq_getElem lo, List.getElem?_eq_getElem hi, getElem!_pos s.st.val (2 * (position s.coin_slot)) lo,
    getElem!_pos s.st.val (2 * (position s.coin_slot) + 1) hi]

open Lean Elab Command in
run_cmd do
  let axioms ← liftCoreM <| collectAxioms ``returned_coin_eq_readK
  let allowed ← liftCoreM <| collectAxioms ``read_coin_at_cursor
  let extra := axioms.toList.filter (fun decl => !allowed.contains decl)
  unless extra.isEmpty do throwError m!"Unexpected assumptions in the source draw theorem: {extra}"

#print axioms returned_coin_eq_readK

end Nightstream.ReadCoin

namespace Nightstream.DrawLoops

open ns_compress

abbrev Transcript := neo_transcript.poseidon2.Poseidon2Transcript
abbrev Coordinate := p3_field.extension.binomial_extension.BinomialExtensionField neo_math.field.Fq neo_math.field.Fq 2#usize
abbrev Point := alloc.vec.Vec Coordinate

theorem rawChallenge (t : Transcript) (x : Coordinate) (post : Transcript)
    (h : transcript.challenge t = .ok (x, post)) :
    ∃ coin, t.read_coin_v1_2 = .ok (coin, post) ∧ x.value = coin.value := by
  unfold transcript.challenge at h
  obtain ⟨⟨coin, t'⟩, read, h⟩ := returned h
  obtain ⟨value, made, h⟩ := returned h
  obtain ⟨rfl, rfl⟩ := Prod.mk.inj (Result.ok.injEq.mp h)
  unfold p3_field.extension.binomial_extension.BinomialExtensionField.new at made
  obtain ⟨_, _, ret⟩ := returned made
  cases Result.ok.injEq.mp ret
  exact ⟨coin, read, rfl⟩

open Aeneas.Std NightstreamFPrime.Spec NightstreamFPrime.Lifecycle Nightstream.ReadCoin
open RandomOracle.Sponge

theorem challenge_eq_readK (t : Transcript) (x : Coordinate) (post : Transcript)
    (success : ns_compress.transcript.challenge t = .ok (x, post)) :
    x.value.val.map fieldLane = serializeK (readK (slotOf (position t.coin_slot)) (t.st.val.map fieldLane)) := by
  obtain ⟨coin, read, lanes⟩ := rawChallenge t x post success
  rw [lanes]
  exact returned_coin_eq_readK t coin post read


open NightstreamFPrime.Export.BoundedDepth.OpeningRequestsRust

def ExpectedDraw (t : Transcript) (x : Coordinate) (post : Transcript) : Prop :=
  transcript.challenge t = .ok (x, post) ∧
  decodeNative x = readK (slotOf (position t.coin_slot)) (t.st.val.map fieldLane)

theorem expectedDraw {t post : Transcript} {x : Coordinate} (h : transcript.challenge t = .ok (x, post)) :
    ExpectedDraw t x post := by
  refine ⟨h, serializeK_injective ?_⟩
  rw [← challenge_eq_readK _ _ _ h]
  change [fieldLane x.value.val[0]!, fieldLane x.value.val[1]!] = x.value.val.map fieldLane
  generalize hl : x.value.val = lanes
  have len : lanes.length = 2 := hl ▸ x.value.property
  match lanes with
  | [_, _] => rfl
  | [] | [_] | _ :: _ :: _ :: _ => simp at len

inductive Draws : Transcript → List Coordinate → Transcript → Prop where
  | nil (t) : Draws t [] t
  | cons {t t' final x xs} : ExpectedDraw t x t' →
      Draws t' xs final → Draws t (x :: xs) final

open NightstreamFPrime.Spec.Compression.Lib
open scoped NightstreamFPrime.Spec.FieldExtensionRing NightstreamFPrime.Spec.Compression.Production
open CompressionTrace (roundMessage)

inductive CheckedRounds {n : Usize} : Transcript → List (Aeneas.Std.Array Coordinate n) →
    List Coordinate → K → Transcript → K → Prop where
  | nil (t claim) : CheckedRounds t [] [] claim t claim
  | cons {t absorbed t' final r rs x xs claim last} :
      (coeffPoly (roundMessage r)).eval 0 + (coeffPoly (roundMessage r)).eval 1 = claim →
      transcript.absorb_extension t r.to_slice = .ok absorbed →
      ExpectedDraw absorbed x t' →
      CheckedRounds t' rs xs ((coeffPoly (roundMessage r)).eval (decodeNative x)) final last →
      CheckedRounds t (r :: rs) (x :: xs) claim final last

private theorem batchLoop (t : Transcript) (count : Usize) (p out : Point) (final : Transcript)
    (bound : p.val.length ≤ count.val)
    (h : transcript.challenges_loop t count p = .ok (out, final)) :
    ∃ xs, out.val = p.val ++ xs ∧ xs.length = count.val - p.val.length ∧ Draws t xs final := by
  unfold transcript.challenges_loop at h
  unfold loop at h
  obtain ⟨step, body, tail⟩ := returned h
  unfold transcript.challenges_loop.body at body
  dsimp only at body
  split at body
  next guard =>
    obtain ⟨⟨x, t'⟩, draw, body⟩ := returned body
    obtain ⟨p', pushed, body⟩ := returned body
    cases Result.ok.injEq.mp body
    have val' := pushValue pushed
    have len' : p'.val.length = p.val.length + 1 := by simp [val']
    change p.val.length < count.val at guard
    obtain ⟨xs, same, len, draws⟩ := batchLoop t' count p' out final (by omega) tail
    refine ⟨x :: xs, ?_, ?_, .cons (expectedDraw draw) draws⟩
    · simp [same, val']
    · simp; omega
  next guard =>
    cases Result.ok.injEq.mp body
    obtain ⟨rfl, rfl⟩ := Prod.mk.inj (Result.ok.injEq.mp tail)
    change ¬ p.val.length < count.val at guard
    exact ⟨[], by simp, by simp; omega, .nil _⟩
termination_by count.val - p.val.length

theorem batch (t : Transcript) (count : Usize) (p : Point) (final : Transcript)
    (h : transcript.challenges t count = .ok (p, final)) :
    p.val.length = count.val ∧ Draws t p.val final := by
  obtain ⟨xs, same, len, draws⟩ := batchLoop t count (alloc.vec.Vec.with_capacity Coordinate count) p final (by exact Nat.zero_le _) h
  simp [alloc.vec.Vec.with_capacity] at same len
  exact same ▸ ⟨len, draws⟩

private theorem roundLoop {n : Usize} (t : Transcript) (rounds : Slice (Aeneas.Std.Array Coordinate n))
    (c : Coordinate) (p : Point) (final : Transcript) (last : Coordinate) (out : Point)
    (full : out.val.length = rounds.val.length)
    (h : sumcheck.verify_loop t rounds c p = .ok (final, last, out)) :
    ∃ xs, out.val = p.val ++ xs ∧
      CheckedRounds t (rounds.val.drop p.val.length) xs (decodeNative c) final (decodeNative last) := by
  unfold sumcheck.verify_loop at h
  unfold loop at h
  obtain ⟨step, body, tail⟩ := returned h
  unfold sumcheck.verify_loop.body at body
  dsimp only at body
  split at body
  next guard =>
    change p.val.length < rounds.val.length at guard
    obtain ⟨r, index, body⟩ := returned body
    obtain ⟨yes, agreed, body⟩ := returned body
    cases yes with
    | false =>
      cases Result.ok.injEq.mp body
      obtain ⟨rfl, pair⟩ := Prod.mk.inj (Result.ok.injEq.mp tail)
      obtain ⟨rfl, rfl⟩ := Prod.mk.inj pair
      omega
    | true =>
      simp only [↓reduceIte, lift, bind_ok] at body
      obtain ⟨absorbed, absorb, body⟩ := returned body
      obtain ⟨⟨x, t'⟩, draw, body⟩ := returned body
      obtain ⟨c', eval, body⟩ := returned body
      obtain ⟨p', pushed, body⟩ := returned body
      cases Result.ok.injEq.mp body
      have rv := Slice.index_usize_spec rounds p.len guard
      rw [index] at rv
      have rEq : r = rounds.val[p.val.length] := by simpa only [WP.spec_ok, alloc.vec.Vec.len_val] using rv
      have val' := pushValue pushed
      have len' : p'.val.length = p.val.length + 1 := by simp [val']
      obtain ⟨xs, same, draws⟩ := roundLoop t' rounds c' p' final last out full tail
      refine ⟨x :: xs, by simp [same, val'], ?_⟩
      rw [List.drop_eq_getElem_cons guard, ← rEq]
      apply CheckedRounds.cons (CompressionTrace.agrees_check r c agreed) absorb (expectedDraw draw)
      rw [CompressionTrace.evaluate_claim r x c' eval]
      exact len' ▸ draws
  next guard =>
    cases Result.ok.injEq.mp body
    obtain ⟨rfl, pair⟩ := Prod.mk.inj (Result.ok.injEq.mp tail)
    obtain ⟨rfl, rfl⟩ := Prod.mk.inj pair
    refine ⟨[], by simp, ?_⟩
    rw [full, List.drop_length]
    exact .nil _ _
termination_by rounds.val.length - p.val.length

theorem checkedRounds {n : Usize} (t : Transcript) (rounds : Slice (Aeneas.Std.Array Coordinate n))
    (c : Coordinate) (final : Transcript) (last : Coordinate) (out : Point)
    (h : sumcheck.verify t rounds c = .ok (.Ok (out, last), final)) :
    CheckedRounds t rounds.val out.val (decodeNative c) final (decodeNative last) := by
  unfold sumcheck.verify at h
  obtain ⟨⟨post, claim, p⟩, lp, h⟩ := returned h
  change ((if p.len = rounds.len then ok (core.result.Result.Ok (p, claim), false)
    else ok (core.result.Result.Err _, true)) >>= _) = _ at h
  by_cases guard : p.len = rounds.len
  · simp only [guard, ↓reduceIte, Bind.bind, bind_ok] at h
    change ok (core.result.Result.Ok (p, claim), post) = _ at h
    obtain ⟨⟨rfl, rfl⟩, rfl⟩ := (by simpa only [Result.ok.injEq, Prod.mk.injEq, core.result.Result.Ok.injEq] using h : (p = out ∧ claim = last) ∧ post = final)
    have full : p.val.length = rounds.val.length := congrArg UScalar.val guard
    obtain ⟨xs, same, draws⟩ := roundLoop t rounds c _ post claim p full lp
    simp [alloc.vec.Vec.with_capacity] at same draws
    exact same ▸ draws
  · simp [guard] at h

open Lean Elab Command in
run_cmd do
  let allowed := [``propext, ``Classical.choice, ``Quot.sound]
  for thm in [``rawChallenge, ``expectedDraw, ``batch, ``checkedRounds] do
    let axs ← liftCoreM <| collectAxioms thm
    let extra := axs.toList.filter (fun decl => !allowed.contains decl)
    unless extra.isEmpty do throwError m!"Unexpected assumptions in {thm}: {extra}"

#print axioms rawChallenge
#print axioms batch
#print axioms checkedRounds

end Nightstream.DrawLoops

open Aeneas Aeneas.Std ns_compress
open NightstreamFPrime.Spec NightstreamFPrime.Lifecycle.RandomOracle.Sponge

namespace Nightstream.Frame

abbrev Coordinate := p3_field.extension.binomial_extension.BinomialExtensionField neo_math.field.Fq neo_math.field.Fq 2#usize

private theorem extensionLoop (xs : Slice Coordinate) (p : alloc.vec.Vec U64) (i : Usize) (out : alloc.vec.Vec U64)
    (h : transcript.absorb_extension_loop xs p i = .ok out) :
    out.val = p.val ++ (xs.val.drop i.val).flatMap (fun x => x.value.val) := by
  unfold transcript.absorb_extension_loop at h
  unfold loop at h
  obtain ⟨step, body, tail⟩ := returned h
  unfold transcript.absorb_extension_loop.body at body
  dsimp only at body
  split at body
  next guard =>
    change i.val < xs.val.length at guard
    obtain ⟨x, index, body⟩ := returned body
    have idx := Slice.index_usize_spec xs i guard
    rw [index] at idx
    have xEq : x = xs.val[i.val] := by simpa only [WP.spec_ok] using idx
    have sz := x.value.property
    obtain ⟨a, coeff, body⟩ := returned body
    simp [neo_math.field.coefficients, Std.Array.index_usize, sz] at coeff
    subst a
    simp [Std.Array.index_usize, lift] at body
    obtain ⟨p', hp, body⟩ := returned body
    obtain ⟨p'', hp', body⟩ := returned body
    cases Result.ok.injEq.mp body
    have iNext : (i.wrapping_add 1#usize).val = i.val + 1 := by
      rw [Usize.wrapping_add_val_eq, Nat.mod_eq_of_lt]
      · rfl
      · have lim := xs.property
        change i.val + 1 < UScalar.size .Usize
        have := UScalar.hSize xs.len
        change xs.val.length < _ at this
        omega
    have ih := extensionLoop xs p'' (i.wrapping_add 1#usize) out tail
    rw [ih, pushValue hp', pushValue hp, iNext, List.drop_eq_getElem_cons guard, ← xEq]
    simp [List.flatMap_cons]
    have xv : x.value.val = [x.value.val[0], x.value.val[1]] := by
      apply List.ext_getElem (by simp)
      intro n valid _
      have two : n < 2 := by simpa using valid
      interval_cases n <;> rfl
    exact congrArg (· ++ _) xv.symm
  next guard =>
    cases Result.ok.injEq.mp body
    cases Result.ok.injEq.mp tail
    change ¬i.val < xs.val.length at guard
    simp [List.drop_eq_nil_of_le (Nat.le_of_not_gt guard)]
termination_by xs.val.length - i.val
decreasing_by omega

theorem extension (t final : neo_transcript.poseidon2.Poseidon2Transcript) (xs : Slice Coordinate)
    (h : transcript.absorb_extension t xs = .ok final) :
    ∃ words : Slice U64, words.val = xs.val.flatMap (fun x => x.value.val) ∧ t.absorb_v1_2 words = .ok final := by
  unfold transcript.absorb_extension at h
  simp only [lift, Std.bind_ok] at h
  obtain ⟨p, run, absorbed⟩ := returned h
  have same := extensionLoop xs _ _ p run
  exact ⟨p.deref, by simpa [alloc.vec.Vec.deref, alloc.vec.Vec.with_capacity] using same, absorbed⟩

private theorem byteBound (x : U8) : x.val < 256 := by
  simpa [UScalar.size_def] using x.hSize

def byteValue (x : U8) : Fin 256 := ⟨x.val, byteBound _⟩

private def digits (bytes : List U8) := Nat.ofDigits 256 (bytes.map UScalar.val)

private theorem digitsSmall (bytes : List U8) (len : bytes.length ≤ 7) : digits bytes < 2^64 := by
  have bound := Nat.ofDigits_lt_base_pow_length (b := 256) (l := bytes.map UScalar.val) (by decide)
    (by simp only [List.mem_map]; rintro _ ⟨byte, _, rfl⟩; exact byteBound _)
  rw [List.length_map] at bound
  exact lt_of_lt_of_le bound (le_trans (Nat.pow_le_pow_right (by decide) len) (by decide))

private theorem packLoop (bytes : Slice U8) (remaining : Usize) (acc out : U64)
    (short : bytes.val.length ≤ 7) (bound : remaining.val ≤ bytes.val.length)
    (current : acc.val = digits (bytes.val.drop remaining.val))
    (h : transcript.pack_word_loop bytes remaining acc = .ok out) :
    out.val = digits bytes.val := by
  unfold transcript.pack_word_loop at h
  unfold loop at h
  obtain ⟨step, body, tail⟩ := returned h
  unfold transcript.pack_word_loop.body at body
  dsimp only at body
  split at body
  next guard =>
    change remaining.val > 0 at guard
    let n := remaining.wrapping_sub 1#usize
    have next : n.val + 1 = remaining.val := by
      change (remaining.wrapping_sub 1#usize).val + 1 = _
      rw [Usize.wrapping_sub_val_eq]
      have sz := remaining.hSize
      rw [show (1#usize).val = 1 by rfl,
        show remaining.val + (UScalar.size .Usize - 1) = (remaining.val - 1) + UScalar.size .Usize by omega,
        Nat.add_mod_right, Nat.mod_eq_of_lt (by omega)]
      omega
    have valid : n.val < bytes.val.length := by omega
    simp only [lift, Std.bind_ok] at body
    obtain ⟨byte, index, body⟩ := returned body
    have idx := Slice.index_usize_spec bytes n valid
    rw [index] at idx
    have byteEq : byte = bytes.val[n.val] := by simpa only [WP.spec_ok] using idx
    cases Result.ok.injEq.mp body
    apply packLoop bytes n _ out short (by omega) _ tail
    have dd : digits (bytes.val.drop n.val) = byte.val + 256 * acc.val := by
      rw [List.drop_eq_getElem_cons valid, next, byteEq, current]
      simp [digits, Nat.ofDigits_cons]
    have small := digitsSmall (bytes.val.drop n.val) (by simp; omega)
    rw [dd] at small ⊢
    simp only [U64.wrapping_add_val_eq, U64.wrapping_mul_val_eq, core.convert.num.FromU64U8.from_val_eq]
    rw [UScalar.size_def]
    change (acc.val * 256 % 2^64 + byte.val) % 2^64 = _
    rw [Nat.mod_eq_of_lt (by omega), Nat.mod_eq_of_lt (by omega)]
    omega
  next guard =>
    cases Result.ok.injEq.mp body
    cases Result.ok.injEq.mp tail
    change ¬remaining.val > 0 at guard
    simpa [Nat.eq_zero_of_not_pos guard] using current
termination_by remaining.val
decreasing_by
  change n.val < remaining.val
  omega

private theorem fieldNew (raw word : U64) (h : neo_math.field.Fq.new raw = .ok word) :
    Poseidon2.ofNat word.val = Poseidon2.ofNat raw.val := by
  have q : neo_math.field.Q.val = fieldModulus := by
    unfold neo_math.field.Q neo_params.nightstream_p64_k14.Q
    rfl
  unfold neo_math.field.Fq.new at h
  split at h
  next bound =>
    simp only [lift, Std.bind_ok, Result.ok.injEq] at h
    subst word
    apply Fin.ext
    change (raw.wrapping_sub neo_math.field.Q).val % fieldModulus = raw.val % fieldModulus
    have small := raw.hSize
    rw [UScalar.size_def] at small
    change raw.val < 2 ^ 64 at small
    change neo_math.field.Q.val ≤ raw.val at bound
    rw [U64.wrapping_sub_val_eq, UScalar.size_def, show UScalarTy.U64.numBits = 64 by rfl, q]
    rw [q] at bound
    unfold fieldModulus at *
    omega
  next gt => cases Result.ok.injEq.mp h; rfl

theorem pack (bytes : Slice U8) (word : U64) (short : bytes.val.length ≤ 7)
    (h : transcript.pack_word bytes = .ok word) :
    Poseidon2.ofNat word.val = packWord (bytes.val.map byteValue) := by
  unfold transcript.pack_word at h
  obtain ⟨raw, run, finish⟩ := returned h
  rw [fieldNew raw word finish, packLoop bytes bytes.len 0#u64 raw short (by exact Nat.le_refl _) _ run]
  · simp only [packWord, digits, List.map_map]
    rfl
  · simp [digits]

private theorem nonempty_words (bs : List (Fin 256)) (nonempty : bs ≠ []) :
    (byteWords bs).tail = packWord (bs.take 7) :: (byteWords (bs.drop 7)).tail := by
  have positive : 0 < bs.length := List.length_pos_iff.mpr nonempty
  have count : (bs.length + 6) / 7 = (((bs.drop 7).length + 6) / 7) + 1 := by
    simp
    omega
  simp only [byteWords, List.tail_cons]
  rw [count, List.range_succ_eq_map]
  simp [byteChunk, List.map_map, Function.comp_def, List.drop_drop, Nat.mul_add, Nat.add_comm]

def wordValue (x : U64) : F := Poseidon2.ofNat x.val

private theorem bytesLoop (words : alloc.vec.Vec U64) (remaining : Slice U8) (out : alloc.vec.Vec U64)
    (h : transcript.byte_words_loop words remaining = .ok out) :
    out.val.map wordValue = words.val.map wordValue ++ (byteWords (remaining.val.map byteValue)).tail := by
  unfold transcript.byte_words_loop at h
  unfold loop at h
  obtain ⟨step, body, tail⟩ := returned h
  unfold transcript.byte_words_loop.body at body
  simp only [core.slice.Slice.is_empty, Std.bind_ok, decide_eq_true_eq, lift] at body
  split at body
  next empty =>
    cases Result.ok.injEq.mp body
    cases Result.ok.injEq.mp tail
    have emp : remaining.val = [] := List.length_eq_zero_iff.mp empty
    simp [emp, byteWords]
  next active =>
    change remaining.val.length ≠ 0 at active
    let part := core.cmp.impls.OrdUsize.min remaining.len 7#usize
    have size : part.val = min remaining.val.length 7 := by
      simp [part, core.cmp.impls.OrdUsize.min]
      split <;> simp_all
      omega
    have le : part.val ≤ remaining.val.length := by omega
    obtain ⟨⟨chunk, rest⟩, splitAt, body⟩ := returned body
    have slices := core.slice.Slice.split_at.spec remaining part le
    rw [splitAt] at slices
    obtain ⟨len, restLen, chunks, rests⟩ := (by simpa using slices :
      chunk.val.length = part.val ∧ rest.val.length = remaining.val.length - part.val ∧
      chunk.val = remaining.val.take part.val ∧ rest.val = remaining.val.drop part.val)
    obtain ⟨word, packed, body⟩ := returned body
    obtain ⟨p', pushed, body⟩ := returned body
    cases Result.ok.injEq.mp body
    have packEq := pack chunk word (by omega) packed
    have ih := bytesLoop p' rest out tail
    have positive : remaining.val.map byteValue ≠ [] := by
      intro nil
      have := congrArg List.length nil
      simp [active] at this
    rw [ih, pushValue pushed, nonempty_words _ positive]
    simp only [List.map_append, List.map_cons, List.map_nil, List.append_assoc, List.cons_append, List.nil_append,
      wordValue, packEq, chunks, rests, size]
    by_cases small : remaining.val.length ≤ 7
    · have s : (remaining.val.map byteValue).length ≤ 7 := by simpa using small
      simp [min_eq_left small, List.take_of_length_le s, List.drop_eq_nil_of_le s]
    · simp [min_eq_right (by omega : 7 ≤ remaining.val.length)]
termination_by remaining.val.length
decreasing_by
  rw [restLen, size]
  omega

theorem byteWords_eq (bytes : Slice U8) (words : alloc.vec.Vec U64)
    (h : transcript.byte_words bytes = .ok words) :
    words.val.map wordValue = byteWords (bytes.val.map byteValue) := by
  unfold transcript.byte_words at h
  simp only [lift, Std.bind_ok] at h
  obtain ⟨size, hs, h⟩ := returned h
  obtain ⟨seed, pushed, h⟩ := returned h
  have head := pushValue pushed
  have wordsEq := bytesLoop _ _ _ h
  have count := fieldNew _ _ hs
  have le : bytes.len.val < 2^64 := by
    have b := bytes.len.hSize
    rw [UScalar.size_def, UScalarTy.Usize_numBits_eq] at b
    rcases System.Platform.numBits_eq with bits | bits <;> rw [bits] at b <;> omega
  have cast : (UScalar.cast .U64 bytes.len).val = bytes.val.length := by
    rw [UScalar.cast_val_eq, Nat.mod_eq_of_lt]
    · rfl
    · exact le
  rw [cast] at count
  simpa [head, wordValue, byteWords, count] using wordsEq

theorem absorbed_bytes (t final : neo_transcript.poseidon2.Poseidon2Transcript) (bytes : Slice U8)
    (h : transcript.absorb_bytes t bytes = .ok final) :
    ∃ words : Slice U64, words.val.map wordValue = byteWords (bytes.val.map byteValue) ∧
      t.absorb_v1_2 words = .ok final := by
  unfold transcript.absorb_bytes at h
  obtain ⟨p, run, absorbed⟩ := returned h
  exact ⟨p.deref, by simpa [alloc.vec.Vec.deref] using byteWords_eq bytes p run, absorbed⟩

open Lean Elab Command in
run_cmd do
  let allowed := [``propext, ``Classical.choice, ``Quot.sound, ``neo_transcript.poseidon2.Poseidon2Transcript,
    ``neo_transcript.poseidon2.Poseidon2Transcript.absorb_v1_2]
  for thm in [``byteWords_eq, ``extension, ``absorbed_bytes] do
    let axioms ← liftCoreM <| collectAxioms thm
    let extra := axioms.toList.filter (fun decl => !allowed.contains decl)
    unless extra.isEmpty do throwError m!"Unexpected assumptions in {thm}: {extra}"

#print axioms byteWords_eq
#print axioms extension
#print axioms absorbed_bytes
end Nightstream.Frame

open Aeneas Aeneas.Std ns_compress

namespace CompressionTrace

abbrev Sponge := neo_transcript.poseidon2.Poseidon2Transcript
abbrev Scalar := p3_field.extension.binomial_extension.BinomialExtensionField
  neo_math.field.Fq neo_math.field.Fq 2#usize

end CompressionTrace

open Aeneas Aeneas.Std ns_compress Nightstream.DrawLoops

namespace CompressionTrace

private theorem draws_append {start middle finish : Sponge} {xs ys : List Scalar}
    (first : Draws start xs middle) (last : Draws middle ys finish) : Draws start (xs ++ ys) finish := by
  induction first with
  | nil => exact last
  | cons head _ ih => exact .cons head (ih last)

theorem weight_draws (start finish : Sponge) (st : Slice Statement) (shape : layout.Layout)
    (tau : Array neo_math.field.Fq 4#usize) (ch : weights.Challenges)
    (h : challenges start st shape tau = .ok (ch, finish)) :
    ch.taus = tau ∧
    Draws start ([ch.omega, ch.delta, ch.gamma, ch.mu] ++ ch.psi.val ++
      ch.xi.val ++ ch.lambda.val ++ ch.beta.val) finish ∧
    ∃ n, ns_compress.statement_tables Statement.Insts.Ns_compressCheckClaim st = .ok n ∧ ch.xi.val.length = n.val ∧
      ch.lambda.val.length = n.val ∧ ch.beta.val.length = shape.table_witness_vars.val := by
  unfold challenges at h
  obtain ⟨n, hn, h⟩ := returned h
  obtain ⟨⟨w, _⟩, h₁, h⟩ := returned h
  obtain ⟨⟨d, _⟩, h₂, h⟩ := returned h
  obtain ⟨⟨g, _⟩, h₃, h⟩ := returned h
  obtain ⟨⟨m, _⟩, h₄, h⟩ := returned h
  obtain ⟨⟨a, _⟩, h₅, h⟩ := returned h
  obtain ⟨⟨b, _⟩, h₆, h⟩ := returned h
  obtain ⟨⟨c, _⟩, h₇, h⟩ := returned h
  obtain ⟨⟨d', _⟩, h₈, h⟩ := returned h
  obtain ⟨⟨xi, _⟩, hx, h⟩ := returned h
  obtain ⟨⟨lam, _⟩, hl, h⟩ := returned h
  obtain ⟨⟨beta, _⟩, hb, h⟩ := returned h
  cases Result.ok_injective h
  obtain ⟨lx, dx⟩ := batch _ _ _ _ hx
  obtain ⟨ll, dl⟩ := batch _ _ _ _ hl
  obtain ⟨lb, db⟩ := batch _ _ _ _ hb
  refine ⟨rfl, ?_, n, hn, lx, ll, lb⟩
  change Draws start (w :: d :: g :: m :: a :: b :: c :: d' :: ((xi.val ++ lam.val) ++ beta.val)) finish
  rw [List.append_assoc]
  exact .cons (expectedDraw h₁) (.cons (expectedDraw h₂) (.cons (expectedDraw h₃) (.cons (expectedDraw h₄) (.cons (expectedDraw h₅) (.cons (expectedDraw h₆) (.cons (expectedDraw h₇) (.cons (expectedDraw h₈)
    (draws_append dx (draws_append dl db)))))))))

open NightstreamFPrime.Lifecycle Nightstream.ReadCoin RandomOracle.Sponge

def expectedCoin (s : Sponge) := serializeK (readK (slotOf (position s.coin_slot)) (s.st.val.map fieldLane))

theorem lookup_draws (start finish : Sponge) (tau : Array neo_math.field.Fq 4#usize)
    (h : lookup_challenges start = .ok (tau, finish)) :
    ∃ first middle second, start.read_coin_v1_2 = .ok (first, middle) ∧
      middle.read_coin_v1_2 = .ok (second, finish) ∧ tau.val = first.value.val ++ second.value.val ∧
      tau.val.map fieldLane = expectedCoin start ++ expectedCoin middle := by
  unfold lookup_challenges at h
  obtain ⟨⟨first, mid⟩, ha, h⟩ := returned h
  obtain ⟨a, h₀, h⟩ := returned h
  obtain ⟨b, h₁, h⟩ := returned h
  obtain ⟨⟨second, last⟩, hb, h⟩ := returned h
  obtain ⟨c, h₂, h⟩ := returned h
  obtain ⟨d, h₃, h⟩ := returned h
  cases Result.ok_injective h
  refine ⟨first, mid, second, ha, hb, ?_⟩
  have pair {xs : Array neo_math.field.Fq 2#usize} {a b : neo_math.field.Fq}
      (ha : xs.index_usize 0#usize = .ok a) (hb : xs.index_usize 1#usize = .ok b) : xs.val = [a,b] := by
    have za := Array.index_usize_spec xs 0#usize (by simp)
    have zb := Array.index_usize_spec xs 1#usize (by simp)
    rw [ha, WP.spec_ok] at za
    rw [hb, WP.spec_ok] at zb
    apply List.ext_getElem (by simp)
    intro i hi _
    have bounds : i < 2 := by simpa using hi
    match i with
    | 0 => exact za.symm
    | 1 => exact zb.symm
    | n + 2 => omega
  have lanes : (Array.make 4#usize [a,b,c,d]).val = first.value.val ++ second.value.val := by
    rw [pair h₀ h₁, pair h₂ h₃]
    rfl
  exact ⟨lanes, by rw [lanes, List.map_append, returned_coin_eq_readK _ _ _ ha, returned_coin_eq_readK _ _ _ hb]; rfl⟩

end CompressionTrace

open Aeneas Aeneas.Std ns_compress Nightstream.DrawLoops

namespace CompressionTrace

open NightstreamFPrime.Export.BoundedDepth.OpeningRequestsRust (decodeNative)

def oneValue (x : Scalar) := Array.to_slice (Array.make 1#usize [x])

def EvaluationTrace (start finish : Sponge) (vk : key.VerificationKey)
    (st : Slice Statement) (p : Proof) (shape : layout.Layout) (e : verifier.Evaluations) : Prop :=
  ∃ s₁ s₂ s₃ s₄ s₅ s₆ s₇ s₈ s₉ s₁₀ s₁₁ tau initial,
    absorb_statements start vk st = .ok s₁ ∧
    transcript.absorb_bytes s₁ (alloc.vec.Vec.deref p.witness_commitment) = .ok s₂ ∧
    lookup_challenges s₂ = .ok (tau, s₃) ∧
    transcript.absorb_bytes s₃ (alloc.vec.Vec.deref p.inverse_commitment) = .ok s₄ ∧
    challenges s₄ st shape tau = .ok (e.challenges, s₅) ∧
    key.row_point e.challenges.omega = .ok (.Ok (e.row_point, e.scale)) ∧
    claimed_sum st e.challenges = .ok initial ∧
    sumcheck.verify s₅ (alloc.vec.Vec.deref p.rounds) initial = .ok (.Ok (e.rho, e.value), s₆) ∧
    transcript.absorb_extension s₆ (oneValue p.witness_value) = .ok s₇ ∧
    transcript.absorb_extension s₇ (Array.to_slice p.inverse_values) = .ok s₈ ∧
    transcript.absorb_extension s₈ (oneValue p.key_part) = .ok s₉ ∧
    transcript.challenges s₉ 2#usize = .ok (e.column, s₁₀) ∧
    sumcheck.verify s₁₀ (alloc.vec.Vec.deref p.key_rounds) p.key_part =
      .ok (.Ok (e.key_point, e.key_claim), s₁₁) ∧
    transcript.absorb_extension s₁₁ (oneValue p.key_polynomial_value) = .ok finish ∧
    (∃ first middle second, s₂.read_coin_v1_2 = .ok (first, middle) ∧
      middle.read_coin_v1_2 = .ok (second, s₃) ∧ tau.val = first.value.val ++ second.value.val ∧
      tau.val.map Nightstream.ReadCoin.fieldLane = expectedCoin s₂ ++ expectedCoin middle) ∧
    e.challenges.taus = tau ∧
    Draws s₄ ([e.challenges.omega, e.challenges.delta, e.challenges.gamma, e.challenges.mu] ++
      e.challenges.psi.val ++ e.challenges.xi.val ++ e.challenges.lambda.val ++ e.challenges.beta.val) s₅ ∧
    CheckedRounds s₅ p.rounds.val e.rho.val (decodeNative initial) s₆ (decodeNative e.value) ∧
    e.column.val.length = 2 ∧ Draws s₉ e.column.val s₁₀ ∧
    CheckedRounds s₁₀ p.key_rounds.val e.key_point.val (decodeNative p.key_part) s₁₁ (decodeNative e.key_claim) ∧
    ∃ n, ns_compress.statement_tables Statement.Insts.Ns_compressCheckClaim st = .ok n ∧ e.challenges.xi.val.length = n.val ∧
      e.challenges.lambda.val.length = n.val ∧ e.challenges.beta.val.length = shape.table_witness_vars.val

theorem read_evaluations_trace (start finish : Sponge) (vk : key.VerificationKey)
    (st : Slice Statement) (p : Proof) (shape : layout.Layout) (e : verifier.Evaluations)
    (h : verifier.read_evaluations start vk st p shape = .ok (.Ok e, finish)) :
    EvaluationTrace start finish vk st p shape e := by
  unfold verifier.read_evaluations at h
  dsimp only at h
  split at h
  · cases Result.ok_injective h
  obtain ⟨_, _, h⟩ := returned h
  obtain ⟨_, _, h⟩ := returned h
  simp only [lift, bind_ok] at h
  split at h
  · cases Result.ok_injective h
  obtain ⟨s₁, ha, h⟩ := returned h
  obtain ⟨s₂, hb, h⟩ := returned h
  obtain ⟨⟨tau, s₃⟩, hc, h⟩ := returned h
  obtain ⟨s₄, hd, h⟩ := returned h
  obtain ⟨⟨ch, s₅⟩, he, h⟩ := returned h
  obtain ⟨row, hf, h⟩ := returned h
  cases row with
  | Err err => simp [core.result.Result.Insts.CoreOpsTry.branch,
      core.result.Result.Insts.CoreOpsTry_traitFromResidualResult.from_residual] at h
  | Ok pair =>
    rcases pair with ⟨row, scale⟩
    simp only [core.result.Result.Insts.CoreOpsTry.branch, bind_ok] at h
    obtain ⟨initial, hg, h⟩ := returned h
    obtain ⟨⟨rr, s₆⟩, hh, h⟩ := returned h
    cases rr with
    | Err err => simp [core.result.Result.Insts.CoreOpsTry_traitFromResidualResult.from_residual] at h
    | Ok pair =>
      rcases pair with ⟨rho, value⟩
      change (Std.bind (ok _) _) = _ at h
      rw [Std.bind_ok] at h
      obtain ⟨s₇, hi, h⟩ := returned h
      obtain ⟨s₈, hj, h⟩ := returned h
      obtain ⟨s₉, hk, h⟩ := returned h
      obtain ⟨⟨col, s₁₀⟩, hl, h⟩ := returned h
      obtain ⟨⟨rk, s₁₁⟩, hm, h⟩ := returned h
      cases rk with
      | Err err => simp [core.result.Result.Insts.CoreOpsTry_traitFromResidualResult.from_residual] at h
      | Ok pair =>
        rcases pair with ⟨kp, claim⟩
        change (Std.bind (ok _) _) = _ at h
        rw [Std.bind_ok] at h
        obtain ⟨s₁₂, hn, h⟩ := returned h
        unfold layout.LOOKUP_VARS at hl
        cases Result.ok_injective h
        obtain ⟨tauEq, weights, counts⟩ := weight_draws _ _ _ _ _ _ he
        obtain ⟨count, columns⟩ := batch _ _ _ _ hl
        exact ⟨s₁, s₂, s₃, s₄, s₅, s₆, s₇, s₈, s₉, s₁₀, s₁₁, tau, initial,
          ha, hb, hc, hd, he, hf, hg, hh, hi, hj, hk, hl, hm, hn, lookup_draws _ _ _ hc, tauEq, weights,
          by simpa [alloc.vec.Vec.deref] using checkedRounds _ _ _ _ _ _ hh, count, columns,
          by simpa [alloc.vec.Vec.deref] using checkedRounds _ _ _ _ _ _ hm, counts⟩

end CompressionTrace
