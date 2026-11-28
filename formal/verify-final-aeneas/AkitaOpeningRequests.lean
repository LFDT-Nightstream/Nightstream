import VerifyFinal
import SourceResult
import NightstreamFPrime.Spec.Compression.Production
import NightstreamFPrime.Spec.Compression.Verifier.OpeningRequests

open Aeneas Aeneas.Std Result ControlFlow Error nightstream
open CompressionTrace (returned pushValue)
set_option maxHeartbeats 1000000
set_option maxRecDepth 2048
noncomputable section

/-! SPEC.md Algorithm 10, step 11. -/

namespace CompressionTrace

abbrev coordinateWord (x : p3_field.extension.binomial_extension.BinomialExtensionField
    neo_math.field.Fq neo_math.field.Fq 2#usize) : ns_compress.akita.requests.Word :=
  ⟨x.value.val[0]!, x.value.val[1]!⟩

theorem coordinate_projection (x : p3_field.extension.binomial_extension.BinomialExtensionField
    neo_math.field.Fq neo_math.field.Fq 2#usize) :
    ns_compress.akita.verifier.Word.from_coordinate x = .ok (coordinateWord x) := by
  have len := x.value.property
  simp [ns_compress.akita.verifier.Word.from_coordinate, neo_math.field.canonical_limbs,
    Array.index_usize, coordinateWord, len]
#print axioms coordinate_projection

end CompressionTrace

namespace NightstreamFPrime.Export.BoundedDepth.OpeningRequestsRust

open ns_compress
open Aeneas.Std
open NightstreamFPrime.Spec NightstreamFPrime.Spec.FieldExtensionRing
open NightstreamFPrime.Spec.Compression

private def residue (n : Nat) : F := ⟨n % fieldModulus, Nat.mod_lt _ (by decide)⟩
private def base (x : U64) : F := residue x.val
private def word (a : F) : U64 := U64.ofNatCore a.val (lt_trans a.isLt (by decide))

@[simp] private theorem base_word (a : F) : base (word a) = a := by
  apply Fin.ext
  simp [base, word, residue, Nat.mod_eq_of_lt a.isLt]

def decode (w : akita.requests.Word) : K := ⟨base w.c0, base w.c1⟩
private def encode (a : K) : akita.requests.Word := ⟨word a.c0, word a.c1⟩

@[simp] private theorem decode_encode (a : K) : decode (encode a) = a := by simp [decode, encode]

private theorem wide_add (x y : U64) :
    (U128.wrapping_add (UScalar.cast .U128 x) (UScalar.cast .U128 y)).val = x.val + y.val := by
  rw [U128.wrapping_add_val_eq, U64.cast_U128_val_eq, U64.cast_U128_val_eq]
  apply Nat.mod_eq_of_lt
  exact lt_of_le_of_lt (Nat.add_le_add (U64.le_max x) (U64.le_max y)) (by rw [UScalar.size_def]; decide)

private theorem wide_mul (x y : U64) :
    (U128.wrapping_mul (UScalar.cast .U128 x) (UScalar.cast .U128 y)).val = x.val * y.val := by
  rw [U128.wrapping_mul_val_eq, U64.cast_U128_val_eq, U64.cast_U128_val_eq]
  apply Nat.mod_eq_of_lt
  exact lt_of_le_of_lt (Nat.mul_le_mul (U64.le_max x) (U64.le_max y)) (by rw [UScalar.size_def]; decide)

private theorem reduce (z : U128) :
    (do let r ← z % akita.requests.Q; Result.ok (UScalar.cast .U64 r) : Result U64) =
      .ok (word (residue z.val)) := by
  change (do let r ← UScalar.rem z akita.requests.Q; Result.ok (UScalar.cast .U64 r) : Result U64) = _
  have nonzero : (akita.requests.Q.val != 0) = true := by unfold akita.requests.Q; decide
  simp only [UScalar.rem, nonzero, ite_true, bind_ok, Result.ok.injEq, UScalar.eq_equiv,
    UScalar.cast_val_eq, word, U64.ofNatCore_val_eq]
  change (z.bv.umod akita.requests.Q.bv).toNat % (2^64) = z.val % fieldModulus
  change ((z.bv % akita.requests.Q.bv).toNat) % (2^64) = z.val % fieldModulus
  rw [BitVec.toNat_umod]
  unfold akita.requests.Q
  change (z.val % fieldModulus) % (2^64) = z.val % fieldModulus
  exact Nat.mod_eq_of_lt (lt_trans (Nat.mod_lt _ (by decide : 0 < fieldModulus)) (by decide))

private theorem add_base (x y : U64) :
    akita.requests.add_base x y = .ok (word (base x + base y)) := by
  unfold akita.requests.add_base lift
  simp only [bind_ok]
  rw [reduce, wide_add]
  congr 2
  exact Fin.ext (Nat.add_mod _ _ _)

private theorem mul_base (x y : U64) :
    akita.requests.mul_base x y = .ok (word (base x * base y)) := by
  unfold akita.requests.mul_base lift
  simp only [bind_ok]
  rw [reduce, wide_mul]
  congr 2
  exact Fin.ext (Nat.mul_mod _ _ _)

private theorem add (x y : akita.requests.Word) :
    x.add y = .ok (encode (decode x + decode y)) := by
  simp [akita.requests.Word.add, add_base, encode, decode, add_eq, K.add]

private theorem mul (x y : akita.requests.Word) :
    x.mul y = .ok (encode (decode x * decode y)) := by
  simp only [akita.requests.Word.mul, mul_base, add_base, bind_ok, base_word, mul_eq,
    K.mul, encode, decode]
  congr 4
  have htwo : (2 : F) = 1 + 1 := by decide
  rw [htwo, add_mul, one_mul, add_mul]

theorem decode_word_add {x y out : akita.requests.Word} (h : x.add y = .ok out) :
    decode out = decode x + decode y := by
  rw [add, Result.ok.injEq] at h
  simp [← h]

theorem decode_word_mul {x y out : akita.requests.Word} (h : x.mul y = .ok out) :
    decode out = decode x * decode y := by
  rw [mul, Result.ok.injEq] at h
  simp [← h]

theorem decode_word_sub {x y out : akita.requests.Word} (h : x.sub y = .ok out) :
    decode out = decode x - decode y := by
  unfold akita.requests.Word.sub at h
  simp only [lift, bind_ok] at h
  obtain ⟨negative, multiplied, added⟩ := returned h
  rw [decode_word_add added, decode_word_mul multiplied]
  have neg : decode ⟨UScalar.cast .U64 (U128.wrapping_sub akita.requests.Q 1#u128), 0#u64⟩ = -1 := by
    have scalar : base (UScalar.cast .U64 (U128.wrapping_sub akita.requests.Q 1#u128)) = -1 := by
      unfold akita.requests.Q
      decide
    simp [decode, scalar, neg_eq, one_eq, K.one, show base 0#u64 = 0 by decide]
  rw [neg]
  ring

theorem decode_word_agrees {x y : akita.requests.Word} (h : x.agrees y = .ok true) :
    decode x = decode y := by
  unfold akita.requests.Word.agrees at h
  split at h
  next re =>
    have im : x.c1 = y.c1 := by simpa using h
    simp [decode, re, im]
  next re => simp at h

private theorem one_minus (x : akita.requests.Word) :
    x.one_minus = .ok (encode (1 - decode x)) := by
  have neg : base (UScalar.cast .U64 (U128.wrapping_sub akita.requests.Q 1#u128)) = -1 := by
    unfold akita.requests.Q
    decide
  have one : base 1#u64 = 1 := by decide
  simp [akita.requests.Word.one_minus, lift, mul_base, add_base, neg, one, encode, decode,
    add_eq, K.add, neg_eq, K.one, one_eq, sub_eq_add_neg]

theorem decode_word_one_minus {x out : akita.requests.Word} (h : x.one_minus = .ok out) :
    decode out = 1 - decode x := by
  rw [one_minus, Result.ok.injEq] at h
  simp [← h]

private instance : Inhabited akita.requests.Word := ⟨⟨0#u64, 0#u64⟩⟩

private theorem ix {n : Usize} (a : Array akita.requests.Word n) (i : Usize)
    (h : i.val < n.val) :
    Array.index_usize a i = .ok a.val[i.val]! := by
  have bound : i.val < a.val.length := by simpa using h
  simp [Array.index_usize, getElem?_pos a.val i.val bound, getElem!_pos a.val i.val bound]

private abbrev W := akita.requests.Word
private abbrev words := alloc.vec.Vec W
private abbrev cloneW := akita.requests.Word.Insts.CoreCloneClone

private theorem extended (v : words) (s : Slice W) (out : words)
    (h : alloc.vec.Vec.extend_from_slice cloneW v s = .ok out) :
    out.val = v.val ++ s.val := by
  unfold alloc.vec.Vec.extend_from_slice at h
  split at h
  · obtain ⟨s', hs, hf⟩ := returned h
    have hc := List.clone_spec (l := s.val) (clone := cloneW.clone) (by intros; rfl)
    rw [hs, WP.spec_ok] at hc
    rw [Result.ok.injEq] at hf
    subst out
    simp [hc.1]
  · exact (fail_not_ok h).elim

private theorem sliced (v : words) (span : Usize) (s : Slice W)
    (h : alloc.vec.Vec.index (core.slice.index.SliceIndexRangeToUsizeSlice W) v
      ⟨span⟩ = .ok s) : s.val = v.val.take span.val := by
  change (core.slice.index.SliceIndexRangeToUsizeSlice.index ⟨span⟩ v.slice) = _ at h
  unfold core.slice.index.SliceIndexRangeToUsizeSlice.index at h
  split at h
  · rw [Result.ok.injEq] at h
    subst s
    simp [List.slice, alloc.vec.Vec.val]
  · exact (fail_not_ok h).elim

private theorem span_bound (v : words) (span : Usize) (s : Slice W)
    (h : alloc.vec.Vec.index (core.slice.index.SliceIndexRangeToUsizeSlice W) v
      ⟨span⟩ = .ok s) : span.val ≤ v.val.length := by
  change (core.slice.index.SliceIndexRangeToUsizeSlice.index ⟨span⟩ v.slice) = _ at h
  unfold core.slice.index.SliceIndexRangeToUsizeSlice.index at h
  split at h
  · assumption
  · exact (fail_not_ok h).elim

def observe (o : akita.requests.Opening) : List U8 × List K × K :=
  (o.commitment.val, o.point.val.map decode, decode o.value)

theorem successful_requests (key witness inverse : Slice U8 × W) (zeta rho : words)
    (row : Slice W) (span inverseVars : Usize)
    (out : Array akita.requests.Opening 3#usize)
    (ok : akita.requests.requests key witness inverse zeta row rho span inverseVars = .ok out) :
    out.val.map observe =
      [(key.1.val, zeta.val.map decode ++ row.val.map decode, decode key.2),
       (witness.1.val, rho.val.map decode, decode witness.2),
       (inverse.1.val, (rho.val.map decode).take span.val ++
          List.replicate (inverseVars.val - span.val) 0,
          decode inverse.2)] := by
  unfold akita.requests.requests at ok
  obtain ⟨z', hz, ok⟩ := returned ok
  obtain ⟨p, hp, ok⟩ := returned ok
  obtain ⟨pv, hv, ok⟩ := returned ok
  simp only [lift, bind_ok] at ok
  obtain ⟨pi, hi, ok⟩ := returned ok
  simp only [bind_ok, Result.ok.injEq] at ok
  subst out
  have hz' := extended _ _ _ hz
  have hlen : (rho.val.take span.val).length = span.val := by
    rw [List.length_take, Nat.min_eq_left (span_bound _ _ _ hp)]
  have hp' := sliced _ _ _ hp
  have hv' := alloc.slice.Slice.to_vec_spec cloneW p (by intros; rfl)
  rw [hv, WP.spec_ok] at hv'
  have hpv : pv.val = rho.val.take span.val := by
    rw [hv'] at hp'
    exact hp'
  have hpi : pi.val = pv.val ++ List.replicate (inverseVars.val - pv.val.length) ⟨0#u64, 0#u64⟩ := by
    split at hi
    · rename_i less
      have bound : pv.val.length ≤ inverseVars.val := by
        rw [UScalar.lt_equiv, alloc.vec.Vec.len_val] at less
        exact Nat.le_of_lt less
      have resized := alloc.vec.Vec.resize_spec cloneW pv inverseVars (⟨0#u64, 0#u64⟩ : W) rfl
      rw [hi, WP.spec_ok] at resized
      simpa only [List.resize, Nat.zero_le, ite_true, List.take_of_length_le bound] using resized
    · rename_i enough
      rw [UScalar.lt_equiv, alloc.vec.Vec.len_val] at enough
      rw [Result.ok.injEq] at hi
      subst pi
      simp [Nat.sub_eq_zero_of_le (Nat.le_of_not_gt enough)]
  have zero : decode ⟨0#u64, 0#u64⟩ = 0 := rfl
  change [(_, _, _), (_, _, _), (_, _, _)] = _
  rw [hpi]
  simp only [hpv, hz', List.map_append, List.map_replicate, hlen, zero, List.map_take]

private theorem pow (self : W) (n : U128) :
    self.pow n = .ok (encode (decode self ^ n.val)) := by
  rw [akita.requests.Word.pow.eq_1]
  split
  · rename_i h
    subst n
    change Result.ok akita.requests.Word.ONE = Result.ok (encode (decode self ^ 0))
    rw [pow_zero]
    unfold akita.requests.Word.ONE
    rfl
  · rename_i hn
    obtain ⟨m, hd, hm⟩ := UScalar.div_spec n (y := 2#u128) (by decide)
    have rem : ∃ r : U128, (n % 2#u128 : Result U128) = Result.ok r := by
      change ∃ r, UScalar.rem n _ = Result.ok r
      simp only [UScalar.rem, show ((2#u128).val != 0) = true by decide, ite_true]
      exact ⟨_, rfl⟩
    obtain ⟨r, hr⟩ := rem
    have hv := UScalar.rem_spec n (y := 2#u128) (by decide)
    rw [hr, WP.spec_ok] at hv
    change m.val = n.val / 2 at hm
    change r.val = n.val % 2 at hv
    have hmn : m.val < n.val := by
      rw [UScalar.eq_equiv] at hn
      change n.val ≠ 0 at hn
      omega
    rw [hd]
    simp only [bind_ok, pow self m, mul, bind_ok, decode_encode, hr]
    split
    · rename_i he
      rw [UScalar.eq_equiv] at he
      change r.val = 1 at he
      rw [← pow_add, ← pow_succ]
      congr 3
      omega
    · rename_i he
      rw [UScalar.eq_equiv] at he
      change r.val ≠ 1 at he
      rw [← pow_add]
      congr 3
      omega
termination_by n.val

theorem decode_word_pow {x out : W} {n : U128} (h : x.pow n = .ok out) :
    decode out = decode x ^ n.val := by
  rw [pow, Result.ok.injEq] at h
  simp [← h]

open scoped Production

private theorem scalar_one : decode akita.requests.Word.ONE = 1 := by unfold akita.requests.Word.ONE; rfl

private theorem inv_power (a : K) :
    a ^ (fieldModulus ^ 2 - 2) = a⁻¹ := by
  by_cases h : a = 0
  · subst a; simp [zero_pow (by decide : fieldModulus ^ 2 - 2 ≠ 0)]
  · apply (mul_right_inj' h).mp
    rw [← pow_succ', mul_inv_cancel₀ h]
    rw [show fieldModulus ^ 2 - 2 + 1 = fieldModulus ^ 2 - 1 by decide, ← card_K]
    exact FiniteField.pow_card_sub_one_eq_one a h

private abbrev expInv := (U128.wrapping_sub (U128.wrapping_mul akita.requests.Q akita.requests.Q) 2#u128)
private theorem invExponent : expInv.val = fieldModulus ^ 2 - 2 := by
  unfold expInv akita.requests.Q
  decide

private abbrev coords := Array W 5#usize

private theorem row_len (p : coords) : p.to_slice.len = 5#usize := by
  rw [UScalar.eq_equiv, Slice.len_val]
  simp [Slice.length, Array.to_slice]

private def nextIndex (i : Usize) := Usize.wrapping_add i 1#usize
private theorem next_val (i : Usize) (h : i.val < 5) : (nextIndex i).val = i.val + 1 := by
  rw [nextIndex, Usize.wrapping_add_val_eq]
  apply Nat.mod_eq_of_lt
  change i.val + 1 < _
  rw [UScalar.size_def]
  exact lt_of_le_of_lt (by omega : i.val + 1 ≤ 5) (by simpa only [show (5#usize).val = 5 by decide] using UScalar.hBounds (5#usize))

private noncomputable def coordinate (power : W) := encode (decode power / (1 + decode power))

private theorem row_step (p : coords) (i : Usize) (s w : W) (h : i.val < 5) :
    akita.requests.row_point_loop.body p i s w = .ok (.done none) ∨
    akita.requests.row_point_loop.body p i s w =
      .ok (.cont (p.set i (coordinate w), nextIndex i,
        encode (decode s * (1 + decode w)), encode (decode w ^ 2))) := by
  have within : i < 5#usize := by change i.val < 5; exact h
  have upd (v : W) : p.update i v = .ok (p.set i v) := by
    have lt : i.val < p.val.length := by simpa using h
    simp [Array.update, Aeneas.Std.Array.set, getElem?_pos p.val i.val lt]
  simp only [akita.requests.row_point_loop.body, lift, bind_ok, row_len, within, ite_true,
    add, mul, pow, decode_encode, scalar_one, invExponent, inv_power, ← div_eq_mul_inv, ← pow_two,
    coordinate, upd, nextIndex]
  split
  · split
    · exact Or.inl rfl
    · exact Or.inr rfl
  · exact Or.inr rfl

private theorem row_loop (p : coords) (i : Usize) (s w : W)
    (out : coords) (scale : W) (bound : i.val ≤ 5)
    (ok : akita.requests.row_point_loop p i s w = .ok (some (out, scale))) :
    out.val.map decode = (p.val.take i.val).map decode ++ Algebra.rowPoint (5-i.val) (decode w) ∧
    decode scale = decode s * Algebra.rowScale (5-i.val) (decode w) := by
  unfold akita.requests.row_point_loop at ok
  rw [loop.eq_1] at ok
  by_cases h : i.val < 5
  · rcases row_step p i s w h with stop | cont
    · simp [stop] at ok
    · simp only [cont, bind_ok] at ok
      have nv := next_val i h
      have le : (nextIndex i).val ≤ 5 := by omega
      have nlt : 5 - (nextIndex i).val < 5 - i.val := by omega
      have ⟨hp, hs⟩ := row_loop _ (nextIndex i) _ _ out scale le ok
      have hc : i.val < (p.set i (coordinate w)).val.length := by simpa using h
      have pref : (p.set i (coordinate w)).val.take (nextIndex i).val =
          p.val.take i.val ++ [coordinate w] := by
        rw [nv, List.take_succ_eq_append_getElem hc]
        simp only [Array.set_val_eq, List.take_set_of_le (le_refl _), List.getElem_set_self]
      rw [pref] at hp
      rw [show 5 - i.val = (5 - (nextIndex i).val) + 1 by omega,
        Algebra.rowPoint, Algebra.rowScale]
      simpa [coordinate, mul_assoc] using And.intro hp hs
  · have hi : i.val = 5 := by omega
    have outside : ¬ i < 5#usize := by change ¬ i.val < 5; exact h
    simp only [akita.requests.row_point_loop.body, lift, bind_ok, row_len, outside, ite_false,
      Result.ok.injEq, Option.some.injEq, Prod.mk.injEq] at ok
    obtain ⟨rfl, rfl⟩ := ok
    have allP : p.val.length ≤ i.val := by simp [hi]
    rw [List.take_of_length_le allP]
    simp [hi, Algebra.rowPoint, Algebra.rowScale]
termination_by 5 - i.val

theorem row_point (omega : W) (out : coords) (scale : W)
    (ok : akita.requests.row_point omega = .ok (some (out, scale))) :
    out.val.map decode = Algebra.rowPoint 5 (decode omega) ∧
    decode scale = Algebra.rowScale 5 (decode omega) := by
  have hp := row_loop _ 0#usize akita.requests.Word.ONE omega _ _ (by decide) ok
  simpa only [show (0#usize).val = 0 by decide, Nat.sub_zero, List.take_zero, List.map_nil,
    List.nil_append, scalar_one, one_mul] using hp

theorem check_row_requests (key witness : Slice U8 × W)
    (inverse : Slice U8 × Array W 4#usize) (omega : W) (row : coords) (scale : W)
    (zeta rho : words) (column : Array W 2#usize) (span inverseVars : Usize)
    (out : Array akita.requests.Opening 3#usize)
    (rowOk : akita.requests.row_point omega = .ok (some (row, scale)))
    (requestsOk : akita.requests.requests key witness inverse zeta row.to_slice rho column
      span inverseVars = .ok out) :
    Verifier.checkOpeningRequests (out.val.map observe) key.1.val witness.1.val inverse.1.val
      5 span.val (inverseVars.val - (span.val + 2)) (decode omega)
      (zeta.val.map decode) (rho.val.map decode) (column.val.map decode) (decode key.2)
      (decode witness.2) (fun i => decode inverse.2.val[i.val]!) = true := by
  rw [Verifier.checkOpeningRequests_iff (v := fun i => decode inverse.2.val[i]!)]
  refine ⟨by simp, ?_⟩
  have assembled := successful_requests key witness inverse zeta rho row.to_slice column
    span inverseVars out requestsOk
  simpa only [Array.to_slice, Slice.from_val, (row_point _ _ _ rowOk).1] using assembled

private abbrev NativeK := p3_field.extension.binomial_extension.BinomialExtensionField
  neo_math.field.Fq neo_math.field.Fq 2#usize

def decodeNative (x : NativeK) : K := ⟨base x.value.val[0]!, base x.value.val[1]!⟩

private theorem fq_new (a : U64) : neo_math.field.Fq.new a = .ok (word (base a)) := by
  have hq : neo_math.field.Q.val = fieldModulus := by unfold neo_math.field.Q neo_params.nightstream_p64_k14.Q; decide
  unfold neo_math.field.Fq.new
  split <;> rename_i h
  · change neo_math.field.Q.val ≤ a.val at h
    rw [hq] at h
    simp only [lift, bind_ok, Result.ok.injEq, UScalar.eq_equiv, word, U64.ofNatCore_val_eq,
      base, residue, U64.wrapping_sub_val_eq, hq, UScalar.size_def]
    change (a.val + (2^64 - fieldModulus)) % (2^64) = a.val % fieldModulus
    have bound := U64.le_max a
    change a.val ≤ 18446744073709551615 at bound
    unfold fieldModulus at *
    omega
  · change ¬ neo_math.field.Q.val ≤ a.val at h
    rw [hq] at h
    simp [UScalar.eq_equiv, word, base, residue, Nat.mod_eq_of_lt (Nat.lt_of_not_le h)]

theorem fq_new_value {raw out : U64} (h : neo_math.field.Fq.new raw = .ok out) :
    out.val = raw.val % fieldModulus := by
  rw [fq_new, Result.ok.injEq] at h
  rw [← h]
  rfl

private def native (w : W) : NativeK := ⟨Array.make 2#usize [word (base w.c0), word (base w.c1)] (by rfl), ()⟩

private theorem word_coordinate (w : W) : key.Word.coordinate w = .ok (native w) := by
  simp only [key.Word.coordinate, fq_new, bind_ok, p3_field.extension.binomial_extension.BinomialExtensionField.new,
    massert, show 2#usize > 1#usize by decide, ite_true]
  rfl

private theorem decode_native (w : W) : decodeNative (native w) = decode w := by
  change K.mk (base (word (base w.c0))) (base (word (base w.c1))) = _
  simp [decode]

theorem decode_coordinate {w : akita.requests.Word} {x : NativeK} (h : key.Word.coordinate w = .ok x) :
    decodeNative x = decode w := by
  rw [word_coordinate, Result.ok.injEq] at h
  simpa [← h] using decode_native w

private theorem native_loop (ws : coords) (point out : Array NativeK 5#usize) (i : Usize)
    (bound : i.val ≤ 5) (ok : key.row_point_loop ws point i = .ok out) :
    out.val.map decodeNative =
      (point.val.take i.val).map decodeNative ++ (ws.val.drop i.val).map decode := by
  unfold key.row_point_loop at ok
  rw [loop.eq_1] at ok
  conv at ok => lhs; arg 1; unfold key.row_point_loop.body key.ROW_VARS
  by_cases h : i.val < 5
  · have within : i < 5#usize := by change i.val < 5; exact h
    simp only [within, ite_true, ix ws i (by exact h), bind_ok, word_coordinate] at ok
    let coord := native ws.val[i.val]!
    have lt : i.val < point.val.length := by simpa using h
    have upd (v : NativeK) : point.update i v = .ok (point.set i v) := by
      simp [Array.update, Aeneas.Std.Array.set, getElem?_pos point.val i.val lt]
    simp only [upd, lift, bind_ok] at ok
    have nv := next_val i h
    have le : (nextIndex i).val ≤ 5 := by omega
    have nlt : 5 - (nextIndex i).val < 5 - i.val := by omega
    have hp := native_loop ws _ out (nextIndex i) le ok
    have hc : i.val < (point.set i coord).val.length := by simpa using h
    have pref : (point.set i coord).val.take (nextIndex i).val = point.val.take i.val ++ [coord] := by
      rw [nv, List.take_succ_eq_append_getElem hc]
      simp only [Array.set_val_eq, List.take_set_of_le (le_refl _), List.getElem_set_self]
    rw [pref, nv] at hp
    have hw : i.val < ws.val.length := by simpa using h
    rw [List.drop_eq_getElem_cons hw]
    simpa only [coord, List.map_append, List.map_cons, List.map_nil, List.append_assoc, List.cons_append, List.nil_append, decode_native, getElem!_pos ws.val i.val hw] using hp
  · have hi : i.val = 5 := by omega
    have outside : ¬ i < 5#usize := by change ¬ i.val < 5; exact h
    simp only [outside, ite_false, bind_ok, Result.ok.injEq] at ok
    subst out
    have allP : point.val.length ≤ i.val := by simp [hi]
    have allW : ws.val.length ≤ i.val := by simp [hi]
    simp [List.take_of_length_le allP, List.drop_eq_nil_of_le allW]
termination_by 5 - i.val

theorem native_row_point (omega : NativeK) (row : Array NativeK 5#usize) (scale : NativeK)
    (ok : key.row_point omega = .ok (.Ok (row, scale))) :
    ∃ w, akita.verifier.Word.from_coordinate omega = .ok w ∧
      row.val.map decodeNative = Algebra.rowPoint 5 (decode w) ∧
      decodeNative scale = Algebra.rowScale 5 (decode w) := by
  unfold key.row_point at ok
  obtain ⟨w, hw, ok⟩ := returned ok
  obtain ⟨res, hr, ok⟩ := returned ok
  cases res with
  | none =>
    simp [core.option.Option.ok_or, core.result.Result.Insts.CoreOpsTry.branch,
      core.result.Result.Insts.CoreOpsTry_traitFromResidualResult.from_residual,
      bind_ok] at ok
  | some pair =>
    obtain ⟨ws, sc⟩ := pair
    simp only [core.option.Option.ok_or, core.result.Result.Insts.CoreOpsTry.branch, bind_ok] at ok
    obtain ⟨_, _, ok⟩ := returned ok
    obtain ⟨_, _, ok⟩ := returned ok
    obtain ⟨out, loopOk, ok⟩ := returned ok
    simp only [word_coordinate, bind_ok, Result.ok.injEq, core.result.Result.Ok.injEq, Prod.mk.injEq] at ok
    obtain ⟨rfl, rfl⟩ := ok
    have data := native_loop ws _ out 0#usize (by decide) loopOk
    have src := row_point _ _ _ hr
    refine ⟨w, hw, ?_, ?_⟩
    · simpa only [show (0#usize).val = 0 by decide, List.take_zero, List.map_nil, List.drop_zero,
        List.nil_append, src.1] using data
    · simpa only [decode_native] using src.2

private theorem row_stop (p : coords) (i : Usize) (s w : W) (h : i.val < 5) :
    akita.requests.row_point_loop.body p i s w = .ok (.done none) ↔ 1 + decode w = 0 := by
  have within : i < 5#usize := by change i.val < 5; exact h
  have upd (v : W) : p.update i v = .ok (p.set i v) := by
    have lt : i.val < p.val.length := by simpa using h
    simp [Array.update, Aeneas.Std.Array.set, getElem?_pos p.val i.val lt]
  have wz (x : F) : word x = 0#u64 ↔ x = 0 := by
    rw [UScalar.eq_equiv]
    simp only [word, U64.ofNatCore_val_eq]
    change x.val = (0 : F).val ↔ x = 0
    exact Fin.ext_iff.symm
  have zz (x : K) : x = 0 ↔ x.c0 = 0 ∧ x.c1 = 0 := by
    cases x; simp only [zero_eq, K.zero, K.mk.injEq]
  simp only [akita.requests.row_point_loop.body, lift, bind_ok, row_len, within, ite_true,
    add, mul, pow, scalar_one, encode, upd, zz, wz]
  split <;> (try split) <;> simp_all

private theorem row_total (p : coords) (i : Usize) (s w : W) (bound : i.val ≤ 5) :
    ∃ out, akita.requests.row_point_loop p i s w = .ok out ∧
      (out = none ↔ ∃ k < 5 - i.val, 1 + (decode w)^(2^k) = 0) := by
  by_cases h : i.val < 5
  · rcases row_step p i s w h with stop | cont
    · refine ⟨none, ?_, ?_⟩
      · unfold akita.requests.row_point_loop; rw [loop.eq_1]; dsimp only; rw [stop, bind_ok]
      · simp only [true_iff]
        exact ⟨0, by omega, by simpa using (row_stop _ _ _ _ h).mp stop⟩
    · have nonzero : 1 + decode w ≠ 0 := by
        intro z
        have stop := (row_stop p i s w h).mpr z
        simp [cont] at stop
      have nv := next_val i h
      have le : (nextIndex i).val ≤ 5 := by omega
      have nlt : 5 - (nextIndex i).val < 5 - i.val := by omega
      obtain ⟨out, ho, hz⟩ := row_total (p.set i (coordinate w)) (nextIndex i)
        (encode (decode s * (1 + decode w))) (encode (decode w ^ 2)) le
      refine ⟨out, ?_, ?_⟩
      · unfold akita.requests.row_point_loop; rw [loop.eq_1]; dsimp only; rw [cont, bind_ok]
        exact ho
      · rw [hz]; simp only [decode_encode]
        constructor
        · rintro ⟨k, hk, zero⟩
          refine ⟨k+1, by omega, ?_⟩
          simpa only [← pow_mul, pow_succ' (2:Nat) k] using zero
        · rintro ⟨k, hk, zero⟩
          cases k with
          | zero => simp [nonzero] at zero
          | succ k =>
            exact ⟨k, by omega, by simpa only [← pow_mul, pow_succ' (2:Nat) k] using zero⟩
  · have hi : i.val = 5 := by omega
    have outside : ¬ i < 5#usize := by change ¬ i.val < 5; exact h
    refine ⟨some (p,s), ?_, by simp [hi]⟩
    unfold akita.requests.row_point_loop
    rw [loop.eq_1]
    dsimp only
    simp only [akita.requests.row_point_loop.body, lift, bind_ok, row_len, outside, ite_false]
termination_by 5 - i.val

theorem row_rejection (omega : W) :
    ∃ out, akita.requests.row_point omega = .ok out ∧
      (out = none ↔ ∃ k < 5, 1 + (decode omega)^(2^k) = 0) := by
  have total := row_total (Array.repeat 5#usize akita.requests.Word.ONE) 0#usize akita.requests.Word.ONE omega (by decide)
  simpa only [akita.requests.row_point, show (0#usize).val = 0 by decide, Nat.sub_zero] using total

end NightstreamFPrime.Export.BoundedDepth.OpeningRequestsRust
