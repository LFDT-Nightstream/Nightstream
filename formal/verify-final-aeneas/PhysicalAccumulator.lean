import MatrixGroups
import SpongeAbsorb

open Aeneas Aeneas.Std Result nightstream CompressionTrace
open NightstreamFPrime.Spec

noncomputable section
namespace Nightstream.PhysicalRows

open neo_math.field (UnreducedProducts ProductSum)

def accumulated (a : UnreducedProducts) : ℕ := a.sum.val + 2^128 * a.wraps.val

private def addWord (a : UnreducedProducts) (x y : U64) : UnreducedProducts :=
  let p := U128.wrapping_mul (UScalar.cast .U128 x) (UScalar.cast .U128 y)
  let n := U128.wrapping_add a.sum p
  ⟨n, U64.wrapping_add a.wraps (UScalar.cast_fromBool .U64 (n < a.sum))⟩

theorem addWord_value (a : UnreducedProducts) (x y : U64) (room : a.wraps.val + 1 < 2^64) :
    accumulated (addWord a x y) = accumulated a + x.val * y.val ∧
      (addWord a x y).wraps.val ≤ a.wraps.val + 1 := by
  let p := U128.wrapping_mul (UScalar.cast .U128 x) (UScalar.cast .U128 y)
  let n := U128.wrapping_add a.sum p
  have prod : p.val = x.val * y.val := by
    unfold p
    rw [U128.wrapping_mul_val_eq, U64.cast_U128_val_eq, U64.cast_U128_val_eq, Nat.mod_eq_of_lt]
    have bd := Nat.mul_le_mul (U64.le_max x) (U64.le_max y)
    exact lt_of_le_of_lt bd (by rw [UScalar.size_def]; decide)
  have sum : n.val = (a.sum.val + x.val * y.val) % 2^128 := by
    unfold n
    rw [U128.wrapping_add_val_eq, prod]
    rw [UScalar.size_def]; rfl
  have ha : a.sum.val < 2^128 := lt_of_le_of_lt (U128.le_max a.sum) (by decide)
  have hp : x.val * y.val < 2^128 := prod ▸ lt_of_le_of_lt (U128.le_max p) (by decide)
  have low := Nat.mod_lt (a.sum.val + x.val * y.val) (by decide : 0 < 2^128)
  by_cases small : a.sum.val + x.val * y.val < 2^128
  · rw [Nat.mod_eq_of_lt small] at sum
    have c : ¬ n < a.sum := by change ¬n.val < a.sum.val; omega
    have wraps : (addWord a x y).wraps.val = a.wraps.val := by
      change (U64.wrapping_add a.wraps (UScalar.cast_fromBool .U64 (decide (n < a.sum)))).val = _
      simp only [c, decide_false, U64.wrapping_add_val_eq]
      change (a.wraps.val + 0) % UScalar.size .U64 = a.wraps.val
      exact (Nat.mod_eq_of_lt a.wraps.hSize)
    unfold accumulated
    change n.val + 2^128 * _ = _ ∧ _
    rw [wraps, sum]
    omega
  · have rem : a.sum.val + x.val * y.val - 2^128 < 2^128 := by omega
    rw [Nat.mod_eq_sub_mod (by omega : 2^128 ≤ a.sum.val + x.val * y.val), Nat.mod_eq_of_lt rem] at sum
    have c : n < a.sum := by change n.val < a.sum.val; omega
    have wraps : (addWord a x y).wraps.val = a.wraps.val + 1 := by
      change (U64.wrapping_add a.wraps (UScalar.cast_fromBool .U64 (decide (n < a.sum)))).val = _
      simp only [c, decide_true, U64.wrapping_add_val_eq]
      apply Nat.mod_eq_of_lt
      exact lt_of_lt_of_le room (by rw [UScalar.size_def]; decide)
    unfold accumulated
    change n.val + 2^128 * _ = _ ∧ _
    rw [wraps]
    omega

private theorem power128 : neo_math.field.TWO_POW_128_MOD_Q = .ok 3481#u64 := by
  unfold neo_math.field.TWO_POW_128_MOD_Q neo_math.field.TWO_POW_64_MOD_Q neo_math.field.Q
    neo_params.nightstream_p64_k14.Q
  rfl

theorem finishWord {a : UnreducedProducts} {out : U64} (h : a.value = .ok out) :
    out.val = accumulated a % fieldModulus := by
  unfold UnreducedProducts.value at h
  obtain ⟨u, first, h⟩ := returned h
  simp only [lift, bind_ok, power128] at h
  let wide := U128.wrapping_mul (UScalar.cast .U128 a.wraps) (UScalar.cast .U128 3481#u64)
  obtain ⟨v, last, h⟩ := returned h
  have h1 := PoseidonReplay.reduce_value _ _ first
  have h2 : v.val = wide.val % fieldModulus := PoseidonReplay.reduce_value _ _ last
  have prod : wide.val = a.wraps.val * 3481 := by
    unfold wide
    rw [U128.wrapping_mul_val_eq, U64.cast_U128_val_eq, U64.cast_U128_val_eq, Nat.mod_eq_of_lt]
    · rfl
    · exact lt_of_le_of_lt (Nat.mul_le_mul_right _ (U64.le_max a.wraps)) (by rw [UScalar.size_def]; decide)
  have completed : neo_math.field.Fq.Insts.CoreOpsArithAddFqFq.add u v = .ok out := by
    simpa only [neo_math.field.Fq.Insts.CoreOpsArithAddFqFq.add, lift, bind_ok] using h
  rw [PoseidonReplay.add_value _ _ _ (h1 ▸ Nat.mod_lt _ (by decide))
    (h2 ▸ Nat.mod_lt _ (by decide)) completed, h1, h2, prod]
  rw [← Nat.add_mod, accumulated, Nat.mul_comm (2^128) a.wraps.val]
  exact Nat.ModEq.add_left _ (Nat.ModEq.mul_left _ (by decide : 3481 ≡ 2^128 [MOD fieldModulus]))

#print axioms finishWord

open NightstreamFPrime.Export.BoundedDepth.OpeningRequestsRust
open scoped Compression.Production

private instance : Inhabited UnreducedProducts := ⟨⟨0#u128, 0#u64⟩⟩

def value (s : ProductSum) : K :=
  ⟨(accumulated s.val[0]! : F), (accumulated s.val[1]! : F)⟩

def counted (s : ProductSum) (n : ℕ) : Prop :=
  s.val[0]!.wraps.val ≤ n ∧ s.val[1]!.wraps.val ≤ n

private theorem ix {T : Type} [Inhabited T] (s : Array T 2#usize) (i : Usize) (h : i.val < 2) :
    s.index_usize i = .ok s.val[i.val]! := by
  have room : i.val < s.val.length := s.property ▸ h
  simp [Array.index_usize, getElem?_pos s.val i.val room, getElem!_pos s.val i.val room]

private theorem at0 {T : Type} [Inhabited T] (s : Array T 2#usize) :
    s.index_usize 0#usize = .ok s.val[0]! := ix s _ (by decide)

private theorem at1 {T : Type} [Inhabited T] (s : Array T 2#usize) :
    s.index_usize 1#usize = .ok s.val[1]! := ix s _ (by decide)

private theorem arr0 {T : Type} [Inhabited T] (a b : T) :
    (Array.make 2#usize [a,b]).val[0]! = a := by rw [Array.make_val]; rfl

private theorem arr1 {T : Type} [Inhabited T] (a b : T) :
    (Array.make 2#usize [a,b]).val[1]! = b := by rw [Array.make_val]; rfl

theorem scaled {s t : ProductSum} {a : U64} {b : ClaimRows.Coord} {i : ℕ}
    (n : counted s i) (room : i+1 < 2^64) (run : s.add_scaled a b = .ok t) :
    counted t (i+1) ∧ value t = value s + algebraMap F K (ClaimRows.lane a) * decodeNative b := by
  unfold ProductSum.add_scaled at run
  simp only [at0, at1, bind_ok, arr0, arr1, lift] at run
  let t0 := addWord s.val[0]! a b.value.val[0]!
  let t1 := addWord s.val[1]! a b.value.val[1]!
  have eq : Array.make 2#usize [t0,t1] = t := Result.ok.injEq.mp run
  rw [← eq]
  obtain ⟨sum0, wrap0⟩ := addWord_value s.val[0]! a b.value.val[0]! (by have := n.1; omega)
  obtain ⟨sum1, wrap1⟩ := addWord_value s.val[1]! a b.value.val[1]! (by have := n.2; omega)
  constructor
  · simp only [counted, arr0, arr1, t0, t1]
    exact ⟨by have := n.1; omega, by have := n.2; omega⟩
  · simp only [value, arr0, arr1, t0, t1, sum0, sum1, Nat.cast_add, Nat.cast_mul,
      FieldExtensionRing.add_eq, FieldExtensionRing.mul_eq, K.add, K.mul]
    change ⟨_, _⟩ = (⟨_ + ((a.val:F) * _ + 2 * 0 * _), _ + ((a.val:F) * _ + 0 * _)⟩ : K)
    simp only [mul_zero, zero_mul, add_zero]; rfl

theorem finished {s : ProductSum} {out : ClaimRows.Coord} (h : s.value = .ok out) :
    decodeNative out = value s ∧ out.value.val[0]!.val < fieldModulus ∧ out.value.val[1]!.val < fieldModulus := by
  unfold ProductSum.value at h
  simp only [at0, at1, bind_ok] at h
  obtain ⟨x, hx, h⟩ := returned h
  obtain ⟨y, hy, h⟩ := returned h
  cases Result.ok.injEq.mp h
  simp only [arr0, arr1]
  have hx' := finishWord hx
  have hy' := finishWord hy
  refine ⟨?_, hx' ▸ Nat.mod_lt _ (by decide), hy' ▸ Nat.mod_lt _ (by decide)⟩
  unfold decodeNative
  simp only [arr0, arr1, value]
  congr 1 <;> apply Fin.ext
  · change x.val % fieldModulus = accumulated _ % fieldModulus
    rw [hx', Nat.mod_mod]
  · change y.val % fieldModulus = accumulated _ % fieldModulus
    rw [hy', Nat.mod_mod]

#print axioms scaled
#print axioms finished

theorem added {s t : ProductSum} {a b : ClaimRows.Coord} {i : ℕ}
    (n : counted s i) (room : i+2 < 2^64) (canonical : b.value.val[1]!.val < fieldModulus)
    (run : s.add a b = .ok t) :
    counted t (i+2) ∧ value t = value s + decodeNative a * decodeNative b := by
  unfold ProductSum.add at run
  simp only [at0, at1, bind_ok, arr0, arr1, lift] at run
  obtain ⟨twice, double, run⟩ := returned run
  let a0 := a.value.val[0]!
  let a1 := a.value.val[1]!
  let b0 := b.value.val[0]!
  let b1 := b.value.val[1]!
  have d : neo_math.field.Fq.Insts.CoreOpsArithAddFqFq.add b1 b1 = .ok twice := by
    simpa only [neo_math.field.Fq.Insts.CoreOpsArithAddFqFq.add, lift, bind_ok, b1] using double
  have td := PoseidonReplay.add_value b1 b1 twice canonical canonical d
  have twiceF : (twice.val : F) = (b1.val : F) + (b1.val : F) := by
    rw [← Nat.cast_add]
    apply Fin.ext
    change twice.val % fieldModulus = _ % fieldModulus
    rw [td, Nat.mod_mod]
  let r := addWord s.val[0]! a0 b0
  let v := addWord s.val[1]! a0 b1
  let r' := addWord r a1 twice
  let v' := addWord v a1 b0
  have eq : Array.make 2#usize [r',v'] = t := Result.ok.injEq.mp run
  rw [← eq]
  obtain ⟨sr, wr⟩ := addWord_value s.val[0]! a0 b0 (by have := n.1; omega)
  obtain ⟨sv, wv⟩ := addWord_value s.val[1]! a0 b1 (by have := n.2; omega)
  obtain ⟨sr', wr'⟩ := addWord_value r a1 twice (by dsimp [r]; have := n.1; omega)
  obtain ⟨sv', wv'⟩ := addWord_value v a1 b0 (by dsimp [v]; have := n.2; omega)
  constructor
  · simp only [counted, arr0, arr1, r', v']
    change r.wraps.val ≤ _ at wr
    change v.wraps.val ≤ _ at wv
    exact ⟨by have := n.1; omega, by have := n.2; omega⟩
  · simp only [value, arr0, arr1, r', v', sr', sv', r, v, sr, sv, Nat.cast_add, Nat.cast_mul,
      twiceF, FieldExtensionRing.add_eq, FieldExtensionRing.mul_eq, K.add, K.mul, K.mk.injEq]
    change (_ + (a0.val:F) * (b0.val:F) + (a1.val:F) * ((b1.val:F) + (b1.val:F)) =
      _ + ((a0.val:F) * (b0.val:F) + 2 * (a1.val:F) * (b1.val:F))) ∧
      (_ + (a0.val:F) * (b1.val:F) + (a1.val:F) * (b0.val:F) =
      _ + ((a0.val:F) * (b1.val:F) + (a1.val:F) * (b0.val:F)))
    constructor <;> ring_nf
    rfl

theorem initial {s : ProductSum} (run : ProductSum.Insts.CoreDefaultDefault.default = .ok s) :
    counted s 0 ∧ value s = 0 := by
  unfold ProductSum.Insts.CoreDefaultDefault.default at run
  obtain ⟨a, read, run⟩ := returned run
  cases Result.ok.injEq.mp run
  unfold core.default.DefaultArray.default at read
  obtain ⟨r, zero, fill⟩ := returned read
  change Result.ok (⟨0#u128,0#u64⟩ : UnreducedProducts) = .ok r at zero
  cases Result.ok.injEq.mp zero
  cases Result.ok.injEq.mp fill
  exact ⟨⟨by decide, by decide⟩, by rfl⟩

#print axioms added
#print axioms initial
end Nightstream.PhysicalRows
