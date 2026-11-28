import VerifyFinal
import NightstreamFPrime.Spec.Poseidon2
import Mathlib.Tactic.Ring

namespace Nightstream.PoseidonReplay

open nightstream
open Aeneas.Std NightstreamFPrime.Spec neo_ccs neo_math.field
open Fin.CommRing

set_option maxRecDepth 3000
set_option maxHeartbeats 1000000

private theorem modulusWord : neo_math.field.Q = 18446744073709551557#u64 := by
  unfold neo_math.field.Q neo_params.nightstream_p64_k14.Q
  rfl

private theorem foldConstant : neo_math.field.TWO_POW_64_MOD_Q = 59#u64 := by
  unfold neo_math.field.TWO_POW_64_MOD_Q
  rw [modulusWord]
  rfl

private theorem modTwice (n m : Nat) (small : n < 2*m) :
    n % m = if n < m then n else n - m := by
  split
  · exact Nat.mod_eq_of_lt ‹_›
  · rw [Nat.mod_eq_sub_mod (by omega), Nat.mod_eq_of_lt (by omega)]

private theorem addWords (a b s r : Nat) (ha : a < fieldModulus) (hb : b < fieldModulus)
    (hs : s = (a + b) % 18446744073709551616) (hr : r = (s + 59) % 18446744073709551616) :
    (if s < a then r else if fieldModulus ≤ s then r else s) = (a + b) % fieldModulus := by
  unfold fieldModulus at *
  by_cases carry : 18446744073709551616 ≤ a+b
  · have hs' : s = a+b-18446744073709551616 := by
      rw [hs, modTwice _ _ (by omega), ite_eq_right (by omega)]
    rw [ite_eq_left (by omega), hr, Nat.mod_eq_of_lt (by omega), modTwice _ _ (by omega),
      ite_eq_right (by omega)]
    omega
  · have hs' : s = a+b := hs.trans (Nat.mod_eq_of_lt (by omega))
    rw [ite_eq_right (by omega), modTwice _ _ (by omega)]
    by_cases above : 18446744073709551557 ≤ s
    · rw [ite_eq_left above, ite_eq_right (by omega), hr, modTwice _ _ (by omega), ite_eq_right (by omega)]
      omega
    · rw [ite_eq_right above, ite_eq_left (by omega), hs']

theorem add_value (x y out : U64) (hx : x.val < fieldModulus) (hy : y.val < fieldModulus)
    (accepted : Fq.Insts.CoreOpsArithAddFqFq.add x y = .ok out) :
    out.val = (x.val + y.val) % fieldModulus := by
  let sum := U64.wrapping_add x y
  let reduced := U64.wrapping_sub sum 18446744073709551557#u64
  have hs : sum.val = (x.val + y.val) % 18446744073709551616 := by
    rw [U64.wrapping_add_val_eq, UScalar.size_def]
    rfl
  have hr : reduced.val = (sum.val + 59) % 18446744073709551616 := by
    rw [U64.wrapping_sub_val_eq, UScalar.size_def]
    rfl
  simp only [Fq.Insts.CoreOpsArithAddFqFq.add, modulusWord, lift, bind_ok] at accepted
  change (if sum.val < x.val then Result.ok reduced else if 18446744073709551557 ≤ sum.val
    then .ok reduced else .ok sum) = .ok out at accepted
  have math := addWords x.val y.val sum.val reduced.val hx hy hs hr
  by_cases carry : sum.val < x.val <;> by_cases above : fieldModulus ≤ sum.val <;>
    simp only [fieldModulus] at above math <;>
    simp only [carry, above, ↓reduceIte, Result.ok.injEq] at accepted math <;> simpa only [← accepted, fieldModulus] using math

private abbrev wordSize : Nat := 18446744073709551616

private def foldWord (n : Nat) : Nat := n / wordSize * 59 + n % wordSize

private theorem fold_mod (n : Nat) : foldWord n % fieldModulus = n % fieldModulus := by
  have partition := Nat.mod_add_div n wordSize
  have eq : n = foldWord n + fieldModulus * (n / wordSize) := by
    unfold foldWord fieldModulus wordSize at *
    omega
  exact (Nat.add_mul_mod_self_left (foldWord n) fieldModulus (n / wordSize)).symm.trans
    (congrArg (· % fieldModulus) eq.symm)

private theorem high_word (n : U128) :
    (U128.wrapping_shr n 64#u32).val = n.val / wordSize := by
  change (U128.wrapping_shr n 64#u32).bv.toNat = _
  rw [U128.wrapping_shr_bv_eq]
  change (n.bv >>> (64 : Nat)).toNat = _
  rw [BitVec.toNat_ushiftRight, Nat.shiftRight_eq_div_pow]
  rfl

private def foldedWord (n : U128) : U128 :=
  U128.wrapping_add
    (U128.wrapping_mul (U128.wrapping_shr n 64#u32) (UScalar.cast .U128 59#u64))
    (UScalar.cast .U128 (UScalar.cast .U64 n))

private theorem folded_value (n : U128) : (foldedWord n).val = foldWord n.val := by
  have bound := U128.le_max n
  change n.val ≤ 340282366920938463463374607431768211455 at bound
  simp only [foldedWord, U128.wrapping_add_val_eq, U128.wrapping_mul_val_eq, high_word,
    UScalar.cast_val_eq, UScalar.size_def]
  change ((n.val / wordSize * 59) % (2^128) + (n.val % wordSize) % (2^128)) % (2^128) = _
  unfold foldWord wordSize
  omega

private def correction (f : U128) : U64 :=
  U64.wrapping_mul (UScalar.cast .U64 (U128.wrapping_shr f 64#u32)) 59#u64

private theorem correction_value (n : U128) :
    (correction (foldedWord n)).val = foldWord n.val / wordSize * 59 := by
  have bound := U128.le_max n
  change n.val ≤ 340282366920938463463374607431768211455 at bound
  simp only [correction, U64.wrapping_mul_val_eq, UScalar.cast_val_eq, high_word, folded_value, UScalar.size_def]
  change ((foldWord n.val / wordSize) % wordSize * 59) % wordSize = _
  unfold foldWord wordSize
  omega

theorem reduce_value (n : U128) (out : U64) (accepted : Fq.reduce128 n = .ok out) :
    out.val = n.val % fieldModulus := by
  let f := foldedWord n
  let word := UScalar.cast .U64 f
  let low := U64.wrapping_add word (correction f)
  let wrapped := U64.wrapping_add low 59#u64
  let step := foldWord (foldWord n.val)
  have wordVal : word.val = foldWord n.val % wordSize := by
    rw [UScalar.cast_val_eq, folded_value]
    rfl
  have lowVal : low.val = step % wordSize := by
    rw [U64.wrapping_add_val_eq, wordVal, correction_value]
    unfold step foldWord wordSize
    rw [Nat.add_comm, UScalar.size_def]
    rfl
  have wrappedVal : wrapped.val = (low.val + 59) % wordSize := by
    rw [U64.wrapping_add_val_eq, UScalar.size_def]
    rfl
  have bound := U128.le_max n
  change n.val ≤ 340282366920938463463374607431768211455 at bound
  have smallCorrection : (correction f).val < wordSize := (correction f).bv.isLt
  have splitStep : step = word.val + (correction f).val := by
    rw [wordVal, correction_value, Nat.add_comm]
    rfl
  have wordBound : word.val < wordSize := word.bv.isLt
  have correctionBound : (correction f).val ≤ 3481 := by
    rw [correction_value]
    unfold foldWord wordSize
    omega
  have goalMod : n.val % fieldModulus = step % fieldModulus :=
    ((fold_mod _).trans (fold_mod n.val)).symm
  rw [goalMod]
  simp only [Fq.reduce128, foldConstant, lift, bind_ok] at accepted
  change (if low.val < word.val then Result.ok wrapped else if wrapped.val < low.val then .ok wrapped
    else .ok low) = .ok out at accepted
  unfold fieldModulus wordSize at *
  repeat' split at accepted
  all_goals rw [← Result.ok_injective accepted]
  all_goals omega

theorem mul_value (x y out : U64) (accepted : Fq.Insts.CoreOpsArithMulFqFq.mul x y = .ok out) :
    out.val = (x.val * y.val) % fieldModulus := by
  simp only [Fq.Insts.CoreOpsArithMulFqFq.mul, lift, bind_ok] at accepted
  rw [reduce_value _ out accepted, U128.wrapping_mul_val_eq, U64.cast_U128_val_eq,
    U64.cast_U128_val_eq]
  have bound : x.val * y.val < UScalar.size .U128 :=
    lt_of_le_of_lt (Nat.mul_le_mul (U64.le_max x) (U64.le_max y)) (by rw [UScalar.size_def]; decide)
  rw [Nat.mod_eq_of_lt bound]

private theorem mul_correct (x y : U64) :
    Fq.Insts.CoreOpsArithMulFqFq.mul x y =
      .ok (U64.ofNatCore ((x.val * y.val) % fieldModulus)
        (lt_trans (Nat.mod_lt _ (by decide)) (by decide))) := by
  have total : ∃ out, Fq.Insts.CoreOpsArithMulFqFq.mul x y = .ok out := by
    let product := U128.wrapping_mul (UScalar.cast .U128 x) (UScalar.cast .U128 y)
    let f := foldedWord product
    let word := UScalar.cast .U64 f
    let low := U64.wrapping_add word (correction f)
    let wrapped := U64.wrapping_add low 59#u64
    simp only [Fq.Insts.CoreOpsArithMulFqFq.mul, Fq.reduce128, foldConstant, lift, bind_ok]
    change ∃ out, (if low < word then Result.ok wrapped else if wrapped < low then .ok wrapped else .ok low) = .ok out
    by_cases carry : low < word <;> by_cases above : wrapped < low <;> simp [carry, above]
  obtain ⟨out, ok⟩ := total
  rw [ok, Result.ok.injEq, UScalar.eq_equiv, U64.ofNatCore_val_eq]
  exact mul_value x y out ok

def word (a : F) : U64 := U64.ofNatCore a.val (lt_trans a.isLt (by decide))

@[simp] private theorem add (x y : F) :
    crypto.poseidon2.width16.add (word x) (word y) = .ok (word (x + y)) := by
  unfold crypto.poseidon2.width16.add
  have total : ∃ out, Fq.Insts.CoreOpsArithAddFqFq.add (word x) (word y) = .ok out := by
    simp only [Fq.Insts.CoreOpsArithAddFqFq.add, lift, bind_ok]
    let sum := U64.wrapping_add (word x) (word y)
    by_cases carry : sum < word x <;> by_cases large : sum ≥ neo_math.field.Q <;>
      simp only [sum] at carry large <;> simp [carry, large]
  obtain ⟨out, ok⟩ := total
  rw [ok, Result.ok.injEq, UScalar.eq_equiv]
  exact add_value (word x) (word y) out x.isLt y.isLt ok

theorem add_zero_on_canonical_lane (x : U64) (canonical : x.val < fieldModulus) :
    Fq.Insts.CoreOpsArithAddFqFq.add x 0#u64 = .ok x := by
  let a : F := ⟨x.val, canonical⟩
  have same : word a = x := UScalar.eq_of_val_eq rfl
  have zero : word 0 = 0#u64 := rfl
  have h := add a 0
  simpa only [crypto.poseidon2.width16.add, add_zero, same, zero] using h

@[simp] private theorem mul (x y : F) :
    crypto.poseidon2.width16.mul (word x) (word y) = .ok (word (x * y)) := by
  exact mul_correct (word x) (word y)

theorem sbox (x : F) : crypto.poseidon2.width16.sbox (word x) = .ok (word (Poseidon2.sbox x)) := by
  simp [crypto.poseidon2.width16.sbox, Poseidon2.sbox]


def encode (s : List F) (h : s.length = 16) : Aeneas.Std.Array U64 16#usize :=
  Aeneas.Std.Array.make 16#usize (s.map word) (by simpa using h)

private theorem read {α : Type} [Inhabited α] {n : Usize} (a : Aeneas.Std.Array α n) (i : Usize)
    (h : i.val < n.val) : a.index_usize i = .ok a.val[i.val]! := by
  have hi : i.val < a.val.length := by simpa using h
  simp [Aeneas.Std.Array.index_usize, getElem?_pos a.val i.val hi, getElem!_pos a.val i.val hi]

private theorem sum4 (a b c d : F) :
    crypto.poseidon2.width16.sum4 (word a) (word b) (word c) (word d) = .ok (word ((a+b)+(c+d))) := by
  simp [crypto.poseidon2.width16.sum4]

private theorem mat4 (a b c d : F) :
    crypto.poseidon2.width16.mat4 (word a) (word b) (word c) (word d) =
      .ok (Aeneas.Std.Array.make 4#usize
        [word (2*a+3*b+c+d),word (a+2*b+3*c+d),word (a+b+2*c+3*d),word (3*a+b+c+2*d)]) := by
  simp only [crypto.poseidon2.width16.mat4,sum4,add,bind_ok]
  congr 1
  apply Aeneas.Std.Array.ext
  simp only [Aeneas.Std.Array.make_val, List.cons.injEq, and_true]
  repeat' first | constructor | apply congrArg word | ring

private theorem sixteen (s : List F) (hlen : s.length = 16) :
    ∃ a b c d e f g h i j k l m n o p : F, s = [a, b, c, d, e, f, g, h, i, j, k, l, m, n, o, p] := by
  rcases s with _ | ⟨a, s⟩
  · simp_all
  rcases s with _ | ⟨b, s⟩
  · simp_all
  rcases s with _ | ⟨c, s⟩
  · simp_all
  rcases s with _ | ⟨d, s⟩
  · simp_all
  rcases s with _ | ⟨e, s⟩
  · simp_all
  rcases s with _ | ⟨f, s⟩
  · simp_all
  rcases s with _ | ⟨g, s⟩
  · simp_all
  rcases s with _ | ⟨h, s⟩
  · simp_all
  rcases s with _ | ⟨i, s⟩
  · simp_all
  rcases s with _ | ⟨j, s⟩
  · simp_all
  rcases s with _ | ⟨k, s⟩
  · simp_all
  rcases s with _ | ⟨l, s⟩
  · simp_all
  rcases s with _ | ⟨m, s⟩
  · simp_all
  rcases s with _ | ⟨n, s⟩
  · simp_all
  rcases s with _ | ⟨o, s⟩
  · simp_all
  rcases s with _ | ⟨p, s⟩
  · simp_all
  rcases s with _ | ⟨_, _⟩
  · exact ⟨a, b, c, d, e, f, g, h, i, j, k, l, m, n, o, p, rfl⟩
  · simp_all

theorem external (s : List F) (h : s.length = 16) :
    crypto.poseidon2.width16.external (encode s h) = .ok (encode (Poseidon2.externalLayer s) (by simp [Poseidon2.externalLayer, Poseidon2.width])) := by
  obtain ⟨a, b, c, d, e, f, g, h, i, j, k, l, m, n, o, p, rfl⟩ := sixteen s h
  simp (disch := decide) [crypto.poseidon2.width16.external, read, encode, mat4, sum4, add,
    Poseidon2.externalLayer, Poseidon2.mat4, Poseidon2.width, List.range_succ,
    add_assoc]


def row (rows : List (List Nat)) (r : Nat) : List F :=
  (List.range 16).map (Poseidon2.constantAt rows r)

theorem fullRound (rows : List (List Nat)) (r : Nat) (s : List F) (hs : s.length = 16) :
    crypto.poseidon2.width16.full_round (encode s hs) (encode (row rows r) (by simp [row])) =
      .ok (encode (Poseidon2.fullRound rows r s) (by simp [Poseidon2.fullRound, Poseidon2.externalLayer, Poseidon2.width])) := by
  let next := (List.range 16).map fun i => Poseidon2.sbox (s.getD i 0 + Poseidon2.constantAt rows r i)
  have he := external next (by simp [next])
  change _ = Result.ok (encode (Poseidon2.externalLayer next) _)
  rw [← he]
  dsimp only [next]
  obtain ⟨a, b, c, d, e, f, g, h, i, j, k, l, m, n, o, p, rfl⟩ := sixteen s hs
  simp (disch := decide) [crypto.poseidon2.width16.full_round, row, read, encode, add, sbox, List.range_succ]

def diagonal : List F := (List.range 16).map fun i => Poseidon2.ofNat (Poseidon2.internalDiagonal.getD i 0)

theorem partialRound (r : Nat) (s : List F) (hs : s.length = 16) :
    crypto.poseidon2.width16.partial_round (encode s hs) (word (Poseidon2.ofNat (Poseidon2.internalConstants.getD r 0)))
      (encode diagonal (by simp [diagonal])) =
    .ok (encode (Poseidon2.partialRound r s)
      (by simp [Poseidon2.partialRound, Poseidon2.internalLayer, Poseidon2.width])) := by
  obtain ⟨a, b, c, d, e, f, g, h, i, j, k, l, m, n, o, p, rfl⟩ := sixteen s hs
  simp (disch := decide) [crypto.poseidon2.width16.partial_round, read, encode, add, mul, sbox, diagonal,
    Poseidon2.partialRound, Poseidon2.internalLayer, Poseidon2.width, List.range_succ,
    Aeneas.Std.Array.update, sum4, add_assoc]


private abbrev Fixed := {s : List F // s.length = 16}
private abbrev Words := Aeneas.Std.Array U64 16#usize
private abbrev packed (s : Fixed) : Words := encode s.val s.property

private def iterate (step : Nat → Fixed → Fixed) (i n : Nat) (s : Fixed) : Fixed :=
  (List.range' i n).foldl (fun acc j => step j acc) s

private theorem loop_range (count : Usize) (step : Nat → Fixed → Fixed)
    (body : Words × Usize → Result (ControlFlow (Words × Usize) Words))
    (more : ∀ (s : Fixed) (i : Usize), i.val < count.val →
      body (packed s, i) = .ok (.cont (packed (step i.val s), i.wrapping_add 1#usize)))
    (stop : ∀ (s : Fixed) (i : Usize), i.val = count.val →
      body (packed s, i) = .ok (.done (packed s)))
    (n : Nat) (i : Usize) (s : Fixed) (len : i.val + n = count.val) :
    loop body (packed s, i) = .ok (packed (iterate step i.val n s)) := by
  induction n generalizing i s with
  | zero =>
    rw [loop, stop s i (by omega)]
    simp [iterate]
  | succ n ih =>
    have live : i.val < count.val := by omega
    have inc : (i.wrapping_add 1#usize).val = i.val + 1 := by
      rw [Usize.wrapping_add_val_eq]
      apply Nat.mod_eq_of_lt
      exact lt_of_le_of_lt live (by simpa only [Usize.bv_toNat, UScalar.size_def, UScalarTy.Usize_numBits_eq] using count.bv.isLt)
    rw [loop, more s i live]
    simp only [bind_ok]
    have rest := ih (i.wrapping_add 1#usize) (step i.val s) (by rw [inc]; omega)
    simpa only [iterate, List.range'_succ, List.foldl_cons, inc] using rest

private def outerStep (rows : List (List Nat)) (i : Nat) (s : Fixed) : Fixed :=
  ⟨Poseidon2.fullRound rows i s.val, by simp [Poseidon2.fullRound, Poseidon2.externalLayer, Poseidon2.width]⟩

private def innerStep (i : Nat) (s : Fixed) : Fixed :=
  ⟨Poseidon2.partialRound i s.val, by simp [Poseidon2.partialRound, Poseidon2.internalLayer, Poseidon2.width]⟩

private def outerTable (rows : List (List Nat)) : Aeneas.Std.Array Words 4#usize :=
  Aeneas.Std.Array.make 4#usize ((List.range 4).map fun i => encode (row rows i) (by simp [row])) (by simp)

private def innerTable : Aeneas.Std.Array U64 22#usize :=
  Aeneas.Std.Array.make 22#usize ((List.range 22).map fun i => word (Poseidon2.ofNat (Poseidon2.internalConstants.getD i 0))) (by simp)

private theorem arrayMapIndex {α : Type} (n i : Usize) (f : Nat → α) (hi : i.val < n.val) :
    (Aeneas.Std.Array.make n ((List.range n.val).map f) (by simp)).index_usize i = .ok (f i.val) := by
  simp [Aeneas.Std.Array.index_usize, hi]

private theorem fullRounds (rows : List (List Nat)) (s : Fixed) :
    crypto.poseidon2.width16.full_rounds (packed s) (outerTable rows) =
      .ok (packed (iterate (outerStep rows) 0 4 s)) := by
  unfold crypto.poseidon2.width16.full_rounds crypto.poseidon2.width16.full_rounds_loop
  apply loop_range 4#usize (outerStep rows)
  · intro state i live
    have readRow := arrayMapIndex 4#usize i (fun j => encode (row rows j) (by simp [row])) live
    change (outerTable rows).index_usize i = _ at readRow
    have cond : i < 4#usize := live
    simp only [crypto.poseidon2.width16.full_rounds_loop.body, ite_eq_left cond, readRow, bind_ok, packed,
      fullRound, lift, outerStep]
  · intro state i ended
    have cond : ¬i < 4#usize := by simp only [UScalar.lt_equiv, ended, lt_self_iff_false, not_false_eq_true]
    simp [crypto.poseidon2.width16.full_rounds_loop.body, cond]
  · rfl

private theorem innerRounds (s : Fixed) :
    crypto.poseidon2.width16.permute_loop (packed s) (encode diagonal (by simp [diagonal])) innerTable 0#usize =
      .ok (packed (iterate innerStep 0 22 s)) := by
  unfold crypto.poseidon2.width16.permute_loop
  apply loop_range 22#usize innerStep
  · intro state i live
    have readWord := arrayMapIndex 22#usize i (fun j => word (Poseidon2.ofNat (Poseidon2.internalConstants.getD j 0))) live
    change innerTable.index_usize i = _ at readWord
    have cond : i < 22#usize := live
    simp only [crypto.poseidon2.width16.permute_loop.body, ite_eq_left cond, readWord, bind_ok, packed,
      partialRound, lift, innerStep]
  · intro state i ended
    have cond : ¬i < 22#usize := by simp only [UScalar.lt_equiv, ended, lt_self_iff_false, not_false_eq_true]
    simp [crypto.poseidon2.width16.permute_loop.body, cond]
  · rfl


private theorem iterate_val (f : Nat → Fixed → Fixed) (g : Nat → List F → List F)
    (same : ∀ i s, (f i s).val = g i s.val) (n : Nat) (s : Fixed) :
    (iterate f 0 n s).val = Poseidon2.rounds g n s.val := by
  unfold iterate Poseidon2.rounds
  rw [List.range_eq_range']
  generalize List.range' 0 n = indices
  induction indices generalizing s with
  | nil => rfl
  | cons i rest ih =>
    simp only [List.foldl_cons, ih, same]

private theorem instanceConstants :
    crypto.poseidon2_constants.INSTANCE_16 =
      ⟨outerTable Poseidon2.initialConstants, outerTable Poseidon2.terminalConstants,
        innerTable, encode diagonal (by simp [diagonal])⟩ := by
  unfold crypto.poseidon2_constants.INSTANCE_16
  rfl

theorem permute (s : List F) (hs : s.length = 16) :
    crypto.poseidon2.permute_state (encode s hs) = .ok (encode (Poseidon2.permute s) (Poseidon2.permute_length s)) := by
  let start : Fixed := ⟨Poseidon2.externalLayer s, by simp [Poseidon2.externalLayer, Poseidon2.width]⟩
  have layer : crypto.poseidon2.width16.external (encode s hs) = .ok (packed start) := external s hs
  unfold crypto.poseidon2.permute_state crypto.poseidon2.width16.permute
  simp only [layer, instanceConstants, bind_ok,
    fullRounds, innerRounds]
  have outer (rows : List (List Nat)) (t : Fixed) :
      (iterate (outerStep rows) 0 4 t).val = Poseidon2.rounds (Poseidon2.fullRound rows) 4 t.val :=
    iterate_val _ _ (fun _ _ => rfl) _ t
  have inner (t : Fixed) :
      (iterate innerStep 0 22 t).val = Poseidon2.rounds Poseidon2.partialRound 22 t.val :=
    iterate_val _ _ (fun _ _ => rfl) _ t
  apply congrArg Result.ok
  apply Aeneas.Std.Array.ext
  simp only [packed, encode, Aeneas.Std.Array.make_val, outer, inner]
  rfl

open Lean Elab Command in
run_cmd do
  let axioms ← liftCoreM <| collectAxioms ``permute
  unless axioms.toList.all ([``propext, ``Classical.choice, ``Quot.sound].contains ·) do
    throwError m!"Unexpected assumptions in the Poseidon2 permutation proof: {axioms}"

#print axioms permute

end Nightstream.PoseidonReplay
