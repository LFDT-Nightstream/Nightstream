import PermutationReplay
import SourceResult
import NightstreamFPrime.Lifecycle.XOut

open nightstream Aeneas Aeneas.Std Result ControlFlow Error
open NightstreamFPrime.Spec NightstreamFPrime.Lifecycle Fin.CommRing
open NightstreamFPrime.Lifecycle.PaperAlgebra NightstreamFPrime.Spec.Folding.PiCCS.PaperJoint
open Nightstream.PoseidonReplay CompressionTrace neo_transcript neo_math.field

namespace FreshReplay.Prior

def cell (input : List U64) (i : Nat) : F :=
  Poseidon2.ofNat (input.getD i 0#u64).val

def partialWord (input : List U64) (start count : Nat) : F :=
  (List.range count).foldl (fun acc bit =>
    acc + Poseidon2.ofNat (2^bit) * cell input (start + bit % 64)) 0

def words (input : List U64) : List F :=
  List.ofFn fun word : Fin 4 => partialWord input (1 + word.val * 64) 64

private theorem foldStep (input : List U64) (start b : Nat) (small : b < 64) :
    partialWord input start (b+1) =
      partialWord input start b + Poseidon2.ofNat (2^b) * cell input (start+b) := by
  simp [partialWord, List.range_succ, Nat.mod_eq_of_lt small]

private theorem contribution (v w x product sum : U64) (a : F) (b : Nat)
    (acc : v.val = a.val) (weight : w.val = 2^b)
    (hm : Fq.Insts.CoreOpsArithMulFqFq.mul w x = .ok product)
    (ha : Fq.Insts.CoreOpsArithAddFqFq.add v product = .ok sum) :
    sum.val = (a + Poseidon2.ofNat (2^b) * Poseidon2.ofNat x.val).val := by
  have multiplied := mul_value _ _ _ hm
  have added := add_value _ _ _ (acc ▸ a.isLt) (multiplied ▸ Nat.mod_lt _ (by decide)) ha
  change sum.val = (a.val + ((2^b % fieldModulus) * (x.val % fieldModulus)) % fieldModulus) % fieldModulus
  simpa only [acc, weight, multiplied, Nat.mul_mod_mod, Nat.mod_mul_mod] using added

private theorem weightValue (bit : Usize) (small : bit.val < 64) (w : U64)
    (h : Fq.new (U64.wrapping_shl 1#u64 (UScalar.cast .U32 bit)) = .ok w) :
    w.val = 2 ^ bit.val := by
  have cast : (UScalar.cast .U32 bit).val = bit.val := by
    rw [UScalar.cast_val_eq, Nat.mod_eq_of_lt]
    change bit.val < 4294967296
    omega
  let x := U64.wrapping_shl 1#u64 (UScalar.cast .U32 bit)
  have bound : 2 ^ bit.val ≤ 2^63 := Nat.pow_le_pow_right (by decide) (by omega)
  have hx : x.val = 2^bit.val := by
    change (U64.wrapping_shl 1#u64 (UScalar.cast .U32 bit)).bv.toNat = _
    rw [U64.wrapping_shl_bv_eq, cast, Nat.mod_eq_of_lt small]
    change ((1#64 : BitVec 64) <<< bit.val).toNat = _
    rw [BitVec.toNat_shiftLeft, Nat.shiftLeft_eq]
    change (1 * 2 ^ bit.val) % (2^64) = _
    rw [one_mul, Nat.mod_eq_of_lt (by omega)]
  have hq : ¬x ≥ neo_math.field.Q := by
    rw [show neo_math.field.Q = 18446744073709551557#u64 by unfold neo_math.field.Q neo_params.nightstream_p64_k14.Q; rfl]
    change ¬x.val ≥ 18446744073709551557
    omega
  change Fq.new x = .ok w at h
  simp only [Fq.new, hq, ↓reduceIte, Result.ok.injEq] at h
  exact h ▸ hx

private theorem loop_word (input : Slice U64) (start : Usize) (value out : U64) (bit : Usize) (base : start.val ≤ 193) (room : bit.val ≤ 64)
    (acc : value.val = (partialWord input.val start.val bit.val).val)
    (h : prior_word_loop input start value bit = .ok out) :
    out.val = (partialWord input.val start.val 64).val := by
  unfold prior_word_loop loop at h
  obtain ⟨step, body, tail⟩ := returned h
  unfold prior_word_loop.body at body
  dsimp only at body
  split at body
  next small =>
    change bit.val < 64 at small
    simp only [lift, Std.bind_ok] at body
    let i := start.wrapping_add bit
    have hi : i.val = start.val + bit.val := by
      rw [Usize.wrapping_add_val_eq, Nat.mod_eq_of_lt]
      have limit : 300 < UScalar.size .Usize := UScalar.hSize (300#usize)
      omega
    have hn : (bit.wrapping_add 1#usize).val = bit.val + 1 := by
      rw [Usize.wrapping_add_val_eq, Nat.mod_eq_of_lt]
      · rfl
      · have lim : 300 < UScalar.size .Usize := UScalar.hSize (300#usize)
        change bit.val + 1 < _
        omega
    obtain ⟨next, update, body⟩ := returned body
    cases Result.ok.injEq.mp body
    have inv : next.val = (partialWord input.val start.val (bit.val+1)).val := by
      rw [foldStep _ _ _ small]
      change (if i < input.len then _ else _) = _ at update
      split at update
      next inside =>
        change i.val < input.val.length at inside
        obtain ⟨weight, hw, update⟩ := returned update
        obtain ⟨x, hx, update⟩ := returned update
        obtain ⟨p, hm, ha⟩ := returned update
        have get := Slice.index_usize_spec input i inside
        rw [hx, WP.spec_ok] at get
        have cellEq : cell input.val (start.val+bit.val) = Poseidon2.ofNat x.val := by
          rw [← hi, cell, ← List.getElem_eq_getD (h := inside), get]
        rw [cellEq]
        exact contribution _ _ _ _ _ _ _ acc (weightValue bit small _ hw) hm ha
      next outside =>
        change ¬i.val < input.val.length at outside
        cases Result.ok.injEq.mp update
        have zero : cell input.val (start.val + bit.val) = 0 := by
          rw [← hi, cell, List.getD_eq_getElem?_getD, List.getElem?_eq_none (by omega)]
          rfl
        simpa [zero] using acc
    apply loop_word input start next out (bit.wrapping_add 1#usize) base (by omega) (by rwa [hn]) tail
  next stop =>
    change ¬bit.val < 64 at stop
    cases Result.ok.injEq.mp body
    cases Result.ok.injEq.mp tail
    rwa [show bit.val = 64 by omega] at acc
termination_by 64-bit.val
decreasing_by omega

private theorem wordValue (input : Slice U64) (start : Usize) (base : start.val ≤ 193)
    (out : U64) (h : prior_word input start = .ok out) :
    out.val = (partialWord input.val start.val 64).val := by
  have zero : Fq.new 0#u64 = .ok 0#u64 := by unfold Fq.new neo_math.field.Q neo_params.nightstream_p64_k14.Q; rfl
  simp only [prior_word, zero, Std.bind_ok] at h
  exact loop_word input start _ _ _ base (by decide) rfl h

theorem digest_words (input : Slice U64) (digest : Array U64 4#usize)
    (call : prior_digest_v1_2 input = .ok digest) :
    digest.val = (words input.val).map word := by
  unfold prior_digest_v1_2 at call
  obtain ⟨a, ha, call⟩ := returned call
  obtain ⟨b, hb, call⟩ := returned call
  obtain ⟨c, hc, call⟩ := returned call
  obtain ⟨d, hd, call⟩ := returned call
  cases Result.ok.injEq.mp call
  have modeled (start : Usize) (base : start.val ≤ 193) (out : U64) (h : prior_word input start = .ok out) :
      out = word (partialWord input.val start.val 64) := by
    apply UScalar.eq_of_val_eq
    exact wordValue _ _ base _ h
  change [a,b,c,d] = [word (partialWord _ 1 64), word (partialWord _ 65 64),
    word (partialWord _ 129 64), word (partialWord _ 193 64)]
  rw [modeled _ (by decide) _ ha, modeled _ (by decide) _ hb, modeled _ (by decide) _ hc, modeled _ (by decide) _ hd]
  rfl

theorem words_eq_decodeHash (input : List U64) (width : Nat)
    (fits : ringDegree * publicRingColumns ≤ RingCarrierLayout.carrierWidth width) :
    words input = decodeHash (logicalWidth := width) (publicFits := fits)
      (fun i => cell input i.val) := by
  rfl

end FreshReplay.Prior

open Lean Elab Command in
run_cmd do
  let allowed := [``propext, ``Classical.choice, ``Quot.sound]
  let proofs := [``FreshReplay.Prior.digest_words, ``FreshReplay.Prior.words_eq_decodeHash]
  for decl in proofs do
    let deps ← liftCoreM <| collectAxioms decl
    let extra := deps.toList.filter (!allowed.contains ·)
    unless extra.isEmpty do throwError m!"Unexpected assumptions in {decl}: {extra}"
