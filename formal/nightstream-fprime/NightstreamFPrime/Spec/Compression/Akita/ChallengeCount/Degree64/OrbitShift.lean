import NightstreamFPrime.Spec.Compression.Akita.ChallengeCount.SignedPermutation
import Mathlib.Analysis.SpecialFunctions.Trigonometric.Basic

/-! Each of the 128 rotations by `π/64` is a signed permutation of the 64 coefficients, so each
rotation has the same count of assignments above a threshold. -/

namespace NightstreamFPrime.Spec.Compression.Akita.ChallengeCount.OrbitShift

open Histogram Finset
open scoped Classical

theorem digitValue_flip (flip : Bool) (a : Digit) :
    digitValue (flipDigit flip a) = if flip then -digitValue a else digitValue a := by
  cases flip <;> fin_cases a <;> decide

def unwrapped (k : Fin 128) (j : Fin 64) : ℤ := (j.val : ℤ)-k.val

def index (k : Fin 128) (j : Fin 64) : Fin 64 :=
  ⟨((unwrapped k j)%64).toNat, by
    have h := Int.emod_lt_of_pos (unwrapped k j) (by decide : (0:ℤ)<64)
    omega⟩

def sign (k : Fin 128) (j : Fin 64) : Bool := decide (((unwrapped k j)/64)%2=1)

theorem index_cast (k : Fin 128) (j : Fin 64) : ((index k j).val : ℤ) = (unwrapped k j)%64 :=
  Int.toNat_of_nonneg (Int.emod_nonneg _ (by decide))

theorem index_injective (k : Fin 128) : Function.Injective (index k) := by
  intro a b eq
  have same := congrArg (fun i : Fin 64 => (i.val : ℤ)) eq
  rw [index_cast,index_cast] at same
  have ha := Int.emod_add_mul_ediv (unwrapped k a) 64
  have hb := Int.emod_add_mul_ediv (unwrapped k b) 64
  have al := a.isLt
  have bl := b.isLt
  unfold unwrapped at ha hb same
  apply Fin.ext
  omega

noncomputable def perm (k : Fin 128) : Equiv.Perm (Fin 64) :=
  Equiv.ofBijective (index k) ⟨index_injective k, Finite.injective_iff_surjective.mp (index_injective k)⟩

theorem cosine_index (k : Fin 128) (j : Fin 64) :
    Real.cos (Real.pi*((j.val:ℝ)-k.val)/64) =
      if sign k j then -Real.cos (Real.pi*(index k j).val/64)
      else Real.cos (Real.pi*(index k j).val/64) := by
  let q : ℤ := (unwrapped k j)/64
  have eq := Int.emod_add_mul_ediv (unwrapped k j) 64
  rw [← index_cast] at eq
  have eqR' : ((index k j).val:ℝ)+64*(q:ℝ) = (unwrapped k j : ℝ) := by
    have castEq := congrArg (fun n : ℤ => (n : ℝ)) eq
    simpa only [Int.cast_add, Int.cast_mul, Int.cast_natCast, Int.cast_ofNat] using castEq
  have eqR : ((index k j).val:ℝ)+64*(q:ℝ) = (j.val:ℝ)-k.val := by
    simpa only [unwrapped, Int.cast_sub, Int.cast_natCast] using eqR'
  have split := Int.emod_add_mul_ediv q 2
  have splitR : ((q%2:ℤ):ℝ) + 2*((q/2:ℤ):ℝ) = (q:ℝ) := by exact_mod_cast split
  have angle : Real.pi*((j.val:ℝ)-k.val)/64 =
      Real.pi*(index k j).val/64 + ((q%2:ℤ):ℝ)*Real.pi + ((q/2:ℤ):ℝ)*(2*Real.pi) := by
    rw [← eqR,← splitR]
    ring
  rw [angle,Real.cos_add_int_mul_two_pi]
  rcases Int.emod_two_eq_zero_or_one q with even | odd
  · have sign' : sign k j = false := by
      change decide (q%2=1) = false
      simp [even]
    simp [sign', even]
  · have sign' : sign k j = true := by
      change decide (q%2=1) = true
      simp [odd]
    simp [sign', odd, Real.cos_add_pi]

noncomputable def realScore (k : Fin 128) (f : Fin 64 → Digit) : ℝ :=
  ∑ j, (digitValue (f j):ℝ)*Real.cos (Real.pi*((j.val:ℝ)-k.val)/64)

theorem realScore_perm (k : Fin 128) (f : Fin 64 → Digit) :
    realScore k (relocate (perm k) (sign k) f) = realScore 0 f := by
  calc
    _ = ∑ j : Fin 64, (digitValue (f ((perm k) j)):ℝ)*Real.cos (Real.pi*(((perm k) j).val:ℝ)/64) := by
      unfold realScore
      refine sum_congr rfl fun j _ => ?_
      have idx : (perm k) j = index k j := rfl
      simp only [relocate, Equiv.coe_fn_mk, digitValue_flip, cosine_index, idx]
      cases (sign k j) <;> simp
    _ = realScore 0 f := by
      unfold realScore
      simp only [Fin.val_zero, Nat.cast_zero, sub_zero]
      exact Equiv.sum_comp (perm k)
        (fun j : Fin 64 => (digitValue (f j) : ℝ) * Real.cos (Real.pi * j.val / 64))

noncomputable def tail (threshold : ℝ) (k : Fin 128) : Finset (Fin 64 → Digit) :=
  (assignments 64 31 11).filter fun f => threshold < realScore k f

theorem tail_same (threshold : ℝ) (k : Fin 128) : (tail threshold k).card = (tail threshold 0).card := by
  refine (card_equiv (relocate (perm k) (sign k)) fun f => ?_).symm
  rw [tail, tail, mem_filter, mem_filter, assignments, mem_filter, mem_filter,
    countOne_relocate, countTwo_relocate, realScore_perm]
  simp only [mem_univ]

noncomputable def orbitHits (threshold : ℝ) (f : Fin 64 → Digit) : Finset (Fin 128) :=
  univ.filter fun k => threshold < realScore k f

theorem sum_orbitHits (threshold : ℝ) :
    ∑ f ∈ assignments 64 31 11, (orbitHits threshold f).card = 128*(tail threshold 0).card := by
  classical
  unfold orbitHits
  simp only [card_filter]
  rw [sum_comm]
  simp only [← card_filter]
  change (∑ k : Fin 128, (tail threshold k).card) = _
  simp [tail_same]

end NightstreamFPrime.Spec.Compression.Akita.ChallengeCount.OrbitShift
