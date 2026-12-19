import K30ChangeTerminalRing

/-! # DR-039. Terminal interpolation and the two coordinates of each packed slot -/

set_option autoImplicit false
set_option maxRecDepth 16384
set_option maxHeartbeats 1500000
set_option synthInstance.maxSize 512

namespace ProtogaLattice.Akita.K30.Change.Wire.Opening.RingChecks

open Exec Exec.IVC Exec.IVC.Lane CompressedArgument AkitaTerminalCheck
open NightstreamFPrime.Spec.Compression.Akita
open NightstreamFPrime.Spec.Compression.Lib (eqAt)
attribute [local instance] Circuit.fact_nonSquare_v1
local instance : Fact (Nat.Prime NightstreamFPrime.Spec.fieldModulus) :=
  ⟨NightstreamFPrime.Spec.FieldPrime.fieldModulus_natPrime⟩
local instance : Algebra Zq E := inferInstanceAs (Algebra (ZMod Memory.fieldModulus) E)
local instance : Degree2 E := Fresh24.challengeDegreeTwo

noncomputable section

theorem lagrange_eq (point : List E) (i : ℕ) : lagrange point i = eqAt point i := by
  induction point generalizing i with
  | nil => rfl
  | cons x xs ih =>
    rw [eqAt, ← ih, lagrange, lagrange, List.zipIdx_cons, List.zipIdx_succ,
      List.map_cons, List.prod_cons, List.map_map]
    simp only [Function.comp_def, Nat.testBit_succ, Nat.testBit_zero, decide_eq_true_eq]

theorem re (x : E) : Degree2.re x = toZ x.re := rfl
theorem im (x : E) : Degree2.im x = toZ x.im := rfl

theorem embedding (x : E) : ring (embedScalar x) = subfield (m := 16) (by rfl) x := by
  apply ext_coeff
  intro n lt
  rw [show coeff (ring (embedScalar x)) n = _ from ring_coeff (embedScalar x) ⟨n, lt⟩,
    embedScalar, RqC.coeff_ofFn, subfield_apply, coeff_add, coeff_smul, coeff_smul,
    NightstreamFPrime.Spec.Compression.Akita.fixed, coeff_sub, coeff_one, coeff_root_pow (by decide) lt, coeff_root_pow (by decide) lt,
    re, im]
  simp only [show 3 * 16 = 48 by rfl]
  split_ifs <;> try omega
  · erw [mul_one, sub_zero, mul_zero, add_zero]
  · erw [mul_zero, zero_add, sub_zero, mul_one]
  · erw [Exec.toZ_neg, mul_zero, zero_add, zero_sub, mul_neg, mul_one]
    rfl
  · erw [Exec.toZ_zero, mul_zero, add_zero]
    rfl

theorem half : toZ (Fin.ofNat Params.v1Modulus 9223372036854775779) = (2 : Zq)⁻¹ := by
  rw [toZ_ofNat]
  apply eq_inv_of_mul_eq_one_left
  change ((9223372036854775779 : ℕ) : ZMod Params.v1Modulus) * 2 = 1
  rw [show (2 : ZMod Params.v1Modulus) = ((2 : ℕ) : ZMod Params.v1Modulus) by norm_num, ← Nat.cast_mul]
  rw [show 9223372036854775779 * 2 = Params.v1Modulus + 1 by decide, Nat.cast_add, ZMod.natCast_self]
  simp

theorem unpack_re (a : Rq 64) (n : ℕ) (h : slot 16 n < 64) :
    Degree2.re (unpack 64 16 n a : E) = coeff a (slot 16 n) := by
  rw [unpack, LinearMap.smul_apply, LinearMap.comp_apply, LinearMap.mulRight_apply,
    Degree2.re_smul]
  simp only [traceForm, LinearMap.coe_mk, AddHom.coe_mk, Degree2.re_pair,
    coeff_mul_conj_root_pow a h]
  rw [← mul_assoc, inv_mul_cancel₀ (by decide), one_mul]

theorem unpack_im (a : Rq 64) (n : ℕ) (h : slot 16 n < 64) :
    Degree2.im (unpack 64 16 n a : E) = coeff (fixed 64 16 * a) (slot 16 n) * (2 : Zq)⁻¹ := by
  rw [unpack, LinearMap.smul_apply, LinearMap.comp_apply, LinearMap.mulRight_apply,
    Degree2.im_smul]
  simp only [traceForm, LinearMap.coe_mk, AddHom.coe_mk, Degree2.im_pair, ← mul_assoc,
    coeff_mul_conj_root_pow _ h]
  rw [mul_comm _ (coeff _ _)]
  congr 1
  apply eq_inv_of_mul_eq_one_left
  rw [mul_assoc, show ((16 : ℕ) : Zq) * 2 = ((2 * 16 : ℕ) : Zq) by norm_num, inv_mul_cancel₀ (by decide)]


private theorem shifted (a : Rq 64) (n : ℕ) (h : n < 64) :
    coeff (fixed 64 16 * a) n =
      (if n < 16 then -coeff a (64+n-16) else coeff a (n-16)) -
      (if n < 48 then -coeff a (64+n-48) else coeff a (n-48)) := by
  rw [NightstreamFPrime.Spec.Compression.Akita.fixed, sub_mul, coeff_sub,
    coeff_root_pow_mul (by decide) _ h, coeff_root_pow_mul (by decide) _ h]

theorem psiSlot_low (x : AkitaTerminalCheck.Ring) (i : Fin 16) :
    psiSlot x i false = unpack 64 16 i.val (ring x) := by
  have sl : slot 16 i.val = i.val := ite_eq_left i.isLt
  have lt : slot 16 i.val < 64 := by omega
  apply Degree2.ext
  · rw [re, unpack_re _ _ lt, sl, ring_coeff x ⟨i.val, by omega⟩]
    rfl
  · rw [im, unpack_im _ _ lt, sl, shifted _ _ (by omega), ite_eq_left i.isLt,
      ite_eq_left (by omega : i.val < 48),
      show 64 + i.val - 16 = i.val + 48 by omega, show 64 + i.val - 48 = i.val + 16 by omega]
    simp only [psiSlot, Bool.false_eq_true, ↓reduceIte, toZ_mul, toZ_sub, half]
    erw [ring_coeff x ⟨i.val + 48, by omega⟩, ring_coeff x ⟨i.val + 16, by omega⟩]
    erw [neg_sub_neg]
    rfl

theorem psiSlot_high (x : AkitaTerminalCheck.Ring) (i : Fin 16) :
    psiSlot x i true = unpack 64 16 (16 + i.val) (ring x) := by
  have sl : slot 16 (16 + i.val) = i.val + 32 := by unfold slot; split <;> omega
  have lt : slot 16 (16 + i.val) < 64 := by omega
  apply Degree2.ext
  · rw [re, unpack_re _ _ lt, sl]
    erw [ring_coeff x ⟨i.val + 32, by omega⟩]
    rfl
  · rw [im, unpack_im _ _ lt, sl, shifted _ _ (by omega), ite_eq_right (by omega : ¬ i.val + 32 < 16),
      ite_eq_left (by omega : i.val + 32 < 48), show i.val + 32 - 16 = i.val + 16 by omega,
      show 64 + (i.val + 32) - 48 = i.val + 48 by omega]
    simp only [psiSlot, ↓reduceIte, toZ_mul, toZ_add, half]
    erw [ring_coeff x ⟨i.val + 16, by omega⟩, ring_coeff x ⟨i.val + 48, by omega⟩]
    erw [sub_neg_eq_add]
    rfl

end

end ProtogaLattice.Akita.K30.Change.Wire.Opening.RingChecks

#audit_axioms ProtogaLattice.Akita.K30.Change.Wire.Opening.RingChecks.lagrange_eq
#audit_axioms ProtogaLattice.Akita.K30.Change.Wire.Opening.RingChecks.re
#audit_axioms ProtogaLattice.Akita.K30.Change.Wire.Opening.RingChecks.im
#audit_axioms ProtogaLattice.Akita.K30.Change.Wire.Opening.RingChecks.embedding
#audit_axioms ProtogaLattice.Akita.K30.Change.Wire.Opening.RingChecks.half
#audit_axioms ProtogaLattice.Akita.K30.Change.Wire.Opening.RingChecks.unpack_re
#audit_axioms ProtogaLattice.Akita.K30.Change.Wire.Opening.RingChecks.unpack_im
#audit_axioms ProtogaLattice.Akita.K30.Change.Wire.Opening.RingChecks.psiSlot_low
#audit_axioms ProtogaLattice.Akita.K30.Change.Wire.Opening.RingChecks.psiSlot_high
