import tests.Whiteout.NativeCompleteness
import tests.Whiteout.JointPrivacy

/-! # Uniformity of the native quadratic coefficient under a fresh packed mask -/

namespace Whiteout.PrivateRing

open ProtogaLattice.Exec ProtogaLattice.Exec.IVC.Lane CompressedArgument
open ProtogaLattice.Compression.Lib ProtogaLattice.Math FiatShamir
open Native Privacy
attribute [local instance] Circuit.fact_nonSquare_v1 Native.baseModule
noncomputable section

private def zeroRing (x : Fin 63 → E) : Native.ExtRing :=
  (Nega.cf E 64).symm (Fin.cons 0 x)

private theorem ct_zeroRing (x : Fin 63 → E) : ct (zeroRing x) = 0 := by
  change Nega.cf E 64 _ 0 = _
  simp [zeroRing]

private theorem coeff_zeroRing (x : Fin 63 → E) (i : Fin 63) :
    coeff i.succ (zeroRing x) = x i := by
  change Nega.cf E 64 _ i.succ = _
  simp [zeroRing]

private theorem zeroRing_high (r : ExtRing) (hr : ct r = 0) :
    zeroRing (fun i : Fin 63 => coeff i.succ r) = r := by
  apply (Nega.cf E 64).injective
  funext i
  exact Fin.cases ((ct_zeroRing _).trans hr.symm) (fun j => coeff_zeroRing _ j) i

private def zeroRingEquiv : (Fin 63 → E) ≃ {r : ExtRing // ct r = 0} where
  toFun x := ⟨zeroRing x,ct_zeroRing x⟩
  invFun z i := coeff i.succ z.val
  left_inv x := funext (coeff_zeroRing x)
  right_inv z := Subtype.ext (zeroRing_high z.val z.property)

private theorem affine_uniform (a : E) (ha : a ≠ 0) (r : ExtRing) (hr : ct r = 0)
    (observe : ExtRing → ℝ) :
    average (fun x => observe (scalar a * zeroRing x + r)) =
      average (fun x => observe (zeroRing x)) := by
  let shift := fun (x : Fin 63 → E) (i : Fin 63) => a * x i + coeff i.succ r
  have injective : Function.Injective shift := by
    intro x y h
    funext i
    exact mul_left_cancel₀ ha (add_right_cancel (congrFun h i))
  let perm := Equiv.ofBijective shift
    ((Fintype.bijective_iff_injective_and_card _).mpr ⟨injective, rfl⟩)
  have split (x : Fin 63 → E) : scalar a * zeroRing x + r = zeroRing (perm x) := by
    have hct : ct (scalar a * zeroRing x + r) = 0 := by
      rw [map_add,hr,ct,coeff_scalar_mul]
      exact (congrArg (fun c => a * c + 0) (ct_zeroRing x)).trans (by simp)
    refine (zeroRing_high _ hct).symm.trans (congrArg zeroRing ?_)
    funext i
    rw [map_add,coeff_scalar_mul,coeff_zeroRing]
    rfl
  simp only [split,average]
  rw [Equiv.sum_comp perm (fun x => observe (zeroRing x))]

variable {n : ℕ} (rel : Residual.Relation E) (pre : Native.Prefix) (rho : Fin 11 → E)

private def remainder (s : Vec n) :=
  ∑ l ∈ (Finset.range (2^11)).erase 0,
    scalar (weight (List.ofFn rho) l) * Native.rows rel pre l (1,s) (1,s)

private theorem compiled_split (s : Vec n) :
    compiled rel pre rho (1,s) (1,s) =
      scalar (weight (List.ofFn rho) 0) * packed 99 24 (1,s) + remainder rel pre rho s := by
  rw [← compiled_eq,aggregate,List.length_ofFn,cubeSum_eq_sum_range,
    LinearMap.sum_apply,LinearMap.sum_apply]
  change (∑ l ∈ Finset.range (2^11),
    scalar (weight (List.ofFn rho) l) * Native.rows rel pre l (1,s) (1,s)) = _
  rw [← Finset.add_sum_erase _ _ (show 0 ∈ Finset.range (2^11) by simp)]
  rw [show Native.rows (n := n) rel pre 0 = affine (packed 99 24) from rfl,affine_apply]
  rfl

private theorem remainder_ct (s : Vec n) (aligned : Aligned rel) (valid : Decoded rel pre s) :
    ct (remainder rel pre rho s) = 0 := by
  have ok := encode_rows rel pre aligned valid
  rw [remainder,map_sum]
  apply Finset.sum_eq_zero
  intro l hl
  have bound := Finset.mem_range.mp (Finset.mem_of_mem_erase hl)
  rw [ct,coeff_scalar_mul]
  exact mul_eq_zero_of_right _ (ok l bound)

private def FixedRows (s : (Fin 63 → E) → Vec n) : Prop :=
  ∀ x l, l ≠ 0 → l < 2^11 →
    Native.rows rel pre l (1,s x) (1,s x) = Native.rows rel pre l (1,s 0) (1,s 0)

private theorem remainder_fixed (s : (Fin 63 → E) → Vec n)
    (fixed : FixedRows rel pre s) (x : Fin 63 → E) :
    remainder rel pre rho (s x) = remainder rel pre rho (s 0) := by
  apply Finset.sum_congr rfl
  intro l hl
  obtain ⟨ne,mem⟩ := Finset.mem_erase.mp hl
  rw [fixed x l ne (Finset.mem_range.mp mem)]

variable {T : Type} [AddCommGroup T] [Module ChallengeRing T]

private theorem e2_uniform (p : Linear n T) (s y : (Fin 63 → E) → Vec n)
    (aligned : Aligned rel) (valid : Decoded rel pre (s 0))
    (mask : ∀ x, packed 99 24 (1,s x) = zeroRing x)
    (fixed : FixedRows rel pre s) (observe : ExtRing → ℝ) :
    average (fun x => observe (p.commit rel pre rho (s x) (y x)).e2) =
      average (fun x => observe (zeroRing x)) := by
  simp only [Linear.commit,compiled_split,mask,remainder_fixed rel pre rho s fixed]
  exact affine_uniform _ (by rw [weight_zero]; exact one_ne_zero) _
    (remainder_ct rel pre rho (s 0) aligned valid) observe

private theorem e2_close (p : Linear n T) (s y : (Fin 63 → E) → Vec n)
    (aligned : Aligned rel) (valid : Decoded rel pre (s 0))
    (mask : ∀ x, packed 99 24 (1,s x) = zeroRing x)
    (fixed : FixedRows rel pre s) {β : Type} (next : ExtRing → Game β) :
    Close (Game.uniform fun x => next (p.commit rel pre rho (s x) (y x)).e2)
      (Game.uniform fun x => next (zeroRing x)) 0 := by
  intro test _
  rw [Game.mean_uniform,Game.mean_uniform,
    e2_uniform rel pre rho p s y aligned valid mask fixed (fun e => (next e).mean test),
    sub_self,abs_zero]

end
end Whiteout.PrivateRing
