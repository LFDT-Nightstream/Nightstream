import tests.Whiteout.LinearTensor

/-! # The low lanes, slot weights and final partial ring of the residual adjoint -/

namespace Whiteout.LinearCut

open ProtogaLattice.Exec ProtogaLattice.Exec.IVC.Lane CompressedArgument
open ProtogaLattice.Compression.Lib ProtogaLattice.Math Whiteout.Native Whiteout.FiatShamir
attribute [local instance] Circuit.fact_nonSquare_v1 baseModule
local notation "Q" => ProtogaLattice.Params.v1Modulus
noncomputable section

run_cmd do
  let ns := Lean.mkPrivateNameCore `tests.Whiteout.Authentication `Whiteout.Auth
  Lean.Elab.Command.modifyScope fun s => { s with openDecls := .simple ns [] :: s.openDecls }

run_cmd do
  let ns := Lean.mkPrivateNameCore `tests.Whiteout.LinearTensor `Whiteout.Tensor
  Lean.Elab.Command.modifyScope fun s => { s with openDecls := .simple ns [] :: s.openDecls }

open Finset
open ProtogaLattice.Compression.Algebra (eqAt_zero eqAt_append_low)
open ProtogaLattice.Compression.Verifier (eqAt_split)

run_cmd do
  let ns := Lean.mkPrivateNameCore `tests.Whiteout.CompletionPadding `Whiteout.Completion
  Lean.Elab.Command.modifyScope fun s => { s with openDecls := .simple ns [] :: s.openDecls }

-- akita-zk-common/src/sumcheck/eq.rs, eval_suffix_eq_mle.
private def suffix (q p : List E) (n : ℕ) :=
  if n < 2^p.length then
    (sweep n (fun i => q.getD i.val 0) p.get (1,1)).2
  else 0

private theorem prefix_eq (q p : List E) (n : ℕ) (len : p.length = q.length) (fit : n ≤ 2^p.length) :
    eqEval q p - suffix q p n = ∑ i ∈ range n, eqAt q i * eqAt p i := by
  rw [← mle_eqAt _ _ len]
  by_cases h : n < 2^p.length
  · have exactQ : List.ofFn (fun i : Fin p.length => q.getD i.val 0) = q := by
      apply List.ext_getElem (by simp [len])
      intro i hi hq
      rw [List.getElem_ofFn,List.getD_eq_getElem _ _ hq]
    rw [suffix,ite_eq_left h,← sweep_mle n _ _ _ h,List.ofFn_get,exactQ,
      ← mle_sub,mle_eq_cubeSum,cubeSum_eq_sum_range,
      ← ProtogaLattice.Compression.Algebra.sum_range_ite _ _ fit]
    refine sum_congr rfl fun i _ => ?_
    simp only [boundary,ite_self]
    split <;> simp [mul_comm]
  · rw [suffix,ite_eq_right h,sub_zero,mle_eq_cubeSum,cubeSum_eq_sum_range,
      show n = 2^p.length by omega]
    exact sum_congr rfl fun i _ => mul_comm _ _

-- akita-zk-common/src/completion/adjoint.rs, eval_residual_mle_adjoint_inner.
private def highPoint (q : List E) (n : ℕ) := q.take n ++ List.replicate (n-q.length) 0

private theorem high_extra (q : List E) (n i : ℕ) (hq : i < 2^q.length) (hn : i < 2^n) :
    eqAt (highPoint q n) i * eqAt (q.drop n) 0 = eqAt q i := by
  have fit : i < 2^(q.take n).length := by
    rw [List.length_take]
    cases min_choice n q.length with
    | inl h => rwa [h]
    | inr h => rwa [h]
  rw [highPoint,eqAt_append_low _ _ _ fit,← eqAt_split n q i,Nat.mod_eq_of_lt hn,
    Nat.div_eq_of_lt hn]
  simp

private def highDot (q p : List E) (full : ℕ) :=
  let aligned := highPoint q p.length
  if full ≤ 2^p.length then
    eqAt (q.drop p.length) 0 * (eqEval aligned p - suffix aligned p full)
  else ∑ b ∈ range full, eqAt q b * eqAt p b

private theorem highDot_eq (q p : List E) (full : ℕ) (fits : full ≤ 2^q.length) :
    highDot q p full = ∑ b ∈ range full, eqAt q b * eqAt p b := by
  unfold highDot
  dsimp only
  split
  · rename_i h
    have len : p.length = (highPoint q p.length).length := by
      simp only [highPoint,List.length_append,List.length_take,List.length_replicate]
      omega
    rw [prefix_eq _ _ _ len h,mul_sum]
    refine sum_congr rfl fun b hb => ?_
    have := mem_range.mp hb
    rw [← mul_assoc,mul_comm _ (eqAt (highPoint q p.length) b),
      high_extra _ _ _ (this.trans_le fits) (this.trans_le h)]
  · rfl

private def slotDot (q p : List E) :=
  if 2 ≤ p.length then eqEval ((Cut.paddedPoint 2 q).take 2) (p.take 2)
  else ∑ r ∈ range 4, eqAt ((Cut.paddedPoint 2 q).take 2) r * eqAt (p.take 2) r

private theorem slotDot_eq (q p : List E) :
    slotDot q p = ∑ r ∈ range 4, eqAt ((Cut.paddedPoint 2 q).take 2) r * eqAt (p.take 2) r := by
  unfold slotDot
  split
  · rename_i hp
    have lp : (p.take 2).length = 2 := by simp [hp]
    have lq : ((Cut.paddedPoint 2 q).take 2).length = 2 := by
      simp only [Cut.paddedPoint,List.length_take,List.length_append,List.length_reverse,
        List.length_replicate]
      omega
    rw [← mle_eqAt _ _ (lp.trans lq.symm),mle_eq_cubeSum,lp,cubeSum_eq_sum_range]
    exact sum_congr rfl fun r _ => mul_comm _ _
  · rfl

private def lanes (p : List E) : ExtRing :=
  (Nega.cf E 64).symm fun t => eqAt ((p.drop 2).take 6) t.val

private def lowRing (p : List E) (r : ℕ) : ExtRing :=
  (Nega.cf E 64).symm fun t => eqAt (p.take 8) (t.val*4+r)

private def joined (p : List E) : ℕ → ExtRing :=
  ∑ k, basis k • cutBlocks (n := slices) (0,zPoint p k)

private theorem joined_coeff (p : List E) (i : ℕ) (hi : i < slices) (t : Fin 64) :
    Nega.cf E 64 (joined p i) t = eqAt p (physical ⟨i,hi⟩ t) := by
  have block_eq (k : Fin 2) : cutBlocks (n := slices) (0,zPoint p k) i =
      baseMap (zPoint p k ⟨i,hi⟩) := by
    change (if h : i < slices then baseMap (zPoint p k ⟨i,h⟩) else 0) = _
    rw [dite_eq_left hi]
  simp only [joined,Finset.sum_apply,Pi.smul_apply,block_eq,map_sum,map_smul,
    smul_eq_mul,cf_baseMap,zPoint,LinearEquiv.apply_symm_apply,component,restore]

private theorem joined_low (p : List E) (b r : ℕ) (hr : r < 4) (hi : b*4+r < slices) :
    joined p (b*4+r) = eqAt (p.drop 8) b • lowRing p r := by
  apply (Nega.cf E 64).injective
  funext t
  have phys : physical ⟨b*4+r,hi⟩ t = 2^8*b + (t.val*4+r) := by
    dsimp only [physical,Cut.position]
    omega
  have lt : t.val*4+r < 2^8 := by omega
  rw [joined_coeff _ _ hi,phys,← eqAt_split 8,Nat.mul_add_mod,Nat.mod_eq_of_lt lt,
    Nat.mul_add_div (pow_pos two_pos _),Nat.div_eq_of_lt lt,Nat.add_zero,map_smul,
    Pi.smul_apply,smul_eq_mul,lowRing,LinearEquiv.apply_symm_apply,mul_comm]

private theorem lowRing_eq (p : List E) (r : ℕ) (hr : r < 4) :
    lowRing p r = eqAt (p.take 2) r • lanes p := by
  apply (Nega.cf E 64).injective
  funext t
  rw [lowRing,LinearEquiv.apply_symm_apply,map_smul,Pi.smul_apply,smul_eq_mul,lanes,
    LinearEquiv.apply_symm_apply,← eqAt_split 2]
  rw [show (t.val*4+r) % 2^2 = r by omega,show (t.val*4+r) / 2^2 = t.val by omega,
    List.take_take,List.drop_take]
  rfl

private theorem joined_lift (p q : List E) (live : ℕ) :
    Cut.lift 4 live q (joined p) =
      ∑ k, basis k • Cut.lift 4 live q (cutBlocks (n := slices) (0,zPoint p k)) := by
  rw [joined,map_sum]
  exact sum_congr rfl fun k _ => LinearMap.map_smul_of_tower _ _ _

private def cutoff (live : ℕ) (q : List E) := min live (2^q.length)

private theorem high_fits (q : List E) (live : ℕ) :
    cutoff live q / 256 ≤ 2^((Cut.paddedPoint 2 q).drop 8).length := by
  have bound : q.length ≤ ((Cut.paddedPoint 2 q).drop 8).length + 8 := by
    simp only [Cut.paddedPoint,List.length_drop,List.length_append,List.length_reverse,
      List.length_replicate]
    omega
  have total := (min_le_right live (2^q.length)).trans (Nat.pow_le_pow_right two_pos bound)
  rw [pow_add] at total
  have le := Nat.div_le_div_right (c := 2^8) total
  rw [Nat.mul_div_cancel _ (show 0 < 2^8 by decide)] at le
  exact le

private def complete (p q : List E) (full : ℕ) : ExtRing :=
  (highDot ((Cut.paddedPoint 2 q).drop 8) (p.drop 8) full * slotDot q p) •
    (Cut.beta 2 q * lanes p)

private theorem complete_eq (p q : List E) (live : ℕ) (fit : cutoff live q ≤ 1410304) :
    complete p q (cutoff live q / 256) =
      Cut.beta 2 q * Cut.contracted 2 q (cutoff live q / 256) (joined p) := by
  rw [complete,highDot_eq _ _ _ (high_fits q live),slotDot_eq,sum_mul,sum_smul]
  change _ = Cut.beta 2 q * ∑ b ∈ range (cutoff live q / 256), ∑ r ∈ range 4,
    (eqAt ((Cut.paddedPoint 2 q).take 2) r * eqAt ((Cut.paddedPoint 2 q).drop 8) b) •
      joined p (b*4+r)
  simp only [mul_sum]
  refine sum_congr rfl fun b hb => ?_
  rw [sum_smul]
  refine sum_congr rfl fun r hr => ?_
  have bound := mem_range.mp hb
  have slot := mem_range.mp hr
  have hi : b*4+r < slices := by unfold slices; omega
  rw [joined_low p b r slot hi,lowRing_eq _ _ slot,
    mul_smul_comm,mul_smul_comm,mul_smul_comm,← mul_smul,← mul_smul]
  congr 1
  ring

private def partialRing (p q : List E) (full rem : ℕ) : ExtRing :=
  eqAt (p.drop 8) full • ∑ r ∈ range 4, negaTwR (fun t : Fin 64 =>
    if t.val*4+r < rem then Cut.tensor 2 q full r t else 0) * lowRing p r

private theorem partialRing_eq (p q : List E) (live : ℕ) (fit : cutoff live q ≤ 1410304)
    (tail : cutoff live q % 256 ≠ 0) :
    partialRing p q (cutoff live q / 256) (cutoff live q % 256) =
      ∑ r ∈ range 4, negaTwR (fun t : Fin 64 =>
        if t.val*4+r < cutoff live q % 256 then Cut.tensor 2 q (cutoff live q / 256) r t else 0) *
        joined p (cutoff live q / 256 * 4 + r) := by
  rw [partialRing,smul_sum]
  refine sum_congr rfl fun r hr => ?_
  have slot := mem_range.mp hr
  have hi : cutoff live q / 256 * 4 + r < slices := by unfold slices; omega
  rw [joined_low _ _ _ slot hi,mul_smul_comm]

private def residual (p q : List E) (live : ℕ) : ExtRing :=
  let full := cutoff live q / 256
  let rem := cutoff live q % 256
  let acc := complete p q full
  if rem = 0 then acc else acc + partialRing p q full rem

private theorem residual_eq (p q : List E) (live : ℕ) (fit : cutoff live q ≤ 1410304) :
    residual p q live = Cut.lift 4 live q (joined p) := by
  rw [show 4 = (2:ℕ)^2 by decide,Cut.lift_evalResidual]
  unfold residual
  dsimp only
  rw [complete_eq _ _ _ fit]
  let full := cutoff live q / 256
  let rem := cutoff live q % 256
  let acc := Cut.beta 2 q * Cut.contracted 2 q full (joined p)
  change _ = if rem = 0 then acc else
    acc + ∑ r ∈ range 4, negaTwR (fun t : Fin 64 =>
      if t.val*4+r < rem then Cut.tensor 2 q full r t else 0) * joined p (full*4+r)
  by_cases h : cutoff live q % 256 = 0
  · rw [ite_eq_left h,ite_eq_left (show rem = 0 from h)]
  · rw [ite_eq_right h,ite_eq_right (show rem ≠ 0 from h),partialRing_eq _ _ _ fit h]

private def cutPoint (point : List E) := List.replicate (20-point.length) 0 ++ point.reverse

private def cut (p point : List E) : ExtRing :=
  residual p (cutPoint point) 976256

private theorem cut_eq (p point : List E) :
    cut p point = ∑ k, basis k • (cutTerm (n := slices) point (0,zPoint p k)) := by
  have fit : cutoff 976256 (cutPoint point) ≤ 1410304 :=
    (min_le_left _ _).trans (by decide)
  rw [cut,residual_eq _ _ _ fit,joined_lift]
  rfl

private theorem native_cutoff (point : List E) :
    cutoff 976256 (cutPoint point) = 976256 := by
  have lo : 20 ≤ (cutPoint point).length := by
    simp only [cutPoint,List.length_append,List.length_replicate,List.length_reverse]
    omega
  exact min_eq_left ((show 976256 ≤ (2:ℕ)^20 by decide).trans (Nat.pow_le_pow_right two_pos lo))

private theorem cut_native (p point : List E) (hp : p.length = 21) :
    let q := cutPoint point
    let qh := (Cut.paddedPoint 2 q).drop 8
    let ph := p.drop 8
    let hi := highPoint qh 13
    let rings := eqAt (qh.drop 13) 0 * (eqEval hi ph - suffix hi ph 3813)
    let slots := eqEval ((Cut.paddedPoint 2 q).take 2) (p.take 2)
    cut p point = (rings*slots) • (Cut.beta 2 q * lanes p) + partialRing p q 3813 128 := by
  simp only [cut,residual,native_cutoff,show 976256 / 256 = (3813:ℕ) by decide,
    show 976256 % 256 = (128:ℕ) by decide,ite_eq_right (by decide : (128:ℕ) ≠ 0),
    complete,highDot,slotDot,List.length_drop,hp,ite_eq_left (by decide : 3813 ≤ (2:ℕ)^(21-8)),
    ite_eq_left (by decide : 2 ≤ 21)]

end
end Whiteout.LinearCut
