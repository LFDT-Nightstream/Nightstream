import tests.Whiteout.NativeRecovery

/-! # Equivalence of decoded residual validity and all native coefficient equations -/

namespace Whiteout.Native

open ProtogaLattice.Exec ProtogaLattice.Exec.IVC.Lane CompressedArgument
open ProtogaLattice.Compression.Lib ProtogaLattice.Math FiatShamir
attribute [local instance] Circuit.fact_nonSquare_v1 baseModule
local notation "Q" => ProtogaLattice.Params.v1Modulus
noncomputable section

variable {n : ℕ} {s : Vec n}

theorem Stage.complete (a : Stage) (i : Fin 3) (ok : a.Holds i s)
    (sc : ∀ k, k < 24 → IsScalar s (packed 99 k)) (j : ℕ) (hj : j < 3) :
    atWitness s (a.row i j) = 0 := by
  have r : IsScalar s (a.image i) := masked_scalar (sc _ (by omega)) _
  have u : IsScalar s (a.squareTerm i) := masked_scalar (sc _ (by omega)) _
  have w' : IsScalar s (a.w i) := masked_scalar (sc _ (by omega)) _
  interval_cases j <;>
    simp only [row,ite_true,ite_false,Nat.one_ne_zero,Nat.reduceEqDiff,
      map_sub (atWitness s),product_ct r,product_ct u,product_ct w',affine_ct,value_add,
      value_sub,value_scale,constant_value,ClaimForm.decoded,ok.square_ok,ok.range_ok,ok.eval_ok,
      leaf,oracle] <;> ring

theorem scalar_tail {x : Term n} (h : IsScalar s x) (j : Fin 64) :
    atWitness s (tailRow x j) = 0 := by
  by_cases eq : j = 0
  · simp [eq,tailRow]
  change ct (tailRow x j (1,s) (1,s)) = _
  rw [tailRow_ct _ _ j eq,h,← mul_one (scalar _),coeff_scalar_mul]
  change _ * Nega.cf E 64 1 j = _
  have ne : j.val ≠ 0 := fun z => eq (Fin.ext z)
  simp [Nega.cf_one,ne]

variable (rel : Residual.Relation E) (pre : Prefix)

theorem encode_rows (h : Aligned rel) (ok : Decoded rel pre s) :
    Separated (rows rel pre) s 11 := by
  have check := ok.checked
  rw [Residual.Relation.check,Bool.and_eq_true,decide_eq_true_eq,List.all_eq_true] at check
  intro l _
  change atWitness s (rows rel pre l) = 0
  by_cases mask : l = 0
  · subst l
    rw [rows,ite_eq_left rfl,affine_ct]
    exact (packed_coeff 99 24 s 0).trans ok.mask
  by_cases app : l < 15
  · have bound := app_length h
    have i : l-1 < rel.products.length := by omega
    have label := application_label (n := n) rel pre h _ i
    rw [Nat.sub_add_cancel (by omega)] at label
    have mem := List.getElem_mem i
    rw [label,product_value _ _ _ (app_inputs h ok.scalar _ mem)]
    exact of_decide_eq_true (check.2 _ mem)
  by_cases level : l < 24
  · let i : Fin 3 := ⟨(l-15)/3,by omega⟩
    have label : l = stageLabel i ((l-15)%3) := by unfold stageLabel; dsimp [i]; omega
    rw [label,stage_label rel pre i _ (by omega)]
    exact Stage.complete _ i (ok.stages i) ok.scalar _ (by omega)
  by_cases linear : l = 24
  · subst l
    exact (affine_ct s _).trans ((linear_value appPads s rel.affine).trans check.1)
  by_cases cut : l = 25
  · subst l
    change atWitness s pre.cut = _
    rw [Prefix.cut,affine_ct,value_sub,cut_value,ok.cut,sub_self]
  by_cases scal : 64 ≤ l ∧ l < 1600
  · rw [rows,ite_eq_right mask,ite_eq_right app,ite_eq_right level,ite_eq_right linear,
      ite_eq_right cut,ite_eq_left scal]
    exact scalar_tail (ok.scalar _ (by omega)) _
  rw [rows,ite_eq_right mask,ite_eq_right app,ite_eq_right level,ite_eq_right linear,
    ite_eq_right cut,ite_eq_right scal,map_zero]

theorem residual_iff (h : Aligned rel) :
    Decoded rel pre s ↔ Separated (rows rel pre) s 11 :=
  ⟨encode_rows rel pre h,decode_rows rel pre h s⟩

theorem complete {T : Type} [AddCommGroup T] [Module ChallengeRing T] (p : Linear n T)
    (h : Aligned rel) (valid : Decoded rel pre s) (matrix : p.matrix s = p.target)
    (rho : Fin 11 → E) (y : Vec n) (c : ChallengeRing) :
    p.Response rel pre rho (p.commit rel pre rho s y) c (y+c • s) :=
  p.complete rel pre rho s y c matrix ((residual_iff rel pre h).mp valid)

end
end Whiteout.Native
