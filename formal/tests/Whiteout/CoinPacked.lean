import tests.Whiteout.CoinWord
import tests.Whiteout.CoinBand

/-! # Little-endian limbs and the packed Bernoulli decision -/

namespace Whiteout.CoinPacked
open Whiteout.Privacy
noncomputable section

run_cmd do
  for m in [`CoinWord,`CoinBand,`LawNonce] do
    let ns := Lean.mkPrivateNameCore (`tests.Whiteout ++ m) (`Whiteout ++ m)
    Lean.Elab.Command.modifyScope fun s => { s with openDecls := .simple ns [] :: s.openDecls }

private theorem reindex {A B : Type} [Fintype A] [Fintype B] (e : A ≃ B) (f : B → ℝ) :
    average (fun x => f (e x)) = average f := by
  rw [average,average,e.sum_comp f,Fintype.card_congr e]

private def pair (a b : ℕ) : Fin (2^a) × Fin (2^b) ≃ Fin (2^(a+b)) :=
  finProdFinEquiv.trans (finCongr (pow_add 2 a b).symm)

private theorem packed {a b : ℕ} (x : Fin (2^a)) (y : Fin (2^b)) :
    ((pair a b) (x,y)).val = x.val * 2^b + y.val := by
  change (finProdFinEquiv (x,y)).val = _
  rw [finProdFinEquiv_apply_val,Nat.mul_comm,Nat.add_comm]

private abbrev Triple := Word × Word × Word

private def three : Triple ≃ Fin (2^192) :=
  (Equiv.prodCongr (Equiv.refl Word) (pair 64 64)).trans (pair 64 128)

private theorem three_val (hi mid lo : Word) :
    (three (hi,mid,lo)).val = lo.val + mid.val * 2^64 + hi.val * 2^128 := by
  change (pair 64 128 (hi,pair 64 64 (mid,lo))).val = _
  rw [packed,packed]
  ac_rfl

set_option exponentiation.threshold 448

private def six : Triple × Triple ≃ Fin (2^384) :=
  (Equiv.prodCongr three three).trans (pair 192 192)

private theorem block (f : Fin (2^192) → ℝ) :
    average (fun b => f (three b)) = average f := reindex three f

private def threshold (m s : ℕ) := m * 2^(256-s)

private theorem bernoulli {m s : ℕ} (fit : m ≤ 2^192) (small : s ≤ 256) :
    average (fun hi : Word => average (fun rest : Triple × Triple =>
      if hi.val * 2^384 + (six rest).val < threshold m s then (1 : ℝ) else 0)) =
        (m : ℝ) / 2^192 / 2^s := by
  let v := fun i : Fin (2^448) => if i.val < threshold m s then (1 : ℝ) else 0
  let e : Word × (Triple × Triple) ≃ Fin (2^448) :=
    (Equiv.prodCongr (Equiv.refl Word) six).trans (pair 64 384)
  have eq (hi : Word) (rest : Triple × Triple) :
      v (e (hi,rest)) = if hi.val * 2^384 + (six rest).val < threshold m s then 1 else 0 := by
    change (if (pair 64 384 (hi,six rest)).val < _ then _ else _) = _
    rw [packed]
  have top : threshold m s ≤ 2^448 :=
    (Nat.mul_le_mul_right _ fit).trans (by rw [← pow_add]; exact Nat.pow_le_pow_right (by decide) (by omega))
  have mu := reindex e v
  rw [split_average] at mu
  simp only [eq] at mu
  rw [mu,show average v = _ from cutMean top 1 0,sub_zero,mul_one,zero_add,
    fraction,threshold,Nat.cast_mul,Nat.cast_pow,Nat.cast_pow,Nat.cast_ofNat]
  have h : (2 : ℝ)^448 = 2^(256-s) * 2^192 * 2^s := by
    rw [← pow_add,← pow_add,show 256 - s + 192 + s = 448 by omega]
  rw [h]
  field_simp

private theorem round_high {u v d : ℕ} (hd : 0 < d)
    (h : |(u : ℝ) - (v : ℝ) / d| < 15) :
    u ≤ v / d + 15 ∧ v / d ≤ u + 15 := by
  have hd' : (0:ℝ) < d := by exact_mod_cast hd
  rw [abs_lt] at h
  have a : u * d < v + 15 * d := by
    have h' : (u : ℝ) - 15 < (v : ℝ) / d := by linarith
    rw [lt_div_iff₀ hd',sub_mul,sub_lt_iff_lt_add] at h'
    exact_mod_cast h'
  have b : v < (u + 15) * d := by
    have h' : (v : ℝ) / d < u + 15 := by linarith
    rw [div_lt_iff₀ hd'] at h'
    exact_mod_cast h'
  constructor
  · by_contra! e
    have t := Nat.mul_le_mul_right d e
    have lt : v < v / d * d + d := Nat.lt_div_mul_add hd
    rw [Nat.succ_mul,Nat.add_mul] at t
    omega
  · exact le_of_lt ((Nat.div_lt_iff_lt_mul hd).mpr b)

private theorem combine {x y z : ℝ} (h : |x - y| ≤ 14)
    (le : |z - y| ≤ (1/2^189)*2^64) : |x - z| < 15 := by
  rw [abs_sub_comm] at le
  exact lt_of_le_of_lt ((abs_sub_le x y z).trans (add_le_add h le)) (by norm_num)

set_option maxRecDepth 8000 in
private theorem proximity (t : Word) (v : ℕ) (p : ℝ)
    (fast : |(t.val : ℝ) - p * 2^64| ≤ 14)
    (slow : |(v : ℝ) / 2^448 - p| ≤ 1/2^189) :
    t.val ≤ v / 2^384 + 15 ∧ v / 2^384 ≤ t.val + 15 := by
  refine round_high (u := t.val) (v := v) (d := 2^384) (by positivity) ?_
  rw [Nat.cast_pow,Nat.cast_ofNat]
  have rhs : |(v : ℝ) / 2^384 - p*2^64| ≤ (1/2^189)*2^64 := by
    rw [show (v : ℝ) / 2^384 - p*2^64 = ((v : ℝ) / 2^448 - p)*2^64 by field_simp,
    abs_mul,abs_of_pos (by positivity : (0:ℝ) < 2^64)]
    exact mul_le_mul_of_nonneg_right slow (by positivity)
  have h := combine fast rhs
  exact h

end
end Whiteout.CoinPacked
