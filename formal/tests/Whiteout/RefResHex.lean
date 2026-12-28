import tests.Whiteout.SaltMatrix

/-! # Asymmetric radix-16 decomposition for the residual commitment -/

namespace Whiteout.RefResHex
open ProtogaLattice.Exec ProtogaLattice.Exec.IVC.Lane CompressedArgument
open ProtogaLattice.Compression.Lib ProtogaLattice.Math Whiteout.Native
open Finset
attribute [local instance] Circuit.fact_nonSquare_v1 baseModule
local notation "Q" => ProtogaLattice.Params.v1Modulus
noncomputable section

run_cmd do
  for (m,n) in [(`Authentication,`Auth)] do
    let ns := Lean.mkPrivateNameCore (`tests.Whiteout ++ m) (`Whiteout ++ n)
    Lean.Elab.Command.modifyScope fun s => { s with openDecls := .simple ns [] :: s.openDecls }

private def bias : ℕ := ∑ j ∈ range 16, 16^j * 8
private def threshold : ℕ := min (7 * ((2^64 - 1) / 15)) (Q/2)
private def biased (x : B) :=
  if x.val ≤ threshold then x.val + bias else x.val + bias - Q

private def planeDigit (x : B) (j : ℕ) : ℤ := ↑(biased x / 16^j % 16) - (8 : ℤ)

private theorem bias_val : bias = 9838263505978427528 := by decide

private theorem threshold_val : threshold = 8608480567731124087 := by decide

private theorem balanced (x : B) (j : ℕ) : |planeDigit x j| ≤ 8 := by
  rw [abs_le]
  delta planeDigit
  omega

private theorem word_fits (x : B) : biased x < 16^16 := by
  have lt := ZMod.val_lt x
  delta biased
  rw [threshold_val,bias_val]
  have eq : Q = 18446744073709551557 := rfl
  split <;> omega

private theorem across (x : B) : (biased x : B) - (bias : B) = x := by
  delta biased
  split
  · rw [Nat.cast_add,ZMod.natCast_zmod_val,add_sub_cancel_right]
  · next h =>
    have ge : Q ≤ x.val + bias := by
      rw [threshold_val] at h
      rw [bias_val]
      have eq : Q = 18446744073709551557 := rfl
      omega
    rw [Nat.cast_sub ge,Nat.cast_add,ZMod.natCast_self,ZMod.natCast_zmod_val,sub_zero,
      add_sub_cancel_right]

private theorem digits_sum (v n : ℕ) :
    (∑ j ∈ range n, 16^j * (v / 16^j % 16)) = v % 16^n := by
  induction n with
  | zero => simp [Nat.mod_one]
  | succ n ih => rw [sum_range_succ,ih,pow_succ,Nat.mod_mul]

private theorem recompose (x : B) :
    (∑ j ∈ range 16, (16:B)^j * (planeDigit x j : B)) = x := by
  have d := (digits_sum (biased x) 16).trans (Nat.mod_eq_of_lt (word_fits x))
  have e := across x
  rw [← d] at e
  delta bias at e
  simpa only [planeDigit,Int.cast_sub,Int.cast_natCast,Int.cast_ofNat,mul_sub,sum_sub_distrib,
    Nat.cast_sum,Nat.cast_mul,Nat.cast_pow,Nat.cast_ofNat] using e

end
end Whiteout.RefResHex
