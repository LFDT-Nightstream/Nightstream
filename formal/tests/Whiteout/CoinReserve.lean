import tests.Whiteout.CoinFast
import tests.Whiteout.CoinSlots
import tests.Whiteout.CoinExp

/-! # Fast and packed acceptance with the implemented exponential thresholds -/

namespace Whiteout.CoinReserve
open Whiteout.Privacy
noncomputable section

run_cmd do
  for m in [`CoinExp,`CoinBand,`CoinFast,`CoinSlots] do
    let ns := Lean.mkPrivateNameCore (`tests.Whiteout ++ m) (`Whiteout ++ m)
    Lean.Elab.Command.modifyScope fun s => { s with openDecls := .simple ns [] :: s.openDecls }

set_option exponentiation.threshold 448

private def cut (x : ℕ) :=
  if x = 0 then 2^448 else (ref x).1 * 2^(256-(ref x).2)

private theorem shift (m s : ℕ) (small : s ≤ 256) :
    ((m * 2^(256-s) : ℕ):ℝ) / 2^448 = (m:ℝ) / 2^192 / 2^s := by
  rw [Nat.cast_mul,Nat.cast_pow,Nat.cast_ofNat,
    show (2:ℝ)^448 = 2^(256-s) * 2^192 * 2^s by
      rw [← pow_add,← pow_add,show 256-s+192+s = 448 by omega]]
  field_simp

private theorem reference (x : ℕ) :
    |(cut x : ℝ) / 2^448 - Real.exp (-((x:ℝ)/2^192))| ≤ 1/2^189 := by
  rw [cut]
  split
  · next z =>
    subst x
    rw [Nat.cast_pow,Nat.cast_ofNat,div_self (by positivity),Nat.cast_zero,zero_div,
      neg_zero,Real.exp_zero,sub_self,abs_zero]
    positivity
  · have h := accuracy x
    rw [shift _ _ h.2.1]
    exact h.2.2.trans (by norm_num)

private theorem exact_batch {n : ℕ} (x : Fin n → ℕ) (u : Fin n → Fin (2^64))
    (fits : hits (fastWord ∘ x) u < 5) (see : (Fin n → Bool) → ℝ) :
    average (fun buf : Fin (min 4 n) → Low =>
      see (decideAt (fastWord ∘ x) u (cut ∘ x) (buf ∘ slot (fastWord ∘ x) u fits))) =
    average (fun stream : Fin n → Low => see (packedAt u (cut ∘ x) stream)) :=
  same_decisions _ _ fits _ (fun i => Real.exp (-((x i:ℝ)/2^192)))
    (fun i => threshold_error (x i)) (fun i => reference (x i)) see

end
end Whiteout.CoinReserve
