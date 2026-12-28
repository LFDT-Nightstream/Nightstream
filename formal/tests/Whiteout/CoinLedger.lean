import tests.Whiteout.CoinCreate

/-! # Create precision, both directions and the three-run oracle budget -/

namespace Whiteout.CoinLedger
open Whiteout.Privacy ProtogaLattice.RoK
noncomputable section

run_cmd do
  for m in [`CoinHistory,`CoinSearch,`CoinShared,`CoinSystem,`LawNonce,`CoinProgress] do
    let ns := Lean.mkPrivateNameCore (`tests.Whiteout ++ m) (`Whiteout ++ m)
    let hide := if m == `LawNonce then [`programmed] else []
    Lean.Elab.Command.modifyScope fun s => { s with openDecls := .simple ns hide :: s.openDecls }

private theorem both (a b c : ℝ) {q r : ℕ}
    (left : |a - c| ≤ charge q r + 1 / 2^144 + 1 / 2^317)
    (right : |b - c| ≤ charge q r + 1 / 2^144 + 1 / 2^317) :
    |a-b| ≤ 2 * (charge q r + 1 / 2^144 + 1 / 2^317) := by
  rw [abs_sub_comm] at right
  rw [two_mul]
  exact (abs_sub_le _ c _).trans (add_le_add left right)

private theorem with_fallback {S P L X : Type} (d : Batch S P L)
    (accepts : quarter d) (done : terminal d) (s : S) (size : Batch.left d s ≤ 32 * 1410304)
    (fast ref : S × Bool → X) (agree : ∀ y, fast (y,false) = ref (y,false))
    {f : X → ℝ} (hf : Test f)
    {reference ideal oracle : ℝ} (meaning : value d s (f ∘ ref) = reference)
    (single : |reference - ideal| ≤ oracle + 1/2^144 + 1/2^317) :
    |value d s (f ∘ fast) - ideal| ≤ oracle + 1/2^144 + 1/2^317 + 1/2^203 := by
  have h := (limit_gap d accepts done s fast ref agree hf).trans (create_budget d accepts s size)
  rw [meaning] at h
  rw [add_comm _ (1/(2:ℝ)^203)]
  exact (abs_sub_le _ reference _).trans (add_le_add h single)

private theorem precision : 2 * ((1:ℝ)/2^144 + 1/2^203) < 1 / 2^140 := by norm_num

private def n0 : ℕ := 3 * (1 + 32 * 256)

private theorem all_three {K A V : Type} [DecidableEq K] [Fintype K] [Fintype A] [Nonempty A]
    (select : Nonce → V → K) (step : Nonce → V → A → OracleComp K A V)
    (see : V → (K → A) → ℝ)
    (injective : ∀ v, Function.Injective (fun i => select i v))
    {extra q Q : ℕ} (aux : ∀ i v a, (step i v a).QueryBound extra)
    (test : ∀ v ω, 0 ≤ see v ω ∧ see v ω ≤ 1)
    (prior : OracleComp K A V) (limit : prior.QueryBound q)
    (budget : q + extra * n0 ≤ Q) :
    |average (fun ω => genuine select step see n0 (prior.run ω) ω) -
      average (fun ω => programmed select step see n0 (prior.run ω) ω)| ≤
      ((n0:ℝ) * Q + (n0:ℝ)^2) / 2^256 := by
  have c := history select step see injective aux test n0 prior limit
  rw [nonce_card,Nat.cast_pow,Nat.cast_ofNat] at c
  refine c.trans (div_le_div_of_nonneg_right ?_ (by positivity))
  have le : (q:ℝ) + extra*n0 ≤ Q := by exact_mod_cast budget
  linarith only [mul_le_mul_of_nonneg_left le (Nat.cast_nonneg (α := ℝ) n0)]

private theorem dimensions :
    n0 = 24579 ∧ 32 * ((1:ℝ)/2)^256 = 1/2^251 := by norm_num [n0]

end
end Whiteout.CoinLedger
