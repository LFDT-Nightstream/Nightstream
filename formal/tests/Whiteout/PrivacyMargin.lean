import tests.Whiteout.RunPrivacy

/-! # Error budget for the simulated view -/

namespace Whiteout.Privacy
open Retry
noncomputable section

def privateStrings : ℝ := 3 * (1 + 32 * 256)
def keyCost : ℝ := 2 * (privateStrings * 2^112 + privateStrings^2) / 2^256
def runCost : ℝ := 2 / 2^136 + 1 / 2^132 + 32 / 2^256 + 1 / 2^140

def privacyTarget : ℝ := 1 / 2^128

theorem privacy_margin : keyCost + 3 * runCost < privacyTarget := by
  norm_num [keyCost, privateStrings, runCost, privacyTarget]

theorem simulated_view {α K : Type} [Field K] [Fintype K]
    {clear : Slots K → Slots K} (causal : Causal clear)
    (real sim : Slots K → Game (Attempt α)) (err : Slots K → ℝ)
    (residual : ∀ p, Close (real p) (sim (masked causal p)) (err p))
    (budget : average err ≤ runCost) (actual : Game (Option α))
    (shared : Close actual (wrapper (Game.uniform real)) keyCost)
    (f : Option α → ℝ) (hf : Test f) :
    |actual.mean f - (wrapper (Game.uniform sim)).mean f| ≤ keyCost + 3 * runCost := by
  have close := adaptive_simulation causal real sim err residual
  have cost : 0 ≤ average err := (abs_nonneg _).trans
    (close (fun _ => 0) (fun _ => ⟨le_rfl, zero_le_one⟩))
  have retry := (Game.uniform real).range (f := again)
    (by intro x; cases x <;> simp [again])
  have fac : 1 + (Game.uniform real).mean again + ((Game.uniform real).mean again)^2 ≤ 3 := by
    nlinarith [retry.1, retry.2]
  have bound := mul_le_mul fac budget cost (by norm_num)
  have cap := add_le_add (le_refl keyCost) bound
  have bound' := le_trans ((shared.trans close.wrapper) f hf) cap
  exact bound'

end
end Whiteout.Privacy
