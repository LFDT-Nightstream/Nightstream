import tests.Whiteout.CoinScale
import tests.Whiteout.CoinDummy
import tests.Whiteout.LawCombined

/-! # Finite precision budget for the counted joint Sigma response -/

namespace Whiteout.CoinBudget
open Whiteout.Privacy Whiteout.Sampler
noncomputable section

run_cmd do
  for m in [`CoinWord,`CoinGate,`CoinScale,`CoinDummy,`CoinTransport,`CoinSelected,
      `PrivateAttempts,`LawTransport,`LawJoint,`LawNonce] do
    let ns := Lean.mkPrivateNameCore (`tests.Whiteout ++ m) (`Whiteout ++ m)
    Lean.Elab.Command.modifyScope fun s => { s with openDecls := .simple ns [] :: s.openDecls }

variable {T X L : Type} {n : T → ℕ} {target : T → X → ℝ}

private def initCost : ℝ := 1/2^155 + 1/2^175

private structure Coins (p : Plan L n target) where
  g : T → ℕ → X → Gates (2^192)
  start : T → Game (Option X)
  initial : ∀ t, Approx (start t) (Plan.density p t 0) initCost
  chart : ∀ t j, j < n t → Chart (Plan.steps p t j) (g t j)
  fixed : ∀ t j, j < n t → ∀ x,
    Gates.dummy (g t j x) = dummyCut (Plan.steps p t j).residue

private theorem budget (prior : Game (Whiteout.Retry.Attempt T)) (cap : T → Finset X)
    (p : Plan L n target) (c : Coins p) (limit : ∀ t, n t ≤ 64)
    (nn : ∀ t z, 0 ≤ target t z) (total : ∀ t, ∑' z, target t z = 1) :
    Close (selected prior cap p c.g c.start 32)
      (inner (idealTrial prior cap n target nn total) 32) (1/2^144) := by
  have b := selected_close prior cap p nn total c.g c.start 32 64 limit
    (ε := 1/2^161) (η := 1/2^161) (by positivity) (by positivity)
    (by unfold initCost; positivity) c.initial fun t j h =>
      certified (Plan.valid p t j h) (c.chart t j h) fun x => by
        rw [fraction,c.fixed t j h,Nat.cast_pow,Nat.cast_ofNat]
        exact relaxed _
  intro f hf
  exact (b f hf).trans (by norm_num [initCost])

private theorem response (keep : OracleLabel.Label → Finset LiftResponse)
    (count : OracleLabel.Label → ℕ) (dest : OracleLabel.Label → LiftResponse → ℝ)
    (positive : ∀ l z, 0 ≤ dest l z) (total : ∀ l, ∑' z, dest l z = 1)
    (p : Plan L (fun t : Ticket => count t.2.2) (fun t => dest t.2.2))
    (c : Coins p) (limit : ∀ l, count l ≤ 64) :
    Close (selected (search 256) (capped keep) p c.g c.start 32)
      (selectReal keep count dest positive total p) (1/2^144) := by
  delta selectReal
  rw [trial_eq_ideal]
  exact budget _ _ p c (fun t => limit t.2.2) _ _

end
end Whiteout.CoinBudget
