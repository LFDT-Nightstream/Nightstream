import tests.Whiteout.CoinBudget

/-! # Propagating finite precision through the full salted response game -/

namespace Whiteout.CoinCombined
open Whiteout.Privacy hiding masked
noncomputable section

run_cmd do
  for m in [`CoinBudget,`CoinSelected,`LawCombined,`PrivateLaw,`LawSalt,`LawSchedule,`LawGeometry,`LawCreate,`LawNonce,`LawTransport,
      `LawOrdered,`LawPad,`LawJoint,`PrivateCompletion] do
    let ns := Lean.mkPrivateNameCore (`tests.Whiteout ++ m) (`Whiteout ++ m)
    Lean.Elab.Command.modifyScope fun s => { s with openDecls := .simple ns [] :: s.openDecls }

attribute [local instance] finiteExt finiteRing
variable {K X L : Type}
variable (keep : OracleLabel.Label → Finset LiftResponse) (n : OracleLabel.Label → ℕ)
    (target : OracleLabel.Label → LiftResponse → ℝ)
    (positive : ∀ l z, 0 ≤ target l z) (total : ∀ l, ∑' z, target l z = 1)
    (ω : K → X → Whiteout.FiatShamir.Oracle) (rebuild : K → X → Out 1280 → Answer → Whiteout.FiatShamir.Prefix)
    (publish : K → X → View → Game X)

private def finiteAt
    (plan : K → X → Out 1280 → Whiteout.Native.ExtRing →
      Plan L (fun t : Ticket => n t.2.2) (fun t => target t.2.2))
    (cross : K → X → Out 1280 → Selected → Whiteout.Native.ExtRing)
    (coins : ∀ k x u e, Coins (plan k x u e))
    (k : K) (u : Out 1280) (x : X) (ell : Whiteout.Native.ExtRing) :=
  (selected (search 256) (capped keep) (plan k x u ell)
    (Coins.g (coins k x u ell)) (Coins.start (coins k x u ell)) 32).bind fun v =>
    (report (ω k x) (rebuild k x) u v (ell + cross k x u v)).bind (publish k x)

private theorem shared {A B : Type} (d : Game A) {f g : A → Game B} {ε : ℝ}
    (h : ∀ x, Close (f x) (g x) ε) : Close (d.bind f) (d.bind g) ε := by
  intro μ hm
  rw [Game.mean_bind,Game.mean_bind,← d.mean_const ε]
  exact d.mean_error fun x => h x μ hm

private theorem finite_combined (setup : Game K) (start : K → Game X) (p : SaltLayout K X)
    (outer : ∀ i, Marginal setup (Draw.key (SaltLayout.outer p i)))
    (residual : Marginal setup (Draw.key (SaltLayout.residual p)))
    (pad : Marginal setup (Draw.key (SaltLayout.pad p)))
    (plan : K → X → Out 1280 → Whiteout.Native.ExtRing →
      Plan L (fun t : Ticket => n t.2.2) (fun t => target t.2.2))
    (cross : K → X → Out 1280 → Selected → Whiteout.Native.ExtRing)
    (coins : ∀ k x u e, Coins (plan k x u e))
    (limit : ∀ l, n l ≤ 64) :
    Close (startRun p setup start Step.real (Step.real (masked p
        (finiteAt keep n target ω rebuild publish plan cross coins))))
      (startRun p setup start Step.ideal
        (simulator keep n target positive total ω rebuild publish p))
      (1 / (2 : ℝ)^144 + 1 / (2 : ℝ)^317) := by
  refine Close.trans ?_ (combined keep n target positive total ω rebuild publish
    setup start p outer residual pad plan cross)
  delta startRun
  apply shared
  intro k
  apply process
  apply shared
  intro x
  delta masked imageStep
  dsimp only [Step.real]
  apply shared
  intro a
  delta continueWith
  apply shared
  intro y
  delta finiteAt respondAt
  apply process
  exact response keep n target positive total _ (coins k y _ _) limit

end
end Whiteout.CoinCombined
