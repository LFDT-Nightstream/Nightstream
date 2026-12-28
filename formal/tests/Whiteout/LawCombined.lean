import tests.Whiteout.LawOrdered
import tests.Whiteout.LawCreate

/-! # From the salted schedule to a public response kernel -/

namespace Whiteout.LawCombined
open Whiteout.Privacy
noncomputable section

run_cmd do
  for m in [`LawSalt,`LawSchedule,`LawGeometry,`LawCreate,`LawNonce,`LawTransport,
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

private def respondAt
    (plan : K → X → Out 1280 → Whiteout.Native.ExtRing →
      Plan L (fun t : Ticket => n t.2.2) (fun t => target t.2.2))
    (cross : K → X → Out 1280 → Selected → Whiteout.Native.ExtRing)
    (k : K) (u : Out 1280) (x : X) (ell : Whiteout.Native.ExtRing) :=
  (selectReal keep n target positive total (plan k x u ell)).bind fun v =>
    (report (ω k x) (rebuild k x) u v (ell + cross k x u v)).bind (publish k x)

private def simulator (p : SaltLayout K X) (k : K) (x : X) :=
  Game.uniform fun u => (history p Step.ideal k x u).bind fun y =>
    (selectIdeal keep n target positive total).bind fun v =>
      Game.uniform fun e => (report (ω k y) (rebuild k y) u v e).bind (publish k y)

private theorem combined (setup : Game K) (start : K → Game X) (p : SaltLayout K X)
    (outer : ∀ i, Marginal setup (Draw.key (SaltLayout.outer p i)))
    (residual : Marginal setup (Draw.key (SaltLayout.residual p)))
    (pad : Marginal setup (Draw.key (SaltLayout.pad p)))
    (plan : K → X → Out 1280 → Whiteout.Native.ExtRing →
      Plan L (fun t : Ticket => n t.2.2) (fun t => target t.2.2))
    (cross : K → X → Out 1280 → Selected → Whiteout.Native.ExtRing) :
    Close (startRun p setup start Step.real (Step.real (masked p
        (respondAt keep n target positive total ω rebuild publish plan cross))))
      (startRun p setup start Step.ideal
        (simulator keep n target positive total ω rebuild publish p))
      (1 / (2 : ℝ)^317) := by
  apply ordered p _ setup start outer residual pad
  intro k x f
  let draw := fun u => (history p Step.ideal k x u).bind fun y =>
    (selectIdeal keep n target positive total).map (Prod.mk y)
  have h := separation draw (fun u v => cross k v.1 u v.2)
    (fun u v e => (report (ω k v.1) (rebuild k v.1) u v.2 e).bind (publish k v.1)) f
  have same (y : X) (u : Out 1280) (e : Whiteout.Native.ExtRing) :
      selectReal keep n target positive total (plan k y u e) =
        selectIdeal keep n target positive total := by
    delta selectReal selectIdeal
    rw [trial_eq_ideal]
  delta afterPad continueWith respondAt simulator
  rw [Game.mean_uniform,Game.mean_uniform] at h ⊢
  refine Eq.trans ?_ (h.trans ?_)
  · apply congrArg average
    funext a
    dsimp only [draw]
    rw [Game.mean_bind,Game.mean_bind,Game.mean_bind]
    apply congrArg (history p Step.ideal k x (splitPad a).1).mean
    funext y
    rw [same,Game.map,Game.mean_bind,Game.mean_bind]
    apply congrArg (selectIdeal keep n target positive total).mean
    exact funext fun v => (Game.mean_pure _ _).symm
  · apply congrArg average
    funext u
    dsimp only [draw]
    rw [Game.mean_bind,Game.mean_bind,Game.mean_bind]
    apply congrArg (history p Step.ideal k x u).mean
    funext y
    rw [Game.map,Game.mean_bind,Game.mean_bind]
    apply congrArg (selectIdeal keep n target positive total).mean
    exact funext fun v => Game.mean_pure _ _

end
end Whiteout.LawCombined
