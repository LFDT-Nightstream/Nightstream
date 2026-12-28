import tests.Whiteout.SaltReach
import tests.Whiteout.SaltBytes

/-! # Comparison with the simulator while retaining the original salt bytes -/

namespace Whiteout.SaltCreate
open Whiteout.Privacy hiding masked
open Whiteout.Native hiding masked
noncomputable section

run_cmd do
  for m in [`SaltDigits,`SaltKey,`LinearMatrix,`StepSupport,`LawCreate,`LawGeometry,`LawSalt,`LawPad,
      `LawSchedule,`LawOrdered,`CoinSystem,`SaltUnit,`SaltKernel,`SaltSchedule,`StepKernel,`StepSalt,
      `StepBinding,`SaltReach,`SaltBytes,`CoinCoset,`CoinShared,`PrivateLaw] do
    let ns := Lean.mkPrivateNameCore (`tests.Whiteout ++ m) (`Whiteout ++ m)
    Lean.Elab.Command.modifyScope fun s => { s with openDecls := .simple ns [] :: s.openDecls }

attribute [local instance] finiteRing finiteExt
variable {K Y V : Type} {q b : ℕ} (p : Application K Y V q b)
    (setup : Game K) (start : K → Game (State Y))

private def runAt (f : K × State Y → ℝ) (hf : Test f) (k : K) (x : State Y) (s : Coins) :=
  let u := (joint p k x s).1
  (history (plan p) Step.real k x u).mean fun y =>
    experiment (ch p k y u) (actual p k y u s) (fun t => f (k,t)) (fun t => hf (k,t))

private def observed (f : K × State Y → ℝ) (hf : Test f) :=
  setup.mean fun k =>
    (drive ((rounds (plan p)).take 4) Step.real k (start k)).mean fun x =>
      average fun bytes => runAt p f hf k x (unpack bytes)

private def hybrid :=
  let post := rest (application (ch p)) (adjustment (ch p) (refAt p))
  startRun (plan p) setup start Step.real (Step.real (masked (plan p) post))

private theorem transport (ok : Admissible p setup start)
    (f : K × State Y → ℝ) (hf : Test f) :
    |observed p setup start f hf - (hybrid p setup start).mean f| ≤ charge q b + 1 / 2^144 := by
  delta hybrid
  dsimp only
  delta observed startRun
  rw [Game.mean_bind]
  apply supported
  intro k
  rw [Game.map,Game.mean_bind,Game.mean_bind]
  apply supported
  intro x
  delta masked imageStep
  dsimp only [Step.real]
  rw [uniform,Game.mean_bind,Game.map,Game.mean_bind,Game.mean_uniform]
  apply average_error
  intro s
  rw [Game.mean_pure,Game.mean_pure]
  delta runAt continueWith
  rw [Game.mean_bind]
  apply supported
  intro y
  conv => lhs; arg 1; rhs; simp only [Game.mean_pure]
  exact bound _ _ _ _ _ _ (actual_aligned p setup start ok k x s y)

private theorem create (ok : Admissible p setup start)
    (outer : ∀ i, Marginal setup (Draw.key (SaltLayout.outer (plan p) i)))
    (residual : Marginal setup (Draw.key (SaltLayout.residual (plan p))))
    (pad : Marginal setup (Draw.key (SaltLayout.pad (plan p))))
    (f : K × State Y → ℝ) (hf : Test f) :
    |observed p setup start f hf -
      (startRun (plan p) setup start Step.ideal (simulator (plan p) (application (ch p)))).mean f| ≤
      charge q b + 1 / 2^144 + 1 / 2^317 := by
  refine (abs_sub_le _ _ _).trans (add_le_add (transport p setup start ok f hf)
    (ideal (plan p) (application (ch p)) (adjustment (ch p) (refAt p)) setup start outer residual pad f hf))

end
end Whiteout.SaltCreate
