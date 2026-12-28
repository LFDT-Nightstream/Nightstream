import tests.Whiteout.RefActual
import tests.Whiteout.SaltImage

/-! # Simulator comparison integrating over both original draws -/

namespace Whiteout.RefCompare
open Whiteout.Privacy hiding masked
open Whiteout.Native hiding masked
noncomputable section

run_cmd do
  for m in [`SaltDigits,`SaltKey,`LinearMatrix,`StepSupport,`LawCreate,`LawGeometry,`LawSalt,`LawPad,
      `LawSchedule,`LawOrdered,`CoinSystem,`SaltUnit,`SaltKernel,`SaltSchedule,`StepKernel,`StepSalt,
      `StepBinding,`SaltReach,`SaltBytes,`CoinCoset,`CoinShared,`PrivateLaw,
      `RefApp,`RefRes,`RefChain,`RefProduce,`RefActual] do
    let ns := Lean.mkPrivateNameCore (`tests.Whiteout ++ m) (`Whiteout ++ m)
    Lean.Elab.Command.modifyScope fun s => { s with openDecls := .simple ns [] :: s.openDecls }

attribute [local instance] finiteRing finiteExt
variable {K Y V : Type} {q b : ℕ} (p : Program K Y V q b)
    (setup : Game K) (start : K → Game (State Y))

private def Generated :=
  Supported setup fun k =>
    Supported (drive ((rounds (plan (std p))).take 4) Step.real k (start k)) fun x =>
      ∀ s : Coins, let u := (joint (std p) k x s).1
        ∀ t : (route p k x u).tape,
          Yields p k ((route p k x u).out t) u (sampled p k x u t) s

private theorem reached (ok : Generated p setup start) :
    Supported setup fun k =>
      Supported (drive ((rounds (plan (std p))).take 4) Step.real k (start k)) fun x =>
        ∀ s : Coins, let (u,e) := joint (std p) k x s
          ∀ t : (route p k x u).tape, let y := (route p k x u).out t
            AlignedAt (ch (std p) k y u) (inputs (heads p k y u (sampled p k x u t)) y.1 s)
              (refAt (std p) k y u) e := by
  intro tk tx s t
  refine pointwise p _ _ _ _ s _ (ok tk tx s t) ?_
  exact congrArg (fun m => splitPad (image (stAt (std p) (setup.out tk)) m s))
    (retained (Program.recipe p) _ _ _ t)

private def record {A : Type} (g : Game A) : Game g.tape :=
  @Game.mk _ g.tape g.finite g.coins id

private theorem onTape {A : Type} (g : Game A) {a : g.tape → ℝ} {b : A → ℝ} {e : ℝ}
    (le : ∀ t, |a t - b (g.out t)| ≤ e) : |(record g).mean a - g.mean b| ≤ e :=
  supported (record g) (a := a) (b := fun t => b (g.out t)) le

private def runAt (f : K × State Y → ℝ) (hf : Test f) (k : K) (x : State Y) (s : Coins) :=
  let u := (joint (std p) k x s).1
  (record (route p k x u)).mean fun t =>
    let y := (route p k x u).out t
    experiment (ch (std p) k y u) (inputs (heads p k y u (sampled p k x u t)) y.1 s)
      (fun z => f (k,z)) (fun z => hf (k,z))

private def observed (f : K × State Y → ℝ) (hf : Test f) :=
  setup.mean fun k =>
    (drive ((rounds (plan (std p))).take 4) Step.real k (start k)).mean fun x =>
      average fun bytes => runAt p f hf k x (unpack bytes)

private def hybrid :=
  let post := rest (application (ch (std p))) (adjustment (ch (std p)) (refAt (std p)))
  startRun (plan (std p)) setup start Step.real (Step.real (masked (plan (std p)) post))

private theorem transport (ok : Generated p setup start)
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
  apply onTape
  intro y
  conv => lhs; arg 1; rhs; simp only [Game.mean_pure]
  exact bound _ _ _ _ _ _ (reached p setup start ok k x s y)

private theorem create (ok : Generated p setup start)
    (outer : ∀ i, Marginal setup (Draw.key (SaltLayout.outer (plan (std p)) i)))
    (residual : Marginal setup (Draw.key (SaltLayout.residual (plan (std p)))))
    (pad : Marginal setup (Draw.key (SaltLayout.pad (plan (std p)))))
    (f : K × State Y → ℝ) (hf : Test f) :
    |observed p setup start f hf -
      (startRun (plan (std p)) setup start Step.ideal (simulator (plan (std p)) (application (ch (std p))))).mean f| ≤
      charge q b + 1 / 2^144 + 1 / 2^317 := by
  refine (abs_sub_le _ _ _).trans (add_le_add (transport p setup start ok f hf)
    (ideal (plan (std p)) (application (ch (std p))) (adjustment (ch (std p)) (refAt (std p)))
      setup start outer residual pad f hf))

end
end Whiteout.RefCompare
