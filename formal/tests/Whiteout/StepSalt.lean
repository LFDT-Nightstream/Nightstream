import tests.Whiteout.StepKernel
import tests.Whiteout.CoinSystem

/-! # Composition over the reachable salted histories of a create call -/

namespace Whiteout.StepSalt
open Whiteout.Privacy hiding masked
open Whiteout.Native hiding masked
noncomputable section

run_cmd do
  for m in [`StepSupport,`StepKernel,`StepGram,`StepMessage,`StepAccess,`StepBinding,
      `StepChart,`CoinSystem,`CoinKernel,`CoinShared,`LawSalt,`LawSchedule,`LawGeometry,
      `LawCreate,`LawPad,`LawOrdered,`PrivateLaw] do
    let ns := Lean.mkPrivateNameCore (`tests.Whiteout ++ m) (`Whiteout ++ m)
    let hide := if m == `StepMessage then [`masked] else []
    Lean.Elab.Command.modifyScope fun s => { s with openDecls := .simple ns hide :: s.openDecls }

attribute [local instance] finiteRing finiteExt
variable {K X V : Type} {q b : ℕ} (p : SaltLayout K X)
    (ch : K → X → Out 1280 → Channel V X q b)
    (r : K → X → Out 1280 → V → Vec slices)
    (w : K → X → Out 1280 → ExtRing → V → Witness)
    (setup : Game K) (start : K → Game X)

private def application (k : K) (x : X) (a : Out 1280) := context (ch k x a)

private def adjustment (k : K) (x : X) (a : Out 1280) (v : V) :=
  correction (Channel.statement (ch k x a) v) (r k x a v)

private def Live :=
  Supported setup fun k =>
    Supported (drive ((rounds p).take 4) Step.real k (start k)) fun x =>
      Supported (source p k x) fun z =>
        let a := (splitPad z).1
        let e := (splitPad z).2
        Supported (history p Step.real k x a) fun y =>
          AlignedAt (ch k y a) (w k y a e) (r k y a) e

private def observed (f : K × X → ℝ) (hf : Test f) :=
  setup.mean fun k =>
    (drive ((rounds p).take 4) Step.real k (start k)).mean fun x =>
      (source p k x).mean fun z =>
        let a := (splitPad z).1
        let e := (splitPad z).2
        (history p Step.real k x a).mean fun y =>
          experiment (ch k y a) (w k y a e) (fun y => f (k,y)) (fun y => hf (k,y))

private theorem create (live : Live p ch r w setup start)
    (outer : ∀ i, Marginal setup (Draw.key (SaltLayout.outer p i)))
    (residual : Marginal setup (Draw.key (SaltLayout.residual p)))
    (pad : Marginal setup (Draw.key (SaltLayout.pad p)))
    (f : K × X → ℝ) (hf : Test f) :
    |observed p ch w setup start f hf -
      (startRun p setup start Step.ideal (simulator p (application ch))).mean f| ≤
      charge q b + 1 / 2^144 + 1 / 2^317 := by
  refine (abs_sub_le _ _ _).trans (add_le_add ?_ (ideal p (application ch) (adjustment ch r)
    setup start outer residual pad f hf))
  delta observed startRun
  rw [Game.mean_bind]
  apply supported
  intro k
  rw [Game.map,Game.mean_bind,Game.mean_bind]
  apply supported
  intro x
  delta masked imageStep
  dsimp only [Step.real]
  rw [Game.mean_bind]
  apply supported
  intro z
  delta continueWith
  rw [Game.mean_bind]
  apply supported
  intro y
  conv => lhs; arg 1; rhs; simp only [Game.mean_pure]
  exact bound _ _ _ _ _ _ (live k x z y)

end
end Whiteout.StepSalt
