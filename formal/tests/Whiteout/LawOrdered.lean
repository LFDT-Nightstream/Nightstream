import tests.Whiteout.LawJoint
import tests.Whiteout.LawCreate

/-! # Retaining the pad image from the header through all masked rounds -/

namespace Whiteout.LawOrdered
open Whiteout.Privacy
noncomputable section

run_cmd do
  for m in [`LawSalt,`LawSchedule,`LawGeometry,`LawCreate,`LawPad,`PrivateLaw] do
    let ns := Lean.mkPrivateNameCore (`tests.Whiteout ++ m) (`Whiteout ++ m)
    Lean.Elab.Command.modifyScope fun s => { s with openDecls := .simple ns [] :: s.openDecls }

attribute [local instance] finiteRing
variable {K X : Type} (p : SaltLayout K X)

private def history (choose : Step K X → K → X → Game X) (k : K) (x : X) (u : Out 1280) :=
  drive ((rounds p).drop 4) choose k
    (Draw.update (SaltLayout.pad p) k x (splitPad.symm (u,0)))

private def startRun (setup : Game K) (start : K → Game X)
    (choose : Step K X → K → X → Game X) (finish : K → X → Game X) :=
  setup.bind fun k =>
    ((drive ((rounds p).take 4) choose k (start k)).bind (finish k)).map (Prod.mk k)

variable (post : K → Out 1280 → X → Whiteout.Native.ExtRing → Game X)

private def continueWith (choose : Step K X → K → X → Game X) (k : K) (x : X) (a : Out 1408) :=
  let pair := splitPad a
  (history p choose k x pair.1).bind fun v => post k pair.1 v pair.2

private def masked : Step K X :=
  imageStep padHash (Draw.key (SaltLayout.pad p)) (Draw.shift (SaltLayout.pad p))
    (continueWith p post Step.real)

private def afterPad (k : K) (x : X) := Game.uniform (continueWith p post Step.ideal k x)

private theorem suffix (k : K) (x : X) :
    Close (Step.real (masked p post) k x) (afterPad p post k x)
      (Step.cost (drawStep padHash (SaltLayout.pad p)) k + loss ((rounds p).drop 4) k) := by
  refine (Step.hides (masked p post) k x).trans ?_
  intro f hf
  change |((Game.uniform Game.pure).bind (continueWith p post Step.real k x)).mean f -
    (afterPad p post k x).mean f| ≤ _
  rw [afterPad,Game.mean_bind,Game.mean_uniform,Game.mean_uniform]
  let g : Game (Out 1408) := Game.uniform Game.pure
  have mu (h : Out 1408 → ℝ) : g.mean h = average h := by
    dsimp only [g]
    rw [Game.mean_uniform]
    apply congrArg average
    exact funext fun _ => Game.mean_pure _ _
  rw [← mu,← mu,← g.mean_const (loss _ _)]
  apply Game.mean_error
  intro a
  rw [Game.mean_pure]
  let init := Draw.update (SaltLayout.pad p) k x (splitPad.symm ((splitPad a).1,0))
  have b := chain ((rounds p).drop 4) k init init
    (show Close init init 0 from by intro h _; simp)
  rw [add_zero] at b
  exact process b (fun v => post k (splitPad a).1 v (splitPad a).2) f hf

private theorem ordered (setup : Game K) (start : K → Game X)
    (outer : ∀ i, Marginal setup (Draw.key (SaltLayout.outer p i)))
    (residual : Marginal setup (Draw.key (SaltLayout.residual p)))
    (pad : Marginal setup (Draw.key (SaltLayout.pad p)))
    (sim : K → X → Game X)
    (same : ∀ k x f, (afterPad p post k x).mean f = (sim k x).mean f) :
    Close (startRun p setup start Step.real (Step.real (masked p post)))
      (startRun p setup start Step.ideal sim) (1 / (2 : ℝ)^317) := by
  intro f hf
  rw [startRun,startRun,Game.mean_bind,Game.mean_bind]
  refine le_trans ?_ (create setup p outer residual pad)
  apply Game.mean_error
  intro k
  have b := chain ((rounds p).take 4) k (start k) (start k)
    (show Close (start k) (start k) 0 from by intro h _; simp)
  let e := Step.cost (drawStep padHash (SaltLayout.pad p)) k + loss ((rounds p).drop 4) k
  have c (x : X) : Close (Step.real (masked p post) k x) (sim k x) e := by
    intro g hg
    rw [← same]
    exact suffix p post k x g hg
  have d := b.bind (e := fun _ => e) c
  rw [Game.mean_const,add_zero] at d
  have eq : loss (path p) k = e +
      (((rounds p).take 4).map fun s => Step.cost s k).sum := by
    dsimp only [e]
    delta path loss
    rw [List.map_append,List.map_append,List.sum_append,List.sum_append,
      List.map_cons,List.map_nil,List.sum_cons,List.sum_nil,add_zero,add_assoc,add_comm]
  rw [eq]
  exact process d (fun x => Game.pure (k,x)) f hf

end
end Whiteout.LawOrdered
