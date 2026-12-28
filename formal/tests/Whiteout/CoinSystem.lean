import tests.Whiteout.CoinKernel

/-! # One salted create run through finite transport and shared-table verification -/

namespace Whiteout.CoinSystem
open Whiteout.Privacy hiding masked
open Whiteout.Native hiding masked
noncomputable section

run_cmd do
  for m in [`CoinKernel,`CoinForget,`CoinShared,`LawSalt,`LawSchedule,`LawGeometry,
      `LawCreate,`LawPad,`LawOrdered,`PrivateLaw] do
    let ns := Lean.mkPrivateNameCore (`tests.Whiteout ++ m) (`Whiteout ++ m)
    let hide := if m == `CoinForget then [`continueWith] else []
    Lean.Elab.Command.modifyScope fun s => { s with openDecls := .simple ns hide :: s.openDecls }

attribute [local instance] finiteRing finiteExt
variable {K X V Y L C : Type} {q b : ℕ}
    (p : SaltLayout K X) (pub : K → X → Out 1280 → Public V Y X q b)
    (cross : K → X → Out 1280 → V → Result Y → ExtRing)

private def shift (k : K) (x : X) (a : Out 1280) (e : ExtRing) (v : V) (s : Result Y) :=
  e + cross k x a v s

private def rest (k : K) (a : Out 1280) (x : X) (e : ExtRing) :=
  (pair (pub k x a)).bind fun w =>
    publish (pub k x a) w (shift cross k x a e ((Public.prior (pub k x a)).run w.1) w.2)

private def simulator (k : K) (x : X) :=
  Game.uniform fun a => (history p Step.ideal k x a).bind fun y =>
    (pair (pub k y a)).bind fun w => Game.uniform (publish (pub k y a) w)

variable (setup : Game K) (start : K → Game X)
    (r : ∀ k x a e, Run C L (pub k x a) (shift cross k x a e))

private theorem ideal (outer : ∀ i, Marginal setup (Draw.key (SaltLayout.outer p i)))
    (residual : Marginal setup (Draw.key (SaltLayout.residual p)))
    (pad : Marginal setup (Draw.key (SaltLayout.pad p))) :
    Close (startRun p setup start Step.real (Step.real (masked p (rest pub cross))))
      (startRun p setup start Step.ideal (simulator p pub)) (1 / (2 : ℝ)^317) := by
  apply ordered p _ setup start outer residual pad
  intro k x f
  let draw := fun u => (history p Step.ideal k x u).bind fun y =>
    (pair (pub k y u)).map (Prod.mk y)
  have h := separation draw
    (fun u v => cross k v.1 u ((Public.prior (pub k v.1 u)).run v.2.1) v.2.2)
    (fun u v e => publish (pub k v.1 u) v.2 e) f
  delta afterPad continueWith rest simulator shift
  rw [Game.mean_uniform,Game.mean_uniform] at h ⊢
  refine Eq.trans ?_ (h.trans ?_)
  · apply congrArg average
    funext a
    dsimp only [draw]
    rw [Game.mean_bind,Game.mean_bind,Game.mean_bind]
    apply congrArg (history p Step.ideal k x (splitPad a).1).mean
    funext y
    rw [Game.map,Game.mean_bind,Game.mean_bind]
    apply congrArg (pair (pub k y (splitPad a).1)).mean
    exact funext fun v => (Game.mean_pure _ _).symm
  · apply congrArg average
    funext u
    dsimp only [draw]
    rw [Game.mean_bind,Game.mean_bind,Game.mean_bind]
    apply congrArg (history p Step.ideal k x u).mean
    funext y
    rw [Game.map,Game.mean_bind,Game.mean_bind]
    apply congrArg (pair (pub k y u)).mean
    exact funext fun v => Game.mean_pure _ _

private def source (k : K) (x : X) :=
  let d := SaltLayout.pad p
  (Game.uniform fun s => Game.pure (padHash (Draw.key d k) s)).map fun y => Draw.shift d k x + y

private def score (f : K × X → ℝ) (hf : Test f) :=
  setup.mean fun k =>
    (drive ((rounds p).take 4) Step.real k (start k)).mean fun x =>
      (source p k x).mean fun z =>
        let a := (splitPad z).1
        let e := (splitPad z).2
        (history p Step.real k x a).mean fun y =>
          real (pub k y a) (shift cross k y a e) (r k y a e) (fun y => f (k,y)) (fun y => hf (k,y))

private theorem common {A : Type} (g : Game A) {f h : A → ℝ} {e : ℝ}
    (le : ∀ a, |f a - h a| ≤ e) : |g.mean f - g.mean h| ≤ e :=
  (g.mean_error (e := fun _ => e) le).trans_eq (g.mean_const e)

private theorem create (outer : ∀ i, Marginal setup (Draw.key (SaltLayout.outer p i)))
    (residual : Marginal setup (Draw.key (SaltLayout.residual p)))
    (pad : Marginal setup (Draw.key (SaltLayout.pad p)))
    (f : K × X → ℝ) (hf : Test f) :
    |score p pub cross setup start r f hf -
      (startRun p setup start Step.ideal (simulator p pub)).mean f| ≤
      charge q b + 1 / 2^144 + 1 / 2^317 := by
  refine (abs_sub_le _ _ _).trans (add_le_add ?_ (ideal p pub cross setup start outer residual pad f hf))
  delta score startRun
  rw [Game.mean_bind]
  apply common
  intro k
  rw [Game.map,Game.mean_bind,Game.mean_bind]
  apply common
  intro x
  delta masked imageStep
  dsimp only [Step.real]
  rw [Game.mean_bind]
  apply common
  intro z
  delta continueWith
  rw [Game.mean_bind]
  apply common
  intro y
  conv => lhs; arg 1; rhs; simp only [Game.mean_pure]
  exact kernel _ _ (r k y (splitPad z).1 (splitPad z).2) _ (fun y => hf (k,y))

end
end Whiteout.CoinSystem
