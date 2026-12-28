import tests.Whiteout.SaltSchedule
import tests.Whiteout.SaltKernel

/-! # Pad and correction identities on every real execution tape -/

namespace Whiteout.SaltReach
open Whiteout.Privacy Whiteout.Native
noncomputable section

run_cmd do
  for m in [`SaltDigits,`SaltKey,`LinearMatrix,`StepSupport,`LawCreate,`LawGeometry,`LawSalt,`LawPad,
      `LawSchedule,`LawOrdered,`CoinSystem,`SaltUnit,`SaltKernel,`SaltSchedule,`StepKernel,`StepSalt,
      `StepBinding] do
    let ns := Lean.mkPrivateNameCore (`tests.Whiteout ++ m) (`Whiteout ++ m)
    Lean.Elab.Command.modifyScope fun s => { s with openDecls := .simple ns [] :: s.openDecls }

attribute [local instance] finiteRing finiteExt

private structure Application (K Y V : Type) (q b : ℕ) where
  recipe : Recipe K Y
  view : K → Y → Out 1280 → View V (State Y) q b
  head : K → State Y → Out 1280 → V → Head

variable {K Y V : Type} {q b : ℕ} (p : Application K Y V q b)
    (setup : Game K) (start : K → Game (State Y))

private def stAt (k : K) := Recipe.stream p.recipe k
private def plan := layout p.recipe
private def ch (k : K) (y : State Y) (u : Out 1280) := channel (stAt p k) u (p.view k y.2 u)
private def refAt (k : K) (y : State Y) (u : Out 1280) := reference (p.head k y u) y.1
private def actual (k : K) (y : State Y) (u : Out 1280) := inputs (p.head k y u) y.1
private def joint (k : K) (x : State Y) (s : Coins) := splitPad (image (stAt p k) x.1 s)

private def OnPath (P : K → State Y → Coins → State Y → Prop) :=
  Supported setup fun k =>
    Supported (drive ((rounds (plan p)).take 4) Step.real k (start k)) fun x =>
      ∀ s : Coins, Supported (history (plan p) Step.real k x (joint p k x s).1) fun y =>
        P k x s y

private theorem along (k : K) (x : State Y) (s : Coins) (y : State Y) (h : y.1 = x.1) :
    let (u,e) := joint p k x s
    Equations (ch p k y u) (actual p k y u s) (refAt p k y u) e := by
  let u := (joint p k x s).1
  have eq := equations (stAt p k) (p.view k y.2 u) (p.head k y u) y.1 s
  have padEq : image (stAt p k) y.1 s = image (stAt p k) x.1 s := by rw [h]
  rw [padEq] at eq
  exact eq

private theorem reachable : OnPath p setup start fun k x s y =>
    let (u,e) := joint p k x s
    Equations (ch p k y u) (actual p k y u s) (refAt p k y u) e := by
  intro tk tx s ty
  exact along p _ _ s _ (retained p.recipe _ _ _ ty)

private def Admissible := OnPath p setup start fun k x s y =>
  let u := (joint p k x s).1
  Correct (stAt p k) (p.view k y.2 u) (p.head k y u) y.1

private theorem actual_aligned (ok : Admissible p setup start) :
    OnPath p setup start fun k x s y =>
      let (u,e) := joint p k x s
      AlignedAt (ch p k y u) (actual p k y u s) (refAt p k y u) e := by
  intro tk tx s ty
  refine aligned _ _ _ _ _ _ _ (ok tk tx s ty) ?_
  exact congrArg (fun m => splitPad (image (stAt p (setup.out tk)) m s))
    (retained p.recipe _ _ _ ty)

end
end Whiteout.SaltReach
