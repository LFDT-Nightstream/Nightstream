import tests.Whiteout.SaltReach

/-! # Compatibility with the interface that keeps only the pad image -/

namespace Whiteout.SaltImage
open Whiteout.Privacy Whiteout.Native
open scoped Classical
noncomputable section

run_cmd do
  for m in [`SaltDigits,`SaltKey,`LinearMatrix,`StepSupport,`LawCreate,`LawGeometry,`LawSalt,`LawPad,
      `LawSchedule,`LawOrdered,`CoinSystem,`SaltUnit,`SaltKernel,`SaltSchedule,`StepKernel,`StepSalt,
      `StepBinding,`SaltReach] do
    let ns := Lean.mkPrivateNameCore (`tests.Whiteout ++ m) (`Whiteout ++ m)
    Lean.Elab.Command.modifyScope fun s => { s with openDecls := .simple ns [] :: s.openDecls }

attribute [local instance] finiteRing finiteExt
variable {K Y V : Type} {q b : ℕ} (p : Application K Y V q b)
    (setup : Game K) (start : K → Game (State Y))

private def representative (st : Stream) (m : Message) (u : Out 1280) (e : ExtRing) :=
  if h : ∃ s : Coins, splitPad (image st m s) = (u,e) then h.choose else middle

private theorem matches_image (st : Stream) (m : Message) (u : Out 1280) (e : ExtRing)
    (h : ∃ s : Coins, splitPad (image st m s) = (u,e)) :
    splitPad (image st m (representative st m u e)) = (u,e) := by
  delta representative
  rw [dite_eq_left h]
  exact h.choose_spec

private def selected (k : K) (y : State Y) (u : Out 1280) (e : ExtRing) :=
  actual p k y u (representative (stAt p k) y.1 u e)

private theorem for_image (k : K) (x : State Y) (z : Out 1408)
    (hz : ∃ s : Coins, image (stAt p k) x.1 s = z)
    (ok : ∀ s : Coins, let u := (joint p k x s).1
      Supported (history (plan p) Step.real k x u) fun y =>
        Correct (stAt p k) (Application.view p k y.2 u) (Application.head p k y u) y.1) :
    let (u,e) := splitPad z
    Supported (history (plan p) Step.real k x u) fun y =>
      AlignedAt (ch p k y u) (selected p k y u e) (refAt p k y u) e := by
  obtain ⟨s,rfl⟩ := hz
  intro ty
  refine aligned _ _ _ _ _ _ _ (ok s ty) (matches_image _ _ _ _ ⟨s,?_⟩)
  exact congrArg (fun m => splitPad (image (stAt p k) m s)) (retained (Application.recipe p) _ _ _ ty)

private theorem live (ok : Admissible p setup start) :
    Live (plan p) (ch p) (refAt p) (selected p) setup start := by
  intro tk tx tz
  exact for_image p _ _ _ (from_source (Application.recipe p) _ _ tz) (ok tk tx)

end
end Whiteout.SaltImage
