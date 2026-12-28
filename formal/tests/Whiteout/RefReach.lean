import tests.Whiteout.RefWitness
import tests.Whiteout.SaltImage

/-! # Reachability for histories carrying the matching producer witness -/

namespace Whiteout.RefReach
open Whiteout.Privacy hiding masked
open Whiteout.Native hiding masked
noncomputable section

run_cmd do
  for m in [`SaltDigits,`SaltKey,`LinearMatrix,`StepSupport,`LawCreate,`LawGeometry,`LawSalt,`LawPad,
      `LawSchedule,`LawOrdered,`CoinSystem,`SaltUnit,`SaltKernel,`SaltSchedule,`StepKernel,`StepSalt,
      `StepBinding,`SaltReach,`SaltBytes,`CoinCoset,`CoinShared,`PrivateLaw,
      `RefApp,`RefRes,`RefChain,`RefProduce,`SaltCreate,`SaltImage] do
    let ns := Lean.mkPrivateNameCore (`tests.Whiteout ++ m) (`Whiteout ++ m)
    Lean.Elab.Command.modifyScope fun s => { s with openDecls := .simple ns [] :: s.openDecls }

attribute [local instance] finiteRing finiteExt
variable {K Y V : Type} {q b : ℕ} (p : Application K Y V q b)
    (setup : Game K) (start : K → Game (State Y))

run_cmd do
  let ns := Lean.mkPrivateNameCore `tests.Whiteout.SaltCreate `Whiteout.SaltCreate
  Lean.Elab.Command.modifyScope fun s =>
    { s with openDecls := .explicit `score (ns ++ `observed) ::
      .explicit `compare (ns ++ `create) :: s.openDecls }

private def Matching := OnPath p setup start fun k x s y =>
  let u := (joint p k x s).1
  ∀ v, ∃ c path d r,
    produce (stAt p k) c path d r y.1 s = some (View.entry (Application.view p k y.2 u) v) ∧
    Application.head p k y u v = headAt (stAt p k) path r

private theorem admissible (ok : Matching p setup start) : Admissible p setup start := by
  intro tk tx s ty v
  obtain ⟨c,path,d,r,sent,eq⟩ := ok tk tx s ty v
  rw [eq]
  exact base _ c path d r _ s _ sent

private theorem paths (ok : Matching p setup start) :
    OnPath p setup start fun k x s y =>
      let (u,e) := joint p k x s
      AlignedAt (ch p k y u) (actual p k y u s) (refAt p k y u) e :=
  actual_aligned p setup start (admissible p setup start ok)

private theorem images (ok : Matching p setup start) :
    Live (plan p) (ch p) (refAt p) (selected p) setup start :=
  live p setup start (admissible p setup start ok)

private theorem comparison (ok : Matching p setup start)
    (outer : ∀ i, Marginal setup (Draw.key (SaltLayout.outer (plan p) i)))
    (residual : Marginal setup (Draw.key (SaltLayout.residual (plan p))))
    (pad : Marginal setup (Draw.key (SaltLayout.pad (plan p))))
    (f : K × State Y → ℝ) (hf : Test f) :
    |score p setup start f hf -
      (startRun (plan p) setup start Step.ideal (simulator (plan p) (application (ch p)))).mean f| ≤
      charge q b + 1 / 2^144 + 1 / 2^317 :=
  compare p setup start (admissible p setup start ok) outer residual pad f hf

end
end Whiteout.RefReach
