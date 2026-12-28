import tests.Whiteout.RefEntry
import tests.Whiteout.RefCompare

/-! # Whole-program comparison for histories produced by the direct CPU path -/

namespace Whiteout.RefClosed
open Whiteout.Privacy hiding masked
open Whiteout.Native hiding masked
noncomputable section

run_cmd do
  for m in [`SaltDigits,`SaltKey,`LinearMatrix,`StepSupport,`LawCreate,`LawGeometry,`LawSalt,`LawPad,
      `LawSchedule,`LawOrdered,`CoinSystem,`SaltUnit,`SaltKernel,`SaltSchedule,`StepKernel,`StepSalt,
      `StepBinding,`SaltReach,`SaltBytes,`CoinCoset,`CoinShared,`PrivateLaw,
      `RefApp,`RefRes,`RefChain,`RefProduce,`RefActual,`RefDirect,`RefCompare] do
    let ns := Lean.mkPrivateNameCore (`tests.Whiteout ++ m) (`Whiteout ++ m)
    Lean.Elab.Command.modifyScope fun s => { s with openDecls := .simple ns [] :: s.openDecls }

attribute [local instance] finiteRing finiteExt
variable {K Y V : Type} {q b : ℕ} (p : Program K Y V q b)
    (setup : Game K) (start : K → Game (State Y))

private def Produced :=
  Supported setup fun k =>
    Supported (drive ((rounds (plan (std p))).take 4) Step.real k (start k)) fun x =>
      ∀ s : Coins, let u := (joint (std p) k x s).1
        ∀ t : (route p k x u).tape, let y := (route p k x u).out t
          ∀ v, ∃ c path d matrix,
            submit (stAt (std p) k) c path d matrix (sampled p k x u t) y.1 s =
              some (View.entry (Program.view p k y.2 u) v) ∧
            Sessions.cut path = Program.cut p k y u v

private theorem generated (ok : Produced p setup start) : Generated p setup start := by
  intro tk tx s u t v
  obtain ⟨c,path,d,matrix,sent,h⟩ := ok tk tx s t v
  obtain ⟨w,e⟩ := emitted _ c path d matrix _ _ s _ sent
  exact ⟨c,assign path w,d,e,h⟩

private theorem direct (ok : Produced p setup start)
    (outer : ∀ i, Marginal setup (Draw.key (SaltLayout.outer (plan (std p)) i)))
    (residual : Marginal setup (Draw.key (SaltLayout.residual (plan (std p)))))
    (pad : Marginal setup (Draw.key (SaltLayout.pad (plan (std p)))))
    (f : K × State Y → ℝ) (hf : Test f) :
    |observed p setup start f hf -
      (startRun (plan (std p)) setup start Step.ideal (simulator (plan (std p)) (application (ch (std p))))).mean f| ≤
      charge q b + 1 / 2^144 + 1 / 2^317 :=
  create p setup start (generated p setup start ok) outer residual pad f hf

end
end Whiteout.RefClosed
