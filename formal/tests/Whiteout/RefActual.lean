import tests.Whiteout.RefWitness
import tests.Whiteout.SaltImage

/-! # Keeping the residual and pad draws private on each execution tape -/

namespace Whiteout.RefActual
open Whiteout.Privacy hiding masked
open Whiteout.Native hiding masked
noncomputable section

run_cmd do
  for m in [`SaltDigits,`SaltKey,`LinearMatrix,`StepSupport,`LawCreate,`LawGeometry,`LawSalt,`LawPad,
      `LawSchedule,`LawOrdered,`CoinSystem,`SaltUnit,`SaltKernel,`SaltSchedule,`StepKernel,`StepSalt,
      `StepBinding,`SaltReach,`SaltBytes,`CoinCoset,`CoinShared,`PrivateLaw,
      `RefApp,`RefRes,`RefChain,`RefProduce,`RefWitness,`StepMessage,`StepAccess] do
    let ns := Lean.mkPrivateNameCore (`tests.Whiteout ++ m) (`Whiteout ++ m)
    Lean.Elab.Command.modifyScope fun s => { s with openDecls := .simple ns [] :: s.openDecls }

attribute [local instance] finiteRing finiteExt

private def zeros : Randomness := fun _ _ => ⟨8,by decide⟩

private structure Program (K Y V : Type) (q b : ℕ) where
  recipe : Recipe K Y
  view : K → Y → Out 1280 → View V (State Y) q b
  cut : K → State Y → Out 1280 → V → CutDigits

variable {K Y V : Type} {q b : ℕ} (p : Program K Y V q b)
    (setup : Game K) (start : K → Game (State Y))

private def heads (k : K) (y : State Y) (u : Out 1280) (r : Randomness) (v : V) :=
  makeHead (Recipe.stream p.recipe k) (p.cut k y u v) r

private def std := Application.mk p.recipe p.view (fun k y u => heads p k y u zeros)

private def route (k : K) (x : State Y) (u : Out 1280) :=
  history (plan (std p)) Step.real k x u

private def sampled (k : K) (x : State Y) (u : Out 1280) (t : (route p k x u).tape) :
    Randomness := t.2.1.1.1

private def Yields (k : K) (y : State Y) (u : Out 1280) (r : Randomness) (s : Coins) :=
  ∀ v, ∃ c path d,
    produce (stAt (std p) k) c path d r y.1 s = some (View.entry (p.view k y.2 u) v) ∧
    Sessions.cut path = p.cut k y u v

private theorem matching (k : K) (y : State Y) (u : Out 1280) (r : Randomness) (s : Coins)
    (ok : Yields p k y u r s) : Correct (stAt (std p) k) (p.view k y.2 u) (heads p k y u r) y.1 := by
  intro v
  obtain ⟨c,path,d,sent,e⟩ := ok v
  delta heads
  rw [← e]
  exact base _ c path d r _ s _ sent

private theorem pointwise (k : K) (y : State Y) (u : Out 1280) (r : Randomness) (s : Coins)
    (e : ExtRing) (ok : Yields p k y u r s) (padOut : splitPad (image (stAt (std p) k) y.1 s) = (u,e)) :
    AlignedAt (ch (std p) k y u) (inputs (heads p k y u r) y.1 s) (refAt (std p) k y u) e := by
  have h := aligned _ _ _ _ _ s e (matching p k y u r s ok) padOut
  refine AlignedAt.mk (AlignedAt.honest h) (AlignedAt.pad h) ?_
  intro v
  obtain ⟨c,path,d,sent,eq⟩ := ok v
  change Radical (statement (stAt (std p) k) (View.entry (p.view k y.2 u) v) u)
    (secret (witness (heads p k y u r v) y.1 s) - nativeVec (heads p k y u zeros v) y.1 middle)
  delta heads
  rw [← eq]
  exact both (stAt (std p) k) path r zeros y.1 s _

end
end Whiteout.RefActual
