import tests.Whiteout.StepLoop
import tests.Whiteout.StepCap

/-! # Accepted transport reconstructs the native mask and challenge on the same tape -/

namespace Whiteout.StepResponse
open Whiteout.Native Whiteout.FiatShamir
noncomputable section

run_cmd do
  for m in [`StepChart,`StepSpin,`StepGram,`StepRange,`StepPlan,`StepFactor,`StepFused,
      `StepMove,`StepLoop,`StepSupport,`CoinTape,`CoinStage,`CoinShared,`LawNonce,`StepCap,
      `BindingLift] do
    let ns := Lean.mkPrivateNameCore (`tests.Whiteout ++ m) (`Whiteout ++ m)
    Lean.Elab.Command.modifyScope fun s => { s with openDecls := .simple ns [] :: s.openDecls }

run_cmd do
  let ns := Lean.mkPrivateNameCore `tests.Whiteout.StepFused `Whiteout.StepFused
  Lean.Elab.Command.modifyScope fun s =>
    { s with openDecls := .explicit `startLift (ns ++ `initial) :: s.openDecls }

run_cmd do
  let ns := Lean.mkPrivateNameCore `tests.Whiteout.StepSpin `Whiteout.StepSpin
  Lean.Elab.Command.modifyScope fun s =>
    { s with openDecls := .explicit `toNative (ns ++ `pack) :: s.openDecls }

open scoped Classical
attribute [local instance] baseModule
private def challenge (t : Ticket) (x : Space) :=
  embed (OracleLabel.embedded t.2.2 (packed x))

private def canonicalStart (x : Space) : Space := (startLift x,x.2)

private def sample (w : Witness) (c : Tape) (t : Ticket) : Option Space :=
  if Ready c.1 ∧ c.2.length = 64 then output true w t c.1 c.2 else none

private theorem matches_at (w : Witness) (t : Ticket) (c : Tape)
    (h : Ready c.1 ∧ c.2.length = 64) :
    sample w c t = response (plan w) (data w) c t := by
  delta sample
  rw [ite_eq_left h]
  exact (exact_loop true w t c.1 (fun _ => h.1) c.2).symm

private theorem sampler (w : Witness) (t : Ticket) (f : Option Space → ℝ) :
    (sampleTape 64).mean (fun c => f (sample w c t)) = (out (plan w) (data w) t).mean f := by
  refine Eq.trans ?_ (realize (plan w) (data w) (fun _ => le_rfl) t f)
  exact supported_mean _ (ready 64) _ _ (fun c h => congrArg f (matches_at w t c h))

private theorem mask_identity (s z : Payloads) (a u : Lifts) :
    toNative (shifted s z u) = toNative (mask s (a,z)) + lift (a+u) • toNative s := by
  change toNative (shifted s z u) = toNative (shifted s z (-a)) + lift (a+u) • toNative s
  have neg : lift (-a) = -lift a := by
    have zero : lift 0 = 0 := by
      apply (ProtogaLattice.Math.Nega.cf (ZMod ProtogaLattice.Params.v1Modulus) 64).injective
      delta lift
      funext i
      simp
    have e := (lift_add (-a) a).symm
    rw [neg_add_cancel,zero] at e
    exact eq_neg_of_add_eq_zero_left e
  delta shifted
  rw [pack_shift,pack_shift,lift_add,neg,neg_smul,add_smul]
  abel

private theorem reference_path (w : Witness) (c : Tape) (t : Ticket) (x : Space)
    (hit : response (plan w) (data w) c t = some x) (mem : x ∈ cap t) :
    toNative x.2 = toNative (mask (Witness.s w) (canonicalStart c.1)) +
        challenge t x • toNative (Witness.s w) := by
  have eq := exact_loop false w t c.1 (by simp) c.2
  have result : output false w t c.1 c.2 = some x := eq.symm.trans hit
  have h := (loop false w t c.1 (by simp) c.2).2.1
  obtain ⟨e,_⟩ := accepted mem
  have label : challenge t x = lift (actual (axis t) 64 x) := by
    delta challenge OracleLabel.embedded
    rw [e]
    rfl
  rw [label]
  delta output at result
  dsimp only at result
  split at result
  · next good =>
    cases Option.some.inj result
    rw [finish h good.1 w c.1]
    exact mask_identity _ _ _ _
  · contradiction

private theorem native_path (w : Witness) (c : Tape) (t : Ticket) (x : Space)
    (hit : sample w c t = some x) (mem : x ∈ cap t) :
    toNative x.2 = toNative (mask (Witness.s w) c.1) + challenge t x • toNative (Witness.s w) := by
  have h : Ready c.1 ∧ c.2.length = 64 := by
    by_contra hn
    delta sample at hit
    rw [ite_eq_right hn] at hit
    contradiction
  rw [matches_at w t c h] at hit
  have e := reference_path w c t x hit mem
  have same : canonicalStart c.1 = c.1 := Prod.ext (initial_eq h.1) rfl
  rw [same] at e
  exact e

end
end Whiteout.StepResponse
