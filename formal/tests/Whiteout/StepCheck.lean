import tests.Whiteout.StepResponse
import tests.Whiteout.StepNorm

/-! # Equality of the word-sized acceptance filter and the finite public cap -/

namespace Whiteout.StepCheck
open Whiteout.Privacy
noncomputable section

run_cmd do
  for m in [`StepChart,`StepGram,`StepRange,`StepFused,`StepLoop,`StepResponse,`StepNorm,
      `StepCap,`CoinTape,`CoinForget,`LawNonce] do
    let ns := Lean.mkPrivateNameCore (`tests.Whiteout ++ m) (`Whiteout ++ m)
    Lean.Elab.Command.modifyScope fun s => { s with openDecls := .simple ns [] :: s.openDecls }

open scoped Classical

private theorem bounded (w : Witness) (c : Tape) (t : Ticket) (y : Space)
    (hit : sample w c t = some y) : ∀ i, |y.2 i| < 2^26 := by
  delta sample at hit
  split at hit
  · next good =>
    have h := (loop true w t c.1 (fun _ => good.1) c.2).2.1
    delta output at hit
    dsimp only at hit
    split at hit
    · cases Option.some.inj hit
      exact response_bound w c.1 good.1 _ (small h)
    · contradiction
  · contradiction

private theorem accepted_iff (w : Witness) (c : Tape) (t : Ticket) (y : Space)
    (hit : sample w c t = some y) : passes t y ↔ y ∈ cap t :=
  (acceptance t y (bounded w c t y hit)).trans (mem t y).symm

private def filtered {V : Type} (w : V → Witness) (v : V) (c : Tape) (t : Ticket) :=
  match sample (w v) c t with
  | none => none
  | some y => if passes t y then some y else none

private theorem kept {V : Type} (w : V → Witness) (v : V) (c : Tape) (t : Ticket) (y : Space)
    (hit : filtered w v c t = some y) : sample (w v) c t = some y ∧ passes t y := by
  delta filtered at hit
  cases h : sample (w v) c t with
  | none => rw [h] at hit; contradiction
  | some a =>
    rw [h] at hit
    dsimp only at hit
    split at hit
    · next good => cases hit; exact ⟨rfl,good⟩
    · contradiction

private theorem filter_eq {V : Type} (w : V → Witness) :
    filtered w = clip cap (fun v => sample (w v)) := by
  funext v c t
  delta filtered clip
  dsimp only
  cases h : sample (w v) c t with
  | none => rfl
  | some y =>
    dsimp only
    by_cases keep : passes t y
    · rw [ite_eq_left keep,ite_eq_left ((accepted_iff _ _ _ _ h).mp keep)]
    · rw [ite_eq_right keep,ite_eq_right (mt (accepted_iff _ _ _ _ h).mpr keep)]

end
end Whiteout.StepCheck
