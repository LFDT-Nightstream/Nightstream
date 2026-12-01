import NightstreamFPrime.Spec.Compression.Akita.Replay.StageDrawsAgrees

/-! The draws of a path from its answers (Akita revision `d50f700`; `Replay/StageDraws.lean`).

- `Extract.draws_of_samples`: answers with `Extract.Samples` for a path give each draw of the
  path. -/

set_option autoImplicit false

namespace NightstreamFPrime.Spec.Compression.Akita.Extract

open NightstreamFPrime.Spec.Compression (Game)
open NightstreamFPrime.Spec.Compression.Game (Move)

/-- Answers with `Samples` for a path give each draw of the path. -/
theorem draws_of_samples {Reply : Type} [Fintype Reply] {α : Type} (game : Game α)
    (path : List Move) (views : List Reply) (samples : Samples Reply game path views) (j : ℕ)
    (C : Type) (c : C) (at_ : (draws path)[j]? = some (Move.draw c)) :
    ∃ reply, views[j]? = some reply ∧ ∀ (finite : Fintype C) (nonempty : Nonempty C),
      @sample Reply _ C finite nonempty reply = c := by
  induction game generalizing path views j C c with
  | pure a =>
      cases path with
      | nil => cases at_
      | cons move path => cases move <;> exact samples.elim
  | draw D bad next induction =>
      cases path with
      | nil => exact samples.elim
      | cons move path =>
          cases move with
          | recv m => exact samples.elim
          | draw c₀ =>
              cases views with
              | nil => exact samples.elim
              | cons reply views =>
                  obtain ⟨same, sampled, samples⟩ := samples
                  obtain rfl := same.symm
                  cases j with
                  | zero =>
                      have first : some (Move.draw c₀) = some (Move.draw c) := at_
                      cases first
                      have read : sample Reply D reply = c₀ := sampled
                      refine ⟨reply, rfl, fun finite nonempty => ?_⟩
                      convert read
                  | succ j =>
                      obtain ⟨other, found, read⟩ := induction c₀ path views samples j C c at_
                      exact ⟨other, found, read⟩
  | recv M next induction =>
      cases path with
      | nil => exact samples.elim
      | cons move path =>
          cases move with
          | draw c₀ => exact samples.elim
          | recv m =>
              obtain ⟨same, samples⟩ := samples
              obtain rfl := same.symm
              exact induction m path views samples j C c at_

end NightstreamFPrime.Spec.Compression.Akita.Extract

