import ProtogaLattice.Spec.Transcript.Duplex.GameCompile
import ProtogaLattice.Proofs.Compression.Game.CodedSumCheck

/-!
# Runs of draws in composed games

Decision record: `paper/decisions/DR-013-fiat-shamir-assumption.md`, Next item 1.

`Game.RunsLe D g k` (`Spec.Transcript.Duplex.GameCompile`) says that after `k` draws no more than
`D` draws of `g` follow one another with no message between them. The compile theorem charges
`D` restorations for each permutation call. This module bounds the runs of a game that is built
from others.

* `RunsLe.bind`: a game followed by games that hold after every number of draws, such as those
  that start with a message or end at once.
* `runsLe_codedSumcheck`: a sum-check with encoded messages alternates a message and a draw.
-/

namespace ProtogaLattice.Compression.Game

variable {α β : Type}

/-- A game followed by games whose runs are short after any number of draws. -/
theorem RunsLe.bind {D : ℕ} {g : Game α} {f : α → Game β} {k : ℕ} (h : RunsLe D g k)
    (after : ∀ a j, RunsLe D (f a) j) : RunsLe D (g.bind f) k := by
  induction g generalizing k with
  | pure a => exact after a k
  | recv M next ih => exact fun m => ih m (h m)
  | draw C bad next ih => exact ⟨h.1, fun c => ih c (h.2 c)⟩

/-- A sum-check with encoded messages has no two draws in a row. -/
theorem runsLe_codedSumcheck {K : Type} [Field K] [Fintype K] [DecidableEq K] {d D : ℕ}
    (positive : 0 < D) (codec : RoundCodec K d) (round : List K → Polynomial K) :
    ∀ (rounds : ℕ) (point : List K) (claim : K) (k : ℕ),
      RunsLe D (codedSumcheck codec round rounds point claim) k
  | 0, _, _, _ => trivial
  | rounds + 1, point, _, _ => fun _ =>
    ⟨positive, fun c => runsLe_codedSumcheck positive codec round rounds (point ++ [c]) _ 1⟩

end ProtogaLattice.Compression.Game
