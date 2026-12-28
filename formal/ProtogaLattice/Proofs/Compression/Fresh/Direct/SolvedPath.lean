import ProtogaLattice.Proofs.Compression.Fresh.Direct.SolvedClaim
import ProtogaLattice.Proofs.Compression.Fresh.Direct.PairPath

/-!
# The messages and the challenges of a path of the game that leaves values out

Decision record: `paper/decisions/DR-051-final-proof-size-reduction.md`, section 21.

`solvedSplitGame` is a game tree. Here its paths are read: a path holds the four challenges
of the batch, a message and a challenge in each round of the two phases of the sum-check, the
element that the prover names between the phases, the message of values, and the path of the
main sum-check. An output that is a function of `SolvedRun` is a function of a play of the
game and of nothing else.

* `SolvedRun`: **the messages and the challenges of a play.**
* `solvedRun`: **those of a path of `solvedSplitGame`**, with the path of its main sum-check
  read by a function of that game's paths.
-/

namespace ProtogaLattice.Exec.IVC.DirectFresh

open Finset Polynomial ProtogaLattice.Math ProtogaLattice.Compression
  ProtogaLattice.Compression.Lib ProtogaLattice.Compression.Game

variable {E : Type} [Field E] [Fintype E] [DecidableEq E] {k eqs : ℕ}

/-- **The messages and the challenges of a play of `solvedSplitGame`**, with `first` rounds in
the first phase: the batch's challenges `α`, `γ`, `β` and the mixing challenge, the messages
and challenges of the two phases with the element `hint` between them, the message of values,
and what is read of the main sum-check's path. The type of a round's message is the codec's
at the challenges before it. -/
structure SolvedRun (B : DirectBatch E k eqs) {D : ℕ} (head : (Fin B.n → E) → RoundCodec E D)
    (tail : (Fin B.n → E) → E → RoundCodec E D) (first : ℕ) (Sent Main : Type) where
  α : Fin B.n → E
  γ : E
  β : E
  mix : E
  headMsgs : Fin first → (head α).Msg
  headCoins : Fin first → E
  hint : E
  tailMsgs : Fin (B.n - first) → (tail α hint).Msg
  tailCoins : Fin (B.n - first) → E
  sent : Sent
  main : Main

variable {B : DirectBatch E k eqs} {A : Fin k → Fin eqs → ℕ → ℕ → E} {W : ℕ → E} {w : ℕ}

/-- **The messages and the challenges of a path of `solvedSplitGame`.** `read` reads a path
of the main sum-check. -/
noncomputable def solvedRun {D : ℕ} {Main : Type}
    {main : (Fin k → Fin eqs → ℕ → E) → (Fin k → Fin eqs → E) → Game Bool}
    (read : ∀ G v, Path (main G v) → Main)
    {head : (Fin B.n → E) → RoundCodec E D} {tail : (Fin B.n → E) → E → RoundCodec E D}
    {S : SideClaim E} {G : List E → Fin k → Fin eqs → ℕ → E}
    {finish : List E → (Fin k → Fin eqs → E) → E} {free : Fin k → Fin eqs → Bool}
    {pivot : Fin k × Fin eqs} {Sent : Type} [Nonempty Sent] {sent : Sent → Fin k → Fin eqs → E}
    (p : Path (solvedSplitGame B A W w main head tail S G finish free pivot Sent sent)) :
    SolvedRun B head tail S.rounds Sent Main :=
  let whole := Path.unbind _ _ p.2.2.2.2
  let phases := Path.unbind _ _ whole.1
  { α := p.1
    γ := p.2.1
    β := p.2.2.1
    mix := p.2.2.2.1
    headMsgs := (sumcheckRun _ _ _ _ _ phases.1).1
    headCoins := (sumcheckRun _ _ _ _ _ phases.1).2
    hint := phases.2.1
    tailMsgs := (sumcheckRun _ _ _ _ _ phases.2.2).1
    tailCoins := (sumcheckRun _ _ _ _ _ phases.2.2).2
    sent := whole.2.1
    main := read _ _ whole.2.2 }

end ProtogaLattice.Exec.IVC.DirectFresh
