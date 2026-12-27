import ProtogaLattice.Proofs.IVC.Scheme.TwoSlotRDirectCloseCoinLogged
import ProtogaLattice.Proofs.IVC.Scheme.TwoSlotRDirectCloseCoinComplete
import ProtogaLattice.Proofs.Compression.Game.HonestRestore

/-!
# The game with the word read from the queries accepts the honest prover

Decision record: `paper/decisions/DR-045-direct-close-compression.md`, section 10.

`DirectCloseCoin.restores_anchored` and the composed bound take a run with legal positions of
the game whose first message carries a list of queries
(`Proofs.IVC.Scheme.TwoSlotRDirectCloseCoinLogged`). Here that hypothesis has members: a
prover whose table clears the register, and whose queries fix each accumulator's root, gives
such a run, and the game accepts it with probability one.

* `DirectCloseCoin.withLog_lossless`: the encodings of the game with the list lose nothing
  when those of the game without it lose nothing. `Clears` is the same proposition in both.
* `DirectCloseCoin.honest_run`: **a run with legal positions that the game accepts.** Its
  number of restorations is stated in
  `Proofs.IVC.Scheme.TwoSlotRDirectCloseCoinHonestWithin`.
-/

namespace ProtogaLattice.Exec.IVC.LaneTwoSlotIVC.VariantR

open Finset Equiv ProtogaLattice.Math ProtogaLattice.Protocols ProtogaLattice.Protocols.IVC
  ProtogaLattice.Protocols.TwoSlot ProtogaLattice.Protocols.HashAccumulation
  ProtogaLattice.Protocols.HashAccumulation.CompiledStep
  ProtogaLattice.RoK ProtogaLattice.RoK.Code ProtogaLattice.RoK.HashTree
  ProtogaLattice.Compression ProtogaLattice.Compression.Game
  ProtogaLattice.Compression.Game.Interaction

open ProtogaLattice.RoK.PermQuery

variable {q r N M κ ℓ₀ ℓ₁ ℓz s ℓ₂ t : ℕ} [NeZero q] [Fact q.Prime]
  {X : LaneTwoSlotIVC q r N M κ ℓ₀ ℓ₁ ℓz s ℓ₂ t} {K : Type} [Field K] [Algebra (ZMod q) K]
  {rt cp ν lam l₂ sp tq ρ : ℕ} {R : X.VariantR K cp ν lam l₂ sp tq ρ}
  {Ds : CircuitKind → SpotDecider (ZMod q) cp} [Fact (NonSquare q r)] [NeZero N]
  [DecidableEq K] {E : Type}

namespace DirectCloseCoin

variable [Field E] [Fintype E] [DecidableEq E] [Algebra E K] {Shown : Type}
  {O : Block (ZMod q) rt cp → Block (ZMod q) rt cp} {Paths : (∀ kind, Fin (Ds kind).queries → Fin ν → Bool) → R.CloseTranscript Ds E → Prop}
  (S : R.DirectCloseCoin Ds Shown O E Paths)

omit [DecidableEq K] in
/-- The encodings of the game with the list lose nothing when those of the game without it
lose nothing. -/
theorem withLog_lossless (lossless : S.Lossless) : S.withLog.Lossless :=
  ⟨fun pl f => lossless.encodes pl f.1, fun pl f => lossless.names pl f.1⟩

/-- **A run with legal positions that the game accepts.** Take an oracle `O'` for forward and
backward queries, a list `ts` of queries, and a first message `f` of the game without the
list such that each accumulator's root of its opening is fixed on `ts` with their answers
(`RootFixed`). Let the prover have, at each draw of the positions and each consistency point,
a main message whose table clears the batch at every batching challenge, with true bundled
claims and a property `Good` of the transcript that declares the word read from those queries.

Then some experiment of `ts.length` queries is a run on `O'`, with some number of
restorations, of the state-restoration experiment of `S.withLog.game` whose named positions
are `LogLegal`, and with probability one its result is an accepted transcript with `Good`.
So the runs that `restores_anchored` and the composed bound cover are not an empty class.

The experiment asks `ts`, sends `f` with the list of the answers, and then restores the game
along the paths on which the prover is accepted. It is built for the oracle `O'`. The
verifier's checks do not read the list: only `fixed` is about it. -/
theorem honest_run (lossless : S.Lossless)
    (O' : PermQuery (Block (ZMod q) rt cp) → Block (ZMod q) rt cp)
    (ts : List (PermQuery (Block (ZMod q) rt cp))) (f : S.First)
    (fixed : ∀ kind a, (S.opening f).first kind = some a →
      (R.steps kind).RootFixed (ts.map fun t => (t, O' t)) a.1.root)
    (Good : R.CoinTranscript Ds E → Prop)
    (honest : ∀ (x : SpotCoins Ds) (point : Fin ℓz → E), ∃ m, ∀ batch,
      S.Clears (R.placesAt Ds x.lists) f point m batch ∧
        Bundled (S.transcript f point m batch) ∧
        Good ⟨S.transcript f point m batch, x,
          wordUnder (S.opening f) (ts.map fun t => (t, O' t))⟩) :
    ∃ (queries : ℕ) (I : Interaction (PermQuery (Block (ZMod q) rt cp)) (Block (ZMod q) rt cp)
        (Option (Option (R.CoinTranscript Ds E)))),
      Restores O' id S.withLog.game S.LogLegal [] queries [] I ∧ I.QueryBound ts.length ∧
        prob O' I (fun _ res => ∃ b, res = some b ∧ ∃ T, b = some T ∧ Good T) = 1 := by
  refine exists_honest_run O' _ S.LogLegal ts (some (f, ts.map fun t => (t, O' t)))
    (fun res => ∃ T, res = some T ∧ Good T) ?_ ?_ ?_
  · intro f' log' first
    cases first
  · intro p f' log' first
    obtain ⟨rfl, rfl⟩ := Prod.mk.inj (Option.some.inj first)
    exact ⟨List.prefix_refl _, fixed⟩
  · intro x point
    obtain ⟨m, each⟩ := honest x point
    refine ⟨some m, fun batch => ?_⟩
    obtain ⟨cleared, bundled, good⟩ := each batch
    refine (S.withLog.argument_complete (S.withLog_lossless lossless) _
      (f, ts.map fun t => (t, O' t)) point m batch cleared bundled).bind _ ?_
    rintro _ rfl
    exact ⟨_, rfl, good⟩

end DirectCloseCoin

end ProtogaLattice.Exec.IVC.LaneTwoSlotIVC.VariantR
