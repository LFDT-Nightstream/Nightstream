import ProtogaLattice.Proofs.IVC.Scheme.TwoSlotRDirectCloseSolvedLift
import ProtogaLattice.Proofs.IVC.Scheme.TwoSlotRDirectCloseSolvedMoved
import ProtogaLattice.Proofs.IVC.Scheme.TwoSlotRDirectCloseCoinHonestWithin
import ProtogaLattice.Proofs.IVC.Scheme.TwoSlotRDirectCloseArguedSolved

/-!
# The honest prover and the honest run of the game of a register with a reduced message

Decision record: `paper/decisions/DR-051-final-proof-size-reduction.md`, section 19.

`Proofs.IVC.Scheme.TwoSlotRDirectCloseCoinHonestWithin` gives the first register's game an
honest prover with its positions as data and an honest run with legal positions, each with a
stated number of restorations. Here the same are for the game of a register `Solved`. After a
first message every path has at most `rounds + wVars + 10` draws, where `rounds` bounds the
rounds of the sum-check in two phases and `wVars` is the rounds of the main sum-check on two
committed tables. The ten are the positions, the consistency point, the batching challenge,
the mixing challenge, the four challenges of the sum-check and the two of the main one.

The draws of the sum-checks are `DirectFresh.solvedSplitGame_drawsLe` of
`Proofs.IVC.Scheme.TwoSlotRDirectCloseArguedSolved`.

* `DirectCloseCoin.gameWith_drawsLe`: the draws of the game around an argument.
* `Solved.argument_drawsLe`, `Solved.game_drawsLe`: the draws of the register's game.
* `Solved.honest_prover_within`: **a prover with positions of the game without the list**,
  with `rounds + wVars + 10` restorations and no query, whose output on every oracle is the
  game's result, in any end that the prover can ensure.
* `Solved.withLog_lossless`: the encodings of the game with the list lose nothing.
* `Solved.honest_run_within`: **a run with legal positions that the game with the list
  accepts, with `rounds + wVars + 10` restorations.**
-/

namespace ProtogaLattice.Exec.IVC.LaneTwoSlotIVC.VariantR

open Finset Equiv ProtogaLattice.Math ProtogaLattice.Protocols ProtogaLattice.Protocols.IVC
  ProtogaLattice.Protocols.TwoSlot ProtogaLattice.Protocols.HashAccumulation
  ProtogaLattice.Protocols.HashAccumulation.CompiledStep
  ProtogaLattice.RoK ProtogaLattice.RoK.Code ProtogaLattice.RoK.HashTree
  ProtogaLattice.Compression ProtogaLattice.Compression.Game
  ProtogaLattice.Compression.Game.Interaction ProtogaLattice.Exec.IVC.DirectFresh

open ProtogaLattice.RoK.PermQuery

variable {q r N M κ ℓ₀ ℓ₁ ℓz s ℓ₂ t : ℕ} [NeZero q] [Fact q.Prime]
  {X : LaneTwoSlotIVC q r N M κ ℓ₀ ℓ₁ ℓz s ℓ₂ t} {K : Type} [Field K] [Algebra (ZMod q) K]
  {rt cp ν lam l₂ sp tq ρ : ℕ} {R : X.VariantR K cp ν lam l₂ sp tq ρ}
  {Ds : CircuitKind → SpotDecider (ZMod q) cp} [Fact (NonSquare q r)] [NeZero N]
  [DecidableEq K] {E : Type}

namespace DirectCloseCoin

variable [Field E] [Fintype E] [DecidableEq E] [Algebra E K] {Shown : Type}
  {O : Block (ZMod q) rt cp → Block (ZMod q) rt cp}
  {Paths : (∀ kind, Fin (Ds kind).queries → Fin ν → Bool) → R.CloseTranscript Ds E → Prop}

/-- **The game around an argument with at most `d` draws has at most `d + 3` draws on every
path**: the positions, the consistency point, the batching challenge and the argument's. -/
theorem gameWith_drawsLe (S : R.DirectCloseCoin Ds Shown O E Paths) (arg : S.Argument) {d : ℕ}
    (within : ∀ pl f point m batch, (arg pl f point m batch).DrawsLe d) :
    (S.gameWith arg).DrawsLe (d + 3) := by
  rintro (_ | f)
  · trivial
  refine ⟨Nat.succ_pos _, fun x => ⟨Nat.succ_pos _, fun point => ?_⟩⟩
  rintro (_ | m)
  · trivial
  refine ⟨Nat.succ_pos _, fun batch => ?_⟩
  refine DrawsLe.mono (d := d + 0) ?_ (by omega)
  refine DrawsLe.bind (within _ f point m batch) fun _ => ?_
  exact trivial

namespace Solved

variable {S : R.DirectCloseCoin Ds Shown O E Paths} (D : S.Solved)

omit [DecidableEq K] in
/-- **The register's argument has at most `rounds + wVars + 7` draws on every path**, where
the sum-check in two phases has at most `rounds` rounds at every view. -/
theorem argument_drawsLe {rounds : ℕ} (short : ∀ V, (D.split.base.batch V).n ≤ rounds)
    (pl : ∀ kind, Fin (Ds kind).queries → Fin ν → Bool) (f : S.First) (point : Fin ℓz → E)
    (m : S.Main) (batch : E) :
    (D.argument pl f point m batch).DrawsLe (rounds + S.wVars + 7) :=
  ⟨Nat.succ_pos _, fun ζ =>
    (solvedSplitGame_drawsLe _ _ _ _ _ _ _ _ _ _ (D.split.base.rounds _) _ _ _ _ _ _).mono
      (by have := short (S.view pl f point m batch); omega)⟩

/-- **Every path of the register's game has at most `rounds + wVars + 10` draws.** -/
theorem game_drawsLe {rounds : ℕ} (short : ∀ V, (D.split.base.batch V).n ≤ rounds) :
    D.game.DrawsLe (rounds + S.wVars + 10) :=
  S.gameWith_drawsLe D.argument (D.argument_drawsLe short)

/-- **A state-restoration prover of the register's game without the list, with a stated
number of restorations.** Where the sum-check in two phases has at most `rounds` rounds at
every view and the prover can ensure the end `P` of the game: some prover with its positions
as data asks no query, has `rounds + S.wVars + 10` restorations on every path, and on every
oracle its output is the game's result on its final path, which is in `P`, with probability
one. -/
theorem honest_prover_within {rounds : ℕ} (short : ∀ V, (D.split.base.batch V).n ≤ rounds)
    (P : Option (R.CoinTranscript Ds E) → Prop) (ensure : CanEnsure D.game P) :
    ∃ prover : Restorer (PermQuery (Block (ZMod q) rt cp)) (Block (ZMod q) rt cp) D.game
        (Option (R.CoinTranscript Ds E)),
      prover.Rounds (rounds + S.wVars + 10) ∧ prover.Asks 0 ∧
        ∀ O' : PermQuery (Block (ZMod q) rt cp) → Block (ZMod q) rt cp,
          prob O' (prover.erase []) (fun _ y => y.2 = some y.1 ∧ P y.1) = 1 :=
  Restorer.exists_honest (D.game_drawsLe short) ensure

variable {D}

omit [DecidableEq K] in
/-- The encodings of the register with the list lose nothing when those of the register
without it lose nothing. -/
theorem withLog_lossless (lossless : D.Lossless) : D.withLog.Lossless :=
  ⟨⟨⟨fun pl f => lossless.split.base.encodes pl f.1,
      fun pl f => lossless.split.base.names pl f.1⟩,
    fun pl f => lossless.split.tails pl f.1⟩, fun pl f => lossless.sends pl f.1⟩

/-- **A run with legal positions that the register's game with the list accepts, with a
stated number of restorations.** Take an oracle `O'` for forward and backward queries, a list
`ts` of queries, and a first message `f` of the game without the list such that each
accumulator's root of its opening is fixed on `ts` with their answers (`RootFixed`). Let the
prover have, at each draw of the positions and each consistency point, a main message whose
table clears the register at every batching challenge, with every sum at its claimed value
and a property `Good` of the transcript that declares the word read from those queries.

Then some experiment of `ts.length` queries is a run on `O'`, with
`rounds + S.wVars + 10` restorations, of the state-restoration experiment of
`D.withLog.game` whose named positions are `D.LogLegal`, and with probability one its result
is an accepted transcript with `Good`. So the runs that `Solved.restores_le_add_on` and
`Solved.extraction_at_on` cover are not an empty class.

The experiment asks `ts`, sends `f` with the list of the answers, and then restores the game
along the paths on which the prover is accepted. It is built for the oracle `O'`. -/
theorem honest_run_within (lossless : D.Lossless) {rounds : ℕ}
    (short : ∀ V, (D.split.base.batch V).n ≤ rounds)
    (O' : PermQuery (Block (ZMod q) rt cp) → Block (ZMod q) rt cp)
    (ts : List (PermQuery (Block (ZMod q) rt cp))) (f : S.First)
    (fixed : ∀ kind a, (S.opening f).first kind = some a →
      (R.steps kind).RootFixed (ts.map fun t => (t, O' t)) a.1.root)
    (Good : R.CoinTranscript Ds E → Prop)
    (honest : ∀ (x : SpotCoins Ds) (point : Fin ℓz → E), ∃ m, ∀ batch,
      D.split.base.Clears (R.placesAt Ds x.lists) f point m batch ∧
        D.split.base.Starts (R.placesAt Ds x.lists) f point m batch ∧
        Good ⟨S.transcript f point m batch, x,
          wordUnder (S.opening f) (ts.map fun t => (t, O' t))⟩) :
    ∃ I : Interaction (PermQuery (Block (ZMod q) rt cp)) (Block (ZMod q) rt cp)
        (Option (Option (R.CoinTranscript Ds E))),
      Restores O' id D.withLog.game D.LogLegal [] (rounds + S.wVars + 10) [] I ∧
        I.QueryBound ts.length ∧
        prob O' I (fun _ res => ∃ b, res = some b ∧ ∃ T, b = some T ∧ Good T) = 1 := by
  have within := D.withLog.game_drawsLe (rounds := rounds) short
  refine exists_honest_run_within O' _ D.LogLegal ts (some (f, ts.map fun t => (t, O' t)))
    (fun res => ∃ T, res = some T ∧ Good T) ?_ ?_ ?_
    (within (some (f, ts.map fun t => (t, O' t))))
  · intro f' log' first
    cases first
  · intro p f' log' first
    obtain ⟨rfl, rfl⟩ := Prod.mk.inj (Option.some.inj first)
    exact ⟨List.prefix_refl _, fixed⟩
  · intro x point
    obtain ⟨m, each⟩ := honest x point
    refine ⟨some m, fun batch => ?_⟩
    obtain ⟨cleared, starts, good⟩ := each batch
    refine (D.withLog.argument_complete (withLog_lossless lossless) _
      (f, ts.map fun t => (t, O' t)) point m batch cleared starts).bind _ ?_
    rintro _ rfl
    exact ⟨_, rfl, good⟩

end Solved

end DirectCloseCoin

end ProtogaLattice.Exec.IVC.LaneTwoSlotIVC.VariantR
