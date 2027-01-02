import ProtogaLattice.Proofs.IVC.Scheme.TwoSlotRDirectCloseSided
import ProtogaLattice.Proofs.IVC.Scheme.TwoSlotRDirectCloseCoinComposed

/-!
# A register with side sums on the setup whose first message carries a list of queries

Decision record: `paper/decisions/DR-051-final-proof-size-reduction.md`, section 11.

`DirectCloseCoin.restores_le_add_on` is the step through which the theorems past the game
(`extraction_at_on` and what follows it) read the game of a setup: a run with legal positions
of `S.withLog.game` ends, up to `queries · ε`, in a transcript with the relaxed predicate, the
spot check and the anchored word. Here is that step for the game of a register with side sums
(`DirectCloseCoin.Sided`), with the same event.

* `Sided.withLog`: the register on `S.withLog`, read at the first message without the list.
* `Sided.firstOf`, `Sided.LogLegal`, `Sided.walk_anchored`: a legal position of its game ends in
  an anchored transcript.
* `Sided.withLog_fits`: its draws have the sizes of the register's.
* `Sided.restores_anchored_on`, `Sided.restores_le_add_on`: **the composition on one
  permutation**, with the event of `DirectCloseCoin.restores_le_add_on`.
* `Sided.extraction_at_on`: **the game half** of `DirectCloseCoin.extraction_at_on` for the
  register's game.

Not here: the lift of a prover of `D.game` to `D.withLog.game`
(`TwoSlotRDirectCloseCoinLift.lean` has it for `S.game`), and the theorems past it.
-/

namespace ProtogaLattice.Exec.IVC.LaneTwoSlotIVC.VariantR

open Finset Equiv ProtogaLattice.Math ProtogaLattice.Protocols ProtogaLattice.Protocols.IVC
  ProtogaLattice.Protocols.TwoSlot ProtogaLattice.Protocols.HashAccumulation
  ProtogaLattice.Protocols.HashAccumulation.CompiledStep
  ProtogaLattice.RoK ProtogaLattice.RoK.Code ProtogaLattice.RoK.HashTree
  ProtogaLattice.Compression ProtogaLattice.Compression.Lib ProtogaLattice.Compression.Game
  ProtogaLattice.Exec.IVC.DirectFresh
open ProtogaLattice.RoK.PermQuery ProtogaLattice.Compression.Game.Interaction

variable {q r N M κ ℓ₀ ℓ₁ ℓz s ℓ₂ t : ℕ} [NeZero q] [Fact q.Prime]
  {X : LaneTwoSlotIVC q r N M κ ℓ₀ ℓ₁ ℓz s ℓ₂ t} {K : Type} [Field K] [Algebra (ZMod q) K]
  {rt cp ν lam l₂ sp tq ρ : ℕ} {R : X.VariantR K cp ν lam l₂ sp tq ρ}
  {Ds : CircuitKind → SpotDecider (ZMod q) cp} {E : Type}
  [Field E] [Algebra E K] [Fintype E] [DecidableEq E] [Fact (NonSquare q r)] [NeZero N]
  [DecidableEq K] {Y : Type}

namespace DirectCloseCoin

variable {Shown : Type} {O : Block (ZMod q) rt cp → Block (ZMod q) rt cp}
  {Paths : (∀ kind, Fin (Ds kind).queries → Fin ν → Bool) → R.CloseTranscript Ds E → Prop}

namespace Sided

variable {S : R.DirectCloseCoin Ds Shown O E Paths} (D : S.Sided)

/-- **The register on the setup whose first message carries a list of queries.** Every field
is `D`'s, read at the first message without the list. -/
def withLog : S.withLog.Sided where
  lanes := D.lanes
  values := D.values
  degree := D.degree
  positive := D.positive
  batch := D.batch
  weights := D.weights
  codec := D.codec
  degrees := D.degrees
  fits := D.fits
  rounds := D.rounds
  forms := D.forms
  forms_lanes := D.forms_lanes
  Named := D.Named
  named_nonempty := D.named_nonempty
  named := D.named
  claims := D.claims
  claimed := D.claimed
  sideTruth pl f := D.sideTruth pl f.1
  sideRound pl f := D.sideRound pl f.1
  side_rounds pl f := D.side_rounds pl f.1
  sideEnd := D.sideEnd
  side_end pl f := D.side_end pl f.1
  binds pl f := D.binds pl f.1

/-- The first message of a position of the register's game with the list, where the position
has one. -/
def firstOf (p : Pos D.withLog.game) : Option (S.First × QueryLog q rt cp) :=
  match p with
  | some ⟨some first, _⟩ => some first
  | _ => none

/-- **A legal position of the register's game, at the queries `pre` asked so far**, as
`DirectCloseCoin.LogLegal`: the list of its first message is a prefix of `pre`, and each
accumulator's root of its opening is fixed on the list. -/
def LogLegal (pre : QueryLog q rt cp) (p : Pos D.withLog.game) : Prop :=
  ∀ f log, D.firstOf p = some (f, log) → log <+: pre ∧
    ∀ kind a, (S.opening f).first kind = some a → (R.steps kind).RootFixed log a.1.root

/-- **A legal position's counted path ends in an anchored transcript.** -/
theorem walk_anchored {pre : QueryLog q rt cp} {draws : Log (Option (R.CoinTranscript Ds E))}
    {p : Pos D.withLog.game} {b : Option (R.CoinTranscript Ds E)} (legal : D.LogLegal pre p)
    (walked : walk draws D.withLog.game p = some b) : ∀ T, b = some T → WordAnchored pre T := by
  intro T hT
  match p with
  | none => simp [game, gameWith, walk] at walked
  | some ⟨none, p'⟩ =>
      have : walk draws (Game.pure none) p' = some b := walked
      simp only [walk, Option.some.injEq] at this
      subst this
      cases hT
  | some ⟨some fl, p'⟩ =>
      obtain ⟨prefixed, fixed⟩ := legal fl.1 fl.2 rfl
      have ends : ∀ T, b = some T →
          T.close.opening = S.opening fl.1 ∧ T.word = wordUnder (S.opening fl.1) fl.2 :=
        walk_ends (P := fun res => ∀ T, res = some T →
            T.close.opening = S.opening fl.1 ∧ T.word = wordUnder (S.opening fl.1) fl.2)
          _ p' b (by
            intro x point
            rintro (_ | m)
            · intro T h
              cases h
            intro batch
            show (Game.bind _ _).Ends _
            rw [ends_bind]
            refine Game.Ends.of_forall (fun ok => ?_) _
            intro T h
            split_ifs at h
            obtain rfl := Option.some.inj h
            exact ⟨rfl, rfl⟩) walked
      obtain ⟨opening, word⟩ := ends T hT
      obtain ⟨rest, split⟩ := prefixed
      intro kind a w c first
      rw [opening] at first
      refine ⟨fl.2, rest, split.symm, fixed kind (a, w, c) first, ?_⟩
      rw [word, wordUnder, first]

omit [DecidableEq K] in
/-- The draws of the register's game with the list have the sizes of the game without it. -/
theorem withLog_fits {ε : ℝ} (fits : D.Fits ε) : D.withLog.Fits ε :=
  ⟨fits.shell, fits.mix, fits.shared, fits.main⟩

/-- **The register's bound with the word anchored, on one permutation.** Let the experiment
`I` be a run, on the oracle `O'`, of the state-restoration experiment of `D.withLog.game` with
`queries` restorations, whose named positions are `LogLegal`. With probability at most
`queries · ε` over the coins, its result is an accepted transcript that lacks the relaxed
predicate on `σ` at its drawn elements, or `SpotChecked`, or `WordAnchored` on the run's
queries. `σ` is any function on which the register's paths open. -/
theorem restores_anchored_on {σ : Block (ZMod q) rt cp → Block (ZMod q) rt cp}
    (opens : ∀ pl T, Paths pl T → PathsOpenAt σ pl T) {ε : ℝ} (fits : D.Fits ε)
    (hval : ∀ kind, Function.Injective (R.steps kind).val)
    (hlt : ∀ kind x, (R.steps kind).val x < Fintype.card (ZMod q))
    {O' : PermQuery (Block (ZMod q) rt cp) → Block (ZMod q) rt cp}
    (res : Y → Option (Option (R.CoinTranscript Ds E)))
    {I : Interaction (PermQuery (Block (ZMod q) rt cp)) (Block (ZMod q) rt cp) Y} {queries : ℕ}
    (run : Restores O' res D.withLog.game D.LogLegal [] queries [] I) :
    prob O' I (fun tr y => ¬ ∀ b, res y = some b →
        (∀ T, b = some T →
          R.DirectCloseRelaxed Ds σ T.coins.lists T.close.claim ∧ SpotChecked T) ∧
        ∀ T, b = some T → WordAnchored tr T) ≤ queries * ε :=
  run.prob_not_le _ (fun tr b => ∀ T, b = some T → WordAnchored tr T)
    (D.withLog.game_avoids opens)
    (D.withLog.game_densityLe (D.withLog_fits fits) hval hlt) fits.shell.nonneg
    fun _ _ _ _ legal walked => D.walk_anchored legal walked

/-- **The composition on one permutation**, with the event of
`DirectCloseCoin.restores_le_add_on`: any event `Fails` of the run has probability at most
`queries · ε` plus the probability of `Fails` together with what the run shows: an accepted
transcript has the relaxed predicate on `σ` at its drawn elements, is spot-checked, and
declares the word under each root on the run's queries. Nothing here bounds the second
term. -/
theorem restores_le_add_on {σ : Block (ZMod q) rt cp → Block (ZMod q) rt cp}
    (opens : ∀ pl T, Paths pl T → PathsOpenAt σ pl T) {ε : ℝ} (fits : D.Fits ε)
    (hval : ∀ kind, Function.Injective (R.steps kind).val)
    (hlt : ∀ kind x, (R.steps kind).val x < Fintype.card (ZMod q))
    {O' : PermQuery (Block (ZMod q) rt cp) → Block (ZMod q) rt cp}
    (res : Y → Option (Option (R.CoinTranscript Ds E)))
    {I : Interaction (PermQuery (Block (ZMod q) rt cp)) (Block (ZMod q) rt cp) Y} {queries : ℕ}
    (run : Restores O' res D.withLog.game D.LogLegal [] queries [] I)
    (Fails : QueryLog q rt cp → Y → Prop) :
    prob O' I Fails ≤ queries * ε + prob O' I fun tr y => (∀ b, res y = some b →
        (∀ T, b = some T →
          R.DirectCloseRelaxed Ds σ T.coins.lists T.close.claim ∧ SpotChecked T) ∧
        ∀ T, b = some T → WordAnchored tr T) ∧ Fails tr y :=
  run.prob_le_add _ (fun tr b => ∀ T, b = some T → WordAnchored tr T)
    (D.withLog.game_avoids opens)
    (D.withLog.game_densityLe (D.withLog_fits fits) hval hlt) fits.shell.nonneg
    (fun _ _ _ _ legal walked => D.walk_anchored legal walked) Fails

/-- **The game half on one permutation, for the register's game**, as
`DirectCloseCoin.extraction_at_on`: a run with `LogLegal` positions of `D.withLog.game`, on
`σ` queried forwards and backwards, has `CoinExtractionFails` with probability at most
`queries · ε` plus the probability of `AnchoredExtractionFails`. -/
theorem extraction_at_on {lay : ∀ kind, R.Layout kind}
    {C₀ : Code.LinearCode (ZMod q) (2 ^ ℓz) (2 ^ ν)}
    {ec : ((Fin ν → Bool) → Option K) → Option ((Fin ν → Bool) → K)}
    (bound : CircuitKind → ℕ) {ε : ℝ} {σ : Perm (Block (ZMod q) rt cp)}
    (opens : ∀ pl T, Paths pl T → PathsOpenAt σ pl T) (fits : D.Fits ε)
    (hval : ∀ kind, Function.Injective (R.steps kind).val)
    (hlt : ∀ kind x, (R.steps kind).val x < Fintype.card (ZMod q))
    (res : Y → Option (Option (R.CoinTranscript Ds E)))
    (claimOf : Y → R.DirectCloseIdealClaim Ds)
    {I : Interaction (PermQuery (Block (ZMod q) rt cp)) (Block (ZMod q) rt cp) Y}
    {queries : ℕ} (run : Restores (answer σ) res D.withLog.game D.LogLegal [] queries [] I) :
    prob (answer σ) I (R.CoinExtractionFails lay C₀ ec bound res claimOf σ) ≤
      queries * ε + prob (answer σ) I (R.AnchoredExtractionFails lay C₀ ec bound res claimOf σ) :=
  (D.restores_le_add_on opens fits hval hlt res run
    (R.CoinExtractionFails lay C₀ ec bound res claimOf σ)).trans
    (add_le_add_right (Interaction.prob_mono _ _ fun _ _ both =>
      ⟨fun T hres => ⟨((both.1 _ hres).1 T rfl).1, ((both.1 _ hres).1 T rfl).2,
        (both.1 _ hres).2 T rfl⟩, both.2⟩) _)

end Sided

end DirectCloseCoin

end ProtogaLattice.Exec.IVC.LaneTwoSlotIVC.VariantR
