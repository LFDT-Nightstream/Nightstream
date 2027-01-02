import ProtogaLattice.Proofs.IVC.Scheme.TwoSlotRDirectCloseSidedLogged
import ProtogaLattice.Proofs.Compression.Fresh.Direct.SplitClaim

/-!
# Variant R: a register whose rounds past its sums' rounds have a shorter encoding

Decision record: `paper/decisions/DR-051-final-proof-size-reduction.md`, section 13. The sums
of a register `DirectCloseCoin.Sided` have `ℓ₀ + ℓ₁` variables and its batch has more rounds.
In a later round the sums' part of the round polynomial is a constant. `Split` is a register
with a second encoding for the later rounds, which reads one element that the prover names
after round `ℓ₀ + ℓ₁`. Its game is the first game's moves around `DirectFresh.splitGame`.

Every statement of knowledge here has the event and the bound of the register `base`: the
draws are `base`'s, and no bad set reads the named element.

* `DirectCloseCoin.Split`: **the register**: a register `base` and the encoding `tail`.
* `Split.argument`, `Split.game`: **its argument and its game.**
* `Split.argument_avoids`, `Split.game_avoids`, `Split.game_densityLe`, `Split.sound`,
  `Split.real_sound`: **knowledge**, `Q · ε` with ideal openings, for draws that fit as
  `base`'s do.
* `Split.Lossless`, `Split.argument_complete`, `Split.game_complete`,
  `Split.game_complete_prob`: **the game accepts** a prover whose table clears the register
  and whose sums start at their claimed values.
* `Split.withLog`, `Split.firstOf`, `Split.LogLegal`, `Split.walk_anchored`,
  `Split.restores_le_add_on`, `Split.extraction_at_on`: **the composition on one permutation**
  with the event of `DirectCloseCoin.restores_le_add_on`, and the game half of
  `DirectCloseCoin.extraction_at_on`.
-/

namespace ProtogaLattice.Exec.IVC.LaneTwoSlotIVC.VariantR

open Finset Equiv Polynomial ProtogaLattice.Math ProtogaLattice.Protocols
  ProtogaLattice.Protocols.IVC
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

/-- **A register with a second encoding for the rounds past its sums' rounds.** `base` is the
register, whose encoding serves the first `ℓ₀ + ℓ₁` rounds, and `tail` is the encoding of the
later rounds at the batch's `α` and the element that the prover names between them. -/
structure Split (S : R.DirectCloseCoin Ds Shown O E Paths) where
  base : S.Sided
  tail : ∀ V, (Fin (base.batch V).n → E) → E → RoundCodec E base.degree

namespace Split

variable {S : R.DirectCloseCoin Ds Shown O E Paths} (D : S.Split)

/-- **The register's argument on the two tables at the positions `pl`**: the mixing challenge,
then the one sum-check in two phases for the batch and every sum, the named values, and the
scalar main sum-check. -/
noncomputable def argument : S.Argument := fun pl f point m batch =>
  .draw E (D.base.mixBad pl f point m batch) fun ζ =>
    splitGame (D.base.batch (S.view pl f point m batch))
      (D.base.weights (S.view pl f point m batch)) (S.table f m) S.wVars
      (D.base.codec (S.view pl f point m batch)) (D.tail (S.view pl f point m batch))
      (D.base.side pl f point m batch ζ) (D.base.forms (S.view pl f point m batch))
      (D.base.finish (S.view pl f point m batch) ζ) D.base.Named
      (D.base.named (S.view pl f point m batch))

/-- **The game of the register**: the first game's moves around the register's argument. -/
noncomputable def game : Game (Option (R.CoinTranscript Ds E)) :=
  S.gameWith D.argument

/-- **What an accepted run of the register's argument shows**, on a path that avoids the bad
sets: what `Sided.argument_avoids` shows for `base`. -/
theorem argument_avoids (pl : ∀ kind, Fin (Ds kind).queries → Fin ν → Bool) (f : S.First)
    (point : Fin ℓz → E) (m : S.Main) (batch : E) :
    (D.argument pl f point m batch).Avoids fun ok => ok = true →
      LaneChecked (S.transcript f point m batch) ∧
        Paths pl (S.transcript f point m batch) ∧
        JointAcceptedAt S.generator pl (S.transcript f point m batch) ∧
        Bundled (S.transcript f point m batch) := by
  intro ζ ζgood
  refine (splitGame_avoids (D.base.degrees _) (D.base.fits _)
    (D.base.side_truth pl f point m batch ζ) (D.base.rounds _) S.two (D.base.forms_lanes _)
    (D.base.side_ends pl f point m batch ζ)).mono fun ok shown accept => ?_
  obtain ⟨rows, sideTrue, named⟩ := shown accept
  exact D.base.binds pl f point m batch rows named
    (D.base.claimed_of_mix pl f point m batch ζgood sideTrue)

omit [DecidableEq K] in
/-- Each draw of the register's argument has density at most `ε`, when `base`'s draws fit. -/
theorem argument_densityLe {ε : ℝ} (fits : D.base.Fits ε)
    (pl : ∀ kind, Fin (Ds kind).queries → Fin ν → Bool) (f : S.First) (point : Fin ℓz → E)
    (m : S.Main) (batch : E) : (D.argument pl f point m batch).DensityLe ε := by
  refine ⟨?_, fun ζ => ?_⟩
  · exact (density_zeros_le (coeffPoly_natDegree_le _)).trans fits.mix
  · exact splitGame_densityLe (D.base.degrees _) (D.base.fits _) D.base.positive
      (D.base.side_truth pl f point m batch ζ) (D.base.rounds _) (fits.shared _) fits.main

/-- **On each path of the register's game that avoids the bad sets, an accepted transcript has
the relaxed predicate on `σ` at the drawn elements and is spot-checked against the declared
word**: the conclusion of `Sided.game_avoids`. -/
theorem game_avoids {σ : Block (ZMod q) rt cp → Block (ZMod q) rt cp}
    (opens : ∀ pl T, Paths pl T → PathsOpenAt σ pl T) :
    D.game.Avoids fun res => ∀ T, res = some T →
      R.DirectCloseRelaxed Ds σ T.coins.lists T.close.claim ∧ SpotChecked T :=
  S.gameWith_avoids fun pl f point m batch =>
    (D.argument_avoids pl f point m batch).mono fun _ shown accept =>
      ⟨(shown accept).1, opens _ _ (shown accept).2.1, (shown accept).2.2⟩

/-- **Each draw of the register's game has density at most `ε`**, when `base`'s draws fit. -/
theorem game_densityLe {ε : ℝ} (fits : D.base.Fits ε)
    (hval : ∀ kind, Function.Injective (R.steps kind).val)
    (hlt : ∀ kind x, (R.steps kind).val x < Fintype.card (ZMod q)) : D.game.DensityLe ε :=
  S.gameWith_densityLe fits.shell hval hlt (D.argument_densityLe fits)

/-- **Knowledge of the register's game, with ideal openings.** In the state-restoration
experiment with `Q` queries, against every strategy of the prover, the verifier accepts a
transcript that does not have the relaxed predicate on `σ` at its drawn elements, or is not
spot-checked against the declared word, with probability at most `Q · ε`. The event and the
bound are those of `Sided.sound` for `base`. -/
theorem sound {σ : Block (ZMod q) rt cp → Block (ZMod q) rt cp}
    (opens : ∀ pl T, Paths pl T → PathsOpenAt σ pl T) {ε : ℝ} (fits : D.base.Fits ε)
    (hval : ∀ kind, Function.Injective (R.steps kind).val)
    (hlt : ∀ kind x, (R.steps kind).val x < Fintype.card (ZMod q))
    (st : Strategy (Option (Option (R.CoinTranscript Ds E)))) (Q : ℕ) :
    prob st (restore D.game Q [])
        (fun res => ¬ ∀ a, res = some a → ∀ T, a = some T →
          R.DirectCloseRelaxed Ds σ T.coins.lists T.close.claim ∧ SpotChecked T) ≤ Q * ε :=
  restore_sound D.game st (fun res => ∀ T, res = some T →
      R.DirectCloseRelaxed Ds σ T.coins.lists T.close.claim ∧ SpotChecked T) ε
    (D.game_avoids opens) (D.game_densityLe fits hval hlt) fits.shell.nonneg Q

/-- **Knowledge of the register's game, with Akita's openings.** Under `OpeningKnowledge` for
the register's game and that event with the error `εAkita`, each real prover wins with
probability at most `Q · ε + εAkita`. -/
theorem real_sound {σ : Block (ZMod q) rt cp → Block (ZMod q) rt cp}
    (opens : ∀ pl T, Paths pl T → PathsOpenAt σ pl T) {ε : ℝ} (fits : D.base.Fits ε)
    (hval : ∀ kind, Function.Injective (R.steps kind).val)
    (hlt : ∀ kind x, (R.steps kind).val x < Fintype.card (ZMod q)) {Real : Type}
    (winsOf : Real → ℝ) (Q : ℕ) (εAkita : ℝ)
    (akita : OpeningKnowledge D.game winsOf
      (fun res => ¬ ∀ a, res = some a → ∀ T, a = some T →
        R.DirectCloseRelaxed Ds σ T.coins.lists T.close.claim ∧ SpotChecked T) Q εAkita)
    (real : Real) : winsOf real ≤ Q * ε + εAkita :=
  OpeningKnowledge.transfer akita (fun st => D.sound opens fits hval hlt st Q) real

/-- **The register's encodings lose nothing of the prover's messages.** `base`'s do, and at
each point of the sums' rounds the prover can name an element whose encoding has a message for
each true round polynomial of a later round. -/
structure Lossless : Prop where
  base : D.base.Lossless
  tails : ∀ pl f point m batch' ζ α γ β mix (mid : List E), mid.length = ℓ₀ + ℓ₁ →
    ∃ hint, ∀ cs : List E, (mid ++ cs).length < (D.base.batch (S.view pl f point m batch')).n →
    ∃ msg, (D.tail (S.view pl f point m batch') α hint).decode (mid ++ cs)
        ((D.base.batch (S.view pl f point m batch')).truth
            ((D.base.batch (S.view pl f point m batch')).columns S.wVars (S.table f m)
              (D.base.weights (S.view pl f point m batch'))) α γ β (mid ++ cs) +
          mix * padTruth (D.base.side pl f point m batch' ζ).rounds
            (D.base.batch (S.view pl f point m batch')).n
            (D.base.side pl f point m batch' ζ).truth (mid ++ cs)) msg =
      (D.base.batch (S.view pl f point m batch')).rounds
          ((D.base.batch (S.view pl f point m batch')).columns S.wVars (S.table f m)
            (D.base.weights (S.view pl f point m batch'))) α γ β (mid ++ cs) +
        C mix * padRound (D.base.side pl f point m batch' ζ).rounds
          (D.base.batch (S.view pl f point m batch')).n
          (D.base.side pl f point m batch' ζ).truth
          (D.base.side pl f point m batch' ζ).round (mid ++ cs)

omit [DecidableEq K] in
/-- **The register's argument accepts a table that clears it and whose sums start at their
claimed values**, for lossless encodings, at every challenge. -/
theorem argument_complete (lossless : D.Lossless)
    (pl : ∀ kind, Fin (Ds kind).queries → Fin ν → Bool) (f : S.First) (point : Fin ℓz → E)
    (m : S.Main) (batch : E) (cleared : D.base.Clears pl f point m batch)
    (starts : D.base.Starts pl f point m batch) :
    CanEnsure (D.argument pl f point m batch) fun ok => ok = true := by
  intro ζ
  have claimed : (D.base.side pl f point m batch ζ).claim =
      (D.base.side pl f point m batch ζ).truth [] := by
    unfold Sided.side
    dsimp only
    congr 1
    funext i
    rw [show embed (K := K) ([] : List E) = [] from rfl]
    exact (starts i).symm
  exact splitGame_complete (D.base.degrees _) (D.base.fits _)
    (D.base.side_truth pl f point m batch ζ) (D.base.rounds _) (D.base.forms_lanes _)
    (D.base.side_ends pl f point m batch ζ) cleared claimed
    (fun α γ β mix at' inside => lossless.base.encodes pl f point m batch ζ α γ β mix at'
      (inside.trans_le (D.base.rounds _)))
    (lossless.tails pl f point m batch ζ) (lossless.base.names pl f point m batch)

/-- **The register's game accepts a prover whose table clears the register**, as
`Sided.game_complete` states it for `base`. -/
theorem game_complete (lossless : D.Lossless) (f : S.First)
    (Good : R.CloseTranscript Ds E → Prop)
    (honest : ∀ (x : SpotCoins Ds) (point : Fin ℓz → E), ∃ m, ∀ batch,
      D.base.Clears (R.placesAt Ds x.lists) f point m batch ∧
        D.base.Starts (R.placesAt Ds x.lists) f point m batch ∧
        Good (S.transcript f point m batch)) :
    CanEnsure D.game fun res => ∃ T, res = some T ∧ Good T.close :=
  S.gameWith_complete f Good fun x point => by
    obtain ⟨m, each⟩ := honest x point
    exact ⟨m, fun batch => ⟨D.argument_complete lossless _ f point m batch (each batch).1
      (each batch).2.1, (each batch).2.2⟩⟩

/-- **The register's game accepts that prover with probability 1**, under the strategy
`ensuring`. -/
theorem game_complete_prob (lossless : D.Lossless) (f : S.First)
    (Good : R.CloseTranscript Ds E → Prop)
    (honest : ∀ (x : SpotCoins Ds) (point : Fin ℓz → E), ∃ m, ∀ batch,
      D.base.Clears (R.placesAt Ds x.lists) f point m batch ∧
        D.base.Starts (R.placesAt Ds x.lists) f point m batch ∧
        Good (S.transcript f point m batch)) :
    prob (ensuring fun res => ∃ T, res = some T ∧ Good T.close) D.game
      (fun res => ∃ T, res = some T ∧ Good T.close) = 1 :=
  (D.game_complete lossless f Good honest).prob_one

/-- **The register on the setup whose first message carries a list of queries.** -/
def withLog : S.withLog.Split :=
  ⟨D.base.withLog, D.tail⟩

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

/-- **The composition on one permutation**, with the event of
`DirectCloseCoin.restores_le_add_on`: any event `Fails` of a run of the state-restoration
experiment of the register's game with the list, with `queries` restorations and legal
positions, has probability at most `queries · ε` plus the probability of `Fails` together
with what the run shows: an accepted transcript has the relaxed predicate on `σ` at its drawn
elements, is spot-checked, and declares the word under each root on the run's queries. -/
theorem restores_le_add_on {σ : Block (ZMod q) rt cp → Block (ZMod q) rt cp}
    (opens : ∀ pl T, Paths pl T → PathsOpenAt σ pl T) {ε : ℝ} (fits : D.base.Fits ε)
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
    (D.withLog.game_densityLe (D.base.withLog_fits fits) hval hlt) fits.shell.nonneg
    (fun _ _ _ _ legal walked => D.walk_anchored legal walked) Fails

/-- **The game half on one permutation, for the register's game**, as
`DirectCloseCoin.extraction_at_on`: a run with `LogLegal` positions of `D.withLog.game`, on
`σ` queried forwards and backwards, has `CoinExtractionFails` with probability at most
`queries · ε` plus the probability of `AnchoredExtractionFails`. -/
theorem extraction_at_on {lay : ∀ kind, R.Layout kind}
    {C₀ : Code.LinearCode (ZMod q) (2 ^ ℓz) (2 ^ ν)}
    {ec : ((Fin ν → Bool) → Option K) → Option ((Fin ν → Bool) → K)}
    (bound : CircuitKind → ℕ) {ε : ℝ} {σ : Perm (Block (ZMod q) rt cp)}
    (opens : ∀ pl T, Paths pl T → PathsOpenAt σ pl T) (fits : D.base.Fits ε)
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

end Split

end DirectCloseCoin

end ProtogaLattice.Exec.IVC.LaneTwoSlotIVC.VariantR
