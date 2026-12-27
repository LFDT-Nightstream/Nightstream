import ProtogaLattice.Proofs.IVC.Scheme.TwoSlotRDirectCloseCoin
import ProtogaLattice.Proofs.Compression.Game.OracleExperiment
import ProtogaLattice.Proofs.Compression.Game.RestorationDrawBudget

/-!
# The game with drawn positions, with the word read from the experiment's queries

Decision record: `paper/decisions/DR-045-direct-close-compression.md`, section 10.

The game of `Proofs.IVC.Scheme.TwoSlotRDirectCloseCoin` counts the positions' draw against the
word that the first message declares, and nothing in the game says which word is under an
accumulator's root. Here the first message carries a list of permutation queries with their
answers, and the declared word is the word read from that list under each accumulator's root.
The committed oracle is then the one read from the query table (ePrint 2016/116), over a
permutation queried forwards and backwards (the ideal-permutation model, ePrint 2025/536).

* `WordAnchored`: **the declared word is the word under the root**, on the experiment's
  queries.
* `QueryLog`, `wordUnder`: a list of queries with their answers, and the word read from it
  under each accumulator's root of an opening.
* `DirectCloseCoin.withLog`: **the setup whose first message carries the list.** The game is
  not changed: the list and the opening are fixed before the positions are drawn, so the node
  of the draw is fixed before the draw.
* `DirectCloseCoin.LogLegal`: **a legal position.** The list in the first message is a prefix
  of the queries asked so far, and each accumulator's root in the opening is `RootFixed` on
  the list.
* `DirectCloseCoin.walk_anchored`: a legal position's counted path ends in a transcript with
  `WordAnchored` at the queries asked.
* `DirectCloseCoin.withLog_fits`: the draws have the sizes of the setup without the list.
* `DirectCloseCoin.restores_anchored`: **on any one permutation**, a run with legal positions
  ends in a transcript that lacks the relaxed predicate, `SpotChecked` or `WordAnchored` with
  probability at most `queries · ε`.
* `DirectCloseCoin.restores_le_add`: the composition on one permutation: any event costs at
  most `queries · ε` more than the event with those three properties.

Scope. `LogLegal` restricts the experiments covered. It asks of each position that the
experiment names that the list it carries was asked already, and that each accumulator's root
is fixed on that list: the experiment has queried the hash call that outputs the root, or one
that reads the root as a child. A prover that builds the tree under the root does so. A prover
that sends a root that no query fixes is outside the statement, and so is a list that holds a
pair the permutation did not answer.

Neither condition is derived in this file. Both are reached from every state-restoration
prover of the game without the list in `Proofs.IVC.Scheme.TwoSlotRDirectCloseCoinLift`: the
lift there records the queries asked when an opening is first named, and asks one forward
query on an input whose first child is the root (`CompiledStep.rootFixed_touch`), at most
`2 · (restorations + 1)` queries in all. The theorems here are about the lifted run. Its
queries are the prover's with those root queries inserted, and its declared word is the one
read from the list.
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
  [DecidableEq K] {E Y : Type}

/-- **The declared word is the word under the root**, on the experiment's queries `tr`: for
each accumulator of the transcript, on some prefix of `tr` the accumulator's root is fixed and
the declared word is the word read under it from that prefix. -/
def WordAnchored (tr : List (PermQuery (Block (ZMod q) rt cp) × Block (ZMod q) rt cp))
    (T : R.CoinTranscript Ds E) : Prop :=
  ∀ kind a w c, T.close.opening.first kind = some (a, w, c) →
    ∃ tr₁ tr₂, tr = tr₁ ++ tr₂ ∧ (R.steps kind).RootFixed tr₁ a.root ∧
      T.word kind = (R.steps kind).readAcc tr₁ a.root

/-- Permutation queries with their answers, oldest first. -/
abbrev QueryLog (q rt cp : ℕ) : Type :=
  List (PermQuery (Block (ZMod q) rt cp) × Block (ZMod q) rt cp)

/-- **The word under each accumulator's root of an opening, read from a list of queries**, and
the zero word for a kind with no accumulator. -/
def wordUnder (o : R.CloseOpening) (log : QueryLog q rt cp) (kind : CircuitKind) :
    (Fin ν → Bool) → K :=
  match o.first kind with
  | none => 0
  | some a => (R.steps kind).readAcc log a.1.root

namespace DirectCloseCoin

variable [Field E] [Fintype E] [DecidableEq E] [Algebra E K] {Shown : Type}
  {O : Block (ZMod q) rt cp → Block (ZMod q) rt cp}
  {Paths : (∀ kind, Fin (Ds kind).queries → Fin ν → Bool) → R.CloseTranscript Ds E → Prop}
  (S : R.DirectCloseCoin Ds Shown O E Paths)

/-- **The setup whose first message carries a list of queries and declares the word read from
it** under each accumulator's root (`wordUnder`). Every other field is `S`'s, read at the first
message without the list. The verifier's checks do not read the list. -/
def withLog : R.DirectCloseCoin Ds Shown O E Paths :=
  { S with
    First := S.First × QueryLog q rt cp
    opening := fun f => S.opening f.1
    word := fun f => wordUnder (S.opening f.1) f.2
    body := fun f => S.body f.1
    shown := fun f => S.shown f.1
    table := fun f => S.table f.1
    bundle_end := fun pl f => S.bundle_end pl f.1
    binds := fun pl f => S.binds pl f.1 }

/-- The first message of a position of the game with the list, where the position has one. -/
def firstOf (p : Pos S.withLog.game) : Option (S.First × QueryLog q rt cp) :=
  match p with
  | some ⟨some first, _⟩ => some first
  | _ => none

/-- **A legal position, at the queries `pre` asked so far.** If the position has a first
message, its list is a prefix of `pre` and each accumulator's root of its opening is fixed on
the list (`RootFixed`): it is the digest of a known output, or a child in the rate of a known
input.

This restricts the experiments covered. An experiment that names a first message whose list it
has not asked, or whose root no query of the list fixes, is not a run with legal positions. -/
def LogLegal (pre : QueryLog q rt cp) (p : Pos S.withLog.game) : Prop :=
  ∀ f log, S.firstOf p = some (f, log) → log <+: pre ∧
    ∀ kind a, (S.opening f).first kind = some a → (R.steps kind).RootFixed log a.1.root

/-- **A legal position's counted path ends in an anchored transcript.** Whatever draws were
answered, a transcript that a legal position's path returns has `WordAnchored` at the queries
asked: its opening and its word are the first message's, the list is a prefix of the queries,
and each root is fixed on the list. -/
theorem walk_anchored {pre : QueryLog q rt cp} {draws : Log (Option (R.CoinTranscript Ds E))}
    {p : Pos S.withLog.game} {b : Option (R.CoinTranscript Ds E)} (legal : S.LogLegal pre p)
    (walked : walk draws S.withLog.game p = some b) : ∀ T, b = some T → WordAnchored pre T := by
  intro T hT
  match p with
  | none => simp [game, walk] at walked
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
/-- The draws of the game with the list have the sizes of the game without it. -/
theorem withLog_fits {ε : ℝ} (fits : S.Fits ε) : S.withLog.Fits ε :=
  ⟨fits.nonneg, fits.spot, fits.point, fits.batch, fits.mix, fits.shared, fits.main⟩

/-- **The game's bound with the word anchored, on any one permutation.** Let the experiment
`I` be a run, on the oracle `O'`, of the state-restoration experiment of `S.withLog.game` with
`queries` restorations, whose named positions are `LogLegal` at the queries asked before them.
With probability at most `queries · ε` over the coins, its result is an accepted transcript
that lacks the relaxed predicate at its drawn elements, or `SpotChecked`, or `WordAnchored` on
the run's queries. No permutation is sampled: `O'` is any function, the fixed Poseidon2
permutation with its inverse among them.

`LogLegal` is a restriction on the experiment: each first message it names carries a list of
queries it has asked, on which each accumulator's root is fixed (`RootFixed`). `hval` and
`hlt` say that the field's elements are numbered below its size. -/
theorem restores_anchored (S : R.DirectCloseCoin Ds Shown O E) {ε : ℝ} (fits : S.Fits ε)
    (hval : ∀ kind, Function.Injective (R.steps kind).val)
    (hlt : ∀ kind x, (R.steps kind).val x < Fintype.card (ZMod q))
    {O' : PermQuery (Block (ZMod q) rt cp) → Block (ZMod q) rt cp}
    (res : Y → Option (Option (R.CoinTranscript Ds E)))
    {I : Interaction (PermQuery (Block (ZMod q) rt cp)) (Block (ZMod q) rt cp) Y} {queries : ℕ}
    (run : Restores O' res S.withLog.game S.LogLegal [] queries [] I) :
    prob O' I (fun tr y => ¬ ∀ b, res y = some b →
        (∀ T, b = some T →
          R.DirectCloseRelaxed Ds O T.coins.lists T.close.claim ∧ SpotChecked T) ∧
        ∀ T, b = some T → WordAnchored tr T) ≤ queries * ε :=
  run.prob_not_le _ (fun tr b => ∀ T, b = some T → WordAnchored tr T) S.withLog.game_avoids
    (S.withLog.game_densityLe (S.withLog_fits fits) hval hlt) fits.nonneg
    fun _ _ _ _ legal walked => S.walk_anchored legal walked

/-- **The composition on any one permutation.** Under the hypotheses of `restores_anchored`,
any event `Fails` of the run has probability at most `queries · ε` plus the probability of
`Fails` together with what the run shows: an accepted transcript has the relaxed predicate at
its drawn elements, is spot-checked, and declares the word under each root on the run's
queries. No permutation is sampled, and nothing here bounds the second term. `LogLegal`
restricts the experiment as in `restores_anchored`. -/
theorem restores_le_add (S : R.DirectCloseCoin Ds Shown O E) {ε : ℝ} (fits : S.Fits ε)
    (hval : ∀ kind, Function.Injective (R.steps kind).val)
    (hlt : ∀ kind x, (R.steps kind).val x < Fintype.card (ZMod q))
    {O' : PermQuery (Block (ZMod q) rt cp) → Block (ZMod q) rt cp}
    (res : Y → Option (Option (R.CoinTranscript Ds E)))
    {I : Interaction (PermQuery (Block (ZMod q) rt cp)) (Block (ZMod q) rt cp) Y} {queries : ℕ}
    (run : Restores O' res S.withLog.game S.LogLegal [] queries [] I)
    (Fails : QueryLog q rt cp → Y → Prop) :
    prob O' I Fails ≤ queries * ε + prob O' I fun tr y => (∀ b, res y = some b →
        (∀ T, b = some T →
          R.DirectCloseRelaxed Ds O T.coins.lists T.close.claim ∧ SpotChecked T) ∧
        ∀ T, b = some T → WordAnchored tr T) ∧ Fails tr y :=
  run.prob_le_add _ (fun tr b => ∀ T, b = some T → WordAnchored tr T) S.withLog.game_avoids
    (S.withLog.game_densityLe (S.withLog_fits fits) hval hlt) fits.nonneg
    (fun _ _ _ _ legal walked => S.walk_anchored legal walked) Fails

end DirectCloseCoin

end ProtogaLattice.Exec.IVC.LaneTwoSlotIVC.VariantR
