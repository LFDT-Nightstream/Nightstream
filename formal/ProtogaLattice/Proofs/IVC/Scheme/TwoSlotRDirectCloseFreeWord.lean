import ProtogaLattice.Proofs.IVC.Scheme.TwoSlotRDirectCloseFreeLift

/-!
# The declared word of the game on any first table

Decision record: `paper/decisions/DR-051-final-proof-size-reduction.md`, section 23.

In `Solved.freeGame` the first message declares a word for each kind. No check of the game
reads it and it is in no committed table. It is in the event through `SpotChecked` alone.

`SpotChecked` with a word that nothing binds says nothing: a transcript that declares, for
each accumulator, the codeword of that accumulator's own message is `SpotChecked` at every
drawn element (`spotChecked_encodedWord`). So the bound of `Solved.free_sound` is, for a
prover that declares those words, a bound for the relaxed predicate alone.

The statements past the game do not use `SpotChecked` with such a word. Each uses it through
`spotAnchored_of_wordAnchored`, with `WordAnchored`: the declared word is the word read from
a prefix of the run's queries under the accumulator's root, and the root is the one of the
decoded first message, which is read from the first table. Here that is stated for the game
on any first table: for a run with `FreeLogLegal` positions, and for the lift of every prover
of the game without the list.

* `encodedWord`, `spotChecked_encodedWord`: **`SpotChecked` holds of every transcript that
  declares the codewords of its own messages.**
* `Solved.free_walk_opening`: a transcript of a counted path after a first message has the
  opening decoded from that message and declares the word read from its list.
* `Solved.free_walk_spotAnchored`: **a legal position's counted path ends in a transcript
  whose spot openings are anchored** under the roots of the decoded first message.
* `Solved.free_restores_spotAnchored_on`: **the composition on one permutation with the
  anchored spot openings in its conclusion.**
* `Solved.free_lifted_spotAnchored_at`: **the same for the lift of every prover of the game
  without the list.**
-/

namespace ProtogaLattice.Exec.IVC.LaneTwoSlotIVC.VariantR

open Finset Equiv ProtogaLattice.Math ProtogaLattice.Protocols ProtogaLattice.Protocols.IVC
  ProtogaLattice.Protocols.TwoSlot ProtogaLattice.Protocols.HashAccumulation
  ProtogaLattice.Protocols.HashAccumulation.CompiledStep
  ProtogaLattice.RoK ProtogaLattice.RoK.Code ProtogaLattice.RoK.HashTree
  ProtogaLattice.Compression ProtogaLattice.Compression.Lib ProtogaLattice.Compression.Game
  ProtogaLattice.Compression.Game.Interaction ProtogaLattice.Exec.IVC.DirectFresh

open ProtogaLattice.RoK.PermQuery

variable {q r N M κ ℓ₀ ℓ₁ ℓz s ℓ₂ t : ℕ} [NeZero q] [Fact q.Prime]
  {X : LaneTwoSlotIVC q r N M κ ℓ₀ ℓ₁ ℓz s ℓ₂ t} {K : Type} [Field K] [Algebra (ZMod q) K]
  {rt cp ν lam l₂ sp tq ρ : ℕ} {R : X.VariantR K cp ν lam l₂ sp tq ρ}
  {Ds : CircuitKind → SpotDecider (ZMod q) cp} {E : Type} [DecidableEq K]

/-- **The codeword of each accumulator's own message**, and the zero word for a kind with no
accumulator. -/
def encodedWord (o : R.CloseOpening) (kind : CircuitKind) : (Fin ν → Bool) → K :=
  match o.first kind with
  | none => 0
  | some f => (R.steps kind).step.code.encode f.2.1

omit [NeZero q] in
/-- **`SpotChecked` holds of every transcript that declares the codewords of its own
messages**, whatever its two tables and its drawn elements. The declared word is then at
distance zero from each message's codeword, and `SpotChecked` asks nothing within the
radius. -/
theorem spotChecked_encodedWord (close : R.CloseTranscript Ds E) (coins : SpotCoins Ds) :
    SpotChecked (⟨close, coins, encodedWord close.opening⟩ : R.CoinTranscript Ds E) := by
  intro kind a w c first far
  change (R.steps kind).step.radius <
    hammingDist (encodedWord close.opening kind) ((R.steps kind).step.code.encode w) at far
  have same : encodedWord close.opening kind = (R.steps kind).step.code.encode w := by
    have opened : close.opening.first kind = some (a, w, c) := first
    simp only [encodedWord, opened]
  rw [same, hammingDist_self] at far
  exact absurd far (Nat.not_lt_zero _)

variable [Field E] [Algebra E K] [Fintype E] [DecidableEq E] [Fact (NonSquare q r)] [NeZero N]
  {Y : Type}

namespace DirectCloseCoin

variable {Shown : Type} {O : Block (ZMod q) rt cp → Block (ZMod q) rt cp}
  {Paths : (∀ kind, Fin (Ds kind).queries → Fin ν → Bool) → R.CloseTranscript Ds E → Prop}

namespace Solved

variable {S : R.DirectCloseCoin Ds Shown O E Paths} (D : S.Solved) (Φ : D.groups.Free)

variable {D Φ} in
/-- **A transcript of a counted path after a first message has that message's decoded opening
and declares the word read from its list.** No condition on the position. -/
theorem free_walk_opening {draws : Log (Option (R.CoinTranscript Ds E))}
    {p : Pos (D.withLog.freeGame Φ.withLog)} {b : Option (R.CoinTranscript Ds E)}
    (walked : walk draws (D.withLog.freeGame Φ.withLog) p = some b) :
    ∀ T, b = some T → ∀ f log, D.freeFirstOf Φ p = some (f, log) →
      T.close.opening = S.opening (Φ.decode f) ∧
        T.word = wordUnder (S.opening (Φ.decode f)) log := by
  intro T hT f log first
  match p with
  | none => simp [freeGame, gameWith, walk] at walked
  | some ⟨none, p'⟩ =>
      have : walk draws (Game.pure none) p' = some b := walked
      simp only [walk, Option.some.injEq] at this
      subst this
      cases hT
  | some ⟨some fl, p'⟩ =>
      obtain rfl : fl = (f, log) := Option.some.inj first
      exact walk_ends (P := fun res => ∀ T, res = some T →
            T.close.opening = S.opening (Φ.decode f) ∧
              T.word = wordUnder (S.opening (Φ.decode f)) log)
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
            exact ⟨rfl, rfl⟩) walked T hT

variable {D Φ} in
/-- **A legal position's counted path ends in a transcript whose spot openings are
anchored.** If the transcript is spot-checked against its declared word, each spot opening of
its clear claim is spot-checked, at the drawn positions, against the word under a root fixed
on a prefix of the queries asked (`CompiledStep.SpotAnchored`); and for a position with a
first message, the transcript's opening is the one decoded from that message, so each root is
the one read from the first table. -/
theorem free_walk_spotAnchored {pre : QueryLog q rt cp}
    {draws : Log (Option (R.CoinTranscript Ds E))}
    {p : Pos (D.withLog.freeGame Φ.withLog)} {b : Option (R.CoinTranscript Ds E)}
    (legal : D.FreeLogLegal Φ pre p)
    (walked : walk draws (D.withLog.freeGame Φ.withLog) p = some b)
    {T : R.CoinTranscript Ds E} (ended : b = some T) (checked : SpotChecked T) :
    (∀ pr, T.close.claim.proof = some pr → ∀ kind a W, pr.close.acc kind = some (a, W) →
        (R.steps kind).SpotAnchored (Ds kind) pre a W.msg (T.coins.lists kind)) ∧
      ∀ f log, D.freeFirstOf Φ p = some (f, log) →
        T.close.opening = S.opening (Φ.decode f) :=
  ⟨fun _ proof kind a W acc => spotAnchored_of_wordAnchored checked
      (free_walk_anchored legal walked T ended) proof kind a W acc,
    fun f log first => (free_walk_opening walked T ended f log first).1⟩

/-- **The composition on one permutation with the anchored spot openings in its
conclusion.** As `Solved.free_restores_le_add_on`: any event `Fails` of a run with
`FreeLogLegal` positions has probability at most `queries · ε` plus the probability of
`Fails` together with: an accepted transcript has the relaxed predicate on `σ` at its drawn
elements, and each spot opening of its clear claim is anchored on the run's queries. The
conclusion holds no `SpotChecked` of a word that the queries do not fix. -/
theorem free_restores_spotAnchored_on {σ : Block (ZMod q) rt cp → Block (ZMod q) rt cp}
    (opens : ∀ pl T, Paths pl T → PathsOpenAt σ pl T) {ε : ℝ} (fits : D.split.base.Fits ε)
    (hval : ∀ kind, Function.Injective (R.steps kind).val)
    (hlt : ∀ kind x, (R.steps kind).val x < Fintype.card (ZMod q))
    {O' : PermQuery (Block (ZMod q) rt cp) → Block (ZMod q) rt cp}
    (res : Y → Option (Option (R.CoinTranscript Ds E)))
    {I : Interaction (PermQuery (Block (ZMod q) rt cp)) (Block (ZMod q) rt cp) Y} {queries : ℕ}
    (run : Restores O' res (D.withLog.freeGame Φ.withLog) (D.FreeLogLegal Φ) [] queries [] I)
    (Fails : QueryLog q rt cp → Y → Prop) :
    prob O' I Fails ≤ queries * ε + prob O' I fun tr y =>
      (∀ T, res y = some (some T) →
        R.DirectCloseRelaxed Ds σ T.coins.lists T.close.claim ∧
          ∀ pr, T.close.claim.proof = some pr → ∀ kind a W, pr.close.acc kind = some (a, W) →
            (R.steps kind).SpotAnchored (Ds kind) tr a W.msg (T.coins.lists kind)) ∧
        Fails tr y :=
  (D.free_restores_le_add_on Φ opens fits hval hlt res run Fails).trans
    (add_le_add_right (Interaction.prob_mono _ _ fun _ _ both =>
      ⟨fun T hres => ⟨((both.1 _ hres).1 T rfl).1, fun _ proof kind a W acc =>
        spotAnchored_of_wordAnchored ((both.1 _ hres).1 T rfl).2 ((both.1 _ hres).2 T rfl)
          proof kind a W acc⟩, both.2⟩) _)

/-- **The same for the lift of every prover of the game without the list.** Take any
state-restoration prover of `D.freeGame Φ` with `n` restorations, with any declared words.
Any event `Fails` of its lift has probability at most `n · ε` plus the probability of `Fails`
together with the relaxed predicate and the anchored spot openings of an accepted
transcript. The lift is accepted with the same two tables and drawn elements at least as often
as the prover (`Solved.freeLift_le`), and its declared word is the one read from the
queries. -/
theorem free_lifted_spotAnchored_at {α : Type}
    {σ : Block (ZMod q) rt cp → Block (ZMod q) rt cp}
    (opens : ∀ pl T, Paths pl T → PathsOpenAt σ pl T) {ε : ℝ} (fits : D.split.base.Fits ε)
    (hval : ∀ kind, Function.Injective (R.steps kind).val)
    (hlt : ∀ kind x, (R.steps kind).val x < Fintype.card (ZMod q))
    (har : ∀ kind, (R.steps kind).acc.digest ≤ rt)
    (hary : ∀ kind, 0 < (R.steps kind).acc.arity)
    (O' : PermQuery (Block (ZMod q) rt cp) → Block (ZMod q) rt cp)
    {prover : Restorer (PermQuery (Block (ZMod q) rt cp)) (Block (ZMod q) rt cp)
      (D.freeGame Φ) α}
    {n : ℕ} (rounds : prover.Rounds n)
    (Fails : QueryLog q rt cp → α × Option (Option (R.CoinTranscript Ds E)) → Prop) :
    prob O' ((D.freeLift Φ prover).erase []) Fails ≤
      n * ε + prob O' ((D.freeLift Φ prover).erase []) fun tr y =>
        (∀ T, y.2 = some (some T) →
          R.DirectCloseRelaxed Ds σ T.coins.lists T.close.claim ∧
            ∀ pr, T.close.claim.proof = some pr → ∀ kind a W, pr.close.acc kind = some (a, W) →
              (R.steps kind).SpotAnchored (Ds kind) tr a W.msg (T.coins.lists kind)) ∧
          Fails tr y :=
  D.free_restores_spotAnchored_on Φ opens fits hval hlt Prod.snd
    (D.freeLift_restores Φ har hary O' rounds) Fails

end Solved

end DirectCloseCoin

end ProtogaLattice.Exec.IVC.LaneTwoSlotIVC.VariantR
