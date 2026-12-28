import ProtogaLattice.Proofs.IVC.Scheme.TwoSlotRDirectCloseSolvedLift

/-!
# The composed bound of the game of a register with a reduced message, for every prover

Decision record: `paper/decisions/DR-051-final-proof-size-reduction.md`, section 19.

`Proofs.IVC.Scheme.TwoSlotRDirectCloseCoinEvery` states the composed bound of the first
register's game for every state-restoration prover of the game without the list. Here the
same statements are for the game of a register `Solved`: the sum-check in two phases of
degree 4, the message that leaves out the values its last check is affine in, and the main
sum-check on two committed tables. The lift is `Solved.lift`, and the events are those of the
first register's theorems: `CoinCertified`, `CoinExtractionFails`, `AnchoredExtractionFails`,
`CoinExtracted`, `CoinCollisionExtracted` and `NoValidRun`.

Where the first register's theorems take a setup whose register binds on `σ`
(`DirectCloseCoin.BindsOn`), these take `opens`: what the register binds of the paths gives
the opened paths on `σ`. At a register whose rows hash each path on `σ` it is the identity.

* `Solved.every_prover_at`, `Solved.every_run_at`: **every prover on one permutation**, for a
  prover with positions and for any run of `restore` on the permutation.
* `Solved.every_prover_at_output`, `Solved.every_prover_at_no_run`,
  `Solved.every_prover_at_invalid`: **the prover's own event at a statement with no valid run
  of the application.**
* `Solved.lift_preserves_atMost`, `Solved.every_prover_atMost`,
  `Solved.every_prover_no_run_atMost`: for a prover with at most `n` restorations.
* `Solved.composed_extraction_every`, `Solved.composed_certified_every`,
  `Solved.coin_composed_knowledge_every`, `Solved.coin_certified_knowledge_every`,
  `Solved.coin_composed_knowledge_atMost`, `Solved.coin_certified_knowledge_atMost`: **the
  composed bounds over a uniform permutation, for every prover.**
* `Solved.LiftedOpeningKnowledge`, `Solved.coin_composed_knowledge_real_every`: the same under
  opening knowledge.

Scope, as for the first register. On one permutation nothing bounds the probability of
`AnchoredExtractionFails` or of `CoinCollisionExtracted` for the lift. Over a uniform
permutation the theorems take `opens` at every permutation: the register is idealised, and
for a register whose rows hash each path on one function the hypothesis forces what
`DirectCloseCoin.degenerate_of_binds_every` states. The form with no such hypothesis is the
ideal lane's (`Proofs.IVC.Scheme.TwoSlotRDirectCloseSolvedIdeal`).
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
  {Ds : CircuitKind → SpotDecider (ZMod q) cp} {E : Type}
  [Field E] [Algebra E K] [Fintype E] [DecidableEq E] [Fact (NonSquare q r)] [NeZero N]
  [DecidableEq K] {Y : Type}

namespace DirectCloseCoin

variable {Shown : Type} {O : Block (ZMod q) rt cp → Block (ZMod q) rt cp}
  {Paths : (∀ kind, Fin (Ds kind).queries → Fin ν → Bool) → R.CloseTranscript Ds E → Prop}

namespace Solved

variable {S : R.DirectCloseCoin Ds Shown O E Paths} (D : S.Solved)

/-- **Every prover on one permutation.** Let `D` be a register whose paths open on the
permutation `σ` and whose draws fit `ε`, and take any state-restoration prover of `D.game`
with `n` restorations. The
probability that the game accepts it with valid certificates (`CoinCertified`) is at most
`n · ε`, plus the probability of `AnchoredExtractionFails` for its lift, plus the probability
that the extractor succeeds on the lift's queries (`CoinExtracted`).

The extractor reads the queries of the lift: the prover's with at most `2 · (n + 1)` root
queries inserted. Nothing bounds the middle term here. -/
theorem every_prover_at {α : Type} {lay : ∀ kind, R.Layout kind}
    {C₀ : Code.LinearCode (ZMod q) (2 ^ ℓz) (2 ^ ν)}
    {ec : ((Fin ν → Bool) → Option K) → Option ((Fin ν → Bool) → K)}
    (bound : CircuitKind → ℕ) {ε : ℝ} {σ : Perm (Block (ZMod q) rt cp)}
    (opens : ∀ pl T, Paths pl T → PathsOpenAt σ pl T) (fits : D.split.base.Fits ε)
    (hval : ∀ kind, Function.Injective (R.steps kind).val)
    (hlt : ∀ kind x, (R.steps kind).val x < Fintype.card (ZMod q))
    (har : ∀ kind, (R.steps kind).acc.digest ≤ rt)
    (hary : ∀ kind, 0 < (R.steps kind).acc.arity)
    (claimOf : α → R.DirectCloseIdealClaim Ds)
    {prover : Restorer (PermQuery (Block (ZMod q) rt cp)) (Block (ZMod q) rt cp) D.game α}
    {n : ℕ} (rounds : prover.Rounds n) :
    prob (answer σ) (prover.erase [])
        (fun _ y => R.CoinCertified Ds bound Prod.snd (claimOf ∘ Prod.fst) σ y) ≤
      n * ε +
        prob (answer σ) ((D.lift prover).erase [])
          (R.AnchoredExtractionFails lay C₀ ec bound Prod.snd (claimOf ∘ Prod.fst) σ) +
        prob (answer σ) ((D.lift prover).erase [])
          (R.CoinExtracted Ds lay C₀ ec bound Prod.snd (claimOf ∘ Prod.fst) σ) :=
  (D.lift_certified (answer σ) bound claimOf σ prover).trans
    ((Interaction.prob_mono _ _ fun _ _ certified => coinCertified_iff.mp certified).trans
      ((Interaction.prob_or_le _ _ _ _).trans (add_le_add_left
        (D.lifted_extraction_at bound opens fits hval hlt har hary claimOf rounds) _)))

/-- **Every prover on one permutation, on the outputs with a property.** As
`every_prover_at`, for any property `P` of the prover's output: the probability that the game
accepts the prover with valid certificates and the output has `P` is at most `n · ε`, plus the
probability of `AnchoredExtractionFails` for its lift, plus the probability that the extractor
succeeds on the lift's queries and the output has `P`. -/
theorem every_prover_at_output {α : Type} {lay : ∀ kind, R.Layout kind}
    {C₀ : Code.LinearCode (ZMod q) (2 ^ ℓz) (2 ^ ν)}
    {ec : ((Fin ν → Bool) → Option K) → Option ((Fin ν → Bool) → K)}
    (bound : CircuitKind → ℕ) {ε : ℝ} {σ : Perm (Block (ZMod q) rt cp)}
    (opens : ∀ pl T, Paths pl T → PathsOpenAt σ pl T) (fits : D.split.base.Fits ε)
    (hval : ∀ kind, Function.Injective (R.steps kind).val)
    (hlt : ∀ kind x, (R.steps kind).val x < Fintype.card (ZMod q))
    (har : ∀ kind, (R.steps kind).acc.digest ≤ rt)
    (hary : ∀ kind, 0 < (R.steps kind).acc.arity)
    (claimOf : α → R.DirectCloseIdealClaim Ds) (P : α → Prop)
    {prover : Restorer (PermQuery (Block (ZMod q) rt cp)) (Block (ZMod q) rt cp) D.game α}
    {n : ℕ} (rounds : prover.Rounds n) :
    prob (answer σ) (prover.erase [])
        (fun _ y => R.CoinCertified Ds bound Prod.snd (claimOf ∘ Prod.fst) σ y ∧ P y.1) ≤
      n * ε +
        prob (answer σ) ((D.lift prover).erase [])
          (R.AnchoredExtractionFails lay C₀ ec bound Prod.snd (claimOf ∘ Prod.fst) σ) +
        prob (answer σ) ((D.lift prover).erase [])
          (fun tr y => R.CoinExtracted Ds lay C₀ ec bound Prod.snd (claimOf ∘ Prod.fst) σ tr y ∧
            P y.1) := by
  have lifted := D.lift_le (answer σ) (fun a close _ => ((claimOf a).1 = close.claim ∧
    ∀ p, close.claim.proof = some p →
      (∀ kind, ((claimOf a).2 kind).length ≤ bound kind) ∧
      (∀ kind, ∀ C ∈ (claimOf a).2 kind, R.Verified σ kind C) ∧
      ∀ kind, chainDigest (R.expHash kind) (((claimOf a).2 kind).map R.stmt) =
        p.running.2.exp.get kind) ∧ P a) prover
  refine le_trans (Interaction.prob_mono _ _ ?_) (lifted.trans ?_)
  · rintro _ y ⟨⟨T, result, claim, certs⟩, holds⟩
    exact ⟨T, result, ⟨claim, certs⟩, holds⟩
  · refine ((Interaction.prob_mono _ _ ?_).trans (Interaction.prob_or_le _ _ _ _)).trans
      (add_le_add_left
        (D.lifted_extraction_at bound opens fits hval hlt har hary claimOf rounds) _)
    rintro tr y ⟨T, result, ⟨claim, certs⟩, holds⟩
    have certified : R.CoinCertified Ds bound Prod.snd (claimOf ∘ Prod.fst) σ y :=
      ⟨T, result, claim, certs⟩
    rcases (coinCertified_iff (lay := lay) (C₀ := C₀) (ec := ec) (tr := tr)).mp
      certified with fails | extracted
    · exact Or.inl fails
    · exact Or.inr ⟨extracted, holds⟩

/-- **Every prover on one permutation, at a statement with no valid run.** Let `D` be a
register whose paths open on the permutation `σ` and whose draws fit `ε`, and take any
state-restoration prover of `D.game` with `n` restorations. The probability that the game
accepts it with valid certificates for a claim that has no valid run of the application
(`NoValidRun`) is at most `n · ε`, plus the probability of `AnchoredExtractionFails` for its
lift, plus the probability that the extractor returns a collision of a fixed sponge on the
lift's queries (`CoinCollisionExtracted`).

The event on the left is the prover's own and reads no query. Nothing here bounds the two
terms of the lift. -/
theorem every_prover_at_no_run {α : Type} {lay : ∀ kind, R.Layout kind}
    {C₀ : Code.LinearCode (ZMod q) (2 ^ ℓz) (2 ^ ν)}
    {ec : ((Fin ν → Bool) → Option K) → Option ((Fin ν → Bool) → K)}
    (bound : CircuitKind → ℕ) {ε : ℝ} {σ : Perm (Block (ZMod q) rt cp)}
    (opens : ∀ pl T, Paths pl T → PathsOpenAt σ pl T) (fits : D.split.base.Fits ε)
    (hval : ∀ kind, Function.Injective (R.steps kind).val)
    (hlt : ∀ kind x, (R.steps kind).val x < Fintype.card (ZMod q))
    (har : ∀ kind, (R.steps kind).acc.digest ≤ rt)
    (hary : ∀ kind, 0 < (R.steps kind).acc.arity)
    (claimOf : α → R.DirectCloseIdealClaim Ds)
    {prover : Restorer (PermQuery (Block (ZMod q) rt cp)) (Block (ZMod q) rt cp) D.game α}
    {n : ℕ} (rounds : prover.Rounds n) :
    prob (answer σ) (prover.erase [])
        (fun _ y => R.CoinCertified Ds bound Prod.snd (claimOf ∘ Prod.fst) σ y ∧
          R.NoValidRun (claimOf y.1).1.statement) ≤
      n * ε +
        prob (answer σ) ((D.lift prover).erase [])
          (R.AnchoredExtractionFails lay C₀ ec bound Prod.snd (claimOf ∘ Prod.fst) σ) +
        prob (answer σ) ((D.lift prover).erase [])
          (R.CoinCollisionExtracted Ds lay C₀ ec bound Prod.snd (claimOf ∘ Prod.fst) σ) :=
  (D.every_prover_at_output bound opens fits hval hlt har hary claimOf
    (fun a => R.NoValidRun (claimOf a).1.statement) rounds).trans
    (add_le_add_right (Interaction.prob_mono _ _ fun _ _ both => both.1.collision both.2) _)

/-- **Every prover on one permutation, at a statement for which no extraction is valid.** The
probability that the game accepts the prover with valid certificates for a claim for which
nothing is `IdealValid` is at most `n · ε` plus the probability of `AnchoredExtractionFails`
for its lift.

The condition on the claim asks for no valid run and for no collision of a fixed sponge at
all. A sponge with more inputs than outputs has a collision, so at such a sponge no claim has
the condition: `every_prover_at_no_run` is the statement about a claim with no valid run. -/
theorem every_prover_at_invalid {α : Type} {lay : ∀ kind, R.Layout kind}
    {C₀ : Code.LinearCode (ZMod q) (2 ^ ℓz) (2 ^ ν)}
    {ec : ((Fin ν → Bool) → Option K) → Option ((Fin ν → Bool) → K)}
    (bound : CircuitKind → ℕ) {ε : ℝ} {σ : Perm (Block (ZMod q) rt cp)}
    (opens : ∀ pl T, Paths pl T → PathsOpenAt σ pl T) (fits : D.split.base.Fits ε)
    (hval : ∀ kind, Function.Injective (R.steps kind).val)
    (hlt : ∀ kind x, (R.steps kind).val x < Fintype.card (ZMod q))
    (har : ∀ kind, (R.steps kind).acc.digest ≤ rt)
    (hary : ∀ kind, 0 < (R.steps kind).acc.arity)
    (claimOf : α → R.DirectCloseIdealClaim Ds)
    {prover : Restorer (PermQuery (Block (ZMod q) rt cp)) (Block (ZMod q) rt cp) D.game α}
    {n : ℕ} (rounds : prover.Rounds n) :
    prob (answer σ) (prover.erase [])
        (fun _ y => R.CoinCertified Ds bound Prod.snd (claimOf ∘ Prod.fst) σ y ∧
          ∀ e, ¬ R.IdealValid (claimOf y.1).1.statement e) ≤
      n * ε +
        prob (answer σ) ((D.lift prover).erase [])
          (R.AnchoredExtractionFails lay C₀ ec bound Prod.snd (claimOf ∘ Prod.fst) σ) := by
  have bounded := D.every_prover_at_output (lay := lay) (C₀ := C₀) (ec := ec) bound opens fits
    hval hlt har hary claimOf (fun a => ∀ e, ¬ R.IdealValid (claimOf a).1.statement e) rounds
  have never : prob (answer σ) ((D.lift prover).erase [])
      (fun tr y => R.CoinExtracted Ds lay C₀ ec bound Prod.snd (claimOf ∘ Prod.fst) σ tr y ∧
        ∀ e, ¬ R.IdealValid (claimOf y.1).1.statement e) ≤ 0 :=
    le_of_eq (Interaction.prob_eq_zero _ _ fun _ _ both => by
      obtain ⟨⟨T, -, -, -, valid⟩, invalid⟩ := both
      exact invalid _ valid)
  linarith

/-- **Every prover with at most `n` restorations lifts to a run with legal positions.**
`lift_preserves` for the prover padded to `n` restorations (`Restorer.padTo`), which is the
same experiment as the prover. -/
theorem lift_preserves_atMost {α : Type}     (har : ∀ kind, (R.steps kind).acc.digest ≤ rt)
    (hary : ∀ kind, 0 < (R.steps kind).acc.arity)
    {prover : Restorer (PermQuery (Block (ZMod q) rt cp)) (Block (ZMod q) rt cp) D.game α}
    {m n : ℕ} (asks : prover.Asks m) (atMost : prover.AtMost n) :
    (D.lift (prover.padTo n)).Rounds n ∧ (D.lift (prover.padTo n)).Asks (m + 2 * (n + 1)) ∧
      ((D.lift (prover.padTo n)).erase []).QueryBound (m + 2 * (n + 1)) ∧
      ∀ O' : PermQuery (Block (ZMod q) rt cp) → Block (ZMod q) rt cp,
        Restores O' Prod.snd D.withLog.game D.LogLegal [] n []
            ((D.lift (prover.padTo n)).erase []) ∧
        ∀ W : α → R.CloseTranscript Ds E → SpotCoins Ds → Prop,
          prob O' (prover.erase [])
              (fun _ y => ∃ T, y.2 = some (some T) ∧ W y.1 T.close T.coins) ≤
            prob O' ((D.lift (prover.padTo n)).erase [])
              fun _ y => ∃ T, y.2 = some (some T) ∧ W y.1 T.close T.coins := by
  have lifted := D.lift_preserves har hary (Restorer.asks_padTo asks n)
    (Restorer.rounds_padTo atMost)
  rwa [Restorer.erase_padTo] at lifted

/-- **Every prover with at most `n` restorations, on one permutation.** `every_prover_at` for
the prover padded to `n` restorations. -/
theorem every_prover_atMost {α : Type} {lay : ∀ kind, R.Layout kind}
    {C₀ : Code.LinearCode (ZMod q) (2 ^ ℓz) (2 ^ ν)}
    {ec : ((Fin ν → Bool) → Option K) → Option ((Fin ν → Bool) → K)}
    (bound : CircuitKind → ℕ) {ε : ℝ} {σ : Perm (Block (ZMod q) rt cp)}
    (opens : ∀ pl T, Paths pl T → PathsOpenAt σ pl T) (fits : D.split.base.Fits ε)
    (hval : ∀ kind, Function.Injective (R.steps kind).val)
    (hlt : ∀ kind x, (R.steps kind).val x < Fintype.card (ZMod q))
    (har : ∀ kind, (R.steps kind).acc.digest ≤ rt)
    (hary : ∀ kind, 0 < (R.steps kind).acc.arity)
    (claimOf : α → R.DirectCloseIdealClaim Ds)
    {prover : Restorer (PermQuery (Block (ZMod q) rt cp)) (Block (ZMod q) rt cp) D.game α}
    {n : ℕ} (atMost : prover.AtMost n) :
    prob (answer σ) (prover.erase [])
        (fun _ y => R.CoinCertified Ds bound Prod.snd (claimOf ∘ Prod.fst) σ y) ≤
      n * ε +
        prob (answer σ) ((D.lift (prover.padTo n)).erase [])
          (R.AnchoredExtractionFails lay C₀ ec bound Prod.snd (claimOf ∘ Prod.fst) σ) +
        prob (answer σ) ((D.lift (prover.padTo n)).erase [])
          (R.CoinExtracted Ds lay C₀ ec bound Prod.snd (claimOf ∘ Prod.fst) σ) := by
  have bounded := D.every_prover_at (lay := lay) (C₀ := C₀) (ec := ec) bound opens
    fits hval hlt har hary claimOf (Restorer.rounds_padTo atMost)
  rwa [Restorer.erase_padTo] at bounded

/-- **Every prover with at most `n` restorations, at a statement with no valid run.**
`every_prover_at_no_run` for the prover padded to `n` restorations. -/
theorem every_prover_no_run_atMost {α : Type} {lay : ∀ kind, R.Layout kind}
    {C₀ : Code.LinearCode (ZMod q) (2 ^ ℓz) (2 ^ ν)}
    {ec : ((Fin ν → Bool) → Option K) → Option ((Fin ν → Bool) → K)}
    (bound : CircuitKind → ℕ) {ε : ℝ} {σ : Perm (Block (ZMod q) rt cp)}
    (opens : ∀ pl T, Paths pl T → PathsOpenAt σ pl T) (fits : D.split.base.Fits ε)
    (hval : ∀ kind, Function.Injective (R.steps kind).val)
    (hlt : ∀ kind x, (R.steps kind).val x < Fintype.card (ZMod q))
    (har : ∀ kind, (R.steps kind).acc.digest ≤ rt)
    (hary : ∀ kind, 0 < (R.steps kind).acc.arity)
    (claimOf : α → R.DirectCloseIdealClaim Ds)
    {prover : Restorer (PermQuery (Block (ZMod q) rt cp)) (Block (ZMod q) rt cp) D.game α}
    {n : ℕ} (atMost : prover.AtMost n) :
    prob (answer σ) (prover.erase [])
        (fun _ y => R.CoinCertified Ds bound Prod.snd (claimOf ∘ Prod.fst) σ y ∧
          R.NoValidRun (claimOf y.1).1.statement) ≤
      n * ε +
        prob (answer σ) ((D.lift (prover.padTo n)).erase [])
          (R.AnchoredExtractionFails lay C₀ ec bound Prod.snd (claimOf ∘ Prod.fst) σ) +
        prob (answer σ) ((D.lift (prover.padTo n)).erase [])
          (R.CoinCollisionExtracted Ds lay C₀ ec bound Prod.snd (claimOf ∘ Prod.fst) σ) := by
  have bounded := D.every_prover_at_no_run (lay := lay) (C₀ := C₀) (ec := ec)
    bound opens fits hval hlt har hary claimOf (Restorer.rounds_padTo atMost)
  rwa [Restorer.erase_padTo] at bounded

/-- **Every run of the state-restoration experiment on one permutation.** Let `D` be a
register whose paths open on the permutation `σ` and whose draws fit `ε`, and let the
experiment `I`, of at most `m` queries, be on `σ` a run of the state-restoration experiment
of `D.game` with `n` restorations (`Interaction.Plays`): the game without the list, and any
prover.

Then some experiment `I'` of at most `m + 2 · (n + 1)` queries is on `σ` a run with `LogLegal`
positions of the game with the list, and the probability that the game accepts `I` with valid
certificates is at most `n · ε`, plus the probability of `AnchoredExtractionFails` for `I'`,
plus the probability that the extractor succeeds on the queries of `I'`. `I'` is the lift of
the prover read off the run of `I` on `σ`. -/
theorem every_run_at {lay : ∀ kind, R.Layout kind}
    {C₀ : Code.LinearCode (ZMod q) (2 ^ ℓz) (2 ^ ν)}
    {ec : ((Fin ν → Bool) → Option K) → Option ((Fin ν → Bool) → K)}
    (bound : CircuitKind → ℕ) {ε : ℝ} {σ : Perm (Block (ZMod q) rt cp)}
    (opens : ∀ pl T, Paths pl T → PathsOpenAt σ pl T) (fits : D.split.base.Fits ε)
    (hval : ∀ kind, Function.Injective (R.steps kind).val)
    (hlt : ∀ kind x, (R.steps kind).val x < Fintype.card (ZMod q))
    (har : ∀ kind, (R.steps kind).acc.digest ≤ rt)
    (hary : ∀ kind, 0 < (R.steps kind).acc.arity)
    (res : Y → Option (Option (R.CoinTranscript Ds E)))
    (claimOf : Y → R.DirectCloseIdealClaim Ds)
    {I : Interaction (PermQuery (Block (ZMod q) rt cp)) (Block (ZMod q) rt cp) Y} {m n : ℕ}
    (hI : I.QueryBound m) (plays : Plays (answer σ) res I (restore D.game n [])) :
    ∃ I' : Interaction (PermQuery (Block (ZMod q) rt cp)) (Block (ZMod q) rt cp)
        (Y × Option (Option (R.CoinTranscript Ds E))),
      I'.QueryBound (m + 2 * (n + 1)) ∧
      Restores (answer σ) Prod.snd D.withLog.game D.LogLegal [] n [] I' ∧
      prob (answer σ) I (fun _ y => R.CoinCertified Ds bound res claimOf σ y) ≤
        n * ε +
          prob (answer σ) I'
            (R.AnchoredExtractionFails lay C₀ ec bound Prod.snd (claimOf ∘ Prod.fst) σ) +
          prob (answer σ) I'
            (R.CoinExtracted Ds lay C₀ ec bound Prod.snd (claimOf ∘ Prod.fst) σ) := by
  obtain ⟨prover, rounds, asks, same⟩ := plays.exists_restorer n [] (.restore n [])
  refine ⟨(D.lift prover).erase [], Restorer.asks_erase (D.lift_asks (asks m hI) rounds) [],
    D.lift_restores har hary (answer σ) rounds, ?_⟩
  have read := same fun _ a result => ∃ T, result = some (some T) ∧
    (claimOf a).1 = T.close.claim ∧ ∀ p, T.close.claim.proof = some p →
      (∀ kind, ((claimOf a).2 kind).length ≤ bound kind) ∧
      (∀ kind, ∀ C ∈ (claimOf a).2 kind, R.Verified σ kind C) ∧
      ∀ kind, chainDigest (R.expHash kind) (((claimOf a).2 kind).map R.stmt) =
        p.running.2.exp.get kind
  exact (le_of_eq read).trans
    (D.every_prover_at bound opens fits hval hlt har hary claimOf rounds)

open Classical in
/-- **The composed bound over a uniform permutation, for the lift of any prover.** Let `D` be
a register whose paths open on every permutation and whose draws fit `ε`, and take
any state-restoration prover of `D.game` with at most `m` queries and `n` restorations: no
list, and no condition on its positions. Its lift has `CoinExtractionFails`, over the
permutation and the coins, with probability at most `n · ε + δ`, where `δ` is the bound of the
ideal direct close at given positions at `m + 2 · (n + 1)` queries.

The event is the lift's: the extractor reads the prover's queries with the root queries
inserted. `composed_certified_every` is what this says of the prover. -/
theorem composed_extraction_every {α : Type} {lay : ∀ kind, R.Layout kind}
    {C₀ : Code.LinearCode (ZMod q) (2 ^ ℓz) (2 ^ ν)}
    {ec : ((Fin ν → Bool) → Option K) → Option ((Fin ν → Bool) → K)}
    (bound : CircuitKind → ℕ) {m n : ℕ} {ε δ : ℝ}
    (ideal : ∀ A : OracleComp (PermQuery (Block (ZMod q) rt cp)) (Block (ZMod q) rt cp)
        (R.DirectCloseCoinIdealClaim Ds), A.QueryBound (m + 2 * (n + 1)) →
      (#{σ : Perm (Block (ZMod q) rt cp) |
        R.DirectCloseCoinIdealAccepts Ds σ bound (A.run (answer σ)) ∧
        (∀ p, (A.run (answer σ)).1.1.proof = some p →
          ∀ kind a W, p.close.acc kind = some (a, W) →
            (R.steps kind).SpotAnchored (Ds kind) (A.trace (answer σ)) a W.msg
              ((A.run (answer σ)).2 kind)) ∧
        ¬ R.IdealValid (A.run (answer σ)).1.1.statement (R.directExtractionOf Ds lay C₀ ec
          ((logGame A (coinCheckM bound)).trace (answer σ)) (A.run (answer σ)).1)} : ℝ) ≤
        δ * (Fintype.card (Block (ZMod q) rt cp)).factorial)
    (opens : ∀ (σ : Perm (Block (ZMod q) rt cp)) pl T, Paths pl T → PathsOpenAt σ pl T)
    (fits : D.split.base.Fits ε)
    (hval : ∀ kind, Function.Injective (R.steps kind).val)
    (hlt : ∀ kind x, (R.steps kind).val x < Fintype.card (ZMod q))
    (har : ∀ kind, (R.steps kind).acc.digest ≤ rt)
    (hary : ∀ kind, 0 < (R.steps kind).acc.arity)
    (claimOf : α → R.DirectCloseIdealClaim Ds)
    {prover : Restorer (PermQuery (Block (ZMod q) rt cp)) (Block (ZMod q) rt cp) D.game α}
    (asks : prover.Asks m) (rounds : prover.Rounds n) :
    share (fun σ : Perm (Block (ZMod q) rt cp) => answer σ) ((D.lift prover).erase [])
        (R.CoinExtractionFails lay C₀ ec bound Prod.snd (claimOf ∘ Prod.fst)) ≤ n * ε + δ :=
  (share_le_add (fun σ : Perm (Block (ZMod q) rt cp) => answer σ) _ _
    (R.AnchoredExtractionFails lay C₀ ec bound Prod.snd (claimOf ∘ Prod.fst))
    fun σ => D.lifted_extraction_at bound (opens σ) fits hval hlt har hary claimOf rounds).trans
    (add_le_add_right (anchored_extraction_share_le bound ideal Prod.snd (claimOf ∘ Prod.fst) _
      (Restorer.asks_erase (D.lift_asks asks rounds) [])) _)

open Classical in
/-- **The composed bound over a uniform permutation, for every prover.** Let `D` be a
register whose paths open on every permutation and whose draws fit `ε`, and take any
state-restoration prover of `D.game` with at most `m` queries and `n` restorations. The
probability, over the permutation and the coins, that the game accepts it with valid
certificates (`CoinCertified`) is at most `n · ε + δ` plus the probability that the extractor
succeeds on the queries of its lift (`CoinExtracted`), where `δ` is the bound of the ideal
direct close at given positions at `m + 2 · (n + 1)` queries.

The extractor reads the queries of the lift, which wraps the prover and asks at most
`2 · (n + 1)` root queries more. No hypothesis restricts the prover's positions. -/
theorem composed_certified_every {α : Type} {lay : ∀ kind, R.Layout kind}
    {C₀ : Code.LinearCode (ZMod q) (2 ^ ℓz) (2 ^ ν)}
    {ec : ((Fin ν → Bool) → Option K) → Option ((Fin ν → Bool) → K)}
    (bound : CircuitKind → ℕ) {m n : ℕ} {ε δ : ℝ}
    (ideal : ∀ A : OracleComp (PermQuery (Block (ZMod q) rt cp)) (Block (ZMod q) rt cp)
        (R.DirectCloseCoinIdealClaim Ds), A.QueryBound (m + 2 * (n + 1)) →
      (#{σ : Perm (Block (ZMod q) rt cp) |
        R.DirectCloseCoinIdealAccepts Ds σ bound (A.run (answer σ)) ∧
        (∀ p, (A.run (answer σ)).1.1.proof = some p →
          ∀ kind a W, p.close.acc kind = some (a, W) →
            (R.steps kind).SpotAnchored (Ds kind) (A.trace (answer σ)) a W.msg
              ((A.run (answer σ)).2 kind)) ∧
        ¬ R.IdealValid (A.run (answer σ)).1.1.statement (R.directExtractionOf Ds lay C₀ ec
          ((logGame A (coinCheckM bound)).trace (answer σ)) (A.run (answer σ)).1)} : ℝ) ≤
        δ * (Fintype.card (Block (ZMod q) rt cp)).factorial)
    (opens : ∀ (σ : Perm (Block (ZMod q) rt cp)) pl T, Paths pl T → PathsOpenAt σ pl T)
    (fits : D.split.base.Fits ε)
    (hval : ∀ kind, Function.Injective (R.steps kind).val)
    (hlt : ∀ kind x, (R.steps kind).val x < Fintype.card (ZMod q))
    (har : ∀ kind, (R.steps kind).acc.digest ≤ rt)
    (hary : ∀ kind, 0 < (R.steps kind).acc.arity)
    (claimOf : α → R.DirectCloseIdealClaim Ds)
    {prover : Restorer (PermQuery (Block (ZMod q) rt cp)) (Block (ZMod q) rt cp) D.game α}
    (asks : prover.Asks m) (rounds : prover.Rounds n) :
    share (fun σ : Perm (Block (ZMod q) rt cp) => answer σ) (prover.erase [])
        (fun σ _ y => R.CoinCertified Ds bound Prod.snd (claimOf ∘ Prod.fst) σ y) ≤
      n * ε + δ +
        share (fun σ : Perm (Block (ZMod q) rt cp) => answer σ) ((D.lift prover).erase [])
          (R.CoinExtracted Ds lay C₀ ec bound Prod.snd (claimOf ∘ Prod.fst)) := by
  have split := share_le_add_share (fun σ : Perm (Block (ZMod q) rt cp) => answer σ)
    (prover.erase []) ((D.lift prover).erase [])
    (fun σ _ y => R.CoinCertified Ds bound Prod.snd (claimOf ∘ Prod.fst) σ y)
    (R.CoinExtractionFails lay C₀ ec bound Prod.snd (claimOf ∘ Prod.fst))
    (R.CoinExtracted Ds lay C₀ ec bound Prod.snd (claimOf ∘ Prod.fst)) fun σ =>
      (D.lift_certified (answer σ) bound claimOf σ prover).trans
        ((Interaction.prob_mono _ _ fun _ _ certified => coinCertified_iff.mp certified).trans
          (Interaction.prob_or_le _ _ _ _))
  exact split.trans (add_le_add_left (D.composed_extraction_every bound ideal opens fits hval
    hlt har hary claimOf asks rounds) _)


variable {C₀ : Code.LinearCode (ZMod q) (2 ^ ℓz) (2 ^ ν)}
  {ec : ((Fin ν → Bool) → Option K) → Option ((Fin ν → Bool) → K)}
  {roots : Finset (Fin cp → ZMod q)}

/-- **Knowledge soundness of the game with drawn positions composed with the ideal direct
close, for the lift of any prover**, over the permutation and the coins. Let `D` be a
register whose paths open on every permutation and whose draws fit `ε`. For any
state-restoration prover of `D.game` with at most `m` queries and `n` restorations, the lift
has `CoinExtractionFails` with probability at most `n · ε` plus `coinError` at
`m + 2 · (n + 1) + coinCloseCalls rt bound` queries.

No hypothesis restricts the prover: it carries no list and names any positions. The lift asks
the root queries and records the lists, and the bound pays its `2 · (n + 1)` queries. The
extractor reads the queries of the lift. The permutation is uniform (the ideal-permutation
model, ePrint 2025/536) and the register is idealised: `opens` asks that its paths open on every
permutation. The other hypotheses are those of `coin_composed_knowledge`, with `hary`: each
accumulator's tree has a positive arity. -/
theorem coin_composed_knowledge_every {α : Type} {lay : ∀ kind, R.Layout kind}
    (sound : ∀ kind, R.StepSound kind (lay kind) fun _ _ => True)
    (ranged : ∀ kind, R.StepRanged kind (lay kind)) (hsys : X.Compiles R.steps)
    (hcap : X.cap < q) (hq : q ≤ 2 ^ 64) {err : CircuitKind → ℕ → ℝ}
    (hstep : ∀ kind, (R.steps kind).SoundWithin C₀ ec rt (err kind))
    (hfl : ∀ kind, (R.steps kind).fresh.leafRoot ∈ roots)
    (hfn : ∀ kind, (R.steps kind).fresh.nodeRoot ∈ roots)
    (hal : ∀ kind, (R.steps kind).acc.leafRoot ∈ roots)
    (han : ∀ kind, (R.steps kind).acc.nodeRoot ∈ roots)
    (hfr : ∀ kind, (R.steps kind).fresh.digest ≤ rt)
    (had : ∀ kind, 0 < (R.steps kind).acc.digest) (har : ∀ kind, (R.steps kind).acc.digest ≤ rt)
    (haa : ∀ kind, (R.steps kind).acc.arity * (R.steps kind).acc.digest ≤ rt) (hr : 0 < rt)
    (hw : ∀ kind, 0 < (R.steps kind).acc.width) (hmid : ∀ kind, 0 < (R.steps kind).midSize)
    (hary : ∀ kind, 0 < (R.steps kind).acc.arity)
    (hval : ∀ kind, Function.Injective (R.steps kind).val)
    (hlt : ∀ kind x, (R.steps kind).val x < Fintype.card (ZMod q))
    (bound : CircuitKind → ℕ) {m n : ℕ} {ε : ℝ}
    (opens : ∀ (σ : Perm (Block (ZMod q) rt cp)) pl T, Paths pl T → PathsOpenAt σ pl T)
    (fits : D.split.base.Fits ε)
    (claimOf : α → R.DirectCloseIdealClaim Ds)
    {prover : Restorer (PermQuery (Block (ZMod q) rt cp)) (Block (ZMod q) rt cp) D.game α}
    (asks : prover.Asks m) (rounds : prover.Rounds n) :
    share (fun σ : Perm (Block (ZMod q) rt cp) => answer σ) ((D.lift prover).erase [])
        (R.CoinExtractionFails lay C₀ ec bound Prod.snd (claimOf ∘ Prod.fst)) ≤
      n * ε + coinError R.steps rt roots err bound
        (m + 2 * (n + 1) + coinCloseCalls R.steps Ds rt bound) :=
  D.composed_extraction_every bound
    (fun _ hA => R.coinClose_knowledgeSound_trace sound ranged hsys hcap hq hstep hfl hfn hal
      han hfr had har haa hr hw hmid hA bound)
    opens fits hval hlt har hary claimOf asks rounds

/-- **The same for the prover itself.** The probability that the game accepts the prover with
valid certificates (`CoinCertified`) is at most `n · ε`, plus `coinError` at
`m + 2 · (n + 1) + coinCloseCalls rt bound` queries, plus the probability that the extractor
succeeds on the queries of the lift (`CoinExtracted`). -/
theorem coin_certified_knowledge_every {α : Type} {lay : ∀ kind, R.Layout kind}
    (sound : ∀ kind, R.StepSound kind (lay kind) fun _ _ => True)
    (ranged : ∀ kind, R.StepRanged kind (lay kind)) (hsys : X.Compiles R.steps)
    (hcap : X.cap < q) (hq : q ≤ 2 ^ 64) {err : CircuitKind → ℕ → ℝ}
    (hstep : ∀ kind, (R.steps kind).SoundWithin C₀ ec rt (err kind))
    (hfl : ∀ kind, (R.steps kind).fresh.leafRoot ∈ roots)
    (hfn : ∀ kind, (R.steps kind).fresh.nodeRoot ∈ roots)
    (hal : ∀ kind, (R.steps kind).acc.leafRoot ∈ roots)
    (han : ∀ kind, (R.steps kind).acc.nodeRoot ∈ roots)
    (hfr : ∀ kind, (R.steps kind).fresh.digest ≤ rt)
    (had : ∀ kind, 0 < (R.steps kind).acc.digest) (har : ∀ kind, (R.steps kind).acc.digest ≤ rt)
    (haa : ∀ kind, (R.steps kind).acc.arity * (R.steps kind).acc.digest ≤ rt) (hr : 0 < rt)
    (hw : ∀ kind, 0 < (R.steps kind).acc.width) (hmid : ∀ kind, 0 < (R.steps kind).midSize)
    (hary : ∀ kind, 0 < (R.steps kind).acc.arity)
    (hval : ∀ kind, Function.Injective (R.steps kind).val)
    (hlt : ∀ kind x, (R.steps kind).val x < Fintype.card (ZMod q))
    (bound : CircuitKind → ℕ) {m n : ℕ} {ε : ℝ}
    (opens : ∀ (σ : Perm (Block (ZMod q) rt cp)) pl T, Paths pl T → PathsOpenAt σ pl T)
    (fits : D.split.base.Fits ε)
    (claimOf : α → R.DirectCloseIdealClaim Ds)
    {prover : Restorer (PermQuery (Block (ZMod q) rt cp)) (Block (ZMod q) rt cp) D.game α}
    (asks : prover.Asks m) (rounds : prover.Rounds n) :
    share (fun σ : Perm (Block (ZMod q) rt cp) => answer σ) (prover.erase [])
        (fun σ _ y => R.CoinCertified Ds bound Prod.snd (claimOf ∘ Prod.fst) σ y) ≤
      n * ε + coinError R.steps rt roots err bound
          (m + 2 * (n + 1) + coinCloseCalls R.steps Ds rt bound) +
        share (fun σ : Perm (Block (ZMod q) rt cp) => answer σ) ((D.lift prover).erase [])
          (R.CoinExtracted Ds lay C₀ ec bound Prod.snd (claimOf ∘ Prod.fst)) :=
  D.composed_certified_every bound
    (fun _ hA => R.coinClose_knowledgeSound_trace sound ranged hsys hcap hq hstep hfl hfn hal
      han hfr had har haa hr hw hmid hA bound)
    opens fits hval hlt har hary claimOf asks rounds

/-- **The composed bound over a uniform permutation, for every prover with at most `n`
restorations**: `coin_composed_knowledge_every` for the prover padded to `n` restorations. -/
theorem coin_composed_knowledge_atMost {α : Type} {lay : ∀ kind, R.Layout kind}
    (sound : ∀ kind, R.StepSound kind (lay kind) fun _ _ => True)
    (ranged : ∀ kind, R.StepRanged kind (lay kind)) (hsys : X.Compiles R.steps)
    (hcap : X.cap < q) (hq : q ≤ 2 ^ 64) {err : CircuitKind → ℕ → ℝ}
    (hstep : ∀ kind, (R.steps kind).SoundWithin C₀ ec rt (err kind))
    (hfl : ∀ kind, (R.steps kind).fresh.leafRoot ∈ roots)
    (hfn : ∀ kind, (R.steps kind).fresh.nodeRoot ∈ roots)
    (hal : ∀ kind, (R.steps kind).acc.leafRoot ∈ roots)
    (han : ∀ kind, (R.steps kind).acc.nodeRoot ∈ roots)
    (hfr : ∀ kind, (R.steps kind).fresh.digest ≤ rt)
    (had : ∀ kind, 0 < (R.steps kind).acc.digest) (har : ∀ kind, (R.steps kind).acc.digest ≤ rt)
    (haa : ∀ kind, (R.steps kind).acc.arity * (R.steps kind).acc.digest ≤ rt) (hr : 0 < rt)
    (hw : ∀ kind, 0 < (R.steps kind).acc.width) (hmid : ∀ kind, 0 < (R.steps kind).midSize)
    (hary : ∀ kind, 0 < (R.steps kind).acc.arity)
    (hval : ∀ kind, Function.Injective (R.steps kind).val)
    (hlt : ∀ kind x, (R.steps kind).val x < Fintype.card (ZMod q))
    (bound : CircuitKind → ℕ) {m n : ℕ} {ε : ℝ}
    (opens : ∀ (σ : Perm (Block (ZMod q) rt cp)) pl T, Paths pl T → PathsOpenAt σ pl T)
    (fits : D.split.base.Fits ε)
    (claimOf : α → R.DirectCloseIdealClaim Ds)
    {prover : Restorer (PermQuery (Block (ZMod q) rt cp)) (Block (ZMod q) rt cp) D.game α}
    (asks : prover.Asks m) (atMost : prover.AtMost n) :
    share (fun σ : Perm (Block (ZMod q) rt cp) => answer σ)
        ((D.lift (prover.padTo n)).erase [])
        (R.CoinExtractionFails lay C₀ ec bound Prod.snd (claimOf ∘ Prod.fst)) ≤
      n * ε + coinError R.steps rt roots err bound
        (m + 2 * (n + 1) + coinCloseCalls R.steps Ds rt bound) :=
  D.coin_composed_knowledge_every sound ranged hsys hcap hq hstep hfl hfn hal han hfr had har
    haa hr hw hmid hary hval hlt bound opens fits claimOf (Restorer.asks_padTo asks n)
    (Restorer.rounds_padTo atMost)

/-- **The same for the prover itself, with at most `n` restorations**:
`coin_certified_knowledge_every` for the prover padded to `n` restorations. -/
theorem coin_certified_knowledge_atMost {α : Type} {lay : ∀ kind, R.Layout kind}
    (sound : ∀ kind, R.StepSound kind (lay kind) fun _ _ => True)
    (ranged : ∀ kind, R.StepRanged kind (lay kind)) (hsys : X.Compiles R.steps)
    (hcap : X.cap < q) (hq : q ≤ 2 ^ 64) {err : CircuitKind → ℕ → ℝ}
    (hstep : ∀ kind, (R.steps kind).SoundWithin C₀ ec rt (err kind))
    (hfl : ∀ kind, (R.steps kind).fresh.leafRoot ∈ roots)
    (hfn : ∀ kind, (R.steps kind).fresh.nodeRoot ∈ roots)
    (hal : ∀ kind, (R.steps kind).acc.leafRoot ∈ roots)
    (han : ∀ kind, (R.steps kind).acc.nodeRoot ∈ roots)
    (hfr : ∀ kind, (R.steps kind).fresh.digest ≤ rt)
    (had : ∀ kind, 0 < (R.steps kind).acc.digest) (har : ∀ kind, (R.steps kind).acc.digest ≤ rt)
    (haa : ∀ kind, (R.steps kind).acc.arity * (R.steps kind).acc.digest ≤ rt) (hr : 0 < rt)
    (hw : ∀ kind, 0 < (R.steps kind).acc.width) (hmid : ∀ kind, 0 < (R.steps kind).midSize)
    (hary : ∀ kind, 0 < (R.steps kind).acc.arity)
    (hval : ∀ kind, Function.Injective (R.steps kind).val)
    (hlt : ∀ kind x, (R.steps kind).val x < Fintype.card (ZMod q))
    (bound : CircuitKind → ℕ) {m n : ℕ} {ε : ℝ}
    (opens : ∀ (σ : Perm (Block (ZMod q) rt cp)) pl T, Paths pl T → PathsOpenAt σ pl T)
    (fits : D.split.base.Fits ε)
    (claimOf : α → R.DirectCloseIdealClaim Ds)
    {prover : Restorer (PermQuery (Block (ZMod q) rt cp)) (Block (ZMod q) rt cp) D.game α}
    (asks : prover.Asks m) (atMost : prover.AtMost n) :
    share (fun σ : Perm (Block (ZMod q) rt cp) => answer σ) (prover.erase [])
        (fun σ _ y => R.CoinCertified Ds bound Prod.snd (claimOf ∘ Prod.fst) σ y) ≤
      n * ε + coinError R.steps rt roots err bound
          (m + 2 * (n + 1) + coinCloseCalls R.steps Ds rt bound) +
        share (fun σ : Perm (Block (ZMod q) rt cp) => answer σ)
          ((D.lift (prover.padTo n)).erase [])
          (R.CoinExtracted Ds lay C₀ ec bound Prod.snd (claimOf ∘ Prod.fst)) := by
  have bounded := D.coin_certified_knowledge_every (lay := lay) sound ranged hsys hcap hq hstep
    hfl hfn hal han hfr had har haa hr hw hmid hary hval hlt bound opens fits claimOf
    (Restorer.asks_padTo asks n) (Restorer.rounds_padTo atMost)
  rwa [Restorer.erase_padTo] at bounded

/-- **Opening knowledge for the lift of a state-restoration prover.** Each prover with Akita's
openings has a state-restoration prover of `D.game`, with at most `m` queries and `n`
restorations, whose lift has the event `Fails` with at least the real prover's probability,
less `εOpening`.

This is `OracleRestoreKnowledge` with no condition on positions: the experiment with ideal
openings is any prover of the game without the list. The event is read on the lift, because
`CoinExtractionFails` reads the queries and the lift adds the root queries. -/
def LiftedOpeningKnowledge {α Real : Type} (winsOf : Real → ℝ)
    (Fails : Perm (Block (ZMod q) rt cp) →
      List (PermQuery (Block (ZMod q) rt cp) × Block (ZMod q) rt cp) →
      α × Option (Option (R.CoinTranscript Ds E)) → Prop)
    (m n : ℕ) (εOpening : ℝ) : Prop :=
  ∀ real, ∃ prover :
      Restorer (PermQuery (Block (ZMod q) rt cp)) (Block (ZMod q) rt cp) D.game α,
    prover.Asks m ∧ prover.Rounds n ∧
      winsOf real ≤ share (fun σ : Perm (Block (ZMod q) rt cp) => answer σ)
        ((D.lift prover).erase []) Fails + εOpening

/-- **The same with Akita's openings, for every prover.** Under `LiftedOpeningKnowledge` for
the game `D.game` and the event `CoinExtractionFails`, with the error `εAkita`, each prover
with Akita's openings has the event with probability at most `n · ε`, plus `coinError` at
`m + 2 · (n + 1) + coinCloseCalls rt bound` queries, plus `εAkita`.

`akita` is a hypothesis on Akita, not proved here. It asks for a state-restoration prover of
the game without the list, with no condition on its positions, and compares the real prover
with the event of that prover's lift. -/
theorem coin_composed_knowledge_real_every {α : Type} {lay : ∀ kind, R.Layout kind}
    (sound : ∀ kind, R.StepSound kind (lay kind) fun _ _ => True)
    (ranged : ∀ kind, R.StepRanged kind (lay kind)) (hsys : X.Compiles R.steps)
    (hcap : X.cap < q) (hq : q ≤ 2 ^ 64) {err : CircuitKind → ℕ → ℝ}
    (hstep : ∀ kind, (R.steps kind).SoundWithin C₀ ec rt (err kind))
    (hfl : ∀ kind, (R.steps kind).fresh.leafRoot ∈ roots)
    (hfn : ∀ kind, (R.steps kind).fresh.nodeRoot ∈ roots)
    (hal : ∀ kind, (R.steps kind).acc.leafRoot ∈ roots)
    (han : ∀ kind, (R.steps kind).acc.nodeRoot ∈ roots)
    (hfr : ∀ kind, (R.steps kind).fresh.digest ≤ rt)
    (had : ∀ kind, 0 < (R.steps kind).acc.digest) (har : ∀ kind, (R.steps kind).acc.digest ≤ rt)
    (haa : ∀ kind, (R.steps kind).acc.arity * (R.steps kind).acc.digest ≤ rt) (hr : 0 < rt)
    (hw : ∀ kind, 0 < (R.steps kind).acc.width) (hmid : ∀ kind, 0 < (R.steps kind).midSize)
    (hary : ∀ kind, 0 < (R.steps kind).acc.arity)
    (hval : ∀ kind, Function.Injective (R.steps kind).val)
    (hlt : ∀ kind x, (R.steps kind).val x < Fintype.card (ZMod q))
    (bound : CircuitKind → ℕ) {m n : ℕ} {ε : ℝ}
    (opens : ∀ (σ : Perm (Block (ZMod q) rt cp)) pl T, Paths pl T → PathsOpenAt σ pl T)
    (fits : D.split.base.Fits ε)
    (claimOf : α → R.DirectCloseIdealClaim Ds)
    {Real : Type} (winsOf : Real → ℝ) (εAkita : ℝ)
    (akita : D.LiftedOpeningKnowledge winsOf
      (R.CoinExtractionFails lay C₀ ec bound Prod.snd (claimOf ∘ Prod.fst)) m n εAkita)
    (real : Real) :
    winsOf real ≤ n * ε + coinError R.steps rt roots err bound
      (m + 2 * (n + 1) + coinCloseCalls R.steps Ds rt bound) + εAkita := by
  obtain ⟨prover, asks, rounds, simulated⟩ := akita real
  exact simulated.trans (add_le_add_left
    (D.coin_composed_knowledge_every sound ranged hsys hcap hq hstep hfl hfn hal han hfr had har
      haa hr hw hmid hary hval hlt bound opens fits claimOf asks rounds) _)

end Solved

end DirectCloseCoin

end ProtogaLattice.Exec.IVC.LaneTwoSlotIVC.VariantR
