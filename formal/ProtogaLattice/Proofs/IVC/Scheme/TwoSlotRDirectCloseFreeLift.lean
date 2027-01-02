import ProtogaLattice.Proofs.IVC.Scheme.TwoSlotRDirectCloseSolvedLift
import ProtogaLattice.Proofs.IVC.Scheme.TwoSlotRDirectCloseAccumulated

/-!
# Every prover of the game on any first table lifts to a run with legal positions

Decision record: `paper/decisions/DR-051-final-proof-size-reduction.md`, section 23.

`Solved.free_restores_le_add_on` and `Solved.free_extraction_at_on` take a run with
`FreeLogLegal` positions of the game whose first message carries a table and a list of
queries. Here that class is reached from every state-restoration prover of
`Solved.freeGame`, whose first message carries no list and declares any word. The argument of
the game on any first table has the shape that the lift reads (`DirectCloseCoin.Shaped`), on
the setup read through the map of first messages (`DirectCloseCoin.pull`), so the lift is the
general one. Its declared word is the word read from the list under each root of the decoded
first message: the prover's own declared word is dropped.

* `Solved.freeShaped`, `Solved.freeShaped_game`, `Solved.freeShaped_logged`: **the argument
  has the shape that the lift reads**, and the two games around it are `freeGame` and the
  game with the list.
* `Solved.freeLift`, `Solved.freeLogLegal_iff`, `Solved.freeLift_rounds`,
  `Solved.freeLift_asks`, `Solved.freeLift_restores`, `Solved.freeLift_le`,
  `Solved.freeLift_certified`: **the lift and what it keeps.**
* `Solved.free_lifted_extraction_at`, `Solved.free_lifted_settlement_at`: the game half on
  one permutation for the lift of any prover, for `CoinExtractionFails` and for
  `CoinSettlementFails`.
* `Solved.free_every_prover_at`, `Solved.free_every_prover_at_output`,
  `Solved.free_every_prover_at_no_run`: **every prover on one permutation**, as
  `Solved.every_prover_at` and `Solved.every_prover_at_no_run`.
* `Solved.free_every_prover_at_unplaced`: **every prover, at a claim that lacks an
  accumulator that the schedule places.**

Scope. As in `Proofs.IVC.Scheme.TwoSlotRDirectCloseSolvedEvery`, the two terms of the lift
are probabilities on one permutation and nothing here bounds them. Over a uniform permutation
`anchored_extraction_knowledge` and `anchored_settlement_knowledge` bound the first for any
experiment within its number of queries.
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

variable {S : R.DirectCloseCoin Ds Shown O E Paths} (D : S.Solved) (Φ : D.groups.Free)

/-- **The argument of the game on any first table has the shape that the lift reads**, on the
setup read through the map of first messages. Its argument with a list is the one of the
register with a list on the first message with a table and a list. -/
noncomputable def freeShaped : (S.pull Φ.decode).Shaped where
  argument := D.freeArgument Φ
  logged := D.withLog.freeArgument Φ.withLog
  logged_eq _ _ _ _ _ _ := rfl
  opens _ _ _ _ _ := ⟨Classical.arbitrary _, Classical.arbitrary _, trivial⟩
  closed _ _ _ _ _ := fun ⟨_, opens⟩ =>
    solvedSplitGame_not_opens_move _ _ _ _ _ _ _ _ _ _ _ _ _ _ _ opens
  free _ _ _ _ _ := ⟨fun ⟨_, opens⟩ =>
      solvedSplitGame_not_opens _ _ _ _ _ _ _ _ _ _ _ _ _ _ _ opens,
    fun _ => solvedSplitGame_free _ _ _ _ _ (fun _ _ => pairMainGame_free _ _ _ _ _ _ _ _)
      _ _ _ _ _ _ _ _ _⟩

/-- The game around the shaped argument is the game on any first table. -/
theorem freeShaped_game : (D.freeShaped Φ).game = D.freeGame Φ := rfl

/-- The game with the list around the shaped argument is the game on a first message with a
table and a list. -/
theorem freeShaped_logged :
    (D.freeShaped Φ).loggedGame = D.withLog.freeGame Φ.withLog := rfl

/-- **The lift of a state-restoration prover of the game on any first table to the game whose
first message carries a table and a list of queries.** No list is asked of the prover. -/
noncomputable def freeLift {α : Type}
    (prover : Restorer (PermQuery (Block (ZMod q) rt cp)) (Block (ZMod q) rt cp)
      (D.freeGame Φ) α) :
    Restorer (PermQuery (Block (ZMod q) rt cp)) (Block (ZMod q) rt cp)
      (D.withLog.freeGame Φ.withLog) α :=
  (D.freeShaped Φ).lift prover

/-- The legal positions of the game with a table and a list are those of the general lift. -/
theorem freeLogLegal_iff (pre : QueryLog q rt cp) (p : Pos (D.withLog.freeGame Φ.withLog)) :
    D.FreeLogLegal Φ pre p ↔ (D.freeShaped Φ).LogLegal pre p := by
  match p with
  | none => exact Iff.rfl
  | some ⟨none, _⟩ => exact Iff.rfl
  | some ⟨some _, _⟩ => exact Iff.rfl

theorem freeLift_rounds {α : Type}
    {prover : Restorer (PermQuery (Block (ZMod q) rt cp)) (Block (ZMod q) rt cp)
      (D.freeGame Φ) α}
    {n : ℕ} (rounds : prover.Rounds n) : (D.freeLift Φ prover).Rounds n :=
  (D.freeShaped Φ).lift_rounds rounds

theorem freeLift_asks {α : Type}
    {prover : Restorer (PermQuery (Block (ZMod q) rt cp)) (Block (ZMod q) rt cp)
      (D.freeGame Φ) α}
    {m n : ℕ} (asks : prover.Asks m) (rounds : prover.Rounds n) :
    (D.freeLift Φ prover).Asks (m + 2 * (n + 1)) :=
  (D.freeShaped Φ).lift_asks asks rounds

/-- **The lift's experiment is a run with `FreeLogLegal` positions of the game with a table
and a list, on every oracle.** `har` says that a digest fits the rate and `hary` that a node
of the accumulators' tree has a child. -/
theorem freeLift_restores {α : Type} (har : ∀ kind, (R.steps kind).acc.digest ≤ rt)
    (hary : ∀ kind, 0 < (R.steps kind).acc.arity)
    (O' : PermQuery (Block (ZMod q) rt cp) → Block (ZMod q) rt cp)
    {prover : Restorer (PermQuery (Block (ZMod q) rt cp)) (Block (ZMod q) rt cp)
      (D.freeGame Φ) α}
    {n : ℕ} (rounds : prover.Rounds n) :
    Restores O' Prod.snd (D.withLog.freeGame Φ.withLog) (D.FreeLogLegal Φ) [] n []
      ((D.freeLift Φ prover).erase []) := by
  have legal : D.FreeLogLegal Φ = (D.freeShaped Φ).LogLegal :=
    funext fun pre => funext fun p => propext (D.freeLogLegal_iff Φ pre p)
  rw [legal]
  exact (D.freeShaped Φ).lift_restores har hary O' rounds

/-- **The lift is accepted at least as often as the prover, with the same two tables and the
same drawn elements**, on every oracle. The declared word is not kept. -/
theorem freeLift_le {α : Type} (O' : PermQuery (Block (ZMod q) rt cp) → Block (ZMod q) rt cp)
    (W : α → R.CloseTranscript Ds E → SpotCoins Ds → Prop)
    (prover : Restorer (PermQuery (Block (ZMod q) rt cp)) (Block (ZMod q) rt cp)
      (D.freeGame Φ) α) :
    prob O' (prover.erase [])
        (fun _ y => ∃ T, y.2 = some (some T) ∧ W y.1 T.close T.coins) ≤
      prob O' ((D.freeLift Φ prover).erase [])
        fun _ y => ∃ T, y.2 = some (some T) ∧ W y.1 T.close T.coins :=
  (D.freeShaped Φ).lift_le O' W prover

/-- **The lift is accepted with valid certificates at least as often as the prover**, on
every oracle and for the certificates on any permutation. -/
theorem freeLift_certified {α : Type}
    (O' : PermQuery (Block (ZMod q) rt cp) → Block (ZMod q) rt cp) (bound : CircuitKind → ℕ)
    (claimOf : α → R.DirectCloseIdealClaim Ds) (σ : Perm (Block (ZMod q) rt cp))
    (prover : Restorer (PermQuery (Block (ZMod q) rt cp)) (Block (ZMod q) rt cp)
      (D.freeGame Φ) α) :
    prob O' (prover.erase [])
        (fun _ y => R.CoinCertified Ds bound Prod.snd (claimOf ∘ Prod.fst) σ y) ≤
      prob O' ((D.freeLift Φ prover).erase [])
        fun _ y => R.CoinCertified Ds bound Prod.snd (claimOf ∘ Prod.fst) σ y :=
  D.freeLift_le Φ O' (fun a close _ => (claimOf a).1 = close.claim ∧
    ∀ p, close.claim.proof = some p →
      (∀ kind, ((claimOf a).2 kind).length ≤ bound kind) ∧
      (∀ kind, ∀ C ∈ (claimOf a).2 kind, R.Verified σ kind C) ∧
      ∀ kind, chainDigest (R.expHash kind) (((claimOf a).2 kind).map R.stmt) =
        p.running.2.exp.get kind) prover

/-- **The game half on one permutation, for the lift of any prover of the game on any first
table.** Let the register's paths open on the permutation `σ` and its draws fit `ε`, and take
any state-restoration prover of `D.freeGame Φ` with `n` restorations: no list, any declared
word, and no condition on its positions. Its lift has `CoinExtractionFails` with probability
at most `n · ε` plus the probability of `AnchoredExtractionFails`, over the coins, on `σ`
queried forwards and backwards. The events are the lift's. -/
theorem free_lifted_extraction_at {α : Type} {lay : ∀ kind, R.Layout kind}
    {C₀ : Code.LinearCode (ZMod q) (2 ^ ℓz) (2 ^ ν)}
    {ec : ((Fin ν → Bool) → Option K) → Option ((Fin ν → Bool) → K)}
    (bound : CircuitKind → ℕ) {ε : ℝ} {σ : Perm (Block (ZMod q) rt cp)}
    (opens : ∀ pl T, Paths pl T → PathsOpenAt σ pl T) (fits : D.split.base.Fits ε)
    (hval : ∀ kind, Function.Injective (R.steps kind).val)
    (hlt : ∀ kind x, (R.steps kind).val x < Fintype.card (ZMod q))
    (har : ∀ kind, (R.steps kind).acc.digest ≤ rt)
    (hary : ∀ kind, 0 < (R.steps kind).acc.arity)
    (claimOf : α → R.DirectCloseIdealClaim Ds)
    {prover : Restorer (PermQuery (Block (ZMod q) rt cp)) (Block (ZMod q) rt cp)
      (D.freeGame Φ) α}
    {n : ℕ} (rounds : prover.Rounds n) :
    prob (answer σ) ((D.freeLift Φ prover).erase [])
        (R.CoinExtractionFails lay C₀ ec bound Prod.snd (claimOf ∘ Prod.fst) σ) ≤
      n * ε + prob (answer σ) ((D.freeLift Φ prover).erase [])
        (R.AnchoredExtractionFails lay C₀ ec bound Prod.snd (claimOf ∘ Prod.fst) σ) :=
  D.free_extraction_at_on Φ bound opens fits hval hlt Prod.snd (claimOf ∘ Prod.fst)
    (D.freeLift_restores Φ har hary (answer σ) rounds)

/-- **The game half on one permutation for the settled extraction, for the lift of any
prover.** As `free_lifted_extraction_at`, with `CoinSettlementFails` and
`AnchoredSettlementFails`. -/
theorem free_lifted_settlement_at {α : Type} {lay : ∀ kind, R.Layout kind}
    {C₀ : Code.LinearCode (ZMod q) (2 ^ ℓz) (2 ^ ν)}
    {ec : ((Fin ν → Bool) → Option K) → Option ((Fin ν → Bool) → K)}
    (bound : CircuitKind → ℕ) {ε : ℝ} {σ : Perm (Block (ZMod q) rt cp)}
    (opens : ∀ pl T, Paths pl T → PathsOpenAt σ pl T) (fits : D.split.base.Fits ε)
    (hval : ∀ kind, Function.Injective (R.steps kind).val)
    (hlt : ∀ kind x, (R.steps kind).val x < Fintype.card (ZMod q))
    (har : ∀ kind, (R.steps kind).acc.digest ≤ rt)
    (hary : ∀ kind, 0 < (R.steps kind).acc.arity)
    (claimOf : α → R.DirectCloseIdealClaim Ds)
    {prover : Restorer (PermQuery (Block (ZMod q) rt cp)) (Block (ZMod q) rt cp)
      (D.freeGame Φ) α}
    {n : ℕ} (rounds : prover.Rounds n) :
    prob (answer σ) ((D.freeLift Φ prover).erase [])
        (R.CoinSettlementFails lay C₀ ec bound Prod.snd (claimOf ∘ Prod.fst) σ) ≤
      n * ε + prob (answer σ) ((D.freeLift Φ prover).erase [])
        (R.AnchoredSettlementFails lay C₀ ec bound Prod.snd (claimOf ∘ Prod.fst) σ) :=
  D.free_settlement_at_on Φ bound opens fits hval hlt Prod.snd (claimOf ∘ Prod.fst)
    (D.freeLift_restores Φ har hary (answer σ) rounds)

/-- **Every prover of the game on any first table, on one permutation.** Let the register's
paths open on the permutation `σ` and its draws fit `ε`, and take any state-restoration
prover of `D.freeGame Φ` with `n` restorations. The probability that the game accepts it with
valid certificates (`CoinCertified`) is at most `n · ε`, plus the probability of
`AnchoredExtractionFails` for its lift, plus the probability that the extractor succeeds on
the lift's queries (`CoinExtracted`). The event on the left reads no declared word. -/
theorem free_every_prover_at {α : Type} {lay : ∀ kind, R.Layout kind}
    {C₀ : Code.LinearCode (ZMod q) (2 ^ ℓz) (2 ^ ν)}
    {ec : ((Fin ν → Bool) → Option K) → Option ((Fin ν → Bool) → K)}
    (bound : CircuitKind → ℕ) {ε : ℝ} {σ : Perm (Block (ZMod q) rt cp)}
    (opens : ∀ pl T, Paths pl T → PathsOpenAt σ pl T) (fits : D.split.base.Fits ε)
    (hval : ∀ kind, Function.Injective (R.steps kind).val)
    (hlt : ∀ kind x, (R.steps kind).val x < Fintype.card (ZMod q))
    (har : ∀ kind, (R.steps kind).acc.digest ≤ rt)
    (hary : ∀ kind, 0 < (R.steps kind).acc.arity)
    (claimOf : α → R.DirectCloseIdealClaim Ds)
    {prover : Restorer (PermQuery (Block (ZMod q) rt cp)) (Block (ZMod q) rt cp)
      (D.freeGame Φ) α}
    {n : ℕ} (rounds : prover.Rounds n) :
    prob (answer σ) (prover.erase [])
        (fun _ y => R.CoinCertified Ds bound Prod.snd (claimOf ∘ Prod.fst) σ y) ≤
      n * ε +
        prob (answer σ) ((D.freeLift Φ prover).erase [])
          (R.AnchoredExtractionFails lay C₀ ec bound Prod.snd (claimOf ∘ Prod.fst) σ) +
        prob (answer σ) ((D.freeLift Φ prover).erase [])
          (R.CoinExtracted Ds lay C₀ ec bound Prod.snd (claimOf ∘ Prod.fst) σ) :=
  (D.freeLift_certified Φ (answer σ) bound claimOf σ prover).trans
    ((Interaction.prob_mono _ _ fun _ _ certified => coinCertified_iff.mp certified).trans
      ((Interaction.prob_or_le _ _ _ _).trans (add_le_add_left
        (D.free_lifted_extraction_at Φ bound opens fits hval hlt har hary claimOf rounds) _)))

/-- **Every prover on one permutation, on the outputs with a property.** As
`free_every_prover_at`, for any property `P` of the prover's output. -/
theorem free_every_prover_at_output {α : Type} {lay : ∀ kind, R.Layout kind}
    {C₀ : Code.LinearCode (ZMod q) (2 ^ ℓz) (2 ^ ν)}
    {ec : ((Fin ν → Bool) → Option K) → Option ((Fin ν → Bool) → K)}
    (bound : CircuitKind → ℕ) {ε : ℝ} {σ : Perm (Block (ZMod q) rt cp)}
    (opens : ∀ pl T, Paths pl T → PathsOpenAt σ pl T) (fits : D.split.base.Fits ε)
    (hval : ∀ kind, Function.Injective (R.steps kind).val)
    (hlt : ∀ kind x, (R.steps kind).val x < Fintype.card (ZMod q))
    (har : ∀ kind, (R.steps kind).acc.digest ≤ rt)
    (hary : ∀ kind, 0 < (R.steps kind).acc.arity)
    (claimOf : α → R.DirectCloseIdealClaim Ds) (P : α → Prop)
    {prover : Restorer (PermQuery (Block (ZMod q) rt cp)) (Block (ZMod q) rt cp)
      (D.freeGame Φ) α}
    {n : ℕ} (rounds : prover.Rounds n) :
    prob (answer σ) (prover.erase [])
        (fun _ y => R.CoinCertified Ds bound Prod.snd (claimOf ∘ Prod.fst) σ y ∧ P y.1) ≤
      n * ε +
        prob (answer σ) ((D.freeLift Φ prover).erase [])
          (R.AnchoredExtractionFails lay C₀ ec bound Prod.snd (claimOf ∘ Prod.fst) σ) +
        prob (answer σ) ((D.freeLift Φ prover).erase [])
          (fun tr y => R.CoinExtracted Ds lay C₀ ec bound Prod.snd (claimOf ∘ Prod.fst) σ tr y ∧
            P y.1) := by
  have lifted := D.freeLift_le Φ (answer σ) (fun a close _ => ((claimOf a).1 = close.claim ∧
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
        (D.free_lifted_extraction_at Φ bound opens fits hval hlt har hary claimOf rounds) _)
    rintro tr y ⟨T, result, ⟨claim, certs⟩, holds⟩
    have certified : R.CoinCertified Ds bound Prod.snd (claimOf ∘ Prod.fst) σ y :=
      ⟨T, result, claim, certs⟩
    rcases (coinCertified_iff (lay := lay) (C₀ := C₀) (ec := ec) (tr := tr)).mp
      certified with fails | extracted
    · exact Or.inl fails
    · exact Or.inr ⟨extracted, holds⟩

/-- **Every prover of the game on any first table, at a statement with no valid run.** The
probability that the game accepts the prover with valid certificates for a claim that has no
valid run of the application (`NoValidRun`) is at most `n · ε`, plus the probability of
`AnchoredExtractionFails` for its lift, plus the probability that the extractor returns a
collision of a fixed sponge on the lift's queries (`CoinCollisionExtracted`). The event on the
left is the prover's own and reads neither a query nor the declared word. -/
theorem free_every_prover_at_no_run {α : Type} {lay : ∀ kind, R.Layout kind}
    {C₀ : Code.LinearCode (ZMod q) (2 ^ ℓz) (2 ^ ν)}
    {ec : ((Fin ν → Bool) → Option K) → Option ((Fin ν → Bool) → K)}
    (bound : CircuitKind → ℕ) {ε : ℝ} {σ : Perm (Block (ZMod q) rt cp)}
    (opens : ∀ pl T, Paths pl T → PathsOpenAt σ pl T) (fits : D.split.base.Fits ε)
    (hval : ∀ kind, Function.Injective (R.steps kind).val)
    (hlt : ∀ kind x, (R.steps kind).val x < Fintype.card (ZMod q))
    (har : ∀ kind, (R.steps kind).acc.digest ≤ rt)
    (hary : ∀ kind, 0 < (R.steps kind).acc.arity)
    (claimOf : α → R.DirectCloseIdealClaim Ds)
    {prover : Restorer (PermQuery (Block (ZMod q) rt cp)) (Block (ZMod q) rt cp)
      (D.freeGame Φ) α}
    {n : ℕ} (rounds : prover.Rounds n) :
    prob (answer σ) (prover.erase [])
        (fun _ y => R.CoinCertified Ds bound Prod.snd (claimOf ∘ Prod.fst) σ y ∧
          R.NoValidRun (claimOf y.1).1.statement) ≤
      n * ε +
        prob (answer σ) ((D.freeLift Φ prover).erase [])
          (R.AnchoredExtractionFails lay C₀ ec bound Prod.snd (claimOf ∘ Prod.fst) σ) +
        prob (answer σ) ((D.freeLift Φ prover).erase [])
          (R.CoinCollisionExtracted Ds lay C₀ ec bound Prod.snd (claimOf ∘ Prod.fst) σ) :=
  (D.free_every_prover_at_output Φ bound opens fits hval hlt har hary claimOf
    (fun a => R.NoValidRun (claimOf a).1.statement) rounds).trans
    (add_le_add_right (Interaction.prob_mono _ _ fun _ _ both => both.1.collision both.2) _)

/-- **Every prover of the game on any first table, at a claim that lacks an accumulator that
the schedule places.** The probability that the game accepts the prover with valid
certificates for a claim that is `Unplaced`, where after its steps the schedule places an
accumulator of a kind, and the running instance holds no digest of it or the final proof no
accumulator, is at most `n · ε`, plus the probability of `AnchoredSettlementFails` for its
lift, plus the probability that the extractor returns a collision of a fixed sponge on the
lift's queries. The event on the left is the prover's own and reads neither a query nor the
declared word. -/
theorem free_every_prover_at_unplaced {α : Type} {lay : ∀ kind, R.Layout kind}
    {C₀ : Code.LinearCode (ZMod q) (2 ^ ℓz) (2 ^ ν)}
    {ec : ((Fin ν → Bool) → Option K) → Option ((Fin ν → Bool) → K)}
    (bound : CircuitKind → ℕ) {ε : ℝ} {σ : Perm (Block (ZMod q) rt cp)}
    (opens : ∀ pl T, Paths pl T → PathsOpenAt σ pl T) (fits : D.split.base.Fits ε)
    (hval : ∀ kind, Function.Injective (R.steps kind).val)
    (hlt : ∀ kind x, (R.steps kind).val x < Fintype.card (ZMod q))
    (har : ∀ kind, (R.steps kind).acc.digest ≤ rt)
    (hary : ∀ kind, 0 < (R.steps kind).acc.arity)
    (claimOf : α → R.DirectCloseIdealClaim Ds)
    {prover : Restorer (PermQuery (Block (ZMod q) rt cp)) (Block (ZMod q) rt cp)
      (D.freeGame Φ) α}
    {n : ℕ} (rounds : prover.Rounds n) :
    prob (answer σ) (prover.erase [])
        (fun _ y => R.CoinCertified Ds bound Prod.snd (claimOf ∘ Prod.fst) σ y ∧
          R.Unplaced Ds (claimOf y.1).1) ≤
      n * ε +
        prob (answer σ) ((D.freeLift Φ prover).erase [])
          (R.AnchoredSettlementFails lay C₀ ec bound Prod.snd (claimOf ∘ Prod.fst) σ) +
        prob (answer σ) ((D.freeLift Φ prover).erase [])
          (R.CoinCollisionExtracted Ds lay C₀ ec bound Prod.snd (claimOf ∘ Prod.fst) σ) := by
  have lifted := D.freeLift_le Φ (answer σ) (fun a close _ => ((claimOf a).1 = close.claim ∧
    ∀ p, close.claim.proof = some p →
      (∀ kind, ((claimOf a).2 kind).length ≤ bound kind) ∧
      (∀ kind, ∀ C ∈ (claimOf a).2 kind, R.Verified σ kind C) ∧
      ∀ kind, chainDigest (R.expHash kind) (((claimOf a).2 kind).map R.stmt) =
        p.running.2.exp.get kind) ∧ R.Unplaced Ds (claimOf a).1) prover
  refine le_trans (Interaction.prob_mono _ _ ?_) (lifted.trans ?_)
  · rintro _ y ⟨⟨T, result, claim, certs⟩, holds⟩
    exact ⟨T, result, ⟨claim, certs⟩, holds⟩
  · refine ((Interaction.prob_mono _ _ ?_).trans (Interaction.prob_or_le _ _ _ _)).trans
      (add_le_add_left
        (D.free_lifted_settlement_at Φ bound opens fits hval hlt har hary claimOf rounds) _)
    rintro tr y ⟨T, result, ⟨claim, certs⟩, holds⟩
    by_cases settled : R.ExtractionSettled Ds lay C₀ ec
        (tr ++ ((coinCheckM bound (claimOf y.1, T.coins.lists)).mapQuery Sum.inl).trace
          (answer σ)) (claimOf y.1)
    · exact Or.inr ⟨T, result, settled.collision_of_unplaced holds⟩
    · exact Or.inl ⟨T, result, claim, certs, settled⟩

end Solved

end DirectCloseCoin

end ProtogaLattice.Exec.IVC.LaneTwoSlotIVC.VariantR
