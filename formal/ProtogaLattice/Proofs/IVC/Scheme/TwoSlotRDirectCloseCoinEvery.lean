import ProtogaLattice.Proofs.IVC.Scheme.TwoSlotRDirectCloseCoinComposed
import ProtogaLattice.Proofs.IVC.Scheme.TwoSlotRDirectCloseCoinLift

/-!
# The composed bound of the game with drawn positions, for every prover

Decision record: `paper/decisions/DR-045-direct-close-compression.md`, section 10.

`DirectCloseCoin.extraction_at` and `composed_extraction` take a run with legal positions of
the game whose first message carries a list of queries. Here the hypothesis is any
state-restoration prover of the game without the list: a prover with its positions as data
(`Game.Restorer`), or on one permutation any experiment that is a run of `restore`
(`Interaction.Plays`). The lift of `Proofs.IVC.Scheme.TwoSlotRDirectCloseCoinLift` is applied
inside, and the bound pays its queries: `2 · (restorations + 1)` more.

Which experiment's event is bounded. `CoinExtractionFails` has four parts: the game accepts a
transcript; the ideal claim's first half is the clear claim of the transcript's two tables;
the exported certificates are within the bound, verify on the permutation and open the export
digests; and the extractor fails on the experiment's queries followed by the ideal verifier's.
The first three read the output, the two tables, the drawn elements and the permutation, and
no query: they are `CoinCertified`, and the lift has it at least as often as the prover
(`DirectCloseCoin.lift_certified`). The fourth reads the queries. The lift's queries are the
prover's with the root queries inserted, and the extractor is a function of the queries, so
the fourth part of the prover's event is not the fourth part of the lift's, in either
direction. The bound is therefore for the lift's own event, and what it says of the prover is
`every_prover_at`: the prover is accepted with valid certificates with probability at most
the game's error, plus the probability of `AnchoredExtractionFails` for the lift, plus the
probability that the extractor succeeds on the lift's queries (`CoinExtracted`). The extractor
of the statement reads the queries of the lift.

* `CoinCertified`, `CoinExtracted`, `coinCertified_iff`: the parts of the event that read no
  query, the event with the extractor succeeding, and the split.
* `DirectCloseCoin.lift_certified`: the lift is accepted with valid certificates at least as
  often as the prover.
* `DirectCloseCoin.lifted_extraction_at`: **the game half on one permutation, for the lift
  of any prover.**
* `DirectCloseCoin.every_prover_at`, `DirectCloseCoin.every_run_at`: **what it says of the
  prover**, for a prover with positions and for any run of `restore` on the permutation.
* `NoValidRun`, `CoinCollisionExtracted`, `DirectCloseCoin.every_prover_at_output`,
  `DirectCloseCoin.every_prover_at_no_run`: **the prover's own event at a statement with no
  valid run of the application** of the claim's steps less the schedule's refresh steps
  (`paper/decisions/DR-046-application-free-refresh.md`): accepted with valid certificates
  for such a claim with probability at most the game's error, plus the probability of `AnchoredExtractionFails` for the lift, plus the
  probability that the lift's extractor returns a collision of a fixed sponge.
  `DirectCloseCoin.every_prover_at_invalid` drops the last term for a claim for which no
  extraction at all is valid, a condition that no claim has at a sponge with a collision.
* `DirectCloseCoin.restores_le_add_on`, `DirectCloseCoin.extraction_at_on`: the game half for
  a setup's data whose register binds on another function (`DirectCloseCoin.BindsOn`).
* `DirectCloseCoin.composed_extraction_every`, `DirectCloseCoin.composed_certified_every`,
  `coin_composed_knowledge_every`, `coin_certified_knowledge_every`: **the composed bounds over
  a uniform permutation, for every prover.**
* `LiftedOpeningKnowledge`, `coin_composed_knowledge_real_every`: the same under opening
  knowledge.

Scope. Over a uniform permutation the prover is one tree for every permutation, so its
positions are those of one game: the theorems take one setup's data with a register that binds
on every permutation (`BindsOn`). The register is idealised as in
`Proofs.IVC.Scheme.TwoSlotRDirectCloseCoinComposed`: no setup with an accumulator is exhibited
whose register binds on every permutation. On one permutation there is no such condition.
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
  {rt cp ν lam l₂ sp tq ρ : ℕ} (R : X.VariantR K cp ν lam l₂ sp tq ρ)
  (Ds : CircuitKind → SpotDecider (ZMod q) cp) [Fact (NonSquare q r)] [NeZero N]
  [DecidableEq K] {E Y : Type}

/-- **The game accepts with valid certificates**, on the permutation `σ` and the output `y`:
the parts of `CoinExtractionFails` that read no query. The result is an accepted transcript,
the ideal claim's first half is the clear claim of its two tables, and for a claim with a
proof the exported certificates are within the bound, verify on `σ` and open the export
digests of the last running instance. -/
def CoinCertified (bound : CircuitKind → ℕ) (res : Y → Option (Option (R.CoinTranscript Ds E)))
    (claimOf : Y → R.DirectCloseIdealClaim Ds) (σ : Perm (Block (ZMod q) rt cp)) (y : Y) : Prop :=
  ∃ T, res y = some (some T) ∧ (claimOf y).1 = T.close.claim ∧
    ∀ p, T.close.claim.proof = some p →
      (∀ kind, ((claimOf y).2 kind).length ≤ bound kind) ∧
      (∀ kind, ∀ C ∈ (claimOf y).2 kind, R.Verified σ kind C) ∧
      ∀ kind, chainDigest (R.expHash kind) (((claimOf y).2 kind).map R.stmt) =
        p.running.2.exp.get kind

/-- **The game accepts with valid certificates and the extractor succeeds**, on the
permutation `σ`, the queries `tr` and the output `y`: `CoinCertified`, and the extractor, on
`tr` followed by the ideal verifier's calls at the drawn positions, returns the witnesses of a
valid run from `z_0` to `z_n` or a collision of a fixed sponge. -/
def CoinExtracted (lay : ∀ kind, R.Layout kind)
    (C₀ : Code.LinearCode (ZMod q) (2 ^ ℓz) (2 ^ ν))
    (ec : ((Fin ν → Bool) → Option K) → Option ((Fin ν → Bool) → K))
    (bound : CircuitKind → ℕ) (res : Y → Option (Option (R.CoinTranscript Ds E)))
    (claimOf : Y → R.DirectCloseIdealClaim Ds) (σ : Perm (Block (ZMod q) rt cp))
    (tr : List (PermQuery (Block (ZMod q) rt cp) × Block (ZMod q) rt cp)) (y : Y) : Prop :=
  ∃ T, res y = some (some T) ∧ (claimOf y).1 = T.close.claim ∧
    (∀ p, T.close.claim.proof = some p →
      (∀ kind, ((claimOf y).2 kind).length ≤ bound kind) ∧
      (∀ kind, ∀ C ∈ (claimOf y).2 kind, R.Verified σ kind C) ∧
      ∀ kind, chainDigest (R.expHash kind) (((claimOf y).2 kind).map R.stmt) =
        p.running.2.exp.get kind) ∧
    R.IdealValid (claimOf y).1.statement (R.directExtractionOf Ds lay C₀ ec
      (tr ++ ((coinCheckM bound (claimOf y, T.coins.lists)).mapQuery Sum.inl).trace (answer σ))
      (claimOf y))

/-- **The claim has no valid run of the application**: no list of the application's witnesses
of the claim's `n` steps less the `restCount X.cap base n` refresh steps of the schedule is a
valid run of the application from `z_0` that ends in `z_n`. It is the negation of what
`IsApplicationRun` supplies (`not_isApplicationRun_of_noValidRun`), so no extraction is
`IsHistory` for such a claim. The rest steps of a run on the schedule keep the state, and the
schedule fixes where they are, so a claim of `n` steps has a run on the schedule exactly when
it has such a run of the application (`LaneTwoSlotIVC.scheduledRun_iff_application` and
`VariantR.noValidRun_iff` in `Proofs.IVC.Scheme.TwoSlotScheduledExact`). -/
def NoValidRun {P : Type} (c : Claim R.types P) : Prop :=
  ∀ ωs : List X.shape.Witness,
    ¬ (ωs.length = c.steps - restCount X.cap base c.steps ∧ X.scheme.ValidRun c.z0 ωs ∧
      ωs.foldl X.F c.z0 = c.zn)

/-- **The game accepts and the extractor returns a collision of a fixed sponge**, on the
permutation `σ`, the queries `tr` and the output `y`: the result is an accepted transcript,
and the extractor, on `tr` followed by the ideal verifier's calls at the drawn positions,
returns two different inputs with one hash (`IsCollision`). -/
def CoinCollisionExtracted (lay : ∀ kind, R.Layout kind)
    (C₀ : Code.LinearCode (ZMod q) (2 ^ ℓz) (2 ^ ν))
    (ec : ((Fin ν → Bool) → Option K) → Option ((Fin ν → Bool) → K))
    (bound : CircuitKind → ℕ) (res : Y → Option (Option (R.CoinTranscript Ds E)))
    (claimOf : Y → R.DirectCloseIdealClaim Ds) (σ : Perm (Block (ZMod q) rt cp))
    (tr : List (PermQuery (Block (ZMod q) rt cp) × Block (ZMod q) rt cp)) (y : Y) : Prop :=
  ∃ T, res y = some (some T) ∧ R.IsCollision (R.directExtractionOf Ds lay C₀ ec
    (tr ++ ((coinCheckM bound (claimOf y, T.coins.lists)).mapQuery Sum.inl).trace (answer σ))
    (claimOf y))

variable {R Ds}

omit [DecidableEq K] in
/-- A claim with no valid run of the application has no extraction that is
`IsApplicationRun`. -/
theorem not_isApplicationRun_of_noValidRun {P : Type} {c : Claim R.types P}
    (none : R.NoValidRun c) (e : IdealExtraction R.types R.shape) :
    ¬ R.IsApplicationRun c e := by
  rintro ⟨ws, -, -, count, valid, last⟩
  exact none (X.applicationSteps ws) ⟨count, valid, last⟩

/-- An extraction that succeeds for a claim with no valid run of the application is a collision
of a fixed sponge. -/
theorem CoinExtracted.collision {lay : ∀ kind, R.Layout kind}
    {C₀ : Code.LinearCode (ZMod q) (2 ^ ℓz) (2 ^ ν)}
    {ec : ((Fin ν → Bool) → Option K) → Option ((Fin ν → Bool) → K)}
    {bound : CircuitKind → ℕ} {res : Y → Option (Option (R.CoinTranscript Ds E))}
    {claimOf : Y → R.DirectCloseIdealClaim Ds} {σ : Perm (Block (ZMod q) rt cp)}
    {tr : List (PermQuery (Block (ZMod q) rt cp) × Block (ZMod q) rt cp)} {y : Y}
    (extracted : R.CoinExtracted Ds lay C₀ ec bound res claimOf σ tr y)
    (none : R.NoValidRun (claimOf y).1.statement) :
    R.CoinCollisionExtracted Ds lay C₀ ec bound res claimOf σ tr y := by
  obtain ⟨T, result, -, -, valid⟩ := extracted
  exact ⟨T, result, ((R.idealValid_iff _ _).mp valid).resolve_left fun history =>
    not_isApplicationRun_of_noValidRun none _ (R.isHistory_application history)⟩

/-- **Accepted with valid certificates: the extractor fails or it succeeds.** -/
theorem coinCertified_iff {lay : ∀ kind, R.Layout kind}
    {C₀ : Code.LinearCode (ZMod q) (2 ^ ℓz) (2 ^ ν)}
    {ec : ((Fin ν → Bool) → Option K) → Option ((Fin ν → Bool) → K)}
    {bound : CircuitKind → ℕ} {res : Y → Option (Option (R.CoinTranscript Ds E))}
    {claimOf : Y → R.DirectCloseIdealClaim Ds} {σ : Perm (Block (ZMod q) rt cp)}
    {tr : List (PermQuery (Block (ZMod q) rt cp) × Block (ZMod q) rt cp)} {y : Y} :
    R.CoinCertified Ds bound res claimOf σ y ↔
      R.CoinExtractionFails lay C₀ ec bound res claimOf σ tr y ∨
        R.CoinExtracted Ds lay C₀ ec bound res claimOf σ tr y := by
  classical
  constructor
  · rintro ⟨T, result, claim, certs⟩
    by_cases valid : R.IdealValid (claimOf y).1.statement (R.directExtractionOf Ds lay C₀ ec
        (tr ++ ((coinCheckM bound (claimOf y, T.coins.lists)).mapQuery Sum.inl).trace (answer σ))
        (claimOf y))
    · exact Or.inr ⟨T, result, claim, certs, valid⟩
    · exact Or.inl ⟨T, result, claim, certs, valid⟩
  · rintro (⟨T, result, claim, certs, _⟩ | ⟨T, result, claim, certs, _⟩)
    · exact ⟨T, result, claim, certs⟩
    · exact ⟨T, result, claim, certs⟩

/-- A bound that holds on each oracle between two experiments holds over the oracles. -/
theorem share_le_add_share {T' F' α β : Type} {Ω : Type} [Fintype Ω] [Nonempty Ω]
    (ans : Ω → T' → F') (I : Interaction T' F' α) (I' : Interaction T' F' β)
    (E : Ω → List (T' × F') → α → Prop) (E' E'' : Ω → List (T' × F') → β → Prop)
    (each : ∀ ω, prob (ans ω) I (E ω) ≤ prob (ans ω) I' (E' ω) + prob (ans ω) I' (E'' ω)) :
    share ans I E ≤ share ans I' E' + share ans I' E'' := by
  have card : (0 : ℝ) < Fintype.card Ω := by exact_mod_cast Fintype.card_pos
  rw [share, share, share, ← add_div, ← Finset.sum_add_distrib]
  exact div_le_div_of_nonneg_right (Finset.sum_le_sum fun ω _ => each ω) card.le

namespace DirectCloseCoin

variable {Shown : Type} [Field E] [Fintype E] [DecidableEq E] [Algebra E K]

/-- **The lift is accepted with valid certificates at least as often as the prover**, on
every oracle and for the certificates on any permutation: the parts of `CoinExtractionFails`
that read no query pass to the lift. -/
theorem lift_certified {α : Type} {O : Block (ZMod q) rt cp → Block (ZMod q) rt cp}
    (S : R.DirectCloseCoin Ds Shown O E)
    (O' : PermQuery (Block (ZMod q) rt cp) → Block (ZMod q) rt cp) (bound : CircuitKind → ℕ)
    (claimOf : α → R.DirectCloseIdealClaim Ds) (σ : Perm (Block (ZMod q) rt cp))
    (prover : Restorer (PermQuery (Block (ZMod q) rt cp)) (Block (ZMod q) rt cp) S.game α) :
    prob O' (prover.erase [])
        (fun _ y => R.CoinCertified Ds bound Prod.snd (claimOf ∘ Prod.fst) σ y) ≤
      prob O' ((S.lift prover).erase [])
        fun _ y => R.CoinCertified Ds bound Prod.snd (claimOf ∘ Prod.fst) σ y :=
  S.lift_le O' (fun a close _ => (claimOf a).1 = close.claim ∧
    ∀ p, close.claim.proof = some p →
      (∀ kind, ((claimOf a).2 kind).length ≤ bound kind) ∧
      (∀ kind, ∀ C ∈ (claimOf a).2 kind, R.Verified σ kind C) ∧
      ∀ kind, chainDigest (R.expHash kind) (((claimOf a).2 kind).map R.stmt) =
        p.running.2.exp.get kind) prover

/-- The draws of the game with the list avoid the bad sets with the same conclusion on any
function `σ` on which the register binds, and a run with legal positions is anchored: the
composition `restores_le_add` with the relaxed predicate read on `σ`. -/
theorem restores_le_add_on {O : Block (ZMod q) rt cp → Block (ZMod q) rt cp}
    (S : R.DirectCloseCoin Ds Shown O E) {σ : Block (ZMod q) rt cp → Block (ZMod q) rt cp}
    (binds : S.BindsOn σ) {ε : ℝ} (fits : S.Fits ε)
    (hval : ∀ kind, Function.Injective (R.steps kind).val)
    (hlt : ∀ kind x, (R.steps kind).val x < Fintype.card (ZMod q))
    {O' : PermQuery (Block (ZMod q) rt cp) → Block (ZMod q) rt cp}
    (res : Y → Option (Option (R.CoinTranscript Ds E)))
    {I : Interaction (PermQuery (Block (ZMod q) rt cp)) (Block (ZMod q) rt cp) Y} {queries : ℕ}
    (run : Restores O' res S.withLog.game S.LogLegal [] queries [] I)
    (Fails : QueryLog q rt cp → Y → Prop) :
    prob O' I Fails ≤ queries * ε + prob O' I fun tr y => (∀ b, res y = some b →
        (∀ T, b = some T →
          R.DirectCloseRelaxed Ds σ T.coins.lists T.close.claim ∧ SpotChecked T) ∧
        ∀ T, b = some T → WordAnchored tr T) ∧ Fails tr y :=
  run.prob_le_add _ (fun tr b => ∀ T, b = some T → WordAnchored tr T)
    (S.withLog.game_avoids_on fun pl f => binds pl f.1)
    (S.withLog.game_densityLe (S.withLog_fits fits) hval hlt) fits.nonneg
    (fun _ _ _ _ legal walked => S.walk_anchored legal walked) Fails

/-- **The game half on one permutation on which the register binds.** `extraction_at` for a
setup's data on any function, with the register binding on the permutation `σ`: a run with
`LogLegal` positions, on `σ` queried forwards and backwards, has `CoinExtractionFails` with
probability at most `queries · ε` plus the probability of `AnchoredExtractionFails`. -/
theorem extraction_at_on {lay : ∀ kind, R.Layout kind}
    {C₀ : Code.LinearCode (ZMod q) (2 ^ ℓz) (2 ^ ν)}
    {ec : ((Fin ν → Bool) → Option K) → Option ((Fin ν → Bool) → K)}
    (bound : CircuitKind → ℕ) {ε : ℝ} {O : Block (ZMod q) rt cp → Block (ZMod q) rt cp}
    (S : R.DirectCloseCoin Ds Shown O E) {σ : Perm (Block (ZMod q) rt cp)}
    (binds : S.BindsOn σ) (fits : S.Fits ε)
    (hval : ∀ kind, Function.Injective (R.steps kind).val)
    (hlt : ∀ kind x, (R.steps kind).val x < Fintype.card (ZMod q))
    (res : Y → Option (Option (R.CoinTranscript Ds E)))
    (claimOf : Y → R.DirectCloseIdealClaim Ds)
    {I : Interaction (PermQuery (Block (ZMod q) rt cp)) (Block (ZMod q) rt cp) Y}
    {queries : ℕ} (run : Restores (answer σ) res S.withLog.game S.LogLegal [] queries [] I) :
    prob (answer σ) I (R.CoinExtractionFails lay C₀ ec bound res claimOf σ) ≤
      queries * ε + prob (answer σ) I (R.AnchoredExtractionFails lay C₀ ec bound res claimOf σ) :=
  (S.restores_le_add_on binds fits hval hlt res run
    (R.CoinExtractionFails lay C₀ ec bound res claimOf σ)).trans
    (add_le_add_right (Interaction.prob_mono _ _ fun _ _ both =>
      ⟨fun T hres => ⟨((both.1 _ hres).1 T rfl).1, ((both.1 _ hres).1 T rfl).2,
        (both.1 _ hres).2 T rfl⟩, both.2⟩) _)

/-- **The game half on one permutation, for the lift of any prover.** Let `S` be a setup's
data whose register binds on the permutation `σ` and whose draws fit `ε`, and take any
state-restoration prover of `S.game` with `n` restorations: no list, and no condition on its
positions. Its lift has `CoinExtractionFails` with probability at most `n · ε` plus the
probability of `AnchoredExtractionFails`, over the coins, on `σ` queried forwards and
backwards. No permutation is sampled, and nothing bounds the second term here. The events are
the lift's: its queries are the prover's with at most `2 · (n + 1)` root queries inserted. -/
theorem lifted_extraction_at {α : Type} {lay : ∀ kind, R.Layout kind}
    {C₀ : Code.LinearCode (ZMod q) (2 ^ ℓz) (2 ^ ν)}
    {ec : ((Fin ν → Bool) → Option K) → Option ((Fin ν → Bool) → K)}
    (bound : CircuitKind → ℕ) {ε : ℝ} {O : Block (ZMod q) rt cp → Block (ZMod q) rt cp}
    (S : R.DirectCloseCoin Ds Shown O E) {σ : Perm (Block (ZMod q) rt cp)}
    (binds : S.BindsOn σ) (fits : S.Fits ε)
    (hval : ∀ kind, Function.Injective (R.steps kind).val)
    (hlt : ∀ kind x, (R.steps kind).val x < Fintype.card (ZMod q))
    (har : ∀ kind, (R.steps kind).acc.digest ≤ rt)
    (hary : ∀ kind, 0 < (R.steps kind).acc.arity)
    (claimOf : α → R.DirectCloseIdealClaim Ds)
    {prover : Restorer (PermQuery (Block (ZMod q) rt cp)) (Block (ZMod q) rt cp) S.game α}
    {n : ℕ} (rounds : prover.Rounds n) :
    prob (answer σ) ((S.lift prover).erase [])
        (R.CoinExtractionFails lay C₀ ec bound Prod.snd (claimOf ∘ Prod.fst) σ) ≤
      n * ε + prob (answer σ) ((S.lift prover).erase [])
        (R.AnchoredExtractionFails lay C₀ ec bound Prod.snd (claimOf ∘ Prod.fst) σ) :=
  extraction_at_on bound S binds fits hval hlt Prod.snd (claimOf ∘ Prod.fst)
    (S.lift_restores har hary (answer σ) rounds)

/-- **Every prover on one permutation.** Let `S` be a setup on the permutation `σ` whose
draws fit `ε`, and take any state-restoration prover of `S.game` with `n` restorations. The
probability that the game accepts it with valid certificates (`CoinCertified`) is at most
`n · ε`, plus the probability of `AnchoredExtractionFails` for its lift, plus the probability
that the extractor succeeds on the lift's queries (`CoinExtracted`).

The extractor reads the queries of the lift: the prover's with at most `2 · (n + 1)` root
queries inserted. Nothing bounds the middle term here. -/
theorem every_prover_at {α : Type} {lay : ∀ kind, R.Layout kind}
    {C₀ : Code.LinearCode (ZMod q) (2 ^ ℓz) (2 ^ ν)}
    {ec : ((Fin ν → Bool) → Option K) → Option ((Fin ν → Bool) → K)}
    (bound : CircuitKind → ℕ) {ε : ℝ} {σ : Perm (Block (ZMod q) rt cp)}
    (S : R.DirectCloseCoin Ds Shown σ E) (fits : S.Fits ε)
    (hval : ∀ kind, Function.Injective (R.steps kind).val)
    (hlt : ∀ kind x, (R.steps kind).val x < Fintype.card (ZMod q))
    (har : ∀ kind, (R.steps kind).acc.digest ≤ rt)
    (hary : ∀ kind, 0 < (R.steps kind).acc.arity)
    (claimOf : α → R.DirectCloseIdealClaim Ds)
    {prover : Restorer (PermQuery (Block (ZMod q) rt cp)) (Block (ZMod q) rt cp) S.game α}
    {n : ℕ} (rounds : prover.Rounds n) :
    prob (answer σ) (prover.erase [])
        (fun _ y => R.CoinCertified Ds bound Prod.snd (claimOf ∘ Prod.fst) σ y) ≤
      n * ε +
        prob (answer σ) ((S.lift prover).erase [])
          (R.AnchoredExtractionFails lay C₀ ec bound Prod.snd (claimOf ∘ Prod.fst) σ) +
        prob (answer σ) ((S.lift prover).erase [])
          (R.CoinExtracted Ds lay C₀ ec bound Prod.snd (claimOf ∘ Prod.fst) σ) :=
  (S.lift_certified (answer σ) bound claimOf σ prover).trans
    ((Interaction.prob_mono _ _ fun _ _ certified => coinCertified_iff.mp certified).trans
      ((Interaction.prob_or_le _ _ _ _).trans (add_le_add_left
        (lifted_extraction_at bound S S.binds fits hval hlt har hary claimOf rounds) _)))

/-- **Every prover on one permutation, on the outputs with a property.** As
`every_prover_at`, for any property `P` of the prover's output: the probability that the game
accepts the prover with valid certificates and the output has `P` is at most `n · ε`, plus the
probability of `AnchoredExtractionFails` for its lift, plus the probability that the extractor
succeeds on the lift's queries and the output has `P`. -/
theorem every_prover_at_output {α : Type} {lay : ∀ kind, R.Layout kind}
    {C₀ : Code.LinearCode (ZMod q) (2 ^ ℓz) (2 ^ ν)}
    {ec : ((Fin ν → Bool) → Option K) → Option ((Fin ν → Bool) → K)}
    (bound : CircuitKind → ℕ) {ε : ℝ} {O : Block (ZMod q) rt cp → Block (ZMod q) rt cp}
    (S : R.DirectCloseCoin Ds Shown O E) {σ : Perm (Block (ZMod q) rt cp)}
    (binds : S.BindsOn σ) (fits : S.Fits ε)
    (hval : ∀ kind, Function.Injective (R.steps kind).val)
    (hlt : ∀ kind x, (R.steps kind).val x < Fintype.card (ZMod q))
    (har : ∀ kind, (R.steps kind).acc.digest ≤ rt)
    (hary : ∀ kind, 0 < (R.steps kind).acc.arity)
    (claimOf : α → R.DirectCloseIdealClaim Ds) (P : α → Prop)
    {prover : Restorer (PermQuery (Block (ZMod q) rt cp)) (Block (ZMod q) rt cp) S.game α}
    {n : ℕ} (rounds : prover.Rounds n) :
    prob (answer σ) (prover.erase [])
        (fun _ y => R.CoinCertified Ds bound Prod.snd (claimOf ∘ Prod.fst) σ y ∧ P y.1) ≤
      n * ε +
        prob (answer σ) ((S.lift prover).erase [])
          (R.AnchoredExtractionFails lay C₀ ec bound Prod.snd (claimOf ∘ Prod.fst) σ) +
        prob (answer σ) ((S.lift prover).erase [])
          (fun tr y => R.CoinExtracted Ds lay C₀ ec bound Prod.snd (claimOf ∘ Prod.fst) σ tr y ∧
            P y.1) := by
  have lifted := S.lift_le (answer σ) (fun a close _ => ((claimOf a).1 = close.claim ∧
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
        (lifted_extraction_at bound S binds fits hval hlt har hary claimOf rounds) _)
    rintro tr y ⟨T, result, ⟨claim, certs⟩, holds⟩
    have certified : R.CoinCertified Ds bound Prod.snd (claimOf ∘ Prod.fst) σ y :=
      ⟨T, result, claim, certs⟩
    rcases (coinCertified_iff (lay := lay) (C₀ := C₀) (ec := ec) (tr := tr)).mp
      certified with fails | extracted
    · exact Or.inl fails
    · exact Or.inr ⟨extracted, holds⟩

/-- **Every prover on one permutation, at a statement with no valid run.** Let `S` be a
setup's data whose register binds on the permutation `σ` and whose draws fit `ε`, and take any state-restoration prover of `S.game`
with `n` restorations. The probability that the game accepts it with valid certificates for a
claim that has no valid run of the application (`NoValidRun`) is at most `n · ε`, plus the
probability of `AnchoredExtractionFails` for its lift, plus the probability that the extractor returns a
collision of a fixed sponge on the lift's queries (`CoinCollisionExtracted`).

The event on the left is the prover's own and reads no query. Nothing here bounds the two
terms of the lift. -/
theorem every_prover_at_no_run {α : Type} {lay : ∀ kind, R.Layout kind}
    {C₀ : Code.LinearCode (ZMod q) (2 ^ ℓz) (2 ^ ν)}
    {ec : ((Fin ν → Bool) → Option K) → Option ((Fin ν → Bool) → K)}
    (bound : CircuitKind → ℕ) {ε : ℝ} {O : Block (ZMod q) rt cp → Block (ZMod q) rt cp}
    (S : R.DirectCloseCoin Ds Shown O E) {σ : Perm (Block (ZMod q) rt cp)}
    (binds : S.BindsOn σ) (fits : S.Fits ε)
    (hval : ∀ kind, Function.Injective (R.steps kind).val)
    (hlt : ∀ kind x, (R.steps kind).val x < Fintype.card (ZMod q))
    (har : ∀ kind, (R.steps kind).acc.digest ≤ rt)
    (hary : ∀ kind, 0 < (R.steps kind).acc.arity)
    (claimOf : α → R.DirectCloseIdealClaim Ds)
    {prover : Restorer (PermQuery (Block (ZMod q) rt cp)) (Block (ZMod q) rt cp) S.game α}
    {n : ℕ} (rounds : prover.Rounds n) :
    prob (answer σ) (prover.erase [])
        (fun _ y => R.CoinCertified Ds bound Prod.snd (claimOf ∘ Prod.fst) σ y ∧
          R.NoValidRun (claimOf y.1).1.statement) ≤
      n * ε +
        prob (answer σ) ((S.lift prover).erase [])
          (R.AnchoredExtractionFails lay C₀ ec bound Prod.snd (claimOf ∘ Prod.fst) σ) +
        prob (answer σ) ((S.lift prover).erase [])
          (R.CoinCollisionExtracted Ds lay C₀ ec bound Prod.snd (claimOf ∘ Prod.fst) σ) :=
  (every_prover_at_output bound S binds fits hval hlt har hary claimOf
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
    (bound : CircuitKind → ℕ) {ε : ℝ} {O : Block (ZMod q) rt cp → Block (ZMod q) rt cp}
    (S : R.DirectCloseCoin Ds Shown O E) {σ : Perm (Block (ZMod q) rt cp)}
    (binds : S.BindsOn σ) (fits : S.Fits ε)
    (hval : ∀ kind, Function.Injective (R.steps kind).val)
    (hlt : ∀ kind x, (R.steps kind).val x < Fintype.card (ZMod q))
    (har : ∀ kind, (R.steps kind).acc.digest ≤ rt)
    (hary : ∀ kind, 0 < (R.steps kind).acc.arity)
    (claimOf : α → R.DirectCloseIdealClaim Ds)
    {prover : Restorer (PermQuery (Block (ZMod q) rt cp)) (Block (ZMod q) rt cp) S.game α}
    {n : ℕ} (rounds : prover.Rounds n) :
    prob (answer σ) (prover.erase [])
        (fun _ y => R.CoinCertified Ds bound Prod.snd (claimOf ∘ Prod.fst) σ y ∧
          ∀ e, ¬ R.IdealValid (claimOf y.1).1.statement e) ≤
      n * ε +
        prob (answer σ) ((S.lift prover).erase [])
          (R.AnchoredExtractionFails lay C₀ ec bound Prod.snd (claimOf ∘ Prod.fst) σ) := by
  have bounded := every_prover_at_output (lay := lay) (C₀ := C₀) (ec := ec) bound S binds fits
    hval hlt har hary claimOf (fun a => ∀ e, ¬ R.IdealValid (claimOf a).1.statement e) rounds
  have never : prob (answer σ) ((S.lift prover).erase [])
      (fun tr y => R.CoinExtracted Ds lay C₀ ec bound Prod.snd (claimOf ∘ Prod.fst) σ tr y ∧
        ∀ e, ¬ R.IdealValid (claimOf y.1).1.statement e) ≤ 0 :=
    le_of_eq (Interaction.prob_eq_zero _ _ fun _ _ both => by
      obtain ⟨⟨T, -, -, -, valid⟩, invalid⟩ := both
      exact invalid _ valid)
  linarith

/-- **Every prover with at most `n` restorations lifts to a run with legal positions.**
`lift_preserves` for the prover padded to `n` restorations (`Restorer.padTo`), which is the
same experiment as the prover. -/
theorem lift_preserves_atMost {α : Type} {O : Block (ZMod q) rt cp → Block (ZMod q) rt cp}
    (S : R.DirectCloseCoin Ds Shown O E)
    (har : ∀ kind, (R.steps kind).acc.digest ≤ rt)
    (hary : ∀ kind, 0 < (R.steps kind).acc.arity)
    {prover : Restorer (PermQuery (Block (ZMod q) rt cp)) (Block (ZMod q) rt cp) S.game α}
    {m n : ℕ} (asks : prover.Asks m) (atMost : prover.AtMost n) :
    (S.lift (prover.padTo n)).Rounds n ∧ (S.lift (prover.padTo n)).Asks (m + 2 * (n + 1)) ∧
      ((S.lift (prover.padTo n)).erase []).QueryBound (m + 2 * (n + 1)) ∧
      ∀ O' : PermQuery (Block (ZMod q) rt cp) → Block (ZMod q) rt cp,
        Restores O' Prod.snd S.withLog.game S.LogLegal [] n []
            ((S.lift (prover.padTo n)).erase []) ∧
        ∀ W : α → R.CloseTranscript Ds E → SpotCoins Ds → Prop,
          prob O' (prover.erase [])
              (fun _ y => ∃ T, y.2 = some (some T) ∧ W y.1 T.close T.coins) ≤
            prob O' ((S.lift (prover.padTo n)).erase [])
              fun _ y => ∃ T, y.2 = some (some T) ∧ W y.1 T.close T.coins := by
  have lifted := S.lift_preserves har hary (Restorer.asks_padTo asks n)
    (Restorer.rounds_padTo atMost)
  rwa [Restorer.erase_padTo] at lifted

/-- **Every prover with at most `n` restorations, on one permutation.** `every_prover_at` for
the prover padded to `n` restorations. -/
theorem every_prover_atMost {α : Type} {lay : ∀ kind, R.Layout kind}
    {C₀ : Code.LinearCode (ZMod q) (2 ^ ℓz) (2 ^ ν)}
    {ec : ((Fin ν → Bool) → Option K) → Option ((Fin ν → Bool) → K)}
    (bound : CircuitKind → ℕ) {ε : ℝ} {σ : Perm (Block (ZMod q) rt cp)}
    (S : R.DirectCloseCoin Ds Shown σ E) (fits : S.Fits ε)
    (hval : ∀ kind, Function.Injective (R.steps kind).val)
    (hlt : ∀ kind x, (R.steps kind).val x < Fintype.card (ZMod q))
    (har : ∀ kind, (R.steps kind).acc.digest ≤ rt)
    (hary : ∀ kind, 0 < (R.steps kind).acc.arity)
    (claimOf : α → R.DirectCloseIdealClaim Ds)
    {prover : Restorer (PermQuery (Block (ZMod q) rt cp)) (Block (ZMod q) rt cp) S.game α}
    {n : ℕ} (atMost : prover.AtMost n) :
    prob (answer σ) (prover.erase [])
        (fun _ y => R.CoinCertified Ds bound Prod.snd (claimOf ∘ Prod.fst) σ y) ≤
      n * ε +
        prob (answer σ) ((S.lift (prover.padTo n)).erase [])
          (R.AnchoredExtractionFails lay C₀ ec bound Prod.snd (claimOf ∘ Prod.fst) σ) +
        prob (answer σ) ((S.lift (prover.padTo n)).erase [])
          (R.CoinExtracted Ds lay C₀ ec bound Prod.snd (claimOf ∘ Prod.fst) σ) := by
  have bounded := every_prover_at (lay := lay) (C₀ := C₀) (ec := ec) bound S
    fits hval hlt har hary claimOf (Restorer.rounds_padTo atMost)
  rwa [Restorer.erase_padTo] at bounded

/-- **Every prover with at most `n` restorations, at a statement with no valid run.**
`every_prover_at_no_run` for the prover padded to `n` restorations, at a setup on the
permutation. -/
theorem every_prover_no_run_atMost {α : Type} {lay : ∀ kind, R.Layout kind}
    {C₀ : Code.LinearCode (ZMod q) (2 ^ ℓz) (2 ^ ν)}
    {ec : ((Fin ν → Bool) → Option K) → Option ((Fin ν → Bool) → K)}
    (bound : CircuitKind → ℕ) {ε : ℝ} {σ : Perm (Block (ZMod q) rt cp)}
    (S : R.DirectCloseCoin Ds Shown σ E) (fits : S.Fits ε)
    (hval : ∀ kind, Function.Injective (R.steps kind).val)
    (hlt : ∀ kind x, (R.steps kind).val x < Fintype.card (ZMod q))
    (har : ∀ kind, (R.steps kind).acc.digest ≤ rt)
    (hary : ∀ kind, 0 < (R.steps kind).acc.arity)
    (claimOf : α → R.DirectCloseIdealClaim Ds)
    {prover : Restorer (PermQuery (Block (ZMod q) rt cp)) (Block (ZMod q) rt cp) S.game α}
    {n : ℕ} (atMost : prover.AtMost n) :
    prob (answer σ) (prover.erase [])
        (fun _ y => R.CoinCertified Ds bound Prod.snd (claimOf ∘ Prod.fst) σ y ∧
          R.NoValidRun (claimOf y.1).1.statement) ≤
      n * ε +
        prob (answer σ) ((S.lift (prover.padTo n)).erase [])
          (R.AnchoredExtractionFails lay C₀ ec bound Prod.snd (claimOf ∘ Prod.fst) σ) +
        prob (answer σ) ((S.lift (prover.padTo n)).erase [])
          (R.CoinCollisionExtracted Ds lay C₀ ec bound Prod.snd (claimOf ∘ Prod.fst) σ) := by
  have bounded := every_prover_at_no_run (lay := lay) (C₀ := C₀) (ec := ec)
    bound S S.binds fits hval hlt har hary claimOf (Restorer.rounds_padTo atMost)
  rwa [Restorer.erase_padTo] at bounded

/-- **Every run of the state-restoration experiment on one permutation.** Let `S` be a setup
on the permutation `σ` whose draws fit `ε`, and let the experiment `I`, of at most `m`
queries, be on `σ` a run of the state-restoration experiment of `S.game` with `n`
restorations (`Interaction.Plays`): the game without the list, and any prover.

Then some experiment `I'` of at most `m + 2 · (n + 1)` queries is on `σ` a run with `LogLegal`
positions of the game with the list, and the probability that the game accepts `I` with valid
certificates is at most `n · ε`, plus the probability of `AnchoredExtractionFails` for `I'`,
plus the probability that the extractor succeeds on the queries of `I'`. `I'` is the lift of
the prover read off the run of `I` on `σ`. -/
theorem every_run_at {lay : ∀ kind, R.Layout kind}
    {C₀ : Code.LinearCode (ZMod q) (2 ^ ℓz) (2 ^ ν)}
    {ec : ((Fin ν → Bool) → Option K) → Option ((Fin ν → Bool) → K)}
    (bound : CircuitKind → ℕ) {ε : ℝ} {σ : Perm (Block (ZMod q) rt cp)}
    (S : R.DirectCloseCoin Ds Shown σ E) (fits : S.Fits ε)
    (hval : ∀ kind, Function.Injective (R.steps kind).val)
    (hlt : ∀ kind x, (R.steps kind).val x < Fintype.card (ZMod q))
    (har : ∀ kind, (R.steps kind).acc.digest ≤ rt)
    (hary : ∀ kind, 0 < (R.steps kind).acc.arity)
    (res : Y → Option (Option (R.CoinTranscript Ds E)))
    (claimOf : Y → R.DirectCloseIdealClaim Ds)
    {I : Interaction (PermQuery (Block (ZMod q) rt cp)) (Block (ZMod q) rt cp) Y} {m n : ℕ}
    (hI : I.QueryBound m) (plays : Plays (answer σ) res I (restore S.game n [])) :
    ∃ I' : Interaction (PermQuery (Block (ZMod q) rt cp)) (Block (ZMod q) rt cp)
        (Y × Option (Option (R.CoinTranscript Ds E))),
      I'.QueryBound (m + 2 * (n + 1)) ∧
      Restores (answer σ) Prod.snd S.withLog.game S.LogLegal [] n [] I' ∧
      prob (answer σ) I (fun _ y => R.CoinCertified Ds bound res claimOf σ y) ≤
        n * ε +
          prob (answer σ) I'
            (R.AnchoredExtractionFails lay C₀ ec bound Prod.snd (claimOf ∘ Prod.fst) σ) +
          prob (answer σ) I'
            (R.CoinExtracted Ds lay C₀ ec bound Prod.snd (claimOf ∘ Prod.fst) σ) := by
  obtain ⟨prover, rounds, asks, same⟩ := plays.exists_restorer n [] (.restore n [])
  refine ⟨(S.lift prover).erase [], Restorer.asks_erase (S.lift_asks (asks m hI) rounds) [],
    S.lift_restores har hary (answer σ) rounds, ?_⟩
  have read := same fun _ a result => ∃ T, result = some (some T) ∧
    (claimOf a).1 = T.close.claim ∧ ∀ p, T.close.claim.proof = some p →
      (∀ kind, ((claimOf a).2 kind).length ≤ bound kind) ∧
      (∀ kind, ∀ C ∈ (claimOf a).2 kind, R.Verified σ kind C) ∧
      ∀ kind, chainDigest (R.expHash kind) (((claimOf a).2 kind).map R.stmt) =
        p.running.2.exp.get kind
  exact (le_of_eq read).trans
    (every_prover_at bound S fits hval hlt har hary claimOf rounds)

open Classical in
/-- **The composed bound over a uniform permutation, for the lift of any prover.** Let `S` be
one setup's data whose register binds on every permutation and whose draws fit `ε`, and take
any state-restoration prover of `S.game` with at most `m` queries and `n` restorations: no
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
    {O : Block (ZMod q) rt cp → Block (ZMod q) rt cp} (S : R.DirectCloseCoin Ds Shown O E)
    (binds : ∀ σ : Perm (Block (ZMod q) rt cp), S.BindsOn σ) (fits : S.Fits ε)
    (hval : ∀ kind, Function.Injective (R.steps kind).val)
    (hlt : ∀ kind x, (R.steps kind).val x < Fintype.card (ZMod q))
    (har : ∀ kind, (R.steps kind).acc.digest ≤ rt)
    (hary : ∀ kind, 0 < (R.steps kind).acc.arity)
    (claimOf : α → R.DirectCloseIdealClaim Ds)
    {prover : Restorer (PermQuery (Block (ZMod q) rt cp)) (Block (ZMod q) rt cp) S.game α}
    (asks : prover.Asks m) (rounds : prover.Rounds n) :
    share (fun σ : Perm (Block (ZMod q) rt cp) => answer σ) ((S.lift prover).erase [])
        (R.CoinExtractionFails lay C₀ ec bound Prod.snd (claimOf ∘ Prod.fst)) ≤ n * ε + δ :=
  (share_le_add (fun σ : Perm (Block (ZMod q) rt cp) => answer σ) _ _
    (R.AnchoredExtractionFails lay C₀ ec bound Prod.snd (claimOf ∘ Prod.fst))
    fun σ => lifted_extraction_at bound S (binds σ) fits hval hlt har hary claimOf rounds).trans
    (add_le_add_right (anchored_extraction_share_le bound ideal Prod.snd (claimOf ∘ Prod.fst) _
      (Restorer.asks_erase (S.lift_asks asks rounds) [])) _)

open Classical in
/-- **The composed bound over a uniform permutation, for every prover.** Let `S` be one
setup's data whose register binds on every permutation and whose draws fit `ε`, and take any
state-restoration prover of `S.game` with at most `m` queries and `n` restorations. The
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
    {O : Block (ZMod q) rt cp → Block (ZMod q) rt cp} (S : R.DirectCloseCoin Ds Shown O E)
    (binds : ∀ σ : Perm (Block (ZMod q) rt cp), S.BindsOn σ) (fits : S.Fits ε)
    (hval : ∀ kind, Function.Injective (R.steps kind).val)
    (hlt : ∀ kind x, (R.steps kind).val x < Fintype.card (ZMod q))
    (har : ∀ kind, (R.steps kind).acc.digest ≤ rt)
    (hary : ∀ kind, 0 < (R.steps kind).acc.arity)
    (claimOf : α → R.DirectCloseIdealClaim Ds)
    {prover : Restorer (PermQuery (Block (ZMod q) rt cp)) (Block (ZMod q) rt cp) S.game α}
    (asks : prover.Asks m) (rounds : prover.Rounds n) :
    share (fun σ : Perm (Block (ZMod q) rt cp) => answer σ) (prover.erase [])
        (fun σ _ y => R.CoinCertified Ds bound Prod.snd (claimOf ∘ Prod.fst) σ y) ≤
      n * ε + δ +
        share (fun σ : Perm (Block (ZMod q) rt cp) => answer σ) ((S.lift prover).erase [])
          (R.CoinExtracted Ds lay C₀ ec bound Prod.snd (claimOf ∘ Prod.fst)) := by
  have split := share_le_add_share (fun σ : Perm (Block (ZMod q) rt cp) => answer σ)
    (prover.erase []) ((S.lift prover).erase [])
    (fun σ _ y => R.CoinCertified Ds bound Prod.snd (claimOf ∘ Prod.fst) σ y)
    (R.CoinExtractionFails lay C₀ ec bound Prod.snd (claimOf ∘ Prod.fst))
    (R.CoinExtracted Ds lay C₀ ec bound Prod.snd (claimOf ∘ Prod.fst)) fun σ =>
      (S.lift_certified (answer σ) bound claimOf σ prover).trans
        ((Interaction.prob_mono _ _ fun _ _ certified => coinCertified_iff.mp certified).trans
          (Interaction.prob_or_le _ _ _ _))
  exact split.trans (add_le_add_left (composed_extraction_every bound ideal S binds fits hval
    hlt har hary claimOf asks rounds) _)

end DirectCloseCoin

section Knowledge

variable {Shown : Type} [Field E] [Fintype E] [DecidableEq E] [Algebra E K]
  {C₀ : Code.LinearCode (ZMod q) (2 ^ ℓz) (2 ^ ν)}
  {ec : ((Fin ν → Bool) → Option K) → Option ((Fin ν → Bool) → K)}
  {roots : Finset (Fin cp → ZMod q)}

/-- **Knowledge soundness of the game with drawn positions composed with the ideal direct
close, for the lift of any prover**, over the permutation and the coins. Let `S` be one
setup's data whose register binds on every permutation and whose draws fit `ε`. For any
state-restoration prover of `S.game` with at most `m` queries and `n` restorations, the lift
has `CoinExtractionFails` with probability at most `n · ε` plus `coinError` at
`m + 2 · (n + 1) + coinCloseCalls rt bound` queries.

No hypothesis restricts the prover: it carries no list and names any positions. The lift asks
the root queries and records the lists, and the bound pays its `2 · (n + 1)` queries. The
extractor reads the queries of the lift. The permutation is uniform (the ideal-permutation
model, ePrint 2025/536) and the register is idealised: `binds` asks that it binds on every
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
    {O : Block (ZMod q) rt cp → Block (ZMod q) rt cp} (S : R.DirectCloseCoin Ds Shown O E)
    (binds : ∀ σ : Perm (Block (ZMod q) rt cp), S.BindsOn σ) (fits : S.Fits ε)
    (claimOf : α → R.DirectCloseIdealClaim Ds)
    {prover : Restorer (PermQuery (Block (ZMod q) rt cp)) (Block (ZMod q) rt cp) S.game α}
    (asks : prover.Asks m) (rounds : prover.Rounds n) :
    share (fun σ : Perm (Block (ZMod q) rt cp) => answer σ) ((S.lift prover).erase [])
        (R.CoinExtractionFails lay C₀ ec bound Prod.snd (claimOf ∘ Prod.fst)) ≤
      n * ε + coinError R.steps rt roots err bound
        (m + 2 * (n + 1) + coinCloseCalls R.steps Ds rt bound) :=
  DirectCloseCoin.composed_extraction_every bound
    (fun _ hA => R.coinClose_knowledgeSound_trace sound ranged hsys hcap hq hstep hfl hfn hal
      han hfr had har haa hr hw hmid hA bound)
    S binds fits hval hlt har hary claimOf asks rounds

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
    {O : Block (ZMod q) rt cp → Block (ZMod q) rt cp} (S : R.DirectCloseCoin Ds Shown O E)
    (binds : ∀ σ : Perm (Block (ZMod q) rt cp), S.BindsOn σ) (fits : S.Fits ε)
    (claimOf : α → R.DirectCloseIdealClaim Ds)
    {prover : Restorer (PermQuery (Block (ZMod q) rt cp)) (Block (ZMod q) rt cp) S.game α}
    (asks : prover.Asks m) (rounds : prover.Rounds n) :
    share (fun σ : Perm (Block (ZMod q) rt cp) => answer σ) (prover.erase [])
        (fun σ _ y => R.CoinCertified Ds bound Prod.snd (claimOf ∘ Prod.fst) σ y) ≤
      n * ε + coinError R.steps rt roots err bound
          (m + 2 * (n + 1) + coinCloseCalls R.steps Ds rt bound) +
        share (fun σ : Perm (Block (ZMod q) rt cp) => answer σ) ((S.lift prover).erase [])
          (R.CoinExtracted Ds lay C₀ ec bound Prod.snd (claimOf ∘ Prod.fst)) :=
  DirectCloseCoin.composed_certified_every bound
    (fun _ hA => R.coinClose_knowledgeSound_trace sound ranged hsys hcap hq hstep hfl hfn hal
      han hfr had har haa hr hw hmid hA bound)
    S binds fits hval hlt har hary claimOf asks rounds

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
    {O : Block (ZMod q) rt cp → Block (ZMod q) rt cp} (S : R.DirectCloseCoin Ds Shown O E)
    (binds : ∀ σ : Perm (Block (ZMod q) rt cp), S.BindsOn σ) (fits : S.Fits ε)
    (claimOf : α → R.DirectCloseIdealClaim Ds)
    {prover : Restorer (PermQuery (Block (ZMod q) rt cp)) (Block (ZMod q) rt cp) S.game α}
    (asks : prover.Asks m) (atMost : prover.AtMost n) :
    share (fun σ : Perm (Block (ZMod q) rt cp) => answer σ)
        ((S.lift (prover.padTo n)).erase [])
        (R.CoinExtractionFails lay C₀ ec bound Prod.snd (claimOf ∘ Prod.fst)) ≤
      n * ε + coinError R.steps rt roots err bound
        (m + 2 * (n + 1) + coinCloseCalls R.steps Ds rt bound) :=
  coin_composed_knowledge_every sound ranged hsys hcap hq hstep hfl hfn hal han hfr had har
    haa hr hw hmid hary hval hlt bound S binds fits claimOf (Restorer.asks_padTo asks n)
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
    {O : Block (ZMod q) rt cp → Block (ZMod q) rt cp} (S : R.DirectCloseCoin Ds Shown O E)
    (binds : ∀ σ : Perm (Block (ZMod q) rt cp), S.BindsOn σ) (fits : S.Fits ε)
    (claimOf : α → R.DirectCloseIdealClaim Ds)
    {prover : Restorer (PermQuery (Block (ZMod q) rt cp)) (Block (ZMod q) rt cp) S.game α}
    (asks : prover.Asks m) (atMost : prover.AtMost n) :
    share (fun σ : Perm (Block (ZMod q) rt cp) => answer σ) (prover.erase [])
        (fun σ _ y => R.CoinCertified Ds bound Prod.snd (claimOf ∘ Prod.fst) σ y) ≤
      n * ε + coinError R.steps rt roots err bound
          (m + 2 * (n + 1) + coinCloseCalls R.steps Ds rt bound) +
        share (fun σ : Perm (Block (ZMod q) rt cp) => answer σ)
          ((S.lift (prover.padTo n)).erase [])
          (R.CoinExtracted Ds lay C₀ ec bound Prod.snd (claimOf ∘ Prod.fst)) := by
  have bounded := coin_certified_knowledge_every (lay := lay) sound ranged hsys hcap hq hstep
    hfl hfn hal han hfr had har haa hr hw hmid hary hval hlt bound S binds fits claimOf
    (Restorer.asks_padTo asks n) (Restorer.rounds_padTo atMost)
  rwa [Restorer.erase_padTo] at bounded

/-- **Opening knowledge for the lift of a state-restoration prover.** Each prover with Akita's
openings has a state-restoration prover of `S.game`, with at most `m` queries and `n`
restorations, whose lift has the event `Fails` with at least the real prover's probability,
less `εOpening`.

This is `OracleRestoreKnowledge` with no condition on positions: the experiment with ideal
openings is any prover of the game without the list. The event is read on the lift, because
`CoinExtractionFails` reads the queries and the lift adds the root queries. -/
def LiftedOpeningKnowledge {α Real : Type} {O : Block (ZMod q) rt cp → Block (ZMod q) rt cp}
    (S : R.DirectCloseCoin Ds Shown O E) (winsOf : Real → ℝ)
    (Fails : Perm (Block (ZMod q) rt cp) →
      List (PermQuery (Block (ZMod q) rt cp) × Block (ZMod q) rt cp) →
      α × Option (Option (R.CoinTranscript Ds E)) → Prop)
    (m n : ℕ) (εOpening : ℝ) : Prop :=
  ∀ real, ∃ prover :
      Restorer (PermQuery (Block (ZMod q) rt cp)) (Block (ZMod q) rt cp) S.game α,
    prover.Asks m ∧ prover.Rounds n ∧
      winsOf real ≤ share (fun σ : Perm (Block (ZMod q) rt cp) => answer σ)
        ((S.lift prover).erase []) Fails + εOpening

/-- **The same with Akita's openings, for every prover.** Under `LiftedOpeningKnowledge` for
the game `S.game` and the event `CoinExtractionFails`, with the error `εAkita`, each prover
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
    {O : Block (ZMod q) rt cp → Block (ZMod q) rt cp} (S : R.DirectCloseCoin Ds Shown O E)
    (binds : ∀ σ : Perm (Block (ZMod q) rt cp), S.BindsOn σ) (fits : S.Fits ε)
    (claimOf : α → R.DirectCloseIdealClaim Ds)
    {Real : Type} (winsOf : Real → ℝ) (εAkita : ℝ)
    (akita : LiftedOpeningKnowledge S winsOf
      (R.CoinExtractionFails lay C₀ ec bound Prod.snd (claimOf ∘ Prod.fst)) m n εAkita)
    (real : Real) :
    winsOf real ≤ n * ε + coinError R.steps rt roots err bound
      (m + 2 * (n + 1) + coinCloseCalls R.steps Ds rt bound) + εAkita := by
  obtain ⟨prover, asks, rounds, simulated⟩ := akita real
  exact simulated.trans (add_le_add_left
    (coin_composed_knowledge_every sound ranged hsys hcap hq hstep hfl hfn hal han hfr had har
      haa hr hw hmid hary hval hlt bound S binds fits claimOf asks rounds) _)

end Knowledge

end ProtogaLattice.Exec.IVC.LaneTwoSlotIVC.VariantR
