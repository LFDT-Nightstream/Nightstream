import ProtogaLattice.Proofs.IVC.Scheme.TwoSlotRDirectCloseCoinEvery
import ProtogaLattice.Proofs.Transcript.FiatShamir.PermutationBlocks
import tests.V1R.TwoSlotRDirectCloseAccLogged
import tests.Meta.AxiomAudit

/-!
# Variant R at its sizes: every prover past the first refresh, and the terms on Poseidon2

Decision record: `paper/decisions/DR-045-direct-close-compression.md`, section 12.

`tests/V1R/TwoSlotRDirectCloseAccSetup.lean` has the two halves of the bound for the setup
past the first refresh in two places: the game half for a run with legal positions at every
side gadget and block, and the extraction half at the ideal step circuits and a bounded
block. Here they are stated for one experiment at one instance, for every state-restoration
prover of the game without the list, on Poseidon2 as a permutation
(`Poseidon2.Pinned.fieldPermutation`, whose forward map is `Duplex.poseidonZ`).

* `RDirectCloseAccEveryFor`, `rDirectCloseAccEvery_of`: **both halves for the lift of any
  prover, and the prover's own event at a statement with no valid run of the application**,
  at layouts whose step circuits are sound.
* `V1RDirectCloseAccEvery`, `V1RDirectCloseAccEveryTen`: at the deployed words and tags and
  the ideal step circuits, with 9 and 10 children.
* `rAccSetup_honest_prover`, `HonestProverCertified`, `V1RDirectCloseAccEveryHonest`,
  `V1RDirectCloseAccEveryHonestTen`: **an honest prover of that game at that instance, with
  72 restorations, that the game accepts with valid certificates with probability 1.**

The terms. On Poseidon2 the lift of the prover has `CoinExtractionFails` with probability at
most `restorations / 2^119` plus the probability, on Poseidon2, of `AnchoredExtractionFails`
for that same experiment. Over a uniform permutation the lift has `AnchoredExtractionFails`
with probability at most `rCoinError`, below `2^−54`. The uniform half keeps the game's rows
on Poseidon2 and moves only the oracle and the event's σ-conjuncts to σ. It is not the
ideal-permutation version of the Poseidon2 experiment, which needs a setup on every σ. The
step between the halves, bounding the term on Poseidon2 by the share over a uniform
permutation, is not proved, and for a fixed permutation it does not hold for every
experiment: an experiment can have a collision of that permutation built in.

The prover. A prover has at most `n` restorations on every path (`Restorer.AtMost`), and the
lift is of the prover padded to `n` (`Restorer.padTo`), which is the same experiment. The
extractor reads the prover's queries with the root queries that the lift inserts, at most
`2 · (n + 1)` of them. The prover's own event reads no query: it is accepted with valid
certificates for a claim with no valid run of the application of the claim's steps less the
schedule's refresh steps (`NoValidRun`) with probability at most `n / 2^119`, plus the probability of `AnchoredExtractionFails` for the lift, plus the
probability that the extractor returns a collision of a fixed sponge on the lift's queries
(`CoinCollisionExtracted`). Neither term of the lift is bounded on Poseidon2. The step
circuits are the ideal ones.
-/

namespace ProtogaLattice.Tests.TwoSlotRDirectCloseAccEvery

open Finset Equiv ProtogaLattice ProtogaLattice.Math ProtogaLattice.Protocols
  ProtogaLattice.Protocols.IVC
  ProtogaLattice.Protocols.TwoSlot ProtogaLattice.Protocols.HashAccumulation
  ProtogaLattice.Protocols.HashAccumulation.CompiledStep ProtogaLattice.RoK
  ProtogaLattice.RoK.HashTree ProtogaLattice.Compression ProtogaLattice.Compression.Game
  ProtogaLattice.Exec
  ProtogaLattice.Exec.IVC ProtogaLattice.Exec.IVC.LaneTwoSlotIVC
  ProtogaLattice.Exec.IVC.LaneTwoSlotIVC.VariantR ProtogaLattice.Exec.Circuit
  ProtogaLattice.Exec.Circuit.TwoSlotStep ProtogaLattice.Tests.TwoSlotClosed
  ProtogaLattice.Tests.AccumulationCompiledV1 ProtogaLattice.Tests.CertTagsR
  ProtogaLattice.Tests.AccumulationCompiledR
  ProtogaLattice.Tests.AccumulationStepR
  ProtogaLattice.Tests.TwoSlotRInstance ProtogaLattice.Tests.TwoSlotRSteps
  ProtogaLattice.Tests.TwoSlotRRun ProtogaLattice.Tests.TwoSlotRIdeal
  ProtogaLattice.Tests.TwoSlotRTen ProtogaLattice.Tests.TwoSlotRIdealRun
  ProtogaLattice.Tests.TwoSlotRTransferPremises
  ProtogaLattice.Tests.TwoSlotRDirectClose ProtogaLattice.Tests.TwoSlotRDirectCloseTransfer
  ProtogaLattice.Tests.TwoSlotRDirectCloseCompression
  ProtogaLattice.Tests.TwoSlotRDirectCloseCompact
  ProtogaLattice.Tests.TwoSlotRDirectCloseCoin
  ProtogaLattice.Tests.TwoSlotRSharedLane ProtogaLattice.Tests.AccVerifierR
  ProtogaLattice.Tests.TwoSlotRDirectCloseSetup
  ProtogaLattice.Tests.TwoSlotRDirectCloseAccSetup
  ProtogaLattice.Tests.TwoSlotRDirectCloseAccHonest
  ProtogaLattice.Tests.TwoSlotRDirectCloseRun ProtogaLattice.Tests.TwoSlotRProverExplicit
  ProtogaLattice.Tests.TwoSlotRIdealTen
  ProtogaLattice.Compression.Game.Interaction ProtogaLattice.Exec.Poseidon2.Pinned
open ProtogaLattice.Params.TwoSlot (limit digitRange)

attribute [local instance] fact_nonSquare_v1 fact_towerNonSquare_v1 fact_five_lt_v1
attribute [local instance high] neZero_64
local notation "Q" => Params.v1Modulus

section Scheme

variable (children : ℕ) (hK : children + 1 < 2 ^ 32) (params : List ℕ) (seed : List UInt8)
  (circuits : Slots (LaneStepCircuit Q 64 6 20 21 4)) (B : Block Q 4) (T : V1Tags)
  (Ms : CircuitKind → SideGadget) (lays : Slots (LaneLayoutC 21 (2 ^ 20) 64))
  (words : Slots (List ℕ))

local notation "𝐑" => rScheme children hK params seed circuits B T Ms lays words
local notation "𝐆" => rFolds children hK params seed circuits B
local notation "𝐒" => rSystems children hK params seed circuits B T Ms lays words
local notation "𝐙" => rVerifierStep T

/-- **Both halves of the bound past the first refresh, for every prover, with the terms on
Poseidon2 named.** For variant R at its sizes with 134 positions a kind, the layouts `L`, a
shape, and the setup `rAccSetup`: take any state-restoration prover of the game without the
list, with at most `m` queries and at most `n` restorations (`Restorer.AtMost`),
`m + 2 · (n + 1) ≤ 2^64`, and a bound of at most `2^49` exported certificates a kind. Let `I`
be the lift of the prover padded to `n` restorations. It asks at most `m + 2 · (n + 1)`
queries, is on every oracle a run with `LogLegal` positions of the game with the list, and:

* **The prover and its lift.** On Poseidon2 the game accepts the prover with valid
  certificates (`CoinCertified`) at most as often as it accepts `I` with them.
* **The prover, at a statement with no valid run of the application.** On Poseidon2 the game
  accepts the prover with valid certificates for a claim of `k` steps with no valid run of the
  application of `k − restCount 64 base k` steps from `z_0` to `z_n` (`NoValidRun`) with
  probability at most `n / 2^119`, plus the probability of `AnchoredExtractionFails` for `I`, plus the
  probability that the extractor returns a collision of a fixed sponge on the queries of `I`
  (`CoinCollisionExtracted`). The event is the prover's own and reads no query.
* **The game half, on Poseidon2.** `I` has `CoinExtractionFails` with probability at most
  `n / 2^119` plus the probability of `AnchoredExtractionFails` for `I` on Poseidon2.
* **The extraction half, over a uniform permutation.** The same `I` has the event
  `AnchoredExtractionFails` with probability at most `rCoinError` at `m + 2 · (n + 1)` queries
  plus the ideal verifier's, and `rCoinError` there is below `2^−54`.

The uniform half keeps the game's rows on Poseidon2 and moves only the oracle and the event's
σ-conjuncts to σ. It is not the ideal-permutation version of the Poseidon2 experiment, which
needs a setup on every σ.

Two quantities on Poseidon2 are not bounded here: the probability of
`AnchoredExtractionFails` for `I`, and the probability of `CoinCollisionExtracted` for `I`,
which is that of producing a collision of a fixed Poseidon2 sponge. Poseidon2 is
`Poseidon2.Pinned.fieldPermutation`, queried forwards and backwards. -/
def RDirectCloseAccEveryFor {children : ℕ} {hK : children + 1 < 2 ^ 32}
    {params : List ℕ} {seed : List UInt8} {circuits : Slots (LaneStepCircuit Q 64 6 20 21 4)}
    {B : Block Q 4} {T : V1Tags} {Ms : CircuitKind → SideGadget}
    {lays : Slots (LaneLayoutC 21 (2 ^ 20) 64)} {words : Slots (List ℕ)}
    (L : ∀ kind, (rScheme children hK params seed circuits B T Ms lays words).Layout kind)
    (s : AccShape) : Prop :=
  let R := rScheme children hK params seed circuits B T Ms lays words
  let S := rAccSetup children hK params seed circuits B T Ms lays words params s
  ∀ (α : Type) (claimOf : α → R.DirectCloseIdealClaim (rSpot params))
    (prover : Restorer (PermQuery (RoK.Block (ZMod Q) 12 4)) (RoK.Block (ZMod Q) 12 4)
      S.game α) (m n : ℕ),
    prover.Asks m → prover.AtMost n → m + 2 * (n + 1) ≤ 2 ^ 64 →
    ∀ bound : CircuitKind → ℕ, (∀ kind, bound kind ≤ 2 ^ 49) →
      ((S.lift (prover.padTo n)).erase []).QueryBound (m + 2 * (n + 1)) ∧
      (∀ O' : PermQuery (RoK.Block (ZMod Q) 12 4) → RoK.Block (ZMod Q) 12 4,
        Restores O' Prod.snd S.withLog.game S.LogLegal [] n []
          ((S.lift (prover.padTo n)).erase [])) ∧
      prob (PermQuery.answer fieldPermutation) (prover.erase [])
          (fun _ y => R.CoinCertified (rSpot params) bound Prod.snd (claimOf ∘ Prod.fst)
            fieldPermutation y) ≤
        prob (PermQuery.answer fieldPermutation) ((S.lift (prover.padTo n)).erase [])
          (fun _ y => R.CoinCertified (rSpot params) bound Prod.snd (claimOf ∘ Prod.fst)
            fieldPermutation y) ∧
      prob (PermQuery.answer fieldPermutation) (prover.erase [])
          (fun _ y => R.CoinCertified (rSpot params) bound Prod.snd (claimOf ∘ Prod.fst)
            fieldPermutation y ∧ R.NoValidRun (claimOf y.1).1.statement) ≤
        n * (1 / 2 ^ 119) +
          prob (PermQuery.answer fieldPermutation) ((S.lift (prover.padTo n)).erase [])
            (R.AnchoredExtractionFails L rStepCode (rStepCorrector RField) bound Prod.snd
              (claimOf ∘ Prod.fst) fieldPermutation) +
          prob (PermQuery.answer fieldPermutation) ((S.lift (prover.padTo n)).erase [])
            (R.CoinCollisionExtracted (rSpot params) L rStepCode (rStepCorrector RField) bound
              Prod.snd (claimOf ∘ Prod.fst) fieldPermutation) ∧
      prob (PermQuery.answer fieldPermutation) ((S.lift (prover.padTo n)).erase [])
          (R.CoinExtractionFails L rStepCode (rStepCorrector RField) bound Prod.snd
            (claimOf ∘ Prod.fst) fieldPermutation) ≤
        n * (1 / 2 ^ 119) +
          prob (PermQuery.answer fieldPermutation) ((S.lift (prover.padTo n)).erase [])
            (R.AnchoredExtractionFails L rStepCode (rStepCorrector RField) bound Prod.snd
              (claimOf ∘ Prod.fst) fieldPermutation) ∧
      share (fun σ : Perm (RoK.Block (ZMod Q) 12 4) => PermQuery.answer σ)
          ((S.lift (prover.padTo n)).erase [])
          (R.AnchoredExtractionFails L rStepCode (rStepCorrector RField) bound Prod.snd
            (claimOf ∘ Prod.fst)) ≤
        ((rCoinError (bound .light) (bound .refresh)
          (m + 2 * (n + 1) + rCoinCalls 134 (bound .light) (bound .refresh)) : ℚ) : ℝ) ∧
      rCoinError (bound .light) (bound .refresh)
        (m + 2 * (n + 1) + rCoinCalls 134 (bound .light) (bound .refresh)) < 1 / 2 ^ 54

theorem rDirectCloseAccEvery_of (L : ∀ kind, (𝐑).Layout kind)
    (sound : ∀ kind, (𝐑).StepSound kind (L kind) fun _ _ => True)
    (ranged : ∀ kind, (𝐑).StepRanged kind (L kind)) (s : AccShape) :
    RDirectCloseAccEveryFor L s := by
  intro α claimOf prover m n asks atMost hn bound hb
  let S := rAccSetup children hK params seed circuits B T Ms lays words params s
  have hval : ∀ kind, Function.Injective ((𝐑).steps kind).val := fun _ => ZMod.val_injective Q
  have hlt : ∀ kind x, ((𝐑).steps kind).val x < Fintype.card (ZMod Q) := fun _ x => by
    rw [card_v1Field]
    exact ZMod.val_lt x
  have har : ∀ kind, ((𝐑).steps kind).acc.digest ≤ 12 := fun _ => by
    change 4 ≤ 12
    norm_num
  have hary : ∀ kind, 0 < ((𝐑).steps kind).acc.arity := fun _ => by
    change 0 < 3
    norm_num
  have fits := rAccSetup_fits children hK params seed circuits B T Ms lays words s
  have binds : S.BindsOn fieldPermutation := S.binds
  have rounds := Restorer.rounds_padTo atMost
  have preserved := S.lift_preserves har hary (Restorer.asks_padTo asks n) rounds
  have extraction := rDirectCloseAnchoredExtraction_of children hK params seed circuits B T Ms
    lays words params L sound ranged _ Prod.snd (claimOf ∘ Prod.fst) (m + 2 * (n + 1)) hn bound
    hb
  have certified := S.lift_certified (PermQuery.answer fieldPermutation) bound claimOf
    fieldPermutation (prover.padTo n)
  have noRun := DirectCloseCoin.every_prover_at_no_run (lay := L) (C₀ := rStepCode)
    (ec := rStepCorrector RField) bound S binds fits hval hlt har hary claimOf rounds
  rw [Restorer.erase_padTo] at certified noRun
  exact ⟨preserved.2.2.1, fun O' => (preserved.2.2.2 O').1, certified, noRun,
    DirectCloseCoin.lifted_extraction_at bound S binds fits hval hlt har hary claimOf rounds,
    extraction.1 _ preserved.2.2.1, extraction.2⟩

/-- **The ideal claim that the honest prover's output names**: the clear claim of the
transcript it outputs, or `claim` for no transcript, with the certificates `E`. -/
noncomputable def rHonestClaimOf (claim : (𝐑).DirectCloseClaim (rSpot params))
    (E : ∀ kind, List ((𝐑).Cert kind)) :
    Option ((𝐑).CoinTranscript (rSpot params) (Fq2 Q 2)) →
      (𝐑).DirectCloseIdealClaim (rSpot params) :=
  fun a => ((a.map fun t => t.close.claim).getD claim, E)

/-- The claim with the honest openings at any elements keeps the last running instance and
each accumulator that the claim holds. -/
theorem rRoutedCoinClaim_proof (l : CircuitKind → List (ZMod Q))
    (claim : (𝐑).DirectCloseClaim (rSpot params))
    {p : DirectCloseProof (𝐑).types (𝐑).shape (SpotOpenings (𝐑).steps (rSpot params))}
    (proof : claim.proof = some p) :
    ∃ p', (rRoutedCoinClaim children hK params seed circuits B T Ms lays words params l
        claim).proof = some p' ∧ p'.running = p.running ∧
      ∀ kind, p.close.acc kind ≠ none → p'.close.acc kind ≠ none := by
  obtain ⟨n, z0, zn, held⟩ := claim
  obtain rfl : held = some p := proof
  exact ⟨_, rfl, rfl, fun kind present absent => present (Option.map_eq_none_iff.mp absent)⟩

/-- **An honest state-restoration prover of the game without the list, past the first
refresh.** Take a claim that the clear final verifier accepts on Poseidon2 and that fits the
shape (`AccClaimFits`), and certificates within the bound that the compiled verifier accepts
on Poseidon2 and whose statements open the export digests of the claim's last running
instance. Some prover of `(rAccSetup …).game` with its positions as data asks no query and
has 72 restorations on every path, and on Poseidon2 queried forwards and backwards, with
probability 1, the game accepts it with valid certificates (`CoinCertified`) for the ideal
claim `rHonestClaimOf` of its output, which is a transcript whose clear claim is
`rRoutedCoinClaim` of the claim at the drawn elements. -/
theorem rAccSetup_honest_prover (s : AccShape) (claim : (𝐑).DirectCloseClaim (rSpot params))
    {p : DirectCloseProof (𝐑).types (𝐑).shape (SpotOpenings (𝐑).steps (rSpot params))}
    (proof : claim.proof = some p)
    (accepts : (𝐑).DirectCloseAccepts (rSpot params) (Duplex.poseidonZ Q) claim)
    (fits : AccClaimFits 𝐆 Ms lays words 𝐙 𝐒 Nat.one_pos 64 s.hosted claim)
    (bound : CircuitKind → ℕ) (E : ∀ kind, List ((𝐑).Cert kind))
    (short : ∀ kind, (E kind).length ≤ bound kind)
    (verified : ∀ kind, ∀ C ∈ E kind, (𝐑).Verified (Duplex.poseidonZ Q) kind C)
    (opens : ∀ kind, chainDigest ((𝐑).expHash kind) ((E kind).map (𝐑).stmt) =
      p.running.2.exp.get kind) :
    ∃ prover : Restorer (PermQuery (RoK.Block (ZMod Q) 12 4)) (RoK.Block (ZMod Q) 12 4)
        (rAccSetup children hK params seed circuits B T Ms lays words params s).game
        (Option ((𝐑).CoinTranscript (rSpot params) (Fq2 Q 2))),
      prover.Rounds 72 ∧ prover.Asks 0 ∧
        prob (PermQuery.answer fieldPermutation) (prover.erase [])
          (fun _ y => (𝐑).CoinCertified (rSpot params) bound Prod.snd
              (rHonestClaimOf children hK params seed circuits B T Ms lays words claim E ∘
                Prod.fst) fieldPermutation y ∧
            ∃ t, y.1 = some t ∧ t.close.claim = rRoutedCoinClaim children hK params seed
              circuits B T Ms lays words params t.coins.lists claim) = 1 := by
  have clears := accSetup_honest_clears 𝐆 Ms lays words 𝐙 𝐒 Nat.one_pos
    (rAccSizes children hK params seed circuits B T Ms lays words s)
    rfl (rCompiled_towerCoords _ _) (by norm_num) (rAcc_leaves_lt T) (rCompiled_accLeaves _ _)
    (fun _ => rfl)
    (fun kind => (rSharedLongest children hK params seed T circuits B Ms lays words kind).le)
    (algebraMap (ZMod Q) RField 2)
    (rCompactField children hK params seed T circuits B Ms lays words).1
    (rCompactField children hK params seed T circuits B Ms lays words).2.2
    rAccNodes_injective
    (fun P => rAccLane_inside children hK params seed circuits B T Ms lays words P)
    (by norm_num) (by norm_num)
    (rSharedTerms children hK params seed T circuits B Ms lays words) (Ds := rSpot params)
    (hq := rSpot_queries params) claim proof accepts fits
  have ensure := DirectCloseCoin.game_complete_coins
    (rAccSetup children hK params seed circuits B T Ms lays words params s)
    (rAccSetup_lossless children hK params seed circuits B T Ms lays words params s)
    (claim.steps, claim.z0, claim.zn,
      accEntries 𝐆 Ms lays words 𝐙 𝐒 Nat.one_pos (algebraMap (ZMod Q) RField 2) p.close,
      accWords 𝐆 Ms lays words 𝐙 𝐒 Nat.one_pos p.close)
    (fun t => t.close.claim = rRoutedCoinClaim children hK params seed circuits B T Ms lays
      words params t.coins.lists claim)
    fun x point => by
      obtain ⟨m, each⟩ := clears x point
      exact ⟨m, fun batch => ⟨(each batch).1, (each batch).2.1, (each batch).2.2⟩⟩
  obtain ⟨prover, rounds, asks, sure⟩ :=
    (rAccSetup children hK params seed circuits B T Ms lays words params s).honest_prover_within
      (rounds := 33) (fun _ => le_rfl) _ ensure
  refine ⟨prover, rounds, asks, le_antisymm (Interaction.prob_le_one _ _ _) ?_⟩
  rw [← sure (PermQuery.answer fieldPermutation)]
  refine Interaction.prob_mono _ _ ?_
  rintro _ ⟨a, result⟩ ⟨named, t, rfl, routed⟩
  refine ⟨⟨t, named, rfl, fun p' held => ?_⟩, t, rfl, routed⟩
  obtain ⟨p'', same, running, -⟩ := rRoutedCoinClaim_proof children hK params seed circuits B T
    Ms lays words t.coins.lists claim proof
  obtain rfl : p'' = p' := Option.some.inj (same.symm.trans (routed ▸ held))
  exact ⟨short, verified, fun kind => (opens kind).trans (by rw [running])⟩

end Scheme

/-- The statement of `V1RDirectCloseAccEvery` at a parameter list, a seed and any five tags. -/
def V1RDirectCloseAccEveryAt (params : List ℕ) (seed : List UInt8) (T : V1Tags) : Prop :=
  ∀ (circuits : Slots (LaneStepCircuit Q 64 6 20 21 4))
    (B : Block Q 4) (lays : Slots (LaneLayoutC 21 (2 ^ 20) 64))
    (words : Slots (List ℕ)) (s : AccShape), 120278 + B.rows.length ≤ 2 ^ 26 →
    RDirectCloseAccEveryFor
      (rIdealLayout 9 nine_children params seed circuits B T lays words) s

theorem v1RDirectCloseAccEveryAt (params : List ℕ) (seed : List UInt8) (T : V1Tags) :
    V1RDirectCloseAccEveryAt params seed T := fun circuits B lays words s _ =>
  rDirectCloseAccEvery_of 9 nine_children params seed circuits B T _ lays words _
    (fun kind => rIdealStep_sound 9 nine_children params seed circuits B T lays words
      (rIdeal_refresh params seed circuits B T).2 (by norm_num) (by omega) kind)
    (rIdealStep_ranged 9 nine_children params seed circuits B T lays words) s

/-- **Every prover past the first refresh, with the terms on Poseidon2 named, with 9
children.** At the deployed words and tags, the ideal step circuits of `V1RDirectCloseSound`,
the setup `rAccSetup` at those circuits' side gadgets, and a block whose rows from row 120,278
end within `2^26`: `RDirectCloseAccEveryFor` at the ideal layouts.

For any state-restoration prover of the game without the list with at most `n` restorations,
on Poseidon2: the game accepts the prover with valid certificates for a claim with no valid
run of the application (`NoValidRun`) with probability at most `n / 2^119`, plus the probability of `AnchoredExtractionFails`
for its lift, plus the probability that the extractor returns a collision of a fixed sponge
on the lift's queries. The lift has `CoinExtractionFails` with probability at most
`n / 2^119` plus that of `AnchoredExtractionFails`. Over a uniform permutation the lift has
`AnchoredExtractionFails` with probability at most `rCoinError`, below `2^−54`.

The uniform half keeps the game's rows on Poseidon2 and moves only the oracle and the event's
σ-conjuncts to σ. It is not the ideal-permutation version of the Poseidon2 experiment, which
needs a setup on every σ. The probabilities of `AnchoredExtractionFails` and of
`CoinCollisionExtracted` for the lift on Poseidon2 are not bounded. The step circuits are the
ideal ones. -/
def V1RDirectCloseAccEvery : Prop :=
  AtDeployed V1RDirectCloseAccEveryAt

theorem v1RDirectCloseAccEvery : V1RDirectCloseAccEvery := fun _ _ =>
  v1RDirectCloseAccEveryAt _ _ _

/-- The statement of `V1RDirectCloseAccEveryTen` at a parameter list, a seed and any five
tags. -/
def V1RDirectCloseAccEveryTenAt (params : List ℕ) (seed : List UInt8) (T : V1Tags) : Prop :=
  ∀ (circuits : Slots (LaneStepCircuit Q 64 6 20 21 4))
    (B : Block Q 4) (lays : Slots (LaneLayoutC 21 (2 ^ 20) 64))
    (words : Slots (List ℕ)) (s : AccShape), 120278 + B.rows.length ≤ 2 ^ 26 →
    RDirectCloseAccEveryFor
      (rIdealLayout 10 ten_children params seed circuits B T lays words) s

theorem v1RDirectCloseAccEveryTenAt (params : List ℕ) (seed : List UInt8) (T : V1Tags) :
    V1RDirectCloseAccEveryTenAt params seed T := fun circuits B lays words s _ =>
  rDirectCloseAccEvery_of 10 ten_children params seed circuits B T _ lays words _
    (fun kind => rIdealStep_sound 10 ten_children params seed circuits B T lays words
      (TwoSlotRIdealTen.rIdeal_refresh_ten params seed circuits B T).2 (by norm_num)
      (by omega) kind)
    (rIdealStep_ranged 10 ten_children params seed circuits B T lays words) s

/-- **The same with 10 children**, for a block whose rows from row 120,278 end within
`2^26`. -/
def V1RDirectCloseAccEveryTen : Prop :=
  AtDeployed V1RDirectCloseAccEveryTenAt

theorem v1RDirectCloseAccEveryTen : V1RDirectCloseAccEveryTen := fun _ _ =>
  v1RDirectCloseAccEveryTenAt _ _ _

/-! ## The honest prover at the bound's own experiment and instance -/

section Honest

variable (children : ℕ) (hK : children + 1 < 2 ^ 32) (params : List ℕ) (seed : List UInt8)
  (circuits : Slots (LaneStepCircuit Q 64 6 20 21 4)) (B : Block Q 4) (T : V1Tags)
  (lays : Slots (LaneLayoutC 21 (2 ^ 20) 64)) (words : Slots (List ℕ))

/-- **The game past the first refresh accepts an honest state-restoration prover with valid
certificates, on Poseidon2**, at the ideal step circuits' side gadgets, for the run `ωs` on
the schedule from `z0`, a shape and a bound on the exported certificates. There are an output type, a map from
outputs to ideal claims, a prover of `(rAccSetup …).game` with its positions as data, and a
number `m` of queries such that the prover has 72 restorations on every path, asks at most `m`
queries, `m + 2 · 73 ≤ 2^64`, and with probability 1 over the coins, on Poseidon2 queried
forwards and backwards,

* the game accepts the prover with valid certificates (`CoinCertified`) at the bound;
* the ideal claim of its output is of the run: its step count is the run's length, from `z0`
  to the run's last state, and its certificates are the honest prover's `rDirectExportsAt`
  on the lattice layouts `lat`;
* that claim has a final proof, which holds an accumulator of the light kind when the run
  has at least 66 steps and one of the refresh kind when it has more than 4,290. -/
def HonestProverCertified
    (lat : ∀ kind, (rSteps children hK params seed circuits B T
      (rIdealSides children params seed circuits B T) lays words).Layout kind)
    (z0 : (rSteps children hK params seed circuits B T
      (rIdealSides children params seed circuits B T) lays words).shape.State)
    (ωs : List (rSteps children hK params seed circuits B T
      (rIdealSides children params seed circuits B T) lays words).shape.Witness)
    (s : AccShape) (bound : CircuitKind → ℕ) : Prop :=
  let R := rScheme children hK params seed circuits B T
    (rIdealSides children params seed circuits B T) lays words
  let S := rAccSetup children hK params seed circuits B T
    (rIdealSides children params seed circuits B T) lays words params s
  ∃ (α : Type) (claimOf : α → R.DirectCloseIdealClaim (rSpot params))
    (prover : Restorer (PermQuery (RoK.Block (ZMod Q) 12 4)) (RoK.Block (ZMod Q) 12 4)
      S.game α) (m : ℕ),
    prover.Rounds 72 ∧ prover.Asks m ∧ m + 2 * 73 ≤ 2 ^ 64 ∧
      prob (PermQuery.answer fieldPermutation) (prover.erase [])
        (fun _ y => R.CoinCertified (rSpot params) bound Prod.snd (claimOf ∘ Prod.fst)
            fieldPermutation y ∧
          (claimOf y.1).1.steps = ωs.length ∧ (claimOf y.1).1.z0 = z0 ∧
          (claimOf y.1).1.zn = ωs.foldl R.scheme.step z0 ∧
          (claimOf y.1).2 = rDirectExportsAt children hK params seed circuits B T lays words
            (Duplex.poseidonZ Q) lat z0 ωs ∧
          ∃ p, (claimOf y.1).1.proof = some p ∧
            (66 ≤ ωs.length → p.close.acc .light ≠ none) ∧
            (4290 < ωs.length → p.close.acc .refresh ≠ none)) = 1

/-- **The honest prover of a run past its first refresh is accepted with valid certificates,
at the ideal side gadgets**: at any number of children whose honest bound fits its digits, on
the span layouts after the ideal refresh circuit's `rows` rows and `fin` columns, when that
circuit holds the rest block, for every block that fits the light circuit with its spans,
every run on the schedule of `1 ≤ n < q` steps, every shape that
hosts the run's accumulators and every bound that is at least each kind's number of refresh
folds. -/
theorem rAccSetup_honest_ideal (fitsK : limit children Params.TwoSlot.cap ≤ digitRange children)
    {rows fin : ℕ}
    (hrows : (rRows (rFolds children hK params seed circuits B .refresh)
      (rTags children params seed circuits B T)
      (rIdealSides children params seed circuits B T .refresh)).length = rows)
    (hend : rEnd (rFolds children hK params seed circuits B .refresh)
      (rTags children params seed circuits B T)
      (rIdealSides children params seed circuits B T .refresh) = fin)
    (rest : RRestFits rows fin) (spans : List Span)
    (fits : RStepFits (4 + 4 + 120270) 126071 B spans)
    (lat : ∀ kind, (rSteps children hK params seed circuits B T
      (rIdealSides children params seed circuits B T)
      (rSpanLays 126071 (1 + 4 + 4 + fin) spans) words).Layout kind)
    (z0 : (rSteps children hK params seed circuits B T
      (rIdealSides children params seed circuits B T)
      (rSpanLays 126071 (1 + 4 + 4 + fin) spans) words).shape.State)
    (ω : (rSteps children hK params seed circuits B T
      (rIdealSides children params seed circuits B T)
      (rSpanLays 126071 (1 + 4 + 4 + fin) spans) words).shape.Witness)
    (ωs : List (rSteps children hK params seed circuits B T
      (rIdealSides children params seed circuits B T)
      (rSpanLays 126071 (1 + 4 + 4 + fin) spans) words).shape.Witness)
    (valid : (rScheme children hK params seed circuits B T
      (rIdealSides children params seed circuits B T)
      (rSpanLays 126071 (1 + 4 + 4 + fin) spans) words).ScheduledRun base z0 (ω :: ωs))
    (short : (ω :: ωs).length < Q) (s : AccShape) (hosted : 1 ≤ s.hosted)
    (early : s.hosted = 1 → (ω :: ωs).length ≤ 4290) (bound : CircuitKind → ℕ)
    (hbound : ∀ kind, refreshCount 64 kind ((ω :: ωs).length - 1) ≤ bound kind) :
    HonestProverCertified children hK params seed circuits B T
      (rSpanLays 126071 (1 + 4 + 4 + fin) spans) words lat z0 (ω :: ωs) s bound := by
  have ideal := (rDirectIdealComplete_at children hK params seed circuits B T words params
    fitsK hrows hend rest spans fits (Duplex.poseidonZ Q) lat z0 (ω :: ωs) valid short bound
    hbound).1
  obtain ⟨p, proof, pending, rooted, absent, -, -, light, refresh⟩ :=
    rScheme_directAccWith children hK params seed circuits B T _
      (rSpanLays 126071 (1 + 4 + 4 + fin) spans) words params fitsK (Duplex.poseidonZ Q) lat _ _
      (fun kind C inp out binds within kindOf _ exported =>
        rIdealStep_complete_with children hK params seed circuits B T hrows hend rest spans
          words fits kind C inp out binds within kindOf (fun _ => trivial) exported)
      (rBaseCert_verified children hK params seed circuits B T _
        (rSpanLays 126071 (1 + 4 + 4 + fin) spans) words (Duplex.poseidonZ Q))
      z0 ω ωs valid short
  rw [← rProveDirectIdealAt] at proof
  unfold HonestProverCertified
  intro R S
  let claim : R.DirectCloseClaim (rSpot params) := ⟨(ω :: ωs).length, z0,
    (ω :: ωs).foldl R.scheme.step z0, rProveDirectIdealAt children hK params seed circuits B T
      (rSpanLays 126071 (1 + 4 + 4 + fin) spans) words params (Duplex.poseidonZ Q) lat z0
      (ω :: ωs)⟩
  have held : claim.proof = some p := proof
  obtain ⟨accepts, certs⟩ := (R.directCloseIdealAccepts_iff (Duplex.poseidonZ Q) bound _
    claim).mp ideal
  obtain ⟨within, verified, opens⟩ := certs p held
  have only : ∀ kind, ¬kindIndex kind < s.hosted → p.close.acc kind = none := fun kind far => by
    cases kind
    · exact absurd hosted far
    · exact absent (early (le_antisymm (Nat.not_lt.mp far) hosted))
  have fitsClaim : AccClaimFits (rFolds children hK params seed circuits B)
      (rIdealSides children params seed circuits B T)
      (rSpanLays 126071 (1 + 4 + 4 + fin) spans) words (rVerifierStep T)
      (rSystems children hK params seed circuits B T
        (rIdealSides children params seed circuits B T)
        (rSpanLays 126071 (1 + 4 + 4 + fin) spans) words)
      Nat.one_pos 64 s.hosted claim := fun p' eq => by
    obtain rfl : p = p' := Option.some.inj (held.symm.trans eq)
    exact ⟨pending, only, rooted⟩
  obtain ⟨prover, rounds, asks, sure⟩ := rAccSetup_honest_prover children hK params seed
    circuits B T (rIdealSides children params seed circuits B T)
    (rSpanLays 126071 (1 + 4 + 4 + fin) spans) words s claim held accepts fitsClaim bound
    (rDirectExportsAt children hK params seed circuits B T
      (rSpanLays 126071 (1 + 4 + 4 + fin) spans) words (Duplex.poseidonZ Q) lat z0 (ω :: ωs))
    within verified opens
  refine ⟨_, rHonestClaimOf children hK params seed circuits B T
      (rIdealSides children params seed circuits B T)
      (rSpanLays 126071 (1 + 4 + 4 + fin) spans) words claim
      (rDirectExportsAt children hK params seed circuits B T
        (rSpanLays 126071 (1 + 4 + 4 + fin) spans) words (Duplex.poseidonZ Q) lat z0 (ω :: ωs)),
    prover, 0, rounds, asks, by norm_num, le_antisymm (Interaction.prob_le_one _ _ _) ?_⟩
  rw [← sure]
  refine Interaction.prob_mono _ _ ?_
  rintro _ ⟨a, result⟩ ⟨certified, t, rfl, routed⟩
  obtain ⟨p', same, -, present⟩ := rRoutedCoinClaim_proof children hK params seed circuits B T
    (rIdealSides children params seed circuits B T)
    (rSpanLays 126071 (1 + 4 + 4 + fin) spans) words t.coins.lists claim held
  have named : (rHonestClaimOf children hK params seed circuits B T
      (rIdealSides children params seed circuits B T)
      (rSpanLays 126071 (1 + 4 + 4 + fin) spans) words claim
      (rDirectExportsAt children hK params seed circuits B T
        (rSpanLays 126071 (1 + 4 + 4 + fin) spans) words (Duplex.poseidonZ Q) lat z0 (ω :: ωs))
      (some t)).1 =
      rRoutedCoinClaim children hK params seed circuits B T
        (rIdealSides children params seed circuits B T)
        (rSpanLays 126071 (1 + 4 + 4 + fin) spans) words params t.coins.lists claim := routed
  refine ⟨certified, ?_, ?_, ?_, rfl, p', ?_, fun long => present _ (light long),
    fun long => present _ (refresh long)⟩
  · exact congrArg (·.steps) named
  · exact congrArg (·.z0) named
  · exact congrArg (·.zn) named
  · exact (congrArg (·.proof) named).trans same

end Honest

/-- The statement of `V1RDirectCloseAccEveryHonest` at a parameter list, a seed and any
five tags. -/
def V1RDirectCloseAccEveryHonestAt (params : List ℕ) (seed : List UInt8) (T : V1Tags) :
    Prop :=
  ∀ (circuits : Slots (LaneStepCircuit Q 64 6 20 21 4))
    (B : Block Q 4) (spans : List Span) (words : Slots (List ℕ)),
    RStepFits 120278 126071 B spans →
    let X := rSteps 9 nine_children params seed circuits B T
      (rIdealSides 9 params seed circuits B T) (rIdealLays spans) words
    let R := rScheme 9 nine_children params seed circuits B T
      (rIdealSides 9 params seed circuits B T) (rIdealLays spans) words
    ∀ (lat : ∀ kind, X.Layout kind) (z0 : X.shape.State) (ω : X.shape.Witness)
      (ωs : List X.shape.Witness), R.ScheduledRun base z0 (ω :: ωs) → (ω :: ωs).length < Q →
      ∀ s : AccShape, 1 ≤ s.hosted → (s.hosted = 1 → (ω :: ωs).length ≤ 4290) →
      ∀ bound : CircuitKind → ℕ,
        (∀ kind, refreshCount 64 kind ((ω :: ωs).length - 1) ≤ bound kind) →
        RDirectCloseAccEveryFor
            (rIdealLayout 9 nine_children params seed circuits B T (rIdealLays spans) words) s ∧
          HonestProverCertified 9 nine_children params seed circuits B T (rIdealLays spans) words
            lat z0 (ω :: ωs) s bound

theorem v1RDirectCloseAccEveryHonestAt (params : List ℕ) (seed : List UInt8) (T : V1Tags) :
    V1RDirectCloseAccEveryHonestAt params seed T :=
  fun circuits B spans words fits lat z0 ω ωs valid short s hosted early bound hbound =>
    ⟨v1RDirectCloseAccEveryAt params seed T circuits B _ words s fits.1,
      rAccSetup_honest_ideal 9 nine_children params seed circuits B T words Params.TwoSlot.fits_nine
        (rIdeal_refresh params seed circuits B T).2 (rIdeal_refresh params seed circuits B T).1
        rIdealRestFits spans fits lat z0 ω ωs valid short s hosted early bound
        hbound⟩

/-- **The bound for every prover and an honest prover that the game accepts, at one experiment
and one instance, with 9 children.** At the deployed words and tags, the ideal step circuits
of `V1RDirectCloseSound`, the setup `rAccSetup` at those circuits' side gadgets, a block that
fits the light circuit with its spans from row 120,278 and column 126,071, a run on the
schedule of `1 ≤ n < q` steps, whose refresh steps rest, a shape of the register that hosts the run's accumulators and a bound that
is at least each kind's number of refresh folds:

* `RDirectCloseAccEveryFor` holds at the ideal layouts on those span layouts: the bound for
  every state-restoration prover of the game without the list;
* `HonestProverCertified`: some prover of that same game, with 72 restorations and
  `m + 2 · 73 ≤ 2^64` for its `m` queries, is accepted with valid certificates
  (`CoinCertified`) with probability 1 on Poseidon2, for the claim of the run, whose final
  proof holds the accumulators of a run past its first refresh.

So the event that the bound is about has probability 1 at a prover within the bound's
hypotheses: the game's term there is `72 / 2^119`. The honest prover asks no query: its
positions and messages are computed from the run. A run on the schedule of every length
up to `65 · 2^49` exists at the reference block (`V1RDirectCloseIdealNonVacuous`), and the
honest run of a valid run of the application is one (`LaneTwoSlotIVC.scheduledRun_withRests`). -/
def V1RDirectCloseAccEveryHonest : Prop :=
  AtDeployed V1RDirectCloseAccEveryHonestAt

theorem v1RDirectCloseAccEveryHonest : V1RDirectCloseAccEveryHonest := fun _ _ =>
  v1RDirectCloseAccEveryHonestAt _ _ _

/-- The statement of `V1RDirectCloseAccEveryHonestTen` at a parameter list, a seed and any
five tags. -/
def V1RDirectCloseAccEveryHonestTenAt (params : List ℕ) (seed : List UInt8) (T : V1Tags) :
    Prop :=
  ∀ (circuits : Slots (LaneStepCircuit Q 64 6 20 21 4))
    (B : Block Q 4) (spans : List Span) (words : Slots (List ℕ)),
    RStepFits 120278 126071 B spans →
    let X := rSteps 10 ten_children params seed circuits B T
      (rIdealSides 10 params seed circuits B T) (rIdealLaysTen spans) words
    let R := rScheme 10 ten_children params seed circuits B T
      (rIdealSides 10 params seed circuits B T) (rIdealLaysTen spans) words
    ∀ (lat : ∀ kind, X.Layout kind) (z0 : X.shape.State) (ω : X.shape.Witness)
      (ωs : List X.shape.Witness), R.ScheduledRun base z0 (ω :: ωs) → (ω :: ωs).length < Q →
      ∀ s : AccShape, 1 ≤ s.hosted → (s.hosted = 1 → (ω :: ωs).length ≤ 4290) →
      ∀ bound : CircuitKind → ℕ,
        (∀ kind, refreshCount 64 kind ((ω :: ωs).length - 1) ≤ bound kind) →
        RDirectCloseAccEveryFor
            (rIdealLayout 10 ten_children params seed circuits B T (rIdealLaysTen spans) words) s ∧
          HonestProverCertified 10 ten_children params seed circuits B T (rIdealLaysTen spans) words
            lat z0 (ω :: ωs) s bound

theorem v1RDirectCloseAccEveryHonestTenAt (params : List ℕ) (seed : List UInt8) (T : V1Tags) :
    V1RDirectCloseAccEveryHonestTenAt params seed T :=
  fun circuits B spans words fits lat z0 ω ωs valid short s hosted early bound hbound =>
    ⟨v1RDirectCloseAccEveryTenAt params seed T circuits B _ words s fits.1,
      rAccSetup_honest_ideal 10 ten_children params seed circuits B T words Params.TwoSlot.fits_ten
        (rIdeal_refresh_ten params seed circuits B T).2
        (rIdeal_refresh_ten params seed circuits B T).1 rIdealRestFits_ten spans fits lat z0 ω ωs valid short s hosted early bound
        hbound⟩

/-- **The same with 10 children**, for a block that fits the light circuit from row 120,278 and
column 126,071. -/
def V1RDirectCloseAccEveryHonestTen : Prop :=
  AtDeployed V1RDirectCloseAccEveryHonestTenAt

theorem v1RDirectCloseAccEveryHonestTen : V1RDirectCloseAccEveryHonestTen := fun _ _ =>
  v1RDirectCloseAccEveryHonestTenAt _ _ _

end ProtogaLattice.Tests.TwoSlotRDirectCloseAccEvery

#audit_axioms ProtogaLattice.Tests.TwoSlotRDirectCloseAccEvery.rDirectCloseAccEvery_of
#audit_axioms ProtogaLattice.Tests.TwoSlotRDirectCloseAccEvery.v1RDirectCloseAccEveryAt
#audit_axioms ProtogaLattice.Tests.TwoSlotRDirectCloseAccEvery.v1RDirectCloseAccEvery
#audit_axioms ProtogaLattice.Tests.TwoSlotRDirectCloseAccEvery.v1RDirectCloseAccEveryTenAt
#audit_axioms ProtogaLattice.Tests.TwoSlotRDirectCloseAccEvery.v1RDirectCloseAccEveryTen
#audit_axioms ProtogaLattice.Compression.Game.Pos.node_map
#audit_axioms ProtogaLattice.Compression.Game.Pos.node_mapTo
#audit_axioms ProtogaLattice.Compression.Game.Restorer.asks_ask
#audit_axioms ProtogaLattice.Compression.Game.Restorer.asks_erase
#audit_axioms ProtogaLattice.Compression.Game.Restorer.asks_restoreAs
#audit_axioms ProtogaLattice.Compression.Game.Restorer.Asks.mono
#audit_axioms ProtogaLattice.Compression.Game.Restorer.erase_restoreAs
#audit_axioms ProtogaLattice.Compression.Game.Restorer.legalOn_ask
#audit_axioms ProtogaLattice.Compression.Game.Restorer.legalOn_true
#audit_axioms ProtogaLattice.Compression.Game.Restorer.plays
#audit_axioms ProtogaLattice.Compression.Game.Restorer.prob_done_le
#audit_axioms ProtogaLattice.Compression.Game.Restorer.prob_erase_ask
#audit_axioms ProtogaLattice.Compression.Game.Restorer.restores
#audit_axioms ProtogaLattice.Compression.Game.Restorer.restores_into
#audit_axioms ProtogaLattice.Compression.Game.Restorer.rounds_ask
#audit_axioms ProtogaLattice.Compression.Game.Restorer.rounds_restoreAs
#audit_axioms ProtogaLattice.Compression.Game.walk_map
#audit_axioms ProtogaLattice.Compression.Game.walk_mapTo
#audit_axioms ProtogaLattice.Exec.IVC.DirectFresh.compactMainGame_free
#audit_axioms ProtogaLattice.Exec.IVC.DirectFresh.compactMainGame_not_opens
#audit_axioms ProtogaLattice.Exec.IVC.DirectFresh.free_codedSumcheck_bind
#audit_axioms ProtogaLattice.Exec.IVC.DirectFresh.not_opens_draw_codedSumcheck
#audit_axioms ProtogaLattice.Exec.IVC.DirectFresh.not_opens_recv_codedSumcheck
#audit_axioms ProtogaLattice.Exec.IVC.DirectFresh.sharedGame_free
#audit_axioms ProtogaLattice.Exec.IVC.DirectFresh.sharedGame_not_opens
#audit_axioms ProtogaLattice.Exec.IVC.DirectFresh.sharedGame_not_opens_move
#audit_axioms ProtogaLattice.Exec.IVC.LaneTwoSlotIVC.VariantR.coin_certified_knowledge_every
#audit_axioms ProtogaLattice.Exec.IVC.LaneTwoSlotIVC.VariantR.coin_composed_knowledge_every
#audit_axioms ProtogaLattice.Exec.IVC.LaneTwoSlotIVC.VariantR.coin_composed_knowledge_real_every
#audit_axioms ProtogaLattice.Exec.IVC.LaneTwoSlotIVC.VariantR.coinCertified_iff
#audit_axioms ProtogaLattice.Exec.IVC.LaneTwoSlotIVC.VariantR.DirectCloseCoin.afterFirst_eq
#audit_axioms ProtogaLattice.Exec.IVC.LaneTwoSlotIVC.VariantR.DirectCloseCoin.afterFirst_opens
#audit_axioms ProtogaLattice.Exec.IVC.LaneTwoSlotIVC.VariantR.DirectCloseCoin.afterSpot_ends
#audit_axioms ProtogaLattice.Exec.IVC.LaneTwoSlotIVC.VariantR.DirectCloseCoin.afterSpot_free
#audit_axioms ProtogaLattice.Exec.IVC.LaneTwoSlotIVC.VariantR.DirectCloseCoin.argument_avoids_on
#audit_axioms ProtogaLattice.Exec.IVC.LaneTwoSlotIVC.VariantR.DirectCloseCoin.composed_certified_every
#audit_axioms ProtogaLattice.Exec.IVC.LaneTwoSlotIVC.VariantR.DirectCloseCoin.composed_extraction_every
#audit_axioms ProtogaLattice.Exec.IVC.LaneTwoSlotIVC.VariantR.DirectCloseCoin.Corresponds.cons
#audit_axioms ProtogaLattice.Exec.IVC.LaneTwoSlotIVC.VariantR.DirectCloseCoin.Corresponds.grow
#audit_axioms ProtogaLattice.Exec.IVC.LaneTwoSlotIVC.VariantR.DirectCloseCoin.every_prover_at
#audit_axioms ProtogaLattice.Exec.IVC.LaneTwoSlotIVC.VariantR.DirectCloseCoin.every_run_at
#audit_axioms ProtogaLattice.Exec.IVC.LaneTwoSlotIVC.VariantR.DirectCloseCoin.extraction_at_on
#audit_axioms ProtogaLattice.Exec.IVC.LaneTwoSlotIVC.VariantR.DirectCloseCoin.firstOf_liftPos
#audit_axioms ProtogaLattice.Exec.IVC.LaneTwoSlotIVC.VariantR.DirectCloseCoin.game_avoids_on
#audit_axioms ProtogaLattice.Exec.IVC.LaneTwoSlotIVC.VariantR.DirectCloseCoin.length_rootTouches
#audit_axioms ProtogaLattice.Exec.IVC.LaneTwoSlotIVC.VariantR.DirectCloseCoin.lift_asks
#audit_axioms ProtogaLattice.Exec.IVC.LaneTwoSlotIVC.VariantR.DirectCloseCoin.lift_certified
#audit_axioms ProtogaLattice.Exec.IVC.LaneTwoSlotIVC.VariantR.DirectCloseCoin.lift_le
#audit_axioms ProtogaLattice.Exec.IVC.LaneTwoSlotIVC.VariantR.DirectCloseCoin.lift_preserves
#audit_axioms ProtogaLattice.Exec.IVC.LaneTwoSlotIVC.VariantR.DirectCloseCoin.lift_restores
#audit_axioms ProtogaLattice.Exec.IVC.LaneTwoSlotIVC.VariantR.DirectCloseCoin.lift_rounds
#audit_axioms ProtogaLattice.Exec.IVC.LaneTwoSlotIVC.VariantR.DirectCloseCoin.lifted_extraction_at
#audit_axioms ProtogaLattice.Exec.IVC.LaneTwoSlotIVC.VariantR.DirectCloseCoin.liftFrom_asks
#audit_axioms ProtogaLattice.Exec.IVC.LaneTwoSlotIVC.VariantR.DirectCloseCoin.liftFrom_le
#audit_axioms ProtogaLattice.Exec.IVC.LaneTwoSlotIVC.VariantR.DirectCloseCoin.liftFrom_legalOn
#audit_axioms ProtogaLattice.Exec.IVC.LaneTwoSlotIVC.VariantR.DirectCloseCoin.liftFrom_rounds
#audit_axioms ProtogaLattice.Exec.IVC.LaneTwoSlotIVC.VariantR.DirectCloseCoin.liftRestore_asks
#audit_axioms ProtogaLattice.Exec.IVC.LaneTwoSlotIVC.VariantR.DirectCloseCoin.liftRestore_le
#audit_axioms ProtogaLattice.Exec.IVC.LaneTwoSlotIVC.VariantR.DirectCloseCoin.liftRestore_legalOn
#audit_axioms ProtogaLattice.Exec.IVC.LaneTwoSlotIVC.VariantR.DirectCloseCoin.liftRestore_rounds
#audit_axioms ProtogaLattice.Exec.IVC.LaneTwoSlotIVC.VariantR.DirectCloseCoin.logLegal_liftPos
#audit_axioms ProtogaLattice.Exec.IVC.LaneTwoSlotIVC.VariantR.DirectCloseCoin.prepare_asks
#audit_axioms ProtogaLattice.Exec.IVC.LaneTwoSlotIVC.VariantR.DirectCloseCoin.prepare_cases
#audit_axioms ProtogaLattice.Exec.IVC.LaneTwoSlotIVC.VariantR.DirectCloseCoin.prepare_legalOn
#audit_axioms ProtogaLattice.Exec.IVC.LaneTwoSlotIVC.VariantR.DirectCloseCoin.prepare_prob
#audit_axioms ProtogaLattice.Exec.IVC.LaneTwoSlotIVC.VariantR.DirectCloseCoin.prepare_rounds
#audit_axioms ProtogaLattice.Exec.IVC.LaneTwoSlotIVC.VariantR.DirectCloseCoin.restores_le_add_on
#audit_axioms ProtogaLattice.Exec.IVC.LaneTwoSlotIVC.VariantR.DirectCloseCoin.rootTouches_fixed
#audit_axioms ProtogaLattice.Exec.IVC.LaneTwoSlotIVC.VariantR.DirectCloseCoin.walk_liftPos
#audit_axioms ProtogaLattice.Exec.IVC.LaneTwoSlotIVC.VariantR.DirectCloseCoin.withLog_afterFirst_congr
#audit_axioms ProtogaLattice.Exec.IVC.LaneTwoSlotIVC.VariantR.DirectCloseCoin.withLog_afterSpot
#audit_axioms ProtogaLattice.Exec.IVC.LaneTwoSlotIVC.VariantR.share_le_add_share
#audit_axioms ProtogaLattice.Exec.Poseidon2.Pinned.coe_fieldPermutation
#audit_axioms ProtogaLattice.Exec.Poseidon2.Pinned.fieldPermutation_apply
#audit_axioms ProtogaLattice.Exec.Poseidon2.Pinned.poseidonZ_bijective
#audit_axioms ProtogaLattice.Protocols.HashAccumulation.CompiledStep.rootFixed_touch
#audit_axioms ProtogaLattice.Protocols.HashAccumulation.CompiledStep.RootFixed.append
#audit_axioms ProtogaLattice.Compression.Game.Drawn.log_back
#audit_axioms ProtogaLattice.Compression.Game.Drawn.log_unmap
#audit_axioms ProtogaLattice.Compression.Game.Drawn.prob_into_back
#audit_axioms ProtogaLattice.Compression.Game.Drawn.prob_into_le
#audit_axioms ProtogaLattice.Compression.Game.Drawn.prob_into_unmap
#audit_axioms ProtogaLattice.Compression.Game.Drawn.queryBound_into
#audit_axioms ProtogaLattice.Compression.Game.Ends.node
#audit_axioms ProtogaLattice.Compression.Game.free_bind
#audit_axioms ProtogaLattice.Compression.Game.Free.mono
#audit_axioms ProtogaLattice.Compression.Game.Free.node
#audit_axioms ProtogaLattice.Compression.Game.Interaction.Plays.exists_restorer
#audit_axioms ProtogaLattice.Compression.Game.map_bind
#audit_axioms ProtogaLattice.Compression.Game.map_congr_of_ends
#audit_axioms ProtogaLattice.Compression.Game.opens_bind
#audit_axioms ProtogaLattice.Compression.Game.Pos.node_leaf
#audit_axioms ProtogaLattice.Compression.Game.Restorer.asks_idles
#audit_axioms ProtogaLattice.Compression.Game.Restorer.asks_padTo
#audit_axioms ProtogaLattice.Compression.Game.Restorer.atMost_not_rounds
#audit_axioms ProtogaLattice.Compression.Game.Restorer.AtMost.exists_rounds
#audit_axioms ProtogaLattice.Compression.Game.Restorer.AtMost.padTo_exact
#audit_axioms ProtogaLattice.Compression.Game.Restorer.erase_idle
#audit_axioms ProtogaLattice.Compression.Game.Restorer.erase_idles
#audit_axioms ProtogaLattice.Compression.Game.Restorer.erase_padTo
#audit_axioms ProtogaLattice.Compression.Game.Restorer.exists_honest
#audit_axioms ProtogaLattice.Compression.Game.Restorer.exists_honest_below
#audit_axioms ProtogaLattice.Compression.Game.Restorer.rounds_idles
#audit_axioms ProtogaLattice.Compression.Game.Restorer.rounds_padTo
#audit_axioms ProtogaLattice.Compression.Game.Restorer.Rounds.atMost
#audit_axioms ProtogaLattice.Exec.IVC.LaneTwoSlotIVC.VariantR.coin_certified_knowledge_atMost
#audit_axioms ProtogaLattice.Exec.IVC.LaneTwoSlotIVC.VariantR.coin_composed_knowledge_atMost
#audit_axioms ProtogaLattice.Exec.IVC.LaneTwoSlotIVC.VariantR.CoinExtracted.collision
#audit_axioms ProtogaLattice.Exec.IVC.LaneTwoSlotIVC.VariantR.DirectCloseCoin.every_prover_at_invalid
#audit_axioms ProtogaLattice.Exec.IVC.LaneTwoSlotIVC.VariantR.DirectCloseCoin.every_prover_at_no_run
#audit_axioms ProtogaLattice.Exec.IVC.LaneTwoSlotIVC.VariantR.DirectCloseCoin.every_prover_at_output
#audit_axioms ProtogaLattice.Exec.IVC.LaneTwoSlotIVC.VariantR.DirectCloseCoin.every_prover_atMost
#audit_axioms ProtogaLattice.Exec.IVC.LaneTwoSlotIVC.VariantR.DirectCloseCoin.every_prover_no_run_atMost
#audit_axioms ProtogaLattice.Exec.IVC.LaneTwoSlotIVC.VariantR.DirectCloseCoin.game_drawsLe
#audit_axioms ProtogaLattice.Exec.IVC.LaneTwoSlotIVC.VariantR.DirectCloseCoin.honest_prover_within
#audit_axioms ProtogaLattice.Exec.IVC.LaneTwoSlotIVC.VariantR.DirectCloseCoin.lift_preserves_atMost
#audit_axioms ProtogaLattice.Tests.TwoSlotRDirectCloseAccEvery.rAccSetup_honest_ideal
#audit_axioms ProtogaLattice.Tests.TwoSlotRDirectCloseAccEvery.rAccSetup_honest_prover
#audit_axioms ProtogaLattice.Tests.TwoSlotRDirectCloseAccEvery.rRoutedCoinClaim_proof
#audit_axioms ProtogaLattice.Tests.TwoSlotRDirectCloseAccEvery.v1RDirectCloseAccEveryHonest
#audit_axioms ProtogaLattice.Tests.TwoSlotRDirectCloseAccEvery.v1RDirectCloseAccEveryHonestAt
#audit_axioms ProtogaLattice.Tests.TwoSlotRDirectCloseAccEvery.v1RDirectCloseAccEveryHonestTen
#audit_axioms ProtogaLattice.Tests.TwoSlotRDirectCloseAccEvery.v1RDirectCloseAccEveryHonestTenAt
