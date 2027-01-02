import ProtogaLattice.Proofs.IVC.Scheme.TwoSlotRDirectCloseSolvedEvery
import ProtogaLattice.Proofs.IVC.Scheme.TwoSlotRDirectCloseSolvedHonest
import tests.V1R.TwoSlotRDirectCloseAccEvery
import tests.V1R.TwoSlotRDirectCloseAlignedSolvedHonest
import tests.Meta.AxiomAudit

/-!
# Variant R at its sizes: every prover of the game of the register with every reduction of its
message, on an aligned map, and the terms on Poseidon2

Decision record: `paper/decisions/DR-051-final-proof-size-reduction.md`, section 19.

`tests/V1R/TwoSlotRDirectCloseAccEvery.lean` states both halves of the bound for every
state-restoration prover of the first register's game, on Poseidon2 as a permutation
(`Poseidon2.Pinned.fieldPermutation`). Here the same statement is for the game of
`rAlignedSolved`: the sum-check of degree 4 in two phases, the message that leaves out the
values its last check is affine in, and the main sum-check over two committed tables. The
lift is `DirectCloseCoin.Solved.lift`.

* `RAlignedSolvedEveryFor`, `rAlignedSolvedEvery_of`: **both halves for the lift of any
  prover, and the prover's own event at a statement with no valid run of the application**,
  at layouts whose step circuits are sound, on one aligned map.
* `V1RDirectCloseAlignedSolvedEvery`, `V1RDirectCloseAlignedSolvedEveryTen`: at the deployed
  words and tags and the ideal step circuits, on each of the three maps, with 9 and 10
  children.
* `rAlignedSolved_ensures`, `rAlignedSolved_honest_prover`, `rAlignedRoom_of`,
  `AlignedHonestProverCertified`, `rAlignedSolved_honest_ideal`,
  `V1RDirectCloseAlignedSolvedEveryHonest`, `V1RDirectCloseAlignedSolvedEveryHonestTen`: **an
  honest prover of that game at that instance, with 72 restorations, that the game accepts
  with valid certificates with probability 1.**

The terms are those of the first register's statement. On Poseidon2 the lift of the prover
has `CoinExtractionFails` with probability at most `restorations / 2^119` plus the
probability, on Poseidon2, of `AnchoredExtractionFails` for that same experiment. Over a
uniform permutation the lift has `AnchoredExtractionFails` with probability at most
`rCoinError`, below `2^−54`. The uniform half keeps the game's rows on Poseidon2 and moves
only the oracle and the event's σ-conjuncts to σ. The step between the halves is not proved,
and for a fixed permutation it does not hold for every experiment. Neither term of the lift
is bounded on Poseidon2. The step circuits are the ideal ones.
-/

namespace ProtogaLattice.Tests.TwoSlotRDirectCloseAlignedSolvedEvery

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
  ProtogaLattice.Tests.TwoSlotRDirectCloseAccEvery
  ProtogaLattice.Tests.TwoSlotRDirectCloseRun ProtogaLattice.Tests.TwoSlotRProverExplicit
  ProtogaLattice.Tests.TwoSlotRIdealTen
  ProtogaLattice.Tests.TwoSlotRDirectCloseCubed
  ProtogaLattice.Tests.TwoSlotRDirectCloseHidden
  ProtogaLattice.Tests.TwoSlotRDirectCloseHiddenCells
  ProtogaLattice.Tests.TwoSlotRCubeCount ProtogaLattice.Tests.TwoSlotRBlockFit
  ProtogaLattice.Tests.TwoSlotRDirectCloseHiddenShared
  ProtogaLattice.Tests.TwoSlotRDirectCloseAligned
  ProtogaLattice.Tests.TwoSlotRDirectCloseAlignedShared
  ProtogaLattice.Tests.TwoSlotRDirectCloseAlignedHonest
  ProtogaLattice.Tests.TwoSlotRDirectCloseAlignedSolved
  ProtogaLattice.Tests.TwoSlotRDirectCloseAlignedSolvedHonest
  ProtogaLattice.Tests.TwoSlotRDirectCloseHiddenSplit
  ProtogaLattice.Tests.TwoSlotRDirectCloseHiddenSolved
  ProtogaLattice.Exec.IVC.DirectFresh ProtogaLattice.Exec.IVC.DirectFresh.SharedLane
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

local notation "𝐗" => rSteps children hK params seed circuits B T Ms lays words
local notation "𝐑" => rScheme children hK params seed circuits B T Ms lays words
local notation "𝐆" => rFolds children hK params seed circuits B
local notation "𝐒" => rSystems children hK params seed circuits B T Ms lays words
local notation "𝐙" => rVerifierStep T

/-- **Both halves of the bound for every prover of the game of `rAlignedSolved`, with the
terms on Poseidon2 named.** For variant R at its sizes with 134 positions a kind, the layouts
`L`, a shape, an aligned map `bases`, any weights `cube` and `ycube`, and the register
`rAlignedSolved` on the setup `rAlignedSetup`: take any state-restoration prover of the
register's game without the list, with at most `m` queries and at most `n` restorations
(`Restorer.AtMost`), `m + 2 · (n + 1) ≤ 2^64`, and a bound of at most `2^49` exported
certificates a kind. Let `I` be the lift of the prover padded to `n` restorations
(`DirectCloseCoin.Solved.lift`). It asks at most `m + 2 · (n + 1)` queries, is on every oracle
a run with `LogLegal` positions of the register's game with the list, and:

* **The prover and its lift.** On Poseidon2 the game accepts the prover with valid
  certificates (`CoinCertified`) at most as often as it accepts `I` with them.
* **The prover, at a statement with no valid run of the application.** On Poseidon2 the game
  accepts the prover with valid certificates for a claim of `k` steps with no valid run of the
  application of `k − restCount 64 base k` steps from `z_0` to `z_n` (`NoValidRun`) with
  probability at most `n / 2^119`, plus the probability of `AnchoredExtractionFails` for `I`,
  plus the probability that the extractor returns a collision of a fixed sponge on the queries
  of `I` (`CoinCollisionExtracted`). The event is the prover's own and reads no query.
* **The game half, on Poseidon2.** `I` has `CoinExtractionFails` with probability at most
  `n / 2^119` plus the probability of `AnchoredExtractionFails` for `I` on Poseidon2.
* **The extraction half, over a uniform permutation.** The same `I` has the event
  `AnchoredExtractionFails` with probability at most `rCoinError` at `m + 2 · (n + 1)` queries
  plus the ideal verifier's, and `rCoinError` there is below `2^−54`.

The uniform half keeps the game's rows on Poseidon2 and moves only the oracle and the event's
σ-conjuncts to σ. It is not the ideal-permutation version of the Poseidon2 experiment, which
needs a register on every σ.

Two quantities on Poseidon2 are not bounded here: the probability of
`AnchoredExtractionFails` for `I`, and the probability of `CoinCollisionExtracted` for `I`,
which is that of producing a collision of a fixed Poseidon2 sponge. Poseidon2 is
`Poseidon2.Pinned.fieldPermutation`, queried forwards and backwards. The game's main
sum-check is over the two committed tables of the register; the commitments and the opening
argument are not part of this statement. -/
def RAlignedSolvedEveryFor {children : ℕ} {hK : children + 1 < 2 ^ 32}
    {params : List ℕ} {seed : List UInt8} {circuits : Slots (LaneStepCircuit Q 64 6 20 21 4)}
    {B : Block Q 4} {T : V1Tags} {Ms : CircuitKind → SideGadget}
    {lays : Slots (LaneLayoutC 21 (2 ^ 20) 64)} {words : Slots (List ℕ)}
    (L : ∀ kind, (rScheme children hK params seed circuits B T Ms lays words).Layout kind)
    (s : AccShape) {fbase tbase : ℕ} (bases : AlignedBases s.hosted fbase tbase)
    (cube : Fin 3 → ℕ → ℕ → Fq2 Q 2) (ycube : CircuitKind → Fin 2 → ℕ → ℕ → Fq2 Q 2) : Prop :=
  let R := rScheme children hK params seed circuits B T Ms lays words
  let D := rAlignedSolved children hK params seed circuits B T Ms lays words params s bases cube
    ycube
  ∀ (α : Type) (claimOf : α → R.DirectCloseIdealClaim (rSpot params))
    (prover : Restorer (PermQuery (RoK.Block (ZMod Q) 12 4)) (RoK.Block (ZMod Q) 12 4)
      D.game α) (m n : ℕ),
    prover.Asks m → prover.AtMost n → m + 2 * (n + 1) ≤ 2 ^ 64 →
    ∀ bound : CircuitKind → ℕ, (∀ kind, bound kind ≤ 2 ^ 49) →
      ((D.lift (prover.padTo n)).erase []).QueryBound (m + 2 * (n + 1)) ∧
      (∀ O' : PermQuery (RoK.Block (ZMod Q) 12 4) → RoK.Block (ZMod Q) 12 4,
        Restores O' Prod.snd D.withLog.game D.LogLegal [] n []
          ((D.lift (prover.padTo n)).erase [])) ∧
      prob (PermQuery.answer fieldPermutation) (prover.erase [])
          (fun _ y => R.CoinCertified (rSpot params) bound Prod.snd (claimOf ∘ Prod.fst)
            fieldPermutation y) ≤
        prob (PermQuery.answer fieldPermutation) ((D.lift (prover.padTo n)).erase [])
          (fun _ y => R.CoinCertified (rSpot params) bound Prod.snd (claimOf ∘ Prod.fst)
            fieldPermutation y) ∧
      prob (PermQuery.answer fieldPermutation) (prover.erase [])
          (fun _ y => R.CoinCertified (rSpot params) bound Prod.snd (claimOf ∘ Prod.fst)
            fieldPermutation y ∧ R.NoValidRun (claimOf y.1).1.statement) ≤
        n * (1 / 2 ^ 119) +
          prob (PermQuery.answer fieldPermutation) ((D.lift (prover.padTo n)).erase [])
            (R.AnchoredExtractionFails L rStepCode (rStepCorrector RField) bound Prod.snd
              (claimOf ∘ Prod.fst) fieldPermutation) +
          prob (PermQuery.answer fieldPermutation) ((D.lift (prover.padTo n)).erase [])
            (R.CoinCollisionExtracted (rSpot params) L rStepCode (rStepCorrector RField) bound
              Prod.snd (claimOf ∘ Prod.fst) fieldPermutation) ∧
      prob (PermQuery.answer fieldPermutation) ((D.lift (prover.padTo n)).erase [])
          (R.CoinExtractionFails L rStepCode (rStepCorrector RField) bound Prod.snd
            (claimOf ∘ Prod.fst) fieldPermutation) ≤
        n * (1 / 2 ^ 119) +
          prob (PermQuery.answer fieldPermutation) ((D.lift (prover.padTo n)).erase [])
            (R.AnchoredExtractionFails L rStepCode (rStepCorrector RField) bound Prod.snd
              (claimOf ∘ Prod.fst) fieldPermutation) ∧
      share (fun σ : Perm (RoK.Block (ZMod Q) 12 4) => PermQuery.answer σ)
          ((D.lift (prover.padTo n)).erase [])
          (R.AnchoredExtractionFails L rStepCode (rStepCorrector RField) bound Prod.snd
            (claimOf ∘ Prod.fst)) ≤
        ((rCoinError (bound .light) (bound .refresh)
          (m + 2 * (n + 1) + rCoinCalls 134 (bound .light) (bound .refresh)) : ℚ) : ℝ) ∧
      rCoinError (bound .light) (bound .refresh)
        (m + 2 * (n + 1) + rCoinCalls 134 (bound .light) (bound .refresh)) < 1 / 2 ^ 54

theorem rAlignedSolvedEvery_of (L : ∀ kind, (𝐑).Layout kind)
    (sound : ∀ kind, (𝐑).StepSound kind (L kind) fun _ _ => True)
    (ranged : ∀ kind, (𝐑).StepRanged kind (L kind)) (s : AccShape) {fbase tbase : ℕ}
    (bases : AlignedBases s.hosted fbase tbase) (cube : Fin 3 → ℕ → ℕ → Fq2 Q 2)
    (ycube : CircuitKind → Fin 2 → ℕ → ℕ → Fq2 Q 2) :
    RAlignedSolvedEveryFor L s bases cube ycube := by
  intro α claimOf prover m n asks atMost hn bound hb
  let D := rAlignedSolved children hK params seed circuits B T Ms lays words params s bases cube
    ycube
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
  have fits : D.split.base.Fits (1 / 2 ^ 119) :=
    rAlignedSolved_fits children hK params seed circuits B T Ms lays words s bases cube ycube
  have rounds := Restorer.rounds_padTo atMost
  have preserved := D.lift_preserves har hary (Restorer.asks_padTo asks n) rounds
  have extraction := rDirectCloseAnchoredExtraction_of children hK params seed circuits B T Ms
    lays words params L sound ranged _ Prod.snd (claimOf ∘ Prod.fst) (m + 2 * (n + 1)) hn bound
    hb
  have certified := D.lift_certified (PermQuery.answer fieldPermutation) bound claimOf
    fieldPermutation (prover.padTo n)
  have noRun := D.every_prover_at_no_run (lay := L) (C₀ := rStepCode)
    (ec := rStepCorrector RField) (σ := fieldPermutation) bound (fun _ _ opened => opened) fits
    hval hlt har hary claimOf rounds
  rw [Restorer.erase_padTo] at certified noRun
  exact ⟨preserved.2.2.1, fun O' => (preserved.2.2.2 O').1, certified, noRun,
    D.lifted_extraction_at (σ := fieldPermutation) bound (fun _ _ opened => opened) fits hval
      hlt har hary claimOf rounds,
    extraction.1 _ preserved.2.2.1, extraction.2⟩

/-- **The cubes end inside the table at any side gadgets**, when the light circuit has at most
`120,270 + b` rows with a seventh power, the refresh circuit at most `R`, and the count for
them ends inside the `2^29` cells. -/
theorem rAlignedRoom_of (tbase b R : ℕ) (light : sevenths ((𝐗).cs .light) ≤ 120270 + b)
    (refresh : sevenths ((𝐗).cs .refresh) ≤ R)
    (fits : tbase + 2 ^ 19 + (69 * (120270 + b) + 69 * R + 867294) ≤ 2 ^ 29) :
    AlignedRoom children hK params seed circuits B T Ms lays words tbase := by
  have count : Register.cubeCount (fun kind => (𝐗).cs kind) (fun _ => 64 + 1) rAccLaneRows ≤
      65 * (120270 + b) + 65 * R + 867294 := by
    unfold Register.cubeCount rAccLaneRows
    exact Nat.add_le_add_right (Nat.add_le_add (Nat.mul_le_mul_left _ light)
      (Nat.mul_le_mul_left _ refresh)) _
  unfold AlignedRoom
  omega

/-- **The prover of the game of `rAlignedSolved` can ensure an accepted transcript of a claim
that the clear final verifier accepts on Poseidon2 and that fits the shape** (`AccClaimFits`),
when the cubes end inside the table (`AlignedRoom`): the transcript's clear claim is
`rRoutedCoinClaim` of the claim at the drawn elements. The weights are `rAlignedCube` and
`rAlignedTowerCube`. No table is assumed. -/
theorem rAlignedSolved_ensures (tags : List ℕ) (s : AccShape) {fbase tbase : ℕ}
    (bases : AlignedBases s.hosted fbase tbase) (claim : (𝐑).DirectCloseClaim (rSpot tags))
    {p : DirectCloseProof (𝐑).types (𝐑).shape (SpotOpenings (𝐑).steps (rSpot tags))}
    (proof : claim.proof = some p)
    (accepts : (𝐑).DirectCloseAccepts (rSpot tags) (Duplex.poseidonZ Q) claim)
    (fits : AccClaimFits 𝐆 Ms lays words 𝐙 𝐒 Nat.one_pos 64 s.hosted claim)
    (room : AlignedRoom children hK params seed circuits B T Ms lays words tbase) :
    CanEnsure
      (rAlignedSolved children hK params seed circuits B T Ms lays words tags s bases
        (rAlignedCube children hK params seed circuits B T Ms lays words tbase)
        (rAlignedTowerCube children hK params seed circuits B T Ms lays words tbase)).game
      fun res => ∃ t, res = some t ∧ t.close.claim =
        rRoutedCoinClaim children hK params seed circuits B T Ms lays words tags t.coins.lists
          claim :=
  (hiddenSolved_moved_complete_on 𝐆 Ms lays words 𝐙 𝐒 Nat.one_pos
    (rAlignedAccSizes children hK params seed circuits B T Ms lays words s bases)
    (rAlignedHiddenSizes children hK params seed circuits B T Ms lays words s bases)
    (rAlignedTreeSizes bases)
    (rAlignedMap children hK params seed circuits B T Ms lays words s bases room)
    rfl (rCompiled_towerCoords _ _) (by norm_num) (rAcc_leaves_lt T) (rCompiled_accLeaves _ _)
    (fun _ => rfl)
    (fun kind => (rSharedLongest children hK params seed T circuits B Ms lays words kind).le)
    (algebraMap (ZMod Q) RField 2)
    (rCompactField children hK params seed T circuits B Ms lays words).1
    (rCompactField children hK params seed T circuits B Ms lays words).2.2
    (fun kind => (rSharedCubedLongest children hK params seed T circuits B Ms lays words kind).le)
    s.le rAccNodes_injective
    (fun P => (rHiddenLane_inside children hK params seed circuits B T Ms lays words P).1.le.trans
      (rHiddenLane_inside children hK params seed circuits B T Ms lays words P).2)
    (fun V => by
      refine le_of_le_of_eq ?_ (rHiddenLane_rows children hK params seed circuits B T Ms lays
        words (accPublic 𝐆 Ms lays words 𝐙 𝐒 Nat.one_pos 134 (rSpot tags) (rSpot_queries tags) V))
      change List.length (_ ++ _) ≤ _
      rw [List.length_append]
      exact Nat.add_le_add_left (accRows_length 𝐆 Ms lays words 𝐙 𝐒 Nat.one_pos 64 134
        (rSpot tags) (rSpot_queries tags) _ _ _ V) _)
    (by norm_num)
    (by
      have slots := bases.slots
      norm_num at slots ⊢
      omega)
    (rSharedTerms children hK params seed T circuits B Ms lays words) _ _
    (Duplex.poseidonZ Q) (.of rfl) claim proof accepts fits).mono
    fun _ ⟨t, e, claimed, _⟩ => ⟨t, e, claimed⟩

/-- **An honest state-restoration prover of the game of `rAlignedSolved` without the list.**
Take a claim that the clear final verifier accepts on Poseidon2 and that fits the shape
(`AccClaimFits`), on an aligned map whose cubes end inside the table (`AlignedRoom`), and
certificates within the bound that the compiled verifier accepts on Poseidon2 and whose
statements open the export digests of the claim's last running instance. Some prover of the
register's game with its positions as data asks no query and has 72 restorations on every
path, and on Poseidon2 queried forwards and backwards, with probability 1, the game accepts
it with valid certificates (`CoinCertified`) for the ideal claim `rHonestClaimOf` of its
output, which is a transcript whose clear claim is `rRoutedCoinClaim` of the claim at the
drawn elements. -/
theorem rAlignedSolved_honest_prover (s : AccShape) {fbase tbase : ℕ}
    (bases : AlignedBases s.hosted fbase tbase) (claim : (𝐑).DirectCloseClaim (rSpot params))
    {p : DirectCloseProof (𝐑).types (𝐑).shape (SpotOpenings (𝐑).steps (rSpot params))}
    (proof : claim.proof = some p)
    (accepts : (𝐑).DirectCloseAccepts (rSpot params) (Duplex.poseidonZ Q) claim)
    (fits : AccClaimFits 𝐆 Ms lays words 𝐙 𝐒 Nat.one_pos 64 s.hosted claim)
    (room : AlignedRoom children hK params seed circuits B T Ms lays words tbase)
    (bound : CircuitKind → ℕ) (E : ∀ kind, List ((𝐑).Cert kind))
    (short : ∀ kind, (E kind).length ≤ bound kind)
    (verified : ∀ kind, ∀ C ∈ E kind, (𝐑).Verified (Duplex.poseidonZ Q) kind C)
    (opens : ∀ kind, chainDigest ((𝐑).expHash kind) ((E kind).map (𝐑).stmt) =
      p.running.2.exp.get kind) :
    ∃ prover : Restorer (PermQuery (RoK.Block (ZMod Q) 12 4)) (RoK.Block (ZMod Q) 12 4)
        (rAlignedSolved children hK params seed circuits B T Ms lays words params s bases
          (rAlignedCube children hK params seed circuits B T Ms lays words tbase)
          (rAlignedTowerCube children hK params seed circuits B T Ms lays words tbase)).game
        (Option ((𝐑).CoinTranscript (rSpot params) (Fq2 Q 2))),
      prover.Rounds 72 ∧ prover.Asks 0 ∧
        prob (PermQuery.answer fieldPermutation) (prover.erase [])
          (fun _ y => (𝐑).CoinCertified (rSpot params) bound Prod.snd
              (rHonestClaimOf children hK params seed circuits B T Ms lays words claim E ∘
                Prod.fst) fieldPermutation y ∧
            ∃ t, y.1 = some t ∧ t.close.claim = rRoutedCoinClaim children hK params seed
              circuits B T Ms lays words params t.coins.lists claim) = 1 := by
  obtain ⟨prover, rounds, asks, sure⟩ :=
    (rAlignedSolved children hK params seed circuits B T Ms lays words params s bases
      (rAlignedCube children hK params seed circuits B T Ms lays words tbase)
      (rAlignedTowerCube children hK params seed circuits B T Ms lays words
        tbase)).honest_prover_within (rounds := 33) (fun _ => le_rfl) _
      (rAlignedSolved_ensures children hK params seed circuits B T Ms lays words params s bases
        claim proof accepts fits room)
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

/-- The statement of `V1RDirectCloseAlignedSolvedEvery` on one map, at a parameter list, a
seed and any five tags: the map's bases `fbase` and `tbase` for the shapes that `hosts`
allows, at `children` children with the ideal layouts `L` of those children. -/
def RAlignedSolvedEveryAt (fbase tbase : ℕ) (hosts : AccShape → Prop)
    (bases : ∀ s, hosts s → AlignedBases s.hosted fbase tbase) (children : ℕ)
    (hK : children + 1 < 2 ^ 32) (params : List ℕ) (seed : List UInt8) (T : V1Tags) : Prop :=
  ∀ (circuits : Slots (LaneStepCircuit Q 64 6 20 21 4))
    (B : Block Q 4) (lays : Slots (LaneLayoutC 21 (2 ^ 20) 64))
    (words : Slots (List ℕ)) (s : AccShape) (host : hosts s) (cube : Fin 3 → ℕ → ℕ → Fq2 Q 2)
    (ycube : CircuitKind → Fin 2 → ℕ → ℕ → Fq2 Q 2), 120278 + B.rows.length ≤ 2 ^ 26 →
    RAlignedSolvedEveryFor
      (rIdealLayout children hK params seed circuits B T lays words) s (bases s host) cube ycube

theorem rAlignedSolvedEveryAt_nine (fbase tbase : ℕ) (hosts : AccShape → Prop)
    (bases : ∀ s, hosts s → AlignedBases s.hosted fbase tbase) (params : List ℕ)
    (seed : List UInt8) (T : V1Tags) :
    RAlignedSolvedEveryAt fbase tbase hosts bases 9 nine_children params seed T :=
  fun circuits B lays words s host cube ycube _ =>
    rAlignedSolvedEvery_of 9 nine_children params seed circuits B T _ lays words _
      (fun kind => rIdealStep_sound 9 nine_children params seed circuits B T lays words
        (rIdeal_refresh params seed circuits B T).2 (by norm_num) (by omega) kind)
      (rIdealStep_ranged 9 nine_children params seed circuits B T lays words) s (bases s host)
      cube ycube

theorem rAlignedSolvedEveryAt_ten (fbase tbase : ℕ) (hosts : AccShape → Prop)
    (bases : ∀ s, hosts s → AlignedBases s.hosted fbase tbase) (params : List ℕ)
    (seed : List UInt8) (T : V1Tags) :
    RAlignedSolvedEveryAt fbase tbase hosts bases 10 ten_children params seed T :=
  fun circuits B lays words s host cube ycube _ =>
    rAlignedSolvedEvery_of 10 ten_children params seed circuits B T _ lays words _
      (fun kind => rIdealStep_sound 10 ten_children params seed circuits B T lays words
        (TwoSlotRIdealTen.rIdeal_refresh_ten params seed circuits B T).2 (by norm_num)
        (by omega) kind)
      (rIdealStep_ranged 10 ten_children params seed circuits B T lays words) s (bases s host)
      cube ycube

/-- **Every prover of the game of `rAlignedSolved` on each aligned map, with the terms on
Poseidon2 named, with 9 children.** At the deployed words and tags, the ideal step circuits of
`V1RDirectCloseSound`, the register `rAlignedSolved` at those circuits' side gadgets with any
weights, and a block whose rows from row 120,278 end within `2^26`: `RAlignedSolvedEveryFor`
at the ideal layouts,

* on the map with one aligned block of `2^26` cells from `160 · 2^21`, at every shape;
* on the map with two aligned blocks of `2^25` cells from `144 · 2^21`, at every shape;
* on the map with one aligned block of `2^25` cells from `144 · 2^21`, at a shape with one
  accumulator.

For any state-restoration prover of the register's game without the list with at most `n`
restorations, on Poseidon2: the game accepts the prover with valid certificates for a claim
with no valid run of the application (`NoValidRun`) with probability at most `n / 2^119`,
plus the probability of `AnchoredExtractionFails` for its lift, plus the probability that the
extractor returns a collision of a fixed sponge on the lift's queries. The lift has
`CoinExtractionFails` with probability at most `n / 2^119` plus that of
`AnchoredExtractionFails`. Over a uniform permutation the lift has `AnchoredExtractionFails`
with probability at most `rCoinError`, below `2^−54`.

The uniform half keeps the game's rows on Poseidon2 and moves only the oracle and the event's
σ-conjuncts to σ. The probabilities of `AnchoredExtractionFails` and of
`CoinCollisionExtracted` for the lift on Poseidon2 are not bounded. The step circuits are the
ideal ones. The commitments and the opening argument of the two tables are not part of this
statement. -/
def V1RDirectCloseAlignedSolvedEvery : Prop :=
  AtDeployed (RAlignedSolvedEveryAt (160 * 2 ^ 21) (192 * 2 ^ 21) (fun _ => True)
      (fun s _ => bothBlockBases s) 9 nine_children) ∧
    AtDeployed (RAlignedSolvedEveryAt (144 * 2 ^ 21) (176 * 2 ^ 21) (fun _ => True)
      (fun s _ => bothTablesBases s) 9 nine_children) ∧
    AtDeployed (RAlignedSolvedEveryAt (144 * 2 ^ 21) (160 * 2 ^ 21) (fun s => s.hosted ≤ 1)
      oneBlockBases 9 nine_children)

theorem v1RDirectCloseAlignedSolvedEvery : V1RDirectCloseAlignedSolvedEvery :=
  ⟨fun _ _ => rAlignedSolvedEveryAt_nine _ _ _ _ _ _ _,
    fun _ _ => rAlignedSolvedEveryAt_nine _ _ _ _ _ _ _,
    fun _ _ => rAlignedSolvedEveryAt_nine _ _ _ _ _ _ _⟩

/-- **The same with 10 children.** -/
def V1RDirectCloseAlignedSolvedEveryTen : Prop :=
  AtDeployed (RAlignedSolvedEveryAt (160 * 2 ^ 21) (192 * 2 ^ 21) (fun _ => True)
      (fun s _ => bothBlockBases s) 10 ten_children) ∧
    AtDeployed (RAlignedSolvedEveryAt (144 * 2 ^ 21) (176 * 2 ^ 21) (fun _ => True)
      (fun s _ => bothTablesBases s) 10 ten_children) ∧
    AtDeployed (RAlignedSolvedEveryAt (144 * 2 ^ 21) (160 * 2 ^ 21) (fun s => s.hosted ≤ 1)
      oneBlockBases 10 ten_children)

theorem v1RDirectCloseAlignedSolvedEveryTen : V1RDirectCloseAlignedSolvedEveryTen :=
  ⟨fun _ _ => rAlignedSolvedEveryAt_ten _ _ _ _ _ _ _,
    fun _ _ => rAlignedSolvedEveryAt_ten _ _ _ _ _ _ _,
    fun _ _ => rAlignedSolvedEveryAt_ten _ _ _ _ _ _ _⟩

/-! ## The honest prover at the bound's own experiment and instance -/

section Honest

variable (children : ℕ) (hK : children + 1 < 2 ^ 32) (params : List ℕ) (seed : List UInt8)
  (circuits : Slots (LaneStepCircuit Q 64 6 20 21 4)) (B : Block Q 4) (T : V1Tags)
  (lays : Slots (LaneLayoutC 21 (2 ^ 20) 64)) (words : Slots (List ℕ))

/-- **The game of `rAlignedSolved` accepts an honest state-restoration prover with valid
certificates, on Poseidon2**, at the ideal step circuits' side gadgets, for the run `ωs` on
the schedule from `z0`, a shape, an aligned map and a bound on the exported certificates. The
weights are `rAlignedCube` and `rAlignedTowerCube`. There are an output type, a map from
outputs to ideal claims, a prover of the register's game with its positions as data, and a
number `m` of queries such that the prover has 72 restorations on every path, asks at most `m`
queries, `m + 2 · 73 ≤ 2^64`, and with probability 1 over the coins, on Poseidon2 queried
forwards and backwards,

* the game accepts the prover with valid certificates (`CoinCertified`) at the bound;
* the ideal claim of its output is of the run: its step count is the run's length, from `z0`
  to the run's last state, and its certificates are the honest prover's `rDirectExportsAt`
  on the lattice layouts `lat`;
* that claim has a final proof, which holds an accumulator of the light kind when the run
  has at least 66 steps and one of the refresh kind when it has more than 4,290. -/
def AlignedHonestProverCertified
    (lat : ∀ kind, (rSteps children hK params seed circuits B T
      (rIdealSides children params seed circuits B T) lays words).Layout kind)
    (z0 : (rSteps children hK params seed circuits B T
      (rIdealSides children params seed circuits B T) lays words).shape.State)
    (ωs : List (rSteps children hK params seed circuits B T
      (rIdealSides children params seed circuits B T) lays words).shape.Witness)
    (s : AccShape) {fbase tbase : ℕ} (bases : AlignedBases s.hosted fbase tbase)
    (bound : CircuitKind → ℕ) : Prop :=
  let R := rScheme children hK params seed circuits B T
    (rIdealSides children params seed circuits B T) lays words
  let D := rAlignedSolved children hK params seed circuits B T
    (rIdealSides children params seed circuits B T) lays words params s bases
    (rAlignedCube children hK params seed circuits B T
      (rIdealSides children params seed circuits B T) lays words tbase)
    (rAlignedTowerCube children hK params seed circuits B T
      (rIdealSides children params seed circuits B T) lays words tbase)
  ∃ (α : Type) (claimOf : α → R.DirectCloseIdealClaim (rSpot params))
    (prover : Restorer (PermQuery (RoK.Block (ZMod Q) 12 4)) (RoK.Block (ZMod Q) 12 4)
      D.game α) (m : ℕ),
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

/-- **The honest prover of a run past its first refresh is accepted by the game of
`rAlignedSolved` with valid certificates, at the ideal side gadgets**: at any number of
children whose honest bound fits its digits, on the span layouts after the ideal refresh
circuit's `rows` rows and `fin` columns, when that circuit holds the rest block, for every
block that fits the light circuit with its spans, every run on the schedule of `1 ≤ n < q`
steps, every shape that hosts the run's accumulators, every aligned map whose cubes end
inside the table and every bound that is at least each kind's number of refresh folds. -/
theorem rAlignedSolved_honest_ideal
    (fitsK : limit children Params.TwoSlot.cap ≤ digitRange children) {rows fin : ℕ}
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
    (short : (ω :: ωs).length < Q) (s : AccShape) {fbase tbase : ℕ}
    (bases : AlignedBases s.hosted fbase tbase) (hosted : 1 ≤ s.hosted)
    (early : s.hosted = 1 → (ω :: ωs).length ≤ 4290)
    (room : AlignedRoom children hK params seed circuits B T
      (rIdealSides children params seed circuits B T)
      (rSpanLays 126071 (1 + 4 + 4 + fin) spans) words tbase)
    (bound : CircuitKind → ℕ)
    (hbound : ∀ kind, refreshCount 64 kind ((ω :: ωs).length - 1) ≤ bound kind) :
    AlignedHonestProverCertified children hK params seed circuits B T
      (rSpanLays 126071 (1 + 4 + 4 + fin) spans) words lat z0 (ω :: ωs) s bases bound := by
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
  unfold AlignedHonestProverCertified
  intro R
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
  obtain ⟨prover, rounds, asks, sure⟩ := rAlignedSolved_honest_prover children hK params seed
    circuits B T (rIdealSides children params seed circuits B T)
    (rSpanLays 126071 (1 + 4 + 4 + fin) spans) words s bases claim held accepts fitsClaim room
    bound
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

/-- **The cubes end inside the table at the ideal side gadgets**, for a block with at most `b`
rows whose seventh form is written and an ideal refresh circuit of `rows` rows, when the count
for them ends inside the `2^29` cells. The ideal light circuit has the deployed one's 120,270
rows of variant R, and the rest block has no row with a seventh power. -/
theorem rAlignedRoom_ideal (tbase b rows : ℕ) (block : seventhRows B.rows ≤ b)
    (hrows : (rRows (rFolds children hK params seed circuits B .refresh)
      (rTags children params seed circuits B T)
      (rIdealSides children params seed circuits B T .refresh)).length = rows)
    (fits : tbase + 2 ^ 19 + (69 * (120270 + b) + 69 * rows + 867294) ≤ 2 ^ 29) :
    AlignedRoom children hK params seed circuits B T
      (rIdealSides children params seed circuits B T) lays words tbase := by
  refine rAlignedRoom_of children hK params seed circuits B T _ lays words tbase b rows ?_ ?_
    fits
  · refine (rStep_sevenths_le children hK params seed circuits B T _ lays words .light).trans
      (Nat.add_le_add ?_ block)
    exact (seventhRows_le_length _).trans (rIdeal_light children hK params seed circuits B T).2.le
  · refine (rStep_sevenths_le children hK params seed circuits B T _ lays words
      .refresh).trans ?_
    have rest : seventhRows (kindBlock (rTwoSlot children params seed circuits B)
        .refresh).rows = 0 := seventhRows_rest _
    rw [rest, Nat.add_zero]
    exact (seventhRows_le_length _).trans hrows.le

end Honest

/-- The statement of `V1RDirectCloseAlignedSolvedEveryHonest` on one map, at a parameter
list, a seed and any five tags: the map's bases `fbase` and `tbase` for the shapes that
`hosts` allows, and the bound `rowBound` on the block's rows whose seventh form is written. -/
def V1RAlignedSolvedEveryHonestAt (fbase tbase rowBound : ℕ) (hosts : AccShape → Prop)
    (bases : ∀ s, hosts s → AlignedBases s.hosted fbase tbase) (params : List ℕ)
    (seed : List UInt8) (T : V1Tags) : Prop :=
  ∀ (circuits : Slots (LaneStepCircuit Q 64 6 20 21 4))
    (B : Block Q 4) (spans : List Span) (words : Slots (List ℕ)),
    RStepFits 120278 126071 B spans → seventhRows B.rows ≤ rowBound →
    let X := rSteps 9 nine_children params seed circuits B T
      (rIdealSides 9 params seed circuits B T) (rIdealLays spans) words
    let R := rScheme 9 nine_children params seed circuits B T
      (rIdealSides 9 params seed circuits B T) (rIdealLays spans) words
    ∀ (lat : ∀ kind, X.Layout kind) (z0 : X.shape.State) (ω : X.shape.Witness)
      (ωs : List X.shape.Witness), R.ScheduledRun base z0 (ω :: ωs) → (ω :: ωs).length < Q →
      ∀ (s : AccShape) (host : hosts s), 1 ≤ s.hosted →
        (s.hosted = 1 → (ω :: ωs).length ≤ 4290) →
      ∀ bound : CircuitKind → ℕ,
        (∀ kind, refreshCount 64 kind ((ω :: ωs).length - 1) ≤ bound kind) →
        RAlignedSolvedEveryFor
            (rIdealLayout 9 nine_children params seed circuits B T (rIdealLays spans) words) s
            (bases s host)
            (rAlignedCube 9 nine_children params seed circuits B T
              (rIdealSides 9 params seed circuits B T) (rIdealLays spans) words tbase)
            (rAlignedTowerCube 9 nine_children params seed circuits B T
              (rIdealSides 9 params seed circuits B T) (rIdealLays spans) words tbase) ∧
          AlignedHonestProverCertified 9 nine_children params seed circuits B T (rIdealLays spans)
            words lat z0 (ω :: ωs) s (bases s host) bound

theorem v1RAlignedSolvedEveryHonestAt (fbase tbase rowBound : ℕ)
    (hosts : AccShape → Prop) (bases : ∀ s, hosts s → AlignedBases s.hosted fbase tbase)
    (fitsMap : tbase + 2 ^ 19 + (103974891 + 69 * rowBound) ≤ 2 ^ 29) (params : List ℕ)
    (seed : List UInt8) (T : V1Tags) :
    V1RAlignedSolvedEveryHonestAt fbase tbase rowBound hosts bases params seed T :=
  fun circuits B spans words fits block lat z0 ω ωs valid short s host hosted early bound
      hbound =>
    ⟨rAlignedSolvedEveryAt_nine fbase tbase hosts bases params seed T circuits B _ words s host _ _
        fits.1,
      rAlignedSolved_honest_ideal 9 nine_children params seed circuits B T words
        Params.TwoSlot.fits_nine
        (rIdeal_refresh params seed circuits B T).2 (rIdeal_refresh params seed circuits B T).1
        rIdealRestFits spans fits lat z0 ω ωs valid short s (bases s host) hosted early
        (rAlignedRoom_ideal 9 nine_children params seed circuits B T _ words tbase rowBound
          314301 block (rIdeal_refresh params seed circuits B T).2 (by omega))
        bound hbound⟩

/-- **The bound for every prover and an honest prover that the game accepts, at one experiment
and one instance, with 9 children, on each aligned map.** At the deployed words and tags, the
ideal step circuits of `V1RDirectCloseSound`, the register `rAlignedSolved` at those circuits'
side gadgets with the weights `rAlignedCube` and `rAlignedTowerCube`, a block that fits the
light circuit with its spans from row 120,278 and column 126,071, a run on the schedule of
`1 ≤ n < q` steps, a shape of the register that the map allows and that hosts the run's
accumulators, and a bound that is at least each kind's number of refresh folds:

* `RAlignedSolvedEveryFor` holds at the ideal layouts on those span layouts: the bound for
  every state-restoration prover of the register's game without the list;
* `AlignedHonestProverCertified`: some prover of that same game, with 72 restorations and
  `m + 2 · 73 ≤ 2^64` for its `m` queries, is accepted with valid certificates
  (`CoinCertified`) with probability 1 on Poseidon2, for the claim of the run, whose final
  proof holds the accumulators of a run past its first refresh.

This holds on the map with one aligned block of `2^26` cells from `160 · 2^21` at every shape,
for a block with at most 430,703 rows whose seventh form is written; on the map with two
aligned blocks of `2^25` cells from `144 · 2^21` at every shape, for at most 916,999 such
rows; and on the map with one aligned block of `2^25` cells from `144 · 2^21` at a shape with
one accumulator, for at most 1,403,295 such rows. The row bounds are those of the deployed
circuits' maps; the ideal refresh circuit has fewer rows, so they are not the largest here.

So the event that the bound is about has probability 1 at a prover within the bound's
hypotheses: the game's term there is `72 / 2^119`. The honest prover asks no query. -/
def V1RDirectCloseAlignedSolvedEveryHonest : Prop :=
  AtDeployed (V1RAlignedSolvedEveryHonestAt (160 * 2 ^ 21) (192 * 2 ^ 21) 430703
      (fun _ => True) fun s _ => bothBlockBases s) ∧
    AtDeployed (V1RAlignedSolvedEveryHonestAt (144 * 2 ^ 21) (176 * 2 ^ 21) 916999
      (fun _ => True) fun s _ => bothTablesBases s) ∧
    AtDeployed (V1RAlignedSolvedEveryHonestAt (144 * 2 ^ 21) (160 * 2 ^ 21) 1403295
      (fun s => s.hosted ≤ 1) oneBlockBases)

theorem v1RDirectCloseAlignedSolvedEveryHonest : V1RDirectCloseAlignedSolvedEveryHonest :=
  ⟨fun _ _ => v1RAlignedSolvedEveryHonestAt _ _ _ _ _ aligned_bounds.1 _ _ _,
    fun _ _ => v1RAlignedSolvedEveryHonestAt _ _ _ _ _ aligned_bounds.2.2.2.2.1 _ _ _,
    fun _ _ => v1RAlignedSolvedEveryHonestAt _ _ _ _ _ aligned_bounds.2.2.2.2.2.2.2.2.1 _ _ _⟩

/-- The statement of `V1RDirectCloseAlignedSolvedEveryHonestTen` on one map, at a parameter
list, a seed and any five tags: the map's bases `fbase` and `tbase` for the shapes that
`hosts` allows, and the bound `rowBound` on the block's rows whose seventh form is written. -/
def V1RAlignedSolvedEveryHonestTenAt (fbase tbase rowBound : ℕ) (hosts : AccShape → Prop)
    (bases : ∀ s, hosts s → AlignedBases s.hosted fbase tbase) (params : List ℕ)
    (seed : List UInt8) (T : V1Tags) : Prop :=
  ∀ (circuits : Slots (LaneStepCircuit Q 64 6 20 21 4))
    (B : Block Q 4) (spans : List Span) (words : Slots (List ℕ)),
    RStepFits 120278 126071 B spans → seventhRows B.rows ≤ rowBound →
    let X := rSteps 10 ten_children params seed circuits B T
      (rIdealSides 10 params seed circuits B T) (rIdealLaysTen spans) words
    let R := rScheme 10 ten_children params seed circuits B T
      (rIdealSides 10 params seed circuits B T) (rIdealLaysTen spans) words
    ∀ (lat : ∀ kind, X.Layout kind) (z0 : X.shape.State) (ω : X.shape.Witness)
      (ωs : List X.shape.Witness), R.ScheduledRun base z0 (ω :: ωs) → (ω :: ωs).length < Q →
      ∀ (s : AccShape) (host : hosts s), 1 ≤ s.hosted →
        (s.hosted = 1 → (ω :: ωs).length ≤ 4290) →
      ∀ bound : CircuitKind → ℕ,
        (∀ kind, refreshCount 64 kind ((ω :: ωs).length - 1) ≤ bound kind) →
        RAlignedSolvedEveryFor
            (rIdealLayout 10 ten_children params seed circuits B T (rIdealLaysTen spans) words) s
            (bases s host)
            (rAlignedCube 10 ten_children params seed circuits B T
              (rIdealSides 10 params seed circuits B T) (rIdealLaysTen spans) words tbase)
            (rAlignedTowerCube 10 ten_children params seed circuits B T
              (rIdealSides 10 params seed circuits B T) (rIdealLaysTen spans) words tbase) ∧
          AlignedHonestProverCertified 10 ten_children params seed circuits B T
            (rIdealLaysTen spans) words lat z0 (ω :: ωs) s (bases s host) bound

theorem v1RAlignedSolvedEveryHonestTenAt (fbase tbase rowBound : ℕ)
    (hosts : AccShape → Prop) (bases : ∀ s, hosts s → AlignedBases s.hosted fbase tbase)
    (fitsMap : tbase + 2 ^ 19 + (105257739 + 69 * rowBound) ≤ 2 ^ 29) (params : List ℕ)
    (seed : List UInt8) (T : V1Tags) :
    V1RAlignedSolvedEveryHonestTenAt fbase tbase rowBound hosts bases params seed T :=
  fun circuits B spans words fits block lat z0 ω ωs valid short s host hosted early bound
      hbound =>
    ⟨rAlignedSolvedEveryAt_ten fbase tbase hosts bases params seed T circuits B _ words s host _ _
        fits.1,
      rAlignedSolved_honest_ideal 10 ten_children params seed circuits B T words
        Params.TwoSlot.fits_ten (rIdeal_refresh_ten params seed circuits B T).2
        (rIdeal_refresh_ten params seed circuits B T).1
        rIdealRestFits_ten spans fits lat z0 ω ωs valid short s (bases s host) hosted early
        (rAlignedRoom_ideal 10 ten_children params seed circuits B T _ words tbase rowBound
          332893 block (rIdeal_refresh_ten params seed circuits B T).2 (by omega))
        bound hbound⟩

/-- **The same with 10 children**, for a block with at most 412,111, 898,407 and 1,384,703
rows whose seventh form is written. -/
def V1RDirectCloseAlignedSolvedEveryHonestTen : Prop :=
  AtDeployed (V1RAlignedSolvedEveryHonestTenAt (160 * 2 ^ 21) (192 * 2 ^ 21) 412111
      (fun _ => True) fun s _ => bothBlockBases s) ∧
    AtDeployed (V1RAlignedSolvedEveryHonestTenAt (144 * 2 ^ 21) (176 * 2 ^ 21) 898407
      (fun _ => True) fun s _ => bothTablesBases s) ∧
    AtDeployed (V1RAlignedSolvedEveryHonestTenAt (144 * 2 ^ 21) (160 * 2 ^ 21) 1384703
      (fun s => s.hosted ≤ 1) oneBlockBases)

theorem v1RDirectCloseAlignedSolvedEveryHonestTen :
    V1RDirectCloseAlignedSolvedEveryHonestTen :=
  ⟨fun _ _ => v1RAlignedSolvedEveryHonestTenAt _ _ _ _ _ aligned_bounds.2.2.1 _ _ _,
    fun _ _ => v1RAlignedSolvedEveryHonestTenAt _ _ _ _ _ aligned_bounds.2.2.2.2.2.2.1 _ _ _,
    fun _ _ => v1RAlignedSolvedEveryHonestTenAt _ _ _ _ _
      aligned_bounds.2.2.2.2.2.2.2.2.2.2.1 _ _ _⟩

end ProtogaLattice.Tests.TwoSlotRDirectCloseAlignedSolvedEvery

#audit_axioms ProtogaLattice.Tests.TwoSlotRDirectCloseAlignedSolvedEvery.rAlignedSolvedEvery_of
#audit_axioms ProtogaLattice.Tests.TwoSlotRDirectCloseAlignedSolvedEvery.rAlignedRoom_of
#audit_axioms ProtogaLattice.Tests.TwoSlotRDirectCloseAlignedSolvedEvery.rAlignedSolved_ensures
#audit_axioms ProtogaLattice.Tests.TwoSlotRDirectCloseAlignedSolvedEvery.rAlignedSolved_honest_prover
#audit_axioms ProtogaLattice.Tests.TwoSlotRDirectCloseAlignedSolvedEvery.rAlignedSolvedEveryAt_nine
#audit_axioms ProtogaLattice.Tests.TwoSlotRDirectCloseAlignedSolvedEvery.rAlignedSolvedEveryAt_ten
#audit_axioms ProtogaLattice.Tests.TwoSlotRDirectCloseAlignedSolvedEvery.v1RDirectCloseAlignedSolvedEvery
#audit_axioms ProtogaLattice.Tests.TwoSlotRDirectCloseAlignedSolvedEvery.v1RDirectCloseAlignedSolvedEveryTen
#audit_axioms ProtogaLattice.Tests.TwoSlotRDirectCloseAlignedSolvedEvery.rAlignedSolved_honest_ideal
#audit_axioms ProtogaLattice.Tests.TwoSlotRDirectCloseAlignedSolvedEvery.rAlignedRoom_ideal
#audit_axioms ProtogaLattice.Tests.TwoSlotRDirectCloseAlignedSolvedEvery.v1RAlignedSolvedEveryHonestAt
#audit_axioms ProtogaLattice.Tests.TwoSlotRDirectCloseAlignedSolvedEvery.v1RDirectCloseAlignedSolvedEveryHonest
#audit_axioms ProtogaLattice.Tests.TwoSlotRDirectCloseAlignedSolvedEvery.v1RAlignedSolvedEveryHonestTenAt
#audit_axioms ProtogaLattice.Tests.TwoSlotRDirectCloseAlignedSolvedEvery.v1RDirectCloseAlignedSolvedEveryHonestTen
