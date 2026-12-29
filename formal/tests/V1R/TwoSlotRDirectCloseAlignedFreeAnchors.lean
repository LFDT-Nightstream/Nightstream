import ProtogaLattice.Proofs.IVC.Scheme.TwoSlotRDirectCloseFreeWord
import tests.V1R.TwoSlotRDirectCloseAlignedFree
import tests.V1R.TwoSlotRDirectCloseAlignedSolvedEvery
import tests.Meta.AxiomAudit

/-!
# Variant R past the first refresh, the game on any first table: the accumulators of a claim
and the declared word, for every prover

Decision record: `paper/decisions/DR-051-final-proof-size-reduction.md`, section 23.

* `rSettled_sound`: **the count over the permutations at variant R's sizes**, for an
  extraction that is settled (`ExtractionSettled`): `rCoin_sound` with the accumulators of a
  history in its event, and the same number.
* `RAlignedFreeAnchorsFor`, `rAlignedFreeAnchors_of`: **every prover of the game on any first
  table**, with the bound at a statement with no valid run, the bound at a claim that lacks a
  placed accumulator, the anchored spot openings of the lift, and the two uniform halves.
* `rUnplaced_light`, `rUnplaced_refresh`: at the cap of 64 folds, a claim of at least 66
  steps without the light accumulator, or of at least 4291 without the refresh one, is
  `Unplaced`.
* `rAlignedFreeAnchors_on_map`: the same on the first message `rAlignedFree` of an aligned
  map.

Scope. The two terms of the lift on Poseidon2 are not bounded here, as in
`tests.V1R.TwoSlotRDirectCloseAlignedSolvedEvery`.
-/

namespace ProtogaLattice.Tests.TwoSlotRDirectCloseAlignedFreeAnchors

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
  ProtogaLattice.Tests.TwoSlotRDirectCloseAlignedSolvedEvery
  ProtogaLattice.Tests.TwoSlotRDirectCloseAlignedGroups
  ProtogaLattice.Tests.TwoSlotRDirectCloseAlignedFree
  ProtogaLattice.Tests.TwoSlotRDirectCloseHiddenSplit
  ProtogaLattice.Tests.TwoSlotRDirectCloseHiddenSolved
  ProtogaLattice.Exec.IVC.DirectFresh ProtogaLattice.Exec.IVC.DirectFresh.SharedLane
  ProtogaLattice.Compression.Game.Interaction ProtogaLattice.Exec.Poseidon2.Pinned
open ProtogaLattice.Params.TwoSlot (limit digitRange)
open ProtogaLattice.RoK.PermQuery

attribute [local instance] fact_nonSquare_v1 fact_towerNonSquare_v1 fact_five_lt_v1
attribute [local instance high] neZero_64
local notation "Q" => Params.v1Modulus

section Scheme

variable (children : ℕ) (hK : children + 1 < 2 ^ 32) (params : List ℕ) (seed : List UInt8)
  (circuits : Slots (LaneStepCircuit Q 64 6 20 21 4)) (B : Block Q 4) (T : V1Tags)
  (Ms : CircuitKind → SideGadget) (lays : Slots (LaneLayoutC 21 (2 ^ 20) 64))
  (words : Slots (List ℕ)) (tags : List ℕ)

local notation "𝐑" => rScheme children hK params seed circuits B T Ms lays words

open Classical in
/-- **The count over the permutations for a settled extraction, at variant R's sizes.** As
`rCoin_sound`, with `ExtractionSettled` in place of `IdealValid`: among the permutations on
which the ideal verifier accepts an anchored claim, those on which the extraction is not a
valid one, or is a history whose claim lacks the accumulators that the schedule places, are at
most `rCoinError` of all, below `2^−54`. -/
theorem rSettled_sound (L : ∀ kind, (𝐑).Layout kind)
    (sound : ∀ kind, (𝐑).StepSound kind (L kind) fun _ _ => True)
    (ranged : ∀ kind, (𝐑).StepRanged kind (L kind))
    (A : OracleComp (PermQuery (Block (ZMod Q) 12 4)) (Block (ZMod Q) 12 4)
      ((𝐑).DirectCloseCoinIdealClaim (rSpot tags)))
    {n : ℕ} (hA : A.QueryBound n)
    (hn : n ≤ 2 ^ 64) (bound : CircuitKind → ℕ) (hb : ∀ kind, bound kind ≤ 2 ^ 49) :
    (#{σ : Perm (Block (ZMod Q) 12 4) |
        (𝐑).DirectCloseCoinIdealAccepts (rSpot tags) σ bound (A.run (answer σ)) ∧
        (∀ p, (A.run (answer σ)).1.1.proof = some p →
          ∀ kind a W, p.close.acc kind = some (a, W) →
            ((𝐑).steps kind).SpotAnchored (rSpot tags kind) (A.trace (answer σ)) a W.msg
              ((A.run (answer σ)).2 kind)) ∧
        ¬ (𝐑).ExtractionSettled (rSpot tags) L rStepCode (rStepCorrector RField)
            ((logGame A (coinCheckM (F := ZMod Q) (K := RField) bound)).trace (answer σ))
            (A.run (answer σ)).1} : ℝ) ≤
      ((rCoinError (bound .light) (bound .refresh)
        (n + rCoinCalls 134 (bound .light) (bound .refresh)) : ℚ) : ℝ) *
        (Fintype.card (Block (ZMod Q) 12 4)).factorial := by
  have hcalls : rCoinCalls 134 (bound .light) (bound .refresh) ≤
      rCoinCalls 134 (2 ^ 49) (2 ^ 49) := rCoinCalls_mono (hb .light) (hb .refresh)
  have hN : n + rCoinCalls 134 (bound .light) (bound .refresh) ≤ 2 ^ 66 :=
    (Nat.add_le_add hn hcalls).trans rCoinError_values.2
  have h := (𝐑).coinClose_settled_trace (Ds := rSpot tags) (lay := L)
    (roots := rDirectRoots tags T) sound ranged
    (rSteps_compiles children hK params seed circuits B T Ms lays words) cap_lt
    (by norm_num [Params.v1Modulus])
    (rScheme_stepSound children hK params seed circuits B T Ms lays words)
    (fun _ => by simp [rDirectRoots, rRoots, rScheme_steps, rCompiled, rKindTags])
    (fun _ => by simp [rDirectRoots, rRoots, rScheme_steps, rCompiled, rKindTags])
    (fun _ => by simp [rDirectRoots, rRoots, rScheme_steps, rCompiled, rKindTags])
    (fun _ => by simp [rDirectRoots, rRoots, rScheme_steps, rCompiled, rKindTags])
    (fun _ => by show 4 ≤ 12; norm_num) (fun _ => by show 0 < 4; norm_num)
    (fun _ => by show 4 ≤ 12; norm_num) (fun _ => by show 3 * 4 ≤ 12; norm_num) (by norm_num)
    (fun _ => by show 0 < 4; norm_num) (fun _ => by show 0 < 164; norm_num) hA bound
  rw [rScheme_coinCloseCalls] at h
  exact h.trans (mul_le_mul_of_nonneg_right
    (rScheme_coinError_le children hK params seed circuits B T Ms lays words tags bound hN)
    (Nat.cast_nonneg _))

/-- **At the cap of 64 folds, a claim of at least 66 steps whose running instance holds no
light digest, or whose final proof holds no light accumulator, is `Unplaced`.** -/
theorem rUnplaced_light {claim : (𝐑).DirectCloseClaim (rSpot tags)} (steps : 66 ≤ claim.steps)
    {p : DirectCloseProof (𝐑).types (𝐑).shape (SpotOpenings (𝐑).steps (rSpot tags))}
    (proof : claim.proof = some p)
    (lacks : p.running.2.hacc.get .light = none ∨ p.close.acc .light = none) :
    (𝐑).Unplaced (rSpot tags) claim :=
  unplaced_light rfl steps proof lacks

/-- **The same for the refresh accumulator, from 4291 steps.** -/
theorem rUnplaced_refresh {claim : (𝐑).DirectCloseClaim (rSpot tags)}
    (steps : 4291 ≤ claim.steps)
    {p : DirectCloseProof (𝐑).types (𝐑).shape (SpotOpenings (𝐑).steps (rSpot tags))}
    (proof : claim.proof = some p)
    (lacks : p.running.2.hacc.get .refresh = none ∨ p.close.acc .refresh = none) :
    (𝐑).Unplaced (rSpot tags) claim :=
  unplaced_refresh rfl steps proof lacks

/-- **Every prover of the game on any first table, at variant R's sizes, with the terms on
Poseidon2 named.** For the register `rAlignedSolved` on an aligned map and any first message
with a table `Φ` of its groups: take any state-restoration prover of `D.freeGame Φ`, with any
declared words and no list of queries, with at most `m` queries and exactly `n` restorations,
`m + 2 · (n + 1) ≤ 2^64`, and a bound of at most `2^49` exported certificates a kind. Let `I`
be its lift (`DirectCloseCoin.Solved.freeLift`). It asks at most `m + 2 · (n + 1)` queries, is
on every oracle a run with `FreeLogLegal` positions of the game with a table and a list, and:

* **The prover and its lift.** On Poseidon2 the game accepts the prover with valid
  certificates at most as often as it accepts `I` with them.
* **The prover, at a statement with no valid run.** The game accepts the prover with valid
  certificates for a claim with `NoValidRun` with probability at most `n / 2^119`, plus the
  probability of `AnchoredExtractionFails` for `I`, plus that of `CoinCollisionExtracted`
  for `I`.
* **The prover, at a claim that lacks a placed accumulator.** The same with `Unplaced` and
  `AnchoredSettlementFails`.
* **The declared word of the lift.** Any event of `I` has probability at most `n / 2^119`
  plus its probability together with the relaxed predicate on Poseidon2 and the spot openings
  of the clear claim anchored on the queries of `I` (`CompiledStep.SpotAnchored`).
* **The extraction halves, over a uniform permutation.** `I` has `AnchoredExtractionFails`,
  and `AnchoredSettlementFails`, with probability at most `rCoinError` at `m + 2 · (n + 1)`
  queries plus the ideal verifier's, and `rCoinError` there is below `2^−54`.

The probabilities of `AnchoredExtractionFails`, `AnchoredSettlementFails` and
`CoinCollisionExtracted` for `I` on Poseidon2 are not bounded here. -/
def RAlignedFreeAnchorsFor {children : ℕ} {hK : children + 1 < 2 ^ 32}
    {params : List ℕ} {seed : List UInt8} {circuits : Slots (LaneStepCircuit Q 64 6 20 21 4)}
    {B : Block Q 4} {T : V1Tags} {Ms : CircuitKind → SideGadget}
    {lays : Slots (LaneLayoutC 21 (2 ^ 20) 64)} {words : Slots (List ℕ)}
    (L : ∀ kind, (rScheme children hK params seed circuits B T Ms lays words).Layout kind)
    (s : AccShape) {fbase tbase : ℕ} (bases : AlignedBases s.hosted fbase tbase)
    (cube : Fin 3 → ℕ → ℕ → Fq2 Q 2) (ycube : CircuitKind → Fin 2 → ℕ → ℕ → Fq2 Q 2)
    (Φ : (rAlignedSolved children hK params seed circuits B T Ms lays words params s bases cube
      ycube).groups.Free) : Prop :=
  let R := rScheme children hK params seed circuits B T Ms lays words
  let D := rAlignedSolved children hK params seed circuits B T Ms lays words params s bases cube
    ycube
  ∀ (α : Type) (claimOf : α → R.DirectCloseIdealClaim (rSpot params))
    (prover : Restorer (PermQuery (RoK.Block (ZMod Q) 12 4)) (RoK.Block (ZMod Q) 12 4)
      (D.freeGame Φ) α) (m n : ℕ),
    prover.Asks m → prover.Rounds n → m + 2 * (n + 1) ≤ 2 ^ 64 →
    ∀ bound : CircuitKind → ℕ, (∀ kind, bound kind ≤ 2 ^ 49) →
      ((D.freeLift Φ prover).erase []).QueryBound (m + 2 * (n + 1)) ∧
      (∀ O' : PermQuery (RoK.Block (ZMod Q) 12 4) → RoK.Block (ZMod Q) 12 4,
        Restores O' Prod.snd (D.withLog.freeGame Φ.withLog) (D.FreeLogLegal Φ) [] n []
          ((D.freeLift Φ prover).erase [])) ∧
      prob (PermQuery.answer fieldPermutation) (prover.erase [])
          (fun _ y => R.CoinCertified (rSpot params) bound Prod.snd (claimOf ∘ Prod.fst)
            fieldPermutation y) ≤
        prob (PermQuery.answer fieldPermutation) ((D.freeLift Φ prover).erase [])
          (fun _ y => R.CoinCertified (rSpot params) bound Prod.snd (claimOf ∘ Prod.fst)
            fieldPermutation y) ∧
      prob (PermQuery.answer fieldPermutation) (prover.erase [])
          (fun _ y => R.CoinCertified (rSpot params) bound Prod.snd (claimOf ∘ Prod.fst)
            fieldPermutation y ∧ R.NoValidRun (claimOf y.1).1.statement) ≤
        n * (1 / 2 ^ 119) +
          prob (PermQuery.answer fieldPermutation) ((D.freeLift Φ prover).erase [])
            (R.AnchoredExtractionFails L rStepCode (rStepCorrector RField) bound Prod.snd
              (claimOf ∘ Prod.fst) fieldPermutation) +
          prob (PermQuery.answer fieldPermutation) ((D.freeLift Φ prover).erase [])
            (R.CoinCollisionExtracted (rSpot params) L rStepCode (rStepCorrector RField) bound
              Prod.snd (claimOf ∘ Prod.fst) fieldPermutation) ∧
      prob (PermQuery.answer fieldPermutation) (prover.erase [])
          (fun _ y => R.CoinCertified (rSpot params) bound Prod.snd (claimOf ∘ Prod.fst)
            fieldPermutation y ∧ R.Unplaced (rSpot params) (claimOf y.1).1) ≤
        n * (1 / 2 ^ 119) +
          prob (PermQuery.answer fieldPermutation) ((D.freeLift Φ prover).erase [])
            (R.AnchoredSettlementFails L rStepCode (rStepCorrector RField) bound Prod.snd
              (claimOf ∘ Prod.fst) fieldPermutation) +
          prob (PermQuery.answer fieldPermutation) ((D.freeLift Φ prover).erase [])
            (R.CoinCollisionExtracted (rSpot params) L rStepCode (rStepCorrector RField) bound
              Prod.snd (claimOf ∘ Prod.fst) fieldPermutation) ∧
      (∀ Fails : List (PermQuery (RoK.Block (ZMod Q) 12 4) × RoK.Block (ZMod Q) 12 4) →
          α × Option (Option (R.CoinTranscript (rSpot params) (Fq2 Q 2))) → Prop,
        prob (PermQuery.answer fieldPermutation) ((D.freeLift Φ prover).erase []) Fails ≤
          n * (1 / 2 ^ 119) +
            prob (PermQuery.answer fieldPermutation) ((D.freeLift Φ prover).erase [])
              fun tr y =>
                (∀ t, y.2 = some (some t) →
                  R.DirectCloseRelaxed (rSpot params) fieldPermutation t.coins.lists
                      t.close.claim ∧
                    ∀ pr, t.close.claim.proof = some pr → ∀ kind a W,
                      pr.close.acc kind = some (a, W) →
                      (R.steps kind).SpotAnchored (rSpot params kind) tr a W.msg
                        (t.coins.lists kind)) ∧
                  Fails tr y) ∧
      share (fun σ : Perm (RoK.Block (ZMod Q) 12 4) => PermQuery.answer σ)
          ((D.freeLift Φ prover).erase [])
          (R.AnchoredExtractionFails L rStepCode (rStepCorrector RField) bound Prod.snd
            (claimOf ∘ Prod.fst)) ≤
        ((rCoinError (bound .light) (bound .refresh)
          (m + 2 * (n + 1) + rCoinCalls 134 (bound .light) (bound .refresh)) : ℚ) : ℝ) ∧
      share (fun σ : Perm (RoK.Block (ZMod Q) 12 4) => PermQuery.answer σ)
          ((D.freeLift Φ prover).erase [])
          (R.AnchoredSettlementFails L rStepCode (rStepCorrector RField) bound Prod.snd
            (claimOf ∘ Prod.fst)) ≤
        ((rCoinError (bound .light) (bound .refresh)
          (m + 2 * (n + 1) + rCoinCalls 134 (bound .light) (bound .refresh)) : ℚ) : ℝ) ∧
      rCoinError (bound .light) (bound .refresh)
        (m + 2 * (n + 1) + rCoinCalls 134 (bound .light) (bound .refresh)) < 1 / 2 ^ 54

theorem rAlignedFreeAnchors_of (L : ∀ kind, (𝐑).Layout kind)
    (sound : ∀ kind, (𝐑).StepSound kind (L kind) fun _ _ => True)
    (ranged : ∀ kind, (𝐑).StepRanged kind (L kind)) (s : AccShape) {fbase tbase : ℕ}
    (bases : AlignedBases s.hosted fbase tbase) (cube : Fin 3 → ℕ → ℕ → Fq2 Q 2)
    (ycube : CircuitKind → Fin 2 → ℕ → ℕ → Fq2 Q 2)
    (Φ : (rAlignedSolved children hK params seed circuits B T Ms lays words params s bases cube
      ycube).groups.Free) :
    RAlignedFreeAnchorsFor L s bases cube ycube Φ := by
  intro α claimOf prover m n asks rounds hn bound hb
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
  have bounded : ((D.freeLift Φ prover).erase []).QueryBound (m + 2 * (n + 1)) :=
    Restorer.asks_erase (D.freeLift_asks Φ asks rounds) []
  have extraction := rDirectCloseAnchoredExtraction_of children hK params seed circuits B T Ms
    lays words params L sound ranged _ Prod.snd (claimOf ∘ Prod.fst) (m + 2 * (n + 1)) hn bound
    hb
  exact ⟨bounded, fun O' => D.freeLift_restores Φ har hary O' rounds,
    D.freeLift_certified Φ (PermQuery.answer fieldPermutation) bound claimOf fieldPermutation
      prover,
    D.free_every_prover_at_no_run Φ (lay := L) (C₀ := rStepCode) (ec := rStepCorrector RField)
      (σ := fieldPermutation) bound (fun _ _ opened => opened) fits hval hlt har hary claimOf
      rounds,
    D.free_every_prover_at_unplaced Φ (lay := L) (C₀ := rStepCode)
      (ec := rStepCorrector RField) (σ := fieldPermutation) bound (fun _ _ opened => opened)
      fits hval hlt har hary claimOf rounds,
    fun Fails => D.free_lifted_spotAnchored_at Φ (σ := fieldPermutation)
      (fun _ _ opened => opened) fits hval hlt har hary (PermQuery.answer fieldPermutation)
      rounds Fails,
    extraction.1 _ bounded,
    anchored_settlement_share_le bound
      (fun A hA => rSettled_sound children hK params seed circuits B T Ms lays words params L
        sound ranged A hA hn bound hb) Prod.snd (claimOf ∘ Prod.fst) _ bounded,
    extraction.2⟩

/-- **The same on the first message of an aligned map**, whose committed table is any table of
the map's aligned blocks (`rAlignedFree_table_free`). -/
theorem rAlignedFreeAnchors_on_map (L : ∀ kind, (𝐑).Layout kind)
    (sound : ∀ kind, (𝐑).StepSound kind (L kind) fun _ _ => True)
    (ranged : ∀ kind, (𝐑).StepRanged kind (L kind)) (μ : AlignedMap) (s : AccShape)
    (host : Hosts μ s) (cube : Fin 3 → ℕ → ℕ → Fq2 Q 2)
    (ycube : CircuitKind → Fin 2 → ℕ → ℕ → Fq2 Q 2) :
    RAlignedFreeAnchorsFor L s (alignedMap_bases μ s host) cube ycube
      (rAlignedFree children hK params seed circuits B T Ms lays words params μ s host cube
        ycube) :=
  rAlignedFreeAnchors_of children hK params seed circuits B T Ms lays words L sound ranged s _
    cube ycube _

end Scheme

#audit_axioms ProtogaLattice.Tests.TwoSlotRDirectCloseAlignedFreeAnchors.rSettled_sound
#audit_axioms ProtogaLattice.Tests.TwoSlotRDirectCloseAlignedFreeAnchors.rUnplaced_light
#audit_axioms ProtogaLattice.Tests.TwoSlotRDirectCloseAlignedFreeAnchors.rUnplaced_refresh
#audit_axioms ProtogaLattice.Tests.TwoSlotRDirectCloseAlignedFreeAnchors.rAlignedFreeAnchors_of
#audit_axioms ProtogaLattice.Tests.TwoSlotRDirectCloseAlignedFreeAnchors.rAlignedFreeAnchors_on_map

end ProtogaLattice.Tests.TwoSlotRDirectCloseAlignedFreeAnchors
