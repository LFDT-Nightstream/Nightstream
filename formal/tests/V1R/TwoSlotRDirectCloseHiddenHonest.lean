import ProtogaLattice.Proofs.IVC.Scheme.DirectCloseRegister.HiddenHonest
import tests.V1R.TwoSlotRDirectCloseHiddenCells
import tests.V1R.TwoSlotRDirectCloseAccHonest
import tests.V1R.TwoSlotRDirectCloseCubedHonest
import tests.Meta.AxiomAudit

/-!
# Variant R at its sizes: the register with committed points accepts the honest prover

Decision record: `paper/decisions/DR-051-final-proof-size-reduction.md`, section 12.

`tests/V1R/TwoSlotRDirectCloseHidden.lean` constructs the register `rHidden` for any weights of
its cube lanes and tower members, and proves that its game accepts a table that clears it.
Here the weights are those of the cell map of `tests/V1R/TwoSlotRDirectCloseHiddenCells.lean`
and the table is built from a clear claim (`hiddenTable`). No table is among the hypotheses.

* `rHiddenCube`, `rHiddenTowerCube`: **the weights**: the cube lanes' on the cells
  `Register.cubeCell` from `rHiddenCubeBase` for `rAccLaneRows` rows, and the tower members' on
  the cells after them (`hiddenCube`).
* `HiddenRoom`, `rHiddenMap`: the cubes of both kinds end inside the `2^29` cells, and then the
  ranges are a cell map (`CellMap`).
* `rHidden_complete`: **completeness at a shape.**
* `HiddenAcceptsRun`, `rHidden_honest`: **the game accepts the honest prover of a run on
  Poseidon2.**
* `V1RDirectCloseHiddenHonest`, `V1RDirectCloseHiddenHonestTen`: the same at the deployed
  instance, with 9 children for a block with at most 1,768,017 rows whose seventh form is
  written, and with 10 children for at most 1,749,425.
* `V1RDirectCloseHiddenNonVacuous`, `V1RDirectCloseHiddenNonVacuousTen`: **the register is
  cleared**: valid runs of every length below `q` of the reference application exist that the
  game accepts, with the accumulators present.
-/

namespace ProtogaLattice.Tests.TwoSlotRDirectCloseHiddenHonest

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
  ProtogaLattice.Tests.TwoSlotRNonVacuity
  ProtogaLattice.Tests.TwoSlotRTen ProtogaLattice.Tests.TwoSlotRIdealRun
  ProtogaLattice.Tests.TwoSlotRProverExplicit
  ProtogaLattice.Tests.TwoSlotRDirectClose ProtogaLattice.Tests.TwoSlotRDirectCloseRun
  ProtogaLattice.Tests.TwoSlotRDirectCloseCompression
  ProtogaLattice.Tests.TwoSlotRDirectCloseCompact
  ProtogaLattice.Tests.TwoSlotRDirectCloseCoin
  ProtogaLattice.Tests.TwoSlotRDirectCloseSetup
  ProtogaLattice.Tests.TwoSlotRDirectCloseAccSetup
  ProtogaLattice.Tests.TwoSlotRDirectCloseAccHonest
  ProtogaLattice.Tests.TwoSlotRDirectCloseCubedHonest
  ProtogaLattice.Tests.TwoSlotRDirectCloseCubed
  ProtogaLattice.Tests.TwoSlotRDirectCloseHidden
  ProtogaLattice.Tests.TwoSlotRDirectCloseHiddenCells
  ProtogaLattice.Tests.TwoSlotRCubeCount ProtogaLattice.Tests.TwoSlotRBlockFit
  ProtogaLattice.Tests.TwoSlotRSharedLane ProtogaLattice.Tests.AccVerifierR
  ProtogaLattice.Exec.IVC.DirectFresh ProtogaLattice.Exec.IVC.DirectFresh.SharedLane
open ProtogaLattice.Params.TwoSlot (limit digitRange)

attribute [local instance] fact_nonSquare_v1 fact_towerNonSquare_v1 fact_five_lt_v1
attribute [local instance high] neZero_64
local notation "Q" => Params.v1Modulus

section Scheme

variable (children : ℕ) (hK : children + 1 < 2 ^ 32) (params : List ℕ) (seed : List UInt8)
  (circuits : Slots (LaneStepCircuit Q 64 6 20 21 4)) (B : Block Q 4) (T : V1Tags)
  (Ms : CircuitKind → SideGadget) (lays : Slots (LaneLayoutC 21 (2 ^ 20) 64))
  (words : Slots (List ℕ)) (tags : List ℕ)

local notation "𝐗" => rSteps children hK params seed circuits B T Ms lays words
local notation "𝐑" => rScheme children hK params seed circuits B T Ms lays words
local notation "𝐆" => rFolds children hK params seed circuits B
local notation "𝐒" => rSystems children hK params seed circuits B T Ms lays words
local notation "𝐙" => rVerifierStep T

/-- **The weights of the cube lanes on the cell map**: lane `t` at row `i` reads the cell
`Register.cubeCell` of the row, from `rHiddenCubeBase`, for 65 slots a kind and a lane of
`rAccLaneRows` rows. -/
noncomputable def rHiddenCube : Fin 3 → ℕ → ℕ → Fq2 Q 2 :=
  cubeAt (Register.cubeCell (fun kind => (𝐗).cs kind) (fun _ => 64 + 1) rAccLaneRows
    rHiddenCubeBase)

/-- **The weights of the tower members on the cell map**: `hiddenCube` on the cells after the
cube lanes'. -/
noncomputable def rHiddenTowerCube : CircuitKind → Fin 2 → ℕ → ℕ → Fq2 Q 2 :=
  hiddenCube 𝐆 Ms lays words 𝐙 64 rAccLaneRows rHiddenCubeBase

/-- **The cubes end inside the `2^29` cells**: the cube lanes' cells from `rHiddenCubeBase`,
then four cells for each row with a seventh power of the light kind and of the refresh
kind. -/
def HiddenRoom : Prop :=
  rHiddenCubeBase + Register.cubeCount (fun kind => (𝐗).cs kind) (fun _ => 64 + 1) rAccLaneRows +
    4 * sevenths ((𝐗).cs .light) + 4 * sevenths ((𝐗).cs .refresh) ≤ 2 ^ 29

/-- **The ranges are a cell map at variant R's sizes**, when the cubes end inside the table:
the positions' cells, the first table and the step slots end by cell `148 · 2^21`, and the
trees' `2^19` cells end at `rHiddenCubeBase`. -/
theorem rHiddenMap (s : AccShape)
    (room : HiddenRoom children hK params seed circuits B T Ms lays words) :
    CellMap 𝐆 Ms lays words 𝐙 64 134 s.hosted 29 (131 * 2 ^ 21) (2 ^ 20) (2 ^ 21) 13 13
      (148 * 2 ^ 21) rAccLaneRows rHiddenCubeBase := by
  have hosted := s.le
  refine ⟨by norm_num, ?_, by norm_num, by norm_num [rHiddenCubeBase], room⟩
  unfold firstWidth
  omega

/-- **The game of the register with committed points accepts, with probability 1, a claim
that the clear final verifier accepts on Poseidon2 and that fits the shape** (`AccClaimFits`),
when the cubes end inside the table (`HiddenRoom`). The register's weights are `rHiddenCube`
and `rHiddenTowerCube`. The accepted transcript's clear claim is `rRoutedCoinClaim` of the
claim at the drawn elements and its declared words are the codewords of the accumulators'
messages. No table is assumed. -/
theorem rHidden_complete (s : AccShape) (claim : (𝐑).DirectCloseClaim (rSpot tags))
    {p : DirectCloseProof (𝐑).types (𝐑).shape (SpotOpenings (𝐑).steps (rSpot tags))}
    (proof : claim.proof = some p)
    (accepts : (𝐑).DirectCloseAccepts (rSpot tags) (Duplex.poseidonZ Q) claim)
    (fits : AccClaimFits 𝐆 Ms lays words 𝐙 𝐒 Nat.one_pos 64 s.hosted claim)
    (room : HiddenRoom children hK params seed circuits B T Ms lays words) :
    prob (ensuring fun res => ∃ t, res = some t ∧
          RAccAccepted children hK params seed circuits B T Ms lays words tags
            (fun l => rRoutedCoinClaim children hK params seed circuits B T Ms lays words tags l
              claim)
            (accWords 𝐆 Ms lays words 𝐙 𝐒 Nat.one_pos p.close) t)
        (rHidden children hK params seed circuits B T Ms lays words tags s
          (rHiddenCube children hK params seed circuits B T Ms lays words)
          (rHiddenTowerCube children hK params seed circuits B T Ms lays words)).game
        (fun res => ∃ t, res = some t ∧
          RAccAccepted children hK params seed circuits B T Ms lays words tags
            (fun l => rRoutedCoinClaim children hK params seed circuits B T Ms lays words tags l
              claim)
            (accWords 𝐆 Ms lays words 𝐙 𝐒 Nat.one_pos p.close) t) = 1 :=
  hiddenRegister_complete 𝐆 Ms lays words 𝐙 𝐒 Nat.one_pos
    (rAccSizes children hK params seed circuits B T Ms lays words s)
    (rHiddenSizes children hK params seed circuits B T Ms lays words s) rTreeSizes
    (rHiddenMap children hK params seed circuits B T Ms lays words s room)
    rfl (rCompiled_towerCoords _ _) (by norm_num) (rAcc_leaves_lt T) (rCompiled_accLeaves _ _)
    (fun _ => rfl)
    (fun kind => (rSharedLongest children hK params seed T circuits B Ms lays words kind).le)
    (algebraMap (ZMod Q) RField 2)
    (rCompactField children hK params seed T circuits B Ms lays words).1
    (rCompactField children hK params seed T circuits B Ms lays words).2.2
    (fun kind => (rSharedCubedLongest children hK params seed T circuits B Ms lays words kind).le)
    rAccNodes_injective
    (fun P => (rHiddenLane_inside children hK params seed circuits B T Ms lays words P).1.le.trans
      (rHiddenLane_inside children hK params seed circuits B T Ms lays words P).2)
    (fun V => by
      refine le_of_le_of_eq ?_ (rHiddenLane_rows children hK params seed circuits B T Ms lays
        words (accPublic 𝐆 Ms lays words 𝐙 𝐒 Nat.one_pos 134 (rSpot tags) (rSpot_queries tags) V))
      change List.length (_ ++ _) ≤ _
      rw [List.length_append]
      exact Nat.add_le_add_left (accRows_length 𝐆 Ms lays words 𝐙 𝐒 Nat.one_pos 64 134
        (rSpot tags) (rSpot_queries tags) _ _ _ V) _)
    (by norm_num) (by norm_num)
    (rSharedTerms children hK params seed T circuits B Ms lays words) claim proof accepts fits

/-- **The game of the register with committed points accepts the honest prover of a run**:
with the deployed side gadgets, at a shape, on Poseidon2, with the weights `rHiddenCube` and
`rHiddenTowerCube`, for the claim of the run `ωs`
from `z0` with the final proof `rProveDirectAt`,

* the clear final verifier `DirectCloseAccepts` accepts the claim;
* the final proof holds an accumulator of a hosted kind alone, one of the light kind when the
  run has at least 66 steps and one of the refresh kind when it has more than 4,290;
* the game of `rHidden` accepts with probability 1, under the strategy `ensuring`, a
  transcript whose clear claim is the claim with the honest openings at the drawn elements
  (`rCoinClaim`), whose declared words are the codewords of the accumulators' messages, whose
  clear claim has the relaxed final predicate at the drawn elements, and that is spot-checked
  (`RAccAccepted`). -/
def HiddenAcceptsRun
    (lat : ∀ kind, (rSteps children hK params seed circuits B T
      (rSideGadgets children params seed circuits B T) lays words).Layout kind)
    (z0 : (rSteps children hK params seed circuits B T
      (rSideGadgets children params seed circuits B T) lays words).shape.State)
    (ωs : List (rSteps children hK params seed circuits B T
      (rSideGadgets children params seed circuits B T) lays words).shape.Witness)
    (s : AccShape) : Prop :=
  let R := rScheme children hK params seed circuits B T
    (rSideGadgets children params seed circuits B T) lays words
  let D := rHidden children hK params seed circuits B T
    (rSideGadgets children params seed circuits B T) lays words tags s
    (rHiddenCube children hK params seed circuits B T
      (rSideGadgets children params seed circuits B T) lays words)
    (rHiddenTowerCube children hK params seed circuits B T
      (rSideGadgets children params seed circuits B T) lays words)
  let claim : R.DirectCloseClaim (rSpot tags) := ⟨ωs.length, z0, ωs.foldl R.scheme.step z0,
    rProveDirectAt children hK params seed circuits B T lays words tags lat z0 ωs⟩
  R.DirectCloseAccepts (rSpot tags) (Duplex.poseidonZ Q) claim ∧
    ∃ p, claim.proof = some p ∧
      (∀ kind, ¬kindIndex kind < s.hosted → p.close.acc kind = none) ∧
      (66 ≤ ωs.length → p.close.acc .light ≠ none) ∧
      (4290 < ωs.length → p.close.acc .refresh ≠ none) ∧
      prob (ensuring fun res => ∃ t, res = some t ∧
            RAccAccepted children hK params seed circuits B T
              (rSideGadgets children params seed circuits B T) lays words tags
              (fun l => rCoinClaim children hK params seed circuits B T
                (rSideGadgets children params seed circuits B T) lays words tags l claim)
              (accWords (rFolds children hK params seed circuits B)
                (rSideGadgets children params seed circuits B T) lays words (rVerifierStep T)
                (rSystems children hK params seed circuits B T
                  (rSideGadgets children params seed circuits B T) lays words)
                Nat.one_pos p.close) t) D.game
          (fun res => ∃ t, res = some t ∧
            RAccAccepted children hK params seed circuits B T
              (rSideGadgets children params seed circuits B T) lays words tags
              (fun l => rCoinClaim children hK params seed circuits B T
                (rSideGadgets children params seed circuits B T) lays words tags l claim)
              (accWords (rFolds children hK params seed circuits B)
                (rSideGadgets children params seed circuits B T) lays words (rVerifierStep T)
                (rSystems children hK params seed circuits B T
                  (rSideGadgets children params seed circuits B T) lays words)
                Nat.one_pos p.close) t) = 1

/-- **The game of the register with committed points accepts the honest prover of a run, on
Poseidon2**, when the cubes end inside the table (`HiddenRoom`): at
any number of children whose honest bound fits its digits, on the span layouts after the
refresh circuit's `rows` rows and `fin` columns, for every block that fits there with its
spans, every run on the schedule of `1 ≤ n < q` steps and every shape that hosts an accumulator:
    the
shape of the light kind's accumulator alone for `n ≤ 4290`, and the shape of both for every
`n`. -/
theorem rHidden_honest (fitsK : limit children Params.TwoSlot.cap ≤ digitRange children)
    {rows fin : ℕ}
    (hrows : (rRows (rFolds children hK params seed circuits B .refresh)
      (rTags children params seed circuits B T)
      (rSideGadgets children params seed circuits B T .refresh)).length = rows)
    (hend : rEnd (rFolds children hK params seed circuits B .refresh)
      (rTags children params seed circuits B T)
      (rSideGadgets children params seed circuits B T .refresh) = fin)
    (rest : RRestFits rows fin) (spans : List Span)
    (fits : RStepFits (4 + 4 + 120270) 126071 B spans)
    (lat : ∀ kind, (rSteps children hK params seed circuits B T
      (rSideGadgets children params seed circuits B T)
      (rSpanLays 126071 (1 + 4 + 4 + fin) spans) words).Layout kind)
    (z0 : (rSteps children hK params seed circuits B T
      (rSideGadgets children params seed circuits B T)
      (rSpanLays 126071 (1 + 4 + 4 + fin) spans) words).shape.State)
    (ω : (rSteps children hK params seed circuits B T
      (rSideGadgets children params seed circuits B T)
      (rSpanLays 126071 (1 + 4 + 4 + fin) spans) words).shape.Witness)
    (ωs : List (rSteps children hK params seed circuits B T
      (rSideGadgets children params seed circuits B T)
      (rSpanLays 126071 (1 + 4 + 4 + fin) spans) words).shape.Witness)
    (valid : (rScheme children hK params seed circuits B T
      (rSideGadgets children params seed circuits B T)
      (rSpanLays 126071 (1 + 4 + 4 + fin) spans) words).ScheduledRun base z0 (ω :: ωs))
    (short : (ω :: ωs).length < Q) (s : AccShape) (hosted : 1 ≤ s.hosted)
    (early : s.hosted = 1 → (ω :: ωs).length ≤ 4290)
    (room : HiddenRoom children hK params seed circuits B T
      (rSideGadgets children params seed circuits B T)
      (rSpanLays 126071 (1 + 4 + 4 + fin) spans) words) :
    HiddenAcceptsRun children hK params seed circuits B T
      (rSpanLays 126071 (1 + 4 + 4 + fin) spans) words tags lat z0 (ω :: ωs) s := by
  have accepts := rDirectComplete_at children hK params seed circuits B T words tags fitsK
    hrows hend rest spans fits lat z0 (ω :: ωs) valid short
  obtain ⟨p, proof, pending, rooted, absent, same, last, light, refresh⟩ :=
    rScheme_directAccWith children hK params seed circuits B T _
      (rSpanLays 126071 (1 + 4 + 4 + fin) spans) words tags fitsK (Duplex.poseidonZ Q) lat _ _
      (rDeployed_complete_with children hK params seed circuits B T hrows hend rest spans
        words fits)
      (rBaseCert_verified children hK params seed circuits B T _
        (rSpanLays 126071 (1 + 4 + 4 + fin) spans) words (Duplex.poseidonZ Q))
      z0 ω ωs valid short
  have held : ∀ p', some p = some p' → p' = p := fun _ eq => (Option.some.inj eq).symm
  rw [← rProveDirectAt] at proof
  unfold HiddenAcceptsRun
  intro R D claim
  have only : ∀ kind, ¬kindIndex kind < s.hosted → p.close.acc kind = none := fun kind far => by
    cases kind
    · exact absurd hosted far
    · exact absent (early (le_antisymm (Nat.not_lt.mp far) hosted))
  have fitsClaim : AccClaimFits (rFolds children hK params seed circuits B)
      (rSideGadgets children params seed circuits B T)
      (rSpanLays 126071 (1 + 4 + 4 + fin) spans) words (rVerifierStep T)
      (rSystems children hK params seed circuits B T
        (rSideGadgets children params seed circuits B T)
        (rSpanLays 126071 (1 + 4 + 4 + fin) spans) words)
      Nat.one_pos 64 s.hosted claim := fun p' eq => by
    obtain rfl := held p' (proof.symm.trans eq)
    exact ⟨pending, only, rooted⟩
  have routed : (fun l => rRoutedCoinClaim children hK params seed circuits B T
      (rSideGadgets children params seed circuits B T)
      (rSpanLays 126071 (1 + 4 + 4 + fin) spans) words tags l claim) =
      fun l => rCoinClaim children hK params seed circuits B T
        (rSideGadgets children params seed circuits B T)
        (rSpanLays 126071 (1 + 4 + 4 + fin) spans) words tags l claim :=
    funext fun l => routedClaim_coinClaim _ _ _ _ _ _ _ _ l claim fun p' eq => by
      obtain rfl := held p' (proof.symm.trans eq)
      exact ⟨same, last⟩
  have complete := rHidden_complete children hK params seed circuits B T
    (rSideGadgets children params seed circuits B T)
    (rSpanLays 126071 (1 + 4 + 4 + fin) spans) words tags s claim proof accepts fitsClaim room
  rw [routed] at complete
  exact ⟨accepts, p, proof, only, light, refresh, complete⟩

end Scheme

/-- The statement of `V1RDirectCloseHiddenHonest` at a parameter list, a seed and any five
tags. -/
def V1RDirectCloseHiddenHonestAt (params : List ℕ) (seed : List UInt8) (T : V1Tags) :
    Prop :=
  ∀ (circuits : Slots (LaneStepCircuit Q 64 6 20 21 4))
    (B : Block Q 4) (spans : List Span) (words : Slots (List ℕ)),
    RStepFits 120278 126071 B spans → seventhRows B.rows ≤ 1768017 →
    let X := rSteps 9 nine_children params seed circuits B T
      (rSideGadgets 9 params seed circuits B T) (rLays spans) words
    let R := rScheme 9 nine_children params seed circuits B T
      (rSideGadgets 9 params seed circuits B T) (rLays spans) words
    ∀ (lat : ∀ kind, X.Layout kind) (z0 : X.shape.State) (ω : X.shape.Witness)
      (ωs : List X.shape.Witness), R.ScheduledRun base z0 (ω :: ωs) → (ω :: ωs).length < Q →
      ∀ s : AccShape, 1 ≤ s.hosted → (s.hosted = 1 → (ω :: ωs).length ≤ 4290) →
        HiddenAcceptsRun 9 nine_children params seed circuits B T (rLays spans) words params
          lat z0 (ω :: ωs) s

theorem v1RDirectCloseHiddenHonestAt (params : List ℕ) (seed : List UInt8)
    (T : V1Tags) : V1RDirectCloseHiddenHonestAt params seed T :=
  fun circuits B spans words fits block lat z0 ω ωs valid short s hosted early =>
    rHidden_honest 9 nine_children params seed circuits B T words params
      Params.TwoSlot.fits_nine (rDeployed_refresh params seed circuits B T).2
      (rDeployed_refresh params seed circuits B T).1 rRestFits_nine.1 spans fits
      lat z0 ω ωs valid short s hosted early (by
        have cells := rHiddenCells_both params seed circuits B T (rLays spans) words block
        unfold rHiddenBaseCubes rHiddenLightTowers rHiddenRefreshTowers at cells
        rw [ite_eq_left (by norm_num), ite_eq_left (by norm_num)] at cells
        exact cells)

/-- The statement of `V1RDirectCloseHiddenNonVacuous` at a parameter list, a seed and any
five tags. -/
def V1RDirectCloseHiddenNonVacuousAt (params : List ℕ) (seed : List UInt8)
    (T : V1Tags) : Prop :=
  RStepFits 120278 126071 chainApp.block chainApp.block.fields ∧
    seventhRows chainApp.block.rows ≤ 1768017 ∧
    ∀ (circuits : Slots (LaneStepCircuit Q 64 6 20 21 4))
      (words : Slots (List ℕ)) (n : ℕ), 0 < n → n < Q →
      let X := rSteps 9 nine_children params seed circuits chainApp.block T
        (rSideGadgets 9 params seed circuits chainApp.block T)
        (rLays chainApp.block.fields) words
      let R := rScheme 9 nine_children params seed circuits chainApp.block T
        (rSideGadgets 9 params seed circuits chainApp.block T)
        (rLays chainApp.block.fields) words
      ∃ (z0 : X.shape.State) (ωs : List X.shape.Witness),
        ωs.length = n ∧ R.ScheduledRun base z0 ωs ∧
          ∀ (lat : ∀ kind, X.Layout kind) (s : AccShape), 1 ≤ s.hosted →
            (s.hosted = 1 → n ≤ 4290) →
            HiddenAcceptsRun 9 nine_children params seed circuits chainApp.block T
              (rLays chainApp.block.fields) words params lat z0 ωs s

theorem v1RDirectCloseHiddenNonVacuousAt (params : List ℕ) (seed : List UInt8)
    (T : V1Tags) : V1RDirectCloseHiddenNonVacuousAt params seed T := by
  have block : seventhRows chainApp.block.rows ≤ 1768017 := chain_sevenths.trans (by norm_num)
  refine ⟨rStepFits_chain.1, block, fun circuits words n positive short => ?_⟩
  intro X R
  obtain ⟨ωs, length, run⟩ := exists_runOnSchedule R chainApp.witness
    (fun z => (chainApp.block_complete z).1) n fun _ => 0
  refine ⟨fun _ => 0, ωs, length, run, fun lat s hosted early => ?_⟩
  rcases ωs with _ | ⟨ω, ωs⟩
  · exact absurd length (by simp only [List.length_nil]; omega)
  · exact v1RDirectCloseHiddenHonestAt params seed T circuits chainApp.block
      chainApp.block.fields words rStepFits_chain.1 block lat _ ω ωs run (length ▸ short) s
      hosted (fun one => length ▸ early one)

/-- The statement of `V1RDirectCloseHiddenHonestTen` at a parameter list, a seed and any five
tags. -/
def V1RDirectCloseHiddenHonestTenAt (params : List ℕ) (seed : List UInt8) (T : V1Tags) :
    Prop :=
  ∀ (circuits : Slots (LaneStepCircuit Q 64 6 20 21 4))
    (B : Block Q 4) (spans : List Span) (words : Slots (List ℕ)),
    RStepFits 120278 126071 B spans → seventhRows B.rows ≤ 1749425 →
    let X := rSteps 10 ten_children params seed circuits B T
      (rSideGadgets 10 params seed circuits B T) (rLaysTen spans) words
    let R := rScheme 10 ten_children params seed circuits B T
      (rSideGadgets 10 params seed circuits B T) (rLaysTen spans) words
    ∀ (lat : ∀ kind, X.Layout kind) (z0 : X.shape.State) (ω : X.shape.Witness)
      (ωs : List X.shape.Witness), R.ScheduledRun base z0 (ω :: ωs) → (ω :: ωs).length < Q →
      ∀ s : AccShape, 1 ≤ s.hosted → (s.hosted = 1 → (ω :: ωs).length ≤ 4290) →
        HiddenAcceptsRun 10 ten_children params seed circuits B T (rLaysTen spans) words params
          lat z0 (ω :: ωs) s

theorem v1RDirectCloseHiddenHonestTenAt (params : List ℕ) (seed : List UInt8)
    (T : V1Tags) : V1RDirectCloseHiddenHonestTenAt params seed T :=
  fun circuits B spans words fits block lat z0 ω ωs valid short s hosted early =>
    rHidden_honest 10 ten_children params seed circuits B T words params
      Params.TwoSlot.fits_ten (rDeployed_refresh_ten params seed circuits B T).2
      (rDeployed_refresh_ten params seed circuits B T).1 rRestFits_ten.1 spans fits
      lat z0 ω ωs valid short s hosted early (by
        have cells := rHiddenCells_both_ten params seed circuits B T (rLaysTen spans) words block
        unfold rHiddenBaseCubes rHiddenLightTowers rHiddenRefreshTowers at cells
        rw [ite_eq_left (by norm_num), ite_eq_left (by norm_num)] at cells
        exact cells)

/-- The statement of `V1RDirectCloseHiddenNonVacuousTen` at a parameter list, a seed and any
five tags. -/
def V1RDirectCloseHiddenNonVacuousTenAt (params : List ℕ) (seed : List UInt8)
    (T : V1Tags) : Prop :=
  RStepFits 120278 126071 chainApp.block chainApp.block.fields ∧
    seventhRows chainApp.block.rows ≤ 1749425 ∧
    ∀ (circuits : Slots (LaneStepCircuit Q 64 6 20 21 4))
      (words : Slots (List ℕ)) (n : ℕ), 0 < n → n < Q →
      let X := rSteps 10 ten_children params seed circuits chainApp.block T
        (rSideGadgets 10 params seed circuits chainApp.block T)
        (rLaysTen chainApp.block.fields) words
      let R := rScheme 10 ten_children params seed circuits chainApp.block T
        (rSideGadgets 10 params seed circuits chainApp.block T)
        (rLaysTen chainApp.block.fields) words
      ∃ (z0 : X.shape.State) (ωs : List X.shape.Witness),
        ωs.length = n ∧ R.ScheduledRun base z0 ωs ∧
          ∀ (lat : ∀ kind, X.Layout kind) (s : AccShape), 1 ≤ s.hosted →
            (s.hosted = 1 → n ≤ 4290) →
            HiddenAcceptsRun 10 ten_children params seed circuits chainApp.block T
              (rLaysTen chainApp.block.fields) words params lat z0 ωs s

theorem v1RDirectCloseHiddenNonVacuousTenAt (params : List ℕ) (seed : List UInt8)
    (T : V1Tags) : V1RDirectCloseHiddenNonVacuousTenAt params seed T := by
  have block : seventhRows chainApp.block.rows ≤ 1749425 := chain_sevenths.trans (by norm_num)
  refine ⟨rStepFits_chain.1, block, fun circuits words n positive short => ?_⟩
  intro X R
  obtain ⟨ωs, length, run⟩ := exists_runOnSchedule R chainApp.witness
    (fun z => (chainApp.block_complete z).1) n fun _ => 0
  refine ⟨fun _ => 0, ωs, length, run, fun lat s hosted early => ?_⟩
  rcases ωs with _ | ⟨ω, ωs⟩
  · exact absurd length (by simp only [List.length_nil]; omega)
  · exact v1RDirectCloseHiddenHonestTenAt params seed T circuits chainApp.block
      chainApp.block.fields words rStepFits_chain.1 block lat _ ω ωs run (length ▸ short) s
      hosted (fun one => length ▸ early one)

/-- **The game of the register with committed points accepts the honest prover of a run, with
9 children, on Poseidon2.** The step circuits are the deployed ones. Take any base list and
seed, at the deployed words and tags, a block that fits with its spans from row 120,278 and
column 126,071 and has at most 1,768,017 rows whose seventh form is written, a run on the
schedule of `1 ≤ n < q` steps and a shape of the register that hosts an accumulator:
`oneAccumulatorShape` for `n ≤ 4290`, `bothAccumulatorsShape` for every `n`. For the claim
with the final proof `rProveDirectAt` of the run (`HiddenAcceptsRun`):

* the clear final verifier `DirectCloseAccepts` accepts it on Poseidon2;
* the game of `rHidden`, of degree 4, with the weights `rHiddenCube` and `rHiddenTowerCube` of
  the cell map, accepts with probability 1 a transcript whose clear claim is the claim with the
  honest openings at the drawn elements, whose declared words are the codewords of the
  accumulators' messages, that has the relaxed final predicate there and is spot-checked.

The prover's main table is `hiddenTable`. No table is among the hypotheses. The bound on the
block is the room for the cubes of both kinds after the trees, which the table writes at every
shape. The lattice prover's layouts `lat` are an argument. The opening of the table is not
part of this statement. -/
def V1RDirectCloseHiddenHonest : Prop :=
  AtDeployed V1RDirectCloseHiddenHonestAt

theorem v1RDirectCloseHiddenHonest : V1RDirectCloseHiddenHonest := fun _ _ =>
  v1RDirectCloseHiddenHonestAt _ _ _

/-- **The register with committed points is cleared, and the game's verifier accepts**:
`V1RDirectCloseHiddenHonest` is not empty. The reference block fits on its `field` spans and
has at most 154 rows whose seventh form is written, and for every base list, seed, circuits
and lane words, at the deployed words and tags, and every `1 ≤ n < q`, there are an initial
state and witnesses of a run on the schedule of `n` steps of the reference application
`chainApp` such that, on every choice of lattice layouts and at every shape that hosts the
run's accumulators, the clear final verifier accepts the honest claim on Poseidon2 and the
game of `rHidden` accepts with probability 1. From 66 steps the final proof holds an
accumulator of the light kind and from 4,291 steps one of the refresh kind, so the tower
members, the trees of the points and the linear claims on the accumulators' tables are
exercised. So the bound of `V1RDirectCloseHidden` is on a verifier that accepts. -/
def V1RDirectCloseHiddenNonVacuous : Prop :=
  AtDeployed V1RDirectCloseHiddenNonVacuousAt

theorem v1RDirectCloseHiddenNonVacuous : V1RDirectCloseHiddenNonVacuous := fun _ _ =>
  v1RDirectCloseHiddenNonVacuousAt _ _ _

/-- **The same with 10 children**, for a block with at most 1,749,425 rows whose seventh form
is written. -/
def V1RDirectCloseHiddenHonestTen : Prop :=
  AtDeployed V1RDirectCloseHiddenHonestTenAt

theorem v1RDirectCloseHiddenHonestTen : V1RDirectCloseHiddenHonestTen := fun _ _ =>
  v1RDirectCloseHiddenHonestTenAt _ _ _

/-- **The same with 10 children.** -/
def V1RDirectCloseHiddenNonVacuousTen : Prop :=
  AtDeployed V1RDirectCloseHiddenNonVacuousTenAt

theorem v1RDirectCloseHiddenNonVacuousTen : V1RDirectCloseHiddenNonVacuousTen := fun _ _ =>
  v1RDirectCloseHiddenNonVacuousTenAt _ _ _

end ProtogaLattice.Tests.TwoSlotRDirectCloseHiddenHonest

#audit_axioms ProtogaLattice.Tests.TwoSlotRDirectCloseHiddenHonest.rHiddenMap
#audit_axioms ProtogaLattice.Tests.TwoSlotRDirectCloseHiddenHonest.rHidden_complete
#audit_axioms ProtogaLattice.Tests.TwoSlotRDirectCloseHiddenHonest.rHidden_honest
#audit_axioms ProtogaLattice.Tests.TwoSlotRDirectCloseHiddenHonest.v1RDirectCloseHiddenHonestAt
#audit_axioms ProtogaLattice.Tests.TwoSlotRDirectCloseHiddenHonest.v1RDirectCloseHiddenNonVacuousAt
#audit_axioms ProtogaLattice.Tests.TwoSlotRDirectCloseHiddenHonest.v1RDirectCloseHiddenHonestTenAt
#audit_axioms
    ProtogaLattice.Tests.TwoSlotRDirectCloseHiddenHonest.v1RDirectCloseHiddenNonVacuousTenAt
#audit_axioms ProtogaLattice.Tests.TwoSlotRDirectCloseHiddenHonest.v1RDirectCloseHiddenHonest
#audit_axioms ProtogaLattice.Tests.TwoSlotRDirectCloseHiddenHonest.v1RDirectCloseHiddenNonVacuous
#audit_axioms ProtogaLattice.Tests.TwoSlotRDirectCloseHiddenHonest.v1RDirectCloseHiddenHonestTen
#audit_axioms
    ProtogaLattice.Tests.TwoSlotRDirectCloseHiddenHonest.v1RDirectCloseHiddenNonVacuousTen
