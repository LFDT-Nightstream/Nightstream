import tests.V1R.TwoSlotRDirectCloseAligned
import tests.V1R.TwoSlotRDirectCloseHiddenHonest
import tests.Meta.AxiomAudit

/-!
# Variant R at its sizes: the register on an aligned map accepts the honest prover

Decision record: `paper/decisions/DR-051-final-proof-size-reduction.md`, section 15.

`tests/V1R/TwoSlotRDirectCloseAligned.lean` constructs the register `rAligned` on a cell map
whose cells committed before the challenges are in aligned blocks. Here its weights are those
of the map and the honest prover is accepted. The prover's main table is `hiddenTable` at the
map's bases, with the 408 cells of the points exchanged with the 408 cells after the first
table. No table is among the hypotheses.

* `rAlignedCube`, `rAlignedTowerCube`: **the weights**, on the cube cells from the trees' end.
* `AlignedRoom`, `rAlignedMap`: the cubes of both kinds end inside the `2^29` cells, and then
  the ranges are a cell map (`CellMap`).
* `rAligned_complete`: **completeness at a shape.**
* `AlignedAcceptsRun`, `rAligned_honest`: **the game accepts the honest prover of a run on
  Poseidon2.**
* `V1RAlignedHonestAt`, `V1RAlignedHonestTenAt`, `V1RDirectCloseAlignedHonest`,
  `V1RDirectCloseAlignedHonestTen`: the same at the deployed instance on each of the three
  maps, for a block within the map's bound on the rows whose seventh form is written.
* `V1RAlignedNonVacuousAt`, `V1RAlignedNonVacuousTenAt`, `V1RDirectCloseAlignedNonVacuous`,
  `V1RDirectCloseAlignedNonVacuousTen`: **the register is cleared on each map**: valid runs of
  the reference application exist that the game accepts, with the accumulators present.
-/

namespace ProtogaLattice.Tests.TwoSlotRDirectCloseAlignedHonest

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
  ProtogaLattice.Tests.TwoSlotRDirectCloseHiddenHonest
  ProtogaLattice.Tests.TwoSlotRDirectCloseAligned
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

/-- **The weights of the cube lanes on an aligned map**, before the points' cells are
exchanged: lane `t` at row `i` reads the cell `Register.cubeCell` of the row, from the end of
the trees' `2^19` cells from `tbase`, for 65 slots a kind and a lane of `rAccLaneRows` rows. -/
noncomputable def rAlignedCube (tbase : ℕ) : Fin 3 → ℕ → ℕ → Fq2 Q 2 :=
  cubeAt (Register.cubeCell (fun kind => (𝐗).cs kind) (fun _ => 64 + 1) rAccLaneRows
    (tbase + 2 ^ 19))

/-- **The weights of the tower members on an aligned map**: `hiddenCube` on the cells after
the cube lanes'. -/
noncomputable def rAlignedTowerCube (tbase : ℕ) : CircuitKind → Fin 2 → ℕ → ℕ → Fq2 Q 2 :=
  hiddenCube 𝐆 Ms lays words 𝐙 64 rAccLaneRows (tbase + 2 ^ 19)

/-- **The cubes end inside the `2^29` cells**: the cube lanes' cells from the trees' end,
then four cells for each row with a seventh power of the light kind and of the refresh
kind. -/
def AlignedRoom (tbase : ℕ) : Prop :=
  tbase + 2 ^ 19 + Register.cubeCount (fun kind => (𝐗).cs kind) (fun _ => 64 + 1) rAccLaneRows +
    4 * sevenths ((𝐗).cs .light) + 4 * sevenths ((𝐗).cs .refresh) ≤ 2 ^ 29

/-- **The ranges of an aligned map are a cell map at variant R's sizes**, when the cubes end
inside the table: the positions' cells, the first table and the step slots end by `tbase`,
and the trees' `2^19` cells end where the cubes start. -/
theorem rAlignedMap (s : AccShape) {fbase tbase : ℕ} (bases : AlignedBases s.hosted fbase tbase)
    (room : AlignedRoom children hK params seed circuits B T Ms lays words tbase) :
    CellMap 𝐆 Ms lays words 𝐙 64 134 s.hosted 29 fbase (2 ^ 20) (2 ^ 21) 13 13 tbase
      rAccLaneRows (tbase + 2 ^ 19) := by
  have slots := bases.slots
  have group := bases.group
  refine ⟨?_, by omega, ?_, by norm_num, room⟩
  · norm_num at slots ⊢
    omega
  · norm_num at slots ⊢
    omega

/-- **The game of the register on an aligned map accepts, with probability 1, a claim that
the clear final verifier accepts on Poseidon2 and that fits the shape** (`AccClaimFits`), when
the cubes end inside the table (`AlignedRoom`). The register's weights are `rAlignedCube` and
`rAlignedTowerCube`, read at the exchanged cells. The accepted transcript's clear claim is
`rRoutedCoinClaim` of the claim at the drawn elements and its declared words are the codewords
of the accumulators' messages. No table is assumed. -/
theorem rAligned_complete (s : AccShape) {fbase tbase : ℕ}
    (bases : AlignedBases s.hosted fbase tbase) (claim : (𝐑).DirectCloseClaim (rSpot tags))
    {p : DirectCloseProof (𝐑).types (𝐑).shape (SpotOpenings (𝐑).steps (rSpot tags))}
    (proof : claim.proof = some p)
    (accepts : (𝐑).DirectCloseAccepts (rSpot tags) (Duplex.poseidonZ Q) claim)
    (fits : AccClaimFits 𝐆 Ms lays words 𝐙 𝐒 Nat.one_pos 64 s.hosted claim)
    (room : AlignedRoom children hK params seed circuits B T Ms lays words tbase) :
    prob (ensuring fun res => ∃ t, res = some t ∧
          RAccAccepted children hK params seed circuits B T Ms lays words tags
            (fun l => rRoutedCoinClaim children hK params seed circuits B T Ms lays words tags l
              claim)
            (accWords 𝐆 Ms lays words 𝐙 𝐒 Nat.one_pos p.close) t)
        (rAligned children hK params seed circuits B T Ms lays words tags s bases
          (rAlignedCube children hK params seed circuits B T Ms lays words tbase)
          (rAlignedTowerCube children hK params seed circuits B T Ms lays words tbase)).game
        (fun res => ∃ t, res = some t ∧
          RAccAccepted children hK params seed circuits B T Ms lays words tags
            (fun l => rRoutedCoinClaim children hK params seed circuits B T Ms lays words tags l
              claim)
            (accWords 𝐆 Ms lays words 𝐙 𝐒 Nat.one_pos p.close) t) = 1 :=
  hiddenRegister_moved_complete 𝐆 Ms lays words 𝐙 𝐒 Nat.one_pos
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
    (by norm_num)
    (by
      have slots := bases.slots
      norm_num at slots ⊢
      omega)
    (rSharedTerms children hK params seed T circuits B Ms lays words) _ _ claim proof accepts
    fits

/-- **The game of the register on an aligned map accepts the honest prover of a run**: with
the deployed side gadgets, at a shape, on Poseidon2, with the weights `rAlignedCube` and
`rAlignedTowerCube`, for the claim of the run `ωs` from `z0` with the final proof
`rProveDirectAt`,

* the clear final verifier `DirectCloseAccepts` accepts the claim;
* the final proof holds an accumulator of a hosted kind alone, one of the light kind when the
  run has at least 66 steps and one of the refresh kind when it has more than 4,290;
* the game of `rAligned` accepts with probability 1, under the strategy `ensuring`, a
  transcript whose clear claim is the claim with the honest openings at the drawn elements
  (`rCoinClaim`), whose declared words are the codewords of the accumulators' messages, whose
  clear claim has the relaxed final predicate at the drawn elements, and that is spot-checked
  (`RAccAccepted`). -/
def AlignedAcceptsRun
    (lat : ∀ kind, (rSteps children hK params seed circuits B T
      (rSideGadgets children params seed circuits B T) lays words).Layout kind)
    (z0 : (rSteps children hK params seed circuits B T
      (rSideGadgets children params seed circuits B T) lays words).shape.State)
    (ωs : List (rSteps children hK params seed circuits B T
      (rSideGadgets children params seed circuits B T) lays words).shape.Witness)
    (s : AccShape) {fbase tbase : ℕ} (bases : AlignedBases s.hosted fbase tbase) : Prop :=
  let R := rScheme children hK params seed circuits B T
    (rSideGadgets children params seed circuits B T) lays words
  let D := rAligned children hK params seed circuits B T
    (rSideGadgets children params seed circuits B T) lays words tags s bases
    (rAlignedCube children hK params seed circuits B T
      (rSideGadgets children params seed circuits B T) lays words tbase)
    (rAlignedTowerCube children hK params seed circuits B T
      (rSideGadgets children params seed circuits B T) lays words tbase)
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

/-- **The game of the register on an aligned map accepts the honest prover of a run, on
Poseidon2**, when the cubes end inside the table (`AlignedRoom`): at
any number of children whose honest bound fits its digits, on the span layouts after the
refresh circuit's `rows` rows and `fin` columns, for every block that fits there with its
spans, every run on the schedule of `1 ≤ n < q` steps and every shape that hosts an accumulator:
    the
shape of the light kind's accumulator alone for `n ≤ 4290`, and the shape of both for every
`n`. -/
theorem rAligned_honest (fitsK : limit children Params.TwoSlot.cap ≤ digitRange children)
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
    (short : (ω :: ωs).length < Q) (s : AccShape) {fbase tbase : ℕ}
    (bases : AlignedBases s.hosted fbase tbase) (hosted : 1 ≤ s.hosted)
    (early : s.hosted = 1 → (ω :: ωs).length ≤ 4290)
    (room : AlignedRoom children hK params seed circuits B T
      (rSideGadgets children params seed circuits B T)
      (rSpanLays 126071 (1 + 4 + 4 + fin) spans) words tbase) :
    AlignedAcceptsRun children hK params seed circuits B T
      (rSpanLays 126071 (1 + 4 + 4 + fin) spans) words tags lat z0 (ω :: ωs) s bases := by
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
  unfold AlignedAcceptsRun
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
  have complete := rAligned_complete children hK params seed circuits B T
    (rSideGadgets children params seed circuits B T)
    (rSpanLays 126071 (1 + 4 + 4 + fin) spans) words tags s bases claim proof accepts fitsClaim
    room
  rw [routed] at complete
  exact ⟨accepts, p, proof, only, light, refresh, complete⟩

end Scheme

/-- The statement of `V1RDirectCloseAlignedHonest` on one map, at a parameter list, a seed and
any five tags: the map's bases `fbase` and `tbase` for the shapes that `hosts` allows, and the
bound on the block's rows whose seventh form is written. -/
def V1RAlignedHonestAt (fbase tbase bound : ℕ) (hosts : AccShape → Prop)
    (bases : ∀ s, hosts s → AlignedBases s.hosted fbase tbase) (params : List ℕ)
    (seed : List UInt8) (T : V1Tags) : Prop :=
  ∀ (circuits : Slots (LaneStepCircuit Q 64 6 20 21 4))
    (B : Block Q 4) (spans : List Span) (words : Slots (List ℕ)),
    RStepFits 120278 126071 B spans → seventhRows B.rows ≤ bound →
    let X := rSteps 9 nine_children params seed circuits B T
      (rSideGadgets 9 params seed circuits B T) (rLays spans) words
    let R := rScheme 9 nine_children params seed circuits B T
      (rSideGadgets 9 params seed circuits B T) (rLays spans) words
    ∀ (lat : ∀ kind, X.Layout kind) (z0 : X.shape.State) (ω : X.shape.Witness)
      (ωs : List X.shape.Witness), R.ScheduledRun base z0 (ω :: ωs) → (ω :: ωs).length < Q →
      ∀ (s : AccShape) (host : hosts s), 1 ≤ s.hosted →
        (s.hosted = 1 → (ω :: ωs).length ≤ 4290) →
        AlignedAcceptsRun 9 nine_children params seed circuits B T (rLays spans) words params
          lat z0 (ω :: ωs) s (bases s host)

theorem v1RAlignedHonestAt (fbase tbase bound : ℕ) (hosts : AccShape → Prop)
    (bases : ∀ s, hosts s → AlignedBases s.hosted fbase tbase)
    (fits : tbase + 2 ^ 19 + (103974891 + 69 * bound) ≤ 2 ^ 29) (params : List ℕ)
    (seed : List UInt8) (T : V1Tags) :
    V1RAlignedHonestAt fbase tbase bound hosts bases params seed T :=
  fun circuits B spans words fitsB block lat z0 ω ωs valid short s host hosted early =>
    rAligned_honest 9 nine_children params seed circuits B T words params
      Params.TwoSlot.fits_nine (rDeployed_refresh params seed circuits B T).2
      (rDeployed_refresh params seed circuits B T).1 rRestFits_nine.1 spans fitsB
      lat z0 ω ωs valid short s (bases s host) hosted early (by
        have cells := rAlignedCells_nine params seed circuits B T (rLays spans) words tbase
          bound block fits
        unfold rHiddenBaseCubes rHiddenLightTowers rHiddenRefreshTowers at cells
        rw [ite_eq_left (by norm_num), ite_eq_left (by norm_num)] at cells
        exact cells)

/-- The statement of `V1RDirectCloseAlignedNonVacuous` on one map. -/
def V1RAlignedNonVacuousAt (fbase tbase bound : ℕ) (hosts : AccShape → Prop)
    (bases : ∀ s, hosts s → AlignedBases s.hosted fbase tbase) (params : List ℕ)
    (seed : List UInt8) (T : V1Tags) : Prop :=
  RStepFits 120278 126071 chainApp.block chainApp.block.fields ∧
    seventhRows chainApp.block.rows ≤ bound ∧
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
          ∀ (lat : ∀ kind, X.Layout kind) (s : AccShape) (host : hosts s), 1 ≤ s.hosted →
            (s.hosted = 1 → n ≤ 4290) →
            AlignedAcceptsRun 9 nine_children params seed circuits chainApp.block T
              (rLays chainApp.block.fields) words params lat z0 ωs s (bases s host)

theorem v1RAlignedNonVacuousAt (fbase tbase bound : ℕ) (hosts : AccShape → Prop)
    (bases : ∀ s, hosts s → AlignedBases s.hosted fbase tbase) (reference : 154 ≤ bound)
    (fits : tbase + 2 ^ 19 + (103974891 + 69 * bound) ≤ 2 ^ 29) (params : List ℕ)
    (seed : List UInt8) (T : V1Tags) :
    V1RAlignedNonVacuousAt fbase tbase bound hosts bases params seed T := by
  have block : seventhRows chainApp.block.rows ≤ bound := chain_sevenths.trans reference
  refine ⟨rStepFits_chain.1, block, fun circuits words n positive short => ?_⟩
  intro X R
  obtain ⟨ωs, length, run⟩ := exists_runOnSchedule R chainApp.witness
    (fun z => (chainApp.block_complete z).1) n fun _ => 0
  refine ⟨fun _ => 0, ωs, length, run, fun lat s host hosted early => ?_⟩
  rcases ωs with _ | ⟨ω, ωs⟩
  · exact absurd length (by simp only [List.length_nil]; omega)
  · exact v1RAlignedHonestAt fbase tbase bound hosts bases fits params seed T circuits
      chainApp.block chainApp.block.fields words rStepFits_chain.1 block lat _ ω ωs run
      (length ▸ short) s host hosted (fun one => length ▸ early one)

/-- The statement of `V1RDirectCloseAlignedHonestTen` on one map. -/
def V1RAlignedHonestTenAt (fbase tbase bound : ℕ) (hosts : AccShape → Prop)
    (bases : ∀ s, hosts s → AlignedBases s.hosted fbase tbase) (params : List ℕ)
    (seed : List UInt8) (T : V1Tags) : Prop :=
  ∀ (circuits : Slots (LaneStepCircuit Q 64 6 20 21 4))
    (B : Block Q 4) (spans : List Span) (words : Slots (List ℕ)),
    RStepFits 120278 126071 B spans → seventhRows B.rows ≤ bound →
    let X := rSteps 10 ten_children params seed circuits B T
      (rSideGadgets 10 params seed circuits B T) (rLaysTen spans) words
    let R := rScheme 10 ten_children params seed circuits B T
      (rSideGadgets 10 params seed circuits B T) (rLaysTen spans) words
    ∀ (lat : ∀ kind, X.Layout kind) (z0 : X.shape.State) (ω : X.shape.Witness)
      (ωs : List X.shape.Witness), R.ScheduledRun base z0 (ω :: ωs) → (ω :: ωs).length < Q →
      ∀ (s : AccShape) (host : hosts s), 1 ≤ s.hosted →
        (s.hosted = 1 → (ω :: ωs).length ≤ 4290) →
        AlignedAcceptsRun 10 ten_children params seed circuits B T (rLaysTen spans) words params
          lat z0 (ω :: ωs) s (bases s host)

theorem v1RAlignedHonestTenAt (fbase tbase bound : ℕ) (hosts : AccShape → Prop)
    (bases : ∀ s, hosts s → AlignedBases s.hosted fbase tbase)
    (fits : tbase + 2 ^ 19 + (105257739 + 69 * bound) ≤ 2 ^ 29) (params : List ℕ)
    (seed : List UInt8) (T : V1Tags) :
    V1RAlignedHonestTenAt fbase tbase bound hosts bases params seed T :=
  fun circuits B spans words fitsB block lat z0 ω ωs valid short s host hosted early =>
    rAligned_honest 10 ten_children params seed circuits B T words params
      Params.TwoSlot.fits_ten (rDeployed_refresh_ten params seed circuits B T).2
      (rDeployed_refresh_ten params seed circuits B T).1 rRestFits_ten.1 spans fitsB
      lat z0 ω ωs valid short s (bases s host) hosted early (by
        have cells := rAlignedCells_ten params seed circuits B T (rLaysTen spans) words tbase
          bound block fits
        unfold rHiddenBaseCubes rHiddenLightTowers rHiddenRefreshTowers at cells
        rw [ite_eq_left (by norm_num), ite_eq_left (by norm_num)] at cells
        exact cells)

/-- The statement of `V1RDirectCloseAlignedNonVacuousTen` on one map. -/
def V1RAlignedNonVacuousTenAt (fbase tbase bound : ℕ) (hosts : AccShape → Prop)
    (bases : ∀ s, hosts s → AlignedBases s.hosted fbase tbase) (params : List ℕ)
    (seed : List UInt8) (T : V1Tags) : Prop :=
  RStepFits 120278 126071 chainApp.block chainApp.block.fields ∧
    seventhRows chainApp.block.rows ≤ bound ∧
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
          ∀ (lat : ∀ kind, X.Layout kind) (s : AccShape) (host : hosts s), 1 ≤ s.hosted →
            (s.hosted = 1 → n ≤ 4290) →
            AlignedAcceptsRun 10 ten_children params seed circuits chainApp.block T
              (rLaysTen chainApp.block.fields) words params lat z0 ωs s (bases s host)

theorem v1RAlignedNonVacuousTenAt (fbase tbase bound : ℕ) (hosts : AccShape → Prop)
    (bases : ∀ s, hosts s → AlignedBases s.hosted fbase tbase) (reference : 154 ≤ bound)
    (fits : tbase + 2 ^ 19 + (105257739 + 69 * bound) ≤ 2 ^ 29) (params : List ℕ)
    (seed : List UInt8) (T : V1Tags) :
    V1RAlignedNonVacuousTenAt fbase tbase bound hosts bases params seed T := by
  have block : seventhRows chainApp.block.rows ≤ bound := chain_sevenths.trans reference
  refine ⟨rStepFits_chain.1, block, fun circuits words n positive short => ?_⟩
  intro X R
  obtain ⟨ωs, length, run⟩ := exists_runOnSchedule R chainApp.witness
    (fun z => (chainApp.block_complete z).1) n fun _ => 0
  refine ⟨fun _ => 0, ωs, length, run, fun lat s host hosted early => ?_⟩
  rcases ωs with _ | ⟨ω, ωs⟩
  · exact absurd length (by simp only [List.length_nil]; omega)
  · exact v1RAlignedHonestTenAt fbase tbase bound hosts bases fits params seed T circuits
      chainApp.block chainApp.block.fields words rStepFits_chain.1 block lat _ ω ωs run
      (length ▸ short) s host hosted (fun one => length ▸ early one)

/-- **The game of the register on each aligned map accepts the honest prover of a run, with 9
children, on Poseidon2.** The step circuits are the deployed ones. Take any base list and
seed, at the deployed words and tags, a block that fits with its spans from row 120,278 and
column 126,071, a run on the schedule of `1 ≤ n < q` steps and a shape of the register that
hosts an accumulator: one accumulator for `n ≤ 4290`, both for every `n`. For the claim with
the final proof `rProveDirectAt` of the run (`AlignedAcceptsRun`) the clear final verifier
accepts on Poseidon2 and the game of `rAligned`, of degree 4, accepts with probability 1 a
transcript whose clear claim is the claim with the honest openings at the drawn elements,
whose declared words are the codewords of the accumulators' messages, that has the relaxed
final predicate there and is spot-checked. This holds

* on the map with one aligned block of `2^26` cells from `160 · 2^21`, at every shape, for a
  block with at most 430,703 rows whose seventh form is written;
* on the map with two aligned blocks of `2^25` cells from `144 · 2^21`, at every shape, for
  at most 916,999 such rows;
* on the map with one aligned block of `2^25` cells from `144 · 2^21`, at a shape with one
  accumulator, for at most 1,403,295 such rows.

The prover's main table is `hiddenTable` at the map's bases with the points' cells exchanged.
No table is among the hypotheses. Each bound is the room for the cubes of both kinds after the
trees, which the table writes at every shape. The opening of the table is not part of this
statement, and neither is that a block of cells is one committed group of the opening
argument. -/
def V1RDirectCloseAlignedHonest : Prop :=
  AtDeployed (V1RAlignedHonestAt (160 * 2 ^ 21) (192 * 2 ^ 21) 430703 (fun _ => True)
      fun s _ => bothBlockBases s) ∧
    AtDeployed (V1RAlignedHonestAt (144 * 2 ^ 21) (176 * 2 ^ 21) 916999 (fun _ => True)
      fun s _ => bothTablesBases s) ∧
    AtDeployed (V1RAlignedHonestAt (144 * 2 ^ 21) (160 * 2 ^ 21) 1403295
      (fun s => s.hosted ≤ 1) oneBlockBases)

theorem v1RDirectCloseAlignedHonest : V1RDirectCloseAlignedHonest :=
  ⟨fun _ _ => v1RAlignedHonestAt _ _ _ _ _ aligned_bounds.1 _ _ _,
    fun _ _ => v1RAlignedHonestAt _ _ _ _ _ aligned_bounds.2.2.2.2.1 _ _ _,
    fun _ _ => v1RAlignedHonestAt _ _ _ _ _ aligned_bounds.2.2.2.2.2.2.2.2.1 _ _ _⟩

/-- **The register is cleared on each aligned map, and the game's verifier accepts**:
`V1RDirectCloseAlignedHonest` is not empty. The reference block fits on its `field` spans and
has at most 154 rows whose seventh form is written, and for every base list, seed, circuits
and lane words, at the deployed words and tags, and every `1 ≤ n < q`, there are an initial
state and witnesses of a run on the schedule of `n` steps of the reference application
`chainApp` such that, on every choice of lattice layouts and at every shape that the map
allows and that hosts the run's accumulators, the clear final verifier accepts the honest
claim on Poseidon2 and the game of `rAligned` accepts with probability 1. From 66 steps the
final proof holds an accumulator of the light kind and from 4,291 steps one of the refresh
kind. -/
def V1RDirectCloseAlignedNonVacuous : Prop :=
  AtDeployed (V1RAlignedNonVacuousAt (160 * 2 ^ 21) (192 * 2 ^ 21) 430703 (fun _ => True)
      fun s _ => bothBlockBases s) ∧
    AtDeployed (V1RAlignedNonVacuousAt (144 * 2 ^ 21) (176 * 2 ^ 21) 916999 (fun _ => True)
      fun s _ => bothTablesBases s) ∧
    AtDeployed (V1RAlignedNonVacuousAt (144 * 2 ^ 21) (160 * 2 ^ 21) 1403295
      (fun s => s.hosted ≤ 1) oneBlockBases)

theorem v1RDirectCloseAlignedNonVacuous : V1RDirectCloseAlignedNonVacuous :=
  ⟨fun _ _ => v1RAlignedNonVacuousAt _ _ _ _ _ (by norm_num) aligned_bounds.1 _ _ _,
    fun _ _ => v1RAlignedNonVacuousAt _ _ _ _ _ (by norm_num) aligned_bounds.2.2.2.2.1 _ _ _,
    fun _ _ => v1RAlignedNonVacuousAt _ _ _ _ _ (by norm_num)
      aligned_bounds.2.2.2.2.2.2.2.2.1 _ _ _⟩

/-- **The same with 10 children**, for a block with at most 412,111, 898,407 and 1,384,703
rows whose seventh form is written. -/
def V1RDirectCloseAlignedHonestTen : Prop :=
  AtDeployed (V1RAlignedHonestTenAt (160 * 2 ^ 21) (192 * 2 ^ 21) 412111 (fun _ => True)
      fun s _ => bothBlockBases s) ∧
    AtDeployed (V1RAlignedHonestTenAt (144 * 2 ^ 21) (176 * 2 ^ 21) 898407 (fun _ => True)
      fun s _ => bothTablesBases s) ∧
    AtDeployed (V1RAlignedHonestTenAt (144 * 2 ^ 21) (160 * 2 ^ 21) 1384703
      (fun s => s.hosted ≤ 1) oneBlockBases)

theorem v1RDirectCloseAlignedHonestTen : V1RDirectCloseAlignedHonestTen :=
  ⟨fun _ _ => v1RAlignedHonestTenAt _ _ _ _ _ aligned_bounds.2.2.1 _ _ _,
    fun _ _ => v1RAlignedHonestTenAt _ _ _ _ _ aligned_bounds.2.2.2.2.2.2.1 _ _ _,
    fun _ _ => v1RAlignedHonestTenAt _ _ _ _ _ aligned_bounds.2.2.2.2.2.2.2.2.2.2.1 _ _ _⟩

/-- **The same with 10 children.** -/
def V1RDirectCloseAlignedNonVacuousTen : Prop :=
  AtDeployed (V1RAlignedNonVacuousTenAt (160 * 2 ^ 21) (192 * 2 ^ 21) 412111 (fun _ => True)
      fun s _ => bothBlockBases s) ∧
    AtDeployed (V1RAlignedNonVacuousTenAt (144 * 2 ^ 21) (176 * 2 ^ 21) 898407 (fun _ => True)
      fun s _ => bothTablesBases s) ∧
    AtDeployed (V1RAlignedNonVacuousTenAt (144 * 2 ^ 21) (160 * 2 ^ 21) 1384703
      (fun s => s.hosted ≤ 1) oneBlockBases)

theorem v1RDirectCloseAlignedNonVacuousTen : V1RDirectCloseAlignedNonVacuousTen :=
  ⟨fun _ _ => v1RAlignedNonVacuousTenAt _ _ _ _ _ (by norm_num) aligned_bounds.2.2.1 _ _ _,
    fun _ _ => v1RAlignedNonVacuousTenAt _ _ _ _ _ (by norm_num)
      aligned_bounds.2.2.2.2.2.2.1 _ _ _,
    fun _ _ => v1RAlignedNonVacuousTenAt _ _ _ _ _ (by norm_num)
      aligned_bounds.2.2.2.2.2.2.2.2.2.2.1 _ _ _⟩

end ProtogaLattice.Tests.TwoSlotRDirectCloseAlignedHonest

#audit_axioms ProtogaLattice.Tests.TwoSlotRDirectCloseAlignedHonest.rAlignedMap
#audit_axioms ProtogaLattice.Tests.TwoSlotRDirectCloseAlignedHonest.rAligned_complete
#audit_axioms ProtogaLattice.Tests.TwoSlotRDirectCloseAlignedHonest.rAligned_honest
#audit_axioms ProtogaLattice.Tests.TwoSlotRDirectCloseAlignedHonest.v1RAlignedHonestAt
#audit_axioms ProtogaLattice.Tests.TwoSlotRDirectCloseAlignedHonest.v1RAlignedNonVacuousAt
#audit_axioms ProtogaLattice.Tests.TwoSlotRDirectCloseAlignedHonest.v1RAlignedHonestTenAt
#audit_axioms ProtogaLattice.Tests.TwoSlotRDirectCloseAlignedHonest.v1RAlignedNonVacuousTenAt
#audit_axioms ProtogaLattice.Tests.TwoSlotRDirectCloseAlignedHonest.v1RDirectCloseAlignedHonest
#audit_axioms ProtogaLattice.Tests.TwoSlotRDirectCloseAlignedHonest.v1RDirectCloseAlignedNonVacuous
#audit_axioms ProtogaLattice.Tests.TwoSlotRDirectCloseAlignedHonest.v1RDirectCloseAlignedHonestTen
#audit_axioms ProtogaLattice.Tests.TwoSlotRDirectCloseAlignedHonest.v1RDirectCloseAlignedNonVacuousTen
