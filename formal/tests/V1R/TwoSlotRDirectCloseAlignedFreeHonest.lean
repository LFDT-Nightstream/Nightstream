import tests.V1R.TwoSlotRDirectCloseAlignedSolvedHonest
import tests.V1R.TwoSlotRDirectCloseAlignedFree
import tests.Meta.AxiomAudit

/-!
# Variant R past the first refresh: the game whose first committed table is any table accepts
the honest prover, with any content of the cells that are not read

Decision record: `paper/decisions/DR-051-final-proof-size-reduction.md`, section 21.

`tests/V1R/TwoSlotRDirectCloseAlignedFree.lean` has the game of `rAlignedSolved` on a first
message that holds a table. Here the honest prover's first message holds the cells of the
final proof's accumulators at the cells that are read and any content `J` at every other
cell, and the game after that message accepts with probability 1. No table is among the
hypotheses.

* `rFreeFirst`, `rFreeFirst_junk`: **the honest first message with any content of the cells
  that are not read.**
* `rAlignedFree_complete`: **completeness at a shape, after that message.**
* `AlignedFreeAcceptsRun`, `rAlignedFree_honest`: **the game accepts the honest prover of a
  run on Poseidon2.**
* `nineRows`, `tenRows`, `V1RAlignedFreeHonestAt`, `V1RAlignedFreeHonestTenAt`,
  `V1RDirectCloseAlignedFreeHonest`, `V1RDirectCloseAlignedFreeHonestTen`: the same at the
  deployed instance on each of the three maps.
* `V1RAlignedFreeNonVacuousAt`, `V1RAlignedFreeNonVacuousTenAt`,
  `V1RDirectCloseAlignedFreeNonVacuous`, `V1RDirectCloseAlignedFreeNonVacuousTen`: **valid
  runs of the reference application exist that the game accepts** on each map, with any
  content of the cells that are not read.
-/

namespace ProtogaLattice.Tests.TwoSlotRDirectCloseAlignedFreeHonest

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
  ProtogaLattice.Tests.TwoSlotRDirectCloseAlignedHonest
  ProtogaLattice.Tests.TwoSlotRDirectCloseAlignedSolved
  ProtogaLattice.Tests.TwoSlotRDirectCloseAlignedSolvedHonest
  ProtogaLattice.Tests.TwoSlotRDirectCloseAlignedGroups
  ProtogaLattice.Tests.TwoSlotRDirectCloseAlignedFree
  ProtogaLattice.Tests.TwoSlotRCubeCount ProtogaLattice.Tests.TwoSlotRBlockFit
  ProtogaLattice.Tests.TwoSlotRSharedLane ProtogaLattice.Tests.AccVerifierR
  ProtogaLattice.Exec.IVC.DirectFresh ProtogaLattice.Exec.IVC.DirectFresh.SharedLane
open ProtogaLattice.Params.TwoSlot (limit digitRange)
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
set_option quotPrecheck false in
local notation "𝐖" => closeInputWidth 2 17 6 20 3 1 (rVerifierStep T).acc 4 64 16 134
local notation "𝐄" => Fq2 Q 2


/-- **The honest first message with a table, with any content of the cells that are not
read.** Its table holds the cells of the final proof's accumulators at the cells that
`freeCell` marks, and `J`'s cell at every other cell. It holds the statement, each
accumulator's `η` and the codewords of the accumulators' messages. -/
noncomputable def rFreeFirst (s : AccShape) (fbase : ℕ)
    (claim : (𝐑).DirectCloseClaim (rSpot tags))
    (p : DirectCloseProof (𝐑).types (𝐑).shape (SpotOpenings (𝐑).steps (rSpot tags)))
    (J : ℕ → ZMod Q) : TableFirst (𝐑).types.State 2 25 :=
  ⟨claim.steps, claim.z0, claim.zn,
    fun kind => ((accEntries 𝐆 Ms lays words 𝐙 𝐒 Nat.one_pos (algebraMap (ZMod Q) RField 2) p.close) kind).map fun t => t.1.claim.η,
    accWords 𝐆 Ms lays words 𝐙 𝐒 Nat.one_pos p.close,
    fun x => if freeCell s.hosted fbase 𝐖 (6 + 20) 25 21 (𝐙).acc.digest
        (fun kind => ((accEntries 𝐆 Ms lays words 𝐙 𝐒 Nat.one_pos (algebraMap (ZMod Q) RField 2) p.close) kind).isSome) x
      then accTable s.hosted fbase (accEntries 𝐆 Ms lays words 𝐙 𝐒 Nat.one_pos (algebraMap (ZMod Q) RField 2) p.close)
        (pointTable 𝐖 (accEntries 𝐆 Ms lays words 𝐙 𝐒 Nat.one_pos (algebraMap (ZMod Q) RField 2) p.close) 0) x
      else J x⟩

/-- **At a cell that is not read, the honest first message's table holds `J`'s cell.** -/
theorem rFreeFirst_junk (s : AccShape) (fbase : ℕ)
    (claim : (𝐑).DirectCloseClaim (rSpot tags))
    (p : DirectCloseProof (𝐑).types (𝐑).shape (SpotOpenings (𝐑).steps (rSpot tags)))
    (J : ℕ → ZMod Q) {x : ℕ}
    (out : freeCell s.hosted fbase 𝐖 (6 + 20) 25 21 (𝐙).acc.digest
      (fun kind => ((accEntries 𝐆 Ms lays words 𝐙 𝐒 Nat.one_pos (algebraMap (ZMod Q) RField 2) p.close) kind).isSome) x = false) :
    (rFreeFirst children hK params seed circuits B T Ms lays words tags s fbase claim p J).table x = J x :=
  ite_eq_right (Bool.ne_true_of_eq_false out)

/-- **After the honest first message with any content `J` of the cells that are not read,
the game on a map accepts, with probability 1, a claim that the clear final verifier accepts
on Poseidon2 and that fits the shape** (`AccClaimFits`), when the cubes end inside the table
(`AlignedRoom`). The accepted transcript is that of `rAlignedSolved_complete`. No table is
assumed. -/
theorem rAlignedFree_complete (μ : AlignedMap) (s : AccShape) (host : Hosts μ s)
    (claim : (𝐑).DirectCloseClaim (rSpot tags))
    {p : DirectCloseProof (𝐑).types (𝐑).shape (SpotOpenings (𝐑).steps (rSpot tags))}
    (proof : claim.proof = some p)
    (accepts : (𝐑).DirectCloseAccepts (rSpot tags) (Duplex.poseidonZ Q) claim)
    (fits : AccClaimFits 𝐆 Ms lays words 𝐙 𝐒 Nat.one_pos 64 s.hosted claim)
    (room : AlignedRoom children hK params seed circuits B T Ms lays words μ.tbase) (J : ℕ → ZMod Q) :
    prob (ensuring fun res => ∃ t, res = some t ∧
          RAccAccepted children hK params seed circuits B T Ms lays words tags
            (fun l => rRoutedCoinClaim children hK params seed circuits B T Ms lays words tags l
              claim)
            (accWords 𝐆 Ms lays words 𝐙 𝐒 Nat.one_pos p.close) t)
        ((rAlignedSolved children hK params seed circuits B T Ms lays words tags s (alignedMap_bases μ s host)
          (rAlignedCube children hK params seed circuits B T Ms lays words μ.tbase)
          (rAlignedTowerCube children hK params seed circuits B T Ms lays words μ.tbase)).freeAfter
        (rAlignedFree children hK params seed circuits B T Ms lays words tags μ s host
          (rAlignedCube children hK params seed circuits B T Ms lays words μ.tbase)
          (rAlignedTowerCube children hK params seed circuits B T Ms lays words μ.tbase))
          (rFreeFirst children hK params seed circuits B T Ms lays words tags s μ.fbase claim p J))
        (fun res => ∃ t, res = some t ∧
          RAccAccepted children hK params seed circuits B T Ms lays words tags
            (fun l => rRoutedCoinClaim children hK params seed circuits B T Ms lays words tags l
              claim)
            (accWords 𝐆 Ms lays words 𝐙 𝐒 Nat.one_pos p.close) t) = 1 :=
  ((hiddenSolved_free_moved_complete_on 𝐆 Ms lays words 𝐙 𝐒 Nat.one_pos
    (rAlignedAccSizes children hK params seed circuits B T Ms lays words s (alignedMap_bases μ s host))
    (rAlignedHiddenSizes children hK params seed circuits B T Ms lays words s (alignedMap_bases μ s host))
    (rAlignedTreeSizes (alignedMap_bases μ s host))
    (rAlignedMap children hK params seed circuits B T Ms lays words s (alignedMap_bases μ s host) room)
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
      have slots := (alignedMap_bases μ s host).slots
      norm_num at slots ⊢
      omega)
    (rSharedTerms children hK params seed T circuits B Ms lays words) _ _
    (Duplex.poseidonZ Q) (.of rfl) claim proof accepts fits _ _ _
    (fun x marked => ite_eq_left marked)).mono
      fun _ ⟨t, e, claimed, word, relaxed, spot, _⟩ => ⟨t, e, claimed, word, relaxed, spot⟩).prob_one

/-- **The game on a map whose first committed table is any table accepts the honest prover of
a run, with any content of the cells that are not read**: with the deployed side gadgets, at
a shape, on Poseidon2, with the weights `rAlignedCube` and `rAlignedTowerCube`, for the claim
of the run `ωs` from `z0` with the final proof `rProveDirectAt`,

* the clear final verifier `DirectCloseAccepts` accepts the claim;
* the final proof holds an accumulator of a hosted kind alone, one of the light kind when the
  run has at least 66 steps and one of the refresh kind when it has more than 4,290;
* for every table `J`, after the first message `rFreeFirst` whose table holds the
  accumulators' cells where they are read and `J`'s cell elsewhere, the game accepts with
  probability 1, under the strategy `ensuring`, the transcript of `AlignedSolvedAcceptsRun`
  (`RAccAccepted`). -/
def AlignedFreeAcceptsRun
    (lat : ∀ kind, (rSteps children hK params seed circuits B T
      (rSideGadgets children params seed circuits B T) lays words).Layout kind)
    (z0 : (rSteps children hK params seed circuits B T
      (rSideGadgets children params seed circuits B T) lays words).shape.State)
    (ωs : List (rSteps children hK params seed circuits B T
      (rSideGadgets children params seed circuits B T) lays words).shape.Witness)
    (μ : AlignedMap) (s : AccShape) (host : Hosts μ s) : Prop :=
  let R := rScheme children hK params seed circuits B T
    (rSideGadgets children params seed circuits B T) lays words
  let D := rAlignedSolved children hK params seed circuits B T
    (rSideGadgets children params seed circuits B T) lays words tags s (alignedMap_bases μ s host)
    (rAlignedCube children hK params seed circuits B T
      (rSideGadgets children params seed circuits B T) lays words μ.tbase)
    (rAlignedTowerCube children hK params seed circuits B T
      (rSideGadgets children params seed circuits B T) lays words μ.tbase)
  let Φ := rAlignedFree children hK params seed circuits B T
    (rSideGadgets children params seed circuits B T) lays words tags μ s host
    (rAlignedCube children hK params seed circuits B T
      (rSideGadgets children params seed circuits B T) lays words μ.tbase)
    (rAlignedTowerCube children hK params seed circuits B T
      (rSideGadgets children params seed circuits B T) lays words μ.tbase)
  let claim : R.DirectCloseClaim (rSpot tags) := ⟨ωs.length, z0, ωs.foldl R.scheme.step z0,
    rProveDirectAt children hK params seed circuits B T lays words tags lat z0 ωs⟩
  R.DirectCloseAccepts (rSpot tags) (Duplex.poseidonZ Q) claim ∧
    ∃ p, claim.proof = some p ∧
      (∀ kind, ¬kindIndex kind < s.hosted → p.close.acc kind = none) ∧
      (66 ≤ ωs.length → p.close.acc .light ≠ none) ∧
      (4290 < ωs.length → p.close.acc .refresh ≠ none) ∧
      ∀ J : ℕ → ZMod Q,
        prob (ensuring fun res => ∃ t, res = some t ∧
              RAccAccepted children hK params seed circuits B T
                (rSideGadgets children params seed circuits B T) lays words tags
                (fun l => rCoinClaim children hK params seed circuits B T
                  (rSideGadgets children params seed circuits B T) lays words tags l claim)
                (accWords (rFolds children hK params seed circuits B)
                  (rSideGadgets children params seed circuits B T) lays words (rVerifierStep T)
                  (rSystems children hK params seed circuits B T
                    (rSideGadgets children params seed circuits B T) lays words)
                  Nat.one_pos p.close) t)
            (D.freeAfter Φ (rFreeFirst children hK params seed circuits B T
              (rSideGadgets children params seed circuits B T) lays words tags s μ.fbase claim p J))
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

/-- **The game on a map whose first committed table is any table accepts the honest prover
of a run, on Poseidon2, with any content of the cells that are not read**, when the cubes end inside the table (`AlignedRoom`): at
any number of children whose honest bound fits its digits, on the span layouts after the
refresh circuit's `rows` rows and `fin` columns, for every block that fits there with its
spans, every run on the schedule of `1 ≤ n < q` steps and every shape that hosts an
accumulator: the shape of the light kind's accumulator alone for `n ≤ 4290`, and the shape of
both for every `n`. -/
theorem rAlignedFree_honest (fitsK : limit children Params.TwoSlot.cap ≤ digitRange children)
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
    (short : (ω :: ωs).length < Q) (μ : AlignedMap) (s : AccShape) (host : Hosts μ s)
    (hosted : 1 ≤ s.hosted)
    (early : s.hosted = 1 → (ω :: ωs).length ≤ 4290)
    (room : AlignedRoom children hK params seed circuits B T
      (rSideGadgets children params seed circuits B T)
      (rSpanLays 126071 (1 + 4 + 4 + fin) spans) words μ.tbase) :
    AlignedFreeAcceptsRun children hK params seed circuits B T
      (rSpanLays 126071 (1 + 4 + 4 + fin) spans) words tags lat z0 (ω :: ωs) μ s host := by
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
  unfold AlignedFreeAcceptsRun
  intro R D Φ claim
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
  refine ⟨accepts, p, proof, only, light, refresh, fun J => ?_⟩
  have complete := rAlignedFree_complete children hK params seed circuits B T
    (rSideGadgets children params seed circuits B T)
    (rSpanLays 126071 (1 + 4 + 4 + fin) spans) words tags μ s host claim proof accepts fitsClaim
    room J
  rw [routed] at complete
  exact complete

end Scheme

/-- **The bound of each map on the rows of a block whose seventh form is written, with 9
children**: the room for the cubes of both kinds after the trees. -/
def nineRows : AlignedMap → ℕ
  | .oneBlock => 430703
  | .twoTables => 916999
  | .oneAccumulator => 1403295

/-- **The same bound with 10 children.** -/
def tenRows : AlignedMap → ℕ
  | .oneBlock => 412111
  | .twoTables => 898407
  | .oneAccumulator => 1384703

/-- **The cubes fit after the trees of each map within its bound**, and the reference block's
154 rows are within every bound. -/
theorem alignedRows_fit (μ : AlignedMap) :
    μ.tbase + 2 ^ 19 + (103974891 + 69 * nineRows μ) ≤ 2 ^ 29 ∧
      μ.tbase + 2 ^ 19 + (105257739 + 69 * tenRows μ) ≤ 2 ^ 29 ∧
      154 ≤ nineRows μ ∧ 154 ≤ tenRows μ := by
  cases μ <;> decide

/-- The statement of `V1RDirectCloseAlignedFreeHonest` on one map, at a parameter list, a
seed and any five tags, for a block within the map's bound `nineRows`. -/
def V1RAlignedFreeHonestAt (μ : AlignedMap) (params : List ℕ) (seed : List UInt8)
    (T : V1Tags) : Prop :=
  ∀ (circuits : Slots (LaneStepCircuit Q 64 6 20 21 4))
    (B : Block Q 4) (spans : List Span) (words : Slots (List ℕ)),
    RStepFits 120278 126071 B spans → seventhRows B.rows ≤ nineRows μ →
    let X := rSteps 9 nine_children params seed circuits B T
      (rSideGadgets 9 params seed circuits B T) (rLays spans) words
    let R := rScheme 9 nine_children params seed circuits B T
      (rSideGadgets 9 params seed circuits B T) (rLays spans) words
    ∀ (lat : ∀ kind, X.Layout kind) (z0 : X.shape.State) (ω : X.shape.Witness)
      (ωs : List X.shape.Witness), R.ScheduledRun base z0 (ω :: ωs) → (ω :: ωs).length < Q →
      ∀ (s : AccShape) (host : Hosts μ s), 1 ≤ s.hosted →
        (s.hosted = 1 → (ω :: ωs).length ≤ 4290) →
        AlignedFreeAcceptsRun 9 nine_children params seed circuits B T (rLays spans) words
          params lat z0 (ω :: ωs) μ s host

theorem v1RAlignedFreeHonestAt (μ : AlignedMap) (params : List ℕ) (seed : List UInt8)
    (T : V1Tags) : V1RAlignedFreeHonestAt μ params seed T :=
  fun circuits B spans words fitsB block lat z0 ω ωs valid short s host hosted early =>
    rAlignedFree_honest 9 nine_children params seed circuits B T words params
      Params.TwoSlot.fits_nine (rDeployed_refresh params seed circuits B T).2
      (rDeployed_refresh params seed circuits B T).1 rRestFits_nine.1 spans fitsB
      lat z0 ω ωs valid short μ s host hosted early (by
        have cells := rAlignedCells_nine params seed circuits B T (rLays spans) words μ.tbase
          (nineRows μ) block (alignedRows_fit μ).1
        unfold rHiddenBaseCubes rHiddenLightTowers rHiddenRefreshTowers at cells
        rw [ite_eq_left (by norm_num), ite_eq_left (by norm_num)] at cells
        exact cells)

/-- The statement of `V1RDirectCloseAlignedFreeNonVacuous` on one map. -/
def V1RAlignedFreeNonVacuousAt (μ : AlignedMap) (params : List ℕ) (seed : List UInt8)
    (T : V1Tags) : Prop :=
  RStepFits 120278 126071 chainApp.block chainApp.block.fields ∧
    seventhRows chainApp.block.rows ≤ nineRows μ ∧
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
          ∀ (lat : ∀ kind, X.Layout kind) (s : AccShape) (host : Hosts μ s), 1 ≤ s.hosted →
            (s.hosted = 1 → n ≤ 4290) →
            AlignedFreeAcceptsRun 9 nine_children params seed circuits chainApp.block T
              (rLays chainApp.block.fields) words params lat z0 ωs μ s host

theorem v1RAlignedFreeNonVacuousAt (μ : AlignedMap) (params : List ℕ) (seed : List UInt8)
    (T : V1Tags) : V1RAlignedFreeNonVacuousAt μ params seed T := by
  have block : seventhRows chainApp.block.rows ≤ nineRows μ :=
    chain_sevenths.trans (alignedRows_fit μ).2.2.1
  refine ⟨rStepFits_chain.1, block, fun circuits words n positive short => ?_⟩
  intro X R
  obtain ⟨ωs, length, run⟩ := exists_runOnSchedule R chainApp.witness
    (fun z => (chainApp.block_complete z).1) n fun _ => 0
  refine ⟨fun _ => 0, ωs, length, run, fun lat s host hosted early => ?_⟩
  rcases ωs with _ | ⟨ω, ωs⟩
  · exact absurd length (by simp only [List.length_nil]; omega)
  · exact v1RAlignedFreeHonestAt μ params seed T circuits
      chainApp.block chainApp.block.fields words rStepFits_chain.1 block lat _ ω ωs run
      (length ▸ short) s host hosted (fun one => length ▸ early one)

/-- The statement of `V1RDirectCloseAlignedFreeHonestTen` on one map, at a parameter list, a
seed and any five tags, for a block within the map's bound `tenRows`. -/
def V1RAlignedFreeHonestTenAt (μ : AlignedMap) (params : List ℕ) (seed : List UInt8)
    (T : V1Tags) : Prop :=
  ∀ (circuits : Slots (LaneStepCircuit Q 64 6 20 21 4))
    (B : Block Q 4) (spans : List Span) (words : Slots (List ℕ)),
    RStepFits 120278 126071 B spans → seventhRows B.rows ≤ tenRows μ →
    let X := rSteps 10 ten_children params seed circuits B T
      (rSideGadgets 10 params seed circuits B T) (rLaysTen spans) words
    let R := rScheme 10 ten_children params seed circuits B T
      (rSideGadgets 10 params seed circuits B T) (rLaysTen spans) words
    ∀ (lat : ∀ kind, X.Layout kind) (z0 : X.shape.State) (ω : X.shape.Witness)
      (ωs : List X.shape.Witness), R.ScheduledRun base z0 (ω :: ωs) → (ω :: ωs).length < Q →
      ∀ (s : AccShape) (host : Hosts μ s), 1 ≤ s.hosted →
        (s.hosted = 1 → (ω :: ωs).length ≤ 4290) →
        AlignedFreeAcceptsRun 10 ten_children params seed circuits B T (rLaysTen spans) words
          params lat z0 (ω :: ωs) μ s host

theorem v1RAlignedFreeHonestTenAt (μ : AlignedMap) (params : List ℕ) (seed : List UInt8)
    (T : V1Tags) : V1RAlignedFreeHonestTenAt μ params seed T :=
  fun circuits B spans words fitsB block lat z0 ω ωs valid short s host hosted early =>
    rAlignedFree_honest 10 ten_children params seed circuits B T words params
      Params.TwoSlot.fits_ten (rDeployed_refresh_ten params seed circuits B T).2
      (rDeployed_refresh_ten params seed circuits B T).1 rRestFits_ten.1 spans fitsB
      lat z0 ω ωs valid short μ s host hosted early (by
        have cells := rAlignedCells_ten params seed circuits B T (rLaysTen spans) words μ.tbase
          (tenRows μ) block (alignedRows_fit μ).2.1
        unfold rHiddenBaseCubes rHiddenLightTowers rHiddenRefreshTowers at cells
        rw [ite_eq_left (by norm_num), ite_eq_left (by norm_num)] at cells
        exact cells)

/-- The statement of `V1RDirectCloseAlignedFreeNonVacuousTen` on one map. -/
def V1RAlignedFreeNonVacuousTenAt (μ : AlignedMap) (params : List ℕ) (seed : List UInt8)
    (T : V1Tags) : Prop :=
  RStepFits 120278 126071 chainApp.block chainApp.block.fields ∧
    seventhRows chainApp.block.rows ≤ tenRows μ ∧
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
          ∀ (lat : ∀ kind, X.Layout kind) (s : AccShape) (host : Hosts μ s), 1 ≤ s.hosted →
            (s.hosted = 1 → n ≤ 4290) →
            AlignedFreeAcceptsRun 10 ten_children params seed circuits chainApp.block T
              (rLaysTen chainApp.block.fields) words params lat z0 ωs μ s host

theorem v1RAlignedFreeNonVacuousTenAt (μ : AlignedMap) (params : List ℕ) (seed : List UInt8)
    (T : V1Tags) : V1RAlignedFreeNonVacuousTenAt μ params seed T := by
  have block : seventhRows chainApp.block.rows ≤ tenRows μ :=
    chain_sevenths.trans (alignedRows_fit μ).2.2.2
  refine ⟨rStepFits_chain.1, block, fun circuits words n positive short => ?_⟩
  intro X R
  obtain ⟨ωs, length, run⟩ := exists_runOnSchedule R chainApp.witness
    (fun z => (chainApp.block_complete z).1) n fun _ => 0
  refine ⟨fun _ => 0, ωs, length, run, fun lat s host hosted early => ?_⟩
  rcases ωs with _ | ⟨ω, ωs⟩
  · exact absurd length (by simp only [List.length_nil]; omega)
  · exact v1RAlignedFreeHonestTenAt μ params seed T circuits
      chainApp.block chainApp.block.fields words rStepFits_chain.1 block lat _ ω ωs run
      (length ▸ short) s host hosted (fun one => length ▸ early one)

/-- **The game whose first committed table is any table of the map's aligned blocks accepts
the honest prover of a run, on each aligned map, with 9 children, on Poseidon2.** The step
circuits are the deployed ones. Take any base list and seed, at the deployed words and tags,
any of the three maps, a block that fits with its spans from row 120,278 and column 126,071
and has at most `nineRows` rows whose seventh form is written (430,703, 916,999 and
1,403,295), a run on the schedule of `1 ≤ n < q` steps and a shape that the map hosts and
that hosts an accumulator: one accumulator for `n ≤ 4290`, both for every `n`. For the claim
with the final proof `rProveDirectAt` of the run (`AlignedFreeAcceptsRun`) the clear final
verifier accepts on Poseidon2, and for every table `J` of cells of `ℤ_q`, after the first
message whose table holds the accumulators' cells where the game reads them and `J`'s cell
at every other cell, the game accepts with probability 1 the transcript of
`V1RDirectCloseAlignedSolvedHonest`. No table is among the hypotheses. The commitments and
the opening argument are not part of this statement. -/
def V1RDirectCloseAlignedFreeHonest : Prop :=
  ∀ μ : AlignedMap, AtDeployed (V1RAlignedFreeHonestAt μ)

theorem v1RDirectCloseAlignedFreeHonest : V1RDirectCloseAlignedFreeHonest :=
  fun μ _ _ => v1RAlignedFreeHonestAt μ _ _ _

/-- **`V1RDirectCloseAlignedFreeHonest` is not empty**: on each map the reference block fits
and is within the map's bound, and for every `1 ≤ n < q` there are an initial state and
witnesses of a run on the schedule of `n` steps of the reference application `chainApp` that
the game accepts at every shape that the map hosts and that hosts the run's accumulators,
with any content of the cells that are not read. -/
def V1RDirectCloseAlignedFreeNonVacuous : Prop :=
  ∀ μ : AlignedMap, AtDeployed (V1RAlignedFreeNonVacuousAt μ)

theorem v1RDirectCloseAlignedFreeNonVacuous : V1RDirectCloseAlignedFreeNonVacuous :=
  fun μ _ _ => v1RAlignedFreeNonVacuousAt μ _ _ _

/-- **The same with 10 children**, for a block with at most `tenRows` rows whose seventh form
is written: 412,111, 898,407 and 1,384,703. -/
def V1RDirectCloseAlignedFreeHonestTen : Prop :=
  ∀ μ : AlignedMap, AtDeployed (V1RAlignedFreeHonestTenAt μ)

theorem v1RDirectCloseAlignedFreeHonestTen : V1RDirectCloseAlignedFreeHonestTen :=
  fun μ _ _ => v1RAlignedFreeHonestTenAt μ _ _ _

/-- **The same with 10 children.** -/
def V1RDirectCloseAlignedFreeNonVacuousTen : Prop :=
  ∀ μ : AlignedMap, AtDeployed (V1RAlignedFreeNonVacuousTenAt μ)

theorem v1RDirectCloseAlignedFreeNonVacuousTen : V1RDirectCloseAlignedFreeNonVacuousTen :=
  fun μ _ _ => v1RAlignedFreeNonVacuousTenAt μ _ _ _

end ProtogaLattice.Tests.TwoSlotRDirectCloseAlignedFreeHonest

#audit_axioms ProtogaLattice.Tests.TwoSlotRDirectCloseAlignedFreeHonest.rFreeFirst_junk
#audit_axioms ProtogaLattice.Tests.TwoSlotRDirectCloseAlignedFreeHonest.rAlignedFree_complete
#audit_axioms ProtogaLattice.Tests.TwoSlotRDirectCloseAlignedFreeHonest.rAlignedFree_honest
#audit_axioms ProtogaLattice.Tests.TwoSlotRDirectCloseAlignedFreeHonest.alignedRows_fit
#audit_axioms ProtogaLattice.Tests.TwoSlotRDirectCloseAlignedFreeHonest.v1RAlignedFreeHonestAt
#audit_axioms ProtogaLattice.Tests.TwoSlotRDirectCloseAlignedFreeHonest.v1RAlignedFreeNonVacuousAt
#audit_axioms ProtogaLattice.Tests.TwoSlotRDirectCloseAlignedFreeHonest.v1RAlignedFreeHonestTenAt
#audit_axioms ProtogaLattice.Tests.TwoSlotRDirectCloseAlignedFreeHonest.v1RAlignedFreeNonVacuousTenAt
#audit_axioms ProtogaLattice.Tests.TwoSlotRDirectCloseAlignedFreeHonest.v1RDirectCloseAlignedFreeHonest
#audit_axioms ProtogaLattice.Tests.TwoSlotRDirectCloseAlignedFreeHonest.v1RDirectCloseAlignedFreeNonVacuous
#audit_axioms ProtogaLattice.Tests.TwoSlotRDirectCloseAlignedFreeHonest.v1RDirectCloseAlignedFreeHonestTen
#audit_axioms ProtogaLattice.Tests.TwoSlotRDirectCloseAlignedFreeHonest.v1RDirectCloseAlignedFreeNonVacuousTen
