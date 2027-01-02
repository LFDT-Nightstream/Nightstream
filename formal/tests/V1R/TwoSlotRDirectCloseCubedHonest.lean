import ProtogaLattice.Proofs.IVC.Scheme.DirectCloseRegister.CubedHonest
import tests.V1R.TwoSlotRDirectCloseHonest
import tests.V1R.TwoSlotRCubeCount
import tests.Meta.AxiomAudit

/-!
# Variant R at its sizes: the register with cube members accepts the honest prover

Decision record: `paper/decisions/DR-051-final-proof-size-reduction.md`, section 10.
`tests/V1R/TwoSlotRDirectCloseCubed.lean` has the second register `rRegisterReduced`, of degree
4, for any weights of the cube lanes, and its game accepts a table that holds the cubes. Here
the weights are those of the sparse layout `rCubeLayout`, and the table is built from a clear
claim: the honest table with the cubes written in cells of `ℤ_q` inside the main table of the
shape. Nothing here is conditional on a table.

* `rCubeLayout`, `rCubeWeights`: **the layout of the cube cells and the cube lanes' weights.**
* `rRegisterLane_rows`, `rRegisterLane_columns`: the closing lane's rows and columns.
* `rRegisterReduced_honest_clears`, `rRegisterReduced_complete`: **completeness at a shape.**
* `RDirectCloseCubedComplete`, `V1RDirectCloseCubedComplete`,
  `V1RDirectCloseCubedCompleteTen`: **every claim with no hash accumulator that the clear
  final verifier accepts and that fits the shape, the second game accepts with probability
  1**, where the cube cells fit the shape's table.
* `CubedAcceptsRun`, `rRegisterReduced_honest`, `V1RDirectCloseCubedHonest`,
  `V1RDirectCloseCubedHonestTen`: **the second game accepts the honest prover of a run before
  its first refresh, on Poseidon2.**
* `V1RDirectCloseCubedShapes`, `V1RDirectCloseCubedShapesTen`: the same at the four shapes
  with no larger table, for a block within each shape's bound.
* `chain_sevenths`, `V1RDirectCloseCubedNonVacuous`, `V1RDirectCloseCubedNonVacuousTen`:
  **the second register is cleared**: for every `1 ≤ n ≤ 65` a run of `n` steps of the
  reference block has probability 1 of acceptance at each of the four shapes that hosts it.
-/

namespace ProtogaLattice.Tests.TwoSlotRDirectCloseCubedHonest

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
  ProtogaLattice.Tests.TwoSlotRSharedLane ProtogaLattice.Tests.AccVerifierR
open ProtogaLattice.Params.TwoSlot (limit digitRange)
open ProtogaLattice.Exec.IVC.DirectFresh ProtogaLattice.Exec.IVC.DirectFresh.SharedLane
  ProtogaLattice.Tests.TwoSlotRDirectCloseCubed ProtogaLattice.Tests.TwoSlotRCubeCount
  ProtogaLattice.Tests.TwoSlotRDirectCloseHonest ProtogaLattice.Tests.TwoSlotRBlockFit

attribute [local instance] fact_nonSquare_v1 fact_towerNonSquare_v1 fact_five_lt_v1
attribute [local instance high] neZero_64
local notation "Q" => Params.v1Modulus

section Scheme

variable (children : ℕ) (hK : children + 1 < 2 ^ 32) (params : List ℕ) (seed : List UInt8)
  (circuits : Slots (LaneStepCircuit Q 64 6 20 21 4)) (B : Block Q 4) (T : V1Tags)
  (Ms : CircuitKind → SideGadget) (lays : Slots (LaneLayoutC 21 (2 ^ 20) 64))
  (words : Slots (List ℕ)) (tags : List ℕ)

local notation "𝐒" => rSteps children hK params seed circuits B T Ms lays words
local notation "𝐑" => rScheme children hK params seed circuits B T Ms lays words

/-- **The layout of the cube cells at a shape**, from the cell `cubeBase`: one cell for each
row with a seventh power of each hosted slot of the light kind, then of the refresh kind, then
one for each of `rLaneRows` rows of the closing lane (`Register.cubeCell`). -/
noncomputable def rCubeLayout (s : RegisterShape) (cubeBase : ℕ) : Fin 3 → ℕ → Option ℕ :=
  Register.cubeCell (fun kind => (𝐒).cs kind) (registerCount s.cap s.both) (rLaneRows s.cap)
    cubeBase

/-- **The cube lanes' weights of the layout**: row `i` of cube `t` reads its one cell. -/
noncomputable def rCubeWeights (s : RegisterShape) (cubeBase : ℕ) : Fin 3 → ℕ → ℕ → Fq2 Q 2 :=
  cubeAt (rCubeLayout children hK params seed circuits B T Ms lays words s cubeBase)

/-- **The closing lane's rows and the `cap + 1` added rows are `rLaneRows`.** -/
theorem rRegisterLane_rows (s : RegisterShape)
    (P : ClosePublic RField (stepShape (rTwoSlot children params seed circuits B) rColumns).zw
      (6 + 20) 25 0) :
    (closeRows (cap := s.cap) (h := 16)
        (stepShape (rTwoSlot children params seed circuits B) rColumns)
        (rTags children params seed circuits B T) (rVerifierStep T).acc (rAcc_arity_pos T)
        (rAcc_arity_two T) (𝐑).scheme.key P).length + (s.cap + 1) = rLaneRows s.cap := by
  rw [closeRows_length]
  change closeLaneHeight (rVerifierStep T).acc 64 17 6 20 4 3 1 4 4 s.cap 8 26 8 25 16 0 + 11 +
    (s.cap + 1) = _
  rw [(closeLane_r_clear _ rfl rfl rfl s.cap).2]
  unfold rLaneRows
  omega

/-- **The closing lane's input columns and its own are `60,648 + 626 cap`.** -/
theorem rRegisterLane_columns (s : RegisterShape)
    (P : ClosePublic RField (stepShape (rTwoSlot children params seed circuits B) rColumns).zw
      (6 + 20) 25 0) :
    closeInputWidth 2 17 6 20 3 1 (rVerifierStep T).acc 4 s.cap 16 0 +
        closeWidth (cap := s.cap) (h := 16)
          (stepShape (rTwoSlot children params seed circuits B) rColumns)
          (rTags children params seed circuits B T) (rVerifierStep T).acc (rAcc_arity_pos T)
          (rAcc_arity_two T) (𝐑).scheme.key P = 60648 + 626 * s.cap := by
  rw [closeWidth_eq, closeInputWidth_r_clear 2 _ rfl rfl rfl]
  change _ + closeLaneWidth (rVerifierStep T).acc 64 17 6 20 4 3 1 4 4 s.cap 8 26 8 25 16 0 = _
  rw [(closeLane_r_clear _ rfl rfl rfl s.cap).1]
  omega

/-- **The honest main message with the cubes written clears the second register at variant
R's sizes.** At a shape and on any `O`, take a claim with a final proof that the clear final
verifier accepts on `O` and that fits the shape, and cube cells from `cubeBase` that fit the
shape's table (`CubesFit`). At each draw the prover has a main message, both depths and a
table of cells of `ℤ_q`, that clears the second register with the layout's weights at every
batching challenge, on a transcript whose clear claim is `rRoutedClaim` of the claim. -/
theorem rRegisterReduced_honest_clears (s : RegisterShape) (cubeBase : ℕ)
    (room : CubesFit s cubeBase (Register.cubeCount (fun kind => (𝐒).cs kind)
      (registerCount s.cap s.both) (rLaneRows s.cap)))
    (O : Block (ZMod Q) 12 4 → Block (ZMod Q) 12 4) (claim : (𝐑).DirectCloseClaim (rSpot tags))
    {p : DirectCloseProof (𝐑).types (𝐑).shape (SpotOpenings (𝐑).steps (rSpot tags))}
    (proof : claim.proof = some p) (accepts : (𝐑).DirectCloseAccepts (rSpot tags) O claim)
    (fits : ClaimFits (rFolds children hK params seed circuits B) Ms lays words
      (rVerifierStep T) (rSystems children hK params seed circuits B T Ms lays words)
      Nat.one_pos s.cap s.both claim) :
    let S := rRegisterSetup children hK params seed circuits B T Ms lays words tags s O
    let D := rRegisterReduced children hK params seed circuits B T Ms lays words tags s O
      (rCubeWeights children hK params seed circuits B T Ms lays words s cubeBase)
    ∀ (x : SpotCoins (rSpot tags)) (point : Fin 21 → Fq2 Q 2), ∃ m, ∀ batch,
      D.Clears ((𝐑).placesAt (rSpot tags) x.lists) (claim.steps, claim.z0, claim.zn) point m
          batch ∧
        Bundled (S.transcript (claim.steps, claim.z0, claim.zn) point m batch) ∧
        (S.transcript (claim.steps, claim.z0, claim.zn) point m batch).claim =
          rRoutedClaim children hK params seed circuits B T Ms lays words tags claim :=
  registerReduced_honest_clears _ _ _ _ _ _ _
    (rRegisterSizes children hK params seed circuits B T Ms lays words s) rfl
    (rCompiled_towerCoords _ _) (by norm_num) (rAcc_leaves_lt T) (rCompiled_accLeaves _ _)
    (fun _ => rfl)
    (fun kind => (rSharedLongest children hK params seed T circuits B Ms lays words kind).le)
    (algebraMap (ZMod Q) RField 2)
    (rCompactField children hK params seed T circuits B Ms lays words).1 2
    (fun i => (Fq4.towerBasis (q := Q) (r := 2)).coord i)
    (rCompactField children hK params seed T circuits B Ms lays words).2.1
    (rCompactField children hK params seed T circuits B Ms lays words).2.2 O
    (fun kind => (rSharedCubedLongest children hK params seed T circuits B Ms lays words kind).le)
    (rRegisterLane_inside children hK params seed circuits B T Ms lays words s)
    (rSharedTerms children hK params seed T circuits B Ms lays words) claim proof accepts fits
    (rLaneRows s.cap) cubeBase
    (fun P => (rRegisterLane_rows children hK params seed circuits B T Ms lays words s P).le)
    (fun P =>
      (rRegisterLane_columns children hK params seed circuits B T Ms lays words s P).le.trans
        (by
          have places := s.places
          rcases room.2 with gap | beyond
          · exact gap.1
          · omega))
    room.1 (room.2.imp And.right id)

/-- **The second game accepts, with probability 1, a claim that the clear final verifier
accepts and that fits the shape**, on a transcript whose clear claim is `rRoutedClaim` of the
claim. -/
theorem rRegisterReduced_complete (s : RegisterShape) (cubeBase : ℕ)
    (room : CubesFit s cubeBase (Register.cubeCount (fun kind => (𝐒).cs kind)
      (registerCount s.cap s.both) (rLaneRows s.cap)))
    (O : Block (ZMod Q) 12 4 → Block (ZMod Q) 12 4) (claim : (𝐑).DirectCloseClaim (rSpot tags))
    {p : DirectCloseProof (𝐑).types (𝐑).shape (SpotOpenings (𝐑).steps (rSpot tags))}
    (proof : claim.proof = some p) (accepts : (𝐑).DirectCloseAccepts (rSpot tags) O claim)
    (fits : ClaimFits (rFolds children hK params seed circuits B) Ms lays words
      (rVerifierStep T) (rSystems children hK params seed circuits B T Ms lays words)
      Nat.one_pos s.cap s.both claim) :
    let D := rRegisterReduced children hK params seed circuits B T Ms lays words tags s O
      (rCubeWeights children hK params seed circuits B T Ms lays words s cubeBase)
    prob (ensuring fun res => ∃ t, res = some t ∧ t.close.claim =
          rRoutedClaim children hK params seed circuits B T Ms lays words tags claim) D.game
        (fun res => ∃ t, res = some t ∧ t.close.claim =
          rRoutedClaim children hK params seed circuits B T Ms lays words tags claim) = 1 :=
  DirectCloseCoin.Reduced.game_complete_prob _
    (registerReduced_lossless _ _ _ _ _ _ _ _ _ _ _ _ _ _ _ _ _ _ _ _ _ _ _ _)
    (claim.steps, claim.z0, claim.zn) (fun t => t.claim = _)
    (rRegisterReduced_honest_clears children hK params seed circuits B T Ms lays words tags s
      cubeBase room O claim proof accepts fits)

/-- **The second game on the constructed setup accepts what the clear final verifier
accepts**, for a claim with no hash accumulator, at `children` children. At a parameter list,
a seed and five tags, take any circuits, block, side gadgets, lane layouts and lane words, a
shape of the register, any permutation `O`, and a first cube cell `cubeBase` such that the
cube cells of the layout fit the shape's table (`CubesFit`). Take a clear claim with a final
proof `p` such that

* the clear final verifier `DirectCloseAccepts` accepts the claim on `O`;
* the final proof holds no hash accumulator;
* each kind has at most the shape's `cap` pending steps;
* in a shape of the light kind alone, the last step is of the light kind and no step of the
  refresh kind is pending.

With `routed` the claim with each step's witness as its slot reads it (`rRoutedClaim`), and
the second register `rRegisterReduced` with the layout's weights `rCubeWeights`, of degree 4:

* the clear final verifier accepts `routed` on `O`;
* at each draw of the positions and the consistency point the prover has a main message, both
  depths and a table of cells of `ℤ_q`, that clears the second register at every batching
  challenge, on a transcript whose clear claim is `routed`;
* the second game accepts with probability 1, under the strategy `ensuring`, a transcript
  whose clear claim is `routed`;
* `routed` is the claim when each pending step and the last step is as its slot reads it.

The table is not a hypothesis: it is the honest table with the cubes written. -/
def RDirectCloseCubedComplete (children : ℕ) (hK : children + 1 < 2 ^ 32) (params : List ℕ)
    (seed : List UInt8) (T : V1Tags) : Prop :=
  ∀ (circuits : Slots (LaneStepCircuit Q 64 6 20 21 4)) (B : Block Q 4)
    (Ms : CircuitKind → SideGadget) (lays : Slots (LaneLayoutC 21 (2 ^ 20) 64))
    (words : Slots (List ℕ)) (s : RegisterShape) (cubeBase : ℕ)
    (O : Block (ZMod Q) 12 4 → Block (ZMod Q) 12 4),
    let X := rSteps children hK params seed circuits B T Ms lays words
    let R := rScheme children hK params seed circuits B T Ms lays words
    let S := rRegisterSetup children hK params seed circuits B T Ms lays words params s O
    let D := rRegisterReduced children hK params seed circuits B T Ms lays words params s O
      (rCubeWeights children hK params seed circuits B T Ms lays words s cubeBase)
    CubesFit s cubeBase (Register.cubeCount (fun kind => X.cs kind)
      (registerCount s.cap s.both) (rLaneRows s.cap)) →
    ∀ (claim : R.DirectCloseClaim (rSpot params))
      (p : DirectCloseProof R.types R.shape (SpotOpenings R.steps (rSpot params))),
      claim.proof = some p → R.DirectCloseAccepts (rSpot params) O claim →
      (∀ kind, p.close.acc kind = none) → (∀ kind, (p.close.pending kind).length ≤ s.cap) →
      (s.both = false →
        p.running.1.schedule.previous = .light ∧ p.close.pending .refresh = []) →
      let routed := rRoutedClaim children hK params seed circuits B T Ms lays words params claim
      D.degree = 4 ∧ R.DirectCloseAccepts (rSpot params) O routed ∧
        (∀ (x : SpotCoins (rSpot params)) (point : Fin 21 → Fq2 Q 2), ∃ m, ∀ batch,
          D.Clears (R.placesAt (rSpot params) x.lists) (claim.steps, claim.z0, claim.zn) point
              m batch ∧
            (S.transcript (claim.steps, claim.z0, claim.zn) point m batch).claim = routed) ∧
        prob (ensuring fun res => ∃ t, res = some t ∧ t.close.claim = routed) D.game
          (fun res => ∃ t, res = some t ∧ t.close.claim = routed) = 1 ∧
        ((∀ kind, (p.close.pending kind).map routedStep = p.close.pending kind) →
          routedStep p.close.last = p.close.last → routed = claim)

theorem rDirectCloseCubedComplete_of (T : V1Tags) :
    RDirectCloseCubedComplete children hK params seed T := by
  intro circuits B Ms lays words s cubeBase O X R S D room claim p proof accepts absent short
    light routed
  have fits : ClaimFits (rFolds children hK params seed circuits B) Ms lays words
      (rVerifierStep T) (rSystems children hK params seed circuits B T Ms lays words)
      Nat.one_pos s.cap s.both claim := fun p' held => by
    obtain rfl : p' = p := Option.some.inj (held.symm.trans proof)
    exact ⟨absent, short, light⟩
  refine ⟨rfl, routedClaim_accepts _ _ _ _ _ _ _ (fun _ => rfl) O claim accepts,
    fun x point => ?_,
    rRegisterReduced_complete children hK params seed circuits B T Ms lays words params s
      cubeBase room O claim proof accepts fits, fun pending last => routedClaim_eq _ _ _ _ _ _ _
        claim fun p' held => ?_⟩
  · obtain ⟨m, each⟩ := rRegisterReduced_honest_clears children hK params seed circuits B T Ms
      lays words params s cubeBase room O claim proof accepts fits x point
    exact ⟨m, fun batch => ⟨(each batch).1, (each batch).2.2⟩⟩
  · obtain rfl : p' = p := Option.some.inj (held.symm.trans proof)
    exact ⟨pending, last⟩

/-! ## The honest prover of a run before its first refresh -/

/-- **The second game on the constructed setup accepts the honest prover of a run**: with the
deployed side gadgets, at a shape and a first cube cell, on Poseidon2, for the claim of the
run `ωs` from `z0` with the final proof `rProveDirectAt`, and the second register with the
layout's weights,

* the one sum-check has degree 4;
* the clear final verifier `DirectCloseAccepts` accepts the claim;
* at each draw of the positions and the consistency point the prover has a main message that
  clears the second register at every batching challenge, on a transcript whose clear claim is
  the claim;
* the second game accepts with probability 1, under the strategy `ensuring`, a transcript
  whose clear claim is the claim. -/
def CubedAcceptsRun
    (lat : ∀ kind, (rSteps children hK params seed circuits B T
      (rSideGadgets children params seed circuits B T) lays words).Layout kind)
    (z0 : (rSteps children hK params seed circuits B T
      (rSideGadgets children params seed circuits B T) lays words).shape.State)
    (ωs : List (rSteps children hK params seed circuits B T
      (rSideGadgets children params seed circuits B T) lays words).shape.Witness)
    (s : RegisterShape) (cubeBase : ℕ) : Prop :=
  let R := rScheme children hK params seed circuits B T
    (rSideGadgets children params seed circuits B T) lays words
  let S := rRegisterSetup children hK params seed circuits B T
    (rSideGadgets children params seed circuits B T) lays words tags s (Duplex.poseidonZ Q)
  let D := rRegisterReduced children hK params seed circuits B T
    (rSideGadgets children params seed circuits B T) lays words tags s (Duplex.poseidonZ Q)
    (rCubeWeights children hK params seed circuits B T
      (rSideGadgets children params seed circuits B T) lays words s cubeBase)
  let claim : R.DirectCloseClaim (rSpot tags) := ⟨ωs.length, z0, ωs.foldl R.scheme.step z0,
    rProveDirectAt children hK params seed circuits B T lays words tags lat z0 ωs⟩
  D.degree = 4 ∧ R.DirectCloseAccepts (rSpot tags) (Duplex.poseidonZ Q) claim ∧
    (∀ (x : SpotCoins (rSpot tags)) (point : Fin 21 → Fq2 Q 2), ∃ m, ∀ batch,
      D.Clears (R.placesAt (rSpot tags) x.lists) (claim.steps, claim.z0, claim.zn) point m
          batch ∧
        (S.transcript (claim.steps, claim.z0, claim.zn) point m batch).claim = claim) ∧
    prob (ensuring fun res => ∃ t, res = some t ∧ t.close.claim = claim) D.game
      (fun res => ∃ t, res = some t ∧ t.close.claim = claim) = 1

/-- **The second game accepts the honest prover of a run before its first refresh, on
Poseidon2**: at any number of children whose honest bound fits its digits, on the span layouts
after the refresh circuit's `rows` rows and `fin` columns, for every block that fits there
with its spans, every run on the schedule of `1 ≤ n` steps, and every shape with at least
`n − 1` places whose table the cube cells from `cubeBase` fit. -/
theorem rRegisterReduced_honest
    (fitsK : limit children Params.TwoSlot.cap ≤ digitRange children) {rows fin : ℕ}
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
    (s : RegisterShape) (early : ωs.length ≤ s.cap) (cubeBase : ℕ)
    (room : CubesFit s cubeBase (rCubeCells children hK params seed circuits B T
      (rSpanLays 126071 (1 + 4 + 4 + fin) spans) words s)) :
    CubedAcceptsRun children hK params seed circuits B T
      (rSpanLays 126071 (1 + 4 + 4 + fin) spans) words tags lat z0 (ω :: ωs) s cubeBase := by
  have places := s.places
  have short : (ω :: ωs).length < Q := by
    have big : 66 < Q := by norm_num [Params.v1Modulus]
    simp only [List.length_cons]
    omega
  have accepts := rDirectComplete_at children hK params seed circuits B T words tags fitsK
    hrows hend rest spans fits lat z0 (ω :: ωs) valid short
  obtain ⟨p, proof, light, absent, pending, none, same, last⟩ :=
    rScheme_directEarlyWith children hK params seed circuits B T _
      (rSpanLays 126071 (1 + 4 + 4 + fin) spans) words tags fitsK (Duplex.poseidonZ Q) lat _ _
      (rDeployed_complete_with children hK params seed circuits B T hrows hend rest spans
        words fits)
      (rBaseCert_verified children hK params seed circuits B T _
        (rSpanLays 126071 (1 + 4 + 4 + fin) spans) words (Duplex.poseidonZ Q))
      z0 ω ωs valid (early.trans places)
  have held : ∀ p', some p = some p' → p' = p := fun _ eq => (Option.some.inj eq).symm
  rw [← rProveDirectAt] at proof
  unfold CubedAcceptsRun
  intro R S D claim
  have fitsClaim : ClaimFits (rFolds children hK params seed circuits B)
      (rSideGadgets children params seed circuits B T)
      (rSpanLays 126071 (1 + 4 + 4 + fin) spans) words (rVerifierStep T)
      (rSystems children hK params seed circuits B T
        (rSideGadgets children params seed circuits B T)
        (rSpanLays 126071 (1 + 4 + 4 + fin) spans) words)
      Nat.one_pos s.cap s.both claim := fun p' eq => by
    obtain rfl := held p' (proof.symm.trans eq)
    refine ⟨absent, fun kind => ?_, fun _ => ⟨light, none⟩⟩
    cases kind
    · exact pending.le.trans early
    · exact (congrArg List.length none).le.trans (Nat.zero_le _)
  have routed : rRoutedClaim children hK params seed circuits B T
      (rSideGadgets children params seed circuits B T)
      (rSpanLays 126071 (1 + 4 + 4 + fin) spans) words tags claim = claim :=
    routedClaim_eq _ _ _ _ _ _ _ claim fun p' eq => by
      obtain rfl := held p' (proof.symm.trans eq)
      exact ⟨same, last⟩
  have cleared := rRegisterReduced_honest_clears children hK params seed circuits B T
    (rSideGadgets children params seed circuits B T)
    (rSpanLays 126071 (1 + 4 + 4 + fin) spans) words tags s cubeBase room
    (Duplex.poseidonZ Q) claim proof accepts fitsClaim
  have complete := rRegisterReduced_complete children hK params seed circuits B T
    (rSideGadgets children params seed circuits B T)
    (rSpanLays 126071 (1 + 4 + 4 + fin) spans) words tags s cubeBase room
    (Duplex.poseidonZ Q) claim proof accepts fitsClaim
  rw [routed] at cleared complete
  refine ⟨rfl, accepts, fun x point => ?_, complete⟩
  obtain ⟨m, each⟩ := cleared x point
  exact ⟨m, fun batch => ⟨(each batch).1, (each batch).2.2⟩⟩

end Scheme


/-- **The second game on the constructed setup accepts what the clear final verifier accepts,
with 9 children**, for a claim with no hash accumulator: `RDirectCloseCubedComplete` at the
deployed words and tags, at every shape whose table the cube cells fit and on every `O`. -/
def V1RDirectCloseCubedComplete : Prop :=
  AtDeployed (RDirectCloseCubedComplete 9 nine_children)

theorem v1RDirectCloseCubedComplete : V1RDirectCloseCubedComplete := fun _ _ =>
  rDirectCloseCubedComplete_of 9 nine_children _ _ _

/-- **The same with 10 children.** -/
def V1RDirectCloseCubedCompleteTen : Prop :=
  AtDeployed (RDirectCloseCubedComplete 10 ten_children)

theorem v1RDirectCloseCubedCompleteTen : V1RDirectCloseCubedCompleteTen := fun _ _ =>
  rDirectCloseCubedComplete_of 10 ten_children _ _ _

/-- **The reference block has at most 154 rows whose seventh form is written**: its rows. -/
theorem chain_sevenths : seventhRows chainApp.block.rows ≤ 154 :=
  (seventhRows_le_length _).trans chainApp_block_sized.2.le

/-- The statement of `V1RDirectCloseCubedHonest` at a parameter list, a seed and any five
tags. -/
def V1RDirectCloseCubedHonestAt (params : List ℕ) (seed : List UInt8) (T : V1Tags) :
    Prop :=
  ∀ (circuits : Slots (LaneStepCircuit Q 64 6 20 21 4))
    (B : Block Q 4) (spans : List Span) (words : Slots (List ℕ)),
    RStepFits 120278 126071 B spans →
    let X := rSteps 9 nine_children params seed circuits B T
      (rSideGadgets 9 params seed circuits B T) (rLays spans) words
    let R := rScheme 9 nine_children params seed circuits B T
      (rSideGadgets 9 params seed circuits B T) (rLays spans) words
    ∀ (lat : ∀ kind, X.Layout kind) (z0 : X.shape.State) (ω : X.shape.Witness)
      (ωs : List X.shape.Witness), R.ScheduledRun base z0 (ω :: ωs) →
      ∀ (s : RegisterShape) (cubeBase : ℕ), ωs.length ≤ s.cap →
        CubesFit s cubeBase
          (rCubeCells 9 nine_children params seed circuits B T (rLays spans) words s) →
        CubedAcceptsRun 9 nine_children params seed circuits B T (rLays spans) words params
          lat z0 (ω :: ωs) s cubeBase

theorem v1RDirectCloseCubedHonestAt (params : List ℕ) (seed : List UInt8) (T : V1Tags) :
    V1RDirectCloseCubedHonestAt params seed T :=
  fun circuits B spans words fits lat z0 ω ωs valid s cubeBase early room =>
    rRegisterReduced_honest 9 nine_children params seed circuits B T words params
      Params.TwoSlot.fits_nine (rDeployed_refresh params seed circuits B T).2
      (rDeployed_refresh params seed circuits B T).1 rRestFits_nine.1 spans fits
      lat z0 ω ωs valid s early cubeBase room

/-- **The second game on the constructed setup accepts the honest prover of a run before its
first refresh, with 9 children, on Poseidon2.** The step circuits are the deployed ones. Take
any base list and seed, at the deployed words and tags, a block that fits with its spans from
row 120,278 and column 126,071, a run on the schedule of `n ≥ 1` steps, a shape of the
register with at least `n − 1` places a kind, and a first cube cell such that the cube cells
`rCubeCells` of the shape fit its table (`CubesFit`). For the claim with the final proof
`rProveDirectAt` of the run (`CubedAcceptsRun`), and the second register with the layout's
weights:

* the one sum-check has degree 4;
* the clear final verifier `DirectCloseAccepts` accepts the claim on Poseidon2;
* at each draw the prover has a main message that clears the second register at every
  batching challenge, on a transcript whose clear claim is the claim;
* the second game accepts with probability 1 a transcript whose clear claim is the claim.

Nothing is asked of the run but that it is valid, and no table is a hypothesis. -/
def V1RDirectCloseCubedHonest : Prop :=
  AtDeployed V1RDirectCloseCubedHonestAt

theorem v1RDirectCloseCubedHonest : V1RDirectCloseCubedHonest := fun _ _ =>
  v1RDirectCloseCubedHonestAt _ _ _

/-- The statement of `V1RDirectCloseCubedShapes` at a parameter list, a seed and any five
tags. -/
def V1RDirectCloseCubedShapesAt (params : List ℕ) (seed : List UInt8) (T : V1Tags) :
    Prop :=
  ∀ (circuits : Slots (LaneStepCircuit Q 64 6 20 21 4))
    (B : Block Q 4) (spans : List Span) (words : Slots (List ℕ)),
    RStepFits 120278 126071 B spans →
    let X := rSteps 9 nine_children params seed circuits B T
      (rSideGadgets 9 params seed circuits B T) (rLays spans) words
    let R := rScheme 9 nine_children params seed circuits B T
      (rSideGadgets 9 params seed circuits B T) (rLays spans) words
    ∀ (lat : ∀ kind, X.Layout kind) (z0 : X.shape.State) (ω : X.shape.Witness)
      (ωs : List X.shape.Witness), R.ScheduledRun base z0 (ω :: ωs) →
      (ωs.length ≤ 0 → seventhRows B.rows ≤ 1859620 →
        CubedAcceptsRun 9 nine_children params seed circuits B T (rLays spans) words params
          lat z0 (ω :: ωs) oneStepShape 60648) ∧
      (ωs.length ≤ 0 → seventhRows B.rows ≤ 4017420 →
        CubedAcceptsRun 9 nine_children params seed circuits B T (rLays spans) words params
          lat z0 (ω :: ωs) oneStepWideShape (2 * 2 ^ 21)) ∧
      (ωs.length ≤ 6 → seventhRows B.rows ≤ 161511 →
        CubedAcceptsRun 9 nine_children params seed circuits B T (rLays spans) words params
          lat z0 (ω :: ωs) sevenStepShape 64404) ∧
      (ωs.length ≤ 6 → seventhRows B.rows ≤ 2267863 →
        CubedAcceptsRun 9 nine_children params seed circuits B T (rLays spans) words params
          lat z0 (ω :: ωs) sevenStepWideShape (8 * 2 ^ 21)) ∧
      (ωs.length ≤ 64 → seventhRows B.rows ≤ 1878617 →
        CubedAcceptsRun 9 nine_children params seed circuits B T (rLays spans) words params
          lat z0 (ω :: ωs) beforeRefreshShape (66 * 2 ^ 21)) ∧
      (ωs.length ≤ 64 → seventhRows B.rows ≤ 2537199 →
        CubedAcceptsRun 9 nine_children params seed circuits B T (rLays spans) words params
          lat z0 (ω :: ωs) bothKindsShape (131 * 2 ^ 21))

theorem v1RDirectCloseCubedShapesAt (params : List ℕ) (seed : List UInt8) (T : V1Tags) :
    V1RDirectCloseCubedShapesAt params seed T := by
  intro circuits B spans words fits X R lat z0 ω ωs valid
  have each := v1RDirectCloseCubedHonestAt params seed T circuits B spans words fits lat
    z0 ω ωs valid
  exact ⟨fun early block => each oneStepShape _ early
      (rCubes_oneStep 9 nine_children params seed circuits B T _ words block),
    fun early block => each oneStepWideShape _ early
      (rCubes_oneStepWide 9 nine_children params seed circuits B T _ words block),
    fun early block => each sevenStepShape _ early
      (rCubes_sevenStep 9 nine_children params seed circuits B T _ words block),
    fun early block => each sevenStepWideShape _ early
      (rCubes_sevenStepWide 9 nine_children params seed circuits B T _ words block),
    fun early block => each beforeRefreshShape _ early
      (rCubes_beforeRefresh 9 nine_children params seed circuits B T _ words block),
    fun early block => each bothKindsShape _ early
      (rCubes_bothKinds params seed circuits B T _ words block)⟩

/-- **The honest prover is accepted at each shape with no larger table, with 9 children.**
At the deployed words and tags, for a block that fits the light circuit and a valid run, the
second game of degree 4 accepts the honest prover with probability 1 (`CubedAcceptsRun`)

* at `oneStepShape`, `2^22` cells, for a run of one step and a block with at most 1,859,620
  rows whose seventh form is written, the cubes between the closing lane and the slot;
* at `oneStepWideShape`, `2^23` cells, for a block with at most 4,017,420 such rows;
* at `sevenStepShape`, `2^24` cells, for a run of at most 7 steps and a block with at most
  161,511 such rows, the cubes between the closing lane and the slots;
* at `sevenStepWideShape`, `2^25` cells, for a block with at most 2,267,863 such rows;
* at `beforeRefreshShape`, `2^28` cells, for a run of at most 65 steps and a block with at
  most 1,878,617 such rows, the cubes past the 65 slots;
* at `bothKindsShape`, `2^29` cells, for a run of at most 65 steps and a block with at most
  2,537,199 such rows, the cubes past the 130 slots.

The rows of a block whose seventh form is written are at most its rows. -/
def V1RDirectCloseCubedShapes : Prop :=
  AtDeployed V1RDirectCloseCubedShapesAt

theorem v1RDirectCloseCubedShapes : V1RDirectCloseCubedShapes := fun _ _ =>
  v1RDirectCloseCubedShapesAt _ _ _

/-- The statement of `V1RDirectCloseCubedNonVacuous` at a parameter list, a seed and any
five tags. -/
def V1RDirectCloseCubedNonVacuousAt (params : List ℕ) (seed : List UInt8) (T : V1Tags) :
    Prop :=
  RStepFits 120278 126071 chainApp.block chainApp.block.fields ∧
    ∀ (circuits : Slots (LaneStepCircuit Q 64 6 20 21 4))
      (words : Slots (List ℕ)) (n : ℕ), 0 < n → n ≤ 65 →
      let X := rSteps 9 nine_children params seed circuits chainApp.block T
        (rSideGadgets 9 params seed circuits chainApp.block T)
        (rLays chainApp.block.fields) words
      let R := rScheme 9 nine_children params seed circuits chainApp.block T
        (rSideGadgets 9 params seed circuits chainApp.block T)
        (rLays chainApp.block.fields) words
      ∃ (z0 : X.shape.State) (ωs : List X.shape.Witness),
        ωs.length = n ∧ R.ScheduledRun base z0 ωs ∧
          ∀ lat : ∀ kind, X.Layout kind,
            (n ≤ 1 → CubedAcceptsRun 9 nine_children params seed circuits chainApp.block T
              (rLays chainApp.block.fields) words params lat z0 ωs oneStepShape 60648) ∧
            (n ≤ 7 → CubedAcceptsRun 9 nine_children params seed circuits chainApp.block T
              (rLays chainApp.block.fields) words params lat z0 ωs sevenStepShape 64404) ∧
            CubedAcceptsRun 9 nine_children params seed circuits chainApp.block T
              (rLays chainApp.block.fields) words params lat z0 ωs beforeRefreshShape
              (66 * 2 ^ 21) ∧
            CubedAcceptsRun 9 nine_children params seed circuits chainApp.block T
              (rLays chainApp.block.fields) words params lat z0 ωs bothKindsShape
              (131 * 2 ^ 21)

theorem v1RDirectCloseCubedNonVacuousAt (params : List ℕ) (seed : List UInt8)
    (T : V1Tags) : V1RDirectCloseCubedNonVacuousAt params seed T := by
  refine ⟨rStepFits_chain.1, fun circuits words n positive early => ?_⟩
  intro X R
  obtain ⟨ωs, length, run⟩ := exists_runOnSchedule R chainApp.witness
    (fun z => (chainApp.block_complete z).1) n fun _ => 0
  refine ⟨fun _ => 0, ωs, length, run, fun lat => ?_⟩
  rcases ωs with _ | ⟨ω, ωs⟩
  · exact absurd length (by simp only [List.length_nil]; omega)
  · simp only [List.length_cons] at length
    obtain ⟨one, -, seven, -, before, both⟩ := v1RDirectCloseCubedShapesAt params seed T
      circuits chainApp.block chainApp.block.fields words rStepFits_chain.1 lat _ ω ωs run
    have few := chain_sevenths
    exact ⟨fun h => one (by omega) (by omega), fun h => seven (by omega) (by omega),
      before (by omega) (by omega), both (by omega) (by omega)⟩

/-- **The second register is cleared, and the second game's verifier accepts, with 9
children**: `V1RDirectCloseCubedHonest` is not empty. The reference block fits on its
`field` spans, and for every base list, seed, circuits and lane words, at the deployed words
and tags, and every `1 ≤ n ≤ 65`, there are an initial state and witnesses of a run on the
schedule of `n` steps of the reference application `chainApp` such that, on every choice of
lattice layouts, the second game of degree 4 accepts the honest prover with probability 1 at
`oneStepShape` when `n = 1`, at `sevenStepShape` when `n ≤ 7`, at `beforeRefreshShape` and at
`bothKindsShape`, each with its cube cells inside its table. So the bound of
`V1RDirectCloseCubed` is on a verifier that accepts. -/
def V1RDirectCloseCubedNonVacuous : Prop :=
  AtDeployed V1RDirectCloseCubedNonVacuousAt

theorem v1RDirectCloseCubedNonVacuous : V1RDirectCloseCubedNonVacuous := fun _ _ =>
  v1RDirectCloseCubedNonVacuousAt _ _ _

/-- The statement of `V1RDirectCloseCubedHonestTen` at a parameter list, a seed and any five
tags. -/
def V1RDirectCloseCubedHonestTenAt (params : List ℕ) (seed : List UInt8) (T : V1Tags) :
    Prop :=
  ∀ (circuits : Slots (LaneStepCircuit Q 64 6 20 21 4))
    (B : Block Q 4) (spans : List Span) (words : Slots (List ℕ)),
    RStepFits 120278 126071 B spans →
    let X := rSteps 10 ten_children params seed circuits B T
      (rSideGadgets 10 params seed circuits B T) (rLaysTen spans) words
    let R := rScheme 10 ten_children params seed circuits B T
      (rSideGadgets 10 params seed circuits B T) (rLaysTen spans) words
    ∀ (lat : ∀ kind, X.Layout kind) (z0 : X.shape.State) (ω : X.shape.Witness)
      (ωs : List X.shape.Witness), R.ScheduledRun base z0 (ω :: ωs) →
      ∀ (s : RegisterShape) (cubeBase : ℕ), ωs.length ≤ s.cap →
        CubesFit s cubeBase
          (rCubeCells 10 ten_children params seed circuits B T (rLaysTen spans) words s) →
        CubedAcceptsRun 10 ten_children params seed circuits B T (rLaysTen spans) words params
          lat z0 (ω :: ωs) s cubeBase

theorem v1RDirectCloseCubedHonestTenAt (params : List ℕ) (seed : List UInt8) (T : V1Tags) :
    V1RDirectCloseCubedHonestTenAt params seed T :=
  fun circuits B spans words fits lat z0 ω ωs valid s cubeBase early room =>
    rRegisterReduced_honest 10 ten_children params seed circuits B T words params
      Params.TwoSlot.fits_ten (rDeployed_refresh_ten params seed circuits B T).2
      (rDeployed_refresh_ten params seed circuits B T).1 rRestFits_ten.1 spans fits
      lat z0 ω ωs valid s early cubeBase room

/-- **The second game on the constructed setup accepts the honest prover of a run before its
first refresh, with 10 children, on Poseidon2.** The step circuits are the deployed ones. Take
any base list and seed, at the deployed words and tags, a block that fits with its spans from
row 120,278 and column 126,071, a run on the schedule of `n ≥ 1` steps, a shape of the
register with at least `n − 1` places a kind, and a first cube cell such that the cube cells
`rCubeCells` of the shape fit its table (`CubesFit`). For the claim with the final proof
`rProveDirectAt` of the run (`CubedAcceptsRun`), and the second register with the layout's
weights:

* the one sum-check has degree 4;
* the clear final verifier `DirectCloseAccepts` accepts the claim on Poseidon2;
* at each draw the prover has a main message that clears the second register at every
  batching challenge, on a transcript whose clear claim is the claim;
* the second game accepts with probability 1 a transcript whose clear claim is the claim.

Nothing is asked of the run but that it is valid, and no table is a hypothesis. -/
def V1RDirectCloseCubedHonestTen : Prop :=
  AtDeployed V1RDirectCloseCubedHonestTenAt

theorem v1RDirectCloseCubedHonestTen : V1RDirectCloseCubedHonestTen := fun _ _ =>
  v1RDirectCloseCubedHonestTenAt _ _ _

/-- The statement of `V1RDirectCloseCubedShapesTen` at a parameter list, a seed and any five
tags. -/
def V1RDirectCloseCubedShapesTenAt (params : List ℕ) (seed : List UInt8) (T : V1Tags) :
    Prop :=
  ∀ (circuits : Slots (LaneStepCircuit Q 64 6 20 21 4))
    (B : Block Q 4) (spans : List Span) (words : Slots (List ℕ)),
    RStepFits 120278 126071 B spans →
    let X := rSteps 10 ten_children params seed circuits B T
      (rSideGadgets 10 params seed circuits B T) (rLaysTen spans) words
    let R := rScheme 10 ten_children params seed circuits B T
      (rSideGadgets 10 params seed circuits B T) (rLaysTen spans) words
    ∀ (lat : ∀ kind, X.Layout kind) (z0 : X.shape.State) (ω : X.shape.Witness)
      (ωs : List X.shape.Witness), R.ScheduledRun base z0 (ω :: ωs) →
      (ωs.length ≤ 0 → seventhRows B.rows ≤ 1859620 →
        CubedAcceptsRun 10 ten_children params seed circuits B T (rLaysTen spans) words params
          lat z0 (ω :: ωs) oneStepShape 60648) ∧
      (ωs.length ≤ 0 → seventhRows B.rows ≤ 4017420 →
        CubedAcceptsRun 10 ten_children params seed circuits B T (rLaysTen spans) words params
          lat z0 (ω :: ωs) oneStepWideShape (2 * 2 ^ 21)) ∧
      (ωs.length ≤ 6 → seventhRows B.rows ≤ 161511 →
        CubedAcceptsRun 10 ten_children params seed circuits B T (rLaysTen spans) words params
          lat z0 (ω :: ωs) sevenStepShape 64404) ∧
      (ωs.length ≤ 6 → seventhRows B.rows ≤ 2267863 →
        CubedAcceptsRun 10 ten_children params seed circuits B T (rLaysTen spans) words params
          lat z0 (ω :: ωs) sevenStepWideShape (8 * 2 ^ 21)) ∧
      (ωs.length ≤ 64 → seventhRows B.rows ≤ 1878617 →
        CubedAcceptsRun 10 ten_children params seed circuits B T (rLaysTen spans) words params
          lat z0 (ω :: ωs) beforeRefreshShape (66 * 2 ^ 21)) ∧
      (ωs.length ≤ 64 → seventhRows B.rows ≤ 2518607 →
        CubedAcceptsRun 10 ten_children params seed circuits B T (rLaysTen spans) words params
          lat z0 (ω :: ωs) bothKindsShape (131 * 2 ^ 21))

theorem v1RDirectCloseCubedShapesTenAt (params : List ℕ) (seed : List UInt8) (T : V1Tags) :
    V1RDirectCloseCubedShapesTenAt params seed T := by
  intro circuits B spans words fits X R lat z0 ω ωs valid
  have each := v1RDirectCloseCubedHonestTenAt params seed T circuits B spans words fits lat
    z0 ω ωs valid
  exact ⟨fun early block => each oneStepShape _ early
      (rCubes_oneStep 10 ten_children params seed circuits B T _ words block),
    fun early block => each oneStepWideShape _ early
      (rCubes_oneStepWide 10 ten_children params seed circuits B T _ words block),
    fun early block => each sevenStepShape _ early
      (rCubes_sevenStep 10 ten_children params seed circuits B T _ words block),
    fun early block => each sevenStepWideShape _ early
      (rCubes_sevenStepWide 10 ten_children params seed circuits B T _ words block),
    fun early block => each beforeRefreshShape _ early
      (rCubes_beforeRefresh 10 ten_children params seed circuits B T _ words block),
    fun early block => each bothKindsShape _ early
      (rCubes_bothKinds_ten params seed circuits B T _ words block)⟩

/-- **The honest prover is accepted at each shape with no larger table, with 10 children.**
At the deployed words and tags, for a block that fits the light circuit and a valid run, the
second game of degree 4 accepts the honest prover with probability 1 (`CubedAcceptsRun`)

* at `oneStepShape`, `2^22` cells, for a run of one step and a block with at most 1,859,620
  rows whose seventh form is written, the cubes between the closing lane and the slot;
* at `oneStepWideShape`, `2^23` cells, for a block with at most 4,017,420 such rows;
* at `sevenStepShape`, `2^24` cells, for a run of at most 7 steps and a block with at most
  161,511 such rows, the cubes between the closing lane and the slots;
* at `sevenStepWideShape`, `2^25` cells, for a block with at most 2,267,863 such rows;
* at `beforeRefreshShape`, `2^28` cells, for a run of at most 65 steps and a block with at
  most 1,878,617 such rows, the cubes past the 65 slots;
* at `bothKindsShape`, `2^29` cells, for a run of at most 65 steps and a block with at most
  2,518,607 such rows, the cubes past the 130 slots.

The rows of a block whose seventh form is written are at most its rows. -/
def V1RDirectCloseCubedShapesTen : Prop :=
  AtDeployed V1RDirectCloseCubedShapesTenAt

theorem v1RDirectCloseCubedShapesTen : V1RDirectCloseCubedShapesTen := fun _ _ =>
  v1RDirectCloseCubedShapesTenAt _ _ _

/-- The statement of `V1RDirectCloseCubedNonVacuousTen` at a parameter list, a seed and any
five tags. -/
def V1RDirectCloseCubedNonVacuousTenAt (params : List ℕ) (seed : List UInt8) (T : V1Tags) :
    Prop :=
  RStepFits 120278 126071 chainApp.block chainApp.block.fields ∧
    ∀ (circuits : Slots (LaneStepCircuit Q 64 6 20 21 4))
      (words : Slots (List ℕ)) (n : ℕ), 0 < n → n ≤ 65 →
      let X := rSteps 10 ten_children params seed circuits chainApp.block T
        (rSideGadgets 10 params seed circuits chainApp.block T)
        (rLaysTen chainApp.block.fields) words
      let R := rScheme 10 ten_children params seed circuits chainApp.block T
        (rSideGadgets 10 params seed circuits chainApp.block T)
        (rLaysTen chainApp.block.fields) words
      ∃ (z0 : X.shape.State) (ωs : List X.shape.Witness),
        ωs.length = n ∧ R.ScheduledRun base z0 ωs ∧
          ∀ lat : ∀ kind, X.Layout kind,
            (n ≤ 1 → CubedAcceptsRun 10 ten_children params seed circuits chainApp.block T
              (rLaysTen chainApp.block.fields) words params lat z0 ωs oneStepShape 60648) ∧
            (n ≤ 7 → CubedAcceptsRun 10 ten_children params seed circuits chainApp.block T
              (rLaysTen chainApp.block.fields) words params lat z0 ωs sevenStepShape 64404) ∧
            CubedAcceptsRun 10 ten_children params seed circuits chainApp.block T
              (rLaysTen chainApp.block.fields) words params lat z0 ωs beforeRefreshShape
              (66 * 2 ^ 21) ∧
            CubedAcceptsRun 10 ten_children params seed circuits chainApp.block T
              (rLaysTen chainApp.block.fields) words params lat z0 ωs bothKindsShape
              (131 * 2 ^ 21)

theorem v1RDirectCloseCubedNonVacuousTenAt (params : List ℕ) (seed : List UInt8)
    (T : V1Tags) : V1RDirectCloseCubedNonVacuousTenAt params seed T := by
  refine ⟨rStepFits_chain.1, fun circuits words n positive early => ?_⟩
  intro X R
  obtain ⟨ωs, length, run⟩ := exists_runOnSchedule R chainApp.witness
    (fun z => (chainApp.block_complete z).1) n fun _ => 0
  refine ⟨fun _ => 0, ωs, length, run, fun lat => ?_⟩
  rcases ωs with _ | ⟨ω, ωs⟩
  · exact absurd length (by simp only [List.length_nil]; omega)
  · simp only [List.length_cons] at length
    obtain ⟨one, -, seven, -, before, both⟩ := v1RDirectCloseCubedShapesTenAt params seed T
      circuits chainApp.block chainApp.block.fields words rStepFits_chain.1 lat _ ω ωs run
    have few := chain_sevenths
    exact ⟨fun h => one (by omega) (by omega), fun h => seven (by omega) (by omega),
      before (by omega) (by omega), both (by omega) (by omega)⟩

/-- **The second register is cleared, and the second game's verifier accepts, with 10
children**: `V1RDirectCloseCubedHonestTen` is not empty. The reference block fits on its
`field` spans, and for every base list, seed, circuits and lane words, at the deployed words
and tags, and every `1 ≤ n ≤ 65`, there are an initial state and witnesses of a run on the
schedule of `n` steps of the reference application `chainApp` such that, on every choice of
lattice layouts, the second game of degree 4 accepts the honest prover with probability 1 at
`oneStepShape` when `n = 1`, at `sevenStepShape` when `n ≤ 7`, at `beforeRefreshShape` and at
`bothKindsShape`, each with its cube cells inside its table. So the bound of
`V1RDirectCloseCubed` is on a verifier that accepts. -/
def V1RDirectCloseCubedNonVacuousTen : Prop :=
  AtDeployed V1RDirectCloseCubedNonVacuousTenAt

theorem v1RDirectCloseCubedNonVacuousTen : V1RDirectCloseCubedNonVacuousTen := fun _ _ =>
  v1RDirectCloseCubedNonVacuousTenAt _ _ _

end ProtogaLattice.Tests.TwoSlotRDirectCloseCubedHonest

#audit_axioms ProtogaLattice.Tests.TwoSlotRDirectCloseCubedHonest.rRegisterLane_rows
#audit_axioms ProtogaLattice.Tests.TwoSlotRDirectCloseCubedHonest.rRegisterLane_columns
#audit_axioms ProtogaLattice.Tests.TwoSlotRDirectCloseCubedHonest.rRegisterReduced_honest_clears
#audit_axioms ProtogaLattice.Tests.TwoSlotRDirectCloseCubedHonest.rRegisterReduced_complete
#audit_axioms ProtogaLattice.Tests.TwoSlotRDirectCloseCubedHonest.rDirectCloseCubedComplete_of
#audit_axioms ProtogaLattice.Tests.TwoSlotRDirectCloseCubedHonest.rRegisterReduced_honest
#audit_axioms ProtogaLattice.Tests.TwoSlotRDirectCloseCubedHonest.v1RDirectCloseCubedComplete
#audit_axioms ProtogaLattice.Tests.TwoSlotRDirectCloseCubedHonest.v1RDirectCloseCubedCompleteTen
#audit_axioms ProtogaLattice.Tests.TwoSlotRDirectCloseCubedHonest.chain_sevenths
#audit_axioms ProtogaLattice.Tests.TwoSlotRDirectCloseCubedHonest.v1RDirectCloseCubedHonestAt
#audit_axioms ProtogaLattice.Tests.TwoSlotRDirectCloseCubedHonest.v1RDirectCloseCubedHonest
#audit_axioms ProtogaLattice.Tests.TwoSlotRDirectCloseCubedHonest.v1RDirectCloseCubedShapesAt
#audit_axioms ProtogaLattice.Tests.TwoSlotRDirectCloseCubedHonest.v1RDirectCloseCubedShapes
#audit_axioms ProtogaLattice.Tests.TwoSlotRDirectCloseCubedHonest.v1RDirectCloseCubedNonVacuousAt
#audit_axioms ProtogaLattice.Tests.TwoSlotRDirectCloseCubedHonest.v1RDirectCloseCubedNonVacuous
#audit_axioms ProtogaLattice.Tests.TwoSlotRDirectCloseCubedHonest.v1RDirectCloseCubedHonestTenAt
#audit_axioms ProtogaLattice.Tests.TwoSlotRDirectCloseCubedHonest.v1RDirectCloseCubedHonestTen
#audit_axioms ProtogaLattice.Tests.TwoSlotRDirectCloseCubedHonest.v1RDirectCloseCubedShapesTenAt
#audit_axioms ProtogaLattice.Tests.TwoSlotRDirectCloseCubedHonest.v1RDirectCloseCubedShapesTen
#audit_axioms ProtogaLattice.Tests.TwoSlotRDirectCloseCubedHonest.v1RDirectCloseCubedNonVacuousTenAt
#audit_axioms ProtogaLattice.Tests.TwoSlotRDirectCloseCubedHonest.v1RDirectCloseCubedNonVacuousTen
