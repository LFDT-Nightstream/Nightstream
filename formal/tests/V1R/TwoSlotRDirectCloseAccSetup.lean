import ProtogaLattice.Proofs.IVC.Scheme.DirectCloseRegister.AccSetupClears
import ProtogaLattice.Proofs.IVC.Scheme.TwoSlotRDirectCloseCoinComposed
import tests.V1R.TwoSlotRDirectCloseSetup
import tests.Meta.AxiomAudit

/-!
# Variant R at its sizes: the constructed setup for a run past its first refresh

Decision record: `paper/decisions/DR-045-direct-close-compression.md`, section 12.

`tests/V1R/TwoSlotRDirectCloseSetup.lean` takes the setup of the game with drawn positions at
the deployed instance for a run with no hash accumulator. Here the setup `accSetup` of
`Proofs.IVC.Scheme.DirectCloseRegister.AccSetup` is taken there for a run past its first
refresh, with the light kind's accumulator or with both. The first message is the statement,
each hosted kind's accumulator with its message and coefficients, and the declared word. The
main message is both depths and one packed table of cells of `ℤ_q`. The register is the kinds'
shared step lanes, the closing lane with 134 openings a kind, the clear check, and the linear
claims of the check on each accumulator's two tables. The closing lane checks its paths on
Poseidon2, so the setup is on `Duplex.poseidonZ` alone.

* `AccShape`, `oneAccumulatorShape`, `bothAccumulatorsShape`: the hosted kinds.
* `rAccSizes`, `rAccLane_inside`: the layout's sizes: 64 places a kind, `2^7` slots, a main
  table of `2^29` cells with the closing lane below cell `2^20`, the drawn positions from
  there, the step slots from `2^21` and the first table from `131 · 2^21`.
* `rAccSetup`: **the setup.** `rAccSetup_sizes`, `rAccSetup_fits`: its sizes and its draws,
  each at most `2^−119`.
* `accRegisterShape`, `rAccSetup_shape`, `accRegisterShape_elements`: **the messages**:
  `683 + 224 a` elements of `ℤ_q` outside the tables for `a` hosted kinds, 4 more than
  `compactPastRefresh` counts: 907 with one accumulator and 1,131 with both.
* `RDirectCloseAccSetup`, `V1RDirectCloseAccSetup`, `V1RDirectCloseAccSetupTen`: **the game on
  the constructed setup**, with 9 and 10 children.
* `rAccSetup_accepts`: the game accepts a statement whose cells open, with probability 1.
* `V1RDirectCloseAccSetupExists`, `v1RDirectCloseAccSetup_nonempty`: the type of setups at the
  deployed seeded instance on Poseidon2 has a member that opens to every statement and first
  table. They have no binding content: a member with an empty main message has the same
  properties. The statements on the named setup are `V1RDirectCloseAccSetup` and its twin.
* `V1RDirectCloseAccSetupDeployed`: the deployed circuits under the open proposition and
  Akita's opening knowledge, with no setup among the hypotheses.
* `RDirectCloseAccAnchored`, `V1RDirectCloseAccSetupAnchored`,
  `V1RDirectCloseAccSetupAnchoredTen`: **the word is anchored, on Poseidon2.** For the setup
  whose first message carries a list of queries (`DirectCloseCoin.withLog`), a run with legal
  positions ends in a transcript that lacks the relaxed predicate, the spot check or the
  anchoring with probability at most `queries / 2^119`, and any event costs at most that much
  more than the event with those three properties.
* `RDirectCloseAnchoredExtractionFor`, `V1RDirectCloseAnchoredExtraction`,
  `V1RDirectCloseAnchoredExtractionTen`: **the extraction half, over a uniform permutation**,
  with no setup: `AnchoredExtractionFails` has probability at most `rCoinError`, below
  `2^−54`.

The first message of `rAccSetup` declares a word under each root, and no row of the register
reads it. The spot check of `RDirectCloseAccSetup` is against that word. In
`(rAccSetup …).withLog` the declared word is the one read from the list of queries that the
first message carries, and a run with legal positions anchors it.

Not here: one composed bound for this setup. The two halves above are in two experiments. The
game half is on the fixed Poseidon2 with any oracle for the experiment's queries. The
extraction half is over a uniform permutation. The step that joins them is replacing the
uniform permutation by Poseidon2 inside the one event `AnchoredExtractionFails`. It is not
proved: for one fixed permutation the bound does not hold for every experiment, since an
experiment can have a collision of that permutation built in. In this file the two halves are
stated at different instances: the game half at every side gadget and block, the extraction
half at the ideal step circuits and a bounded block. `tests/V1R/TwoSlotRDirectCloseAccEvery.lean`
states both for one experiment at one instance, for every state-restoration prover, with
Poseidon2 as the permutation `Poseidon2.Pinned.fieldPermutation`, and names the one term that
is left. Also not here: the cells of the honest prover, which are in
`tests/V1R/TwoSlotRDirectCloseAccHonest.lean`.
-/

namespace ProtogaLattice.Tests.TwoSlotRDirectCloseAccSetup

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

attribute [local instance] fact_nonSquare_v1 fact_towerNonSquare_v1 fact_five_lt_v1
attribute [local instance high] neZero_64
local notation "Q" => Params.v1Modulus

/-- **A shape of the register for a run past its first refresh**: the kinds whose accumulator
the register hosts are those of index below `hosted`, the light kind alone at 1 and both
at 2. -/
structure AccShape where
  hosted : ℕ
  le : hosted ≤ 2

/-- **The light kind's accumulator alone.** -/
def oneAccumulatorShape : AccShape := ⟨1, by norm_num⟩

/-- **Both accumulators.** -/
def bothAccumulatorsShape : AccShape := ⟨2, le_rfl⟩

/-- **The messages of the setup outside its two tables**, for `a` hosted kinds: the shape of
`compactPastRefresh` with the two coordinates of the linear claims among the named values. -/
def accRegisterShape (a : ℕ) : CompactShape :=
  ⟨4, 2, a, 208, 33, 8, 14 + 8 * a, 29⟩

/-- **The count**: `683 + 224 a` elements of `ℤ_q`, 4 more than `compactPastRefresh a`: 907 with
one accumulator and 1,131 with both, 7,256 B and 9,048 B at 8 B an element. -/
theorem accRegisterShape_elements (a : ℕ) :
    (accRegisterShape a).elements = 683 + 224 * a ∧
      (accRegisterShape a).elements = (compactPastRefresh a).elements + 4 ∧
      (accRegisterShape 1).elements = 907 ∧ (accRegisterShape 2).elements = 1131 ∧
      (accRegisterShape 1).elements * 8 = 7256 ∧ (accRegisterShape 2).elements * 8 = 9048 := by
  refine ⟨?_, ?_, by decide, by decide, by decide, by decide⟩
  · simp only [CompactShape.elements, accRegisterShape]
    ring
  · simp only [CompactShape.elements, accRegisterShape, compactPastRefresh]
    ring

/-- The verifier draws 134 positions a kind. -/
theorem rSpot_queries (tags : List ℕ) (kind : CircuitKind) : (rSpot tags kind).queries = 134 :=
  rfl

section Scheme

variable (children : ℕ) (hK : children + 1 < 2 ^ 32) (params : List ℕ) (seed : List UInt8)
  (circuits : Slots (LaneStepCircuit Q 64 6 20 21 4)) (B : Block Q 4) (T : V1Tags)
  (Ms : CircuitKind → SideGadget) (lays : Slots (LaneLayoutC 21 (2 ^ 20) 64))
  (words : Slots (List ℕ)) (tags : List ℕ)

local notation "𝐑" => rScheme children hK params seed circuits B T Ms lays words
local notation "𝐆" => rFolds children hK params seed circuits B
local notation "𝐒" => rSystems children hK params seed circuits B T Ms lays words
local notation "𝐙" => rVerifierStep T
local notation "𝐅" => ℕ × (Fin 4 → ZMod Q) × (Fin 4 → ZMod Q) ×
  (CircuitKind → Option (AccEntry 2 4 (6 + 20) 25 21)) ×
  (CircuitKind → (Fin 25 → Bool) → RField)

/-- **The layout's sizes hold at variant R's sizes** for every shape: the closing lane's 57,768
input columns, the 268 position cells from `2^20`, the 130 slots of `2^21` cells from `2^21`
and the first table from `131 · 2^21` are inside the `2^29` cells, and the lane's 866,946 rows
with the 348 added rows are below `2^33`. -/
theorem rAccSizes (s : AccShape) :
    AccSizes (rFolds children hK params seed circuits B) Ms lays words (rVerifierStep T)
      (rSystems children hK params seed circuits B T Ms lays words) Nat.one_pos 64 134
      (rAcc_arity_pos T) (rAcc_arity_two T) s.hosted 29 (131 * 2 ^ 21) (2 ^ 20) (2 ^ 21) 7 := by
  have hosted := s.le
  refine ⟨?_, by norm_num, ?_, by norm_num, by norm_num, fun P => ?_, by norm_num, le_rfl,
    cap_lt, by change 4 ≤ 64; norm_num⟩
  · change closeInputWidth 2 17 6 20 3 1 (rVerifierStep T).acc 4 64 16 134 ≤ _
    rw [closeInputWidth_r 2 _ rfl rfl rfl]
    norm_num
  · unfold firstWidth
    omega
  · rw [closeRows_length]
    change closeLaneHeight (rVerifierStep T).acc 64 17 6 20 4 3 1 4 4 64 8 26 8 25 16 134 + 11 +
      (2 * 134 + 2 * (4 + 36)) ≤ _
    rw [(closeLane_r_134 _ rfl rfl rfl).2.1]
    norm_num

/-- **The closing lane's own columns are inside its `2^20` cells**: its input columns and its
own are 918,648. -/
theorem rAccLane_inside
    (P : ClosePublic RField (stepShape (rTwoSlot children params seed circuits B) rColumns).zw
      (6 + 20) 25 134) :
    closeInputWidth 2 17 6 20 3 1 (rVerifierStep T).acc 4 64 16 134 +
        closeWidth (cap := 64) (h := 16)
          (stepShape (rTwoSlot children params seed circuits B) rColumns)
          (rTags children params seed circuits B T) (rVerifierStep T).acc (rAcc_arity_pos T)
          (rAcc_arity_two T) (𝐑).scheme.key P ≤ 2 ^ 20 := by
  rw [closeWidth_eq, closeInputWidth_r 2 _ rfl rfl rfl]
  change _ + closeLaneWidth (rVerifierStep T).acc 64 17 6 20 4 3 1 4 4 64 8 26 8 25 16 134 ≤ _
  rw [(closeLane_r_134 _ rfl rfl rfl).1]
  norm_num

/-- **The setup of the game with drawn positions at variant R's sizes, for a run past its first
refresh**, at a shape, on Poseidon2: `accSetup` with the generator `2`, 64 places and 134
openings a kind, and a main table of `2^29` cells. -/
noncomputable def rAccSetup (s : AccShape) :
    (𝐑).DirectCloseCoin (rSpot tags) (Slots ℕ) (Duplex.poseidonZ Q) (Fq2 Q 2) :=
  accSetup (rFolds children hK params seed circuits B) Ms lays words (rVerifierStep T)
    (rSystems children hK params seed circuits B T Ms lays words) Nat.one_pos
    (Ds := rSpot tags) (hq := rSpot_queries tags)
    (rAccSizes children hK params seed circuits B T Ms lays words s)
    rfl (rCompiled_towerCoords _ _) (by norm_num) (rAcc_leaves_lt T) (rCompiled_accLeaves _ _)
    (fun _ => rfl)
    (fun kind => (rSharedLongest children hK params seed T circuits B Ms lays words kind).le)
    (algebraMap (ZMod Q) RField 2)
    (rCompactField children hK params seed T circuits B Ms lays words).1
    (rCompactField children hK params seed T circuits B Ms lays words).2.2

/-- **The setup's sizes**: two coordinates, degree 8, eight lanes of four named values, a main
table of `2^29` cells, and at every view a batch of four members with 33 rounds. -/
theorem rAccSetup_sizes (s : AccShape) :
    let S := rAccSetup children hK params seed circuits B T Ms lays words tags s
    S.coords = 2 ∧ S.degree = 8 ∧ S.lanes = 8 ∧ S.values = 4 ∧ S.wVars = 29 ∧
      ∀ V, (S.batch V).n = 33 ∧ (S.batch V).members = 4 :=
  ⟨rfl, rfl, rfl, rfl, rfl, fun _ => ⟨rfl, rfl⟩⟩

/-- **The setup's draws fit** with error at most `2^−119`. -/
theorem rAccSetup_fits (s : AccShape) :
    (rAccSetup children hK params seed circuits B T Ms lays words params s).Fits
      (1 / 2 ^ 119) :=
  DirectCloseCoin.Fits.of_sizes _ three_hundred_le
    (rScheme_spotDraw_le children hK params seed circuits B T Ms lays words params)
    (by norm_num) (by change 134 + 134 + 2 ≤ 300; norm_num) (by change 2 + 2 ≤ 300; norm_num)
    (fun _ => by change 6 + 20 + 7 + 8 + 4 ≤ 300; norm_num)
    (by change 8 + 4 + 2 ≤ 300; norm_num)

/-- **The setup's messages**, for `a` hosted kinds: the first message is the step count, two
states of 4, the hosted accumulators with their messages and coefficients, and the declared
word; the main message is two depths and the table; a round of the one sum-check sends 8
elements for 33 rounds; the named message is three lanes' four values, the two coordinates of
the linear claims, and two coordinates of four values for each hosted kind; and the main
sum-check has 29 rounds of two elements. So the game's messages outside the two tables are
`683 + 224 a` elements of `ℤ_q` at 208 elements for an accumulator's instance. The 208 are a
literal of the shape, carried from `compactPastRefresh`: no conjunct ties them to the view's
type. The declared word is in the first message's type and is not counted. -/
theorem rAccSetup_shape (s : AccShape) :
    let S := rAccSetup children hK params seed circuits B T Ms lays words tags s
    let shape := accRegisterShape s.hosted
    S.First = (ℕ × (Fin shape.state → ZMod Q) × (Fin shape.state → ZMod Q) ×
        (CircuitKind → Option (AccEntry 2 4 (6 + 20) 25 21)) ×
        (CircuitKind → (Fin 25 → Bool) → RField)) ∧
      S.Main = (Slots ℕ × (ℕ → ZMod Q)) ∧ shape.shown = 2 ∧
      shape.accumulators = s.hosted ∧
      (∀ V α, (S.codec V α).Msg = (Fin shape.roundElements → Fq2 Q 2)) ∧
      (∀ V, (S.batch V).n = shape.sumRounds) ∧
      S.Named = ((Fin 3 → Fin 4 → Fq2 Q 2) × (Fin 2 → Fq2 Q 2) ×
        (Fin s.hosted → Fin 2 → Fin 4 → Fq2 Q 2)) ∧
      shape.named = 3 * 4 + 2 + s.hosted * (2 * 4) ∧
      S.wVars = shape.mainRounds ∧
      (RoundCodec.derived (K := Fq2 Q 2) 1).Msg = (Fin 2 → Fq2 Q 2) ∧
      shape.elements = 683 + 224 * s.hosted :=
  ⟨rfl, rfl, rfl, rfl, fun _ _ => rfl, fun _ => rfl, rfl, by
    change 14 + 8 * s.hosted = _
    ring, rfl, rfl, (accRegisterShape_elements s.hosted).1⟩

/-- **The setup's encodings lose nothing.** -/
theorem rAccSetup_lossless (s : AccShape) :
    (rAccSetup children hK params seed circuits B T Ms lays words tags s).Lossless :=
  accSetup_lossless 𝐆 Ms lays words 𝐙 𝐒 Nat.one_pos
    (rAccSizes children hK params seed circuits B T Ms lays words s)
    rfl (rCompiled_towerCoords _ _) (by norm_num) (rAcc_leaves_lt T) (rCompiled_accLeaves _ _)
    (fun _ => rfl)
    (fun kind => (rSharedLongest children hK params seed T circuits B Ms lays words kind).le)
    (algebraMap (ZMod Q) RField 2)
    (rCompactField children hK params seed T circuits B Ms lays words).1
    (rCompactField children hK params seed T circuits B Ms lays words).2.2

/-- **The setup opens to every statement and first table whose accumulators are of hosted
kinds.** -/
theorem rAccSetup_opens (s : AccShape) (o : (𝐑).CloseOpening)
    (hosted : ∀ kind, s.hosted ≤ kindIndex kind → o.first kind = none) :
    ∃ f, (rAccSetup children hK params seed circuits B T Ms lays words tags s).opening f = o := by
  obtain ⟨steps, z0, zn, first⟩ := o
  have same : hostedFirst s.hosted first = first := funext fun kind => by
    by_cases below : kindIndex kind < s.hosted
    · exact ite_eq_left_iff.mpr fun above => absurd below above
    · exact (ite_eq_right_iff.mpr fun under => absurd under below).trans
        (hosted kind (not_lt.mp below)).symm
  refine ⟨(steps, z0, zn, first, fun _ _ => 0), ?_⟩
  change (⟨steps, z0, zn, hostedFirst s.hosted first⟩ : (𝐑).CloseOpening) = _
  rw [same]

/-- **The game accepts a statement whose cells open, with probability 1.** At a shape, a first
message `f` and depths, suppose each hosted accumulator's bundled claim holds of its message,
and at each draw of the positions and the consistency point the prover has a table `W` of
cells of `ℤ_q` such that, on `W` with the first table's cells from `131 · 2^21`,

* the clear check of the statement and the depths holds;
* the closing lane's input cells open (`CloseCellsOpen`), and the position rows and the tie
  rows `accRows` hold;
* each slot of a kind's shared step lane has its gate at `1` and a step that satisfies the
  kind's system at the public input in its cells, or reads zeros alone;
* each hosted accumulator's message, coefficients and claim have `JointClaim` at the drawn
  positions with the symbols in the lane's leaf cells.

Then the prover of `rAccSetup` is accepted with probability 1 on a transcript with the opening
of `f`. The prover fills the closing lane's own columns (`accSetup_clears`). That a run of
variant R gives such a table is not proved here. -/
theorem rAccSetup_accepts (s : AccShape) (f : 𝐅) (depths : Slots ℕ)
    (bundled : ∀ kind entry, hostedFirst s.hosted f.2.2.2.1 kind = some entry →
      ((𝐑).steps kind).step.system.bundle entry.1.claim.τ entry.1.claim.x entry.2.1 =
        entry.1.claim.η)
    (honest : ∀ (x : SpotCoins (rSpot tags)) (point : Fin 21 → Fq2 Q 2), ∃ W : ℕ → ZMod Q,
      RegisterClear 𝐆 Ms lays words 𝐙 𝐒 Nat.one_pos (rSpot tags)
          (CompactView.at ((𝐑).placesAt (rSpot tags) x.lists)
            ⟨f.1, f.2.1, f.2.2.1, hostedFirst s.hosted f.2.2.2.1⟩ depths point 0) ∧
        CloseCellsOpen 𝐆 Ms lays words 𝐙 𝐒 Nat.one_pos 64 134
          (accPublic 𝐆 Ms lays words 𝐙 𝐒 Nat.one_pos 134 (rSpot tags) (rSpot_queries tags)
            (CompactView.at ((𝐑).placesAt (rSpot tags) x.lists)
              ⟨f.1, f.2.1, f.2.2.1, hostedFirst s.hosted f.2.2.2.1⟩ depths point 0))
          (tableEnv 29
            (accTable s.hosted (131 * 2 ^ 21) (hostedFirst s.hosted f.2.2.2.1) W)) ∧
        RowsHold
          (tableEnv 29 (accTable s.hosted (131 * 2 ^ 21) (hostedFirst s.hosted f.2.2.2.1) W))
          (accRows 𝐆 Ms lays words 𝐙 𝐒 Nat.one_pos 64 134 (rSpot tags) (rSpot_queries tags)
            s.hosted (131 * 2 ^ 21) (2 ^ 20)
            (CompactView.at ((𝐑).placesAt (rSpot tags) x.lists)
              ⟨f.1, f.2.1, f.2.2.1, hostedFirst s.hosted f.2.2.2.1⟩ depths point 0)) ∧
        (∀ kind, ∀ t < 64 + 1,
          ((stepGate (rTwoSlot children params seed circuits B) rColumns 𝐙 64 134 kind t).elim 1
                (accTable s.hosted (131 * 2 ^ 21) (hostedFirst s.hosted f.2.2.2.1) W) = 1 ∧
            ((rSteps children hK params seed circuits B T Ms lays words).cs kind).toSystem.Sat
              (fun c => accTable s.hosted (131 * 2 ^ 21) (hostedFirst s.hosted f.2.2.2.1) W
                (stepCell (rTwoSlot children params seed circuits B) rColumns 𝐙 64 134 kind t c))
              (DirectFresh.SharedLane.slotWit
                (accTable s.hosted (131 * 2 ^ 21) (hostedFirst s.hosted f.2.2.2.1) W)
                (stepRead (rTwoSlot children params seed circuits B) rColumns 𝐙 64 134 (2 ^ 21)
                  2 kind) t)) ∨
          ∀ c, DirectFresh.SharedLane.slotVal
            (accTable s.hosted (131 * 2 ^ 21) (hostedFirst s.hosted f.2.2.2.1) W)
            (stepRead (rTwoSlot children params seed circuits B) rColumns 𝐙 64 134 (2 ^ 21) 2
              kind) t c = 0) ∧
        ∀ kind entry, hostedFirst s.hosted f.2.2.2.1 kind = some entry →
          JointClaim (algebraMap (ZMod Q) RField 2) ((𝐑).steps kind).step.code entry.2.1
            entry.2.2 entry.1.claim.α entry.1.claim.μ
            ((𝐑).placesAt (rSpot tags) x.lists kind)
            fun j => accSymbol (rTwoSlot children params seed circuits B) rColumns 𝐙 64 134
              (tableEnv 29
                (accTable s.hosted (131 * 2 ^ 21) (hostedFirst s.hosted f.2.2.2.1) W))
              kind (Fin.cast (rSpot_queries tags kind) j)) :
    let S := rAccSetup children hK params seed circuits B T Ms lays words tags s
    prob (ensuring fun res => ∃ t, res = some t ∧ t.close.opening = S.opening f) S.game
      (fun res => ∃ t, res = some t ∧ t.close.opening = S.opening f) = 1 := by
  intro S
  refine S.game_complete_prob
    (rAccSetup_lossless children hK params seed circuits B T Ms lays words tags s) f
    (fun t => t.opening = S.opening f) fun x point => ?_
  obtain ⟨W, clear, opens, added, steps, joint⟩ := honest x point
  have inside := rAccLane_inside children hK params seed circuits B T Ms lays words
    (accPublic 𝐆 Ms lays words 𝐙 𝐒 Nat.one_pos 134 (rSpot tags) (rSpot_queries tags)
      (CompactView.at ((𝐑).placesAt (rSpot tags) x.lists)
        ⟨f.1, f.2.1, f.2.2.1, hostedFirst s.hosted f.2.2.2.1⟩ depths point 0))
  obtain ⟨W', -, cleared⟩ := accSetup_clears 𝐆 Ms lays words 𝐙 𝐒 Nat.one_pos
    (rAccSizes children hK params seed circuits B T Ms lays words s)
    rfl (rCompiled_towerCoords _ _) (by norm_num) (rAcc_leaves_lt T) (rCompiled_accLeaves _ _)
    (fun _ => rfl)
    (fun kind => (rSharedLongest children hK params seed T circuits B Ms lays words kind).le)
    (algebraMap (ZMod Q) RField 2)
    (rCompactField children hK params seed T circuits B Ms lays words).1
    (rCompactField children hK params seed T circuits B Ms lays words).2.2
    ((𝐑).placesAt (rSpot tags) x.lists) f point depths 0 clear
    (inside.trans (by norm_num)) inside (inside.trans (by norm_num))
    (rSharedTerms children hK params seed T circuits B Ms lays words) W opens added steps joint
  exact ⟨(depths, W'), fun batch => ⟨cleared batch,
    fun kind a w c present => bundled kind (a, w, c) present, rfl⟩⟩

/-- **The game with drawn positions on the constructed setup, for a run past its first
refresh**, at `children` children. At a parameter list, a seed and five tags, take any
circuits, block, side gadgets, lane layouts and lane words, and a shape of the register. The
setup is `rAccSetup` on Poseidon2: nothing here is conditional on a setup.

* **The setup opens to every statement and first table** whose accumulators are of hosted
  kinds.
* **The draws fit** with error at most `2^−119`.
* **Knowledge with ideal openings.** A prover with `queries` queries in the state-restoration
  experiment makes the verifier accept a transcript that lacks the relaxed predicate
  `DirectCloseRelaxed` on Poseidon2 at its drawn elements, or is not spot-checked against the
  word that its first message declares, with probability at most `queries / 2^119`.
* **With Akita's openings.** Under DR-028's `OpeningKnowledge` for this game and that event,
  with the error `εAkita`, each prover wins with probability at most
  `queries / 2^119 + εAkita`.
* **Composition with ideal openings**: for every property `Fails` of a transcript, the verifier
  accepts a failing transcript with probability at most `queries / 2^119` more than the
  probability that a failing transcript has what the game shows.
* **The encodings lose nothing** (`DirectCloseCoin.Lossless`).
* **The run accepts a table that clears the register.** For a first message whose
  accumulators' bundled claims hold of their messages, a prover with, at each draw, a main
  message whose table clears the batch at every batching challenge is accepted with
  probability 1, and the accepted two tables have any property `Good` that those messages' two
  tables have.

`εAkita` has no number. The count is for interactive coins. The target is the relaxed predicate
with the spot check, as in `RDirectCloseCoin`, not the clear final verifier. The declared word
is a component of the first message that no row of the register reads, so a first message that
declares the codeword of its own message is spot-checked at every draw. No theorem here
exhibits a main message that clears the batch. -/
def RDirectCloseAccSetup (children : ℕ) (hK : children + 1 < 2 ^ 32) (params : List ℕ)
    (seed : List UInt8) (T : V1Tags) : Prop :=
  ∀ (circuits : Slots (LaneStepCircuit Q 64 6 20 21 4)) (B : Block Q 4)
    (Ms : CircuitKind → SideGadget) (lays : Slots (LaneLayoutC 21 (2 ^ 20) 64))
    (words : Slots (List ℕ)) (s : AccShape),
    let R := rScheme children hK params seed circuits B T Ms lays words
    let S := rAccSetup children hK params seed circuits B T Ms lays words params s
    (∀ o : R.CloseOpening, (∀ kind, s.hosted ≤ kindIndex kind → o.first kind = none) →
      ∃ f, S.opening f = o) ∧
    S.Fits (1 / 2 ^ 119) ∧
    (∀ (st : Strategy (Option (Option (R.CoinTranscript (rSpot params) (Fq2 Q 2)))))
      (queries : ℕ),
      prob st (restore S.game queries [])
        (fun res => ¬ ∀ a, res = some a → ∀ t, a = some t →
          R.DirectCloseRelaxed (rSpot params) (Duplex.poseidonZ Q) t.coins.lists t.close.claim ∧
            SpotChecked t) ≤ queries * (1 / 2 ^ 119)) ∧
    (∀ (Real : Type) (winsOf : Real → ℝ) (queries : ℕ) (εAkita : ℝ),
      OpeningKnowledge S.game winsOf
          (fun res => ¬ ∀ a, res = some a → ∀ t, a = some t →
            R.DirectCloseRelaxed (rSpot params) (Duplex.poseidonZ Q) t.coins.lists
                t.close.claim ∧
              SpotChecked t) queries εAkita →
        ∀ real, winsOf real ≤ queries * (1 / 2 ^ 119) + εAkita) ∧
    (∀ (Fails : R.CoinTranscript (rSpot params) (Fq2 Q 2) → Prop)
      (st : Strategy (Option (Option (R.CoinTranscript (rSpot params) (Fq2 Q 2)))))
      (queries : ℕ),
      prob st (restore S.game queries []) (DirectCloseCoin.AcceptsFailing Fails) ≤
        queries * (1 / 2 ^ 119) +
          prob st (restore S.game queries [])
            (DirectCloseCoin.RelaxedFailing (Duplex.poseidonZ Q) Fails)) ∧
    S.Lossless ∧
    ∀ (f : S.First) (Good : R.CloseTranscript (rSpot params) (Fq2 Q 2) → Prop),
      (∀ kind a w c, (S.opening f).first kind = some (a, w, c) →
        (R.steps kind).step.system.bundle a.claim.τ a.claim.x w = a.claim.η) →
      (∀ (x : SpotCoins (rSpot params)) (point : Fin 21 → Fq2 Q 2), ∃ m, ∀ batch,
        S.Clears (R.placesAt (rSpot params) x.lists) f point m batch ∧
          Good (S.transcript f point m batch)) →
      prob (ensuring fun res => ∃ t, res = some t ∧ Good t.close) S.game
        (fun res => ∃ t, res = some t ∧ Good t.close) = 1

theorem rDirectCloseAccSetup_of (T : V1Tags) : RDirectCloseAccSetup children hK params seed T := by
  intro circuits B Ms lays words s R S
  have hval : ∀ kind, Function.Injective (R.steps kind).val := fun _ => ZMod.val_injective Q
  have hlt : ∀ kind x, (R.steps kind).val x < Fintype.card (ZMod Q) := fun _ x => by
    rw [card_v1Field]
    exact ZMod.val_lt x
  have fits := rAccSetup_fits children hK params seed circuits B T Ms lays words s
  have lossless : S.Lossless :=
    rAccSetup_lossless children hK params seed circuits B T Ms lays words params s
  refine ⟨rAccSetup_opens children hK params seed circuits B T Ms lays words params s, fits,
    fun st queries => S.sound fits hval hlt st queries,
    fun Real winsOf queries εAkita akita real =>
      S.real_sound fits hval hlt winsOf queries εAkita akita real,
    fun Fails st queries => S.composed fits hval hlt Fails st queries, lossless,
    fun f Good bundled honest => S.game_complete_prob lossless f Good fun x point => ?_⟩
  obtain ⟨m, each⟩ := honest x point
  exact ⟨m, fun batch => ⟨(each batch).1, fun kind a w c present => bundled kind a w c present,
    (each batch).2⟩⟩

/-- **The word is anchored on the constructed setup past the first refresh, on Poseidon2.**
For variant R at its sizes with 134 positions a kind, each shape, and the setup
`(rAccSetup …).withLog`, whose first message is that of `rAccSetup` with a list of permutation
queries and whose declared word is the word read from that list under each accumulator's
root: take any oracle `O'` for the experiment's forward and backward queries, and an
experiment `I` that on `O'` is a run of the state-restoration experiment of the game with
`queries` restorations, whose named positions are `LogLegal` at the queries asked before them.

* **The game half.** With probability at most `queries / 2^119` over the coins, the result is
  an accepted transcript that lacks the relaxed predicate on Poseidon2 at its drawn elements,
  or the spot check against its declared word, or `WordAnchored` on the run's queries.
* **The composition on the fixed oracle.** Every event `Fails` of the run has probability at
  most `queries / 2^119` plus the probability of `Fails` together with those three properties.

No permutation is sampled. The setup's rows are Poseidon2's and the relaxed predicate is on
Poseidon2. The anchoring is on the queries that `O'` answered, so the statement is about
Poseidon2 when `O'` answers forward queries by Poseidon2 and backward queries by its inverse.

What the run restricts: each first message that the experiment names carries a list of queries
that the experiment has asked, on which each accumulator's root is fixed (`RootFixed`): the
list holds the hash call that outputs the root, or one that reads it as a child. An experiment
that sends a root that none of its queries fixes is not covered. The committed word is the one
read from the query table (ePrint 2016/116). -/
def RDirectCloseAccAnchored (children : ℕ) (hK : children + 1 < 2 ^ 32) (params : List ℕ)
    (seed : List UInt8) (T : V1Tags) : Prop :=
  ∀ (circuits : Slots (LaneStepCircuit Q 64 6 20 21 4)) (B : Block Q 4)
    (Ms : CircuitKind → SideGadget) (lays : Slots (LaneLayoutC 21 (2 ^ 20) 64))
    (words : Slots (List ℕ)) (s : AccShape),
    let R := rScheme children hK params seed circuits B T Ms lays words
    let S := rAccSetup children hK params seed circuits B T Ms lays words params s
    ∀ (Y : Type) (res : Y → Option (Option (R.CoinTranscript (rSpot params) (Fq2 Q 2))))
      (O' : PermQuery (RoK.Block (ZMod Q) 12 4) → RoK.Block (ZMod Q) 12 4)
      (I : Interaction (PermQuery (RoK.Block (ZMod Q) 12 4)) (RoK.Block (ZMod Q) 12 4) Y)
      (queries : ℕ),
      Interaction.Restores O' res S.withLog.game S.LogLegal [] queries [] I →
      Interaction.prob O' I (fun tr y => ¬ ∀ b, res y = some b →
          (∀ t, b = some t →
            R.DirectCloseRelaxed (rSpot params) (Duplex.poseidonZ Q) t.coins.lists
                t.close.claim ∧ SpotChecked t) ∧
          ∀ t, b = some t → WordAnchored tr t) ≤ queries * (1 / 2 ^ 119) ∧
        ∀ Fails : QueryLog Q 12 4 → Y → Prop,
          Interaction.prob O' I Fails ≤ queries * (1 / 2 ^ 119) +
            Interaction.prob O' I fun tr y => (∀ b, res y = some b →
              (∀ t, b = some t →
                R.DirectCloseRelaxed (rSpot params) (Duplex.poseidonZ Q) t.coins.lists
                    t.close.claim ∧ SpotChecked t) ∧
              ∀ t, b = some t → WordAnchored tr t) ∧ Fails tr y

theorem rDirectCloseAccAnchored_of (T : V1Tags) :
    RDirectCloseAccAnchored children hK params seed T := by
  intro circuits B Ms lays words s R S Y res O' I queries run
  have hval : ∀ kind, Function.Injective (R.steps kind).val := fun _ => ZMod.val_injective Q
  have hlt : ∀ kind x, (R.steps kind).val x < Fintype.card (ZMod Q) := fun _ x => by
    rw [card_v1Field]
    exact ZMod.val_lt x
  have fits := rAccSetup_fits children hK params seed circuits B T Ms lays words s
  exact ⟨S.restores_anchored fits hval hlt res run,
    fun Fails => S.restores_le_add fits hval hlt res run Fails⟩

/-- **The extraction half at variant R's sizes, over a uniform permutation, with no setup and
no game.** For variant R `R` at its sizes and the layouts `L`, with 134 positions a kind: every
experiment `I` of at most `n ≤ 2^64` forward and backward queries to a uniform permutation `σ`
of the certificates and the accumulators' trees, and a bound of at most `2^49` exported
certificates a kind, has `AnchoredExtractionFails` with probability at most `rCoinError` at `n`
queries plus the ideal verifier's, over `σ` and the coins, and `rCoinError` there is below
`2^−54`.

`AnchoredExtractionFails`: the experiment ends with an accepted transcript that has the
relaxed predicate on `σ` at its drawn elements, is spot-checked against its declared word and
declares the word under each accumulator's root on the experiment's queries; the prover's
exported certificates for its clear claim are within the bound, verify on `σ` and open the
export digests; and the extractor returns neither a valid run from `z_0` to `z_n` nor a
collision of a fixed Poseidon2 sponge.

The permutation is uniform (the ideal-permutation model, ePrint 2025/536). The same bound on
the fixed Poseidon2 is not proved and is not stated as a proposition: for one fixed
permutation it does not hold for every experiment. -/
def RDirectCloseAnchoredExtractionFor {children : ℕ} {hK : children + 1 < 2 ^ 32}
    {params : List ℕ} {seed : List UInt8} {circuits : Slots (LaneStepCircuit Q 64 6 20 21 4)}
    {B : Block Q 4} {T : V1Tags} {Ms : CircuitKind → SideGadget}
    {lays : Slots (LaneLayoutC 21 (2 ^ 20) 64)} {words : Slots (List ℕ)} (tags : List ℕ)
    (L : ∀ kind, (rScheme children hK params seed circuits B T Ms lays words).Layout kind) :
    Prop :=
  let R := rScheme children hK params seed circuits B T Ms lays words
  ∀ (Y : Type) (res : Y → Option (Option (R.CoinTranscript (rSpot tags) (Fq2 Q 2))))
      (claimOf : Y → R.DirectCloseIdealClaim (rSpot tags)) (n : ℕ), n ≤ 2 ^ 64 →
    ∀ bound : CircuitKind → ℕ, (∀ kind, bound kind ≤ 2 ^ 49) →
      (∀ I : Interaction (PermQuery (RoK.Block (ZMod Q) 12 4)) (RoK.Block (ZMod Q) 12 4) Y,
        I.QueryBound n →
        Interaction.share (fun σ : Perm (RoK.Block (ZMod Q) 12 4) => PermQuery.answer σ) I
            (R.AnchoredExtractionFails L rStepCode (rStepCorrector RField) bound res claimOf) ≤
          ((rCoinError (bound .light) (bound .refresh)
            (n + rCoinCalls 134 (bound .light) (bound .refresh)) : ℚ) : ℝ)) ∧
      rCoinError (bound .light) (bound .refresh)
        (n + rCoinCalls 134 (bound .light) (bound .refresh)) < 1 / 2 ^ 54

theorem rDirectCloseAnchoredExtraction_of (L : ∀ kind, (𝐑).Layout kind)
    (sound : ∀ kind, (𝐑).StepSound kind (L kind) fun _ _ => True)
    (ranged : ∀ kind, (𝐑).StepRanged kind (L kind)) :
    RDirectCloseAnchoredExtractionFor tags L := by
  intro Y res claimOf n hn bound hb
  have hcalls : rCoinCalls 134 (bound .light) (bound .refresh) ≤
      rCoinCalls 134 (2 ^ 49) (2 ^ 49) := rCoinCalls_mono (hb .light) (hb .refresh)
  exact ⟨fun I hI => anchored_extraction_share_le bound
      (fun A hA => (rCoin_sound children hK params seed circuits B T Ms lays words tags L
        sound ranged A hA hn bound hb).1) res claimOf I hI,
    lt_of_le_of_lt (rCoinError_mono (hb .light) (hb .refresh) (Nat.add_le_add hn hcalls))
      rCoinError_values.1⟩

end Scheme

/-- **The word is anchored on the constructed setup past the first refresh, on Poseidon2, for
runs with legal positions, with 9 children**: `RDirectCloseAccAnchored` at the deployed words
and tags. It is the game half of the bound for a run past its first refresh, and the
composition on the fixed oracle. The run's named positions are `LogLegal`: each first message
carries a list of queries that the experiment has asked, on which each accumulator's root is
fixed (`RootFixed`). -/
def V1RDirectCloseAccSetupAnchored : Prop :=
  AtDeployed (RDirectCloseAccAnchored 9 nine_children)

theorem v1RDirectCloseAccSetupAnchored : V1RDirectCloseAccSetupAnchored := fun _ _ =>
  rDirectCloseAccAnchored_of 9 nine_children _ _ _

/-- **The same with 10 children.** -/
def V1RDirectCloseAccSetupAnchoredTen : Prop :=
  AtDeployed (RDirectCloseAccAnchored 10 ten_children)

theorem v1RDirectCloseAccSetupAnchoredTen : V1RDirectCloseAccSetupAnchoredTen := fun _ _ =>
  rDirectCloseAccAnchored_of 10 ten_children _ _ _

/-- The statement of `V1RDirectCloseAnchoredExtraction` at a parameter list, a seed and any
five tags. -/
def V1RDirectCloseAnchoredExtractionAt (params : List ℕ) (seed : List UInt8) (T : V1Tags) :
    Prop :=
  ∀ (circuits : Slots (LaneStepCircuit Q 64 6 20 21 4))
    (B : Block Q 4) (lays : Slots (LaneLayoutC 21 (2 ^ 20) 64))
    (words : Slots (List ℕ)), 120278 + B.rows.length ≤ 2 ^ 26 →
    RDirectCloseAnchoredExtractionFor params
      (rIdealLayout 9 nine_children params seed circuits B T lays words)

theorem v1RDirectCloseAnchoredExtractionAt (params : List ℕ) (seed : List UInt8) (T : V1Tags) :
    V1RDirectCloseAnchoredExtractionAt params seed T := fun circuits B lays words _ =>
  rDirectCloseAnchoredExtraction_of 9 nine_children params seed circuits B T _ lays words
    params _
    (fun kind => rIdealStep_sound 9 nine_children params seed circuits B T lays words
      (rIdeal_refresh params seed circuits B T).2 (by norm_num) (by omega) kind)
    (rIdealStep_ranged 9 nine_children params seed circuits B T lays words)

/-- **The extraction half for a run past its first refresh, over a uniform permutation, with 9
children.** At the deployed words and tags and the ideal step circuits of
`V1RDirectCloseSound`, for a block whose rows from row 120,278 end within `2^26`:
`RDirectCloseAnchoredExtractionFor` at the ideal layouts.

With `V1RDirectCloseAccSetupAnchored` it splits the bound for the setup past the first
refresh in two proved halves. On Poseidon2, with the experiment a run with legal positions:
`CoinExtractionFails` has probability at most `queries / 2^119` plus that of
`AnchoredExtractionFails`. Over a uniform permutation: `AnchoredExtractionFails` has
probability at most `rCoinError`, below `2^−54`. The only step not proved is replacing the
uniform permutation by Poseidon2 inside the event `AnchoredExtractionFails`. No proposition
names that step: on one fixed permutation the bound does not hold for every experiment, since
an experiment can have a collision of that permutation built in. The step circuits are the
ideal ones, and the event is not a bound on accepting a false statement. -/
def V1RDirectCloseAnchoredExtraction : Prop :=
  AtDeployed V1RDirectCloseAnchoredExtractionAt

theorem v1RDirectCloseAnchoredExtraction : V1RDirectCloseAnchoredExtraction := fun _ _ =>
  v1RDirectCloseAnchoredExtractionAt _ _ _

/-- The statement of `V1RDirectCloseAnchoredExtractionTen` at a parameter list, a seed and any
five tags. -/
def V1RDirectCloseAnchoredExtractionTenAt (params : List ℕ) (seed : List UInt8) (T : V1Tags) :
    Prop :=
  ∀ (circuits : Slots (LaneStepCircuit Q 64 6 20 21 4))
    (B : Block Q 4) (lays : Slots (LaneLayoutC 21 (2 ^ 20) 64))
    (words : Slots (List ℕ)), 120278 + B.rows.length ≤ 2 ^ 26 →
    RDirectCloseAnchoredExtractionFor params
      (rIdealLayout 10 ten_children params seed circuits B T lays words)

theorem v1RDirectCloseAnchoredExtractionTenAt (params : List ℕ) (seed : List UInt8)
    (T : V1Tags) : V1RDirectCloseAnchoredExtractionTenAt params seed T :=
  fun circuits B lays words _ =>
    rDirectCloseAnchoredExtraction_of 10 ten_children params seed circuits B T _ lays words
      params _
      (fun kind => rIdealStep_sound 10 ten_children params seed circuits B T lays words
        (TwoSlotRIdealTen.rIdeal_refresh_ten params seed circuits B T).2 (by norm_num) (by omega) kind)
      (rIdealStep_ranged 10 ten_children params seed circuits B T lays words)

/-- **The same with 10 children**, for a block whose rows from row 120,278 end within
`2^26`. -/
def V1RDirectCloseAnchoredExtractionTen : Prop :=
  AtDeployed V1RDirectCloseAnchoredExtractionTenAt

theorem v1RDirectCloseAnchoredExtractionTen : V1RDirectCloseAnchoredExtractionTen := fun _ _ =>
  v1RDirectCloseAnchoredExtractionTenAt _ _ _

/-- **The game with drawn positions on the constructed setup, past the first refresh, with 9
children**: `RDirectCloseAccSetup` at the deployed words and tags. It is `V1RDirectCloseCoin`
with the setup constructed, on Poseidon2. -/
def V1RDirectCloseAccSetup : Prop :=
  AtDeployed (RDirectCloseAccSetup 9 nine_children)

theorem v1RDirectCloseAccSetup : V1RDirectCloseAccSetup := fun _ _ =>
  rDirectCloseAccSetup_of 9 nine_children _ _ _

/-- **The same with 10 children.** -/
def V1RDirectCloseAccSetupTen : Prop :=
  AtDeployed (RDirectCloseAccSetup 10 ten_children)

theorem v1RDirectCloseAccSetupTen : V1RDirectCloseAccSetupTen := fun _ _ =>
  rDirectCloseAccSetup_of 10 ten_children _ _ _

/-- **The type of setups of the game with drawn positions has a member at the deployed seeded
instance on Poseidon2 that opens to every statement and first table, a statement with no
binding content**, since a member whose main message type is empty has every property asked
here and binds nothing: `binds`, `bundle_end` and `Lossless` quantify over main messages.

The properties asked, for the deployed scheme and deciders of a seed, with 9 children, of a
setup on `Duplex.poseidonZ`: two coordinates, 45 for a batch's rounds, degree and members
together, 14 for lanes, named values and 2, a main table of `2^29` cells, lossless encodings,
and an opening to every statement and first table, with no accumulator, with one of either
kind, and with both. The proof's witness is `rAccSetup` with both kinds hosted, and the
statements on that named setup are `V1RDirectCloseAccSetup`, `rAccSetup_shape` and
`rAccSetup_opens`. -/
def V1RDirectCloseAccSetupExists : Prop :=
  ∀ (base : List ℕ) (circuits : Slots (LaneStepCircuit Q 64 6 20 21 4)) (B : Block Q 4)
    (lays : Slots (LaneLayoutC 21 (2 ^ 20) 64)) (words : Slots (List ℕ)) (seed : List UInt8),
    ∃ S : (v1Scheme base circuits B lays words seed).DirectCloseCoin (v1Deciders base seed)
        (Slots ℕ) (Duplex.poseidonZ Q) (Fq2 Q 2),
      S.coords ≤ 150 ∧ (∀ V, (S.batch V).n + S.degree + (S.batch V).members ≤ 300) ∧
        S.lanes + S.values + 2 ≤ 300 ∧ S.wVars = 29 ∧ S.Lossless ∧
        ∀ o : (v1Scheme base circuits B lays words seed).CloseOpening, ∃ f, S.opening f = o

theorem v1RDirectCloseAccSetupExists : V1RDirectCloseAccSetupExists :=
  fun base circuits B lays words seed =>
    ⟨rAccSetup 9 nine_children (rWords base seed) seed circuits B
        (rCertTags (rWords base seed)) _ lays words (rWords base seed) bothAccumulatorsShape,
      by change 2 ≤ 150; norm_num,
      fun _ => by change 6 + 20 + 7 + 8 + 4 ≤ 300; norm_num,
      by change 8 + 4 + 2 ≤ 300; norm_num, rfl,
      rAccSetup_lossless 9 nine_children (rWords base seed) seed circuits B
        (rCertTags (rWords base seed)) _ lays words (rWords base seed) bothAccumulatorsShape,
      fun o => rAccSetup_opens 9 nine_children (rWords base seed) seed circuits B
        (rCertTags (rWords base seed)) _ lays words (rWords base seed) bothAccumulatorsShape o
        fun kind above => absurd (kindIndex_lt_two kind) (not_lt.mpr above)⟩

/-- **The same for the light kind's accumulator alone, with no binding content either**: the
type of setups has a member with those sizes that opens to every statement and first table
with no accumulator of the refresh kind, and a member with an empty main message type has
those properties as well. -/
def V1RDirectCloseAccSetupExistsOne : Prop :=
  ∀ (base : List ℕ) (circuits : Slots (LaneStepCircuit Q 64 6 20 21 4)) (B : Block Q 4)
    (lays : Slots (LaneLayoutC 21 (2 ^ 20) 64)) (words : Slots (List ℕ)) (seed : List UInt8),
    ∃ S : (v1Scheme base circuits B lays words seed).DirectCloseCoin (v1Deciders base seed)
        (Slots ℕ) (Duplex.poseidonZ Q) (Fq2 Q 2),
      S.coords ≤ 150 ∧ (∀ V, (S.batch V).n + S.degree + (S.batch V).members ≤ 300) ∧
        S.lanes + S.values + 2 ≤ 300 ∧ S.wVars = 29 ∧ S.Lossless ∧
        (∀ f, (S.opening f).first .refresh = none) ∧
        ∀ o : (v1Scheme base circuits B lays words seed).CloseOpening,
          o.first .refresh = none → ∃ f, S.opening f = o

theorem v1RDirectCloseAccSetupExistsOne : V1RDirectCloseAccSetupExistsOne :=
  fun base circuits B lays words seed =>
    ⟨rAccSetup 9 nine_children (rWords base seed) seed circuits B
        (rCertTags (rWords base seed)) _ lays words (rWords base seed) oneAccumulatorShape,
      by change 2 ≤ 150; norm_num,
      fun _ => by change 6 + 20 + 7 + 8 + 4 ≤ 300; norm_num,
      by change 8 + 4 + 2 ≤ 300; norm_num, rfl,
      rAccSetup_lossless 9 nine_children (rWords base seed) seed circuits B
        (rCertTags (rWords base seed)) _ lays words (rWords base seed) oneAccumulatorShape,
      fun _ => rfl,
      fun o absent => rAccSetup_opens 9 nine_children (rWords base seed) seed circuits B
        (rCertTags (rWords base seed)) _ lays words (rWords base seed) oneAccumulatorShape o
        fun kind above => by
          cases kind
          · exact absurd above (by decide)
          · exact absent⟩

/-- The type of setups of the game with drawn positions at the deployed seeded instance on
Poseidon2, in `F_{q^2}`, has a member that opens to every statement and first table. As
`V1RDirectCloseAccSetupExists`, it has no binding content: it is not the goal that DR-045
states as Open 1, which is a statement on a named setup. -/
theorem v1RDirectCloseAccSetup_nonempty (base : List ℕ)
    (circuits : Slots (LaneStepCircuit Q 64 6 20 21 4)) (B : Block Q 4)
    (lays : Slots (LaneLayoutC 21 (2 ^ 20) 64)) (words : Slots (List ℕ)) (seed : List UInt8) :
    Nonempty {S : (v1Scheme base circuits B lays words seed).DirectCloseCoin
        (v1Deciders base seed) (Slots ℕ) (Duplex.poseidonZ Q) (Fq2 Q 2) //
      ∀ o : (v1Scheme base circuits B lays words seed).CloseOpening, ∃ f, S.opening f = o} :=
  (v1RDirectCloseAccSetupExists base circuits B lays words seed).elim
    fun S sized => ⟨⟨S, sized.2.2.2.2.2⟩⟩

open ProtogaLattice.Claims ProtogaLattice.Exec.IVC.AdaptiveFoldGame in
/-- **The deployed step circuits with the game with drawn positions on the constructed setup,
under two named hypotheses**, for a run past its first refresh. At the deployed v1 instance
with nine children, a block that fits from row 120,278, an encoding of clear claims, a bound
on the steps, two machine profiles and an error `εTransfer`, assume

* the open proposition `OpenSecurity.two_slot_direct_close_transfer` at the deployed instance
  with the error `εTransfer`, and
* for a seed and a shape, Akita's opening knowledge `OpeningKnowledge` for the game of
  `rAccSetup` on Poseidon2 and the event that an accepted transcript lacks the relaxed
  predicate at its drawn elements or is not spot-checked, with the error `εAkita`.

Then

* `V1RDirectCloseDeployedKnowledgeSoundStatement` holds at `εTransfer`, and
* each prover with Akita's openings makes the game's verifier accept such a transcript on
  Poseidon2 with probability at most `queries / 2^119 + εAkita`, over the verifier's coins at
  that seed.

The setup is constructed, so it is not a third hypothesis as in
`V1RDirectCloseCompressionDeployed`. The two conclusions are about two experiments and no
theorem joins them in one inequality. Neither hypothesis is proved for an error below one. The
second conclusion is on the relaxed predicate with the spot check, not the clear final
verifier. Its spot check is against the word that the first message declares, which this game
binds to nothing. `V1RDirectCloseAccSetupAnchored` is the statement where the word is read
from the experiment's queries: there a run with legal positions of `(rAccSetup …).withLog`
ends, but for `queries / 2^119`, in a transcript whose declared word is the word under each
root, and `V1RDirectCloseAnchoredExtraction` extracts from such a transcript over a uniform
permutation. Replacing that uniform permutation by Poseidon2 is the step not proved.

`Real` and `winsOf` are any type and any function: the second conclusion is the transfer
inequality of `OpeningKnowledge` for every experiment, and it says nothing of Akita until an
experiment of Akita's opening is given as `Real` with its winning probability as `winsOf` and
`OpeningKnowledge` is proved for them. There the strategy sends, before the coins, each hosted
accumulator's instance, message and coefficients and a declared word, and after the positions
and the consistency point both depths and a table of `2^29` cells of `ℤ_q`. -/
def V1RDirectCloseAccSetupDeployed : Prop :=
  ∀ (base : List ℕ) (circuits : Slots (LaneStepCircuit Q 64 6 20 21 4))
    (B : Block Q 4) (lays : Slots (LaneLayoutC 21 (2 ^ 20) 64))
    (words : Slots (List ℕ)), 120278 + B.rows.length ≤ 2 ^ 26 →
    ∀ (claim : ∀ seed, Encoding
        ((v1Scheme base circuits B lays words seed).DirectCloseClaim (v1Deciders base seed)))
      (depth : ℕ) (attackCost extractCost : MachineProfile) (εTransfer : ℚ),
      OpenSecurity.two_slot_direct_close_transfer
          (fun seed => v1Instance base circuits B lays words seed)
          (fun seed => v1Scheme base circuits B lays words seed)
          (fun seed => v1Deciders base seed)
          (fun seed kind => rDeployedLayout 9 nine_children (rWords base seed) seed circuits B
            (rCertTags (rWords base seed)) lays words kind)
          base rStepCode (rStepCorrector RField) rStepError claim depth attackCost extractCost
          εTransfer →
      V1RDirectCloseDeployedKnowledgeSoundStatement base circuits B lays words claim depth
          attackCost extractCost εTransfer ∧
        ∀ (seed : List UInt8) (s : AccShape) (Real : Type) (winsOf : Real → ℝ)
          (queries : ℕ) (εAkita : ℝ),
          OpeningKnowledge
              (rAccSetup 9 nine_children (rWords base seed) seed circuits B
                (rCertTags (rWords base seed)) _ lays words (rWords base seed) s).game winsOf
              (fun res => ¬ ∀ a, res = some a → ∀ t, a = some t →
                (v1Scheme base circuits B lays words seed).DirectCloseRelaxed
                    (v1Deciders base seed) (Duplex.poseidonZ Q) t.coins.lists t.close.claim ∧
                  SpotChecked t) queries εAkita →
            ∀ real, winsOf real ≤ queries * (1 / 2 ^ 119) + εAkita

theorem v1RDirectCloseAccSetupDeployed : V1RDirectCloseAccSetupDeployed := by
  intro base circuits B lays words hR claim depth attackCost extractCost εTransfer transfer
  refine ⟨((v1RDirectCloseTransferGives base circuits B lays words hR claim depth attackCost
    extractCost εTransfer).mp transfer).2.2, fun seed s => ?_⟩
  exact (rDirectCloseAccSetup_of 9 nine_children (rWords base seed) seed
    (rCertTags (rWords base seed)) circuits B _ lays words s).2.2.2.1

/-- The setup past the first refresh at the seeded instance with 9 children, as the named
setup `rAccSetup`: its first and main messages, its opening, declared word and table, its
sizes, `Fits (1 / 2 ^ 119)` and `Lossless`. Unlike `V1RDirectCloseAccSetupExists` it fixes
the message types, so no degenerate member of `DirectCloseCoin` meets it. -/
def V1RDirectCloseAccSetupSeeded : Prop :=
  ∀ (base : List ℕ) (circuits : Slots (LaneStepCircuit Q 64 6 20 21 4)) (B : Block Q 4)
    (lays : Slots (LaneLayoutC 21 (2 ^ 20) 64)) (words : Slots (List ℕ)) (seed : List UInt8)
    (s : AccShape),
    let R := v1Scheme base circuits B lays words seed
    let S : R.DirectCloseCoin (v1Deciders base seed) (Slots ℕ) (Duplex.poseidonZ Q) (Fq2 Q 2) :=
      rAccSetup 9 nine_children (rWords base seed) seed circuits B
        (rCertTags (rWords base seed)) _ lays words (rWords base seed) s
    S.First = (ℕ × R.types.State × R.types.State ×
        (CircuitKind → Option (AccEntry 2 4 (6 + 20) 25 21)) ×
        (CircuitKind → (Fin 25 → Bool) → RField)) ∧
      S.Main = (Slots ℕ × (ℕ → ZMod Q)) ∧
      (∀ f : ℕ × R.types.State × R.types.State ×
          (CircuitKind → Option (AccEntry 2 4 (6 + 20) 25 21)) ×
          (CircuitKind → (Fin 25 → Bool) → RField),
        S.opening f = ⟨f.1, f.2.1, f.2.2.1, hostedFirst s.hosted f.2.2.2.1⟩ ∧
          S.word f = f.2.2.2.2 ∧
          ∀ (m : Slots ℕ × (ℕ → ZMod Q)) (x : ℕ), S.table f m x =
            algebraMap (ZMod Q) (Fq2 Q 2)
              (accTable s.hosted (131 * 2 ^ 21) (hostedFirst s.hosted f.2.2.2.1) m.2 x)) ∧
      S.coords ≤ 150 ∧ (∀ V, (S.batch V).n + S.degree + (S.batch V).members ≤ 300) ∧
      S.lanes + S.values + 2 ≤ 300 ∧ S.wVars = 29 ∧ S.Fits (1 / 2 ^ 119) ∧ S.Lossless

theorem v1RDirectCloseAccSetupSeeded : V1RDirectCloseAccSetupSeeded :=
  fun base circuits B lays words seed s =>
    ⟨rfl, rfl, fun _ => ⟨rfl, rfl, fun _ _ => rfl⟩, by change 2 ≤ 150; norm_num,
      fun _ => by change 6 + 20 + 7 + 8 + 4 ≤ 300; norm_num,
      by change 8 + 4 + 2 ≤ 300; norm_num, rfl,
      rAccSetup_fits 9 nine_children (rWords base seed) seed circuits B
        (rCertTags (rWords base seed)) _ lays words s,
      rAccSetup_lossless 9 nine_children (rWords base seed) seed circuits B
        (rCertTags (rWords base seed)) _ lays words (rWords base seed) s⟩

end ProtogaLattice.Tests.TwoSlotRDirectCloseAccSetup

#audit_axioms ProtogaLattice.Tests.TwoSlotRDirectCloseAccSetup.accRegisterShape_elements
#audit_axioms ProtogaLattice.Tests.TwoSlotRDirectCloseAccSetup.rSpot_queries
#audit_axioms ProtogaLattice.Tests.TwoSlotRDirectCloseAccSetup.rAccSizes
#audit_axioms ProtogaLattice.Tests.TwoSlotRDirectCloseAccSetup.rAccLane_inside
#audit_axioms ProtogaLattice.Tests.TwoSlotRDirectCloseAccSetup.rAccSetup_sizes
#audit_axioms ProtogaLattice.Tests.TwoSlotRDirectCloseAccSetup.rAccSetup_fits
#audit_axioms ProtogaLattice.Tests.TwoSlotRDirectCloseAccSetup.rAccSetup_shape
#audit_axioms ProtogaLattice.Tests.TwoSlotRDirectCloseAccSetup.rAccSetup_lossless
#audit_axioms ProtogaLattice.Tests.TwoSlotRDirectCloseAccSetup.rAccSetup_opens
#audit_axioms ProtogaLattice.Tests.TwoSlotRDirectCloseAccSetup.rAccSetup_accepts
#audit_axioms ProtogaLattice.Tests.TwoSlotRDirectCloseAccSetup.rDirectCloseAccSetup_of
#audit_axioms ProtogaLattice.Tests.TwoSlotRDirectCloseAccSetup.v1RDirectCloseAccSetup
#audit_axioms ProtogaLattice.Tests.TwoSlotRDirectCloseAccSetup.v1RDirectCloseAccSetupTen
#audit_axioms ProtogaLattice.Tests.TwoSlotRDirectCloseAccSetup.v1RDirectCloseAccSetupExists
#audit_axioms ProtogaLattice.Tests.TwoSlotRDirectCloseAccSetup.v1RDirectCloseAccSetupExistsOne
#audit_axioms ProtogaLattice.Tests.TwoSlotRDirectCloseAccSetup.v1RDirectCloseAccSetup_nonempty
#audit_axioms ProtogaLattice.Tests.TwoSlotRDirectCloseAccSetup.v1RDirectCloseAccSetupDeployed
#audit_axioms ProtogaLattice.Tests.TwoSlotRDirectCloseAccSetup.v1RDirectCloseAccSetupSeeded
#audit_axioms ProtogaLattice.Tests.TwoSlotRDirectCloseAccSetup.rDirectCloseAccAnchored_of
#audit_axioms ProtogaLattice.Tests.TwoSlotRDirectCloseAccSetup.rDirectCloseAnchoredExtraction_of
#audit_axioms ProtogaLattice.Tests.TwoSlotRDirectCloseAccSetup.v1RDirectCloseAccSetupAnchored
#audit_axioms ProtogaLattice.Tests.TwoSlotRDirectCloseAccSetup.v1RDirectCloseAccSetupAnchoredTen
#audit_axioms ProtogaLattice.Tests.TwoSlotRDirectCloseAccSetup.v1RDirectCloseAnchoredExtractionAt
#audit_axioms ProtogaLattice.Tests.TwoSlotRDirectCloseAccSetup.v1RDirectCloseAnchoredExtraction
#audit_axioms ProtogaLattice.Tests.TwoSlotRDirectCloseAccSetup.v1RDirectCloseAnchoredExtractionTenAt
#audit_axioms ProtogaLattice.Tests.TwoSlotRDirectCloseAccSetup.v1RDirectCloseAnchoredExtractionTen
