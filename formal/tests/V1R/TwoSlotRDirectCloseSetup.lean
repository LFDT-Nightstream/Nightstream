import ProtogaLattice.Proofs.IVC.Scheme.DirectCloseRegister.SetupClears
import ProtogaLattice.Proofs.IVC.Scheme.DirectCloseRegister.ClearComposed
import tests.V1R.TwoSlotRDirectCloseCoin
import tests.V1R.TwoSlotRDirectCloseTransfer
import tests.V1R.TwoSlotRDirectCloseTransferTen
import tests.V1R.TwoSlotRSharedLane
import tests.Meta.AxiomAudit

/-!
# Variant R at its sizes: the constructed setup of the game with drawn positions

Decision record: `paper/decisions/DR-045-direct-close-compression.md`, section 11.

`tests/V1R/TwoSlotRDirectCloseCoin.lean` states the game with drawn positions for every setup
`DirectCloseCoin` and constructs none. Here the setup `registerSetup` of
`Proofs.IVC.Scheme.DirectCloseRegister.Setup` is taken at the deployed instance of variant R,
for a run with no hash accumulator: the statement is the first message, the main message is
both depths and one packed table of cells of `ℤ_q`, and the register is the kinds' shared step
lanes, the closing lane with no opening, and the clear check of the step count and the depths.
The setup opens no path, so it is a setup on every function `O`, Poseidon2 among them.

* `closeLane_r_clear`, `closeInputWidth_r_clear`: the closing lane with no opening and `cap`
  places a kind is `4,088 + 18 cap` input columns, `56,560 + 608 cap` of its own and
  `56,591 + 610 cap` rows before the register's eleven.
* `RegisterShape`, `oneStepShape`, `sevenStepShape`, `beforeRefreshShape`, `bothKindsShape`:
  the shapes: main tables of `2^22`, `2^24`, `2^28` and `2^29` cells.
* `rRegisterSizes`, `rRegisterLane_inside`: the layout's sizes at every shape.
* `rRegisterSetup`: **the setup.** `rRegisterSetup_sizes`, `rRegisterSetup_fits`: its sizes
  and its draws, each at most `2^−119`.
* `rRegisterSetup_shape`, `registerShape_elements`: **the messages are those that
  `compactBeforeRefresh` counts**: `391 + 14 index + 4 wVars` elements, 479 for one step, 529
  for at most 7 steps and 601 before the first refresh.
* `compactBothKinds`, `compactBothKinds_elements`, `rRegisterSetup_shape_both`: **with both
  kinds' slots** the messages are `399 + 14 index + 4 wVars` elements, 613 at `bothKindsShape`.
* `RDirectCloseSetup`, `V1RDirectCloseSetup`, `V1RDirectCloseSetupTen`: **the game on the
  constructed setup**, with 9 and 10 children: knowledge for the clear final verifier on any
  `O`, lossless encodings, and acceptance of a table that clears the register.
* `V1RDirectCloseSetupSeeded`: the constructed setup at the deployed seeded instance on
  Poseidon2: its messages, its opening and the sizes that `V1RDirectCloseCoin` asks.
* `RDirectCloseClearComposedOn`, `V1RDirectCloseSetupComposed`,
  `V1RDirectCloseSetupComposedTen`: the composed bound of `V1RDirectCloseCoinComposed` on the
  constructed setup, with 9 and 10 children, for the event with no condition on a declared
  word.
* `V1RDirectCloseSetupDeployed`, `V1RDirectCloseSetupDeployedTen`: the deployed circuits under
  the open proposition and Akita's opening knowledge, with no setup among the hypotheses.

* `rRegisterSetup_accepts`: **the game accepts a statement whose cells open**, with
  probability 1: the prover fills the closing lane's own columns.

Not here: the setup for a run with a hash accumulator, whose register also has the first table,
the paths and the joint claim. It is in `tests/V1R/TwoSlotRDirectCloseAccSetup.lean`, on
Poseidon2 alone. The cells of the honest prover are in
`tests/V1R/TwoSlotRDirectCloseHonest.lean`: a claim that the clear final verifier accepts gives
a table whose closing lane's input cells open and whose slots hold its steps.
-/

namespace ProtogaLattice.Tests.TwoSlotRDirectCloseSetup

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
  ProtogaLattice.Tests.TwoSlotRDirectCloseTransferTen
  ProtogaLattice.Tests.TwoSlotRDirectCloseCompression
  ProtogaLattice.Tests.TwoSlotRDirectCloseCompact
  ProtogaLattice.Tests.TwoSlotRDirectCloseCoin
  ProtogaLattice.Tests.TwoSlotRSharedLane ProtogaLattice.Tests.AccVerifierR
  ProtogaLattice.Tests.TwoSlotRIdealTen
open ProtogaLattice.RoK.PermQuery

attribute [local instance] fact_nonSquare_v1 fact_towerNonSquare_v1 fact_five_lt_v1
attribute [local instance high] neZero_64
local notation "Q" => Params.v1Modulus

/-- **The closing lane with no opening at variant R's sizes**, with `cap` places a kind:
`56,560 + 608 cap` columns of its own and `56,591 + 610 cap` rows before the register's
eleven. -/
theorem closeLane_r_clear (T : SpongeTree (ZMod Q) 4) (ha : T.arity = 3) (hw : T.width = 4)
    (hd : T.digest = 4) (cap : ℕ) :
    closeLaneWidth T 64 17 6 20 4 3 1 4 4 cap 8 26 8 25 16 0 = 56560 + 608 * cap ∧
      closeLaneHeight T 64 17 6 20 4 3 1 4 4 cap 8 26 8 25 16 0 = 56591 + 610 * cap := by
  simp only [closeLaneWidth, closeLaneHeight, closeStateWidth, closeStateHeight, closeKindWidth,
    closeKindHeight, closeOpenWidth, closeOpenHeight, pathCalls_r T ha hw hd, ha, hd,
    laneDigestSize, laneAccLen, rSlotsHashSize, digestSize, hashCalls_rate_twelve]
  constructor <;> ring

/-- **The lane's input columns with no opening at variant R's sizes**: `4,088 + 18 cap`. -/
theorem closeInputWidth_r_clear (r : ℕ) (T : SpongeTree (ZMod Q) 4) (ha : T.arity = 3)
    (hw : T.width = 4) (hd : T.digest = 4) (cap : ℕ) :
    closeInputWidth r 17 6 20 3 1 T 4 cap 16 0 = 4088 + 18 * cap := by
  unfold closeInputWidth closeLastBase closeSideBase closeKindBlock
  rw [closeAccWidth_r, ha, hw, hd]
  ring

/-- The accumulators' tree has arity 3. -/
theorem rAcc_arity_pos (T : V1Tags) : 0 < (rVerifierStep T).acc.arity := by
  change 0 < 3
  norm_num

/-- Twice the arity of the accumulators' tree is below `q`. -/
theorem rAcc_arity_two (T : V1Tags) : 2 * (rVerifierStep T).acc.arity ≤ Q := by
  change 2 * 3 ≤ Q
  rw [Params.v1Modulus_eq]
  norm_num

/-- **A shape of the register for a run with no hash accumulator**: whether both kinds have
slots, the places a kind, the index variables of a shared lane, and the variables of the main
table. The step slots are from cell `2^21`.

* `places`: at most 64 places a kind, the scheme's cap.
* `slots`: the `cap + 1` slots fit the `2^index` slots of a shared lane.
* `rounds`: at most 263 index variables, so the one sum-check's rounds, degree and members
  are at most 300 together.
* `cells`: the closing lane's `2^21` cells and each slot's `2^21` cells fit the main table. -/
structure RegisterShape where
  both : Bool
  cap : ℕ
  index : ℕ
  wVars : ℕ
  places : cap ≤ 64
  slots : cap + 1 ≤ 2 ^ index
  rounds : index ≤ 263
  cells : 2 ^ 21 + registerStride both * (cap + 1) * 2 ^ 21 ≤ 2 ^ wVars

/-- **A run of one step**: the light kind alone with no place, a main table of `2^22` cells. -/
def oneStepShape : RegisterShape :=
  ⟨false, 0, 0, 22, by norm_num, by norm_num, by norm_num, by norm_num [registerStride]⟩

/-- **A run of at most 7 steps**: the light kind alone with 6 places, `2^24` cells. -/
def sevenStepShape : RegisterShape :=
  ⟨false, 6, 3, 24, by norm_num, by norm_num, by norm_num, by norm_num [registerStride]⟩

/-- **A run before its first refresh**: the light kind alone with 64 places, `2^28` cells. -/
def beforeRefreshShape : RegisterShape :=
  ⟨false, 64, 7, 28, by norm_num, by norm_num, by norm_num, by norm_num [registerStride]⟩

/-- **Both kinds with no hash accumulator**: 64 places a kind, `2^29` cells. -/
def bothKindsShape : RegisterShape :=
  ⟨true, 64, 7, 29, by norm_num, by norm_num, by norm_num, by norm_num [registerStride]⟩

section Scheme

variable (children : ℕ) (hK : children + 1 < 2 ^ 32) (params : List ℕ) (seed : List UInt8)
  (circuits : Slots (LaneStepCircuit Q 64 6 20 21 4)) (B : Block Q 4) (T : V1Tags)
  (Ms : CircuitKind → SideGadget) (lays : Slots (LaneLayoutC 21 (2 ^ 20) 64))
  (words : Slots (List ℕ)) (tags : List ℕ)

local notation "𝐑" => rScheme children hK params seed circuits B T Ms lays words

/-- **The layout's sizes hold at variant R's sizes** for every shape: the closing lane's
`4,088 + 18 cap` input columns are below `2^21`, the slots are inside the table, and the
lane's `56,602 + 610 cap` rows with the `cap + 1` added rows are below `2^26`. -/
theorem rRegisterSizes (s : RegisterShape) :
    RegisterSizes (rFolds children hK params seed circuits B) Ms lays words (rVerifierStep T)
      (rSystems children hK params seed circuits B T Ms lays words) Nat.one_pos s.cap
      (rAcc_arity_pos T) (rAcc_arity_two T) s.both s.wVars (2 ^ 21) s.index := by
  have places := s.places
  have pow : 2 ^ 21 ≤ 2 ^ s.wVars := (Nat.le_add_right _ _).trans s.cells
  refine ⟨?_, s.cells, ?_, fun P => ?_, places, cap_lt⟩
  · refine le_trans ?_ pow
    change closeInputWidth 2 17 6 20 3 1 (rVerifierStep T).acc 4 s.cap 16 0 ≤ _
    rw [closeInputWidth_r_clear 2 _ rfl rfl rfl]
    omega
  · exact (Nat.mul_le_mul_right _ s.slots).trans (by rw [← pow_add, Nat.add_comm])
  · rw [closeRows_length]
    change closeLaneHeight (rVerifierStep T).acc 64 17 6 20 4 3 1 4 4 s.cap 8 26 8 25 16 0 + 11 +
      (s.cap + 1) ≤ _
    rw [(closeLane_r_clear _ rfl rfl rfl s.cap).2]
    have : 2 ^ 26 ≤ 2 ^ (6 + 20 + s.index) := Nat.pow_le_pow_right (by norm_num) (by omega)
    omega

/-- **The closing lane's own columns are inside its `2^21` cells**: its input columns and its
own, `60,648 + 626 cap`, end before the step slots. -/
theorem rRegisterLane_inside (s : RegisterShape)
    (P : ClosePublic RField (stepShape (rTwoSlot children params seed circuits B) rColumns).zw
      (6 + 20) 25 0) :
    closeInputWidth 2 17 6 20 3 1 (rVerifierStep T).acc 4 s.cap 16 0 +
        closeWidth (cap := s.cap) (h := 16)
          (stepShape (rTwoSlot children params seed circuits B) rColumns)
          (rTags children params seed circuits B T) (rVerifierStep T).acc (rAcc_arity_pos T)
          (rAcc_arity_two T) (𝐑).scheme.key P ≤ 2 ^ 21 := by
  have places := s.places
  rw [closeWidth_eq, closeInputWidth_r_clear 2 _ rfl rfl rfl]
  change _ + closeLaneWidth (rVerifierStep T).acc 64 17 6 20 4 3 1 4 4 s.cap 8 26 8 25 16 0 ≤ _
  rw [(closeLane_r_clear _ rfl rfl rfl s.cap).1]
  omega

/-- The accumulators' tree has `3^16` leaves, below `q`. -/
theorem rAcc_leaves_lt (T : V1Tags) :
    (rVerifierStep T).acc.arity ^ (rVerifierStep T).accHeight < Q := by
  change 3 ^ 16 < Q
  rw [Params.v1Modulus_eq]
  norm_num

/-- **The setup of the game with drawn positions at variant R's sizes**, for a run with no hash
accumulator, at a shape and on any permutation `O`: `registerSetup` with the generator `2`,
the two coordinates of `F_{q^4}` over `F_{q^2}` and the step slots from cell `2^21`. -/
noncomputable def rRegisterSetup (s : RegisterShape)
    (O : Block (ZMod Q) 12 4 → Block (ZMod Q) 12 4) :
    (𝐑).DirectCloseCoin (rSpot tags) (Slots ℕ) O (Fq2 Q 2) :=
  registerSetup (rFolds children hK params seed circuits B) Ms lays words (rVerifierStep T)
    (rSystems children hK params seed circuits B T Ms lays words) Nat.one_pos
    (rRegisterSizes children hK params seed circuits B T Ms lays words s)
    rfl (rCompiled_towerCoords _ _) (by norm_num) (rAcc_leaves_lt T) (rCompiled_accLeaves _ _)
    (fun _ => rfl)
    (fun kind => (rSharedLongest children hK params seed T circuits B Ms lays words kind).le)
    (algebraMap (ZMod Q) RField 2)
    (rCompactField children hK params seed T circuits B Ms lays words).1 2
    (fun i => (Fq4.towerBasis (q := Q) (r := 2)).coord i)
    (rCompactField children hK params seed T circuits B Ms lays words).2.1
    (rCompactField children hK params seed T circuits B Ms lays words).2.2 O

/-- **The setup's sizes**: two coordinates, degree 8, three lanes of four named values, the
shape's main table, and at every view a batch of three members with `26 + index` rounds. -/
theorem rRegisterSetup_sizes (s : RegisterShape)
    (O : Block (ZMod Q) 12 4 → Block (ZMod Q) 12 4) :
    let S := rRegisterSetup children hK params seed circuits B T Ms lays words tags s O
    S.coords = 2 ∧ S.degree = 8 ∧ S.lanes = 3 ∧ S.values = 4 ∧ S.wVars = s.wVars ∧
      ∀ V, (S.batch V).n = 26 + s.index ∧ (S.batch V).members = 3 :=
  ⟨rfl, rfl, rfl, rfl, rfl, fun _ => ⟨rfl, rfl⟩⟩

/-- **The setup's messages are those that `compactBeforeRefresh` counts**, in the register of
the light kind alone: the first message is the step count and two states of 4, the main
message is two depths and the table, a round of the one sum-check sends 7 elements for
`26 + index` rounds, the named message is two lanes' four values, and the main sum-check has
`wVars` rounds of two elements. So the game's messages outside the table are
`391 + 14 index + 4 wVars` elements of `ℤ_q`: 479 for one step, 601 before the first
refresh.

The conjunct on `RoundCodec.derived 1` names no field of the setup: it is the codec of the
scalar main sum-check, which `compactMainGame` fixes for every setup
(`Proofs/Compression/Fresh/Direct/SharedClaim.lean`). -/
theorem rRegisterSetup_shape (s : RegisterShape) (light : s.both = false)
    (O : Block (ZMod Q) 12 4 → Block (ZMod Q) 12 4) :
    let S := rRegisterSetup children hK params seed circuits B T Ms lays words tags s O
    let shape := compactBeforeRefresh s.index s.wVars
    S.First = (ℕ × (Fin shape.state → ZMod Q) × (Fin shape.state → ZMod Q)) ∧
      S.Main = (Slots ℕ × (ℕ → ZMod Q)) ∧ shape.shown = 2 ∧ shape.accumulators = 0 ∧
      (∀ V α, (S.codec V α).Msg = (Fin shape.roundElements → Fq2 Q 2)) ∧
      (∀ V, (S.batch V).n = shape.sumRounds) ∧
      S.Named = (Fin 2 → Fin 4 → Fq2 Q 2) ∧ shape.named = 2 * 4 ∧
      S.wVars = shape.mainRounds ∧
      (RoundCodec.derived (K := Fq2 Q 2) 1).Msg = (Fin 2 → Fq2 Q 2) ∧
      shape.elements = 391 + 14 * s.index + 4 * s.wVars := by
  obtain ⟨both, cap, index, wVars, places, slots, rounds, cells⟩ := s
  subst light
  exact ⟨rfl, rfl, rfl, rfl, fun _ _ => rfl, fun _ => rfl, rfl, rfl, rfl, rfl,
    (compactBeforeRefresh_elements index wVars).1⟩

/-- The counts of the three shapes of the light kind alone: 479, 529 and 601 elements. -/
theorem registerShape_elements :
    (compactBeforeRefresh oneStepShape.index oneStepShape.wVars).elements = 479 ∧
      (compactBeforeRefresh sevenStepShape.index sevenStepShape.wVars).elements = 529 ∧
      (compactBeforeRefresh beforeRefreshShape.index beforeRefreshShape.wVars).elements = 601 ∧
      compactBeforeRefresh oneStepShape.index oneStepShape.wVars = compactOneStep :=
  ⟨rfl, rfl, rfl, rfl⟩

/-- **Both kinds with no hash accumulator, as the compact layout counts it**: the shape of
`compactBeforeRefresh` with three lanes of 4 named values, the two kinds' shared step lanes and
the closing lane. -/
def compactBothKinds (index main : ℕ) : CompactShape :=
  ⟨4, 2, 0, 208, 26 + index, 7, 12, main⟩

/-- **Both kinds with no hash accumulator send `399 + 14 index + 4 main` elements** outside
the opening and one commitment: 613 at `2^7` slots a lane and `2^29` cells, 8 more than the
register of the light kind alone at those sizes, the refresh lane's four named values of `E`. -/
theorem compactBothKinds_elements (index main : ℕ) :
    (compactBothKinds index main).elements = 399 + 14 * index + 4 * main ∧
      (compactBothKinds index main).commitments = 1 ∧
      (compactBothKinds bothKindsShape.index bothKindsShape.wVars).elements = 613 ∧
      (compactBothKinds index main).elements =
        (compactBeforeRefresh index main).elements + 8 := by
  refine ⟨?_, rfl, by decide, ?_⟩ <;>
    simp only [CompactShape.elements, compactBothKinds, compactBeforeRefresh] <;> ring

/-- **The setup's messages with both kinds' slots are those that `compactBothKinds` counts**:
the first message is the step count and two states of 4, the main message is two depths and
the table, a round of the one sum-check sends 7 elements for `26 + index` rounds, the named
message is three lanes' four values, and the main sum-check has `wVars` rounds of two
elements. So the game's messages outside the table are `399 + 14 index + 4 wVars` elements of
`ℤ_q`: 613 at `bothKindsShape`.

The conjunct on `RoundCodec.derived 1` names no field of the setup: it is the codec of the
scalar main sum-check, which `compactMainGame` fixes for every setup. -/
theorem rRegisterSetup_shape_both (s : RegisterShape) (both : s.both = true)
    (O : Block (ZMod Q) 12 4 → Block (ZMod Q) 12 4) :
    let S := rRegisterSetup children hK params seed circuits B T Ms lays words tags s O
    let shape := compactBothKinds s.index s.wVars
    S.First = (ℕ × (Fin shape.state → ZMod Q) × (Fin shape.state → ZMod Q)) ∧
      S.Main = (Slots ℕ × (ℕ → ZMod Q)) ∧ shape.shown = 2 ∧ shape.accumulators = 0 ∧
      (∀ V α, (S.codec V α).Msg = (Fin shape.roundElements → Fq2 Q 2)) ∧
      (∀ V, (S.batch V).n = shape.sumRounds) ∧
      S.Named = (Fin 3 → Fin 4 → Fq2 Q 2) ∧ shape.named = 3 * 4 ∧
      S.wVars = shape.mainRounds ∧
      (RoundCodec.derived (K := Fq2 Q 2) 1).Msg = (Fin 2 → Fq2 Q 2) ∧
      shape.elements = 399 + 14 * s.index + 4 * s.wVars := by
  obtain ⟨both', cap, index, wVars, places, slots, rounds, cells⟩ := s
  subst both
  exact ⟨rfl, rfl, rfl, rfl, fun _ _ => rfl, fun _ => rfl, rfl, rfl, rfl, rfl,
    (compactBothKinds_elements index wVars).1⟩

/-- **The setup's draws fit** with error at most `2^−119`. -/
theorem rRegisterSetup_fits (s : RegisterShape)
    (O : Block (ZMod Q) 12 4 → Block (ZMod Q) 12 4) :
    (rRegisterSetup children hK params seed circuits B T Ms lays words params s O).Fits
      (1 / 2 ^ 119) :=
  DirectCloseCoin.Fits.of_sizes _ three_hundred_le
    (rScheme_spotDraw_le children hK params seed circuits B T Ms lays words params)
    (by norm_num) (by change 134 + 134 + 2 ≤ 300; norm_num) (by change 2 + 2 ≤ 300; norm_num)
    (fun _ => by have := s.rounds; change 6 + 20 + s.index + 8 + 3 ≤ 300; omega)
    (by change 3 + 4 + 2 ≤ 300; norm_num)

/-- **The game with drawn positions on the constructed setup**, for a run with no hash
accumulator, at `children` children. At a parameter list, a seed and five tags, take any
circuits, block, side gadgets, lane layouts and lane words, a shape of the register and any
permutation `O`. The setup is `rRegisterSetup`: nothing here is conditional on a setup.

* **No hash accumulator**: the first message of the setup holds none.
* **The draws fit** with error at most `2^−119`.
* **Knowledge for the clear final verifier, with ideal openings.** A prover with `queries`
  queries in the state-restoration experiment makes the verifier accept two tables whose clear
  claim the clear final verifier `DirectCloseAccepts` rejects on `O` with probability at most
  `queries / 2^119`.
* **With Akita's openings.** Under DR-028's `OpeningKnowledge` for this game and that event,
  with the error `εAkita`, each prover wins with probability at most
  `queries / 2^119 + εAkita`.
* **The encodings lose nothing** (`DirectCloseCoin.Lossless`).
* **The run accepts a table that clears the register.** A prover with a first message and, at
  each draw, a main message whose table clears the batch at every batching challenge is
  accepted with probability 1, and the accepted two tables have any property `Good` that those
  messages' two tables have.

`O` is any function, so the statement holds on Poseidon2: the setup opens no path. `εAkita` has
no number. The count is for interactive coins. That a clear claim which the clear final
verifier accepts has a table that clears the register is `RDirectCloseSetupComplete` of
`tests/V1R/TwoSlotRDirectCloseHonest.lean`. -/
def RDirectCloseSetup (children : ℕ) (hK : children + 1 < 2 ^ 32) (params : List ℕ)
    (seed : List UInt8) (T : V1Tags) : Prop :=
  ∀ (circuits : Slots (LaneStepCircuit Q 64 6 20 21 4)) (B : Block Q 4)
    (Ms : CircuitKind → SideGadget) (lays : Slots (LaneLayoutC 21 (2 ^ 20) 64))
    (words : Slots (List ℕ)) (s : RegisterShape)
    (O : Block (ZMod Q) 12 4 → Block (ZMod Q) 12 4),
    let R := rScheme children hK params seed circuits B T Ms lays words
    let S := rRegisterSetup children hK params seed circuits B T Ms lays words params s O
    (∀ f kind, (S.opening f).first kind = none) ∧
    S.Fits (1 / 2 ^ 119) ∧
    (∀ (st : Strategy (Option (Option (R.CoinTranscript (rSpot params) (Fq2 Q 2)))))
      (queries : ℕ),
      prob st (restore S.game queries [])
        (fun res => ¬ ∀ a, res = some a → ∀ t, a = some t →
          R.DirectCloseAccepts (rSpot params) O t.close.claim) ≤ queries * (1 / 2 ^ 119)) ∧
    (∀ (Real : Type) (winsOf : Real → ℝ) (queries : ℕ) (εAkita : ℝ),
      OpeningKnowledge S.game winsOf
          (fun res => ¬ ∀ a, res = some a → ∀ t, a = some t →
            R.DirectCloseAccepts (rSpot params) O t.close.claim) queries εAkita →
        ∀ real, winsOf real ≤ queries * (1 / 2 ^ 119) + εAkita) ∧
    S.Lossless ∧
    ∀ (f : S.First) (Good : R.CloseTranscript (rSpot params) (Fq2 Q 2) → Prop),
      (∀ (x : SpotCoins (rSpot params)) (point : Fin 21 → Fq2 Q 2), ∃ m, ∀ batch,
        S.Clears (R.placesAt (rSpot params) x.lists) f point m batch ∧
          Good (S.transcript f point m batch)) →
      prob (ensuring fun res => ∃ t, res = some t ∧ Good t.close) S.game
        (fun res => ∃ t, res = some t ∧ Good t.close) = 1

theorem rDirectCloseSetup_of (T : V1Tags) : RDirectCloseSetup children hK params seed T := by
  intro circuits B Ms lays words s O R S
  have hval : ∀ kind, Function.Injective (R.steps kind).val := fun _ => ZMod.val_injective Q
  have hlt : ∀ kind x, (R.steps kind).val x < Fintype.card (ZMod Q) := fun _ x => by
    rw [card_v1Field]
    exact ZMod.val_lt x
  have fits := rRegisterSetup_fits children hK params seed circuits B T Ms lays words s O
  have lossless : S.Lossless := registerSetup_lossless _ _ _ _ _ _ _ _ _ _ _ _ _ _ _ _ _ _ _ _ _ _
  refine ⟨fun _ _ => rfl, fits, fun st queries => S.sound_clear (fun _ _ => rfl) fits hval hlt st
    queries, fun Real winsOf queries εAkita akita real =>
      S.real_sound_clear (fun _ _ => rfl) fits hval hlt winsOf queries εAkita akita real,
    lossless, fun f Good honest => S.game_complete_prob lossless f Good fun x point => ?_⟩
  obtain ⟨m, each⟩ := honest x point
  refine ⟨m, fun batch => ⟨(each batch).1, ?_, (each batch).2⟩⟩
  intro kind a w c h
  cases h

/-- **The game accepts a statement whose cells open, with probability 1.** At a shape, a
permutation `O`, a statement `f` and depths, suppose that at each draw of the positions and
the consistency point the prover has a table `W` of cells of `ℤ_q` with

* the clear check of the statement and the depths;
* the closing lane's input cells open (`CloseCellsOpen`), and in the register of the light
  kind alone the rows `lightOnlyRows` hold;
* each slot of a kind's shared step lane has its gate at `1` and a step that satisfies the
  kind's system at the public input in its cells, or reads zeros alone.

Then the prover of `rRegisterSetup` is accepted with probability 1 on a transcript with the
statement `f`. The prover fills the closing lane's own columns (`register_clears`); the lane's
columns are inside its `2^21` cells (`rRegisterLane_inside`) and no term of a kind's CCS is
empty (`rSharedTerms`). The table of a claim that the clear final verifier accepts is in
`tests/V1R/TwoSlotRDirectCloseHonest.lean` (`rRegisterSetup_clears`). -/
theorem rRegisterSetup_accepts (s : RegisterShape)
    (O : Block (ZMod Q) 12 4 → Block (ZMod Q) 12 4)
    (f : ℕ × (𝐑).types.State × (𝐑).types.State) (depths : Slots ℕ)
    (honest : ∀ (x : SpotCoins (rSpot tags)) (point : Fin 21 → Fq2 Q 2), ∃ W : ℕ → ZMod Q,
      RegisterClear (rFolds children hK params seed circuits B) Ms lays words (rVerifierStep T)
          (rSystems children hK params seed circuits B T Ms lays words) Nat.one_pos (rSpot tags)
          (CompactView.at ((𝐑).placesAt (rSpot tags) x.lists) ⟨f.1, f.2.1, f.2.2, fun _ => none⟩
            depths point 0) ∧
        CloseCellsOpen (rFolds children hK params seed circuits B) Ms lays words
          (rVerifierStep T) (rSystems children hK params seed circuits B T Ms lays words)
          Nat.one_pos s.cap 0
          (registerPublic (rFolds children hK params seed circuits B) Ms lays words
            (rVerifierStep T) (rSystems children hK params seed circuits B T Ms lays words)
            Nat.one_pos (rSpot tags)
            (CompactView.at ((𝐑).placesAt (rSpot tags) x.lists)
              ⟨f.1, f.2.1, f.2.2, fun _ => none⟩ depths point 0))
          (tableEnv s.wVars W) ∧
        (s.both = false → RowsHold (tableEnv s.wVars W)
          (lightOnlyRows (rTwoSlot children params seed circuits B) rColumns (rVerifierStep T)
            s.cap)) ∧
        ∀ kind, ∀ t < registerCount s.cap s.both kind,
          ((stepGate (rTwoSlot children params seed circuits B) rColumns (rVerifierStep T) s.cap
              0 kind t).elim 1 W = 1 ∧
            ((rSteps children hK params seed circuits B T Ms lays words).cs kind).toSystem.Sat
              (fun a => W (stepCell (rTwoSlot children params seed circuits B) rColumns
                (rVerifierStep T) s.cap 0 kind t a))
              (DirectFresh.SharedLane.slotWit W (stepRead (rTwoSlot children params seed circuits B)
                rColumns (rVerifierStep T) s.cap 0 (2 ^ 21) (registerStride s.both) kind) t)) ∨
          ∀ c, DirectFresh.SharedLane.slotVal W (stepRead (rTwoSlot children params seed circuits B)
            rColumns (rVerifierStep T) s.cap 0 (2 ^ 21) (registerStride s.both) kind) t c = 0) :
    let S := rRegisterSetup children hK params seed circuits B T Ms lays words tags s O
    prob (ensuring fun res => ∃ t, res = some t ∧ t.close.opening = S.opening f) S.game
      (fun res => ∃ t, res = some t ∧ t.close.opening = S.opening f) = 1 := by
  intro S
  have lossless : S.Lossless := registerSetup_lossless _ _ _ _ _ _ _ _ _ _ _ _ _ _ _ _ _ _ _ _ _ _
  refine S.game_complete_prob lossless f (fun t => t.opening = S.opening f) fun x point => ?_
  obtain ⟨W, clear, opens, single, steps⟩ := honest x point
  obtain ⟨W', -, cleared⟩ := registerSetup_clears _ _ _ _ _ _ _
    (rRegisterSizes children hK params seed circuits B T Ms lays words s) rfl
    (rCompiled_towerCoords _ _) (by norm_num) (rAcc_leaves_lt T) (rCompiled_accLeaves _ _)
    (fun _ => rfl)
    (fun kind => (rSharedLongest children hK params seed T circuits B Ms lays words kind).le)
    (algebraMap (ZMod Q) RField 2)
    (rCompactField children hK params seed T circuits B Ms lays words).1 2
    (fun i => (Fq4.towerBasis (q := Q) (r := 2)).coord i)
    (rCompactField children hK params seed T circuits B Ms lays words).2.1
    (rCompactField children hK params seed T circuits B Ms lays words).2.2 O
    ((𝐑).placesAt (rSpot tags) x.lists) f point depths 0 clear
    (rRegisterLane_inside children hK params seed circuits B T Ms lays words s _)
    (rSharedTerms children hK params seed T circuits B Ms lays words) W opens single steps
  refine ⟨(depths, W'), fun batch => ⟨cleared batch, ?_, rfl⟩⟩
  intro kind a w c h
  cases h

/-- **The composed bound of the game with drawn positions and the ideal direct close on a setup
with no hash accumulator**, for variant R `R` at its sizes and the layouts `L`, with 134
positions a kind, on a setup `S σ` on every permutation `σ`. It is `RDirectCloseCoinComposedOn`
with the event `CoinClearExtractionFails`: the event has no condition on a declared word,
because a transcript with no hash accumulator declares none.

Take an experiment `I` of at most `n ≤ 2^64` forward and backward queries to `σ` that on each
`σ` is a run of the state-restoration experiment of `(S σ).game` with `queries` restorations,
and a bound of at most `2^49` exported certificates a kind.

* **Ideal openings.** The probability of `CoinClearExtractionFails`, over a uniform `σ` and the
  verifier's coins, is at most `queries / 2^119 + rCoinError` at `n` queries plus the ideal
  verifier's. The event: the experiment ends with an accepted transcript, the prover's exported
  certificates for the transcript's clear claim are within the bound, verify on `σ` and open
  the export digests, and the extractor returns neither a valid run from `z_0` to `z_n` nor a
  collision of a fixed Poseidon2 sponge.
* `rCoinError` there is below `2^−54`.
* **Akita's openings.** Under `OracleOpeningKnowledge` for these games and that event with the
  error `εAkita`, each prover has the event with probability at most
  `queries / 2^119 + rCoinError + εAkita`.

`εAkita` has no number, the register is on a uniform permutation, and the event is not a bound
on accepting a false statement: an output with no valid certificates is outside it. -/
def RDirectCloseClearComposedOn {children : ℕ} {hK : children + 1 < 2 ^ 32} {params : List ℕ}
    {seed : List UInt8} {circuits : Slots (LaneStepCircuit Q 64 6 20 21 4)} {B : Block Q 4}
    {T : V1Tags} {Ms : CircuitKind → SideGadget} {lays : Slots (LaneLayoutC 21 (2 ^ 20) 64)}
    {words : Slots (List ℕ)} (tags : List ℕ)
    (L : ∀ kind, (rScheme children hK params seed circuits B T Ms lays words).Layout kind)
    {Shown : Type} (S : ∀ σ : Perm (Block (ZMod Q) 12 4),
      (rScheme children hK params seed circuits B T Ms lays words).DirectCloseCoin (rSpot tags)
        Shown σ (Fq2 Q 2)) : Prop :=
  let R := rScheme children hK params seed circuits B T Ms lays words
  ∀ (Y : Type) (res : Y → Option (Option (R.CoinTranscript (rSpot tags) (Fq2 Q 2))))
      (claimOf : Y → R.DirectCloseIdealClaim (rSpot tags)) (n queries : ℕ), n ≤ 2 ^ 64 →
    ∀ bound : CircuitKind → ℕ, (∀ kind, bound kind ≤ 2 ^ 49) →
      (∀ I : Interaction (PermQuery (Block (ZMod Q) 12 4)) (Block (ZMod Q) 12 4) Y,
        I.QueryBound n →
        (∀ σ, Interaction.Plays (answer σ) res I (restore (S σ).game queries [])) →
        Interaction.share (fun σ : Perm (Block (ZMod Q) 12 4) => answer σ) I
            (R.CoinClearExtractionFails L rStepCode (rStepCorrector RField) bound res claimOf) ≤
          queries * (1 / 2 ^ 119) +
            ((rCoinError (bound .light) (bound .refresh)
              (n + rCoinCalls 134 (bound .light) (bound .refresh)) : ℚ) : ℝ)) ∧
      rCoinError (bound .light) (bound .refresh)
        (n + rCoinCalls 134 (bound .light) (bound .refresh)) < 1 / 2 ^ 54 ∧
      ∀ (Real : Type) (winsOf : Real → ℝ) (εAkita : ℝ),
        OracleOpeningKnowledge (fun σ : Perm (Block (ZMod Q) 12 4) => answer σ) res
            (fun σ => (S σ).game) winsOf
            (R.CoinClearExtractionFails L rStepCode (rStepCorrector RField) bound res claimOf) n
            queries εAkita →
          ∀ real, winsOf real ≤ queries * (1 / 2 ^ 119) +
            ((rCoinError (bound .light) (bound .refresh)
              (n + rCoinCalls 134 (bound .light) (bound .refresh)) : ℚ) : ℝ) + εAkita

/-- **The composed bound on the constructed setup at every shape**, for layouts whose step
circuits are sound and ranged with no condition on a certificate. -/
theorem rDirectCloseClearComposed_of (L : ∀ kind, (𝐑).Layout kind)
    (sound : ∀ kind, (𝐑).StepSound kind (L kind) fun _ _ => True)
    (ranged : ∀ kind, (𝐑).StepRanged kind (L kind)) (s : RegisterShape) :
    RDirectCloseClearComposedOn params L fun σ =>
      rRegisterSetup children hK params seed circuits B T Ms lays words params s σ := by
  intro Y res claimOf n queries hn bound hb
  have hval : ∀ kind, Function.Injective ((𝐑).steps kind).val := fun _ => ZMod.val_injective Q
  have hlt : ∀ kind x, ((𝐑).steps kind).val x < Fintype.card (ZMod Q) := fun _ x => by
    rw [card_v1Field]
    exact ZMod.val_lt x
  have ideal (I : Interaction (PermQuery (Block (ZMod Q) 12 4)) (Block (ZMod Q) 12 4) Y)
      (hI : I.QueryBound n)
      (plays : ∀ σ, Interaction.Plays (answer σ) res I (restore
        (rRegisterSetup children hK params seed circuits B T Ms lays words params s σ).game
        queries [])) :=
    DirectCloseCoin.composed_extraction_clear bound
      (fun A hA => (rCoin_sound children hK params seed circuits B T Ms lays words params L
        sound ranged A hA hn bound hb).1)
      (fun σ => rRegisterSetup children hK params seed circuits B T Ms lays words params s σ)
      (fun _ _ _ => rfl)
      (fun σ => rRegisterSetup_fits children hK params seed circuits B T Ms lays words s σ)
      hval hlt res claimOf I hI queries plays
  have hcalls : rCoinCalls 134 (bound .light) (bound .refresh) ≤
      rCoinCalls 134 (2 ^ 49) (2 ^ 49) := rCoinCalls_mono (hb .light) (hb .refresh)
  refine ⟨ideal, lt_of_le_of_lt (rCoinError_mono (hb .light) (hb .refresh)
    (Nat.add_le_add hn hcalls)) rCoinError_values.1, fun Real winsOf εAkita akita real => ?_⟩
  obtain ⟨I, hI, plays, simulated⟩ := akita real
  exact simulated.trans (add_le_add_left (ideal I hI plays) _)

end Scheme

/-- **The game with drawn positions on the constructed setup, with 9 children**, for a run
with no hash accumulator: `RDirectCloseSetup` at the deployed words and tags. It is
`V1RDirectCloseCoin` with the setup constructed and the clear final verifier as the target. -/
def V1RDirectCloseSetup : Prop :=
  AtDeployed (RDirectCloseSetup 9 nine_children)

theorem v1RDirectCloseSetup : V1RDirectCloseSetup := fun _ _ =>
  rDirectCloseSetup_of 9 nine_children _ _ _

/-- **The same with 10 children.** -/
def V1RDirectCloseSetupTen : Prop :=
  AtDeployed (RDirectCloseSetup 10 ten_children)

theorem v1RDirectCloseSetupTen : V1RDirectCloseSetupTen := fun _ _ =>
  rDirectCloseSetup_of 10 ten_children _ _ _

/-- **The constructed setup at the deployed seeded instance on Poseidon2**, with the sizes
that `V1RDirectCloseCoin` asks. For the deployed scheme and deciders of a seed, with 9
children, and each shape, `rRegisterSetup` on `Duplex.poseidonZ` is a setup of the game with
drawn positions in `F_{q^2}` such that

* the first message is the statement: the step count, `z_0` and `z_n`;
* the main message is both depths and a table of cells of `ℤ_q`;
* the opening of a first message is that statement with no hash accumulator;
* it has two coordinates, at most 300 for a batch's rounds, degree and members together, 9 for
  lanes, named values and 2, and the shape's main table;
* its draws fit `2^−119` and its encodings lose nothing.

The statement is on the named setup. The type `DirectCloseCoin` has members whose first message
is empty, and those bind nothing, so that the type has a member says nothing. -/
def V1RDirectCloseSetupSeeded : Prop :=
  ∀ (base : List ℕ) (circuits : Slots (LaneStepCircuit Q 64 6 20 21 4)) (B : Block Q 4)
    (lays : Slots (LaneLayoutC 21 (2 ^ 20) 64)) (words : Slots (List ℕ)) (seed : List UInt8)
    (s : RegisterShape),
    let R := v1Scheme base circuits B lays words seed
    let S : R.DirectCloseCoin (v1Deciders base seed) (Slots ℕ) (Duplex.poseidonZ Q) (Fq2 Q 2) :=
      rRegisterSetup 9 nine_children (rWords base seed) seed circuits B
        (rCertTags (rWords base seed)) _ lays words (rWords base seed) s (Duplex.poseidonZ Q)
    S.First = (ℕ × R.types.State × R.types.State) ∧ S.Main = (Slots ℕ × (ℕ → ZMod Q)) ∧
      (∀ f : ℕ × R.types.State × R.types.State,
        S.opening f = ⟨f.1, f.2.1, f.2.2, fun _ => none⟩) ∧
      S.coords ≤ 150 ∧ (∀ V, (S.batch V).n + S.degree + (S.batch V).members ≤ 300) ∧
      S.lanes + S.values + 2 ≤ 300 ∧ S.wVars = s.wVars ∧ S.Fits (1 / 2 ^ 119) ∧ S.Lossless

theorem v1RDirectCloseSetupSeeded : V1RDirectCloseSetupSeeded :=
  fun base circuits B lays words seed s =>
    ⟨rfl, rfl, fun _ => rfl, by change 2 ≤ 150; norm_num,
      fun _ => by have := s.rounds; change 6 + 20 + s.index + 8 + 3 ≤ 300; omega,
      by change 3 + 4 + 2 ≤ 300; norm_num, rfl,
      rRegisterSetup_fits 9 nine_children (rWords base seed) seed circuits B
        (rCertTags (rWords base seed)) _ lays words s (Duplex.poseidonZ Q),
      registerSetup_lossless _ _ _ _ _ _ _ _ _ _ _ _ _ _ _ _ _ _ _ _ _ _⟩

/-- The statement of `V1RDirectCloseSetupComposed` at a parameter list, a seed and any five
tags. -/
def V1RDirectCloseSetupComposedAt (params : List ℕ) (seed : List UInt8) (T : V1Tags) : Prop :=
  ∀ (circuits : Slots (LaneStepCircuit Q 64 6 20 21 4))
    (B : Block Q 4) (lays : Slots (LaneLayoutC 21 (2 ^ 20) 64))
    (words : Slots (List ℕ)), 314309 + B.rows.length ≤ 2 ^ 26 →
    ∀ s : RegisterShape,
      RDirectCloseClearComposedOn params
        (rIdealLayout 9 nine_children params seed circuits B T lays words)
        fun σ => rRegisterSetup 9 nine_children params seed circuits B T
          (rIdealSides 9 params seed circuits B T) lays words params s σ

theorem v1RDirectCloseSetupComposedAt (params : List ℕ) (seed : List UInt8) (T : V1Tags) :
    V1RDirectCloseSetupComposedAt params seed T := fun circuits B lays words _ s =>
  rDirectCloseClearComposed_of 9 nine_children params seed circuits B T _ lays words _
    (fun kind => rIdealStep_sound 9 nine_children params seed circuits B T lays words
      (rIdeal_refresh params seed circuits B T).2 (by norm_num) (by omega) kind)
    (rIdealStep_ranged 9 nine_children params seed circuits B T lays words) s

/-- **The composed bound on the constructed setup, with 9 children**: the bound of
`V1RDirectCloseCoinComposed` with the setup `rRegisterSetup` on every permutation, at every
shape, for the event `CoinClearExtractionFails` (`RDirectCloseClearComposedOn`). The setup holds
no hash accumulator, so every transcript of its game declares no word
(`DirectCloseCoin.game_ends_absent`) and the event has no condition `WordAnchored`. The
experiment is over a uniform permutation and the coins and the step circuits are the ideal
ones. It is not a statement on the fixed Poseidon2, and not a bound on accepting a false
statement. -/
def V1RDirectCloseSetupComposed : Prop :=
  AtDeployed V1RDirectCloseSetupComposedAt

theorem v1RDirectCloseSetupComposed : V1RDirectCloseSetupComposed := fun _ _ =>
  v1RDirectCloseSetupComposedAt _ _ _

/-- The statement of `V1RDirectCloseSetupComposedTen` at a parameter list, a seed and any five
tags. -/
def V1RDirectCloseSetupComposedTenAt (params : List ℕ) (seed : List UInt8) (T : V1Tags) :
    Prop :=
  ∀ (circuits : Slots (LaneStepCircuit Q 64 6 20 21 4))
    (B : Block Q 4) (lays : Slots (LaneLayoutC 21 (2 ^ 20) 64))
    (words : Slots (List ℕ)), 332901 + B.rows.length ≤ 2 ^ 26 →
    ∀ s : RegisterShape,
      RDirectCloseClearComposedOn params
        (rIdealLayout 10 ten_children params seed circuits B T lays words)
        fun σ => rRegisterSetup 10 ten_children params seed circuits B T
          (rIdealSides 10 params seed circuits B T) lays words params s σ

theorem v1RDirectCloseSetupComposedTenAt (params : List ℕ) (seed : List UInt8) (T : V1Tags) :
    V1RDirectCloseSetupComposedTenAt params seed T := fun circuits B lays words _ s =>
  rDirectCloseClearComposed_of 10 ten_children params seed circuits B T _ lays words _
    (fun kind => rIdealStep_sound 10 ten_children params seed circuits B T lays words
      (rIdeal_refresh_ten params seed circuits B T).2 (by norm_num) (by omega) kind)
    (rIdealStep_ranged 10 ten_children params seed circuits B T lays words) s

/-- **The composed bound on the constructed setup, with 10 children**: the bound of
`V1RDirectCloseCoinComposedTen` with the setup `rRegisterSetup` on every permutation, at every
shape, for the event `CoinClearExtractionFails` and a block whose rows from row 332,901 end
within `2^26`. As
`V1RDirectCloseSetupComposed`, it is an experiment over a uniform permutation and the coins for
the ideal step circuits, and not a statement on the fixed Poseidon2. -/
def V1RDirectCloseSetupComposedTen : Prop :=
  AtDeployed V1RDirectCloseSetupComposedTenAt

theorem v1RDirectCloseSetupComposedTen : V1RDirectCloseSetupComposedTen := fun _ _ =>
  v1RDirectCloseSetupComposedTenAt _ _ _

open ProtogaLattice.Claims ProtogaLattice.Exec.IVC.AdaptiveFoldGame in
/-- **The deployed step circuits with the game with drawn positions on the constructed setup,
under two named hypotheses**, for a run with no hash accumulator. At the deployed v1 instance
with nine children, a block that fits from row 1,374,051, an encoding of clear claims, a bound
on the steps, two machine profiles and an error `εTransfer`, assume

* the open proposition `OpenSecurity.two_slot_direct_close_transfer` at the deployed instance
  with the error `εTransfer`, and
* for a seed and a shape, Akita's opening knowledge `OpeningKnowledge` for the game of
  `rRegisterSetup` on Poseidon2 and the event that the clear final verifier rejects an accepted
  transcript's clear claim, with the error `εAkita`.

Then

* `V1RDirectCloseDeployedKnowledgeSoundStatement` holds at `εTransfer`, and
* each prover with Akita's openings makes the game's verifier accept two tables whose clear
  claim the clear final verifier rejects on Poseidon2 with probability at most
  `queries / 2^119 + εAkita`, over the verifier's coins at that seed.

The setup is constructed, so it is not a third hypothesis as in
`V1RDirectCloseCompressionDeployed`. The two conclusions are about two experiments and no
theorem joins them in one inequality. Neither hypothesis is proved for an error below one. The
setup holds no hash accumulator. A run past its first refresh has the setup of
`V1RDirectCloseAccSetupDeployed`, on Poseidon2 alone and for the relaxed predicate with the
spot check.

`Real` and `winsOf` are any type and any function: the second conclusion is the transfer
inequality of `OpeningKnowledge` for every experiment, and it says nothing of Akita until an
experiment of Akita's opening is given as `Real` with its winning probability as `winsOf` and
`OpeningKnowledge` is proved for them. -/
def V1RDirectCloseSetupDeployed : Prop :=
  ∀ (base : List ℕ) (circuits : Slots (LaneStepCircuit Q 64 6 20 21 4))
    (B : Block Q 4) (lays : Slots (LaneLayoutC 21 (2 ^ 20) 64))
    (words : Slots (List ℕ)), 1374051 + B.rows.length ≤ 2 ^ 26 →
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
        ∀ (seed : List UInt8) (s : RegisterShape) (Real : Type) (winsOf : Real → ℝ)
          (queries : ℕ) (εAkita : ℝ),
          OpeningKnowledge
              (rRegisterSetup 9 nine_children (rWords base seed) seed circuits B
                (rCertTags (rWords base seed)) _ lays words (rWords base seed) s
                (Duplex.poseidonZ Q)).game winsOf
              (fun res => ¬ ∀ a, res = some a → ∀ t, a = some t →
                (v1Scheme base circuits B lays words seed).DirectCloseAccepts
                  (v1Deciders base seed) (Duplex.poseidonZ Q) t.close.claim) queries εAkita →
            ∀ real, winsOf real ≤ queries * (1 / 2 ^ 119) + εAkita

theorem v1RDirectCloseSetupDeployed : V1RDirectCloseSetupDeployed := by
  intro base circuits B lays words hR claim depth attackCost extractCost εTransfer transfer
  refine ⟨(v1RDirectCloseTransferGives base circuits B lays words hR claim depth attackCost
    extractCost εTransfer).mp transfer, fun seed s => ?_⟩
  exact (rDirectCloseSetup_of 9 nine_children (rWords base seed) seed
    (rCertTags (rWords base seed)) circuits B _ lays words s (Duplex.poseidonZ Q)).2.2.2.1

open ProtogaLattice.Claims ProtogaLattice.Exec.IVC.AdaptiveFoldGame in
/-- **The same with 10 children**, at the deployed v1 instance with ten children
(`v1InstanceTen`, `v1SchemeTen`) and a block that fits from row 1,392,643: under the open
proposition `OpenSecurity.two_slot_direct_close_transfer` at that instance with the error
`εTransfer`, `V1RDirectCloseDeployedKnowledgeSoundStatementTen` holds at `εTransfer`, and
under `OpeningKnowledge` for the game of `rRegisterSetup` with 10 children on Poseidon2 with
the error `εAkita`, each prover wins with probability at most `queries / 2^119 + εAkita`. As
in `V1RDirectCloseSetupDeployed`, the two conclusions are about two experiments, neither
hypothesis is proved for an error below one, and `Real` and `winsOf` are any type and any
function. -/
def V1RDirectCloseSetupDeployedTen : Prop :=
  ∀ (base : List ℕ) (circuits : Slots (LaneStepCircuit Q 64 6 20 21 4))
    (B : Block Q 4) (lays : Slots (LaneLayoutC 21 (2 ^ 20) 64))
    (words : Slots (List ℕ)), 1392643 + B.rows.length ≤ 2 ^ 26 →
    ∀ (claim : ∀ seed, Encoding
        ((v1SchemeTen base circuits B lays words seed).DirectCloseClaim (v1Deciders base seed)))
      (depth : ℕ) (attackCost extractCost : MachineProfile) (εTransfer : ℚ),
      OpenSecurity.two_slot_direct_close_transfer
          (fun seed => v1InstanceTen base circuits B lays words seed)
          (fun seed => v1SchemeTen base circuits B lays words seed)
          (fun seed => v1Deciders base seed)
          (fun seed kind => rDeployedLayout 10 ten_children (rWords base seed) seed circuits B
            (rCertTags (rWords base seed)) lays words kind)
          base rStepCode (rStepCorrector RField) rStepError claim depth attackCost extractCost
          εTransfer →
      V1RDirectCloseDeployedKnowledgeSoundStatementTen base circuits B lays words claim depth
          attackCost extractCost εTransfer ∧
        ∀ (seed : List UInt8) (s : RegisterShape) (Real : Type) (winsOf : Real → ℝ)
          (queries : ℕ) (εAkita : ℝ),
          OpeningKnowledge
              (rRegisterSetup 10 ten_children (rWords base seed) seed circuits B
                (rCertTags (rWords base seed)) _ lays words (rWords base seed) s
                (Duplex.poseidonZ Q)).game winsOf
              (fun res => ¬ ∀ a, res = some a → ∀ t, a = some t →
                (v1SchemeTen base circuits B lays words seed).DirectCloseAccepts
                  (v1Deciders base seed) (Duplex.poseidonZ Q) t.close.claim) queries εAkita →
            ∀ real, winsOf real ≤ queries * (1 / 2 ^ 119) + εAkita

theorem v1RDirectCloseSetupDeployedTen : V1RDirectCloseSetupDeployedTen := by
  intro base circuits B lays words hR claim depth attackCost extractCost εTransfer transfer
  refine ⟨(v1RDirectCloseTransferGivesTen base circuits B lays words hR claim depth attackCost
    extractCost εTransfer).mp transfer, fun seed s => ?_⟩
  exact (rDirectCloseSetup_of 10 ten_children (rWords base seed) seed
    (rCertTags (rWords base seed)) circuits B _ lays words s (Duplex.poseidonZ Q)).2.2.2.1

end ProtogaLattice.Tests.TwoSlotRDirectCloseSetup

#audit_axioms ProtogaLattice.Tests.TwoSlotRDirectCloseSetup.closeLane_r_clear
#audit_axioms ProtogaLattice.Tests.TwoSlotRDirectCloseSetup.closeInputWidth_r_clear
#audit_axioms ProtogaLattice.Tests.TwoSlotRDirectCloseSetup.rAcc_arity_pos
#audit_axioms ProtogaLattice.Tests.TwoSlotRDirectCloseSetup.rAcc_arity_two
#audit_axioms ProtogaLattice.Tests.TwoSlotRDirectCloseSetup.rRegisterSizes
#audit_axioms ProtogaLattice.Tests.TwoSlotRDirectCloseSetup.rRegisterLane_inside
#audit_axioms ProtogaLattice.Tests.TwoSlotRDirectCloseSetup.rAcc_leaves_lt
#audit_axioms ProtogaLattice.Tests.TwoSlotRDirectCloseSetup.rRegisterSetup_sizes
#audit_axioms ProtogaLattice.Tests.TwoSlotRDirectCloseSetup.rRegisterSetup_shape
#audit_axioms ProtogaLattice.Tests.TwoSlotRDirectCloseSetup.registerShape_elements
#audit_axioms ProtogaLattice.Tests.TwoSlotRDirectCloseSetup.compactBothKinds_elements
#audit_axioms ProtogaLattice.Tests.TwoSlotRDirectCloseSetup.rRegisterSetup_shape_both
#audit_axioms ProtogaLattice.Tests.TwoSlotRDirectCloseSetup.rRegisterSetup_fits
#audit_axioms ProtogaLattice.Tests.TwoSlotRDirectCloseSetup.rRegisterSetup_accepts
#audit_axioms ProtogaLattice.Tests.TwoSlotRDirectCloseSetup.rDirectCloseSetup_of
#audit_axioms ProtogaLattice.Tests.TwoSlotRDirectCloseSetup.v1RDirectCloseSetup
#audit_axioms ProtogaLattice.Tests.TwoSlotRDirectCloseSetup.v1RDirectCloseSetupTen
#audit_axioms ProtogaLattice.Tests.TwoSlotRDirectCloseSetup.v1RDirectCloseSetupSeeded
#audit_axioms ProtogaLattice.Tests.TwoSlotRDirectCloseSetup.rDirectCloseClearComposed_of
#audit_axioms ProtogaLattice.Tests.TwoSlotRDirectCloseSetup.v1RDirectCloseSetupComposedAt
#audit_axioms ProtogaLattice.Tests.TwoSlotRDirectCloseSetup.v1RDirectCloseSetupComposed
#audit_axioms ProtogaLattice.Tests.TwoSlotRDirectCloseSetup.v1RDirectCloseSetupDeployed
#audit_axioms ProtogaLattice.Tests.TwoSlotRDirectCloseSetup.v1RDirectCloseSetupComposedTenAt
#audit_axioms ProtogaLattice.Tests.TwoSlotRDirectCloseSetup.v1RDirectCloseSetupComposedTen
#audit_axioms ProtogaLattice.Tests.TwoSlotRDirectCloseSetup.v1RDirectCloseSetupDeployedTen
