import ProtogaLattice.Proofs.IVC.Scheme.DirectCloseRegister.CubedSetup
import ProtogaLattice.Proofs.IVC.Scheme.TwoSlotRDirectCloseCubedOutput
import tests.V1R.TwoSlotRDirectCloseSetup
import tests.Meta.AxiomAudit

/-!
# Variant R at its sizes: the register with cube members, a sum-check of degree 4

Decision record: `paper/decisions/DR-051-final-proof-size-reduction.md`, section 4.
`tests/V1R/TwoSlotRDirectCloseSetup.lean` has the constructed setup of the game with drawn
positions for a run with no hash accumulator, with one sum-check of degree 8. Here is the
second register on the same two tables, with three cube members and one sum-check of degree 4.

* `rSharedCubedLongest`: each kind's CCS has at most 3 factors in a term with cubes.
* `rRegisterReduced`: **the second register at variant R's sizes.**
* `rRegisterReduced_sizes`, `rRegisterReduced_shape`, `rRegisterReduced_shape_both`: its sizes,
  and its messages as `compactCubedBeforeRefresh` and `compactCubedBothKinds` count them.
* `rRegisterReduced_fits`: its draws fit with error at most `2^−119`.
* `RDirectCloseCubed`, `rDirectCloseCubed_of`: **the second game at variant R's sizes**:
  knowledge for the clear final verifier with ideal openings and with Akita's, lossless
  encodings, and acceptance of a table that clears the register and holds the cubes.
* `V1RDirectCloseCubed`, `v1RDirectCloseCubed`: the statement at the deployed parameters.
-/

namespace ProtogaLattice.Tests.TwoSlotRDirectCloseCubed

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
  ProtogaLattice.Tests.TwoSlotRIdealTen ProtogaLattice.Tests.TwoSlotRDirectCloseSetup
open ProtogaLattice.RoK.PermQuery

attribute [local instance] fact_nonSquare_v1 fact_towerNonSquare_v1 fact_five_lt_v1
attribute [local instance high] neZero_64
local notation "Q" => Params.v1Modulus

/-- **Each kind's CCS of variant R has at most 3 factors in a term with cubes** of its fourth
matrix: the seventh power is two cubes and the matrix. So the rows with cube members have
degree 3, whatever the circuits, the block and the side gadgets. -/
theorem rSharedCubedLongest (children : ℕ) (hK : children + 1 < 2 ^ 32) (params : List ℕ)
    (seed : List UInt8) (T : V1Tags) (circuits : Slots (LaneStepCircuit Q 64 6 20 21 4))
    (B : Block Q 4) (Ms : CircuitKind → SideGadget)
    (lays : Slots (LaneLayoutC 21 (2 ^ 20) 64)) (words : Slots (List ℕ)) (kind : CircuitKind) :
    ((rSteps children hK params seed circuits B T Ms lays words).cs kind).cubedLongest 3 = 3 := by
  cases kind <;> rfl

section Scheme

variable (children : ℕ) (hK : children + 1 < 2 ^ 32) (params : List ℕ) (seed : List UInt8)
  (circuits : Slots (LaneStepCircuit Q 64 6 20 21 4)) (B : Block Q 4) (T : V1Tags)
  (Ms : CircuitKind → SideGadget) (lays : Slots (LaneLayoutC 21 (2 ^ 20) 64))
  (words : Slots (List ℕ)) (tags : List ℕ)

local notation "𝐑" => rScheme children hK params seed circuits B T Ms lays words

/-- **The second register at variant R's sizes**, for a run with no hash accumulator: the
register of `rRegisterSetup` with three cube members, at a shape, on any permutation `O` and
for any weights `cube` of the cube lanes. -/
noncomputable def rRegisterReduced (s : RegisterShape)
    (O : Block (ZMod Q) 12 4 → Block (ZMod Q) 12 4) (cube : Fin 3 → ℕ → ℕ → Fq2 Q 2) :
    (rRegisterSetup children hK params seed circuits B T Ms lays words tags s O).Reduced :=
  registerReduced (rFolds children hK params seed circuits B) Ms lays words (rVerifierStep T)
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
    (fun kind => (rSharedCubedLongest children hK params seed T circuits B Ms lays words kind).le)
    cube

/-- **The second register's sizes**: degree 4, six lanes of four named values, and at every
view a batch of six members with `26 + index` rounds. -/
theorem rRegisterReduced_sizes (s : RegisterShape)
    (O : Block (ZMod Q) 12 4 → Block (ZMod Q) 12 4) (cube : Fin 3 → ℕ → ℕ → Fq2 Q 2) :
    let D := rRegisterReduced children hK params seed circuits B T Ms lays words tags s O cube
    D.degree = 4 ∧ D.lanes = 6 ∧ D.values = 4 ∧
      ∀ V, (D.batch V).n = 26 + s.index ∧ (D.batch V).members = 6 ∧ (D.batch V).d = 4 :=
  ⟨rfl, rfl, rfl, fun _ => ⟨rfl, rfl, rfl⟩⟩

/-- **The second register's messages are those that `compactCubedBeforeRefresh` counts**, in
the register of the light kind alone: a round of the one sum-check sends 3 elements for
`26 + index` rounds, and the named message is two lanes' four values and the three cube lanes'
one. The first and main messages are the setup's. So the game's messages outside the table are
`189 + 6 index + 4 wVars` elements of `ℤ_q`: 277 for one step, 343 before the first refresh. -/
theorem rRegisterReduced_shape (s : RegisterShape) (light : s.both = false)
    (O : Block (ZMod Q) 12 4 → Block (ZMod Q) 12 4) (cube : Fin 3 → ℕ → ℕ → Fq2 Q 2) :
    let S := rRegisterSetup children hK params seed circuits B T Ms lays words tags s O
    let D := rRegisterReduced children hK params seed circuits B T Ms lays words tags s O cube
    let shape := compactCubedBeforeRefresh s.index s.wVars
    S.First = (ℕ × (Fin shape.state → ZMod Q) × (Fin shape.state → ZMod Q)) ∧
      S.Main = (Slots ℕ × (ℕ → ZMod Q)) ∧ shape.shown = 2 ∧ shape.accumulators = 0 ∧
      (∀ V α, (D.codec V α).Msg = (Fin shape.roundElements → Fq2 Q 2)) ∧
      (∀ V, (D.batch V).n = shape.sumRounds) ∧
      D.Named = ((Fin 2 → Fin 4 → Fq2 Q 2) × (Fin 3 → Fq2 Q 2)) ∧ shape.named = 2 * 4 + 3 ∧
      S.wVars = shape.mainRounds ∧
      shape.elements = 189 + 6 * s.index + 4 * s.wVars := by
  obtain ⟨both, cap, index, wVars, places, slots, rounds, cells⟩ := s
  subst light
  exact ⟨rfl, rfl, rfl, rfl, fun _ _ => rfl, fun _ => rfl, rfl, rfl, rfl,
    (compactCubed_elements index wVars 0).1⟩

/-- **The second register's messages with both kinds' slots are those that
`compactCubedBothKinds` counts**: `197 + 6 index + 4 wVars` elements of `ℤ_q`. -/
theorem rRegisterReduced_shape_both (s : RegisterShape) (both : s.both = true)
    (O : Block (ZMod Q) 12 4 → Block (ZMod Q) 12 4) (cube : Fin 3 → ℕ → ℕ → Fq2 Q 2) :
    let D := rRegisterReduced children hK params seed circuits B T Ms lays words tags s O cube
    let shape := compactCubedBothKinds s.index s.wVars
    (∀ V α, (D.codec V α).Msg = (Fin shape.roundElements → Fq2 Q 2)) ∧
      (∀ V, (D.batch V).n = shape.sumRounds) ∧
      D.Named = ((Fin 3 → Fin 4 → Fq2 Q 2) × (Fin 3 → Fq2 Q 2)) ∧ shape.named = 3 * 4 + 3 ∧
      shape.elements = 197 + 6 * s.index + 4 * s.wVars := by
  obtain ⟨both', cap, index, wVars, places, slots, rounds, cells⟩ := s
  subst both
  exact ⟨fun _ _ => rfl, fun _ => rfl, rfl, rfl, (compactCubed_elements index wVars 0).2.1⟩

/-- **The second register's draws fit** with error at most `2^−119`. -/
theorem rRegisterReduced_fits (s : RegisterShape)
    (O : Block (ZMod Q) 12 4 → Block (ZMod Q) 12 4) (cube : Fin 3 → ℕ → ℕ → Fq2 Q 2) :
    (rRegisterReduced children hK params seed circuits B T Ms lays words params s O cube).Fits
      (1 / 2 ^ 119) :=
  DirectCloseCoin.Reduced.Fits.of_sizes _ three_hundred_le
    (rScheme_spotDraw_le children hK params seed circuits B T Ms lays words params)
    (by norm_num) (by change 134 + 134 + 2 ≤ 300; norm_num) (by change 2 + 2 ≤ 300; norm_num)
    (fun _ => by have := s.rounds; change 6 + 20 + s.index + 4 + 6 ≤ 300; omega)
    (by change 6 + 4 + 2 ≤ 300; norm_num)

/-- **The second game on the constructed setup**, for a run with no hash accumulator, at
`children` children. At a parameter list, a seed and five tags, take any circuits, block, side
gadgets, lane layouts and lane words, a shape of the register, any permutation `O` and any
weights `cube` of the three cube lanes. The setup is `rRegisterSetup` and the second register
is `rRegisterReduced`: nothing here is conditional on a setup.

* **Degree 4**: the one sum-check has degree 4 and a round's message is 3 elements of `E`.
* **The draws fit** with error `2^−119`, which is not negative.
* **Knowledge for the clear final verifier, with ideal openings.** Every strategy of the
  prover in the state-restoration experiment with `queries` restorations makes the verifier
  accept two tables whose clear claim the clear final verifier `DirectCloseAccepts` rejects on
  `O` with probability at most `queries / 2^119`. The event is that of `RDirectCloseSetup`.
* **The number.** With at most `2^64` restorations the bound is at most `2^−55`.
* **With Akita's openings.** Under DR-028's `OpeningKnowledge` for the second game and that
  event, with the error `εAkita`, each prover wins with probability at most
  `queries / 2^119 + εAkita`.
* **The encodings lose nothing** (`Reduced.Lossless`).
* **The run accepts a table that clears the first register and holds the cubes.** A prover
  with a first message and, at each draw, a main message whose table clears the setup's batch
  at every batching challenge and, at every row, holds against `cube t` the cube of value `3`
  of member `t`, is accepted with probability 1, and the accepted two tables have any property
  `Good` that those messages' two tables have.

Knowledge holds for every `cube`. That some weights `cube` and some table hold the cubes of an
honest run inside the main table is not shown here: it needs a bound on the rows of each
circuit that have a seventh power, and the circuits here are any. `εAkita` has no number. The
count is for interactive coins. -/
def RDirectCloseCubed (children : ℕ) (hK : children + 1 < 2 ^ 32) (params : List ℕ)
    (seed : List UInt8) (T : V1Tags) : Prop :=
  ∀ (circuits : Slots (LaneStepCircuit Q 64 6 20 21 4)) (B : Block Q 4)
    (Ms : CircuitKind → SideGadget) (lays : Slots (LaneLayoutC 21 (2 ^ 20) 64))
    (words : Slots (List ℕ)) (s : RegisterShape)
    (O : Block (ZMod Q) 12 4 → Block (ZMod Q) 12 4) (cube : Fin 3 → ℕ → ℕ → Fq2 Q 2),
    let R := rScheme children hK params seed circuits B T Ms lays words
    let S := rRegisterSetup children hK params seed circuits B T Ms lays words params s O
    let D := rRegisterReduced children hK params seed circuits B T Ms lays words params s O cube
    (D.degree = 4 ∧ ∀ V α, (D.codec V α).Msg = (Fin 3 → Fq2 Q 2)) ∧
    (D.Fits (1 / 2 ^ 119) ∧ (0 : ℝ) ≤ 1 / 2 ^ 119) ∧
    (∀ (st : Strategy (Option (Option (R.CoinTranscript (rSpot params) (Fq2 Q 2)))))
      (queries : ℕ),
      prob st (restore D.game queries [])
        (fun res => ¬ ∀ a, res = some a → ∀ t, a = some t →
          R.DirectCloseAccepts (rSpot params) O t.close.claim) ≤ queries * (1 / 2 ^ 119)) ∧
    (∀ queries : ℕ, queries ≤ 2 ^ 64 → (queries : ℝ) * (1 / 2 ^ 119) ≤ 1 / 2 ^ 55) ∧
    (∀ (Real : Type) (winsOf : Real → ℝ) (queries : ℕ) (εAkita : ℝ),
      OpeningKnowledge D.game winsOf
          (fun res => ¬ ∀ a, res = some a → ∀ t, a = some t →
            R.DirectCloseAccepts (rSpot params) O t.close.claim) queries εAkita →
        ∀ real, winsOf real ≤ queries * (1 / 2 ^ 119) + εAkita) ∧
    D.Lossless ∧
    ∀ (f : S.First) (Good : R.CloseTranscript (rSpot params) (Fq2 Q 2) → Prop),
      (∀ (x : SpotCoins (rSpot params)) (point : Fin 21 → Fq2 Q 2), ∃ m : S.Main, ∀ batch,
        S.Clears (R.placesAt (rSpot params) x.lists) f point m batch ∧
          (∀ (t : Fin 3) (i : ℕ), i < 2 ^ (6 + 20 + s.index) →
            (Lib.cubeSum s.wVars fun z => algebraMap (ZMod Q) (Fq2 Q 2) (m.2 z) * cube t i z) =
              (S.batch (S.view (R.placesAt (rSpot params) x.lists) f point m batch)).columns
                s.wVars (S.table f m)
                (S.weights (S.view (R.placesAt (rSpot params) x.lists) f point m batch))
                ((t : Fin 3), some (3 : Fin 4)) i ^ 3) ∧
          Good (S.transcript f point m batch)) →
      prob (ensuring fun res => ∃ t, res = some t ∧ Good t.close) D.game
        (fun res => ∃ t, res = some t ∧ Good t.close) = 1

theorem rDirectCloseCubed_of (T : V1Tags) : RDirectCloseCubed children hK params seed T := by
  intro circuits B Ms lays words s O cube R S D
  have hval : ∀ kind, Function.Injective (R.steps kind).val := fun _ => ZMod.val_injective Q
  have hlt : ∀ kind x, (R.steps kind).val x < Fintype.card (ZMod Q) := fun _ x => by
    rw [card_v1Field]
    exact ZMod.val_lt x
  have fits := rRegisterReduced_fits children hK params seed circuits B T Ms lays words s O cube
  have lossless : D.Lossless :=
    registerReduced_lossless _ _ _ _ _ _ _ _ _ _ _ _ _ _ _ _ _ _ _ _ _ _ _ _
  refine ⟨⟨rfl, fun _ _ => rfl⟩, ⟨fits, by positivity⟩,
    fun st queries => D.sound_clear (fun _ _ opened => opened) (fun _ _ => rfl) fits hval hlt st
      queries,
    fun queries few => ?_,
    fun Real winsOf queries εAkita akita real =>
      D.real_sound_clear (fun _ _ opened => opened) (fun _ _ => rfl) fits hval hlt winsOf queries
        εAkita akita real,
    lossless, fun f Good honest => D.game_complete_prob lossless f Good fun x point => ?_⟩
  · have cast : (queries : ℝ) ≤ 2 ^ 64 := by exact_mod_cast few
    calc (queries : ℝ) * (1 / 2 ^ 119) ≤ 2 ^ 64 * (1 / 2 ^ 119) :=
          mul_le_mul_of_nonneg_right cast (by positivity)
      _ = 1 / 2 ^ 55 := by norm_num
  · obtain ⟨m, each⟩ := honest x point
    refine ⟨m, fun batch => ⟨?_, ?_, (each batch).2.2⟩⟩
    · exact registerReduced_clears _ _ _ _ _ _ _ _ _ _ _ _ _ _ _ _ _ _ _ _ _ _ _ _ _ _ _ _ _
        (each batch).1 (each batch).2.1
    · intro kind a w c h
      cases h

end Scheme

/-- **The second game on the constructed setup, with 9 children**, for a run with no hash
accumulator: `RDirectCloseCubed` at the deployed words and tags. -/
def V1RDirectCloseCubed : Prop :=
  AtDeployed (RDirectCloseCubed 9 nine_children)

theorem v1RDirectCloseCubed : V1RDirectCloseCubed := fun _ _ =>
  rDirectCloseCubed_of 9 nine_children _ _ _

/-- **The same with 10 children.** -/
def V1RDirectCloseCubedTen : Prop :=
  AtDeployed (RDirectCloseCubed 10 ten_children)

theorem v1RDirectCloseCubedTen : V1RDirectCloseCubedTen := fun _ _ =>
  rDirectCloseCubed_of 10 ten_children _ _ _

end ProtogaLattice.Tests.TwoSlotRDirectCloseCubed

#audit_axioms ProtogaLattice.Tests.TwoSlotRDirectCloseCubed.rSharedCubedLongest
#audit_axioms ProtogaLattice.Tests.TwoSlotRDirectCloseCubed.rRegisterReduced_sizes
#audit_axioms ProtogaLattice.Tests.TwoSlotRDirectCloseCubed.rRegisterReduced_shape
#audit_axioms ProtogaLattice.Tests.TwoSlotRDirectCloseCubed.rRegisterReduced_shape_both
#audit_axioms ProtogaLattice.Tests.TwoSlotRDirectCloseCubed.rRegisterReduced_fits
#audit_axioms ProtogaLattice.Tests.TwoSlotRDirectCloseCubed.rDirectCloseCubed_of
#audit_axioms ProtogaLattice.Tests.TwoSlotRDirectCloseCubed.v1RDirectCloseCubed
#audit_axioms ProtogaLattice.Tests.TwoSlotRDirectCloseCubed.v1RDirectCloseCubedTen
