import ProtogaLattice.Proofs.IVC.Scheme.DirectCloseRegister.AccCubedRegister
import ProtogaLattice.Proofs.IVC.Scheme.TwoSlotRDirectCloseCubedOutput
import tests.V1R.TwoSlotRDirectCloseAccSetup
import tests.V1R.TwoSlotRDirectCloseCubed
import tests.Meta.AxiomAudit

/-!
# Variant R past the first refresh: the register with cube and tower members, degree 4

Decision record: `paper/decisions/DR-051-final-proof-size-reduction.md`, section 8.
`tests/V1R/TwoSlotRDirectCloseAccSetup.lean` has the constructed setup of the game with drawn
positions for a run past its first refresh, with one sum-check of degree 8. Here is the second
register on the same two tables: three cube members, a tower member for each kind, and one
sum-check of degree 4 that carries the bundled claims.

* `accCubedRegisterShape`, `accCubedRegisterShape_elements`: the constructed messages' count,
  `425 + 232 a` elements of `ℤ_q`.
* `rAccReduced`: **the second register at variant R's sizes.**
* `rAccReduced_sizes`, `rAccReduced_shape`: its sizes and its messages.
* `rAccReduced_fits`: its draws fit with error at most `2^−119`.
* `RDirectCloseAccCubed`, `rDirectCloseAccCubed_of`: **the second game past the first refresh
  at variant R's sizes**: knowledge with ideal openings and with Akita's, lossless encodings,
  and acceptance of a table that clears the register and holds the cubes.
* `V1RDirectCloseAccCubed`, `v1RDirectCloseAccCubed`: the statement at the deployed parameters.
-/

namespace ProtogaLattice.Tests.TwoSlotRDirectCloseAccCubed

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
  ProtogaLattice.Tests.TwoSlotRDirectCloseCubed

attribute [local instance] fact_nonSquare_v1 fact_towerNonSquare_v1 fact_five_lt_v1
attribute [local instance high] neZero_64
local notation "Q" => Params.v1Modulus

/-- **The messages of the second register outside its two tables**, for `a` hosted kinds: 33
rounds of 4 elements, and the named values of the setup's eight lanes, the three cube lanes'
one and each hosted kind's tower member's four. -/
def accCubedRegisterShape (a : ℕ) : CompactShape :=
  ⟨4, 2, a, 208, 33, 4, 14 + 8 * a + 3 + 4 * a, 29⟩

/-- **The count**: `425 + 232 a` elements of `ℤ_q`, which is `258 − 8 a` fewer than the
setup's `683 + 224 a` and `4 + 4 a` more than `compactCubedPastRefresh a`: 657 with one
accumulator and 889 with both, 5,256 B and 7,112 B at 8 B an element. -/
theorem accCubedRegisterShape_elements (a : ℕ) :
    (accCubedRegisterShape a).elements = 425 + 232 * a ∧
      (accCubedRegisterShape a).elements + 258 = (accRegisterShape a).elements + 8 * a ∧
      (accCubedRegisterShape a).elements = (compactCubedPastRefresh a).elements + 4 + 4 * a ∧
      (accCubedRegisterShape 1).elements = 657 ∧ (accCubedRegisterShape 2).elements = 889 ∧
      (accCubedRegisterShape 1).elements * 8 = 5256 ∧
      (accCubedRegisterShape 2).elements * 8 = 7112 := by
  refine ⟨?_, ?_, ?_, by decide, by decide, by decide, by decide⟩ <;>
    simp only [CompactShape.elements, accCubedRegisterShape, accRegisterShape,
      compactCubedPastRefresh] <;> ring

section Scheme

variable (children : ℕ) (hK : children + 1 < 2 ^ 32) (params : List ℕ) (seed : List UInt8)
  (circuits : Slots (LaneStepCircuit Q 64 6 20 21 4)) (B : Block Q 4) (T : V1Tags)
  (Ms : CircuitKind → SideGadget) (lays : Slots (LaneLayoutC 21 (2 ^ 20) 64))
  (words : Slots (List ℕ)) (tags : List ℕ)

local notation "𝐑" => rScheme children hK params seed circuits B T Ms lays words

/-- **The second register at variant R's sizes**, for a run past its first refresh: the
register of `rAccSetup` with three cube members and two tower members, at a shape, for any
weights `cube` of the cube lanes and `ycube` of the towers' cubes. -/
noncomputable def rAccReduced (s : AccShape) (cube : Fin 3 → ℕ → ℕ → Fq2 Q 2)
    (ycube : CircuitKind → Fin 2 → ℕ → ℕ → Fq2 Q 2) :
    (rAccSetup children hK params seed circuits B T Ms lays words tags s).Reduced :=
  accReduced (rFolds children hK params seed circuits B) Ms lays words (rVerifierStep T)
    (rSystems children hK params seed circuits B T Ms lays words) Nat.one_pos
    (Ds := rSpot tags) (hq := rSpot_queries tags)
    (rAccSizes children hK params seed circuits B T Ms lays words s)
    rfl (rCompiled_towerCoords _ _) (by norm_num) (rAcc_leaves_lt T) (rCompiled_accLeaves _ _)
    (fun _ => rfl)
    (fun kind => (rSharedLongest children hK params seed T circuits B Ms lays words kind).le)
    (algebraMap (ZMod Q) RField 2)
    (rCompactField children hK params seed T circuits B Ms lays words).1
    (rCompactField children hK params seed T circuits B Ms lays words).2.2
    (fun kind => (rSharedCubedLongest children hK params seed T circuits B Ms lays words kind).le)
    cube ycube

/-- **The second register's sizes**: degree 4, thirteen lanes of four named values, and at
every view a batch of nine members with 33 rounds and rows of degree at most 4. -/
theorem rAccReduced_sizes (s : AccShape) (cube : Fin 3 → ℕ → ℕ → Fq2 Q 2)
    (ycube : CircuitKind → Fin 2 → ℕ → ℕ → Fq2 Q 2) :
    let D := rAccReduced children hK params seed circuits B T Ms lays words tags s cube ycube
    D.degree = 4 ∧ D.lanes = 13 ∧ D.values = 4 ∧
      ∀ V, (D.batch V).n = 33 ∧ (D.batch V).members = 9 ∧ (D.batch V).d = 4 :=
  ⟨rfl, rfl, rfl, fun _ => ⟨rfl, rfl, rfl⟩⟩

/-- **The second register's messages are those that `accCubedRegisterShape` counts**: a round
of the one sum-check sends 4 elements for 33 rounds, and the named message is the setup's with
the three cube lanes' one value and each hosted kind's tower member's four. The first and main
messages are the setup's. So the game's messages outside the two tables are `425 + 232 a`
elements of `ℤ_q`. -/
theorem rAccReduced_shape (s : AccShape) (cube : Fin 3 → ℕ → ℕ → Fq2 Q 2)
    (ycube : CircuitKind → Fin 2 → ℕ → ℕ → Fq2 Q 2) :
    let S := rAccSetup children hK params seed circuits B T Ms lays words tags s
    let D := rAccReduced children hK params seed circuits B T Ms lays words tags s cube ycube
    let shape := accCubedRegisterShape s.hosted
    (∀ V α, (D.codec V α).Msg = (Fin shape.roundElements → Fq2 Q 2)) ∧
      (∀ V, (D.batch V).n = shape.sumRounds) ∧
      D.Named = (S.Named × ((Fin 3 → Fq2 Q 2) × (Fin s.hosted → Fin 4 → Fq2 Q 2))) ∧
      S.Named = ((Fin 3 → Fin 4 → Fq2 Q 2) × (Fin 2 → Fq2 Q 2) ×
        (Fin s.hosted → Fin 2 → Fin 4 → Fq2 Q 2)) ∧
      shape.named = (3 * 4 + 2 + s.hosted * (2 * 4)) + (3 + s.hosted * 4) ∧
      S.wVars = shape.mainRounds ∧ shape.accumulators = s.hosted ∧
      shape.elements = 425 + 232 * s.hosted :=
  ⟨fun _ _ => rfl, fun _ => rfl, rfl, rfl, by
    change 14 + 8 * s.hosted + 3 + 4 * s.hosted = _
    ring, rfl, rfl, (accCubedRegisterShape_elements s.hosted).1⟩

/-- **The second register's draws fit** with error at most `2^−119`. -/
theorem rAccReduced_fits (s : AccShape) (cube : Fin 3 → ℕ → ℕ → Fq2 Q 2)
    (ycube : CircuitKind → Fin 2 → ℕ → ℕ → Fq2 Q 2) :
    (rAccReduced children hK params seed circuits B T Ms lays words params s cube ycube).Fits
      (1 / 2 ^ 119) :=
  DirectCloseCoin.Reduced.Fits.of_sizes _ three_hundred_le
    (rScheme_spotDraw_le children hK params seed circuits B T Ms lays words params)
    (by norm_num) (by change 134 + 134 + 2 ≤ 300; norm_num) (by change 2 + 2 ≤ 300; norm_num)
    (fun _ => by change 6 + 20 + 7 + 4 + 9 ≤ 300; norm_num)
    (by change 13 + 4 + 2 ≤ 300; norm_num)

/-- **The second game on the constructed setup, past the first refresh**, at `children`
children. At a parameter list, a seed and five tags, take any circuits, block, side gadgets,
lane layouts and lane words, a shape of the register, and any weights `cube` of the three cube
lanes and `ycube` of the towers' cubes. The setup is `rAccSetup` and the second register is
`rAccReduced`: nothing here is conditional on a setup.

* **Degree 4**: the one sum-check has degree 4 and a round's message is 4 elements of `E`.
* **The draws fit** with error `2^−119`, which is not negative.
* **Knowledge, with ideal openings.** Every strategy of the prover in the state-restoration
  experiment with `queries` restorations makes the verifier accept two tables that lack the
  relaxed predicate on Poseidon2 at the drawn elements, or the spot check against the declared
  word, with probability at most `queries / 2^119`. The event is that of
  `RDirectCloseAccSetup`.
* **The number.** With at most `2^64` restorations the bound is at most `2^−55`.
* **With Akita's openings.** Under DR-028's `OpeningKnowledge` for the second game and that
  event, with the error `εAkita`, each prover wins with probability at most
  `queries / 2^119 + εAkita`.
* **The encodings lose nothing** (`Reduced.Lossless`).
* **The run accepts a table that clears the first register and holds the cubes.** A prover
  with a first message whose accumulators' bundled claims hold and, at each draw, a main
  message whose table clears the setup's batch at every batching challenge, holds against
  `cube t` the cube of value `3` of member `t` at every row, and holds each tower member's cube
  at every row (`TowerHeld`), is accepted with probability 1, and the accepted two tables have
  any property `Good` that those messages' two tables have.

Knowledge holds for every `cube` and `ycube`. That some weights and some table hold the cubes
of an honest run inside the main table is not shown here. `εAkita` has no number. The count is
for interactive coins. -/
def RDirectCloseAccCubed (children : ℕ) (hK : children + 1 < 2 ^ 32) (params : List ℕ)
    (seed : List UInt8) (T : V1Tags) : Prop :=
  ∀ (circuits : Slots (LaneStepCircuit Q 64 6 20 21 4)) (B : Block Q 4)
    (Ms : CircuitKind → SideGadget) (lays : Slots (LaneLayoutC 21 (2 ^ 20) 64))
    (words : Slots (List ℕ)) (s : AccShape) (cube : Fin 3 → ℕ → ℕ → Fq2 Q 2)
    (ycube : CircuitKind → Fin 2 → ℕ → ℕ → Fq2 Q 2),
    let R := rScheme children hK params seed circuits B T Ms lays words
    let S := rAccSetup children hK params seed circuits B T Ms lays words params s
    let D := rAccReduced children hK params seed circuits B T Ms lays words params s cube ycube
    (D.degree = 4 ∧ ∀ V α, (D.codec V α).Msg = (Fin 4 → Fq2 Q 2)) ∧
    (D.Fits (1 / 2 ^ 119) ∧ (0 : ℝ) ≤ 1 / 2 ^ 119) ∧
    (∀ (st : Strategy (Option (Option (R.CoinTranscript (rSpot params) (Fq2 Q 2)))))
      (queries : ℕ),
      prob st (restore D.game queries [])
        (fun res => ¬ ∀ a, res = some a → ∀ t, a = some t →
          R.DirectCloseRelaxed (rSpot params) (Duplex.poseidonZ Q) t.coins.lists t.close.claim ∧
            SpotChecked t) ≤ queries * (1 / 2 ^ 119)) ∧
    (∀ queries : ℕ, queries ≤ 2 ^ 64 → (queries : ℝ) * (1 / 2 ^ 119) ≤ 1 / 2 ^ 55) ∧
    (∀ (Real : Type) (winsOf : Real → ℝ) (queries : ℕ) (εAkita : ℝ),
      OpeningKnowledge D.game winsOf
          (fun res => ¬ ∀ a, res = some a → ∀ t, a = some t →
            R.DirectCloseRelaxed (rSpot params) (Duplex.poseidonZ Q) t.coins.lists
                t.close.claim ∧
              SpotChecked t) queries εAkita →
        ∀ real, winsOf real ≤ queries * (1 / 2 ^ 119) + εAkita) ∧
    D.Lossless ∧
    ∀ (f : S.First) (Good : R.CloseTranscript (rSpot params) (Fq2 Q 2) → Prop),
      (∀ kind a w c, (S.opening f).first kind = some (a, w, c) →
        (R.steps kind).step.system.bundle a.claim.τ a.claim.x w = a.claim.η) →
      (∀ (x : SpotCoins (rSpot params)) (point : Fin 21 → Fq2 Q 2), ∃ m : S.Main, ∀ batch,
        S.Clears (R.placesAt (rSpot params) x.lists) f point m batch ∧
          (∀ (t : Fin 3) (i : ℕ), i < 2 ^ (6 + 20 + 7) →
            (Lib.cubeSum 29 fun z => S.table f m z * cube t i z) =
              (S.batch (S.view (R.placesAt (rSpot params) x.lists) f point m batch)).columns
                29 (S.table f m)
                (S.weights (S.view (R.placesAt (rSpot params) x.lists) f point m batch))
                ((Fin.castLE (by norm_num) t : Fin 4), some (3 : Fin 4)) i ^ 3) ∧
          (∀ (k : Fin 2) (i : ℕ), i < 2 ^ (6 + 20 + 7) →
            TowerHeld (rFolds children hK params seed circuits B) Ms lays words (rVerifierStep T)
              (rSystems children hK params seed circuits B T Ms lays words) Nat.one_pos
              s.hosted 29 (131 * 2 ^ 21)
              (S.view (R.placesAt (rSpot params) x.lists) f point m batch) ycube (S.table f m)
              (kindAt k.val) i) ∧
          Good (S.transcript f point m batch)) →
      prob (ensuring fun res => ∃ t, res = some t ∧ Good t.close) D.game
        (fun res => ∃ t, res = some t ∧ Good t.close) = 1

theorem rDirectCloseAccCubed_of (T : V1Tags) :
    RDirectCloseAccCubed children hK params seed T := by
  intro circuits B Ms lays words s cube ycube R S D
  have hval : ∀ kind, Function.Injective (R.steps kind).val := fun _ => ZMod.val_injective Q
  have hlt : ∀ kind x, (R.steps kind).val x < Fintype.card (ZMod Q) := fun _ x => by
    rw [card_v1Field]
    exact ZMod.val_lt x
  have fits := rAccReduced_fits children hK params seed circuits B T Ms lays words s cube ycube
  have lossless : D.Lossless :=
    accReduced_lossless _ _ _ _ _ _ _ _ _ _ _ _ _ _ _ _ _ _ _ _ _
  refine ⟨⟨rfl, fun _ _ => rfl⟩, ⟨fits, by positivity⟩,
    fun st queries => D.sound (fun _ _ opened => opened) fits hval hlt st queries,
    fun queries few => ?_,
    fun Real winsOf queries εAkita akita real =>
      OpeningKnowledge.transfer akita
        (fun st => D.sound (fun _ _ opened => opened) fits hval hlt st queries) real,
    lossless, fun f Good bundled honest => D.game_complete_prob lossless f Good fun x point => ?_⟩
  · have cast : (queries : ℝ) ≤ 2 ^ 64 := by exact_mod_cast few
    calc (queries : ℝ) * (1 / 2 ^ 119) ≤ 2 ^ 64 * (1 / 2 ^ 119) :=
          mul_le_mul_of_nonneg_right cast (by positivity)
      _ = 1 / 2 ^ 55 := by norm_num
  · obtain ⟨m, each⟩ := honest x point
    refine ⟨m, fun batch => ⟨?_, fun kind a w c present => bundled kind a w c present,
      (each batch).2.2.2⟩⟩
    exact accReduced_clears _ _ _ _ _ _ _ _ _ _ _ _ _ _ _ _ _ _ _ _ _ _ _ _ _ _
      (each batch).1 (each batch).2.1 (each batch).2.2.1

end Scheme

/-- **The second game on the constructed setup past the first refresh, with 9 children**:
`RDirectCloseAccCubed` at the deployed words and tags. -/
def V1RDirectCloseAccCubed : Prop :=
  AtDeployed (RDirectCloseAccCubed 9 nine_children)

theorem v1RDirectCloseAccCubed : V1RDirectCloseAccCubed := fun _ _ =>
  rDirectCloseAccCubed_of 9 nine_children _ _ _

/-- **The same with 10 children.** -/
def V1RDirectCloseAccCubedTen : Prop :=
  AtDeployed (RDirectCloseAccCubed 10 ten_children)

theorem v1RDirectCloseAccCubedTen : V1RDirectCloseAccCubedTen := fun _ _ =>
  rDirectCloseAccCubed_of 10 ten_children _ _ _

end ProtogaLattice.Tests.TwoSlotRDirectCloseAccCubed

#audit_axioms ProtogaLattice.Tests.TwoSlotRDirectCloseAccCubed.accCubedRegisterShape_elements
#audit_axioms ProtogaLattice.Tests.TwoSlotRDirectCloseAccCubed.rAccReduced_sizes
#audit_axioms ProtogaLattice.Tests.TwoSlotRDirectCloseAccCubed.rAccReduced_shape
#audit_axioms ProtogaLattice.Tests.TwoSlotRDirectCloseAccCubed.rAccReduced_fits
#audit_axioms ProtogaLattice.Tests.TwoSlotRDirectCloseAccCubed.rDirectCloseAccCubed_of
#audit_axioms ProtogaLattice.Tests.TwoSlotRDirectCloseAccCubed.v1RDirectCloseAccCubed
#audit_axioms ProtogaLattice.Tests.TwoSlotRDirectCloseAccCubed.v1RDirectCloseAccCubedTen
