import ProtogaLattice.Proofs.Circuits.Gadgets.Tower4
import ProtogaLattice.Implementation.Export.Circuits.CircuitVectors
import tests.V1.TwoSlotCertificate
import tests.Meta.AxiomAudit

/-!
# The concrete challenge field of v1: `F_q[v]/(v^4 − 2)`

Roadmap of variant R, unit U2. The theorems of variant L at v1 hold for every challenge field
with coordinates of length 4 over `q = 2^64 − 59`, and `tests.V1.TwoSlotCertificateNonVacuity`
instantiates them at Mathlib's Galois field, which does not compute. A circuit that runs the
accumulation verifier needs a field whose operations are formulas on four elements of `F_q`.
`Exec.Fq4 Q 2` (`Foundations.Field.Fq4.Field`) is one, and this module instantiates the
accumulation step of v1 at it.

* `V1TowerField`, `v1TowerField_card`, `v1TowerCoords`, `v1TowerCoords_one`: the field, its
  `q^4` elements, its coordinates on the basis `1, u, v, u v`, and `1` at `(1, 0, 0, 0)`.
* `v1Tower_basePart`: the extractor's projection to `F_q` (`basePart`) is the first coordinate.
* `v1Tower_step_restore_sound`, `v1Tower_compiled_soundWithin`, `v1TowerCompilers`: the
  interactive step, the compiled step and the two step circuits' compiled steps of v1 at this
  field, with no hypothesis on the field left.
* The `#guard` lines run the field: `v^4 = 2`, `u = v^2`, and `x · x⁻¹ = 1` at an element with
  four nonzero coordinates.
* `kMulRun`: the product gadget run on `(3 + 5u) + (7 + 11u) v` and `(13 + 17u) + (19 + 23u) v`.
  Every row holds on the prover's assignment, the seven columns are those of a Python product of
  cubics reduced by `v^4 = 2`, not Lean's, and adding `1` to any one of the seven columns breaks
  a row.
* The `example`s instantiate the gadgets of `Implementation.Circuits.Gadgets.Tower4` at v1's
  prime with their sizes.
-/

namespace ProtogaLattice.Tests.Tower4

open ProtogaLattice.Protocols ProtogaLattice.Protocols.IVC ProtogaLattice.Protocols.TwoSlot
  ProtogaLattice.Protocols.HashAccumulation ProtogaLattice.Exec ProtogaLattice.Exec.IVC
  ProtogaLattice.Exec.IVC.LaneTwoSlotIVC ProtogaLattice.Exec.Circuit
  ProtogaLattice.Exec.Circuit.TwoSlotStep ProtogaLattice.Compression
  ProtogaLattice.Compression.Game ProtogaLattice.Tests.TwoSlotIVC
  ProtogaLattice.Tests.TwoSlotClosed ProtogaLattice.Tests.AccumulationSound
  ProtogaLattice.Tests.AccumulationCompiledV1 ProtogaLattice.Tests.AccumulationCompiledSound
  ProtogaLattice.Tests.TwoSlotCertificateV1

attribute [local instance] fact_nonSquare_v1 fact_towerNonSquare_v1 fact_five_lt_v1

local notation "Q" => Params.v1Modulus

/-- The challenge field of v1 as a tower: `F_q[u]/(u^2 − 2)`, then `v^2 = u`. -/
abbrev V1TowerField : Type := Fq4 Q 2

theorem v1TowerField_card : Fintype.card V1TowerField = Q ^ 4 :=
  Fq4.card Q 2

/-- The coordinates of `V1TowerField` on the basis `1, u, v, u v`. -/
def v1TowerCoords : V1TowerField ≃ₗ[ZMod Q] (Fin 4 → ZMod Q) :=
  Fq4.coordEquiv

theorem v1TowerCoords_one : v1TowerCoords 1 = Pi.single 0 1 :=
  Fq4.coordEquiv_one

/-- The extractor's projection to `F_q` is the first coordinate. -/
theorem v1Tower_basePart (x : V1TowerField) : basePart v1TowerCoords x = v1TowerCoords x 0 := by
  have h : unitCoord v1TowerCoords = some 0 := by
    simp [unitCoord, v1TowerCoords_one, List.finRange_succ]
  simp [basePart, h, v1TowerCoords_one]

variable {κ : ℕ} (S : EquationSystem (ZMod Q) 25 κ (2 ^ 19)) (T : V1Tags)

/-- `v1_step_restore_sound` at `V1TowerField`: the hypothesis on the field's size is
`v1TowerField_card`. -/
theorem v1Tower_step_restore_sound (hS : S.degree ≤ 7)
    (st : Strategy (Option (Option (Outcome (ZMod Q) V1TowerField 25 κ 23 7 65 1 132 8))))
    (n : ℕ) :
    prob st (restore (stepGame (v1StepParams V1TowerField S)) n [])
        (fun r => ¬ ∀ res, r = some res → ∀ o, res = some o →
          Extracts (v1StepParams V1TowerField S) v1StepCode v1TowerCoords
            (v1StepCorrector V1TowerField) o) ≤
      n * (1 / 2 ^ 120) :=
  v1_step_restore_sound V1TowerField S v1TowerCoords v1TowerField_card hS st n

/-- `v1_compiled_soundWithin` at `V1TowerField` with the coordinates `v1TowerCoords`. -/
theorem v1Tower_compiled_soundWithin (hS : S.degree ≤ 7) :
    (v1Compiled V1TowerField S v1TowerCoords T).SoundWithin v1StepCode
      (v1StepCorrector V1TowerField) 12 fun N =>
      (((v1Compiled V1TowerField S v1TowerCoords T).soundError 12
        ((2 : ℚ) ^ 23 / Fintype.card V1TowerField)
        (N + (v1Compiled V1TowerField S v1TowerCoords T).verifyCalls 12) : ℚ) : ℝ) :=
  v1_compiled_soundWithin V1TowerField S v1TowerCoords T hS

/-- The compiled steps of v1's two step circuits at `V1TowerField`. -/
noncomputable def v1TowerCompilers (h8 : 4 + 4 < 2 ^ 19) (children : ℕ)
    (hK : children + 1 < 2 ^ 32) (seed : List UInt8)
    (circuits : Slots (LaneStepCircuit Q 64 6 19 19 4)) (B : Block Q 4)
    (lays : Slots (LaneLayoutC 19 (2 ^ 19) 64)) (words : Slots (List ℕ))
    (T : CircuitKind → V1Tags) :
    (v1Steps h8 children hK seed circuits B lays words).StepCompilers V1TowerField 4 23 7 1 123
      132 8 :=
  v1Compilers V1TowerField h8 children hK seed circuits B lays words v1TowerCoords T

/-- `v`, the root of `X^2 − u`. -/
def v1TowerRoot : V1TowerField := ⟨0, 1⟩

/-- An element with four nonzero coordinates. -/
def v1TowerSample : V1TowerField := ⟨⟨3, 5⟩, ⟨7, 11⟩⟩

#guard v1TowerRoot * v1TowerRoot == Fq4.ofE Fq2.root
#guard v1TowerRoot ^ 4 == 2
#guard v1TowerSample * v1TowerSample⁻¹ == 1
#guard v1TowerSample⁻¹ * v1TowerSample == 1
#guard (List.range 7).map (fun j => (kMulWitness v1TowerRoot v1TowerSample j).val) ==
  [22, 7, 3, 5, 11, 0, 0]

/-- The product gadget on two elements with eight nonzero coordinates: whether every row holds on
the prover's assignment, its seven columns, and for each column whether every row still holds
after `1` is added to it. -/
def kMulRun : Bool × List ℕ × List Bool :=
  let (fs, z) := Export.Circuit.load
    (([3, 5, 7, 11, 13, 17, 19, 23].map (Fin.ofNat Q)).mapM Export.Circuit.ld)
  let f := fun i => fs.getD i 0
  let c := kMulFC (q := Q) 2 ⟨⟨f 0, f 1⟩, ⟨f 2, f 3⟩⟩ ⟨⟨f 4, f 5⟩, ⟨f 6, f 7⟩⟩
  let ops := c.main.ops z.size
  let w := Export.Circuit.fillArr ops z
  ((rows ops).all (Export.Circuit.rowHolds w),
    (List.range 7).map (fun j => (w.getD (z.size + j) 0).val),
    (List.range 7).map fun j =>
      (rows ops).all (Export.Circuit.rowHolds (w.set! (z.size + j) (w.getD (z.size + j) 0 + 1))))

#guard kMulRun == (true, [949, 755, 752, 426, 455, 302, 253], List.replicate 7 false)

example (x y : KLin Q) : (kMulFC 2 x y).Sized 7 7 := kMulFC_sized 2 x y

example (e : Lin Q) (x : KLin Q) : (kScaleFC e x).Sized 4 4 := kScaleFC_sized e x

example (e : ELin Q) (x : KLin Q) : (kEScaleFC 2 e x).Sized 6 6 := kEScaleFC_sized 2 e x

example (x y : KLin Q) : (kEqFC x y).Sized 0 4 := kEqFC_sized x y

example (x : KLin Q) (as : List (KLin Q)) :
    (kHornerFC 2 x as).Sized (7 * (as.length - 1)) (7 * (as.length - 1)) :=
  kHornerFC_sized 2 x as

end ProtogaLattice.Tests.Tower4

#audit_axioms ProtogaLattice.Exec.towerNonSquare_of_neg
#audit_axioms ProtogaLattice.Exec.towerNonSquare_v1
#audit_axioms ProtogaLattice.Exec.fact_towerNonSquare_v1
#audit_axioms ProtogaLattice.Exec.Fq4.ext'
#audit_axioms ProtogaLattice.Exec.Fq4.re_toQA
#audit_axioms ProtogaLattice.Exec.Fq4.im_toQA
#audit_axioms ProtogaLattice.Exec.Fq4.toQA_injective
#audit_axioms ProtogaLattice.Exec.Fq2.mulRoot_eq
#audit_axioms ProtogaLattice.Exec.Fq4.toQA_zero
#audit_axioms ProtogaLattice.Exec.Fq4.toQA_one
#audit_axioms ProtogaLattice.Exec.Fq4.toQA_add
#audit_axioms ProtogaLattice.Exec.Fq4.toQA_neg
#audit_axioms ProtogaLattice.Exec.Fq4.toQA_sub
#audit_axioms ProtogaLattice.Exec.Fq4.toQA_mul
#audit_axioms ProtogaLattice.Exec.Fq4.toQA_nsmul
#audit_axioms ProtogaLattice.Exec.Fq4.toQA_zsmul
#audit_axioms ProtogaLattice.Exec.Fq4.toQA_npow
#audit_axioms ProtogaLattice.Exec.Fq4.toQA_natCast
#audit_axioms ProtogaLattice.Exec.Fq4.toQA_intCast
#audit_axioms ProtogaLattice.Exec.Fq4.add_def
#audit_axioms ProtogaLattice.Exec.Fq4.mul_def
#audit_axioms ProtogaLattice.Exec.Fq4.norm_def
#audit_axioms ProtogaLattice.Exec.Fq4.inv_def
#audit_axioms ProtogaLattice.Exec.Fq4.mul_coord
#audit_axioms ProtogaLattice.Exec.Fq4.toQA_ofQA
#audit_axioms ProtogaLattice.Exec.Fq4.ofQA_toQA
#audit_axioms ProtogaLattice.Exec.Fq4.equivQA_apply
#audit_axioms ProtogaLattice.Exec.Fq4.toQA_ofE
#audit_axioms ProtogaLattice.Exec.Fq4.algebraMap_eq
#audit_axioms ProtogaLattice.Exec.Fq4.algebraMap_toZ
#audit_axioms ProtogaLattice.Exec.Fq4.ofE_mul
#audit_axioms ProtogaLattice.Exec.Fq4.scale_eq_scaleE
#audit_axioms ProtogaLattice.Exec.Fq4.ofBase_mul
#audit_axioms ProtogaLattice.Exec.Fq4.smul_def'
#audit_axioms ProtogaLattice.Exec.Fq4.coordEquiv_apply
#audit_axioms ProtogaLattice.Exec.Fq4.coordEquiv_one
#audit_axioms ProtogaLattice.Exec.Fq4.card
#audit_axioms ProtogaLattice.Exec.Fq4.toQA_norm
#audit_axioms ProtogaLattice.Exec.Fq4.toQA_inv
#audit_axioms ProtogaLattice.Exec.Fq4.mul_inv_cancel'
#audit_axioms ProtogaLattice.Exec.Fq4.inv_zero'
#audit_axioms ProtogaLattice.Exec.Circuit.KLin.eval_add
#audit_axioms ProtogaLattice.Exec.Circuit.KLin.eval_sub
#audit_axioms ProtogaLattice.Exec.Circuit.KLin.eval_zero
#audit_axioms ProtogaLattice.Exec.Circuit.KLin.eval_one
#audit_axioms ProtogaLattice.Exec.Circuit.KLin.eval_ofE
#audit_axioms ProtogaLattice.Exec.Circuit.KLin.eval_ofBase
#audit_axioms ProtogaLattice.Exec.Circuit.KLin.eval_smul
#audit_axioms ProtogaLattice.Exec.Circuit.KLin.DependsBelow.mono
#audit_axioms ProtogaLattice.Exec.Circuit.KLin.DependsBelow.add
#audit_axioms ProtogaLattice.Exec.Circuit.KLin.DependsBelow.sub
#audit_axioms ProtogaLattice.Exec.Circuit.KLin.DependsBelow.smul
#audit_axioms ProtogaLattice.Exec.Circuit.KLin.dependsBelow_zero
#audit_axioms ProtogaLattice.Exec.Circuit.KLin.dependsBelow_one
#audit_axioms ProtogaLattice.Exec.Circuit.KLin.dependsBelow_ofE
#audit_axioms ProtogaLattice.Exec.Circuit.KLin.dependsBelow_ofBase
#audit_axioms ProtogaLattice.Exec.Circuit.cubic_solve
#audit_axioms ProtogaLattice.Exec.Circuit.natCast_120_ne_zero
#audit_axioms ProtogaLattice.Exec.Circuit.toZ_eval_cubicAt
#audit_axioms ProtogaLattice.Exec.Circuit.cubicAt_depends
#audit_axioms ProtogaLattice.Exec.Circuit.kMulExprs_eval
#audit_axioms ProtogaLattice.Exec.Circuit.rows_kMul
#audit_axioms ProtogaLattice.Exec.Circuit.width_kMul
#audit_axioms ProtogaLattice.Exec.Circuit.fill_kMul
#audit_axioms ProtogaLattice.Exec.Circuit.kMulRows_hold_iff
#audit_axioms ProtogaLattice.Exec.Circuit.toZ_eval_kMulAt
#audit_axioms ProtogaLattice.Exec.Circuit.kMul_sound
#audit_axioms ProtogaLattice.Exec.Circuit.kMulRows_of_witness
#audit_axioms ProtogaLattice.Exec.Circuit.kMul_output_depends
#audit_axioms ProtogaLattice.Exec.Circuit.kMulRows_depends
#audit_axioms ProtogaLattice.Exec.Circuit.kMulFC_next
#audit_axioms ProtogaLattice.Exec.Circuit.kMulFC_rows_length
#audit_axioms ProtogaLattice.Exec.Circuit.kMulFC_sound
#audit_axioms ProtogaLattice.Exec.Circuit.kMulFC_assumptions
#audit_axioms ProtogaLattice.Exec.Circuit.kMulFC_noPre
#audit_axioms ProtogaLattice.Exec.Circuit.kScaleFC_sound
#audit_axioms ProtogaLattice.Exec.Circuit.kScaleFC_assumptions
#audit_axioms ProtogaLattice.Exec.Circuit.kScaleFC_noPre
#audit_axioms ProtogaLattice.Exec.Circuit.kEScaleFC_sound
#audit_axioms ProtogaLattice.Exec.Circuit.kEScaleFC_assumptions
#audit_axioms ProtogaLattice.Exec.Circuit.kEScaleFC_noPre
#audit_axioms ProtogaLattice.Exec.Circuit.kEqFC_sound
#audit_axioms ProtogaLattice.Exec.Circuit.kEqFC_assumptions
#audit_axioms ProtogaLattice.Exec.Circuit.kEqFC_pre
#audit_axioms ProtogaLattice.Exec.Circuit.kHornerFC_sound
#audit_axioms ProtogaLattice.Exec.Circuit.kHornerFC_assumptions
#audit_axioms ProtogaLattice.Exec.Circuit.kHornerFC_noPre
#audit_axioms ProtogaLattice.Exec.Circuit.fact_five_lt_v1
#audit_axioms ProtogaLattice.Exec.Circuit.kMulFC_sized
#audit_axioms ProtogaLattice.Exec.Circuit.kMulFC_complete
#audit_axioms ProtogaLattice.Exec.Circuit.kHornerFC_sized
#audit_axioms ProtogaLattice.Exec.Circuit.kScaleFC_sized
#audit_axioms ProtogaLattice.Exec.Circuit.kScaleFC_mul
#audit_axioms ProtogaLattice.Exec.Circuit.kEqFC_sized
#audit_axioms ProtogaLattice.Exec.Circuit.kEScaleFC_sized
#audit_axioms ProtogaLattice.Exec.Circuit.kEScaleFC_mul
#audit_axioms ProtogaLattice.Tests.Tower4.v1TowerField_card
#audit_axioms ProtogaLattice.Tests.Tower4.v1TowerCoords_one
#audit_axioms ProtogaLattice.Tests.Tower4.v1Tower_basePart
#audit_axioms ProtogaLattice.Tests.Tower4.v1Tower_step_restore_sound
#audit_axioms ProtogaLattice.Tests.Tower4.v1Tower_compiled_soundWithin
