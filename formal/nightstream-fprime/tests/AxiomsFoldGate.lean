import tests.AxiomAudit
import NightstreamFPrime.Lifecycle.BoundedDepth.CompressionFresh
import NightstreamFPrime.Spec.Compression.Rust.Error
import NightstreamFPrime.Spec.Nebula.SegmentGate
import NightstreamFPrime.Lifecycle.BoundedDepth.RandomOracle.FoldGate

/-! Axiom audits for the fold gate of Rust `Params::for_ccs_shape` (`FoldGate`). -/

#audit_axioms NightstreamFPrime.Lifecycle.BoundedDepth.RandomOracle.FoldGate.production_numerator
#audit_axioms NightstreamFPrime.Lifecycle.BoundedDepth.RandomOracle.FoldGate.error_eq
#audit_axioms NightstreamFPrime.Lifecycle.BoundedDepth.RandomOracle.FoldGate.count_pos
#audit_axioms NightstreamFPrime.Lifecycle.BoundedDepth.RandomOracle.FoldGate.bits_spec
#audit_axioms NightstreamFPrime.Lifecycle.BoundedDepth.RandomOracle.FoldGate.error_le_bits
#audit_axioms NightstreamFPrime.Lifecycle.BoundedDepth.RandomOracle.FoldGate.production_bits
#audit_axioms NightstreamFPrime.Lifecycle.BoundedDepth.RandomOracle.FoldGate.refresh_statisticalError_le
#audit_axioms NightstreamFPrime.Lifecycle.BoundedDepth.RandomOracle.FoldGate.light_statisticalError_le
#audit_axioms NightstreamFPrime.Lifecycle.BoundedDepth.RandomOracle.FoldGate.refresh_statisticalError_le_bits
#audit_axioms NightstreamFPrime.Lifecycle.BoundedDepth.RandomOracle.FoldGate.light_statisticalError_le_bits

namespace WasmExtensionBudget

open NightstreamFPrime.Spec
open NightstreamFPrime.Lifecycle.BoundedDepth.CompressionFresh
open Folding.Schedule (productionLightFoldCap)

-- Euler's criterion for the quartic tower v² = u, u² = 2.
example : (2 : ZMod fieldModulus) ^ ((fieldModulus ^ 2 - 1) / 4) = -1 := by
  have half : (2 : ZMod fieldModulus) ^ ((fieldModulus - 1) / 2) = -1 := by
    change ((2 : ℕ) : ZMod fieldModulus) ^ ((fieldModulus - 1) / 2) = -1
    rw [← FieldPrime.powMod_cast fieldModulus 69 2 ((fieldModulus - 1) / 2) (by decide)]
    change ((FieldPrime.powMod fieldModulus FieldPrime.certificateFuel 2 ((fieldModulus - 1) / 2) : ℕ) :
      ZMod fieldModulus) = -1
    rw [FieldExtension.two_euler_residue]
    decide
  rw [show (fieldModulus ^ 2 - 1) / 4 = (fieldModulus - 1) / 2 * ((fieldModulus + 1) / 2) by decide,
    pow_mul, half]
  exact Odd.neg_one_pow (by exact ⟨4611686018427387889, by decide⟩)

open Folding.Nifs.NonInteractive.PiRlcSampler in
example (scalar : RingStrongSet.Scalar) :
    2 ^ 148 * Nat.card {draw : Draw // sample draw = scalar} < drawCount ∧
    drawCount < 2 ^ 149 * Nat.card {draw : Draw // sample draw = scalar} := by
  rw [sample_fiber_card]
  split <;> decide

-- SPEC.md sections 3 and 7.1. Integer charges at the existing light-circuit dimensions.
def denominator := fieldModulus ^ 4 * productionChallengeSetCardinality * 2 ^ 173

def foldCount (degree : ℕ) (commonGate : Bool) : ℕ :=
  let tests := if commonGate then NightstreamFPrime.Lifecycle.BoundedDepth.RandomOracle.FoldGate.production.numerator
    else Folding.Light.ErrorBudget.testNumerator (Folding.Light.ErrorBudget.shape 28) 8
  let forks := if commonGate then NightstreamFPrime.Lifecycle.BoundedDepth.RandomOracle.FoldGate.sources ^ 2
    else Folding.Light.ErrorBudget.forkCoordinates
  let scalar := productionChallengeSetCardinality
  tests * fieldModulus ^ (4 - degree) * scalar * 2 ^ 173 + forks * fieldModulus ^ 4 * (2 ^ 173 + scalar)

def finalLayout : Compression.Rust.RunCounts :=
  ⟨[(25, productionGlobalParams.accumulatorBound productionLightFoldCap)], 2, 320, 4, 27, 19⟩

def compressionCount (degree : ℕ) : ℕ :=
  let lookup := (finalLayout.tables.map fun (v, bound) => (2 ^ v + 2 * bound + 1) ^ 4).sum
  let fresh := oneShape.cubeVariables + oneShape.jointCoefficientCount + 8
  (lookup + (finalLayout.extensionTerms + fresh) * fieldModulus ^ (4 - degree)) *
    productionChallengeSetCardinality * 2 ^ 173

def statisticalCount (size : Nebula.WasmSize) (degree queries : ℕ) (commonGate : Bool := false) : ℕ :=
  size.geometry.sMax * size.geometry.n * (queries + 1) * foldCount degree commonGate +
    queries * compressionCount degree

private def calls := 2 ^ 128 + 2 ^ 64

example : denominator < (2 ^ 128 + 1) * foldCount 2 false ∧ denominator < 2 ^ 128 * compressionCount 2 := by
  decide

example : let lookupInputs := 2 ^ 25 + 2 * productionGlobalParams.accumulatorBound productionLightFoldCap + 1
    fieldModulus ^ 3 < 2 ^ 128 * lookupInputs ^ 3 := by
  decide

private def foldBits (commonGate : Bool) := if commonGate then 140 else 148

example (commonGate : Bool) : let k := foldBits commonGate
    2 ^ k * foldCount 4 commonGate ≤ denominator ∧ denominator < 2 ^ (k + 1) * foldCount 4 commonGate := by
  cases commonGate <;> decide

example : 2 ^ 155 * compressionCount 4 ≤ denominator ∧ denominator < 2 ^ 156 * compressionCount 4 := by
  decide

private def lightPartsPerMillion : Nebula.WasmSize → ℕ
  | .micro => 19
  | .small | .medium | .large => 16

example (size : Nebula.WasmSize) :
    10 ^ 6 * statisticalCount size 3 calls < lightPartsPerMillion size * denominator ∧
    10 ^ 6 * statisticalCount size 4 calls < lightPartsPerMillion size * denominator ∧
    (lightPartsPerMillion size - 1) * denominator < 10 ^ 6 * statisticalCount size 4 calls := by
  cases size <;> decide

example (size : Nebula.WasmSize) : denominator < statisticalCount size 2 (2 ^ 128) := by
  cases size <;> decide

example (size : Nebula.WasmSize) : 2 ^ 15 * statisticalCount size 3 (2 ^ 128) < denominator := by
  cases size <;> decide

example (size : Nebula.WasmSize) : 2 ^ 15 * statisticalCount size 4 (2 ^ 128) < denominator := by
  cases size <;> decide

example (size : Nebula.WasmSize) : 2 ^ 7 * statisticalCount size 3 (2 ^ 128) true < denominator := by
  cases size <;> decide

example (size : Nebula.WasmSize) : 2 ^ 128 * statisticalCount size 4 (2 ^ 15) < denominator := by
  cases size <;> decide

example (size : Nebula.WasmSize) :
    productionChallengeSetCardinality < 2 ^ 128 * (size.geometry.sMax * size.geometry.n) * (2 ^ 19 + 1) := by
  cases size <;> decide

-- Claims.Fold.light_knowledge_error_numeric and SPEC.md Algorithm 9.
example :
    let attempts := 2 ^ 256
    let lookupInputs := 2 ^ 25 + 2 * productionGlobalParams.accumulatorBound productionLightFoldCap + 1
    productionChallengeSetCardinality < attempts ∧
    fieldModulus ^ 4 < attempts * Folding.Light.ErrorBudget.testNumerator (Folding.Light.ErrorBudget.shape 28) 8 ∧
    fieldModulus ^ 6 < attempts * lookupInputs ^ 6 ∧
    attempts * lookupInputs ^ 7 * 64 < fieldModulus ^ 7 := by decide +kernel

end WasmExtensionBudget
