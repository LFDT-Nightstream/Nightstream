import ProtogaLattice.Implementation.Nebula.Circuit.StepRefinement

/-!
# One memory step's rows give one invocation of the model

Decision records: `paper/decisions/DR-029-starstream-prover.md`, unit S3, and
`paper/decisions/DR-033-superneo-configuration.md`, item 2. Ported from SuperNeo at
`4630ccf`, `formal/nightstream-fprime/NightstreamFPrime/Lifecycle/Nebula/StepInvoke.lean`
(Apache-2.0; see `NOTICE`). Only the names and the imports differ, except as follows. The ring is
`Fin 3 → F` for DR-033's three copies: the step-end carry holds each copy's challenge and products,
`advance`'s products split by copy (`opsFactors_apply`, `scanFactor_apply`) into each copy's running
products, and the close equation over `Fin 3 → F` is each copy's. The 42-word carry's offsets
replace SuperNeo's.

Owns the refinement of one invocation: the step rows give the model's `step` (SuperNeo's SPEC.md
section 7.5) on the step-start carry, the close rows give `close` exactly when the step sets
`idx = N`, and so `invoke` maps the decoded input carry to the decoded output carry, which is
reachable again. It does not own the machine rows or the circuit. -/

namespace ProtogaLattice.Exec.Memory

open ProtogaLattice.Protocols.Memory
open Fin.CommRing

/-- A chain row over field bits is the model's chain hash over their packing. -/
theorem chainLink_eq (lane : Lane) (index : F) (previous : Digest) {bits : List F}
    (allBits : ∀ x ∈ bits, IsBit x) :
    chainLink lane index previous (packWords bits) =
      hash (.chain lane index.val previous (pack (bits.map toBool))) := by
  rw [packWords_eq allBits, chainLink, digestOfBlocks, hash, blocks, natWord_of_val]

namespace StepWitness

variable {p : Geometry} {a : AppShape} (w : StepWitness p a)

/-- The carry after the step's `advance`, read from the output words, with
the input carry's segment and memory root. -/
def stepEnd : MemoryCarry where
  segIdx := w.inCarry.segIdx
  idx := (w.cOut 1).val
  ts := (w.cOut 2).val
  eta := w.eta
  products := ⟨fun c => w.cOut (6 + c.val), fun c => w.cOut (9 + c.val),
    fun c => w.cOut (12 + c.val), fun c => w.cOut (15 + c.val)⟩
  proposed := (carryDigest w.carryOut 18, carryDigest w.carryOut 22)
  seen := ⟨carryDigest w.carryOut 26, carryDigest w.carryOut 30, carryDigest w.carryOut 34⟩
  memRoot := w.inCarry.memRoot

/-- The output carry is the step's end carry with the output segment and root. -/
theorem outCarry_eq : w.outCarry =
    { w.stepEnd with segIdx := (w.cOut 0).val, memRoot := carryDigest w.carryOut 38 } := by
  apply carry_ext
  · rfl
  · rfl
  · rfl
  · show readCopies w.carryOut 3 (by decide) = w.eta
    rw [readCopies_eq]
    rfl
  · show (⟨readCopies w.carryOut 6 (by decide), readCopies w.carryOut 9 (by decide),
        readCopies w.carryOut 12 (by decide), readCopies w.carryOut 15 (by decide)⟩ :
          Products (Fin 3 → F)) = _
    simp only [readCopies_eq]
    rfl
  · exact congrArg₂ Prod.mk (readDigest_eq _ _ _) (readDigest_eq _ _ _)
  · show (⟨readDigest w.carryOut 26 _, readDigest w.carryOut 30 _, readDigest w.carryOut 34 _⟩ :
        Roots Digest) = _
    rw [readDigest_eq, readDigest_eq, readDigest_eq]
    rfl
  · exact readDigest_eq _ _ (by decide)

theorem inTs : w.inCarry.ts = (w.cIn 2).val := by rw [cIn_eq w (by decide)]; rfl

theorem inSeg : w.cIn 0 = natWord w.inCarry.segIdx := by
  rw [cIn_eq w (by decide)]
  exact (natWord_of_val _).symm

theorem inMemRoot : w.inCarry.memRoot = carryDigest w.carryIn 38 := readDigest_eq _ _ (by decide)

theorem opsLaneBits_bits {zIn : List F} (rows : w.RowsHold zIn) :
    ∀ x ∈ w.opsLaneBits, IsBit x := by
  intro x member
  simp only [opsLaneBits, List.mem_flatten, List.mem_ofFn] at member
  obtain ⟨_, ⟨j, rfl⟩, inLane⟩ := member
  exact rows.opsBits j x inLane

theorem scanLaneBits_bits {slots : Fin p.bScan → ScanSlotBits p}
    (bits : ∀ j, ∀ x ∈ (slots j).lane, IsBit x) : ∀ x ∈ scanLaneBits slots, IsBit x := by
  intro x member
  simp only [scanLaneBits, List.mem_flatten, List.mem_ofFn] at member
  obtain ⟨_, ⟨j, rfl⟩, inLane⟩ := member
  exact bits j x inLane

variable {w} {zIn : List F}

theorem inTs_lt (reach : Reach p w.inCarry) : (w.cIn 2).val < 2 ^ p.wTs := by
  rw [← inTs]
  exact reach.ts

/-- Row `idx_out`: the output index is `idx_eff + 1`. -/
theorem RowsHold.idxOut_val (valid : p.FieldValid) (rows : w.RowsHold zIn)
    (reach : Reach p w.inCarry) : (w.cOut 1).val = w.idxEff.val + 1 := by
  have small : w.idxEff.val + 1 < fieldModulus := by
    have := rows.idxEff_lt w valid reach
    have := Geometry.n_lt valid
    omega
  rw [rows.idxOut, ← natWord_of_val w.idxEff, ← natWord_one, ← natWord_add, natWord_val small,
    natWord_of_val]

/-- The boundary row in values: the output timestamp. -/
theorem RowsHold.tsOut_val (valid : p.FieldValid) (rows : w.RowsHold zIn)
    (reach : Reach p w.inCarry) :
    (w.cOut 2).val = (w.cIn 2).val + activeCount w.records ∧
      (w.cIn 2).val + activeCount w.records < 2 ^ p.wTs := by
  have boundary := rows.boundary w valid (inTs_lt reach)
  refine ⟨?_, boundary.1⟩
  rw [boundary.2, natWord_val (lt_of_lt_of_le boundary.1
    (le_trans (Geometry.wTs_small valid) (two_pow_lt_modulus (by norm_num)).le))]

/-- The rows of SuperNeo's SPEC.md section 7.3 hold, so `step` runs. -/
theorem RowsHold.stepped (valid : p.FieldValid) (rows : w.RowsHold zIn) (reach : Reach p w.inCarry) :
    stepSegment (setup p) w.stepStart w.records =
      some (advance (setup p) w.stepStart w.records) := by
  have holds : StepRows (setup p).geometry w.stepStart.ts w.records := by
    show StepRows p w.inCarry.ts w.records
    rw [inTs]
    exact rows.stepRows w valid (inTs_lt reach)
  rw [stepSegment, ite_eq_left holds]

/-- SuperNeo's SPEC.md section 7.5 `step`: the chain rows, the product rows, and the boundary rows
give the model's `advance` on the step-start carry. -/
theorem RowsHold.advanced (valid : p.FieldValid) (rows : w.RowsHold zIn)
    (reach : Reach p w.inCarry) :
    advance (setup p) w.stepStart w.records = w.stepEnd := by
  have tsRange := inTs_lt reach
  have opsLength : w.records.ops.length = p.bOps := by simp [records]
  have initialLength : w.records.initialScan.length = p.bScan := by simp [records]
  have finalLength : w.records.finalScan.length = p.bScan := by simp [records]
  have out := rows.productsOut
  apply carry_ext
  · rfl
  · exact (rows.idxOut_val valid reach).symm
  · show w.inCarry.ts + activeCount w.records = (w.cOut 2).val
    rw [inTs, (rows.tsOut_val valid reach).1]
  · rfl
  · show (stepProducts p w.eta w.inCarry.ts w.idxEff.val w.records w.stepStart.products :
        Products (Fin 3 → F)) = w.stepEnd.products
    simp only [stepProducts, stepStart, stepEnd, inTs]
    congr 1 <;> funext c <;>
      simp only [Pi.mul_apply, (opsFactors_apply _ _ _ _ c).1, (opsFactors_apply _ _ _ _ c).2,
        scanFactor_apply]
    · rw [(out c).1, rows.readProducts w valid c p.bOps le_rfl,
        List.take_of_length_le opsLength.le]
    · rw [(out c).2.1, rows.writeProducts w valid tsRange c p.bOps le_rfl,
        List.take_of_length_le opsLength.le]
    · rw [(out c).2.2.1, rows.initialProducts w valid reach c p.bScan le_rfl,
        List.take_of_length_le initialLength.le]
    · rw [(out c).2.2.2, rows.finalProducts w valid reach c p.bScan le_rfl,
        List.take_of_length_le finalLength.le]
  · rfl
  · show (⟨hash (.chain .ops w.idxEff.val (w.previousDigest 0) (opsPacked p w.records)),
        hash (.chain .mem w.idxEff.val (w.previousDigest 4) (initialPacked p w.records)),
        hash (.chain .mem w.idxEff.val (w.previousDigest 8) (finalPacked p w.records))⟩ :
          Roots Digest) =
      ⟨carryDigest w.carryOut 26, carryDigest w.carryOut 30, carryDigest w.carryOut 34⟩
    rw [rows.chainOps, rows.chainInitial, rows.chainFinal,
      chainLink_eq _ _ _ (opsLaneBits_bits w rows),
      chainLink_eq _ _ _ (scanLaneBits_bits rows.initialBits),
      chainLink_eq _ _ _ (scanLaneBits_bits rows.finalBits),
      opsPacked, initialPacked, finalPacked, opsLane_records,
      show scanLane p w.records.initialScan = (scanLaneBits w.initial).map toBool from
        scanLane_ofFn w.initial,
      show scanLane p w.records.finalScan = (scanLaneBits w.final).map toBool from
        scanLane_ofFn w.final]
  · rfl

/-- SuperNeo's SPEC.md section 7.5 `close`, exactly when the step sets `idx = N`: the close rows
give `finishStep`. -/
theorem RowsHold.finished (valid : p.FieldValid) (rows : w.RowsHold zIn)
    (reach : Reach p w.inCarry) : finishStep (setup p) w.stepEnd = some w.outCarry := by
  have segSmall : w.inCarry.segIdx + 1 < fieldModulus := by
    have := rows.segBelow w valid reach
    have := Geometry.sMax_small valid
    unfold fieldModulus Params.v1Modulus
    omega
  rw [finishStep, outCarry_eq]
  rcases rows.closeBit with notClose | close
  · have stays : w.stepEnd.idx ≠ (setup p).geometry.n := by
      intro closed
      have closed' : (w.cOut 1).val = p.n := closed
      have test := rows.closeTest
      rw [notClose, sub_zero, show w.cOut 1 = natWord p.n by
        rw [← closed']; exact (natWord_of_val _).symm, sub_self, zero_mul] at test
      exact absurd test (by decide)
    rw [ite_eq_right stays]
    congr 1
    apply carry_ext <;> try rfl
    · show w.inCarry.segIdx = (w.cOut 0).val
      rw [rows.segOut, notClose, add_zero, inSeg, natWord_val (by omega)]
    · show w.inCarry.memRoot = carryDigest w.carryOut 38
      rw [inMemRoot]
      funext i
      have row := rows.memOut i
      rw [notClose, zero_mul, zero_add, sub_zero, one_mul] at row
      exact row.symm
  · have closed : w.stepEnd.idx = (setup p).geometry.n := by
      have zero := rows.closeZero
      rw [close, mul_one, sub_eq_zero] at zero
      show (w.cOut 1).val = p.n
      rw [zero, natWord_val (Geometry.n_lt valid)]
    have checks : w.stepEnd.seen.ops = w.stepEnd.proposed.1 ∧
        w.stepEnd.seen.initial = w.stepEnd.memRoot ∧
        w.stepEnd.seen.final = w.stepEnd.proposed.2 ∧
        w.stepEnd.products.initial * w.stepEnd.products.write =
          w.stepEnd.products.read * w.stepEnd.products.final := by
      refine ⟨?_, ?_, ?_, ?_⟩
      · funext i
        have row := rows.closeOps i
        rw [close, one_mul, sub_eq_zero] at row
        exact row
      · show carryDigest w.carryOut 30 = w.inCarry.memRoot
        rw [inMemRoot]
        funext i
        have row := rows.closeInitial i
        rw [close, one_mul, sub_eq_zero] at row
        exact row
      · funext i
        have row := rows.closeFinal i
        rw [close, one_mul, sub_eq_zero] at row
        exact row
      · funext c
        have row := rows.closeProducts c
        rw [close, one_mul, sub_eq_zero] at row
        exact row
    rw [ite_eq_left closed, closeSegment, ite_eq_left checks]
    congr 1
    apply carry_ext <;> try rfl
    · show w.inCarry.segIdx + 1 = (w.cOut 0).val
      rw [rows.segOut, close, inSeg, ← natWord_one, ← natWord_add, natWord_val segSmall]
    · show carryDigest w.carryOut 22 = carryDigest w.carryOut 38
      funext i
      have row := rows.memOut i
      rw [close, one_mul, sub_self, zero_mul, add_zero] at row
      exact row.symm

/-- The output carry is reachable again. -/
theorem RowsHold.reachOut (valid : p.FieldValid) (rows : w.RowsHold zIn)
    (reach : Reach p w.inCarry) : Reach p w.outCarry := by
  have segBelow := rows.segBelow w valid reach
  have segSmall : w.inCarry.segIdx + 1 < fieldModulus := by
    have := Geometry.sMax_small valid
    unfold fieldModulus Params.v1Modulus
    omega
  have idxOut := rows.idxOut_val valid reach
  have idxLt := rows.idxEff_lt w valid reach
  have tsOut := rows.tsOut_val valid reach
  have outSeg : w.outCarry.segIdx = (w.cOut 0).val := by rw [cOut_eq w (by decide)]; rfl
  have outIdx : w.outCarry.idx = (w.cOut 1).val := by rw [cOut_eq w (by decide)]; rfl
  have outTs : w.outCarry.ts = (w.cOut 2).val := by rw [cOut_eq w (by decide)]; rfl
  rcases rows.closeBit with notClose | close
  · have seg : (w.cOut 0).val = w.inCarry.segIdx := by
      rw [rows.segOut, notClose, add_zero, inSeg, natWord_val (by omega)]
    exact ⟨by omega, by omega, fun _ => by omega, by omega⟩
  · have seg : (w.cOut 0).val = w.inCarry.segIdx + 1 := by
      rw [rows.segOut, close, inSeg, ← natWord_one, ← natWord_add, natWord_val segSmall]
    have zero := rows.closeZero
    rw [close, mul_one, sub_eq_zero] at zero
    have closed : (w.cOut 1).val = p.n := by rw [zero, natWord_val (Geometry.n_lt valid)]
    exact ⟨by omega, by omega, fun open_ => absurd (outIdx.trans closed) open_, by omega⟩

/-- Refinement of one invocation: when the rows hold on a reachable input carry, the
model's `invoke` on the decoded records maps the decoded input carry to the
decoded output carry, which is reachable. -/
theorem RowsHold.invoke {σ : Type} (valid : p.FieldValid) (rows : w.RowsHold zIn)
    (reach : Reach p w.inCarry) (next : σ) :
    Protocols.Memory.invoke (setup p) w.inCarry ⟨w.proposals, w.records, next⟩ = some w.outCarry ∧
      Reach p w.outCarry := by
  refine ⟨?_, rows.reachOut valid reach⟩
  show ((if w.inCarry.idx = p.n then Protocols.Memory.openSegment (setup p) w.inCarry w.proposals
      else some w.inCarry).bind fun c => stepSegment (setup p) c w.records).bind
      (finishStep (setup p)) = some w.outCarry
  rw [rows.opened w valid reach, Option.bind_some, rows.stepped valid reach, Option.bind_some,
    rows.advanced valid reach, rows.finished valid reach]

end StepWitness

end ProtogaLattice.Exec.Memory
