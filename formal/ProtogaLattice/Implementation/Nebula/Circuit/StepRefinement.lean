import ProtogaLattice.Implementation.Nebula.Circuit.PortApp

/-!
# The refinement of one memory step's rows to the model

Decision records: `paper/decisions/DR-029-starstream-prover.md`, unit S3, and
`paper/decisions/DR-033-superneo-configuration.md`, item 2. Ported from SuperNeo at
`4630ccf`, `formal/nightstream-fprime/NightstreamFPrime/Lifecycle/Nebula/StepRefinement.lean`
(Apache-2.0; see `NOTICE`). Only the names and the imports differ, except as follows. The ring is
`Fin 3 → F` for DR-033's three copies: the step-start carry holds each copy's challenge and start
products, each running product is stated for its copy `c` against the model's `opsFactors` and
`scanFactor` over `F` on the copy's challenge, and the 42-word carry's offsets replace
SuperNeo's. A pad slot's factors are the pad tuple's (`fingerprintF_pad`), since its fields and
its gated write stamp are zero. SuperNeo's `Geometry.Valid` is `Geometry.FieldValid`.

Owns the step's slot rows in values (`StepWitness.OpRows`): they give the model's `StepRows`
(`OpRows.stepRows`), the boundary's timestamp (`OpRows.boundary`), the slots' field values, and
each copy's running products as the model's `opsFactors` on that copy's challenge
(`OpRows.readProducts`, `OpRows.writeProducts`). It does not own the machine rows or the circuit.
-/

namespace ProtogaLattice.Exec.Memory

open ProtogaLattice.Protocols.Memory
open Fin.CommRing

/-- The invariant of every carry between invocations: counters in range, and
an open segment below `S_max`. -/
structure Reach (p : Geometry) (c : MemoryCarry) : Prop where
  seg : c.segIdx ≤ p.sMax
  idx : c.idx ≤ p.n
  openSeg : c.idx ≠ p.n → c.segIdx < p.sMax
  ts : c.ts < 2 ^ p.wTs

theorem reach_startCarry {p : Plan} : Reach p.toGeometry (startCarry (context p)) where
  seg := Nat.zero_le _
  idx := le_rfl
  openSeg := fun h => absurd rfl h
  ts := Nat.two_pow_pos _

/-! ### Small values -/

theorem two_pow_lt_modulus {k : ℕ} (small : k ≤ 63) : 2 ^ k < fieldModulus :=
  lt_of_le_of_lt (Nat.pow_le_pow_right (by norm_num) small) (by decide)

theorem Geometry.n_lt {p : Geometry} (valid : p.FieldValid) : p.n < fieldModulus := by
  have cover := valid.exactCover
  have positive := valid.positive.2.1
  have below := valid.belowModulus
  calc p.n ≤ p.n * p.bScan := Nat.le_mul_of_pos_right _ positive
    _ = p.cells := cover
    _ < fieldModulus := below

theorem Geometry.wTs_small {p : Geometry} (valid : p.FieldValid) : 2 ^ p.wTs ≤ 2 ^ 62 :=
  Nat.pow_le_pow_right (by norm_num) (valid.fieldEncoding.trans (by norm_num))

theorem Geometry.sMax_small {p : Geometry} (valid : p.FieldValid) : p.sMax < 2 ^ 62 := by
  have range := valid.timestampRange
  have positive := valid.positive
  have : p.sMax ≤ p.sMax * p.n * p.bOps := by
    calc p.sMax = p.sMax * 1 * 1 := by ring
      _ ≤ p.sMax * p.n * p.bOps := by
        gcongr
        · exact positive.2.2.1
        · exact positive.1
  exact lt_of_le_of_lt this (lt_of_lt_of_le range (Geometry.wTs_small valid))

theorem Geometry.bOps_small {p : Geometry} (valid : p.FieldValid) : p.bOps < 2 ^ 62 := by
  have range := valid.timestampRange
  have positive := valid.positive
  have : p.bOps ≤ p.sMax * p.n * p.bOps := Nat.le_mul_of_pos_left _
    (Nat.mul_pos positive.2.2.2 positive.2.2.1)
  exact lt_of_le_of_lt this (lt_of_lt_of_le range (Geometry.wTs_small valid))

/-- The rows of a step's operation slots and its timestamp boundary, which the slots' refinement
reads, whatever the carry's other words hold. -/
structure StepWitness.OpRows {p : Geometry} {a : AppShape} (w : StepWitness p a) : Prop where
  opsBits : ∀ j, ∀ x ∈ (w.ops j).lane, IsBit x
  diffBits : ∀ j k, IsBit ((w.ops j).diff k)
  tsBits : ∀ k, IsBit (w.tsBits k)
  readKeeps : ∀ j, (1 - w.isWrite j) * (w.vw j - w.vr j) = 0
  fresh : ∀ j, (1 - w.pad j) * (w.wt j - w.rt j - 1 - w.diff j) = 0
  noRomWrite : ∀ j, w.isWrite j * (1 - w.isRam j) = 0
  romRange : ∀ j (k : Fin p.addrWidth), p.r ≤ k.val → (1 - w.isRam j) * (w.ops j).addr k = 0
  ramRange : ∀ j (k : Fin p.addrWidth), p.μ ≤ k.val → w.isRam j * (w.ops j).addr k = 0
  padZero : ∀ j, ∀ x ∈ ((w.ops j).lane).tail, w.pad j * x = 0
  readProduct : ∀ j (c : Fin 3), w.opsProductAfter 0 c (j.val + 1) =
    w.opsProductAfter 0 c j.val * fingerprintF p (w.eta c) (w.rt j) (w.globalIndex j) (w.vr j)
  writeProduct : ∀ j (c : Fin 3), w.opsProductAfter 1 c (j.val + 1) =
    w.opsProductAfter 1 c j.val * fingerprintF p (w.eta c) (w.gatedWt j) (w.globalIndex j) (w.vw j)
  tsOut : w.cOut 2 = w.cIn 2 + w.cntBefore p.bOps
  tsRange : w.cOut 2 = bitsWord w.tsBits

namespace StepWitness

variable {p : Geometry} {a : AppShape} (w : StepWitness p a)

/-- The decoded input carry. -/
def inCarry : MemoryCarry := decodeCarry w.carryIn

/-- The decoded output carry. -/
def outCarry : MemoryCarry := decodeCarry w.carryOut

theorem cIn_eq {k : ℕ} (h : k < 42) : w.cIn k = w.carryIn ⟨k, h⟩ := by
  simp [cIn, carryWord, h]

theorem cOut_eq {k : ℕ} (h : k < 42) : w.cOut k = w.carryOut ⟨k, h⟩ := by
  simp [cOut, carryWord, h]

variable {w} {zIn : List F}

/-- SuperNeo's SPEC.md Algorithm 7: the rows select the reopen arm exactly when the input carry is
closed. -/
theorem RowsHold.arm (valid : p.FieldValid) (rows : w.RowsHold zIn) :
    (w.isOpen = 1 ∧ w.inCarry.idx = p.n) ∨ (w.isOpen = 0 ∧ w.inCarry.idx ≠ p.n) := by
  have word : w.inCarry.idx = (w.cIn 1).val := by
    rw [cIn_eq w (by decide)]
    rfl
  rcases rows.openBit with zero | one
  · refine Or.inr ⟨zero, fun closed => ?_⟩
    have test := rows.openTest
    rw [zero, sub_zero] at test
    have equal : w.cIn 1 = natWord p.n := by
      apply Fin.ext
      rw [← word, closed, natWord_val (Geometry.n_lt valid)]
    rw [equal, sub_self, zero_mul] at test
    exact absurd test (by decide)
  · refine Or.inl ⟨one, ?_⟩
    have zero := rows.openZero
    rw [one, mul_one, sub_eq_zero] at zero
    rw [word, zero, natWord_val (Geometry.n_lt valid)]

theorem PolyRows.toOpRows (rows : w.PolyRows) : w.OpRows :=
  ⟨rows.opsBits, rows.diffBits, rows.tsBits, rows.readKeeps, rows.fresh, rows.noRomWrite,
    rows.romRange, rows.ramRange, rows.padZero, rows.readProduct, rows.writeProduct,
    rows.tsOut, rows.tsRange⟩

/-! ### Bits -/

theorem modulus_ne_one : fieldModulus ≠ 1 := by decide

theorem toBool_true {x : F} : toBool x = true ↔ x = 1 := by simp [toBool]

theorem toBool_false {x : F} (bit : IsBit x) : toBool x = false ↔ x = 0 := by
  rcases bit with rfl | rfl <;> simp [toBool, modulus_ne_one]

theorem toBool_zero : toBool 0 = false := by simp [toBool, modulus_ne_one]

theorem toBool_one : toBool 1 = true := by simp [toBool]

theorem chunkValue_replicate (m : ℕ) : chunkValue (List.replicate m false) = 0 := by
  induction m with
  | zero => rfl
  | succ m ih => simp [List.replicate_succ, chunkValue, ih]

/-- A bit vector whose bits from `r` on are zero has a value below `2 ^ r`. -/
theorem bitsNat_lt_of_high_zero {n r : ℕ} {bits : Fin n → F} (le : r ≤ n)
    (high : ∀ k : Fin n, r ≤ k.val → bits k = 0) : bitsNat bits < 2 ^ r := by
  have split : (List.ofFn bits).map toBool =
      ((List.ofFn bits).map toBool).take r ++ List.replicate (n - r) false := by
    conv_lhs => rw [← List.take_append_drop r ((List.ofFn bits).map toBool)]
    congr 1
    apply List.ext_getElem (by simp)
    intro k h₁ h₂
    simp only [List.getElem_drop, List.getElem_map, List.getElem_ofFn, List.getElem_replicate]
    have hk : r + k < n := by simp at h₁; omega
    simp [toBool, high ⟨r + k, hk⟩ (by simp), modulus_ne_one]
  have value : ∀ (l : List Bool) (m : ℕ),
      chunkValue (l ++ List.replicate m false) = chunkValue l := by
    intro l m
    induction l with
    | nil => exact (List.nil_append _).symm ▸ chunkValue_replicate m
    | cons b l ih => simp [chunkValue, ih]
  unfold bitsNat
  rw [split, value]
  have := chunkValue_lt (((List.ofFn bits).map toBool).take r)
  refine lt_of_lt_of_le this (Nat.pow_le_pow_right (by norm_num) ?_)
  simp

/-- A bit vector of zeros has value `0`. -/
theorem bitsNat_zero {n : ℕ} {bits : Fin n → F} (zero : ∀ k, bits k = 0) : bitsNat bits = 0 := by
  have := bitsNat_lt_of_high_zero (r := 0) (Nat.zero_le n) (fun k _ => zero k)
  simpa using this

theorem bitsWord_inj {n : ℕ} {a b : Fin n → F} (small : n ≤ 63)
    (bitsA : ∀ k, IsBit (a k)) (bitsB : ∀ k, IsBit (b k)) (same : bitsWord a = bitsWord b) :
    bitsNat a = bitsNat b := by
  rw [bitsWord_eq bitsA, bitsWord_eq bitsB] at same
  exact natWord_injective (lt_trans (bitsNat_lt a) (two_pow_lt_modulus small))
    (lt_trans (bitsNat_lt b) (two_pow_lt_modulus small)) same

/-! ### Slot bits from the rows -/

variable (w)

/-- The lane bits of slot `j` are bits. -/
theorem OpRows.slotBits (rows : w.OpRows) (j : Fin p.bOps) :
    IsBit (w.ops j).pad ∧ IsBit (w.ops j).isWrite ∧ IsBit (w.ops j).isRam ∧
      (∀ k, IsBit ((w.ops j).addr k)) ∧ (∀ k, IsBit ((w.ops j).vr k)) ∧
      (∀ k, IsBit ((w.ops j).vw k)) ∧ (∀ k, IsBit ((w.ops j).rt k)) := by
  have all := rows.opsBits j
  simp only [OpSlotBits.lane, List.mem_append, List.mem_cons, List.mem_ofFn] at all
  refine ⟨all _ (by simp), all _ (by simp), all _ (by simp), fun k => all _ ?_, fun k => all _ ?_,
    fun k => all _ ?_, fun k => all _ ?_⟩ <;> simp

/-- The other lane bits of slot `j` are zero when it is a pad slot (O7). -/
theorem OpRows.padTail (rows : w.OpRows) (j : Fin p.bOps) (pad : (w.ops j).pad = 1) :
    (w.ops j).isWrite = 0 ∧ (w.ops j).isRam = 0 ∧ (∀ k, (w.ops j).addr k = 0) ∧
      (∀ k, (w.ops j).vr k = 0) ∧ (∀ k, (w.ops j).vw k = 0) ∧ (∀ k, (w.ops j).rt k = 0) := by
  have zero : ∀ x ∈ ((w.ops j).lane).tail, x = 0 := fun x hx => by
    have := rows.padZero j x hx
    rwa [StepWitness.pad, pad, one_mul] at this
  simp only [OpSlotBits.lane, List.cons_append, List.tail_cons, List.mem_append, List.mem_cons,
    List.mem_ofFn] at zero
  exact ⟨zero _ (by simp), zero _ (by simp), fun k => zero _ (by simp), fun k => zero _ (by simp),
    fun k => zero _ (by simp), fun k => zero _ (by simp)⟩

/-- The slot rows make every operation slot well formed for the application (rows O1, O3,
O7). -/
theorem OpRows.wellFormed (rows : w.OpRows) (j : Fin p.bOps) : (w.ops j).WellFormed where
  bits := rows.opsBits j
  padTail := fun pad x member => by
    have := rows.padZero j x member
    rwa [StepWitness.pad, pad, one_mul] at this
  readKeeps := rows.readKeeps j

theorem PolyRows.wellFormed (rows : w.PolyRows) (j : Fin p.bOps) : (w.ops j).WellFormed :=
  rows.toOpRows.wellFormed w j

/-- Rows O3, O5, O6, O7 give the typed slot rows. -/
theorem OpRows.slotRows (rows : w.OpRows) (j : Fin p.bOps) :
    (w.ops j).decode.Rows p := by
  obtain ⟨padBit, writeBit, ramBit, addrBits, vrBits, vwBits, rtBits⟩ := rows.slotBits w j
  refine ⟨fun readSlot => ?_, fun writeSlot => ?_, fun romSlot => ?_, fun ramSlot => ?_,
    fun padSlot => ?_⟩
  · have zero : (w.ops j).isWrite = 0 := (toBool_false writeBit).mp readSlot
    have keeps := rows.readKeeps j
    rw [StepWitness.isWrite, zero, sub_zero, one_mul, sub_eq_zero] at keeps
    exact bitsWord_inj (by norm_num) vwBits vrBits keeps
  · have one : (w.ops j).isWrite = 1 := toBool_true.mp writeSlot
    have rom := rows.noRomWrite j
    rw [StepWitness.isWrite, one, one_mul, sub_eq_zero] at rom
    exact toBool_true.mpr rom.symm
  · have zero : (w.ops j).isRam = 0 := (toBool_false ramBit).mp romSlot
    refine bitsNat_lt_of_high_zero (le_max_left _ _) fun k high => ?_
    have range := rows.romRange j k high
    rwa [StepWitness.isRam, zero, sub_zero, one_mul] at range
  · have one : (w.ops j).isRam = 1 := toBool_true.mp ramSlot
    refine bitsNat_lt_of_high_zero (le_max_right _ _) fun k high => ?_
    have range := rows.ramRange j k high
    rwa [StepWitness.isRam, one, one_mul] at range
  · have one : (w.ops j).pad = 1 := toBool_true.mp padSlot
    obtain ⟨write, ram, addr, vr, vw, rt⟩ := rows.padTail w j one
    simp only [OpSlotBits.decode, OpSlot.padSlot, one, write, ram, toBool, bitsNat_zero addr,
      bitsNat_zero vr, bitsNat_zero vw, bitsNat_zero rt, decide_true, OpSlot.mk.injEq,
      true_and]
    simp [modulus_ne_one]

/-! ### Active operations -/

/-- An active operation of a slot list is an active slot, with its write
stamp after the active slots before it. -/
theorem mem_activeOps_exists : ∀ {ts : ℕ} {l : List OpSlot} {o : MemOp},
    o ∈ activeOps ts l → ∃ k, ∃ h : k < l.length, l[k].port = some o.access ∧
      o.rt = l[k].rt ∧ o.wt = ts + activeLength (l.take k) + 1
  | _, [], _, member => by simp [activeOps] at member
  | ts, s :: rest, o, member => by
    cases hp : s.port with
    | none =>
      simp only [activeOps, hp] at member
      obtain ⟨k, hk, port, rt, wt⟩ := mem_activeOps_exists member
      refine ⟨k + 1, by simp; omega, port, rt, ?_⟩
      simp only [List.take_succ_cons, activeLength, List.filterMap_cons, hp] at wt ⊢
      exact wt
    | some a =>
      simp only [activeOps, hp, List.mem_cons] at member
      rcases member with rfl | member
      · exact ⟨0, by simp, hp, rfl, by simp [activeLength]⟩
      · obtain ⟨k, hk, port, rt, wt⟩ := mem_activeOps_exists member
        refine ⟨k + 1, by simp; omega, port, rt, ?_⟩
        simp only [List.take_succ_cons, activeLength, List.filterMap_cons, hp,
          List.length_cons] at wt ⊢
        omega

theorem take_succ_ofFn {α : Type} {n : ℕ} (f : Fin n → α) {k : ℕ} (hk : k < n) :
    (List.ofFn f).take (k + 1) = (List.ofFn f).take k ++ [f ⟨k, hk⟩] := by
  rw [List.take_add_one, List.getElem?_ofFn]
  simp [hk]

theorem records_ops : w.records.ops = List.ofFn fun j => (w.ops j).decode := rfl

/-- Row O2: the active count is the number of active slots. -/
theorem OpRows.cntBefore_eq (rows : w.OpRows) :
    ∀ k ≤ p.bOps, w.cntBefore k = natWord (activeLength (w.records.ops.take k))
  | 0, _ => by simp [cntBefore, activeLength, natWord_zero]
  | k + 1, hk => by
    have previous := OpRows.cntBefore_eq rows k (by omega)
    have padBit := (rows.slotBits w ⟨k, hk⟩).1
    unfold cntBefore at previous ⊢
    rw [take_succ_ofFn _ hk, List.sum_append, previous, records_ops, take_succ_ofFn _ hk,
      activeLength_append, natWord_add]
    congr 1
    rcases padBit with zero | one
    · simp [StepWitness.pad, OpSlotBits.decode, zero, toBool, modulus_ne_one]; rfl
    · simp [StepWitness.pad, OpSlotBits.decode, one, toBool]; rfl

theorem activeLength_le (l : List OpSlot) : activeLength l ≤ l.length :=
  List.length_filterMap_le _ _

/-- Row O4: every active operation reads a stamp below its write stamp. -/
theorem OpRows.activeFresh (valid : p.FieldValid) (rows : w.OpRows)
    (tsRange : (w.cIn 2).val < 2 ^ p.wTs) :
    ∀ o ∈ activeOps (w.cIn 2).val w.records.ops, o.rt < o.wt := by
  intro o member
  obtain ⟨k, hk, port, rt, wt⟩ := mem_activeOps_exists member
  have length : w.records.ops.length = p.bOps := by simp [records]
  have hk' : k < p.bOps := length ▸ hk
  let j : Fin p.bOps := ⟨k, hk'⟩
  have slotEq : w.records.ops[k] = (w.ops j).decode := by simp [records, j]
  rw [slotEq] at port rt
  have active : (w.ops j).pad = 0 := by
    have padBit := (rows.slotBits w j).1
    rcases padBit with zero | one
    · exact zero
    · simp [OpSlotBits.decode, OpSlot.port, toBool, one] at port
  obtain ⟨-, -, -, -, -, -, rtBits⟩ := rows.slotBits w j
  have diffBits : ∀ k, IsBit ((w.ops j).diff k) := rows.diffBits j
  have rowZero := rows.fresh j
  rw [StepWitness.pad, active, sub_zero, one_mul] at rowZero
  have row : w.wt j = w.rt j + 1 + w.diff j := by linear_combination rowZero
  have count := rows.cntBefore_eq w (k + 1) hk'
  have countStep : activeLength (w.records.ops.take (k + 1)) =
      activeLength (w.records.ops.take k) + 1 := by
    rw [records_ops, take_succ_ofFn _ hk', activeLength_append]
    have active' : (w.ops ⟨k, hk'⟩).pad = 0 := active
    simp [OpSlotBits.decode, active', toBool, modulus_ne_one]
  have wtWord : w.wt j = natWord o.wt := by
    rw [StepWitness.wt, count, countStep, wt, Nat.add_assoc]
    conv_rhs => rw [natWord_add, natWord_of_val]
  rw [wtWord, StepWitness.rt, StepWitness.diff, bitsWord_eq rtBits, bitsWord_eq diffBits,
    show (1 : F) = natWord 1 from rfl, ← natWord_add, ← natWord_add] at row
  have small62 := Geometry.wTs_small valid
  have opsSmall := Geometry.bOps_small valid
  have prefixSmall : activeLength (w.records.ops.take k) ≤ p.bOps := by
    have := activeLength_le (w.records.ops.take k)
    simp only [List.length_take] at this
    omega
  have rtSmall := bitsNat_lt (w.ops j).rt
  have diffSmall := bitsNat_lt (w.ops j).diff
  have equal := natWord_injective (by rw [wt]; unfold fieldModulus Params.v1Modulus; omega)
    (by unfold fieldModulus Params.v1Modulus; omega) row
  rw [rt]
  change bitsNat (w.ops j).rt < o.wt
  omega

theorem activeCount_records : activeCount w.records = activeLength w.records.ops := rfl

/-- The boundary row: the output timestamp is `ts + cnt`, below `2 ^ W_ts`. -/
theorem OpRows.boundary (valid : p.FieldValid) (rows : w.OpRows)
    (tsRange : (w.cIn 2).val < 2 ^ p.wTs) :
    (w.cIn 2).val + activeCount w.records < 2 ^ p.wTs ∧
      w.cOut 2 = natWord ((w.cIn 2).val + activeCount w.records) := by
  have length : w.records.ops.length = p.bOps := by simp [records]
  have count := rows.cntBefore_eq w p.bOps le_rfl
  rw [List.take_of_length_le length.le, ← activeCount_records] at count
  have out : w.cOut 2 = natWord ((w.cIn 2).val + activeCount w.records) := by
    rw [rows.tsOut, count, natWord_add, natWord_of_val]
  refine ⟨?_, out⟩
  have range := rows.tsRange
  rw [out, bitsWord_eq rows.tsBits] at range
  have small62 := Geometry.wTs_small valid
  have opsSmall := Geometry.bOps_small valid
  have active : activeCount w.records ≤ p.bOps := by
    rw [activeCount_records, ← length]
    exact activeLength_le _
  have bitsSmall := bitsNat_lt w.tsBits
  have equal := natWord_injective (by unfold fieldModulus Params.v1Modulus; omega)
    (by unfold fieldModulus Params.v1Modulus; omega) range
  omega

/-- The slot rows give the typed step rows of SuperNeo's SPEC.md section 7.3 (the premise of
the row products). -/
theorem OpRows.stepRows (valid : p.FieldValid) (rows : w.OpRows)
    (tsRange : (w.cIn 2).val < 2 ^ p.wTs) : StepRows p (w.cIn 2).val w.records where
  shaped := w.records_shaped
  slots := by
    intro s member
    obtain ⟨j, rfl⟩ := List.mem_ofFn.mp member
    exact rows.slotRows w j
  fresh := rows.activeFresh w valid tsRange
  boundary := (rows.boundary w valid tsRange).1

/-! ### The carry at the start of the step -/

/-- The proposals of the step. -/
def proposals : Digest × Digest := (w.proposalDigest 0, w.proposalDigest 4)

/-- The carry after the arm's open, read from the circuit's effective words:
the input carry with the step's challenges, start products, proposals, and
chain starts. -/
def stepStart : MemoryCarry where
  segIdx := w.inCarry.segIdx
  idx := w.idxEff.val
  ts := w.inCarry.ts
  eta := w.eta
  products := ⟨fun c => w.startProduct (6 + c.val), fun c => w.startProduct (9 + c.val),
    fun c => w.startProduct (12 + c.val), fun c => w.startProduct (15 + c.val)⟩
  proposed := (carryDigest w.carryOut 18, carryDigest w.carryOut 22)
  seen := ⟨w.previousDigest 0, w.previousDigest 4, w.previousDigest 8⟩
  memRoot := w.inCarry.memRoot

theorem readDigest_eq (v : Fin 42 → F) (start : ℕ) (fits : start + 3 < 42) :
    readDigest v start fits = carryDigest v start := by
  funext i
  simp [readDigest, carryDigest, carryWord, show start + i < 42 by omega]

theorem readCopies_eq (v : Fin 42 → F) (start : ℕ) (fits : start + 2 < 42) :
    readCopies v start fits = fun c => carryWord v (start + c.val) := by
  funext i
  simp [readCopies, carryWord, show start + i < 42 by omega]

theorem startProduct_open (word : ℕ) (opens : w.isOpen = 1) : w.startProduct word = 1 := by
  simp only [startProduct, opens, sub_self, zero_mul, add_zero]

theorem startProduct_continue (word : ℕ) (continues : w.isOpen = 0) :
    w.startProduct word = w.cIn word := by
  simp [startProduct, continues]

theorem carry_ext {E D : Type} {c c' : Carry E D} (segIdx : c.segIdx = c'.segIdx)
    (idx : c.idx = c'.idx) (ts : c.ts = c'.ts) (eta : c.eta = c'.eta)
    (products : c.products = c'.products) (proposed : c.proposed = c'.proposed)
    (seen : c.seen = c'.seen) (memRoot : c.memRoot = c'.memRoot) : c = c' := by
  cases c
  cases c'
  simp_all

/-- The step's segment is below `S_max`: by the S_max row on a reopen, by the
reach invariant on a continue. -/
theorem RowsHold.segBelow (valid : p.FieldValid) (rows : w.RowsHold zIn)
    (reach : Reach p w.inCarry) : w.inCarry.segIdx < p.sMax := by
  rcases rows.arm valid with ⟨opens, -⟩ | ⟨-, notClosed⟩
  · have row := rows.segRange
    rw [opens, one_mul, sub_sub, sub_eq_zero] at row
    have segBits := bitsWord_eq rows.segBits
    rw [segBits, show w.cIn 0 = natWord w.inCarry.segIdx by
      rw [cIn_eq w (by decide)]; exact (natWord_of_val _).symm, ← natWord_add] at row
    have sMaxSmall := Geometry.sMax_small valid
    have positive : 0 < p.sMax := valid.positive.2.2.2
    have widthSmall : p.segWidth ≤ 62 := by
      have := (Nat.log2_lt positive.ne').mpr sMaxSmall
      unfold Geometry.segWidth
      omega
    have bitsSmall := lt_of_lt_of_le (bitsNat_lt w.segBits)
      (Nat.pow_le_pow_right (by norm_num) widthSmall)
    have segLe : w.inCarry.segIdx ≤ p.sMax := reach.seg
    have equal := natWord_injective (by unfold fieldModulus Params.v1Modulus; omega)
      (by unfold fieldModulus Params.v1Modulus; omega) row
    omega
  · exact reach.openSeg notClosed

/-- The arm's open (SuperNeo's SPEC.md section 7.5) gives the step-start carry. -/
theorem RowsHold.opened (valid : p.FieldValid) (rows : w.RowsHold zIn)
    (reach : Reach p w.inCarry) :
    (if w.inCarry.idx = p.n then Protocols.Memory.openSegment (setup p) w.inCarry w.proposals
      else some w.inCarry) = some w.stepStart := by
  rcases rows.arm valid with ⟨opens, closed⟩ | ⟨continues, notClosed⟩
  · rw [ite_eq_left closed]
    have segBelow := rows.segBelow w valid reach
    rw [Protocols.Memory.openSegment,
      ite_eq_left (show w.inCarry.segIdx < (setup p).geometry.sMax from segBelow)]
    congr 1
    have proposedOut : ∀ i : Fin 8, carryWord w.carryOut (18 + i) = w.proposal i := fun i => by
      simpa [opens, cOut] using rows.proposed i
    have etaOut : ∀ i : Fin 3, w.eta i = w.etaFresh i := fun i => by
      simpa [opens, eta] using rows.eta i
    have seenStart : ∀ i : Fin 12, w.seenPrev i = headerWords p i := fun i => by
      simpa [opens] using rows.seenPrev i
    apply carry_ext
    · rfl
    · simp [openedCarry, stepStart, rows.idxEff, opens]
    · rfl
    · show etaChallenges ⟨planDigest p, w.inCarry.ts, w.proposalDigest 0, w.inCarry.memRoot,
        w.proposalDigest 4⟩ = w.eta
      have memRoot : w.inCarry.memRoot = carryDigest w.carryIn 38 := readDigest_eq _ _ (by decide)
      have ts : w.inCarry.ts = (w.cIn 2).val := by rw [cIn_eq w (by decide)]; rfl
      rw [memRoot, ts, rows.freshEta]
      funext i
      exact (etaOut i).symm
    · simp only [openedCarry, stepStart, startProduct_open w _ opens]
      rfl
    · show (w.proposalDigest 0, w.proposalDigest 4) =
        (carryDigest w.carryOut 18, carryDigest w.carryOut 22)
      congr 1 <;> funext i <;> simp only [proposalDigest, carryDigest]
      · rw [dite_eq_left (by omega), ← proposedOut]
        simp
      · rw [dite_eq_left (by omega), ← proposedOut]
        simp only
        congr 1
        omega
    · show (⟨hash (.header .ops (planDigest p)), hash (.header .mem (planDigest p)),
          hash (.header .mem (planDigest p))⟩ : Roots Digest) =
        ⟨w.previousDigest 0, w.previousDigest 4, w.previousDigest 8⟩
      congr 1 <;> funext i <;> simp only [previousDigest] <;>
        rw [dite_eq_left (by omega), seenStart] <;> simp only [headerWords]
      · rw [ite_eq_left (by omega)]
        congr 1
        exact Fin.ext (by simp; omega)
      · rw [ite_eq_right (by omega)]
        congr 1
        exact Fin.ext (by simp; omega)
      · rw [ite_eq_right (by omega)]
        congr 1
        exact Fin.ext (by simp; omega)
    · rfl
  · rw [ite_eq_right notClosed]
    congr 1
    have proposedOut : ∀ i : Fin 8, carryWord w.carryOut (18 + i) = carryWord w.carryIn (18 + i) :=
      fun i => by simpa [continues, cOut, cIn] using rows.proposed i
    have etaOut : ∀ i : Fin 3, w.eta i = carryWord w.carryIn (3 + i) :=
      fun i => by simpa [continues, eta, cIn] using rows.eta i
    have seenStart : ∀ i : Fin 12, w.seenPrev i = carryWord w.carryIn (26 + i) := fun i => by
      simpa [continues, cIn] using rows.seenPrev i
    have word : ∀ (k : ℕ) (h : k < 42), carryWord w.carryIn k = w.carryIn ⟨k, h⟩ := fun k h => by
      simp [carryWord, h]
    apply carry_ext
    · rfl
    · simp [stepStart, rows.idxEff, continues, cIn, word 1 (by decide)]
      rfl
    · rfl
    · show readCopies w.carryIn 3 (by decide) = w.eta
      rw [readCopies_eq]
      funext i
      exact (etaOut i).symm
    · show (⟨readCopies w.carryIn 6 (by decide), readCopies w.carryIn 9 (by decide),
          readCopies w.carryIn 12 (by decide), readCopies w.carryIn 15 (by decide)⟩ :
            Products (Fin 3 → F)) = w.stepStart.products
      simp only [stepStart, startProduct_continue w _ continues, readCopies_eq]
      rfl
    · show (readDigest w.carryIn 18 _, readDigest w.carryIn 22 _) =
        (carryDigest w.carryOut 18, carryDigest w.carryOut 22)
      rw [readDigest_eq, readDigest_eq]
      congr 1 <;> funext i <;> simp only [carryDigest]
      · exact (proposedOut ⟨i, by omega⟩).symm
      · have := proposedOut ⟨4 + i, by omega⟩
        simp only [show 18 + (4 + (i : ℕ)) = 22 + i by omega] at this
        exact this.symm
    · show (⟨readDigest w.carryIn 26 _, readDigest w.carryIn 30 _, readDigest w.carryIn 34 _⟩ :
          Roots Digest) = ⟨w.previousDigest 0, w.previousDigest 4, w.previousDigest 8⟩
      rw [readDigest_eq, readDigest_eq, readDigest_eq]
      congr 1 <;> funext i <;> simp only [carryDigest, previousDigest] <;>
        rw [dite_eq_left (by omega), seenStart] <;> simp only <;> congr 1 <;> omega
    · rfl

end StepWitness

/-! ### The fingerprint in values -/

theorem natWord_eq_cast (n : ℕ) : natWord n = (n : F) := by
  apply Fin.ext
  simp [natWord, Poseidon2.ofNat, Fin.val_natCast]

/-- The circuit fingerprint of one copy is the model fingerprint of the field values. -/
theorem fingerprintF_eq (p : Geometry) (η t g v : F) :
    fingerprintF p η t g v = fingerprint p η (t.val, g.val, v.val) := by
  simp only [fingerprintF, fingerprint, Tuple.word, natWord_eq_cast, Nat.cast_add, Nat.cast_mul,
    Fin.cast_val_eq_self]

/-- A pad slot's fingerprint: its fields are zero, so it is the pad tuple's. -/
theorem fingerprintF_pad (p : Geometry) (η : F) :
    fingerprintF p η 0 0 0 = fingerprint p η padTuple := by
  simp [fingerprintF, fingerprint, padTuple, Tuple.word]

namespace StepWitness

variable {p : Geometry} {a : AppShape} (w : StepWitness p a) {zIn : List F}

/-! ### Field values of a slot -/

theorem bitsWord_val {n : ℕ} {bits : Fin n → F} (allBits : ∀ k, IsBit (bits k)) (small : n ≤ 63) :
    (bitsWord bits).val = bitsNat bits := by
  rw [bitsWord_eq allBits, natWord_val (lt_trans (bitsNat_lt bits) (two_pow_lt_modulus small))]

theorem OpRows.rt_val (valid : p.FieldValid) (rows : w.OpRows) (j : Fin p.bOps) :
    (w.rt j).val = (w.ops j).decode.rt :=
  bitsWord_val (rows.slotBits w j).2.2.2.2.2.2 (by have := valid.fieldEncoding; omega)

theorem OpRows.vr_val (rows : w.OpRows) (j : Fin p.bOps) :
    (w.vr j).val = (w.ops j).decode.vr :=
  bitsWord_val (rows.slotBits w j).2.2.2.2.1 (by norm_num)

theorem OpRows.vw_val (rows : w.OpRows) (j : Fin p.bOps) :
    (w.vw j).val = (w.ops j).decode.vw :=
  bitsWord_val (rows.slotBits w j).2.2.2.2.2.1 (by norm_num)

/-- The model's global index of a decoded slot. -/
def slotIndex (j : Fin p.bOps) : ℕ :=
  PortAccess.globalIndex p ⟨(w.ops j).decode.isWrite, (w.ops j).decode.isRam,
    (w.ops j).decode.addr, (w.ops j).decode.vr, (w.ops j).decode.vw⟩

theorem OpRows.globalIndex_val (valid : p.FieldValid) (rows : w.OpRows) (j : Fin p.bOps) :
    (w.globalIndex j).val = w.slotIndex j := by
  obtain ⟨-, -, ramBit, addrBits, -⟩ := rows.slotBits w j
  have μSmall : p.addrWidth ≤ 63 := Geometry.addrWidth_le valid.toFitsField (by decide)
  have addr : w.addr j = natWord (bitsNat (w.ops j).addr) := bitsWord_eq addrBits
  have addrSmall := bitsNat_lt (w.ops j).addr
  have cells := valid.belowModulus
  unfold Geometry.cells Geometry.ramSize Geometry.romSize at cells
  have slot := rows.slotRows w j
  have romPos : 0 < 2 ^ p.r := Nat.two_pow_pos _
  have ramPos : 0 < 2 ^ p.μ := Nat.two_pow_pos _
  have romEq : p.romSize = 2 ^ p.r := rfl
  rcases ramBit with zero | one
  · have decodeRam : (w.ops j).decode.isRam = false := by
      simp [OpSlotBits.decode, zero, toBool, modulus_ne_one]
    have small : bitsNat (w.ops j).addr < 2 ^ p.r := slot.romRange decodeRam
    simp only [globalIndex, isRam, zero, zero_mul, add_zero, addr, slotIndex, PortAccess.globalIndex,
      decodeRam]
    exact natWord_val (by unfold fieldModulus Params.v1Modulus at *; omega)
  · have decodeRam : (w.ops j).decode.isRam = true := by simp [OpSlotBits.decode, one, toBool]
    have small : bitsNat (w.ops j).addr < 2 ^ p.μ := slot.ramRange decodeRam
    simp only [globalIndex, isRam, one, one_mul, addr, slotIndex, PortAccess.globalIndex,
      decodeRam, ite_true, ← natWord_add]
    rw [natWord_val (by unfold fieldModulus Params.v1Modulus at *; omega)]
    simp only [OpSlotBits.decode]
    omega

/-- The write stamp of an active slot (row O2 and `wt_j = ts + cnt_j`). -/
theorem OpRows.wt_val (valid : p.FieldValid) (rows : w.OpRows) (j : Fin p.bOps)
    (active : (w.ops j).pad = 0) (tsRange : (w.cIn 2).val < 2 ^ p.wTs) :
    (w.wt j).val = (w.cIn 2).val + activeLength (w.records.ops.take j.val) + 1 := by
  have count := rows.cntBefore_eq w (j.val + 1) j.isLt
  have split : w.records.ops.take (j.val + 1) = w.records.ops.take j.val ++ [(w.ops j).decode] := by
    rw [records_ops, take_succ_ofFn _ j.isLt]
  rw [split, activeLength_append] at count
  have inactive : (w.ops j).decode.pad = false := by
    simp [OpSlotBits.decode, active, toBool, modulus_ne_one]
  rw [inactive, ite_eq_right (by simp)] at count
  have length : w.records.ops.length = p.bOps := by simp [records]
  have prefixSmall : activeLength (w.records.ops.take j.val) ≤ p.bOps := by
    have := activeLength_le (w.records.ops.take j.val)
    simp only [List.length_take] at this
    omega
  have small62 := Geometry.wTs_small valid
  have opsSmall := Geometry.bOps_small valid
  have sumSmall : (w.cIn 2).val + activeLength (w.records.ops.take j.val) + 1 <
      fieldModulus := by
    have tsSmall := lt_of_lt_of_le tsRange small62
    unfold fieldModulus Params.v1Modulus
    omega
  rw [StepWitness.wt, count, show w.cIn 2 + natWord (activeLength (w.records.ops.take j.val) + 1) =
      natWord ((w.cIn 2).val + activeLength (w.records.ops.take j.val) + 1) by
    rw [Nat.add_assoc, natWord_add (w.cIn 2).val, natWord_of_val]]
  exact natWord_val sumSmall

theorem RowsHold.idxEff_lt (valid : p.FieldValid) (rows : w.RowsHold zIn) (reach : Reach p w.inCarry) :
    w.idxEff.val < p.n := by
  have positive := valid.positive.2.2.1
  rcases rows.arm valid with ⟨opens, -⟩ | ⟨continues, notClosed⟩
  · rw [rows.idxEff, opens, sub_self, zero_mul]
    exact positive
  · have idx : w.inCarry.idx = (w.cIn 1).val := by rw [cIn_eq w (by decide)]; rfl
    rw [rows.idxEff, continues, sub_zero, one_mul, ← idx]
    exact lt_of_le_of_ne reach.idx notClosed

/-- The fields of a pad slot are zero (O7), and so is its gated write stamp. -/
theorem OpRows.padFields (rows : w.OpRows) (j : Fin p.bOps) (pad : (w.ops j).pad = 1) :
    w.rt j = 0 ∧ w.globalIndex j = 0 ∧ w.vr j = 0 ∧ w.vw j = 0 ∧ w.gatedWt j = 0 := by
  obtain ⟨-, ram, addr, vr, vw, rt⟩ := rows.padTail w j pad
  have zeroWord {n : ℕ} {bits : Fin n → F} (zero : ∀ k, bits k = 0) : bitsWord bits = 0 := by
    rw [bitsWord_eq fun k => Or.inl (zero k), bitsNat_zero zero]
    rfl
  refine ⟨zeroWord rt, ?_, zeroWord vr, zeroWord vw, ?_⟩
  · simp only [globalIndex, StepWitness.addr, StepWitness.isRam, zeroWord addr, ram, zero_mul,
      add_zero]
  · simp only [gatedWt, StepWitness.pad, pad, sub_self, zero_mul]

/-- Rows O8, copy `c`: the running read product after the first `k` slots. -/
theorem OpRows.readProducts (valid : p.FieldValid) (rows : w.OpRows) (c : Fin 3) :
    ∀ k ≤ p.bOps, w.opsProductAfter 0 c k = w.startProduct (6 + c.val) *
      (opsFactors p (w.eta c) (w.cIn 2).val (w.records.ops.take k)).1
  | 0, _ => by simp [opsProductAfter, opsFactors]
  | k + 1, hk => by
    have hk' : k < p.bOps := hk
    have previous := OpRows.readProducts valid rows c k (by omega)
    have split : w.records.ops.take (k + 1) =
        w.records.ops.take k ++ [(w.ops ⟨k, hk'⟩).decode] := by
      rw [records_ops, take_succ_ofFn _ hk']
    rw [rows.readProduct ⟨k, hk'⟩ c, previous, split, opsFactors_append, mul_assoc]
    congr 2
    rcases (rows.slotBits w ⟨k, hk'⟩).1 with zero | one
    · have inactive : (w.ops ⟨k, hk'⟩).decode.pad = false := by
        simp [OpSlotBits.decode, zero, toBool, modulus_ne_one]
      rw [inactive, ite_eq_right (by simp), fingerprintF_eq, rows.rt_val w valid,
        rows.globalIndex_val w valid, rows.vr_val w]
      rfl
    · have padded : (w.ops ⟨k, hk'⟩).decode.pad = true := by simp [OpSlotBits.decode, one, toBool]
      obtain ⟨rt, g, vr, -, -⟩ := rows.padFields w ⟨k, hk'⟩ one
      rw [padded, ite_eq_left rfl, rt, g, vr, fingerprintF_pad]

/-- Rows O9, copy `c`: the running write product after the first `k` slots. -/
theorem OpRows.writeProducts (valid : p.FieldValid) (rows : w.OpRows)
    (tsRange : (w.cIn 2).val < 2 ^ p.wTs) (c : Fin 3) :
    ∀ k ≤ p.bOps, w.opsProductAfter 1 c k = w.startProduct (9 + c.val) *
      (opsFactors p (w.eta c) (w.cIn 2).val (w.records.ops.take k)).2
  | 0, _ => by simp [opsProductAfter, opsFactors]
  | k + 1, hk => by
    have hk' : k < p.bOps := hk
    have previous := OpRows.writeProducts valid rows tsRange c k (by omega)
    have split : w.records.ops.take (k + 1) =
        w.records.ops.take k ++ [(w.ops ⟨k, hk'⟩).decode] := by
      rw [records_ops, take_succ_ofFn _ hk']
    rw [rows.writeProduct ⟨k, hk'⟩ c, previous, split, opsFactors_append, mul_assoc]
    congr 2
    rcases (rows.slotBits w ⟨k, hk'⟩).1 with zero | one
    · have inactive : (w.ops ⟨k, hk'⟩).decode.pad = false := by
        simp [OpSlotBits.decode, zero, toBool, modulus_ne_one]
      have stamp : w.gatedWt ⟨k, hk'⟩ = w.wt ⟨k, hk'⟩ := by
        simp only [gatedWt, StepWitness.pad, zero, sub_zero, one_mul]
      rw [inactive, ite_eq_right (by simp), stamp, fingerprintF_eq,
        rows.wt_val w valid ⟨k, hk'⟩ zero tsRange, rows.globalIndex_val w valid, rows.vw_val w]
      rfl
    · have padded : (w.ops ⟨k, hk'⟩).decode.pad = true := by simp [OpSlotBits.decode, one, toBool]
      obtain ⟨-, g, -, vw, stamp⟩ := rows.padFields w ⟨k, hk'⟩ one
      rw [padded, ite_eq_left rfl, stamp, g, vw, fingerprintF_pad]

theorem scanBits {slot : ScanSlotBits p} (all : ∀ x ∈ slot.lane, IsBit x) :
    (∀ k, IsBit (slot.value k)) ∧ (∀ k, IsBit (slot.stamp k)) := by
  simp only [ScanSlotBits.lane, List.mem_append, List.mem_ofFn] at all
  exact ⟨fun k => all _ (Or.inl ⟨k, rfl⟩), fun k => all _ (Or.inr ⟨k, rfl⟩)⟩

theorem scanValue_val {slot : ScanSlotBits p} (all : ∀ x ∈ slot.lane, IsBit x) :
    (bitsWord slot.value).val = slot.decode.value :=
  bitsWord_val (scanBits all).1 (by norm_num)

theorem scanStamp_val (valid : p.FieldValid) {slot : ScanSlotBits p} (all : ∀ x ∈ slot.lane, IsBit x) :
    (bitsWord slot.stamp).val = slot.decode.stamp :=
  bitsWord_val (scanBits all).2 (by have := valid.fieldEncoding; omega)

theorem RowsHold.scanIndex_val (valid : p.FieldValid) (rows : w.RowsHold zIn)
    (reach : Reach p w.inCarry) (j : Fin p.bScan) :
    (w.scanIndex j).val = w.idxEff.val * p.bScan + j := by
  have idxLt := rows.idxEff_lt w valid reach
  have cover := valid.exactCover
  have below := valid.belowModulus
  have bound : w.idxEff.val * p.bScan + j < fieldModulus := by
    have : w.idxEff.val * p.bScan + j < p.n * p.bScan := by
      calc w.idxEff.val * p.bScan + j < w.idxEff.val * p.bScan + p.bScan := by omega
        _ = (w.idxEff.val + 1) * p.bScan := by ring
        _ ≤ p.n * p.bScan := Nat.mul_le_mul_right _ idxLt
    omega
  rw [scanIndex, ← natWord_of_val w.idxEff, ← natWord_mul, ← natWord_add, natWord_val bound,
    natWord_of_val]

theorem take_scans (slots : Fin p.bScan → ScanSlotBits p) {k : ℕ} (hk : k < p.bScan) :
    (List.ofFn fun j => (slots j).decode).take (k + 1) =
      (List.ofFn fun j => (slots j).decode).take k ++ [(slots ⟨k, hk⟩).decode] :=
  take_succ_ofFn _ hk

theorem take_scans_length (slots : Fin p.bScan → ScanSlotBits p) {k : ℕ}
    (hk : k ≤ p.bScan) : ((List.ofFn fun j => (slots j).decode).take k).length = k := by
  simp [hk]

/-- Row S2, copy `c`: the running IS product after the first `k` scan slots. -/
theorem RowsHold.initialProducts (valid : p.FieldValid) (rows : w.RowsHold zIn)
    (reach : Reach p w.inCarry) (c : Fin 3) :
    ∀ k ≤ p.bScan, w.scanProductAfter 0 c k = w.startProduct (12 + c.val) *
      scanFactor p (w.eta c) (w.idxEff.val * p.bScan) (w.records.initialScan.take k)
  | 0, _ => by simp [scanProductAfter, scanFactor]
  | k + 1, hk => by
    have hk' : k < p.bScan := hk
    have previous := RowsHold.initialProducts valid rows reach c k (by omega)
    have all := rows.initialBits ⟨k, hk'⟩
    rw [rows.initialProduct ⟨k, hk'⟩ c, previous]
    simp only [records]
    rw [take_scans _ hk', scanFactor_append, take_scans_length _ (by omega), mul_assoc,
      fingerprintF_eq, scanStamp_val valid all, scanValue_val all,
      rows.scanIndex_val w valid reach]

/-- Row S3, copy `c`: the running FS product after the first `k` scan slots. -/
theorem RowsHold.finalProducts (valid : p.FieldValid) (rows : w.RowsHold zIn)
    (reach : Reach p w.inCarry) (c : Fin 3) :
    ∀ k ≤ p.bScan, w.scanProductAfter 1 c k = w.startProduct (15 + c.val) *
      scanFactor p (w.eta c) (w.idxEff.val * p.bScan) (w.records.finalScan.take k)
  | 0, _ => by simp [scanProductAfter, scanFactor]
  | k + 1, hk => by
    have hk' : k < p.bScan := hk
    have previous := RowsHold.finalProducts valid rows reach c k (by omega)
    have all := rows.finalBits ⟨k, hk'⟩
    rw [rows.finalProduct ⟨k, hk'⟩ c, previous]
    simp only [records]
    rw [take_scans _ hk', scanFactor_append, take_scans_length _ (by omega), mul_assoc,
      fingerprintF_eq, scanStamp_val valid all, scanValue_val all,
      rows.scanIndex_val w valid reach]

end StepWitness

/-- A chain row over field bits is the model's chain hash over their packing. -/
theorem chainLink_eq (lane : Lane) (index : F) (previous : Digest) {bits : List F}
    (allBits : ∀ x ∈ bits, IsBit x) :
    chainLink lane index previous (packWords bits) =
      hash (.chain lane index.val previous (pack (bits.map toBool))) := by
  rw [packWords_eq allBits, chainLink, digestOfBlocks, hash, blocks, natWord_of_val]

namespace StepWitness

variable {p : Geometry} {a : AppShape} (w : StepWitness p a)

theorem OpRows.opsLaneBits_bits (rows : w.OpRows) : ∀ x ∈ w.opsLaneBits, IsBit x := by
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

end StepWitness

end ProtogaLattice.Exec.Memory
