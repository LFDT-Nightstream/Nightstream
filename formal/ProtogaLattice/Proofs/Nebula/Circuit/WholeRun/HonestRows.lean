import ProtogaLattice.Proofs.Nebula.Circuit.WholeRun.HonestWitness

/-!
# The honest whole-run witness satisfies the operation rows

Decision record: `paper/decisions/DR-037-whole-run-memory.md`, plan item 1. Ported from SuperNeo
at `4630ccf`, `formal/nightstream-fprime/NightstreamFPrime/Lifecycle/Nebula/HonestRows.lean` and
`HonestStep.lean` (Apache-2.0; see `NOTICE`). The rows are stated for a call on a run carry: the
entry timestamp, the challenge and the start products are the open arm's (`RunHonest.opened`), and
DR-033's three copies each have their own running products over `F`.

Owns the operation rows of `RunHonest.witness` (`RunHonest.witness_opRows`), the decoding of its
slots (`RunHonest.witness_records`), its ops lane (`RunHonest.opsLaneBits_eq`), and the carry words
that the step's other rows read (`RunHonest.stepCarry_eta` and the others).
-/

namespace ProtogaLattice.Exec.Memory.WholeRun.RunHonest

open ProtogaLattice.Protocols.Memory
open ProtogaLattice.Protocols.Memory.WholeRun (Call openArm OpsRows)
open Fin.CommRing

variable {p : Geometry} {c : RunCarry} {σ : Type} {call : Call σ Digest}

/-! ### Carry words by field -/

theorem stepCarry_ts (d : RunCarry) : stepCarry d ⟨2, by decide⟩ = natWord d.ts := rfl

theorem stepCarry_eta (d : RunCarry) (i : Fin 3) : stepCarry d ⟨3 + i.val, by omega⟩ = d.eta i := by
  fin_cases i <;> rfl

theorem stepCarry_products (d : RunCarry) (i : Fin 3) :
    stepCarry d ⟨6 + i.val, by omega⟩ = d.read i ∧ stepCarry d ⟨9 + i.val, by omega⟩ = d.write i := by
  fin_cases i <;> exact ⟨rfl, rfl⟩

theorem stepCarry_proposed (d : RunCarry) (i : Fin 8) :
    stepCarry d ⟨18 + i.val, by omega⟩ =
      if h : i.val < 4 then d.proposed.1 ⟨i.val, h⟩ else d.proposed.2 ⟨i.val - 4, by omega⟩ := by
  fin_cases i <;> rfl

theorem stepCarry_proposedFinal (d : RunCarry) (i : Fin 4) :
    stepCarry d ⟨22 + i.val, by omega⟩ = d.proposed.2 i := by
  fin_cases i <;> rfl

theorem stepCarry_seenOps (d : RunCarry) (i : Fin 4) :
    stepCarry d ⟨26 + i.val, by omega⟩ = d.seenOps i := by
  fin_cases i <;> rfl

theorem stepCarry_segment (d : RunCarry) : stepCarry d ⟨0, by decide⟩ = natWord d.segment := rfl

theorem stepCarry_opening (d : RunCarry) (i : Fin 4) :
    stepCarry d ⟨38 + i.val, by omega⟩ = d.opening i := by
  fin_cases i <;> rfl

/-! ### The open arm and the step -/

theorem opened_ts : (opened p c call).ts = c.ts := by
  unfold opened openArm
  split <;> rfl

theorem opened_idx : (opened p c call).idx = c.idx :=
  Protocols.Memory.WholeRun.openArm_idx _ _ _

theorem opened_continue (positive : c.idx ≠ 0) : opened p c call = c :=
  Protocols.Memory.WholeRun.openArm_of_ne positive _

theorem stepped_idx : (stepped p c call).idx = c.idx + 1 := by
  show (opened p c call).idx + 1 = _
  rw [opened_idx]

theorem stepped_ts : (stepped p c call).ts = c.ts + activeLength call.ops := by
  show (opened p c call).ts + activeLength call.ops = _
  rw [opened_ts]

theorem stepped_segment : (stepped p c call).segment = c.segment := by
  show (opened p c call).segment = _
  unfold opened openArm
  split <;> rfl

theorem stepped_opening : (stepped p c call).opening = c.opening := by
  show (opened p c call).opening = _
  unfold opened openArm
  split <;> rfl

/-! ### Operation slots -/

variable {a : AppShape} (appIn appOut : Fin a.width → F) (aux : Fin a.aux → F)

local notation "W" => witness p c call appIn appOut aux

theorem witness_cIn {k : ℕ} (h : k < 42) : (W).cIn k = stepCarry c ⟨k, h⟩ :=
  StepWitness.cIn_eq _ h

theorem witness_cOut {k : ℕ} (h : k < 42) : (W).cOut k = stepCarry (stepped p c call) ⟨k, h⟩ :=
  StepWitness.cOut_eq _ h

theorem opSlot_mem (rows : OpsRows p c.ts call.ops) (j : Fin p.bOps) : opSlot call j ∈ call.ops := by
  have length := rows.length
  unfold opSlot
  rw [List.getD_eq_getElem _ _ (by rw [length]; exact j.isLt)]
  exact List.getElem_mem _

theorem take_succ_ops (rows : OpsRows p c.ts call.ops) {k : ℕ} (hk : k < p.bOps) :
    call.ops.take (k + 1) = call.ops.take k ++ [opSlot call k] := by
  have length := rows.length
  rw [List.take_add_one, opSlot, List.getD_eq_getElem _ _ (by omega),
    List.getElem?_eq_getElem (by omega)]
  rfl

/-- The active operations of a concatenation. -/
theorem activeOps_append_all (ts : ℕ) (l₁ l₂ : List OpSlot) :
    activeOps ts (l₁ ++ l₂) = activeOps ts l₁ ++ activeOps (ts + activeLength l₁) l₂ := by
  induction l₁ generalizing ts with
  | nil => simp [activeOps, activeLength]
  | cons s l₁ ih =>
    cases h : s.port with
    | none => simp only [List.cons_append, activeOps, h, ih, activeLength, List.filterMap_cons]
    | some a =>
      simp only [List.cons_append, activeOps, h, ih, activeLength, List.filterMap_cons,
        List.length_cons]
      rw [show ts + 1 + (List.filterMap OpSlot.port l₁).length =
        ts + ((List.filterMap OpSlot.port l₁).length + 1) by omega]

theorem activeLength_take_le (l : List OpSlot) (k : ℕ) : activeLength (l.take k) ≤ activeLength l :=
  ((List.take_sublist k l).filterMap _).length_le

/-- Row O2: the active count before slot `k`. -/
theorem cntBefore_val (rows : OpsRows p c.ts call.ops) : ∀ k ≤ p.bOps,
    (W).cntBefore k = natWord (activeLength (call.ops.take k))
  | 0, _ => by simp [StepWitness.cntBefore, activeLength, natWord_zero]
  | k + 1, hk => by
    have previous := cntBefore_val rows k (by omega)
    unfold StepWitness.cntBefore at previous ⊢
    rw [StepWitness.take_succ_ofFn _ hk, List.sum_append, previous, take_succ_ops rows hk,
      activeLength_append, natWord_add, List.sum_singleton]
    congr 1
    show 1 - bitWord (opSlot call k).pad = natWord (if (opSlot call k).pad then 0 else 1)
    cases (opSlot call k).pad
    · simp [bitWord]; rfl
    · simp [bitWord]; rfl

theorem readKeeps_row (rows : OpsRows p c.ts call.ops) (j : Fin p.bOps) :
    (1 - (W).isWrite j) * ((W).vw j - (W).vr j) = 0 := by
  show (1 - bitWord (opSlot call j).isWrite) *
    (bitsWord (natBits 32 (opSlot call j).vw) - bitsWord (natBits 32 (opSlot call j).vr)) = 0
  have slot := rows.slots _ (opSlot_mem rows j)
  cases h : (opSlot call j).isWrite
  · rw [slot.readKeeps h, sub_self, mul_zero]
  · simp [bitWord]

theorem noRomWrite_row (rows : OpsRows p c.ts call.ops) (j : Fin p.bOps) :
    (W).isWrite j * (1 - (W).isRam j) = 0 := by
  show bitWord (opSlot call j).isWrite * (1 - bitWord (opSlot call j).isRam) = 0
  have slot := rows.slots _ (opSlot_mem rows j)
  cases h : (opSlot call j).isWrite
  · simp [bitWord]
  · rw [slot.noRomWrite h]
    simp [bitWord]

theorem ramRange_row (rows : OpsRows p c.ts call.ops) (j : Fin p.bOps) (k : Fin p.addrWidth)
    (high : p.μ ≤ k.val) : (W).isRam j * ((W).ops j).addr k = 0 := by
  show bitWord (opSlot call j).isRam * natBits p.addrWidth (opSlot call j).addr k = 0
  have slot := rows.slots _ (opSlot_mem rows j)
  cases h : (opSlot call j).isRam
  · simp [bitWord]
  · have below : (opSlot call j).addr < 2 ^ k.val :=
      lt_of_lt_of_le (slot.ramRange h) (Nat.pow_le_pow_right (by norm_num) high)
    simp [natBits, Nat.testBit_lt_two_pow below, bitWord]

theorem romRange_row (rows : OpsRows p c.ts call.ops) (j : Fin p.bOps) (k : Fin p.addrWidth)
    (high : p.r ≤ k.val) : (1 - (W).isRam j) * ((W).ops j).addr k = 0 := by
  show (1 - bitWord (opSlot call j).isRam) * natBits p.addrWidth (opSlot call j).addr k = 0
  have slot := rows.slots _ (opSlot_mem rows j)
  cases h : (opSlot call j).isRam
  · have below : (opSlot call j).addr < 2 ^ k.val :=
      lt_of_lt_of_le (slot.romRange h) (Nat.pow_le_pow_right (by norm_num) high)
    simp [natBits, Nat.testBit_lt_two_pow below, bitWord]
  · simp [bitWord]

theorem padSlot_tail (p : Geometry) : ∀ b ∈ (OpSlot.padSlot.bits p).tail, b = false := by
  intro b member
  simp only [OpSlot.padSlot, OpSlot.bits, bitsLE, Nat.zero_testBit, List.cons_append,
    List.tail_cons, List.mem_cons, List.mem_append, List.mem_map, List.mem_range] at member
  aesop

theorem padZero_row (rows : OpsRows p c.ts call.ops) (j : Fin p.bOps) :
    ∀ x ∈ ((W).ops j).lane.tail, (W).pad j * x = 0 := by
  intro x member
  change x ∈ (encodeOp p (opSlot call j) (diff c call j)).lane.tail at member
  show bitWord (opSlot call j).pad * x = 0
  have slot := rows.slots _ (opSlot_mem rows j)
  cases h : (opSlot call j).pad
  · simp [bitWord]
  · rw [lane_encodeOp, slot.padZero h, ← List.map_tail] at member
    obtain ⟨b, inTail, rfl⟩ := List.mem_map.mp member
    rw [padSlot_tail p b inTail]
    simp [bitWord]

theorem fresh_row (rows : OpsRows p c.ts call.ops) (j : Fin p.bOps) :
    (1 - (W).pad j) * ((W).wt j - (W).rt j - 1 - (W).diff j) = 0 := by
  show (1 - bitWord (opSlot call j).pad) * ((W).cIn 2 + (W).cntBefore (j.val + 1) -
    bitsWord (natBits p.wTs (opSlot call j).rt) - 1 - bitsWord (natBits p.wTs (diff c call j))) = 0
  cases hpad : (opSlot call j).pad
  · have fits := rows.fit _ (opSlot_mem rows j)
    have member : (⟨⟨(opSlot call j).isWrite, (opSlot call j).isRam, (opSlot call j).addr,
        (opSlot call j).vr, (opSlot call j).vw⟩, (opSlot call j).rt,
        c.ts + activeLength (call.ops.take j) + 1⟩ : MemOp) ∈ activeOps c.ts call.ops := by
      have split := activeOps_append_all c.ts (call.ops.take (j.val + 1))
        (call.ops.drop (j.val + 1))
      rw [List.take_append_drop] at split
      rw [split]
      apply List.mem_append_left
      rw [take_succ_ops rows j.isLt, activeOps_append]
      apply List.mem_append_right
      simp [OpSlot.port, hpad]
    have before := rows.fresh _ member
    simp only at before
    have step : activeLength (call.ops.take (j.val + 1)) = activeLength (call.ops.take j) + 1 := by
      rw [take_succ_ops rows j.isLt, activeLength_append, hpad]
      simp
    have stamp : writeStamp c call j = c.ts + activeLength (call.ops.take j) + 1 := by
      unfold writeStamp
      rw [step]
      omega
    have whole : activeLength (call.ops.take (j.val + 1)) ≤ activeLength call.ops :=
      activeLength_take_le _ _
    have boundary := rows.boundary
    have diffSmall : diff c call j < 2 ^ p.wTs := by
      unfold diff
      omega
    have sum : natWord c.ts + natWord (activeLength (call.ops.take (j.val + 1))) =
        natWord (opSlot call j).rt + 1 + natWord (diff c call j) := by
      rw [← natWord_add, ← natWord_one, ← natWord_add, ← natWord_add]
      congr 1
      unfold diff
      omega
    rw [witness_cIn appIn appOut aux (by decide), stepCarry_ts,
      cntBefore_val appIn appOut aux rows (j.val + 1) j.isLt, bitsWord_natBits fits.2.2.2,
      bitsWord_natBits diffSmall, sum]
    ring
  · simp [bitWord]

/-! ### Running products -/

theorem isOpen_open (h : c.idx = 0) : (W).isOpen = 1 := by
  show bitWord (decide (c.idx = 0)) = 1
  simp [h, bitWord]

theorem isOpen_continue (h : c.idx ≠ 0) : (W).isOpen = 0 := by
  show bitWord (decide (c.idx = 0)) = 0
  simp [h, bitWord]

/-- Copy `copy` of the products at the start of the step is the open arm's. -/
theorem startProducts (copy : Fin 3) :
    (W).startProduct (6 + copy.val) = (opened p c call).read copy ∧
      (W).startProduct (9 + copy.val) = (opened p c call).write copy := by
  by_cases h : c.idx = 0
  · simp only [StepWitness.startProduct_open _ _ (isOpen_open appIn appOut aux h), opened, openArm,
      ite_eq_left h]
    exact ⟨rfl, rfl⟩
  · simp only [StepWitness.startProduct_continue _ _ (isOpen_continue appIn appOut aux h), opened,
      openArm, ite_eq_right h]
    fin_cases copy <;> exact ⟨rfl, rfl⟩

theorem opsProductAfter_val (copy : Fin 3) : ∀ k ≤ p.bOps,
    (W).opsProductAfter 0 copy k = (opsAfter p c call copy k).1 ∧
      (W).opsProductAfter 1 copy k = (opsAfter p c call copy k).2
  | 0, _ => by
    simp only [StepWitness.opsProductAfter, ↓reduceIte, opsAfter, List.take_zero, opsFactors,
      mul_one, mul_zero, add_zero, Nat.reduceAdd]
    exact ⟨(startProducts appIn appOut aux copy).1, (startProducts appIn appOut aux copy).2⟩
  | k + 1, hk => by
    simp only [StepWitness.opsProductAfter, Nat.add_one_ne_zero, ↓reduceIte,
      Nat.add_sub_cancel, dite_eq_left (show k < p.bOps by omega)]
    fin_cases copy <;> exact ⟨rfl, rfl⟩

theorem eta_copy (copy : Fin 3) : (W).eta copy = (opened p c call).eta copy := by
  fin_cases copy <;> rfl

theorem natWord_val_small {n k : ℕ} (small : n < 2 ^ k) (width : k ≤ 63) : (natWord n).val = n :=
  natWord_val (lt_trans small (two_pow_lt_modulus width))

theorem globalIndex_val (valid : p.FieldValid) (rows : OpsRows p c.ts call.ops) (j : Fin p.bOps) :
    ((W).globalIndex j).val = PortAccess.globalIndex p
      ⟨(opSlot call j).isWrite, (opSlot call j).isRam, (opSlot call j).addr, (opSlot call j).vr,
        (opSlot call j).vw⟩ := by
  have fits := rows.fit _ (opSlot_mem rows j)
  show (bitsWord (natBits p.addrWidth (opSlot call j).addr) + bitWord (opSlot call j).isRam *
    natWord p.romSize).val = _
  rw [bitsWord_natBits fits.1]
  have cells := valid.belowModulus
  have addr := fits.1
  unfold Geometry.cells Geometry.ramSize at cells
  have slot := rows.slots _ (opSlot_mem rows j)
  have ramPos : 0 < 2 ^ p.μ := Nat.two_pow_pos _
  cases h : (opSlot call j).isRam
  · have small := slot.romRange h
    simp only [bitWord, Bool.false_eq_true, ite_false, zero_mul, add_zero, PortAccess.globalIndex]
    exact natWord_val (by omega)
  · have small := slot.ramRange h
    unfold Geometry.ramSize at small
    simp only [bitWord, ite_true, one_mul, PortAccess.globalIndex, ← natWord_add]
    rw [natWord_val (by omega)]
    omega

/-- A pad slot's fields in the honest witness are zero. -/
theorem padFields (rows : OpsRows p c.ts call.ops) (j : Fin p.bOps)
    (pad : (opSlot call j).pad = true) :
    (W).rt j = 0 ∧ (W).globalIndex j = 0 ∧ (W).vr j = 0 ∧ (W).vw j = 0 ∧ (W).gatedWt j = 0 := by
  have slot := (rows.slots _ (opSlot_mem rows j)).padZero pad
  have zero (n : ℕ) : bitsWord (natBits n 0) = 0 := by
    rw [bitsWord_natBits (Nat.two_pow_pos n)]
    rfl
  refine ⟨?_, ?_, ?_, ?_, ?_⟩
  · show bitsWord (natBits p.wTs (opSlot call j).rt) = 0
    rw [slot]
    exact zero _
  · show bitsWord (natBits p.addrWidth (opSlot call j).addr) + bitWord (opSlot call j).isRam *
      natWord p.romSize = 0
    rw [slot]
    simp only [OpSlot.padSlot, zero, bitWord, Bool.false_eq_true, ite_false, zero_mul, add_zero]
  · show bitsWord (natBits 32 (opSlot call j).vr) = 0
    rw [slot]
    exact zero _
  · show bitsWord (natBits 32 (opSlot call j).vw) = 0
    rw [slot]
    exact zero _
  · show (1 - bitWord (opSlot call j).pad) * _ = 0
    simp [pad, bitWord]

theorem readProduct_row (valid : p.FieldValid) (rows : OpsRows p c.ts call.ops) (j : Fin p.bOps)
    (copy : Fin 3) :
    (W).opsProductAfter 0 copy (j.val + 1) =
      (W).opsProductAfter 0 copy j.val *
        fingerprintF p ((W).eta copy) ((W).rt j) ((W).globalIndex j) ((W).vr j) := by
  have fits := rows.fit _ (opSlot_mem rows j)
  have factor : fingerprintF p ((opened p c call).eta copy) ((W).rt j) ((W).globalIndex j)
      ((W).vr j) =
      if (opSlot call j).pad then fingerprint p ((opened p c call).eta copy) padTuple
      else fingerprint p ((opened p c call).eta copy) ((opSlot call j).rt,
        PortAccess.globalIndex p ⟨(opSlot call j).isWrite, (opSlot call j).isRam,
          (opSlot call j).addr, (opSlot call j).vr, (opSlot call j).vw⟩, (opSlot call j).vr) := by
    cases hpad : (opSlot call j).pad
    · rw [ite_eq_right (by simp), fingerprintF_eq, globalIndex_val appIn appOut aux valid rows j]
      show fingerprint p _ ((bitsWord (natBits p.wTs (opSlot call j).rt)).val, _,
        (bitsWord (natBits 32 (opSlot call j).vr)).val) = _
      rw [bitsWord_natBits fits.2.2.2, bitsWord_natBits fits.2.1,
        natWord_val_small fits.2.2.2 (by have := valid.fieldEncoding; omega),
        natWord_val_small fits.2.1 (by norm_num)]
    · obtain ⟨rt, g, vr, -, -⟩ := padFields appIn appOut aux rows j hpad
      rw [ite_eq_left rfl, rt, g, vr, fingerprintF_pad]
  rw [(opsProductAfter_val appIn appOut aux copy (j.val + 1) j.isLt).1,
    (opsProductAfter_val appIn appOut aux copy j.val j.isLt.le).1, eta_copy appIn appOut aux copy,
    factor]
  simp only [opsAfter]
  rw [take_succ_ops rows j.isLt, opsFactors_append, mul_assoc]

theorem writeProduct_row (valid : p.FieldValid) (rows : OpsRows p c.ts call.ops) (j : Fin p.bOps)
    (copy : Fin 3) :
    (W).opsProductAfter 1 copy (j.val + 1) =
      (W).opsProductAfter 1 copy j.val *
        fingerprintF p ((W).eta copy) ((W).gatedWt j) ((W).globalIndex j) ((W).vw j) := by
  have fits := rows.fit _ (opSlot_mem rows j)
  have factor : fingerprintF p ((opened p c call).eta copy) ((W).gatedWt j) ((W).globalIndex j)
      ((W).vw j) =
      if (opSlot call j).pad then fingerprint p ((opened p c call).eta copy) padTuple
      else fingerprint p ((opened p c call).eta copy)
        (c.ts + activeLength (call.ops.take j) + 1,
          PortAccess.globalIndex p ⟨(opSlot call j).isWrite, (opSlot call j).isRam,
            (opSlot call j).addr, (opSlot call j).vr, (opSlot call j).vw⟩, (opSlot call j).vw) := by
    cases hpad : (opSlot call j).pad
    · have boundary := rows.boundary
      have whole : activeLength (call.ops.take (j.val + 1)) ≤ activeLength call.ops :=
        activeLength_take_le _ _
      have step : activeLength (call.ops.take (j.val + 1)) =
          activeLength (call.ops.take j) + 1 := by
        rw [take_succ_ops rows j.isLt, activeLength_append, hpad]
        simp
      have stamp : (W).gatedWt j = (W).cIn 2 + (W).cntBefore (j.val + 1) := by
        show (1 - bitWord (opSlot call j).pad) * _ = _
        simp [hpad, bitWord]
        rfl
      rw [ite_eq_right (by simp), stamp, fingerprintF_eq,
        globalIndex_val appIn appOut aux valid rows j]
      show fingerprint p _ (_, _, (bitsWord (natBits 32 (opSlot call j).vw)).val) = _
      rw [bitsWord_natBits fits.2.2.1, natWord_val_small fits.2.2.1 (by norm_num),
        witness_cIn appIn appOut aux (by decide), stepCarry_ts,
        cntBefore_val appIn appOut aux rows (j.val + 1) j.isLt, ← natWord_add, step,
        natWord_val_small (k := p.wTs) (by omega) (by have := valid.fieldEncoding; omega),
        Nat.add_assoc]
    · obtain ⟨-, g, -, vw, stamp⟩ := padFields appIn appOut aux rows j hpad
      rw [ite_eq_left rfl, stamp, g, vw, fingerprintF_pad]
  rw [(opsProductAfter_val appIn appOut aux copy (j.val + 1) j.isLt).2,
    (opsProductAfter_val appIn appOut aux copy j.val j.isLt.le).2, eta_copy appIn appOut aux copy,
    factor]
  simp only [opsAfter]
  rw [take_succ_ops rows j.isLt, opsFactors_append, mul_assoc]

/-! ### Boundary rows -/

theorem tsOut_row (rows : OpsRows p c.ts call.ops) : (W).cOut 2 = (W).cIn 2 + (W).cntBefore p.bOps := by
  rw [witness_cOut appIn appOut aux (by decide), witness_cIn appIn appOut aux (by decide),
    stepCarry_ts, stepCarry_ts, cntBefore_val appIn appOut aux rows p.bOps le_rfl, stepped_ts,
    ← natWord_add, List.take_of_length_le rows.length.le]

theorem tsRange_row (rows : OpsRows p c.ts call.ops) : (W).cOut 2 = bitsWord (W).tsBits := by
  have small : (stepped p c call).ts < 2 ^ p.wTs := by
    rw [stepped_ts]
    exact rows.boundary
  rw [witness_cOut appIn appOut aux (by decide), stepCarry_ts]
  exact (bitsWord_natBits small).symm

theorem productsOut_row (rows : OpsRows p c.ts call.ops) (copy : Fin 3) :
    (W).cOut (6 + copy.val) = (W).opsProductAfter 0 copy p.bOps ∧
      (W).cOut (9 + copy.val) = (W).opsProductAfter 1 copy p.bOps := by
  obtain ⟨read, write⟩ := opsProductAfter_val appIn appOut aux copy p.bOps le_rfl
  rw [read, write, witness_cOut appIn appOut aux (by omega),
    witness_cOut appIn appOut aux (by omega), (stepCarry_products _ copy).1,
    (stepCarry_products _ copy).2]
  simp only [opsAfter, List.take_of_length_le rows.length.le]
  refine ⟨?_, ?_⟩
  · show ((opened p c call).read *
      (opsFactors p (opened p c call).eta (opened p c call).ts call.ops).1) copy = _
    rw [Pi.mul_apply, (opsFactors_apply _ _ _ _ copy).1, opened_ts]
  · show ((opened p c call).write *
      (opsFactors p (opened p c call).eta (opened p c call).ts call.ops).2) copy = _
    rw [Pi.mul_apply, (opsFactors_apply _ _ _ _ copy).2, opened_ts]

/-! ### The operation rows and the slots -/

/-- The operation rows hold on the honest witness of a call whose slots pass `OpsRows`. -/
theorem witness_opRows (valid : p.FieldValid) (rows : OpsRows p c.ts call.ops) : (W).OpRows where
  opsBits j := by
    show ∀ x ∈ (encodeOp p (opSlot call j) (diff c call j)).lane, IsBit x
    rw [lane_encodeOp]
    exact bitWord_bits
  diffBits _ _ := bitWord_isBit _
  tsBits _ := bitWord_isBit _
  readKeeps := readKeeps_row appIn appOut aux rows
  fresh := fresh_row appIn appOut aux rows
  noRomWrite := noRomWrite_row appIn appOut aux rows
  romRange := romRange_row appIn appOut aux rows
  ramRange := ramRange_row appIn appOut aux rows
  padZero := padZero_row appIn appOut aux rows
  readProduct := readProduct_row appIn appOut aux valid rows
  writeProduct := writeProduct_row appIn appOut aux valid rows
  tsOut := tsOut_row appIn appOut aux rows
  tsRange := tsRange_row appIn appOut aux rows

theorem ofFn_getD {α : Type} {n : ℕ} (l : List α) (d : α) (length : l.length = n) :
    List.ofFn (fun j : Fin n => l.getD j d) = l := by
  apply List.ext_getElem (by simp [length])
  intro k h₁ h₂
  simp only [List.getElem_ofFn, List.getD_eq_getElem _ _ h₂]

/-- The honest slots of the call decode to its slots. -/
theorem witness_records (rows : OpsRows p c.ts call.ops) :
    (List.ofFn fun j => ((W).ops j).decode) = call.ops := by
  have decode (j : Fin p.bOps) : ((W).ops j).decode = call.ops.getD j OpSlot.padSlot :=
    decode_encodeOp (rows.fit _ (opSlot_mem rows j)) _
  simp only [decode]
  exact ofFn_getD call.ops OpSlot.padSlot rows.length

theorem opsLaneBits_eq (rows : OpsRows p c.ts call.ops) :
    (W).opsLaneBits = (opsLane p call.ops).map bitWord := by
  show (List.ofFn fun j : Fin p.bOps => (encodeOp p (opSlot call j) (diff c call j)).lane).flatten = _
  conv_rhs => rw [← ofFn_getD call.ops OpSlot.padSlot rows.length]
  simp only [lane_encodeOp, opsLane, List.flatMap, List.map_flatten, List.map_ofFn,
    Function.comp_def, opSlot]

end ProtogaLattice.Exec.Memory.WholeRun.RunHonest
