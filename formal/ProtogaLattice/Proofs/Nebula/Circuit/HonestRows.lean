import ProtogaLattice.Proofs.Nebula.Circuit.HonestWitness

/-!
# The honest witness satisfies the memory step's polynomial rows

Decision records: `paper/decisions/DR-029-starstream-prover.md`, unit S3, and
`paper/decisions/DR-033-superneo-configuration.md`, item 2. Ported from SuperNeo at
`4630ccf`, `formal/nightstream-fprime/NightstreamFPrime/Lifecycle/Nebula/HonestRows.lean`
(Apache-2.0; see `NOTICE`). Only the names and the imports differ, except as follows. The ring is
`Fin 3 → F` for DR-033's three copies. Each running product row, the products-out rows and the close
product row are stated for a copy `copy` over `F`, a pad slot's factors are the pad tuple's, and the
42-word carry's offsets replace SuperNeo's. SuperNeo's `Geometry.Valid` is
`Geometry.FieldValid`.

Owns the polynomial rows of the honest witness (completeness of the relation): for a reachable carry
and an invocation that `invoke` accepts, every row of `StepWitness.PolyRows` holds on
`Honest.witness`. It does not own the chains, the challenge transcript, the machine rows, or the
word list. -/

namespace ProtogaLattice.Exec.Memory.Honest

open ProtogaLattice.Protocols.Memory
open Fin.CommRing

variable {p : Geometry} {c : MemoryCarry} {σ : Type} {inv : Invocation σ Digest}

/-! ### Carries -/

theorem start_segIdx : (start p c inv).segIdx = c.segIdx := by
  unfold start
  split <;> rfl

theorem start_memRoot : (start p c inv).memRoot = c.memRoot := by
  unfold start
  split <;> rfl

theorem start_idx_lt (valid : p.FieldValid) (reach : Reach p c) : (start p c inv).idx < p.n := by
  unfold start
  split
  · exact valid.positive.2.2.1
  · next h => exact lt_of_le_of_ne reach.idx h

theorem stepped_ts : (stepped p c inv).ts = c.ts + activeCount inv.records := by
  show (start p c inv).ts + activeCount inv.records = _
  rw [start_ts]

theorem stepped_segIdx : (stepped p c inv).segIdx = c.segIdx := start_segIdx

theorem stepped_memRoot : (stepped p c inv).memRoot = c.memRoot := start_memRoot

theorem finished_idx : (finished p c inv).idx = (stepped p c inv).idx := by
  simp only [finished]
  split <;> rfl

theorem finished_ts : (finished p c inv).ts = (stepped p c inv).ts := by
  simp only [finished]
  split <;> rfl

theorem finished_eta : (finished p c inv).eta = (start p c inv).eta := by
  simp only [finished]
  split <;> rfl

theorem finished_products : (finished p c inv).products = (stepped p c inv).products := by
  simp only [finished]
  split <;> rfl

theorem finished_proposed : (finished p c inv).proposed = (start p c inv).proposed := by
  simp only [finished]
  split <;> rfl

theorem finished_seen : (finished p c inv).seen = (stepped p c inv).seen := by
  simp only [finished]
  split <;> rfl

theorem finished_segIdx : (finished p c inv).segIdx =
    c.segIdx + if (stepped p c inv).idx = p.n then 1 else 0 := by
  simp only [finished]
  split
  · next h => simp [stepped_segIdx]
  · next h => simp [stepped_segIdx]

theorem finished_memRoot : (finished p c inv).memRoot =
    if (stepped p c inv).idx = p.n then (start p c inv).proposed.2 else c.memRoot := by
  simp only [finished]
  split
  · next h => simp; rfl
  · next h => simp [stepped_memRoot]

/-- Every reachable carry is canonical. -/
theorem canonical (valid : p.FieldValid) (reach : Reach p c) : c.Canonical := by
  have := Geometry.sMax_small valid
  have := Geometry.n_lt valid
  have := Geometry.wTs_small valid
  have := reach.seg
  have := reach.idx
  have := reach.ts
  refine ⟨?_, ?_, ?_⟩ <;> unfold fieldModulus Params.v1Modulus at * <;> omega

/-! ### Witness words -/

variable {a : AppShape} (appIn appOut : Fin a.width → F) (aux : Fin a.aux → F)

theorem cIn_val {k : ℕ} (h : k < 42) : (witness p c inv appIn appOut aux).cIn k = carryVector c ⟨k, h⟩ :=
  StepWitness.cIn_eq _ h

theorem cOut_val {k : ℕ} (h : k < 42) :
    (witness p c inv appIn appOut aux).cOut k = carryVector (finished p c inv) ⟨k, h⟩ :=
  StepWitness.cOut_eq _ h

theorem openZero : ((witness p c inv appIn appOut aux).cIn 1 - natWord p.n) * (witness p c inv appIn appOut aux).isOpen = 0 := by
  rw [cIn_val appIn appOut aux (by decide)]
  show (natWord c.idx - natWord p.n) * bitWord (decide (c.idx = p.n)) = 0
  by_cases h : c.idx = p.n
  · rw [h, sub_self, zero_mul]
  · simp [h, bitWord]

/-- A difference of two canonical counters is zero only when they are equal. -/
theorem natWord_sub_ne {a b : ℕ} (ha : a < fieldModulus) (hb : b < fieldModulus)
    (ne : a ≠ b) : natWord a - natWord b ≠ 0 :=
  fun zero => ne (natWord_injective ha hb (sub_eq_zero.mp zero))

theorem openTest (valid : p.FieldValid) (reach : Reach p c) :
    ((witness p c inv appIn appOut aux).cIn 1 - natWord p.n) * (witness p c inv appIn appOut aux).openInverse =
      1 - (witness p c inv appIn appOut aux).isOpen := by
  rw [cIn_val appIn appOut aux (by decide)]
  show (natWord c.idx - natWord p.n) * fieldInverse (natWord c.idx - natWord p.n) =
    1 - bitWord (decide (c.idx = p.n))
  by_cases h : c.idx = p.n
  · simp [h, bitWord]
  · rw [mul_fieldInverse (natWord_sub_ne (canonical valid reach).2.1 (Geometry.n_lt valid) h)]
    simp [h, bitWord]

theorem segRange (accepted : Accepted p c inv) :
    (witness p c inv appIn appOut aux).isOpen * (natWord (p.sMax - 1) - (witness p c inv appIn appOut aux).cIn 0 -
      bitsWord (witness p c inv appIn appOut aux).segBits) = 0 := by
  rw [cIn_val appIn appOut aux (by decide)]
  show bitWord (decide (c.idx = p.n)) * (natWord (p.sMax - 1) - natWord c.segIdx -
    bitsWord (natBits p.segWidth (p.sMax - 1 - c.segIdx))) = 0
  by_cases h : c.idx = p.n
  · have below := accepted.segBelow h
    have width : p.sMax - 1 - c.segIdx < 2 ^ p.segWidth :=
      lt_of_le_of_lt (by omega) Nat.lt_log2_self
    have split : natWord (p.sMax - 1) = natWord c.segIdx + natWord (p.sMax - 1 - c.segIdx) := by
      rw [← natWord_add]
      congr 1
      omega
    rw [bitsWord_natBits width, split]
    ring
  · simp [h, bitWord]

theorem idxEff_row :
    (witness p c inv appIn appOut aux).idxEff = (1 - (witness p c inv appIn appOut aux).isOpen) * (witness p c inv appIn appOut aux).cIn 1 := by
  rw [cIn_val appIn appOut aux (by decide)]
  show natWord (start p c inv).idx = (1 - bitWord (decide (c.idx = p.n))) * natWord c.idx
  unfold start
  by_cases h : c.idx = p.n
  · simp [h, bitWord, openedCarry, natWord_zero]
  · simp [h, bitWord]


/-! ### Carry words by field -/

theorem carryVector_eta (d : MemoryCarry) (i : Fin 3) :
    carryVector d ⟨3 + i.val, by omega⟩ = d.eta i := by
  fin_cases i <;> rfl

theorem carryVector_products (d : MemoryCarry) (i : Fin 3) :
    carryVector d ⟨6 + i.val, by omega⟩ = d.products.read i ∧
      carryVector d ⟨9 + i.val, by omega⟩ = d.products.write i ∧
      carryVector d ⟨12 + i.val, by omega⟩ = d.products.initial i ∧
      carryVector d ⟨15 + i.val, by omega⟩ = d.products.final i := by
  fin_cases i <;> exact ⟨rfl, rfl, rfl, rfl⟩

theorem carryVector_proposed (d : MemoryCarry) (i : Fin 8) :
    carryVector d ⟨18 + i.val, by omega⟩ =
      if h : i.val < 4 then d.proposed.1 ⟨i.val, h⟩ else d.proposed.2 ⟨i.val - 4, by omega⟩ := by
  fin_cases i <;> rfl

theorem carryVector_proposedOps (d : MemoryCarry) (i : Fin 4) :
    carryVector d ⟨18 + i.val, by omega⟩ = d.proposed.1 i := by fin_cases i <;> rfl

theorem carryVector_proposedFinal (d : MemoryCarry) (i : Fin 4) :
    carryVector d ⟨22 + i.val, by omega⟩ = d.proposed.2 i := by fin_cases i <;> rfl

theorem carryVector_seenOps (d : MemoryCarry) (i : Fin 4) :
    carryVector d ⟨26 + i.val, by omega⟩ = d.seen.ops i := by fin_cases i <;> rfl

theorem carryVector_seenInitial (d : MemoryCarry) (i : Fin 4) :
    carryVector d ⟨30 + i.val, by omega⟩ = d.seen.initial i := by fin_cases i <;> rfl

theorem carryVector_seenFinal (d : MemoryCarry) (i : Fin 4) :
    carryVector d ⟨34 + i.val, by omega⟩ = d.seen.final i := by fin_cases i <;> rfl

theorem carryVector_memRoot (d : MemoryCarry) (i : Fin 4) :
    carryVector d ⟨38 + i.val, by omega⟩ = d.memRoot i := by fin_cases i <;> rfl

/-! ### Open-arm rows -/

theorem seenPrev_row (i : Fin 12) :
    (witness p c inv appIn appOut aux).seenPrev i = (witness p c inv appIn appOut aux).isOpen * headerWords p i +
      (1 - (witness p c inv appIn appOut aux).isOpen) * (witness p c inv appIn appOut aux).cIn (26 + i) := by
  rw [cIn_val appIn appOut aux (by omega)]
  show carryVector (start p c inv) ⟨26 + i.val, _⟩ = bitWord (decide (c.idx = p.n)) *
    headerWords p i + (1 - bitWord (decide (c.idx = p.n))) * carryVector c ⟨26 + i.val, _⟩
  unfold start
  by_cases h : c.idx = p.n
  · simp only [h, ite_true, decide_true, bitWord, one_mul, sub_self, zero_mul, add_zero]
    fin_cases i <;> rfl
  · simp [h, bitWord]

theorem proposed_row (i : Fin 8) :
    (witness p c inv appIn appOut aux).cOut (18 + i) = (witness p c inv appIn appOut aux).isOpen * (witness p c inv appIn appOut aux).proposal i +
      (1 - (witness p c inv appIn appOut aux).isOpen) * (witness p c inv appIn appOut aux).cIn (18 + i) := by
  rw [cIn_val appIn appOut aux (by omega), cOut_val appIn appOut aux (by omega), carryVector_proposed, carryVector_proposed,
    finished_proposed]
  show (if h : i.val < 4 then (start p c inv).proposed.1 ⟨i.val, h⟩
      else (start p c inv).proposed.2 ⟨i.val - 4, by omega⟩) =
    bitWord (decide (c.idx = p.n)) *
      (if h : i.val < 4 then inv.proposal.1 ⟨i.val, h⟩ else inv.proposal.2 ⟨i.val - 4, by omega⟩) +
    (1 - bitWord (decide (c.idx = p.n))) *
      (if h : i.val < 4 then c.proposed.1 ⟨i.val, h⟩ else c.proposed.2 ⟨i.val - 4, by omega⟩)
  unfold start
  by_cases h : c.idx = p.n
  · simp [h, bitWord, openedCarry]
  · simp [h, bitWord]

theorem eta_row (i : Fin 3) :
    (witness p c inv appIn appOut aux).cOut (3 + i) = (witness p c inv appIn appOut aux).isOpen * (witness p c inv appIn appOut aux).etaFresh i +
      (1 - (witness p c inv appIn appOut aux).isOpen) * (witness p c inv appIn appOut aux).cIn (3 + i) := by
  rw [cIn_val appIn appOut aux (by omega), cOut_val appIn appOut aux (by omega), carryVector_eta,
    carryVector_eta, finished_eta]
  show (start p c inv).eta i = bitWord (decide (c.idx = p.n)) * fresh p c inv i +
    (1 - bitWord (decide (c.idx = p.n))) * c.eta i
  unfold start
  by_cases h : c.idx = p.n
  · simp only [h, ite_true, decide_true, bitWord, one_mul, sub_self, zero_mul, add_zero]
    rfl
  · simp [h, bitWord]

/-! ### Operation slots -/

theorem carryVector_ts (d : MemoryCarry) : carryVector d ⟨2, by decide⟩ = natWord d.ts := rfl

theorem opSlot_mem (accepted : Accepted p c inv) (j : Fin p.bOps) :
    opSlot inv j ∈ inv.records.ops := by
  have length := accepted.rows.shaped.opsLength
  unfold opSlot
  rw [List.getD_eq_getElem _ _ (by rw [length]; exact j.isLt)]
  exact List.getElem_mem _

theorem take_succ_ops (accepted : Accepted p c inv) {k : ℕ} (hk : k < p.bOps) :
    inv.records.ops.take (k + 1) = inv.records.ops.take k ++ [opSlot inv k] := by
  have length := accepted.rows.shaped.opsLength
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
theorem cntBefore_val (accepted : Accepted p c inv) : ∀ k ≤ p.bOps,
    (witness p c inv appIn appOut aux).cntBefore k = natWord (activeLength (inv.records.ops.take k))
  | 0, _ => by simp [StepWitness.cntBefore, activeLength, natWord_zero]
  | k + 1, hk => by
    have previous := cntBefore_val accepted k (by omega)
    unfold StepWitness.cntBefore at previous ⊢
    rw [StepWitness.take_succ_ofFn _ hk, List.sum_append, previous, take_succ_ops accepted hk,
      activeLength_append, natWord_add, List.sum_singleton]
    congr 1
    show 1 - bitWord (opSlot inv k).pad = natWord (if (opSlot inv k).pad then 0 else 1)
    cases (opSlot inv k).pad
    · simp [bitWord]; rfl
    · simp [bitWord]; rfl

theorem readKeeps_row (accepted : Accepted p c inv) (j : Fin p.bOps) :
    (1 - (witness p c inv appIn appOut aux).isWrite j) *
      ((witness p c inv appIn appOut aux).vw j - (witness p c inv appIn appOut aux).vr j) = 0 := by
  show (1 - bitWord (opSlot inv j).isWrite) *
    (bitsWord (natBits 32 (opSlot inv j).vw) - bitsWord (natBits 32 (opSlot inv j).vr)) = 0
  have rows := accepted.rows.slots _ (opSlot_mem accepted j)
  cases h : (opSlot inv j).isWrite
  · rw [rows.readKeeps h, sub_self, mul_zero]
  · simp [bitWord]

theorem noRomWrite_row (accepted : Accepted p c inv) (j : Fin p.bOps) :
    (witness p c inv appIn appOut aux).isWrite j * (1 - (witness p c inv appIn appOut aux).isRam j) = 0 := by
  show bitWord (opSlot inv j).isWrite * (1 - bitWord (opSlot inv j).isRam) = 0
  have rows := accepted.rows.slots _ (opSlot_mem accepted j)
  cases h : (opSlot inv j).isWrite
  · simp [bitWord]
  · rw [rows.noRomWrite h]
    simp [bitWord]

theorem ramRange_row (accepted : Accepted p c inv) (j : Fin p.bOps) (k : Fin p.addrWidth)
    (high : p.μ ≤ k.val) :
    (witness p c inv appIn appOut aux).isRam j * ((witness p c inv appIn appOut aux).ops j).addr k = 0 := by
  show bitWord (opSlot inv j).isRam * natBits p.addrWidth (opSlot inv j).addr k = 0
  have rows := accepted.rows.slots _ (opSlot_mem accepted j)
  cases h : (opSlot inv j).isRam
  · simp [bitWord]
  · have below : (opSlot inv j).addr < 2 ^ k.val :=
      lt_of_lt_of_le (rows.ramRange h) (Nat.pow_le_pow_right (by norm_num) high)
    simp [natBits, Nat.testBit_lt_two_pow below, bitWord]

theorem romRange_row (accepted : Accepted p c inv) (j : Fin p.bOps) (k : Fin p.addrWidth)
    (high : p.r ≤ k.val) :
    (1 - (witness p c inv appIn appOut aux).isRam j) * ((witness p c inv appIn appOut aux).ops j).addr k = 0 := by
  show (1 - bitWord (opSlot inv j).isRam) * natBits p.addrWidth (opSlot inv j).addr k = 0
  have rows := accepted.rows.slots _ (opSlot_mem accepted j)
  cases h : (opSlot inv j).isRam
  · have below : (opSlot inv j).addr < 2 ^ k.val :=
      lt_of_lt_of_le (rows.romRange h) (Nat.pow_le_pow_right (by norm_num) high)
    simp [natBits, Nat.testBit_lt_two_pow below, bitWord]
  · simp [bitWord]

theorem padSlot_tail (p : Geometry) : ∀ b ∈ (OpSlot.padSlot.bits p).tail, b = false := by
  intro b member
  simp only [OpSlot.padSlot, OpSlot.bits, bitsLE, Nat.zero_testBit, List.cons_append,
    List.tail_cons, List.mem_cons, List.mem_append, List.mem_map, List.mem_range] at member
  aesop

theorem padZero_row (accepted : Accepted p c inv) (j : Fin p.bOps) :
    ∀ x ∈ ((witness p c inv appIn appOut aux).ops j).lane.tail, (witness p c inv appIn appOut aux).pad j * x = 0 := by
  intro x member
  change x ∈ (encodeOp p (opSlot inv j) (diff c inv j)).lane.tail at member
  show bitWord (opSlot inv j).pad * x = 0
  have rows := accepted.rows.slots _ (opSlot_mem accepted j)
  cases h : (opSlot inv j).pad
  · simp [bitWord]
  · rw [lane_encodeOp, rows.padZero h, ← List.map_tail] at member
    obtain ⟨b, inTail, rfl⟩ := List.mem_map.mp member
    rw [padSlot_tail p b inTail]
    simp [bitWord]

theorem fresh_row (accepted : Accepted p c inv) (j : Fin p.bOps) :
    (1 - (witness p c inv appIn appOut aux).pad j) * ((witness p c inv appIn appOut aux).wt j - (witness p c inv appIn appOut aux).rt j - 1 -
      (witness p c inv appIn appOut aux).diff j) = 0 := by
  show (1 - bitWord (opSlot inv j).pad) * ((witness p c inv appIn appOut aux).cIn 2 +
    (witness p c inv appIn appOut aux).cntBefore (j.val + 1) - bitsWord (natBits p.wTs (opSlot inv j).rt) - 1 -
      bitsWord (natBits p.wTs (diff c inv j))) = 0
  cases hpad : (opSlot inv j).pad
  · have fits := accepted.rows.shaped.opsFit _ (opSlot_mem accepted j)
    have member : (⟨⟨(opSlot inv j).isWrite, (opSlot inv j).isRam, (opSlot inv j).addr,
        (opSlot inv j).vr, (opSlot inv j).vw⟩, (opSlot inv j).rt,
        c.ts + activeLength (inv.records.ops.take j) + 1⟩ : MemOp) ∈
        activeOps c.ts inv.records.ops := by
      have split := activeOps_append_all c.ts (inv.records.ops.take (j.val + 1))
        (inv.records.ops.drop (j.val + 1))
      rw [List.take_append_drop] at split
      rw [split]
      apply List.mem_append_left
      rw [take_succ_ops accepted j.isLt, activeOps_append]
      apply List.mem_append_right
      simp [OpSlot.port, hpad]
    have before := accepted.rows.fresh _ member
    simp only at before
    have step : activeLength (inv.records.ops.take (j.val + 1)) =
        activeLength (inv.records.ops.take j) + 1 := by
      rw [take_succ_ops accepted j.isLt, activeLength_append, hpad]
      simp
    have stamp : writeStamp c inv j = c.ts + activeLength (inv.records.ops.take j) + 1 := by
      unfold writeStamp
      rw [step]
      omega
    have whole : activeLength (inv.records.ops.take (j.val + 1)) ≤ activeCount inv.records :=
      activeLength_take_le _ _
    have boundary := accepted.rows.boundary
    have diffSmall : diff c inv j < 2 ^ p.wTs := by
      unfold diff
      omega
    have sum : natWord c.ts + natWord (activeLength (inv.records.ops.take (j.val + 1))) =
        natWord (opSlot inv j).rt + 1 + natWord (diff c inv j) := by
      rw [← natWord_add, ← natWord_one, ← natWord_add, ← natWord_add]
      congr 1
      unfold diff
      omega
    rw [cIn_val appIn appOut aux (by decide), carryVector_ts, cntBefore_val appIn appOut aux accepted (j.val + 1) j.isLt,
      bitsWord_natBits fits.2.2.2, bitsWord_natBits diffSmall, sum]
    ring
  · simp [bitWord]


/-! ### Running products -/

theorem take_succ_getD {α : Type} (l : List α) (d : α) {k : ℕ} (hk : k < l.length) :
    l.take (k + 1) = l.take k ++ [l.getD k d] := by
  rw [List.take_add_one, List.getD_eq_getElem _ _ hk, List.getElem?_eq_getElem hk]
  rfl

theorem isOpen_open (h : c.idx = p.n) : (witness p c inv appIn appOut aux).isOpen = 1 := by
  show bitWord (decide (c.idx = p.n)) = 1
  simp [h, bitWord]

theorem isOpen_continue (h : c.idx ≠ p.n) : (witness p c inv appIn appOut aux).isOpen = 0 := by
  show bitWord (decide (c.idx = p.n)) = 0
  simp [h, bitWord]

/-- Copy `copy` of the products at the start of the step is the start carry's. -/
theorem startProducts (copy : Fin 3) :
    (witness p c inv appIn appOut aux).startProduct (6 + copy.val) = (start p c inv).products.read copy ∧
      (witness p c inv appIn appOut aux).startProduct (9 + copy.val) = (start p c inv).products.write copy ∧
      (witness p c inv appIn appOut aux).startProduct (12 + copy.val) = (start p c inv).products.initial copy ∧
      (witness p c inv appIn appOut aux).startProduct (15 + copy.val) = (start p c inv).products.final copy := by
  by_cases h : c.idx = p.n
  · simp only [StepWitness.startProduct_open _ _ (isOpen_open appIn appOut aux h), start,
      ite_eq_left h]
    exact ⟨rfl, rfl, rfl, rfl⟩
  · simp only [StepWitness.startProduct_continue _ _ (isOpen_continue appIn appOut aux h), start,
      ite_eq_right h]
    fin_cases copy <;> exact ⟨rfl, rfl, rfl, rfl⟩

theorem opsProductAfter_val (copy : Fin 3) : ∀ k ≤ p.bOps,
    (witness p c inv appIn appOut aux).opsProductAfter 0 copy k = (opsAfter p c inv copy k).1 ∧
      (witness p c inv appIn appOut aux).opsProductAfter 1 copy k = (opsAfter p c inv copy k).2
  | 0, _ => by
    simp only [StepWitness.opsProductAfter, ↓reduceIte, opsAfter, List.take_zero, opsFactors,
      mul_one, mul_zero, add_zero, Nat.reduceAdd]
    exact ⟨(startProducts appIn appOut aux copy).1, (startProducts appIn appOut aux copy).2.1⟩
  | k + 1, hk => by
    simp only [StepWitness.opsProductAfter, Nat.add_one_ne_zero, ↓reduceIte,
      Nat.add_sub_cancel, dite_eq_left (show k < p.bOps by omega)]
    fin_cases copy <;> exact ⟨rfl, rfl⟩

theorem scanProductAfter_val (copy : Fin 3) : ∀ k ≤ p.bScan,
    (witness p c inv appIn appOut aux).scanProductAfter 0 copy k = (scanAfter p c inv copy k).1 ∧
      (witness p c inv appIn appOut aux).scanProductAfter 1 copy k = (scanAfter p c inv copy k).2
  | 0, _ => by
    simp only [StepWitness.scanProductAfter, ↓reduceIte, scanAfter, List.take_zero, scanFactor,
      mul_one, mul_zero, add_zero, Nat.reduceAdd]
    exact ⟨(startProducts appIn appOut aux copy).2.2.1,
      (startProducts appIn appOut aux copy).2.2.2⟩
  | k + 1, hk => by
    simp only [StepWitness.scanProductAfter, Nat.add_one_ne_zero, ↓reduceIte,
      Nat.add_sub_cancel, dite_eq_left (show k < p.bScan by omega)]
    fin_cases copy <;> exact ⟨rfl, rfl⟩

theorem eta_copy (copy : Fin 3) :
    (witness p c inv appIn appOut aux).eta copy = (start p c inv).eta copy := by
  rw [← finished_eta]
  fin_cases copy <;> rfl

theorem natWord_val_small {n k : ℕ} (small : n < 2 ^ k) (width : k ≤ 63) :
    (natWord n).val = n :=
  natWord_val (lt_trans small (two_pow_lt_modulus width))

theorem globalIndex_val (valid : p.FieldValid) (accepted : Accepted p c inv) (j : Fin p.bOps) :
    ((witness p c inv appIn appOut aux).globalIndex j).val = PortAccess.globalIndex p
      ⟨(opSlot inv j).isWrite, (opSlot inv j).isRam, (opSlot inv j).addr, (opSlot inv j).vr,
        (opSlot inv j).vw⟩ := by
  have fits := accepted.rows.shaped.opsFit _ (opSlot_mem accepted j)
  show (bitsWord (natBits p.addrWidth (opSlot inv j).addr) + bitWord (opSlot inv j).isRam *
    natWord p.romSize).val = _
  rw [bitsWord_natBits fits.1]
  have cells := valid.belowModulus
  have addr := fits.1
  unfold Geometry.cells Geometry.ramSize at cells
  have rows := accepted.rows.slots _ (opSlot_mem accepted j)
  have ramPos : 0 < 2 ^ p.μ := Nat.two_pow_pos _
  cases h : (opSlot inv j).isRam
  · have small := rows.romRange h
    simp only [bitWord, Bool.false_eq_true, ite_false, zero_mul, add_zero, PortAccess.globalIndex]
    exact natWord_val (by omega)
  · have small := rows.ramRange h
    unfold Geometry.ramSize at small
    simp only [bitWord, ite_true, one_mul, PortAccess.globalIndex, ← natWord_add]
    rw [natWord_val (by omega)]
    omega

/-- A pad slot's fields in the honest witness are zero. -/
theorem padFields (accepted : Accepted p c inv) (j : Fin p.bOps) (pad : (opSlot inv j).pad = true) :
    (witness p c inv appIn appOut aux).rt j = 0 ∧ (witness p c inv appIn appOut aux).globalIndex j = 0 ∧
      (witness p c inv appIn appOut aux).vr j = 0 ∧ (witness p c inv appIn appOut aux).vw j = 0 ∧
      (witness p c inv appIn appOut aux).gatedWt j = 0 := by
  have rows := accepted.rows.slots _ (opSlot_mem accepted j)
  have slot := rows.padZero pad
  have zero (n : ℕ) : bitsWord (natBits n 0) = 0 := by
    rw [bitsWord_natBits (Nat.two_pow_pos n)]
    rfl
  refine ⟨?_, ?_, ?_, ?_, ?_⟩
  · show bitsWord (natBits p.wTs (opSlot inv j).rt) = 0
    rw [slot]
    exact zero _
  · show bitsWord (natBits p.addrWidth (opSlot inv j).addr) + bitWord (opSlot inv j).isRam *
      natWord p.romSize = 0
    rw [slot]
    simp only [OpSlot.padSlot, zero, bitWord, Bool.false_eq_true, ite_false, zero_mul, add_zero]
  · show bitsWord (natBits 32 (opSlot inv j).vr) = 0
    rw [slot]
    exact zero _
  · show bitsWord (natBits 32 (opSlot inv j).vw) = 0
    rw [slot]
    exact zero _
  · show (1 - bitWord (opSlot inv j).pad) * _ = 0
    simp [pad, bitWord]

theorem readProduct_row (valid : p.FieldValid) (accepted : Accepted p c inv) (j : Fin p.bOps)
    (copy : Fin 3) :
    (witness p c inv appIn appOut aux).opsProductAfter 0 copy (j.val + 1) =
      (witness p c inv appIn appOut aux).opsProductAfter 0 copy j.val *
        fingerprintF p ((witness p c inv appIn appOut aux).eta copy)
          ((witness p c inv appIn appOut aux).rt j) ((witness p c inv appIn appOut aux).globalIndex j)
          ((witness p c inv appIn appOut aux).vr j) := by
  have fits := accepted.rows.shaped.opsFit _ (opSlot_mem accepted j)
  have factor : fingerprintF p ((start p c inv).eta copy) ((witness p c inv appIn appOut aux).rt j)
      ((witness p c inv appIn appOut aux).globalIndex j) ((witness p c inv appIn appOut aux).vr j) =
      if (opSlot inv j).pad then fingerprint p ((start p c inv).eta copy) padTuple
      else fingerprint p ((start p c inv).eta copy) ((opSlot inv j).rt,
        PortAccess.globalIndex p ⟨(opSlot inv j).isWrite, (opSlot inv j).isRam,
          (opSlot inv j).addr, (opSlot inv j).vr, (opSlot inv j).vw⟩, (opSlot inv j).vr) := by
    cases hpad : (opSlot inv j).pad
    · rw [ite_eq_right (by simp), fingerprintF_eq, globalIndex_val appIn appOut aux valid accepted j]
      show fingerprint p _ ((bitsWord (natBits p.wTs (opSlot inv j).rt)).val, _,
        (bitsWord (natBits 32 (opSlot inv j).vr)).val) = _
      rw [bitsWord_natBits fits.2.2.2, bitsWord_natBits fits.2.1,
        natWord_val_small fits.2.2.2 (by have := valid.fieldEncoding; omega),
        natWord_val_small fits.2.1 (by norm_num)]
    · obtain ⟨rt, g, vr, -, -⟩ := padFields appIn appOut aux accepted j hpad
      rw [ite_eq_left rfl, rt, g, vr, fingerprintF_pad]
  rw [(opsProductAfter_val appIn appOut aux copy (j.val + 1) j.isLt).1,
    (opsProductAfter_val appIn appOut aux copy j.val j.isLt.le).1, eta_copy appIn appOut aux copy,
    factor]
  simp only [opsAfter]
  rw [take_succ_ops accepted j.isLt, opsFactors_append, mul_assoc]

theorem writeProduct_row (valid : p.FieldValid) (accepted : Accepted p c inv) (j : Fin p.bOps)
    (copy : Fin 3) :
    (witness p c inv appIn appOut aux).opsProductAfter 1 copy (j.val + 1) =
      (witness p c inv appIn appOut aux).opsProductAfter 1 copy j.val *
        fingerprintF p ((witness p c inv appIn appOut aux).eta copy)
          ((witness p c inv appIn appOut aux).gatedWt j)
          ((witness p c inv appIn appOut aux).globalIndex j)
          ((witness p c inv appIn appOut aux).vw j) := by
  have fits := accepted.rows.shaped.opsFit _ (opSlot_mem accepted j)
  have factor : fingerprintF p ((start p c inv).eta copy)
      ((witness p c inv appIn appOut aux).gatedWt j)
      ((witness p c inv appIn appOut aux).globalIndex j) ((witness p c inv appIn appOut aux).vw j) =
      if (opSlot inv j).pad then fingerprint p ((start p c inv).eta copy) padTuple
      else fingerprint p ((start p c inv).eta copy)
        (c.ts + activeLength (inv.records.ops.take j) + 1,
          PortAccess.globalIndex p ⟨(opSlot inv j).isWrite, (opSlot inv j).isRam,
            (opSlot inv j).addr, (opSlot inv j).vr, (opSlot inv j).vw⟩, (opSlot inv j).vw) := by
    cases hpad : (opSlot inv j).pad
    · have boundary := accepted.rows.boundary
      have whole : activeLength (inv.records.ops.take (j.val + 1)) ≤ activeCount inv.records :=
        activeLength_take_le _ _
      have step : activeLength (inv.records.ops.take (j.val + 1)) =
          activeLength (inv.records.ops.take j) + 1 := by
        rw [take_succ_ops accepted j.isLt, activeLength_append, hpad]
        simp
      have stamp : (witness p c inv appIn appOut aux).gatedWt j =
          (witness p c inv appIn appOut aux).cIn 2 +
            (witness p c inv appIn appOut aux).cntBefore (j.val + 1) := by
        show (1 - bitWord (opSlot inv j).pad) * _ = _
        simp [hpad, bitWord]
        rfl
      rw [ite_eq_right (by simp), stamp, fingerprintF_eq,
        globalIndex_val appIn appOut aux valid accepted j]
      show fingerprint p _ (_, _, (bitsWord (natBits 32 (opSlot inv j).vw)).val) = _
      rw [bitsWord_natBits fits.2.2.1, natWord_val_small fits.2.2.1 (by norm_num),
        cIn_val appIn appOut aux (by decide), carryVector_ts,
        cntBefore_val appIn appOut aux accepted (j.val + 1) j.isLt, ← natWord_add, step,
        natWord_val_small (k := p.wTs) (by omega) (by have := valid.fieldEncoding; omega),
        Nat.add_assoc]
    · obtain ⟨-, g, -, vw, stamp⟩ := padFields appIn appOut aux accepted j hpad
      rw [ite_eq_left rfl, stamp, g, vw, fingerprintF_pad]
  rw [(opsProductAfter_val appIn appOut aux copy (j.val + 1) j.isLt).2,
    (opsProductAfter_val appIn appOut aux copy j.val j.isLt.le).2, eta_copy appIn appOut aux copy,
    factor]
  simp only [opsAfter]
  rw [take_succ_ops accepted j.isLt, opsFactors_append, mul_assoc]

theorem take_scan_length {l : List ScanSlot} {k : ℕ} (le : k ≤ l.length) : (l.take k).length = k := by
  simp [le]

theorem scanIndex_val (valid : p.FieldValid) (reach : Reach p c) (j : Fin p.bScan) :
    ((witness p c inv appIn appOut aux).scanIndex j).val = (start p c inv).idx * p.bScan + j.val := by
  have idxLt := start_idx_lt (inv := inv) valid reach
  have cover := valid.exactCover
  have below := valid.belowModulus
  have bound : (start p c inv).idx * p.bScan + j.val < fieldModulus := by
    have : (start p c inv).idx * p.bScan + j.val < p.n * p.bScan := by
      calc (start p c inv).idx * p.bScan + j.val < (start p c inv).idx * p.bScan + p.bScan := by
            omega
        _ = ((start p c inv).idx + 1) * p.bScan := by ring
        _ ≤ p.n * p.bScan := Nat.mul_le_mul_right _ idxLt
    omega
  show (natWord (start p c inv).idx * natWord p.bScan + natWord j.val).val = _
  rw [← natWord_mul, ← natWord_add, natWord_val bound]

theorem initialProduct_row (valid : p.FieldValid) (reach : Reach p c) (accepted : Accepted p c inv)
    (j : Fin p.bScan) (copy : Fin 3) :
    (witness p c inv appIn appOut aux).scanProductAfter 0 copy (j.val + 1) =
      (witness p c inv appIn appOut aux).scanProductAfter 0 copy j.val *
        fingerprintF p ((witness p c inv appIn appOut aux).eta copy)
          (bitsWord ((witness p c inv appIn appOut aux).initial j).stamp)
          ((witness p c inv appIn appOut aux).scanIndex j)
          (bitsWord ((witness p c inv appIn appOut aux).initial j).value) := by
  have length := accepted.rows.shaped.initialLength
  have member : initialSlot inv j ∈ inv.records.initialScan := by
    unfold initialSlot
    rw [List.getD_eq_getElem _ _ (by omega)]
    exact List.getElem_mem _
  have fits := accepted.rows.shaped.initialFit _ member
  rw [(scanProductAfter_val appIn appOut aux copy (j.val + 1) j.isLt).1, (scanProductAfter_val appIn appOut aux copy j.val j.isLt.le).1,
    fingerprintF_eq, eta_copy appIn appOut aux copy,
    scanIndex_val appIn appOut aux valid reach]
  show _ = _ * fingerprint p ((start p c inv).eta copy)
    ((bitsWord (natBits p.wTs (initialSlot inv j).stamp)).val, _,
      (bitsWord (natBits 32 (initialSlot inv j).value)).val)
  rw [bitsWord_natBits fits.1, bitsWord_natBits fits.2,
    natWord_val_small fits.1 (by norm_num),
    natWord_val_small fits.2 (by have := valid.fieldEncoding; omega)]
  simp only [scanAfter]
  rw [take_succ_getD _ ⟨0, 0⟩ (by omega), scanFactor_append, mul_assoc,
    take_scan_length (by omega)]
  rfl

theorem finalProduct_row (valid : p.FieldValid) (reach : Reach p c) (accepted : Accepted p c inv)
    (j : Fin p.bScan) (copy : Fin 3) :
    (witness p c inv appIn appOut aux).scanProductAfter 1 copy (j.val + 1) =
      (witness p c inv appIn appOut aux).scanProductAfter 1 copy j.val *
        fingerprintF p ((witness p c inv appIn appOut aux).eta copy)
          (bitsWord ((witness p c inv appIn appOut aux).final j).stamp)
          ((witness p c inv appIn appOut aux).scanIndex j)
          (bitsWord ((witness p c inv appIn appOut aux).final j).value) := by
  have length := accepted.rows.shaped.finalLength
  have member : finalSlot inv j ∈ inv.records.finalScan := by
    unfold finalSlot
    rw [List.getD_eq_getElem _ _ (by omega)]
    exact List.getElem_mem _
  have fits := accepted.rows.shaped.finalFit _ member
  rw [(scanProductAfter_val appIn appOut aux copy (j.val + 1) j.isLt).2, (scanProductAfter_val appIn appOut aux copy j.val j.isLt.le).2,
    fingerprintF_eq, eta_copy appIn appOut aux copy,
    scanIndex_val appIn appOut aux valid reach]
  show _ = _ * fingerprint p ((start p c inv).eta copy)
    ((bitsWord (natBits p.wTs (finalSlot inv j).stamp)).val, _,
      (bitsWord (natBits 32 (finalSlot inv j).value)).val)
  rw [bitsWord_natBits fits.1, bitsWord_natBits fits.2,
    natWord_val_small fits.1 (by norm_num),
    natWord_val_small fits.2 (by have := valid.fieldEncoding; omega)]
  simp only [scanAfter]
  rw [take_succ_getD _ ⟨0, 0⟩ (by omega), scanFactor_append, mul_assoc,
    take_scan_length (by omega)]
  rfl


/-! ### Boundary and close rows -/

theorem tsOut_row (accepted : Accepted p c inv) :
    (witness p c inv appIn appOut aux).cOut 2 = (witness p c inv appIn appOut aux).cIn 2 + (witness p c inv appIn appOut aux).cntBefore p.bOps := by
  rw [cOut_val appIn appOut aux (by decide), cIn_val appIn appOut aux (by decide), carryVector_ts, carryVector_ts,
    cntBefore_val appIn appOut aux accepted p.bOps le_rfl, finished_ts, stepped_ts, ← natWord_add,
    List.take_of_length_le accepted.rows.shaped.opsLength.le]
  rfl

theorem tsRange_row (accepted : Accepted p c inv) :
    (witness p c inv appIn appOut aux).cOut 2 = bitsWord (witness p c inv appIn appOut aux).tsBits := by
  have small : (stepped p c inv).ts < 2 ^ p.wTs := by
    rw [stepped_ts]
    exact accepted.rows.boundary
  rw [cOut_val appIn appOut aux (by decide), carryVector_ts, finished_ts]
  exact (bitsWord_natBits small).symm

theorem idxOut_row : (witness p c inv appIn appOut aux).cOut 1 = (witness p c inv appIn appOut aux).idxEff + 1 := by
  rw [cOut_val appIn appOut aux (by decide)]
  show natWord (finished p c inv).idx = natWord (start p c inv).idx + 1
  rw [finished_idx, ← natWord_one, ← natWord_add]
  rfl

/-- Copy `copy` of the output carry's products, read from its words. -/
theorem outProducts (copy : Fin 3) :
    (witness p c inv appIn appOut aux).cOut (6 + copy.val) = (finished p c inv).products.read copy ∧
      (witness p c inv appIn appOut aux).cOut (9 + copy.val) = (finished p c inv).products.write copy ∧
      (witness p c inv appIn appOut aux).cOut (12 + copy.val) =
        (finished p c inv).products.initial copy ∧
      (witness p c inv appIn appOut aux).cOut (15 + copy.val) =
        (finished p c inv).products.final copy := by
  fin_cases copy <;> exact ⟨rfl, rfl, rfl, rfl⟩

theorem productsOut_row (accepted : Accepted p c inv) (copy : Fin 3) :
    (witness p c inv appIn appOut aux).cOut (6 + copy.val) =
        (witness p c inv appIn appOut aux).opsProductAfter 0 copy p.bOps ∧
      (witness p c inv appIn appOut aux).cOut (9 + copy.val) =
        (witness p c inv appIn appOut aux).opsProductAfter 1 copy p.bOps ∧
      (witness p c inv appIn appOut aux).cOut (12 + copy.val) =
        (witness p c inv appIn appOut aux).scanProductAfter 0 copy p.bScan ∧
      (witness p c inv appIn appOut aux).cOut (15 + copy.val) =
        (witness p c inv appIn appOut aux).scanProductAfter 1 copy p.bScan := by
  obtain ⟨read, write⟩ := opsProductAfter_val appIn appOut aux copy p.bOps le_rfl
  obtain ⟨initial, final⟩ := scanProductAfter_val appIn appOut aux copy p.bScan le_rfl
  obtain ⟨readOut, writeOut, initialOut, finalOut⟩ := outProducts appIn appOut aux (inv := inv) copy
  rw [read, write, initial, final, readOut, writeOut, initialOut, finalOut, finished_products]
  simp only [opsAfter, scanAfter, List.take_of_length_le accepted.rows.shaped.opsLength.le,
    List.take_of_length_le accepted.rows.shaped.initialLength.le,
    List.take_of_length_le accepted.rows.shaped.finalLength.le]
  refine ⟨?_, ?_, ?_, ?_⟩
  · show ((start p c inv).products.read *
      (opsFactors p (start p c inv).eta (start p c inv).ts inv.records.ops).1) copy = _
    rw [Pi.mul_apply, (opsFactors_apply _ _ _ _ copy).1, start_ts]
  · show ((start p c inv).products.write *
      (opsFactors p (start p c inv).eta (start p c inv).ts inv.records.ops).2) copy = _
    rw [Pi.mul_apply, (opsFactors_apply _ _ _ _ copy).2, start_ts]
  · show ((start p c inv).products.initial * scanFactor p (start p c inv).eta
      ((start p c inv).idx * p.bScan) inv.records.initialScan) copy = _
    rw [Pi.mul_apply, scanFactor_apply]
  · show ((start p c inv).products.final * scanFactor p (start p c inv).eta
      ((start p c inv).idx * p.bScan) inv.records.finalScan) copy = _
    rw [Pi.mul_apply, scanFactor_apply]

theorem closeZero_row :
    ((witness p c inv appIn appOut aux).cOut 1 - natWord p.n) * (witness p c inv appIn appOut aux).isClose = 0 := by
  rw [cOut_val appIn appOut aux (by decide)]
  show (natWord (finished p c inv).idx - natWord p.n) *
    bitWord (decide ((stepped p c inv).idx = p.n)) = 0
  rw [finished_idx]
  by_cases h : (stepped p c inv).idx = p.n
  · rw [h, sub_self, zero_mul]
  · simp [h, bitWord]

theorem closeTest_row (valid : p.FieldValid) (reach : Reach p c) :
    ((witness p c inv appIn appOut aux).cOut 1 - natWord p.n) * (witness p c inv appIn appOut aux).closeInverse =
      1 - (witness p c inv appIn appOut aux).isClose := by
  rw [cOut_val appIn appOut aux (by decide)]
  show (natWord (finished p c inv).idx - natWord p.n) *
      fieldInverse (natWord (stepped p c inv).idx - natWord p.n) =
    1 - bitWord (decide ((stepped p c inv).idx = p.n))
  rw [finished_idx]
  by_cases h : (stepped p c inv).idx = p.n
  · simp [h, bitWord]
  · have small : (stepped p c inv).idx < fieldModulus := by
      have := start_idx_lt (inv := inv) valid reach
      have := Geometry.n_lt valid
      show (start p c inv).idx + 1 < _
      omega
    rw [mul_fieldInverse (natWord_sub_ne small (Geometry.n_lt valid) h)]
    simp [h, bitWord]

theorem closeOps_row (accepted : Accepted p c inv) (i : Fin 4) :
    (witness p c inv appIn appOut aux).isClose * ((witness p c inv appIn appOut aux).cOut (26 + i) -
      (witness p c inv appIn appOut aux).cOut (18 + i)) = 0 := by
  rw [cOut_val appIn appOut aux (by omega), cOut_val appIn appOut aux (by omega), carryVector_seenOps, carryVector_proposedOps,
    finished_seen, finished_proposed]
  show bitWord (decide ((stepped p c inv).idx = p.n)) * _ = 0
  by_cases h : (stepped p c inv).idx = p.n
  · have eq : (stepped p c inv).seen.ops = (start p c inv).proposed.1 := (accepted.closes h).1
    rw [eq, sub_self, mul_zero]
  · simp [h, bitWord]

theorem closeInitial_row (accepted : Accepted p c inv) (i : Fin 4) :
    (witness p c inv appIn appOut aux).isClose * ((witness p c inv appIn appOut aux).cOut (30 + i) -
      (witness p c inv appIn appOut aux).cIn (38 + i)) = 0 := by
  rw [cOut_val appIn appOut aux (by omega), cIn_val appIn appOut aux (by omega), carryVector_seenInitial, carryVector_memRoot,
    finished_seen]
  show bitWord (decide ((stepped p c inv).idx = p.n)) * _ = 0
  by_cases h : (stepped p c inv).idx = p.n
  · rw [(accepted.closes h).2.1, stepped_memRoot, sub_self, mul_zero]
  · simp [h, bitWord]

theorem closeFinal_row (accepted : Accepted p c inv) (i : Fin 4) :
    (witness p c inv appIn appOut aux).isClose * ((witness p c inv appIn appOut aux).cOut (34 + i) -
      (witness p c inv appIn appOut aux).cOut (22 + i)) = 0 := by
  rw [cOut_val appIn appOut aux (by omega), cOut_val appIn appOut aux (by omega), carryVector_seenFinal,
    carryVector_proposedFinal, finished_seen, finished_proposed]
  show bitWord (decide ((stepped p c inv).idx = p.n)) * _ = 0
  by_cases h : (stepped p c inv).idx = p.n
  · have eq : (stepped p c inv).seen.final = (start p c inv).proposed.2 := (accepted.closes h).2.2.1
    rw [eq, sub_self, mul_zero]
  · simp [h, bitWord]

theorem closeProducts_row (accepted : Accepted p c inv) (copy : Fin 3) :
    (witness p c inv appIn appOut aux).isClose *
      ((witness p c inv appIn appOut aux).cOut (12 + copy.val) *
          (witness p c inv appIn appOut aux).cOut (9 + copy.val) -
        (witness p c inv appIn appOut aux).cOut (6 + copy.val) *
          (witness p c inv appIn appOut aux).cOut (15 + copy.val)) = 0 := by
  obtain ⟨readOut, writeOut, initialOut, finalOut⟩ := outProducts appIn appOut aux (inv := inv) copy
  rw [readOut, writeOut, initialOut, finalOut, finished_products]
  show bitWord (decide ((stepped p c inv).idx = p.n)) * _ = 0
  by_cases h : (stepped p c inv).idx = p.n
  · have equal := congrFun (accepted.closes h).2.2.2 copy
    simp only [Pi.mul_apply] at equal
    rw [equal, sub_self, mul_zero]
  · simp [h, bitWord]

theorem segOut_row :
    (witness p c inv appIn appOut aux).cOut 0 = (witness p c inv appIn appOut aux).cIn 0 + (witness p c inv appIn appOut aux).isClose := by
  rw [cOut_val appIn appOut aux (by decide), cIn_val appIn appOut aux (by decide)]
  show natWord (finished p c inv).segIdx = natWord c.segIdx +
    bitWord (decide ((stepped p c inv).idx = p.n))
  rw [finished_segIdx]
  by_cases h : (stepped p c inv).idx = p.n
  · simp [h, bitWord, natWord_add, natWord_one]
  · simp [h, bitWord]

theorem memOut_row (i : Fin 4) :
    (witness p c inv appIn appOut aux).cOut (38 + i) = (witness p c inv appIn appOut aux).isClose *
      (witness p c inv appIn appOut aux).cOut (22 + i) +
        (1 - (witness p c inv appIn appOut aux).isClose) * (witness p c inv appIn appOut aux).cIn (38 + i) := by
  rw [cOut_val appIn appOut aux (by omega), cOut_val appIn appOut aux (by omega), cIn_val appIn appOut aux (by omega), carryVector_memRoot,
    carryVector_memRoot, carryVector_proposedFinal, finished_memRoot, finished_proposed]
  show _ = bitWord (decide ((stepped p c inv).idx = p.n)) * _ +
    (1 - bitWord (decide ((stepped p c inv).idx = p.n))) * _
  by_cases h : (stepped p c inv).idx = p.n
  · simp [h, bitWord]
  · simp [h, bitWord]

/-- Completeness of the polynomial rows: the honest witness satisfies every row of
`StepWitness.PolyRows`. -/
theorem polyRows (valid : p.FieldValid) (reach : Reach p c) (accepted : Accepted p c inv) :
    (witness p c inv appIn appOut aux).PolyRows where
  opsBits j := by
    show ∀ x ∈ (encodeOp p (opSlot inv j) (diff c inv j)).lane, IsBit x
    rw [lane_encodeOp]
    exact bitWord_bits
  diffBits _ _ := bitWord_isBit _
  initialBits j := by
    show ∀ x ∈ (encodeScan p (initialSlot inv j)).lane, IsBit x
    rw [lane_encodeScan]
    exact bitWord_bits
  finalBits j := by
    show ∀ x ∈ (encodeScan p (finalSlot inv j)).lane, IsBit x
    rw [lane_encodeScan]
    exact bitWord_bits
  tsBits _ := bitWord_isBit _
  segBits _ := bitWord_isBit _
  openBit := bitWord_isBit _
  closeBit := bitWord_isBit _
  openZero := openZero appIn appOut aux
  openTest := openTest appIn appOut aux valid reach
  segRange := segRange appIn appOut aux accepted
  idxEff := idxEff_row appIn appOut aux
  seenPrev := seenPrev_row appIn appOut aux
  proposed := proposed_row appIn appOut aux
  eta := eta_row appIn appOut aux
  readKeeps := readKeeps_row appIn appOut aux accepted
  fresh := fresh_row appIn appOut aux accepted
  noRomWrite := noRomWrite_row appIn appOut aux accepted
  romRange := romRange_row appIn appOut aux accepted
  ramRange := ramRange_row appIn appOut aux accepted
  padZero := padZero_row appIn appOut aux accepted
  readProduct := readProduct_row appIn appOut aux valid accepted
  writeProduct := writeProduct_row appIn appOut aux valid accepted
  initialProduct := initialProduct_row appIn appOut aux valid reach accepted
  finalProduct := finalProduct_row appIn appOut aux valid reach accepted
  tsOut := tsOut_row appIn appOut aux accepted
  tsRange := tsRange_row appIn appOut aux accepted
  idxOut := idxOut_row appIn appOut aux
  productsOut := productsOut_row appIn appOut aux accepted
  closeZero := closeZero_row appIn appOut aux
  closeTest := closeTest_row appIn appOut aux valid reach
  closeOps := closeOps_row appIn appOut aux accepted
  closeInitial := closeInitial_row appIn appOut aux accepted
  closeFinal := closeFinal_row appIn appOut aux accepted
  closeProducts := closeProducts_row appIn appOut aux accepted
  segOut := segOut_row appIn appOut aux
  memOut := memOut_row appIn appOut aux

end ProtogaLattice.Exec.Memory.Honest
