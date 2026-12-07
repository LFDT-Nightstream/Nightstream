import ProtogaLattice.Proofs.Nebula.Fingerprint.Fingerprint

/-!
# The memory rows of one step and their running products

Decision records: `paper/decisions/DR-029-starstream-prover.md`, unit S3, and
`paper/decisions/DR-033-superneo-configuration.md`, item 2. Ported from SuperNeo at
`4630ccf`, `formal/nightstream-fprime/NightstreamFPrime/Spec/Nebula/Rows.lean` (Apache-2.0; see
`NOTICE`). Only the names and the imports differ, except as follows. A tuple is small in the
geometry's ranges (`Tuple.Small`). A pad slot multiplies rows O8 and O9 by the fingerprint of the
pad tuple, not by `1` (DR-033), so the running products are those of the step's multisets with one
pad tuple a pad slot in RS and in WS (`Multisets.withPads`).

Owns the per-step memory rows of SuperNeo's SPEC.md section 7.3 at the typed level and the
row products: the running products of rows O8, O9, S2, and S3 equal the
fingerprint products of the step's padded multisets, and every tuple is small. A
relation that refines these rows proves their field-level meaning (in SuperNeo, its first
memory application's `Lifecycle/Nebula/StepRefinement.lean`; here `Refines` of `Memory.Link`). The tuple
functions take no challenge, which is hash residency (SuperNeo's SPEC.md section 7.2, hash residency). -/

namespace ProtogaLattice.Protocols.Memory

/-- Rows O3, O5, O6, and O7 of one operation slot. -/
structure OpSlot.Rows (p : Geometry) (s : OpSlot) : Prop where
  readKeeps : s.isWrite = false → s.vw = s.vr
  noRomWrite : s.isWrite = true → s.isRam = true
  romRange : s.isRam = false → s.addr < p.romSize
  ramRange : s.isRam = true → s.addr < p.ramSize
  padZero : s.pad = true → s = OpSlot.padSlot

/-- All memory rows of one step entered with timestamp `ts` (SuperNeo's SPEC.md section 7.3). -/
structure StepRows (p : Geometry) (ts : ℕ) (z : StepRecords) : Prop where
  shaped : z.Shaped p
  slots : ∀ s ∈ z.ops, s.Rows p
  fresh : ∀ o ∈ activeOps ts z.ops, o.rt < o.wt
  boundary : ts + activeCount z < 2 ^ p.wTs

/-- The four running products of the carry (SuperNeo's SPEC.md section 7.5). -/
structure Products (E : Type) where
  read : E
  write : E
  initial : E
  final : E

variable {E : Type} [CommRing E]

/-- Rows O8 and O9 over the slots in order: a pad slot multiplies both by the fingerprint of the
pad tuple, an active slot by the fingerprint of its read and write tuples. -/
def opsFactors (p : Geometry) (η : E) : ℕ → List OpSlot → E × E
  | _, [] => (1, 1)
  | ts, s :: rest =>
    if s.pad then
      let tail := opsFactors p η ts rest
      (fingerprint p η padTuple * tail.1, fingerprint p η padTuple * tail.2)
    else
      let g := (PortAccess.mk s.isWrite s.isRam s.addr s.vr s.vw).globalIndex p
      let tail := opsFactors p η (ts + 1) rest
      (fingerprint p η (s.rt, g, s.vr) * tail.1, fingerprint p η (ts + 1, g, s.vw) * tail.2)

/-- Rows S2 and S3 over the scan slots, with structural indices from `base`. -/
def scanFactor (p : Geometry) (η : E) : ℕ → List ScanSlot → E
  | _, [] => 1
  | base, c :: rest => fingerprint p η (c.stamp, base, c.value) * scanFactor p η (base + 1) rest

/-- The carry products after one step. -/
def stepProducts (p : Geometry) (η : E) (ts idx : ℕ) (z : StepRecords) (h : Products E) :
    Products E :=
  ⟨h.read * (opsFactors p η ts z.ops).1, h.write * (opsFactors p η ts z.ops).2,
   h.initial * scanFactor p η (idx * p.bScan) z.initialScan,
   h.final * scanFactor p η (idx * p.bScan) z.finalScan⟩

theorem product_coe (p : Geometry) (η : E) (l : List Tuple) :
    product p η (l : Multiset Tuple) = (l.map (fingerprint p η)).prod := by
  simp [product]

theorem product_replicate (p : Geometry) (η : E) (k : ℕ) :
    product p η (Multiset.replicate k padTuple) = fingerprint p η padTuple ^ k := by
  simp [product, Multiset.map_replicate, Multiset.prod_replicate]

theorem opsFactors_eq (p : Geometry) (η : E) (ts : ℕ) (ops : List OpSlot) :
    opsFactors p η ts ops =
      (product p η (((activeOps ts ops).map (MemOp.read p) : List Tuple) +
          Multiset.replicate (ops.filter OpSlot.pad).length padTuple),
       product p η (((activeOps ts ops).map (MemOp.write p) : List Tuple) +
          Multiset.replicate (ops.filter OpSlot.pad).length padTuple)) := by
  induction ops generalizing ts with
  | nil => simp [opsFactors, activeOps, product]
  | cons s rest ih =>
    cases hpad : s.pad
    · simp only [opsFactors, hpad, Bool.false_eq_true, ite_false, ih, activeOps, OpSlot.port,
        List.map_cons, List.filter_cons, product_add, product_coe, List.prod_cons, MemOp.read,
        MemOp.write, PortAccess.globalIndex, mul_assoc]
    · simp only [opsFactors, hpad, ite_true, ih, activeOps, OpSlot.port, List.filter_cons,
        List.length_cons, product_add, product_replicate, pow_succ]
      exact Prod.ext (by ring) (by ring)

theorem scanFactor_eq (p : Geometry) (η : E) (base : ℕ) (scan : List ScanSlot) :
    scanFactor p η base scan = product p η (scanTuplesFrom base scan : List Tuple) := by
  induction scan generalizing base with
  | nil => simp [scanFactor, scanTuplesFrom, product]
  | cons c rest ih => simp [scanFactor, scanTuplesFrom, ih, product_coe]

/-- The rows compute the fingerprint products of the step's multisets with one pad tuple a pad
slot in RS and in WS. -/
theorem stepProducts_eq (p : Geometry) (η : E) (ts idx : ℕ) (z : StepRecords)
    (h : Products E) :
    stepProducts p η ts idx z h =
      ⟨h.read * product p η ((stepMultisets p ts idx z).withPads (padCount z)).read,
       h.write * product p η ((stepMultisets p ts idx z).withPads (padCount z)).write,
       h.initial * product p η ((stepMultisets p ts idx z).withPads (padCount z)).initial,
       h.final * product p η ((stepMultisets p ts idx z).withPads (padCount z)).final⟩ := by
  simp only [stepProducts, stepMultisets, Multisets.withPads, padCount, opsFactors_eq,
    scanFactor_eq, scanTuples]

theorem activeOps_length_eq (ts : ℕ) (ops : List OpSlot) :
    (activeOps ts ops).length = (ops.filterMap OpSlot.port).length := by
  induction ops generalizing ts with
  | nil => rfl
  | cons s rest ih => cases hp : s.port <;> simp [activeOps, hp, ih]

/-- The number of active operations does not depend on the entry timestamp. -/
theorem activeOps_length (ts : ℕ) (z : StepRecords) :
    (activeOps ts z.ops).length = activeCount z :=
  activeOps_length_eq ts z.ops

/-- The number of active slots of a list. -/
def activeLength (ops : List OpSlot) : ℕ := (ops.filterMap OpSlot.port).length

theorem activeLength_append (l : List OpSlot) (s : OpSlot) :
    activeLength (l ++ [s]) = activeLength l + if s.pad then 0 else 1 := by
  unfold activeLength
  rw [List.filterMap_append, List.length_append]
  cases h : s.pad <;> simp [OpSlot.port, h]

/-- One more slot at the end of a step's slot list. -/
theorem activeOps_append (ts : ℕ) (l : List OpSlot) (s : OpSlot) :
    activeOps ts (l ++ [s]) = activeOps ts l ++
      match s.port with
      | none => []
      | some a => [⟨a, s.rt, ts + activeLength l + 1⟩] := by
  induction l generalizing ts with
  | nil => cases h : s.port <;> simp [activeOps, activeLength, h]
  | cons t l ih =>
    cases ht : t.port with
    | none =>
      simp only [List.cons_append, activeOps, ht, ih, activeLength, List.filterMap_cons]
    | some a =>
      simp only [List.cons_append, activeOps, ht, ih, List.cons_append, List.cons.injEq, true_and]
      cases hs : s.port <;> simp [activeLength, ht, Nat.add_assoc, Nat.add_comm 1]

variable {E : Type} [CommRing E] in
/-- One more slot at the end: rows O8 and O9 multiply by its factors. -/
theorem opsFactors_append (p : Geometry) (η : E) (ts : ℕ) (l : List OpSlot) (s : OpSlot) :
    opsFactors p η ts (l ++ [s]) =
      ((opsFactors p η ts l).1 *
          (if s.pad then fingerprint p η padTuple else fingerprint p η (s.rt,
            (PortAccess.mk s.isWrite s.isRam s.addr s.vr s.vw).globalIndex p, s.vr)),
        (opsFactors p η ts l).2 *
          (if s.pad then fingerprint p η padTuple else fingerprint p η (ts + activeLength l + 1,
            (PortAccess.mk s.isWrite s.isRam s.addr s.vr s.vw).globalIndex p, s.vw))) := by
  induction l generalizing ts with
  | nil => cases h : s.pad <;> simp [opsFactors, activeLength, OpSlot.port, h]
  | cons t l ih =>
    cases ht : t.pad
    · have length : activeLength (t :: l) = activeLength l + 1 := by
        simp [activeLength, OpSlot.port, ht]
      rw [length, show ts + (activeLength l + 1) + 1 = ts + 1 + activeLength l + 1 by omega]
      simp only [List.cons_append, opsFactors, ht, ih, Bool.false_eq_true, ite_false]
      simp only [mul_assoc]
    · have length : activeLength (t :: l) = activeLength l := by
        simp [activeLength, OpSlot.port, ht]
      rw [length]
      simp only [List.cons_append, opsFactors, ht, ih, ite_true]
      simp only [mul_assoc]

variable {E : Type} [CommRing E] in
/-- One more scan slot at the end: rows S2 and S3 multiply by its factor. -/
theorem scanFactor_append (p : Geometry) (η : E) (base : ℕ) (l : List ScanSlot) (c : ScanSlot) :
    scanFactor p η base (l ++ [c]) =
      scanFactor p η base l * fingerprint p η (c.stamp, base + l.length, c.value) := by
  induction l generalizing base with
  | nil => simp [scanFactor]
  | cons d l ih =>
    rw [List.length_cons, show base + (l.length + 1) = base + 1 + l.length by omega]
    simp only [List.cons_append, scanFactor, ih, mul_assoc]

/-- A step's slots are its active slots and its pad slots. -/
theorem activeCount_add_padCount (z : StepRecords) :
    activeCount z + padCount z = z.ops.length := by
  unfold activeCount padCount
  induction z.ops with
  | nil => rfl
  | cons s rest ih =>
    cases h : s.pad <;> simp [OpSlot.port, h] <;> omega

/-- All tuples of the four multisets of a step. -/
def Multisets.all (m : Multisets) : Multiset Tuple := m.read + m.write + m.initial + m.final

/-- An active operation comes from an active slot of the step: same port and
`rt`, with a write stamp after `ts` and at most `ts` plus the active count. -/
theorem mem_activeOps {o : MemOp} {ts : ℕ} {ops : List OpSlot}
    (mem : o ∈ activeOps ts ops) :
    ∃ s ∈ ops, s.port = some o.access ∧ o.rt = s.rt ∧ ts < o.wt ∧
      o.wt ≤ ts + (ops.filterMap OpSlot.port).length := by
  induction ops generalizing ts with
  | nil => simp [activeOps] at mem
  | cons s rest ih =>
    cases hp : s.port with
    | none =>
      simp only [activeOps, hp] at mem
      obtain ⟨s', hs', port, rt, lo, hi⟩ := ih mem
      have len : ((s :: rest).filterMap OpSlot.port).length =
          (rest.filterMap OpSlot.port).length := by
        simp [hp]
      exact ⟨s', List.mem_cons_of_mem _ hs', port, rt, lo, by omega⟩
    | some a =>
      simp only [activeOps, hp, List.mem_cons] at mem
      have len : ((s :: rest).filterMap OpSlot.port).length =
          (rest.filterMap OpSlot.port).length + 1 := by
        simp [hp]
      rcases mem with rfl | mem
      · exact ⟨s, by simp, hp, rfl, Nat.lt_succ_self ts, by show ts + 1 ≤ _; omega⟩
      · obtain ⟨s', hs', port, rt, lo, hi⟩ := ih mem
        exact ⟨s', List.mem_cons_of_mem _ hs', port, rt, by omega, by omega⟩

theorem mem_scanTuplesFrom {τ : Tuple} {base : ℕ} {scan : List ScanSlot}
    (mem : τ ∈ scanTuplesFrom base scan) :
    ∃ c ∈ scan, ∃ j < scan.length, τ = (c.stamp, base + j, c.value) := by
  induction scan generalizing base with
  | nil => simp [scanTuplesFrom] at mem
  | cons c rest ih =>
    simp only [scanTuplesFrom, List.mem_cons] at mem
    rcases mem with rfl | mem
    · exact ⟨c, by simp, 0, by simp, by simp⟩
    · obtain ⟨c', hc', j, hj, rfl⟩ := ih mem
      refine ⟨c', List.mem_cons_of_mem _ hc', j + 1, by simp; omega, ?_⟩
      rw [Nat.add_assoc, Nat.add_comm 1 j]

/-- Tuple ranges: every tuple of a step whose rows hold is a tuple of the geometry, with
`t < 2 ^ W_ts`, `g < R + M`, and `v < 2 ^ 32`. -/
theorem stepMultisets_small {p : Geometry} (valid : p.Valid)
    {ts idx : ℕ} {z : StepRecords} (rows : StepRows p ts z) (hidx : idx < p.n) :
    ∀ τ ∈ (stepMultisets p ts idx z).all, τ.Small p := by
  have opBound : ∀ o ∈ activeOps ts z.ops, o.rt < 2 ^ p.wTs ∧ o.wt < 2 ^ p.wTs ∧
      o.access.globalIndex p < p.cells ∧ o.access.vr < 2 ^ 32 ∧ o.access.vw < 2 ^ 32 := by
    intro o ho
    obtain ⟨s, hs, port, rt, -, hi⟩ := mem_activeOps ho
    have fit := rows.shaped.opsFit s hs
    have romRange := (rows.slots s hs).romRange
    have hpad : s.pad = false := by
      cases h : s.pad
      · rfl
      · simp [OpSlot.port, h] at port
    have access : o.access = ⟨s.isWrite, s.isRam, s.addr, s.vr, s.vw⟩ := by
      simp only [OpSlot.port, hpad] at port
      exact (Option.some.inj port).symm
    refine ⟨rt ▸ fit.2.2.2, hi.trans_lt rows.boundary, ?_, access ▸ fit.2.1, access ▸ fit.2.2.1⟩
    rw [access]
    unfold PortAccess.globalIndex Geometry.cells Geometry.ramSize
    cases hr : s.isRam
    · have := romRange hr
      simp only [Bool.false_eq_true, ite_false]
      exact Nat.lt_add_right _ this
    · have := (rows.slots s hs).ramRange hr
      unfold Geometry.ramSize at this
      simp only [ite_true]
      omega
  have scanBound : ∀ scan : List ScanSlot, scan.length = p.bScan → (∀ c ∈ scan, c.Fits p) →
      ∀ τ ∈ scanTuplesFrom (idx * p.bScan) scan, τ.Small p := by
    intro scan len fit τ hτ
    obtain ⟨c, hc, j, hj, rfl⟩ := mem_scanTuplesFrom hτ
    refine ⟨(fit c hc).2, ?_, (fit c hc).1⟩
    show idx * p.bScan + j < p.cells
    rw [← valid.exactCover]
    calc idx * p.bScan + j < (idx + 1) * p.bScan := by rw [Nat.add_mul, Nat.one_mul]; omega
      _ ≤ p.n * p.bScan := Nat.mul_le_mul_right _ hidx
  intro τ mem
  simp only [Multisets.all, stepMultisets, scanTuples, Multiset.mem_add, Multiset.mem_coe,
    List.mem_map] at mem
  rcases mem with ((⟨o, ho, rfl⟩ | ⟨o, ho, rfl⟩) | hτ) | hτ
  · obtain ⟨rt, -, g, vr, -⟩ := opBound o ho
    exact ⟨rt, g, vr⟩
  · obtain ⟨-, wt, g, -, vw⟩ := opBound o ho
    exact ⟨wt, g, vw⟩
  · exact scanBound _ rows.shaped.initialLength rows.shaped.initialFit τ hτ
  · exact scanBound _ rows.shaped.finalLength rows.shaped.finalFit τ hτ

/-! ### Independent copies: the products over `Fin copies → K` -/

section Copies

variable {K : Type} [CommRing K] {copies : ℕ}

/-- Rows O8 and O9 over `Fin copies → K` are the rows of each copy over `K`. -/
theorem opsFactors_apply (p : Geometry) (η : Fin copies → K) (ts : ℕ) (ops : List OpSlot)
    (c : Fin copies) :
    (opsFactors p η ts ops).1 c = (opsFactors p (η c) ts ops).1 ∧
      (opsFactors p η ts ops).2 c = (opsFactors p (η c) ts ops).2 := by
  induction ops generalizing ts with
  | nil => exact ⟨rfl, rfl⟩
  | cons s rest ih =>
    cases h : s.pad
    · simp only [opsFactors, h, Bool.false_eq_true, ite_false, Pi.mul_apply, fingerprint_apply,
        (ih (ts + 1)).1, (ih (ts + 1)).2, and_self]
    · simp only [opsFactors, h, ite_true, Pi.mul_apply, fingerprint_apply, (ih ts).1, (ih ts).2,
        and_self]

/-- Rows S2 and S3 over `Fin copies → K` are the rows of each copy over `K`. -/
theorem scanFactor_apply (p : Geometry) (η : Fin copies → K) (base : ℕ) (scan : List ScanSlot)
    (c : Fin copies) : scanFactor p η base scan c = scanFactor p (η c) base scan := by
  induction scan generalizing base with
  | nil => rfl
  | cons d rest ih => simp only [scanFactor, Pi.mul_apply, fingerprint_apply, ih]

end Copies

end ProtogaLattice.Protocols.Memory
