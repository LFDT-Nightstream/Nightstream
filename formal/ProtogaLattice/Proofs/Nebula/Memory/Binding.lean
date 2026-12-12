import ProtogaLattice.Spec.Nebula.Memory.Setup

/-!
# Scan memories and the binding of the memory chains

Decision record: `paper/decisions/DR-029-starstream-prover.md`, unit S3. Ported from SuperNeo at
`4630ccf`, `formal/nightstream-fprime/NightstreamFPrime/Spec/Nebula/Binding.lean` (Apache-2.0; see
`NOTICE`). Only the names and the imports differ, except as follows. A lane
has fewer than `q` elements on a geometry that fits the field (`Geometry.FitsField`).

Owns packing and chain binding: equal chain roots over shaped records give equal records, or a
collision between the two chain computations. It also owns the scan memory, the memory that IS or
FS chunks describe: a segment's in SuperNeo, the whole run's in DR-037. -/

namespace ProtogaLattice.Protocols.Memory

variable {E Digest σ : Type} [CommRing E]

/-- The scan chunks of a memory: chunk `j` holds the cells `j · B_scan + i`. -/
def scansOf (p : Geometry) (mem : Mem) : List (List ScanSlot) := (List.range p.n).map (scanOf p mem)

/-- The memory that scan chunks describe: cell `g` is slot `g mod B_scan` of
chunk `g / B_scan`. -/
def scanMemory (p : Geometry) (scans : List (List ScanSlot)) : Mem := fun g =>
  let c := (scans.getD (g / p.bScan) []).getD (g % p.bScan) ⟨0, 0⟩
  ⟨c.value, c.stamp⟩

/-- Cells below `R + M` hold 32-bit values and stamps below `2 ^ W_ts`. -/
def Mem.Fits (p : Geometry) (mem : Mem) : Prop :=
  ∀ g < p.cells, (mem g).value < 2 ^ 32 ∧ (mem g).stamp < 2 ^ p.wTs

/-- Scan chunks of the plan's shape. -/
def ScansShaped (p : Geometry) (scans : List (List ScanSlot)) : Prop :=
  ∀ c ∈ scans, c.length = p.bScan ∧ ∀ s ∈ c, s.Fits p

/-- Operation lanes of the plan's shape. -/
def OpsShaped (p : Geometry) (ops : List (List OpSlot)) : Prop :=
  ∀ c ∈ ops, c.length = p.bOps ∧ ∀ s ∈ c, s.Fits p

/-- The number of packed elements of each lane of a step (SuperNeo's SPEC.md section 7.2 and section 7.4). -/
def Geometry.laneLength (p : Geometry) : Lane → ℕ
  | .ops => packedLength (p.bOps * p.opWidth)
  | .mem => packedLength (p.bScan * p.scanWidth)

/-- The active operations of consecutive steps from timestamp `ts`. -/
def segmentOps (ts : ℕ) : List StepRecords → List MemOp
  | [] => []
  | z :: rest => activeOps ts z.ops ++ segmentOps (ts + activeCount z) rest

/-- The scan tuples of consecutive chunks from step index `idx`. -/
def chunkTuples (p : Geometry) : ℕ → List (List ScanSlot) → Multiset Tuple
  | _, [] => 0
  | idx, c :: rest => (scanTuples p idx c : Multiset Tuple) + chunkTuples p (idx + 1) rest

theorem activeOps_access (ts : ℕ) (ops : List OpSlot) :
    (activeOps ts ops).map MemOp.access = ops.filterMap OpSlot.port := by
  induction ops generalizing ts with
  | nil => rfl
  | cons s rest ih =>
    cases h : s.port <;> simp [activeOps, h, ih]

theorem activeOps_wt (ts : ℕ) (ops : List OpSlot) (k : ℕ)
    (hk : k < (activeOps ts ops).length) : ((activeOps ts ops)[k]).wt = ts + k + 1 := by
  induction ops generalizing ts k with
  | nil => simp [activeOps] at hk
  | cons s rest ih =>
    cases h : s.port with
    | none =>
      simp only [activeOps, h] at hk ⊢
      exact ih ts k hk
    | some a =>
      simp only [activeOps, h] at hk ⊢
      cases k with
      | zero => rfl
      | succ k =>
        simp only [List.getElem_cons_succ]
        rw [ih (ts + 1) k (by simpa using hk)]
        omega

/-- Write stamps are consecutive from `ts + 1` (row O2, carried `ts`). -/
theorem segmentOps_wt (ts : ℕ) (rs : List StepRecords) (k : ℕ)
    (hk : k < (segmentOps ts rs).length) :
    ((segmentOps ts rs).get ⟨k, hk⟩).wt = ts + k + 1 := by
  induction rs generalizing ts k with
  | nil => simp [segmentOps] at hk
  | cons z rest ih =>
    have hlen : (activeOps ts z.ops).length = activeCount z := activeOps_length ts z
    simp only [List.get_eq_getElem, segmentOps] at hk ⊢
    rw [List.getElem_append]
    split_ifs with h
    · exact activeOps_wt ts z.ops k h
    · have hk' : k - (activeOps ts z.ops).length <
          (segmentOps (ts + activeCount z) rest).length := by
        rw [List.length_append] at hk
        omega
      have := ih (ts + activeCount z) _ hk'
      simp only [List.get_eq_getElem] at this
      rw [this]
      omega

theorem segmentOps_length (ts : ℕ) (rs : List StepRecords) :
    (segmentOps ts rs).length = (rs.map activeCount).sum := by
  induction rs generalizing ts with
  | nil => rfl
  | cons z rest ih =>
    rw [segmentOps, List.length_append, ih, activeOps_length, List.map_cons, List.sum_cons]

theorem segmentOps_access (ts : ℕ) (rs : List StepRecords) :
    (segmentOps ts rs).map MemOp.access = rs.flatMap fun z => z.ops.filterMap OpSlot.port := by
  induction rs generalizing ts with
  | nil => rfl
  | cons z rest ih =>
    rw [segmentOps, List.map_append, ih, activeOps_access, List.flatMap_cons]

theorem scanTuplesFrom_range' (mem : Mem) (base n : ℕ) :
    scanTuplesFrom base ((List.range' base n).map fun g => ⟨(mem g).value, (mem g).stamp⟩) =
      (List.range' base n).map fun g => ((mem g).stamp, g, (mem g).value) := by
  induction n generalizing base with
  | zero => rfl
  | succ n ih => simp only [List.range'_succ, List.map_cons, scanTuplesFrom, ih]

theorem scanOf_eq (p : Geometry) (mem : Mem) (j : ℕ) :
    scanOf p mem j = (List.range' (j * p.bScan) p.bScan).map fun g =>
      (⟨(mem g).value, (mem g).stamp⟩ : ScanSlot) := by
  apply List.ext_getElem (by simp [scanOf])
  intro i h₁ h₂
  simp [scanOf, List.getElem_range']

theorem chunkTuples_range' (p : Geometry) (mem : Mem) (idx k : ℕ) :
    chunkTuples p idx ((List.range' idx k).map (scanOf p mem)) =
      (((List.range' (idx * p.bScan) (k * p.bScan)).map fun g =>
        ((mem g).stamp, g, (mem g).value) : List Tuple) : Multiset Tuple) := by
  induction k generalizing idx with
  | zero => simp [chunkTuples]
  | succ k ih =>
    have e₁ : (idx + 1) * p.bScan = idx * p.bScan + 1 * p.bScan := by ring
    have e₂ : (k + 1) * p.bScan = p.bScan + k * p.bScan := by ring
    rw [List.range'_succ, List.map_cons, chunkTuples, ih, scanTuples, scanOf_eq,
      scanTuplesFrom_range', Multiset.coe_add, ← List.map_append, e₁, e₂, List.range'_append]

/-- The scan tuples of a memory's own chunks are its snapshot (exact cover). -/
theorem chunkTuples_scansOf {p : Geometry} (valid : p.Valid) (mem : Mem) :
    chunkTuples p 0 (scansOf p mem) = snapshot p mem := by
  rw [scansOf, List.range_eq_range', chunkTuples_range', Nat.zero_mul, valid.exactCover, snapshot,
    List.range_eq_range']

theorem initialMemory_fits {p : Plan} (valid : p.Valid) : (initialMemory p).Fits p.toGeometry := by
  intro g hg
  unfold initialMemory
  split_ifs with h
  · exact ⟨valid.romWords g h, Nat.two_pow_pos _⟩
  · refine ⟨valid.ramWords _ ?_, Nat.two_pow_pos _⟩
    have : g < p.romSize + p.ramSize := hg
    omega

theorem cell_lt {p : Geometry} (valid : p.Valid) {j i : ℕ} (hj : j < p.n) (hi : i < p.bScan) :
    j * p.bScan + i < p.cells := by
  rw [← valid.exactCover]
  calc j * p.bScan + i < j * p.bScan + p.bScan := by omega
    _ = (j + 1) * p.bScan := by ring
    _ ≤ p.n * p.bScan := Nat.mul_le_mul_right _ hj

theorem scansOf_shaped {p : Geometry} (valid : p.Valid) {mem : Mem} (fits : mem.Fits p) :
    ScansShaped p (scansOf p mem) := by
  intro c hc
  simp only [scansOf, List.mem_map, List.mem_range] at hc
  obtain ⟨j, hj, rfl⟩ := hc
  refine ⟨by simp [scanOf], fun s hs => ?_⟩
  simp only [scanOf, List.mem_map, List.mem_range] at hs
  obtain ⟨i, hi, rfl⟩ := hs
  exact fits _ (cell_lt valid hj hi)

theorem memoryLanes_eq (p : Geometry) (mem : Mem) :
    memoryLanes p mem = (scansOf p mem).map fun c => pack (scanLane p c) := by
  rw [memoryLanes, scansOf, List.map_map]
  rfl

/-- The scan memory of a memory's own chunks agrees with it below `R + M`. -/
theorem scanMemory_scansOf {p : Geometry} (valid : p.Valid) (mem : Mem) :
    Set.EqOn (scanMemory p (scansOf p mem)) mem (Set.Iio p.cells) := by
  intro g hg
  have hb := valid.positive.2.1
  have hj : g / p.bScan < p.n := by
    rw [Nat.div_lt_iff_lt_mul hb, valid.exactCover]
    exact hg
  have hi : g % p.bScan < p.bScan := Nat.mod_lt _ hb
  simp [scanMemory, scansOf, scanOf, List.getD_eq_getElem?_getD, hj, hi, Nat.div_add_mod']

theorem div_mod_cell {b j i : ℕ} (hi : i < b) :
    (j * b + i) / b = j ∧ (j * b + i) % b = i := by
  have hb : 0 < b := Nat.lt_of_le_of_lt (Nat.zero_le _) hi
  rw [Nat.add_comm, Nat.add_mul_div_right _ _ hb, Nat.div_eq_of_lt hi, Nat.zero_add,
    Nat.add_mul_mod_self_right, Nat.mod_eq_of_lt hi]
  exact ⟨rfl, rfl⟩

/-- A memory that agrees with the scan memory of shaped chunks has those
chunks as its own. -/
theorem scansOf_scanMemory {p : Geometry} (valid : p.Valid) {scans : List (List ScanSlot)}
    (length : scans.length = p.n) (shaped : ScansShaped p scans) {mem : Mem}
    (agree : Set.EqOn mem (scanMemory p scans) (Set.Iio p.cells)) :
    scansOf p mem = scans := by
  apply List.ext_getElem (by simp [scansOf, length])
  intro j h₁ h₂
  have hj : j < p.n := length ▸ h₂
  have hlen := (shaped _ (List.getElem_mem h₂)).1
  apply List.ext_getElem (by simp [scansOf, scanOf, hlen])
  intro i h₃ h₄
  have hi : i < p.bScan := hlen ▸ h₄
  obtain ⟨hdiv, hmod⟩ := div_mod_cell (j := j) hi
  simp only [scansOf, scanOf, List.getElem_map, List.getElem_range]
  rw [agree (cell_lt valid hj hi)]
  simp [scanMemory, hdiv, hmod, List.getD_eq_getElem?_getD, h₂, h₄]

theorem eq_of_map_eq {α β : Type} {f : α → β} {xs ys : List α}
    (inj : ∀ a ∈ xs, ∀ b ∈ ys, f a = f b → a = b) (same : xs.map f = ys.map f) : xs = ys := by
  induction xs generalizing ys with
  | nil => cases ys with
    | nil => rfl
    | cons => simp at same
  | cons x xs ih => cases ys with
    | nil => simp at same
    | cons y ys =>
      simp only [List.map_cons, List.cons.injEq] at same
      rw [inj x (by simp) y (by simp) same.1,
        ih (fun a ha b hb => inj a (by simp [ha]) b (by simp [hb])) same.2]

theorem scanLane_length (p : Geometry) (c : List ScanSlot) :
    (scanLane p c).length = c.length * p.scanWidth := by
  simp [scanLane, List.length_flatMap, ScanSlot.bits_length]

theorem opsLane_length (p : Geometry) (c : List OpSlot) :
    (opsLane p c).length = c.length * p.opWidth := by
  simp [opsLane, List.length_flatMap, OpSlot.bits_length]

/-- Every packed lane of a geometry that fits the field has fewer than `q` elements. -/
theorem Geometry.laneLength_lt {p : Geometry} {q : ℕ} (fits : p.FitsField q) (lane : Lane) :
    p.laneLength lane < q := by
  have shrink : ∀ n, packedLength n ≤ n := fun n => by unfold packedLength; omega
  cases lane
  · exact (shrink _).trans_lt fits.laneBits.1
  · exact (shrink _).trans_lt fits.laneBits.2

/-- Packed scan lanes of shaped chunks have the plan's length and elements
below `2 ^ 63`. -/
theorem scanLanes_shape {p : Geometry} {scans : List (List ScanSlot)} (shaped : ScansShaped p scans) :
    ∀ P ∈ scans.map (fun c => pack (scanLane p c)),
      P.length = p.laneLength .mem ∧ ∀ x ∈ P, x < 2 ^ 63 := by
  intro P member
  obtain ⟨c, hc, rfl⟩ := List.mem_map.1 member
  refine ⟨?_, pack_lt _⟩
  rw [pack_length, scanLane_length, (shaped c hc).1]
  rfl

/-- Packed operation lanes of shaped slots have the plan's length and elements
below `2 ^ 63`. -/
theorem opsLanes_shape {p : Geometry} {ops : List (List OpSlot)} (shaped : OpsShaped p ops) :
    ∀ P ∈ ops.map (fun c => pack (opsLane p c)),
      P.length = p.laneLength .ops ∧ ∀ x ∈ P, x < 2 ^ 63 := by
  intro P member
  obtain ⟨c, hc, rfl⟩ := List.mem_map.1 member
  refine ⟨?_, pack_lt _⟩
  rw [pack_length, opsLane_length, (shaped c hc).1]
  rfl

/-- Packing and chain binding for scan chunks. -/
theorem scans_eq_or_collision (H : HashInput Digest → Digest) (p : Geometry) (pd : Digest)
    {xs ys : List (List ScanSlot)} (shapedX : ScansShaped p xs) (shapedY : ScansShaped p ys)
    (same : chainRoot H .mem pd (xs.map fun c => pack (scanLane p c)) =
      chainRoot H .mem pd (ys.map fun c => pack (scanLane p c))) :
    xs = ys ∨ CollisionIn H (chainInputs H .mem pd (xs.map fun c => pack (scanLane p c)))
      (chainInputs H .mem pd (ys.map fun c => pack (scanLane p c))) := by
  refine (chainRoot_eq_or_collision H .mem pd same).imp_left fun lanes => ?_
  refine eq_of_map_eq (fun a ha b hb packed => ?_) lanes
  obtain ⟨lengthA, fitA⟩ := shapedX a ha
  obtain ⟨lengthB, fitB⟩ := shapedY b hb
  exact scanLane_injective fitA fitB (lengthA.trans lengthB.symm)
    (pack_injective (by rw [scanLane_length, scanLane_length, lengthA, lengthB]) packed)

/-- Packing and chain binding for operation lanes. -/
theorem ops_eq_or_collision (H : HashInput Digest → Digest) (p : Geometry) (pd : Digest)
    {xs ys : List (List OpSlot)} (shapedX : OpsShaped p xs) (shapedY : OpsShaped p ys)
    (same : chainRoot H .ops pd (xs.map fun c => pack (opsLane p c)) =
      chainRoot H .ops pd (ys.map fun c => pack (opsLane p c))) :
    xs = ys ∨ CollisionIn H (chainInputs H .ops pd (xs.map fun c => pack (opsLane p c)))
      (chainInputs H .ops pd (ys.map fun c => pack (opsLane p c))) := by
  refine (chainRoot_eq_or_collision H .ops pd same).imp_left fun lanes => ?_
  refine eq_of_map_eq (fun a ha b hb packed => ?_) lanes
  obtain ⟨lengthA, fitA⟩ := shapedX a ha
  obtain ⟨lengthB, fitB⟩ := shapedY b hb
  exact opsLane_injective fitA fitB (lengthA.trans lengthB.symm)
    (pack_injective (by rw [opsLane_length, opsLane_length, lengthA, lengthB]) packed)

/-- Every input of the `D_init` chain is canonical. -/
theorem initialInputs_canonical {p : Plan} (valid : p.Valid) (H : HashInput Digest → Digest)
    (pd : Digest) :
    ∀ x ∈ chainInputs H .mem pd (memoryLanes p.toGeometry (initialMemory p)),
      x.Canonical p.laneLength p.n := by
  rw [memoryLanes_eq]
  exact chainInputs_canonical _ _ _ (by simp [scansOf])
    (scanLanes_shape (scansOf_shaped valid.toValid (initialMemory_fits valid)))

omit [CommRing E] in
/-- IS chunks of the plan's shape whose chain root is `D_init` are the chunks of the plan images,
or their chain and the `D_init` chain collide. -/
theorem initialScans_eq_or_collision {ctx : Context E Digest} (valid : ctx.plan.Valid)
    {scans : List (List ScanSlot)} (shaped : ScansShaped ctx.plan.toGeometry scans)
    (root : chainRoot ctx.hash .mem ctx.planDigest
      (scans.map fun c => pack (scanLane ctx.plan.toGeometry c)) = ctx.initRoot) :
    scans = scansOf ctx.plan.toGeometry (initialMemory ctx.plan) ∨
      CollisionIn ctx.hash
        (chainInputs ctx.hash .mem ctx.planDigest
          (scans.map fun c => pack (scanLane ctx.plan.toGeometry c)))
        (chainInputs ctx.hash .mem ctx.planDigest
          (memoryLanes ctx.plan.toGeometry (initialMemory ctx.plan))) := by
  rw [memoryLanes_eq]
  refine scans_eq_or_collision ctx.hash ctx.plan.toGeometry ctx.planDigest shaped
    (scansOf_shaped valid.toValid (initialMemory_fits valid)) ?_
  rw [root, ← memoryLanes_eq]
  rfl

end ProtogaLattice.Protocols.Memory
