import ProtogaLattice.Proofs.Nebula.Memory.Binding
import ProtogaLattice.Proofs.Nebula.Memory.Consistency

/-!
# The reference execution's trace

Decision record: `paper/decisions/DR-029-starstream-prover.md`, unit S3. Ported from SuperNeo at
`4630ccf`, `formal/nightstream-fprime/NightstreamFPrime/Spec/Nebula/Completeness.lean` (Apache-2.0;
see `NOTICE`). Only the names and the imports differ.

The trace lemmas of SuperNeo's completeness, which DR-037's whole-run completeness
(`WholeRun.completeness`) applies to the run's steps: a reference execution replays as a trace
whose cells stay below their bounds (`Trace`, `trace_replay`, `trace_valid`), the honest slots of
each step put each access's current cell stamp in `rt` (`honestSlots`, `honestRecords`), and the
operations of any stretch of steps balance (`segment_balanced`). -/

namespace ProtogaLattice.Protocols.Memory

variable {E Digest σ : Type} [CommRing E]

/-! ### Machines of an execution -/

/-- Accesses applied without checks. -/
def replay (p : Geometry) (m : Machine) (as : List PortAccess) : Machine :=
  as.foldl (Machine.apply p) m

theorem replay_ts (p : Geometry) (m : Machine) (as : List PortAccess) :
    (replay p m as).ts = m.ts + as.length := by
  induction as generalizing m with
  | nil => rfl
  | cons a as ih =>
    show (replay p (m.apply p a) as).ts = _
    rw [ih]
    simp only [Machine.apply, List.length_cons]
    omega

theorem apply_below {p : Geometry} {m : Machine} (a : PortAccess)
    (below : ∀ g, (m.memory g).stamp ≤ m.ts) :
    ∀ g, ((m.apply p a).memory g).stamp ≤ (m.apply p a).ts := by
  intro g
  simp only [Machine.apply, Function.update_apply]
  split
  · exact le_rfl
  · exact Nat.le_succ_of_le (below g)

theorem replay_below {p : Geometry} {m : Machine} {as : List PortAccess}
    (below : ∀ g, (m.memory g).stamp ≤ m.ts) :
    ∀ g, ((replay p m as).memory g).stamp ≤ (replay p m as).ts := by
  induction as generalizing m with
  | nil => exact below
  | cons a as ih => exact ih (apply_below a below)

theorem replay_values {p : Geometry} {m : Machine} {as : List PortAccess}
    (written : ∀ a ∈ as, a.vw < 2 ^ 32) (values : ∀ g < p.cells, (m.memory g).value < 2 ^ 32) :
    ∀ g < p.cells, ((replay p m as).memory g).value < 2 ^ 32 := by
  induction as generalizing m with
  | nil => exact values
  | cons a as ih =>
    show ∀ g < p.cells, ((replay p (m.apply p a) as).memory g).value < 2 ^ 32
    refine ih (fun b hb => written b (List.mem_cons.2 (Or.inr hb))) fun g hg => ?_
    simp only [Machine.apply, Function.update_apply]
    split
    · exact written a (List.mem_cons.2 (Or.inl rfl))
    · exact values g hg

theorem accessAll_eq_some {p : Geometry} {m m' : Machine} {as : List PortAccess}
    (run : accessAll p m as = some m') : m' = replay p m as ∧ ∀ a ∈ as, a.Valid p := by
  induction as generalizing m with
  | nil =>
    have same : some m = some m' := run
    exact ⟨(Option.some.inj same).symm, by simp⟩
  | cons a as ih =>
    unfold accessAll at run
    rw [List.foldlM_cons] at run
    unfold access at run
    split_ifs at run with h
    · have rest : accessAll p (m.apply p a) as = some m' := run
      obtain ⟨eq, valid⟩ := ih rest
      refine ⟨eq, fun b hb => ?_⟩
      rcases List.mem_cons.1 hb with rfl | hb
      · exact h.1
      · exact valid b hb
    · cases run

theorem honestOps_append (p : Geometry) (m : Machine) (as bs : List PortAccess) :
    honestOps p m (as ++ bs) = honestOps p m as ++ honestOps p (replay p m as) bs := by
  induction as generalizing m with
  | nil => rfl
  | cons a as ih =>
    show _ :: honestOps p (m.apply p a) (as ++ bs) = _ :: (honestOps p (m.apply p a) as ++ _)
    rw [ih]
    rfl

/-- The accesses of step `i`. -/
def stepAccesses (steps : List (List (Option PortAccess))) (i : ℕ) : List PortAccess :=
  (steps.getD i []).filterMap id

theorem stepAccesses_cons_succ (ports : List (Option PortAccess))
    (rest : List (List (Option PortAccess))) (i : ℕ) :
    stepAccesses (ports :: rest) (i + 1) = stepAccesses rest i := by
  simp [stepAccesses]

theorem getD_mem {steps : List (List (Option PortAccess))} {i : ℕ}
    (hi : i < steps.length) : steps.getD i [] ∈ steps := by
  rw [List.getD_eq_getElem?_getD, List.getElem?_eq_getElem hi, Option.getD_some]
  exact List.getElem_mem hi

/-- The machine before step `i`, from `m`. -/
def machineAt (p : Geometry) (m : Machine) (steps : List (List (Option PortAccess))) :
    ℕ → Machine
  | 0 => m
  | i + 1 => replay p (machineAt p m steps i) (stepAccesses steps i)

theorem machineAt_cons (p : Geometry) (m : Machine) (ports : List (Option PortAccess))
    (rest : List (List (Option PortAccess))) :
    ∀ i, machineAt p m (ports :: rest) (i + 1) =
      machineAt p (replay p m (ports.filterMap id)) rest i
  | 0 => rfl
  | i + 1 => by
    show replay p (machineAt p m (ports :: rest) (i + 1)) (stepAccesses (ports :: rest) (i + 1)) =
      replay p (machineAt p (replay p m (ports.filterMap id)) rest i) (stepAccesses rest i)
    rw [machineAt_cons p m ports rest i, stepAccesses_cons_succ]

theorem executes_trace {p : Geometry} {app : Application p σ} {s s' : σ} {m m' : Machine}
    {steps : List (List (Option PortAccess))} (exec : Executes p app s m steps s' m') :
    (∀ i < steps.length,
        accessAll p (machineAt p m steps i) (stepAccesses steps i) =
          some (machineAt p m steps (i + 1))) ∧
      machineAt p m steps steps.length = m' ∧
      ∃ st : ℕ → σ, st 0 = s ∧
        (∀ i < steps.length, app.Step (st i) (steps.getD i []) (st (i + 1))) ∧
        st steps.length = s' := by
  induction exec with
  | nil s m =>
    exact ⟨fun i hi => absurd hi (Nat.not_lt_zero i), rfl, fun _ => s, rfl,
      fun i hi => absurd hi (Nat.not_lt_zero i), rfl⟩
  | @step s₁ s₂ s₃ m₁ m₂ m₃ ports rest hstep hacc _ ih =>
    obtain ⟨next, last, st, st0, stStep, stLast⟩ := ih
    have hm : replay p m₁ (ports.filterMap id) = m₂ := (accessAll_eq_some hacc).1.symm
    refine ⟨fun i hi => ?_, ?_, fun i => match i with | 0 => s₁ | i + 1 => st i, rfl,
      fun i hi => ?_, stLast⟩
    · cases i with
      | zero =>
        show accessAll p m₁ (ports.filterMap id) = some (replay p m₁ (ports.filterMap id))
        rw [hm]
        exact hacc
      | succ i =>
        rw [machineAt_cons, machineAt_cons, hm, stepAccesses_cons_succ]
        exact next i (Nat.lt_of_succ_lt_succ hi)
    · show machineAt p m₁ (ports :: rest) (rest.length + 1) = m₃
      rw [machineAt_cons, hm]
      exact last
    · cases i with
      | zero =>
        show app.Step s₁ ports (st 0)
        rw [st0]
        exact hstep
      | succ i =>
        rw [List.getD_cons_succ]
        exact stStep i (Nat.lt_of_succ_lt_succ hi)

/-- Machines `ms i` before each step `i` of an execution: each step's accesses
run on the machine before it. -/
structure Trace (p : Plan) (steps : List (List (Option PortAccess)))
    (ms : ℕ → Machine) : Prop where
  start : ms 0 = initialMachine p
  next : ∀ i < steps.length, accessAll p.toGeometry (ms i) (stepAccesses steps i) = some (ms (i + 1))

section Trace

variable {p : Plan} {steps : List (List (Option PortAccess))} {ms : ℕ → Machine}

theorem trace_replay (tr : Trace p steps ms) {i : ℕ} (hi : i < steps.length) :
    ms (i + 1) = replay p.toGeometry (ms i) (stepAccesses steps i) :=
  (accessAll_eq_some (tr.next i hi)).1

theorem trace_valid (tr : Trace p steps ms) {i : ℕ} (hi : i < steps.length) :
    ∀ a ∈ stepAccesses steps i, a.Valid p.toGeometry :=
  (accessAll_eq_some (tr.next i hi)).2

theorem trace_ts_succ (tr : Trace p steps ms) {i : ℕ} (hi : i < steps.length) :
    (ms (i + 1)).ts = (ms i).ts + (stepAccesses steps i).length := by
  rw [trace_replay tr hi, replay_ts]

theorem trace_below (tr : Trace p steps ms) :
    ∀ i ≤ steps.length, ∀ g, ((ms i).memory g).stamp ≤ (ms i).ts
  | 0, _ => by
    intro g
    rw [tr.start]
    show (initialMemory p g).stamp ≤ 0
    unfold initialMemory
    split <;> exact le_rfl
  | i + 1, hi => by
    rw [trace_replay tr hi]
    exact replay_below (trace_below tr i (Nat.le_of_succ_le hi))

theorem trace_ts_le (width : ∀ ports ∈ steps, ports.length = p.bOps)
    (tr : Trace p steps ms) : ∀ i ≤ steps.length, (ms i).ts ≤ i * p.bOps
  | 0, _ => by
    rw [tr.start]
    exact Nat.zero_le _
  | i + 1, hi => by
    have step : (stepAccesses steps i).length ≤ p.bOps := by
      rw [← width _ (getD_mem hi)]
      exact List.length_filterMap_le _ _
    have before := trace_ts_le width tr i (Nat.le_of_succ_le hi)
    rw [trace_ts_succ tr hi, Nat.add_one_mul]
    omega

theorem trace_ts_lt (width : ∀ ports ∈ steps, ports.length = p.bOps)
    (bound : steps.length * p.bOps < 2 ^ p.wTs) (tr : Trace p steps ms) {i : ℕ}
    (hi : i ≤ steps.length) : (ms i).ts < 2 ^ p.wTs :=
  lt_of_le_of_lt ((trace_ts_le width tr i hi).trans (Nat.mul_le_mul_right _ hi)) bound

theorem trace_values (valid : p.Valid) (tr : Trace p steps ms) :
    ∀ i ≤ steps.length, ∀ g < p.cells, ((ms i).memory g).value < 2 ^ 32
  | 0, _ => fun g hg => by
    rw [tr.start]
    exact (initialMemory_fits valid g hg).1
  | i + 1, hi => by
    rw [trace_replay tr hi]
    exact replay_values (fun a ha => (trace_valid tr hi a ha).2.2.1)
      (trace_values valid tr i (Nat.le_of_succ_le hi))

theorem trace_fits (valid : p.Valid) (width : ∀ ports ∈ steps, ports.length = p.bOps)
    (bound : steps.length * p.bOps < 2 ^ p.wTs) (tr : Trace p steps ms) {i : ℕ}
    (hi : i ≤ steps.length) : (ms i).memory.Fits p.toGeometry := fun g hg =>
  ⟨trace_values valid tr i hi g hg,
    lt_of_le_of_lt (trace_below tr i hi g) (trace_ts_lt width bound tr hi)⟩

end Trace

/-! ### Honest records -/

/-- The operation slots of one step: the pad slot for an inactive port, and the
access with the current stamp of its cell for an active port. -/
def honestSlots (p : Geometry) : Machine → List (Option PortAccess) → List OpSlot
  | _, [] => []
  | m, none :: rest => OpSlot.padSlot :: honestSlots p m rest
  | m, some a :: rest =>
    ⟨false, a.isWrite, a.isRam, a.addr, a.vr, a.vw, (m.memory (a.globalIndex p)).stamp⟩ ::
      honestSlots p (m.apply p a) rest

theorem honestSlots_ports (p : Geometry) (m : Machine) (ports : List (Option PortAccess)) :
    (honestSlots p m ports).map OpSlot.port = ports := by
  induction ports generalizing m with
  | nil => rfl
  | cons port rest ih =>
    cases port with
    | none => simp [honestSlots, OpSlot.port, OpSlot.padSlot, ih]
    | some a =>
      simp only [honestSlots, List.map_cons, ih]
      rfl

theorem honestSlots_length (p : Geometry) (m : Machine) (ports : List (Option PortAccess)) :
    (honestSlots p m ports).length = ports.length := by
  simpa using congrArg List.length (honestSlots_ports p m ports)

theorem honestSlots_filterMap (p : Geometry) (m : Machine)
    (ports : List (Option PortAccess)) :
    (honestSlots p m ports).filterMap OpSlot.port = ports.filterMap id := by
  conv_rhs => rw [← honestSlots_ports p m ports]
  rw [List.filterMap_map]
  rfl

theorem activeOps_honestSlots (p : Geometry) (m : Machine)
    (ports : List (Option PortAccess)) :
    activeOps m.ts (honestSlots p m ports) = honestOps p m (ports.filterMap id) := by
  induction ports generalizing m with
  | nil => rfl
  | cons port rest ih =>
    cases port with
    | none => exact ih m
    | some a =>
      show (⟨⟨a.isWrite, a.isRam, a.addr, a.vr, a.vw⟩, (m.memory (a.globalIndex p)).stamp,
          m.ts + 1⟩ : MemOp) :: activeOps (m.apply p a).ts (honestSlots p (m.apply p a) rest) =
        ⟨a, (m.memory (a.globalIndex p)).stamp, m.ts + 1⟩ ::
          honestOps p (m.apply p a) (rest.filterMap id)
      rw [ih]

theorem padSlot_fits_rows (p : Geometry) : OpSlot.padSlot.Fits p ∧ OpSlot.padSlot.Rows p :=
  ⟨⟨Nat.two_pow_pos _, Nat.two_pow_pos _, Nat.two_pow_pos _, Nat.two_pow_pos _⟩,
    ⟨fun _ => rfl, fun h => absurd h (by decide), fun _ => Nat.two_pow_pos _,
      fun h => absurd h (by decide), fun _ => rfl⟩⟩

theorem activeSlot_fits_rows {p : Geometry} {a : PortAccess}
    (ok : a.Valid p) {t : ℕ} (ht : t < 2 ^ p.wTs) :
    (OpSlot.mk false a.isWrite a.isRam a.addr a.vr a.vw t).Fits p ∧
      (OpSlot.mk false a.isWrite a.isRam a.addr a.vr a.vw t).Rows p := by
  obtain ⟨range, vr, vw, keeps, noRom⟩ := ok
  have rom : a.isRam = false → a.addr < p.romSize := fun h => by simpa [h] using range
  have ram : a.isRam = true → a.addr < p.ramSize := fun h => by simpa [h] using range
  have addr : a.addr < 2 ^ p.addrWidth := by
    cases h : a.isRam
    · exact lt_of_lt_of_le (rom h) (Nat.pow_le_pow_right Nat.zero_lt_two (le_max_left _ _))
    · exact lt_of_lt_of_le (ram h) (Nat.pow_le_pow_right Nat.zero_lt_two (le_max_right _ _))
  exact ⟨⟨addr, vr, vw, ht⟩, ⟨keeps, noRom, rom, ram, fun h => by simp at h⟩⟩

theorem honestSlots_fit {p : Geometry} {m : Machine}
    {ports : List (Option PortAccess)} (below : ∀ g, (m.memory g).stamp ≤ m.ts)
    (bound : m.ts + (ports.filterMap id).length < 2 ^ p.wTs)
    (accessValid : ∀ a ∈ ports.filterMap id, a.Valid p) :
    ∀ s ∈ honestSlots p m ports, s.Fits p ∧ s.Rows p := by
  induction ports generalizing m with
  | nil => intro s hs; cases hs
  | cons port rest ih =>
    intro s hs
    cases port with
    | none =>
      rcases List.mem_cons.1 hs with rfl | hs
      · exact padSlot_fits_rows p
      · exact ih below bound accessValid s hs
    | some a =>
      have bound' : m.ts + ((rest.filterMap id).length + 1) < 2 ^ p.wTs := bound
      have accessValid' : ∀ b ∈ a :: rest.filterMap id, b.Valid p := accessValid
      rcases List.mem_cons.1 hs with rfl | hs
      · have stamp := below (a.globalIndex p)
        exact activeSlot_fits_rows (accessValid' a (List.mem_cons.2 (Or.inl rfl)))
          (by omega)
      · refine ih (apply_below a below) ?_ (fun b hb => accessValid' b (List.mem_cons.2 (Or.inr hb)))
          s hs
        show m.ts + 1 + (rest.filterMap id).length < 2 ^ p.wTs
        omega

/-- The records of step `i`: its slots, and chunk `i mod N` of the snapshots at
the open and the close of its segment. -/
def honestRecords (p : Geometry) (ms : ℕ → Machine) (steps : List (List (Option PortAccess)))
    (i : ℕ) : StepRecords :=
  ⟨honestSlots p (ms i) (steps.getD i []), scanOf p (ms (i / p.n * p.n)).memory (i % p.n),
    scanOf p (ms ((i / p.n + 1) * p.n)).memory (i % p.n)⟩

theorem activeCount_honestRecords (p : Geometry) (ms : ℕ → Machine)
    (steps : List (List (Option PortAccess))) (i : ℕ) :
    activeCount (honestRecords p ms steps i) = (stepAccesses steps i).length := by
  rw [activeCount, show (honestRecords p ms steps i).ops = honestSlots p (ms i) (steps.getD i [])
    from rfl, honestSlots_filterMap]
  rfl

section Segment

variable {p : Plan} {steps : List (List (Option PortAccess))} {ms : ℕ → Machine} {S : ℕ}

theorem segment_accessAll (tr : Trace p steps ms) :
    ∀ len i₀, i₀ + len ≤ steps.length →
      accessAll p.toGeometry (ms i₀) ((List.range' i₀ len).flatMap (stepAccesses steps)) =
        some (ms (i₀ + len))
  | 0, _, _ => rfl
  | len + 1, i₀, h => by
    have hi : i₀ < steps.length := by omega
    rw [List.range'_succ, List.flatMap_cons, accessAll_append, tr.next i₀ hi,
      show i₀ + (len + 1) = i₀ + 1 + len by omega]
    exact segment_accessAll tr len (i₀ + 1) (by omega)

theorem segment_ops (tr : Trace p steps ms) :
    ∀ len i₀, i₀ + len ≤ steps.length →
      segmentOps (ms i₀).ts ((List.range' i₀ len).map (honestRecords p.toGeometry ms steps)) =
        honestOps p.toGeometry (ms i₀) ((List.range' i₀ len).flatMap (stepAccesses steps))
  | 0, _, _ => rfl
  | len + 1, i₀, h => by
    have hi : i₀ < steps.length := by omega
    rw [List.range'_succ, List.map_cons, List.flatMap_cons, segmentOps, honestOps_append,
      activeCount_honestRecords, ← trace_ts_succ tr hi, ← trace_replay tr hi,
      segment_ops tr len (i₀ + 1) (by omega),
      show (honestRecords p.toGeometry ms steps i₀).ops = honestSlots p.toGeometry (ms i₀) (steps.getD i₀ []) from rfl,
      activeOps_honestSlots]
    rfl

/-- The honest operations of consecutive steps balance the chunks of the memories before and
after them. -/
theorem segment_balanced (valid : p.Valid) (tr : Trace p steps ms) {len i₀ : ℕ}
    (h : i₀ + len ≤ steps.length) :
    chunkTuples p.toGeometry 0 (scansOf p.toGeometry (ms i₀).memory) +
        (((segmentOps (ms i₀).ts ((List.range' i₀ len).map (honestRecords p.toGeometry ms steps))).map
          (MemOp.write p.toGeometry) : List Tuple) : Multiset Tuple) =
      (((segmentOps (ms i₀).ts ((List.range' i₀ len).map (honestRecords p.toGeometry ms steps))).map
          (MemOp.read p.toGeometry) : List Tuple) : Multiset Tuple) +
        chunkTuples p.toGeometry 0 (scansOf p.toGeometry (ms (i₀ + len)).memory) := by
  obtain ⟨-, -, -, balanced, -, -⟩ := honest_balanced p.toGeometry (trace_below tr i₀ (by omega))
    (segment_accessAll tr len i₀ h)
  rw [chunkTuples_scansOf valid.toValid, chunkTuples_scansOf valid.toValid, segment_ops tr len i₀ h]
  exact balanced

end Segment

/-! ### The honest run -/

section Run

omit [CommRing E]

variable {ctx : Context E Digest} {steps : List (List (Option PortAccess))} {ms : ℕ → Machine}
  {st : ℕ → σ}

theorem sum_activeCount (tr : Trace ctx.plan steps ms) :
    ∀ i ≤ steps.length,
      ((List.range i).map fun j => activeCount (honestRecords ctx.plan.toGeometry ms steps j)).sum = (ms i).ts
  | 0, _ => by
    rw [tr.start]
    rfl
  | i + 1, hi => by
    rw [List.range_succ, List.map_append, List.sum_append,
      sum_activeCount tr i (Nat.le_of_succ_le hi), trace_ts_succ tr hi,
      ← activeCount_honestRecords ctx.plan.toGeometry ms steps i]
    simp

end Run

end ProtogaLattice.Protocols.Memory
