import ProtogaLattice.Proofs.Nebula.Memory.Binding

/-!
# The whole-run memory check: one open, the steps' operation slots, one close

Decision record: `paper/decisions/DR-037-whole-run-memory.md`, plan item 1. The run opens once, with
one proposal, and closes once, after its last step. The challenge input is SuperNeo's at
segment index `0` (`etaInput`). A step carries only its operation slots: it checks their rows,
extends the ops chain and multiplies the read and write products. The close reads the IS and FS
chunks of the whole memory, in the order and at the chunk indices of a SuperNeo segment's steps,
so `Context.initRoot` and the final memory root keep their values.

Owns the whole-run carry, its acceptance, the run view that the security proofs read, and the
lifecycle theorem: the steps and the close of a run succeed exactly when its view passes the close
checks with its challenge. Guards use classical decisions. -/

namespace ProtogaLattice.Protocols.Memory.WholeRun

/-- One invocation of an extracted run: the operation slots of its step and the application state
after the step. -/
structure Invocation (σ : Type) where
  ops : List OpSlot
  next : σ

/-- The IS and FS chunks that the close reads. Chunk `j` holds the cells `j · B_scan + i`, as step
`j` of a SuperNeo segment does. -/
structure Scan where
  initial : List (List ScanSlot)
  final : List (List ScanSlot)

/-- The memory carry of a run. `proposed` is the proposal `(ops root, FS root)`, and `seenOps` is
the ops chain digest. `segment` and `opening` are the index and the root that the run's challenge
input reads, which the steps keep (DR-038, Route A). -/
structure Carry (E Digest : Type) where
  idx : ℕ
  ts : ℕ
  eta : E
  read : E
  write : E
  proposed : Digest × Digest
  seenOps : Digest
  segment : ℕ
  opening : Digest

/-- The public statement of a run. -/
structure Statement (σ Digest : Type) where
  steps : ℕ
  initial : σ
  final : σ
  finalTs : ℕ
  finalRoot : Digest

/-- The ports of an invocation: one per operation slot. -/
def Invocation.ports {σ : Type} (inv : Invocation σ) : List (Option PortAccess) :=
  inv.ops.map OpSlot.port

/-- The operation rows of `StepRows` on one step's slots, entered with timestamp `ts`. -/
structure OpsRows (p : Geometry) (ts : ℕ) (ops : List OpSlot) : Prop where
  length : ops.length = p.bOps
  fit : ∀ s ∈ ops, s.Fits p
  slots : ∀ s ∈ ops, s.Rows p
  fresh : ∀ o ∈ activeOps ts ops, o.rt < o.wt
  boundary : ts + activeLength ops < 2 ^ p.wTs

/-- The operation rows of consecutive steps from timestamp `ts`. -/
def RunRows (p : Geometry) : ℕ → List (List OpSlot) → Prop
  | _, [] => True
  | ts, ops :: rest => OpsRows p ts ops ∧ RunRows p (ts + activeLength ops) rest

/-- Row S1 of the close: `N` IS and `N` FS chunks of the plan's shape. -/
structure Scan.Shaped (p : Geometry) (scan : Scan) : Prop where
  initialLength : scan.initial.length = p.n
  finalLength : scan.final.length = p.n
  initial : ScansShaped p scan.initial
  final : ScansShaped p scan.final

/-- The packed ops lanes of consecutive steps. -/
def opsLanes (p : Geometry) (ops : List (List OpSlot)) : List (List ℕ) :=
  ops.map fun c => pack (opsLane p c)

/-- The packed lanes of IS or FS chunks. -/
def scanLanes (p : Geometry) (scans : List (List ScanSlot)) : List (List ℕ) :=
  scans.map fun c => pack (scanLane p c)

/-- The active operations of consecutive steps from timestamp `ts`. -/
def runOps (ts : ℕ) : List (List OpSlot) → List MemOp
  | [] => []
  | ops :: rest => activeOps ts ops ++ runOps (ts + activeLength ops) rest

/-- The pad slots of consecutive steps. -/
def runPads (ops : List (List OpSlot)) : ℕ := (ops.map fun c => (c.filter OpSlot.pad).length).sum

variable {E Digest σ : Type} [CommRing E]

/-- The challenge transcript input of a run: SuperNeo's at segment index `0`. -/
def etaInput (ctx : Context E Digest) (proposal : Digest × Digest) : EtaInput Digest :=
  ⟨ctx.planDigest, 0, proposal.1, ctx.initRoot, proposal.2⟩

/-- The carry after the open: the challenge of the proposal, empty products, the ops chain at its
header, and the challenge input's index `0` and root `D_init`. -/
def openCarry (ctx : Context E Digest) (proposal : Digest × Digest) : Carry E Digest :=
  ⟨0, 0, ctx.eta 0 (etaInput ctx proposal), 1, 1, proposal, ctx.setup.header .ops, 0, ctx.initRoot⟩

/-- The carry after one step: the ops chain link, rows O8 and O9, the timestamp, and the index. -/
def advance (s : VerifierSetup E Digest) (c : Carry E Digest) (ops : List OpSlot) :
    Carry E Digest :=
  { c with
    seenOps := s.hash (.chain .ops c.idx c.seenOps (pack (opsLane s.geometry ops)))
    read := c.read * (opsFactors s.geometry c.eta c.ts ops).1
    write := c.write * (opsFactors s.geometry c.eta c.ts ops).2
    ts := c.ts + activeLength ops
    idx := c.idx + 1 }

open Classical in
/-- One step: the operation rows on the step's slots, then `advance`. -/
noncomputable def step (s : VerifierSetup E Digest) (c : Carry E Digest) (ops : List OpSlot) :
    Option (Carry E Digest) :=
  if OpsRows s.geometry c.ts ops then some (advance s c ops) else none

/-- The carry after the open and every step of a run. -/
noncomputable def finalCarry (ctx : Context E Digest) (proposal : Digest × Digest)
    (run : List (Invocation σ)) : Option (Carry E Digest) :=
  (run.map Invocation.ops).foldlM (step ctx.setup) (openCarry ctx proposal)

open Classical in
/-- The close, after the last step: row S1 on the scan, the three chain roots, and the product
equation with the IS and FS products under the run's challenge. It outputs the final timestamp
and memory root. -/
noncomputable def close (ctx : Context E Digest) (c : Carry E Digest) (scan : Scan) :
    Option (ℕ × Digest) :=
  if scan.Shaped ctx.plan.toGeometry ∧ c.seenOps = c.proposed.1 ∧
      chainRoot ctx.hash .mem ctx.planDigest (scanLanes ctx.plan.toGeometry scan.initial) =
        ctx.initRoot ∧
      chainRoot ctx.hash .mem ctx.planDigest (scanLanes ctx.plan.toGeometry scan.final) =
        c.proposed.2 ∧
      product ctx.plan.toGeometry c.eta (chunkTuples ctx.plan.toGeometry 0 scan.initial) * c.write =
        c.read * product ctx.plan.toGeometry c.eta (chunkTuples ctx.plan.toGeometry 0 scan.final) then
    some (c.ts, c.proposed.2)
  else none

/-- Each invocation is one application step on its own ports. -/
def AppThread {p : Geometry} (app : Application p σ) : σ → List (Invocation σ) → σ → Prop
  | s, [], s' => s = s'
  | s, inv :: rest, s' => app.Step s inv.ports inv.next ∧ AppThread app inv.next rest s'

/-- The verifier's checks on an extracted run: its step count, the steps and the close from the
proposal, and the application thread. The step range keeps every timestamp below `2 ^ W_ts`
(`Geometry.Valid.timestampRange`). -/
structure Accepts (ctx : Context E Digest) (app : Application ctx.plan.toGeometry σ)
    (stmt : Statement σ Digest) (proposal : Digest × Digest) (run : List (Invocation σ))
    (scan : Scan) : Prop where
  steps : run.length = stmt.steps
  stepsRange : 1 ≤ stmt.steps ∧ stmt.steps ≤ ctx.plan.sMax * ctx.plan.n
  terminal : ∃ c, finalCarry ctx proposal run = some c ∧
    close ctx c scan = some (stmt.finalTs, stmt.finalRoot)
  application : AppThread app stmt.initial run stmt.final

/-! ### The run view -/

/-- What the security proofs read about a run: its proposal, its steps' slots, and its scan. -/
structure View (Digest : Type) where
  proposal : Digest × Digest
  ops : List (List OpSlot)
  scan : Scan

/-- The view of a run. -/
def view (proposal : Digest × Digest) (run : List (Invocation σ)) (scan : Scan) : View Digest :=
  ⟨proposal, run.map Invocation.ops, scan⟩

namespace View

/-- The challenge of the run. -/
def eta (ctx : Context E Digest) (v : View Digest) : E := ctx.eta 0 (etaInput ctx v.proposal)

/-- The four multisets of the run: RS and WS of its operations from timestamp 0, and the IS and FS
tuples of its scan. -/
def multisets (p : Geometry) (v : View Digest) : Multisets :=
  ⟨((runOps 0 v.ops).map (MemOp.read p) : List Tuple),
   ((runOps 0 v.ops).map (MemOp.write p) : List Tuple),
   chunkTuples p 0 v.scan.initial, chunkTuples p 0 v.scan.final⟩

/-- The close checks on the whole run, with challenge `η`. The product equation reads the
multisets with the run's pad tuples. -/
structure ClosesAt (ctx : Context E Digest) (η : E) (v : View Digest) : Prop where
  rows : RunRows ctx.plan.toGeometry 0 v.ops
  shaped : v.scan.Shaped ctx.plan.toGeometry
  opsRoot : chainRoot ctx.hash .ops ctx.planDigest (opsLanes ctx.plan.toGeometry v.ops) = v.proposal.1
  initialRoot :
    chainRoot ctx.hash .mem ctx.planDigest (scanLanes ctx.plan.toGeometry v.scan.initial) =
      ctx.initRoot
  finalRoot :
    chainRoot ctx.hash .mem ctx.planDigest (scanLanes ctx.plan.toGeometry v.scan.final) =
      v.proposal.2
  products : ((v.multisets ctx.plan.toGeometry).withPads (runPads v.ops)).ProductEq
    ctx.plan.toGeometry η

/-- The hash inputs of the run's three chains. -/
def chainInputs (ctx : Context E Digest) (v : View Digest) : List (HashInput Digest) :=
  Memory.chainInputs ctx.hash .ops ctx.planDigest (opsLanes ctx.plan.toGeometry v.ops) ++
    Memory.chainInputs ctx.hash .mem ctx.planDigest (scanLanes ctx.plan.toGeometry v.scan.initial) ++
    Memory.chainInputs ctx.hash .mem ctx.planDigest (scanLanes ctx.plan.toGeometry v.scan.final)

end View

/-! ### Lifecycle theorem -/

/-- `StepRows` is `OpsRows` on the step's slots and row S1 on its IS and FS chunks. -/
theorem stepRows_iff {p : Geometry} {ts : ℕ} {z : StepRecords} :
    StepRows p ts z ↔ OpsRows p ts z.ops ∧ z.initialScan.length = p.bScan ∧
      z.finalScan.length = p.bScan ∧ (∀ c ∈ z.initialScan, c.Fits p) ∧
      ∀ c ∈ z.finalScan, c.Fits p :=
  ⟨fun rows => ⟨⟨rows.shaped.opsLength, rows.shaped.opsFit, rows.slots, rows.fresh, rows.boundary⟩,
      rows.shaped.initialLength, rows.shaped.finalLength, rows.shaped.initialFit,
      rows.shaped.finalFit⟩,
    fun ⟨ops, initialLength, finalLength, initialFit, finalFit⟩ =>
      ⟨⟨ops.length, initialLength, finalLength, ops.fit, initialFit, finalFit⟩, ops.slots, ops.fresh,
        ops.boundary⟩⟩

/-- `segmentOps` reads only the operation slots of its steps. -/
theorem segmentOps_eq_runOps :
    ∀ (ts : ℕ) (rs : List StepRecords), segmentOps ts rs = runOps ts (rs.map StepRecords.ops)
  | _, [] => rfl
  | ts, z :: rest => by
    rw [segmentOps, List.map_cons, runOps, segmentOps_eq_runOps _ rest]
    rfl

theorem runOps_eq_segmentOps (ts : ℕ) (ops : List (List OpSlot)) :
    runOps ts ops = segmentOps ts (ops.map fun c => ⟨c, [], []⟩) := by
  rw [segmentOps_eq_runOps, List.map_map]
  exact congrArg (runOps ts) (List.map_id' ops).symm

/-- The steps of a run succeed exactly when their operation rows hold. -/
theorem foldlM_step (s : VerifierSetup E Digest) :
    ∀ (ops : List (List OpSlot)) (c c' : Carry E Digest),
      ops.foldlM (step s) c = some c' ↔ RunRows s.geometry c.ts ops ∧ ops.foldl (advance s) c = c'
  | [], c, c' => by simp [RunRows]
  | o :: rest, c, c' => by
    rw [List.foldlM_cons, List.foldl_cons]
    unfold step
    by_cases rows : OpsRows s.geometry c.ts o
    · rw [ite_eq_left rows]
      exact (foldlM_step s rest _ c').trans
        ⟨fun h => ⟨⟨rows, h.1⟩, h.2⟩, fun h => ⟨h.1.2, h.2⟩⟩
    · rw [ite_eq_right rows]
      exact ⟨fun h => (by cases h), fun h => absurd h.1.1 rows⟩

theorem advanceAll_fixed (s : VerifierSetup E Digest) :
    ∀ (ops : List (List OpSlot)) (c : Carry E Digest),
      (ops.foldl (advance s) c).ts = c.ts + (ops.map activeLength).sum ∧
        (ops.foldl (advance s) c).eta = c.eta ∧ (ops.foldl (advance s) c).proposed = c.proposed
  | [], c => ⟨rfl, rfl, rfl⟩
  | o :: rest, c => by
    obtain ⟨hTs, hEta, hProp⟩ := advanceAll_fixed s rest (advance s c o)
    rw [List.foldl_cons]
    refine ⟨?_, hEta, hProp⟩
    rw [hTs, List.map_cons, List.sum_cons]
    show c.ts + activeLength o + _ = _
    omega

theorem advanceAll_seenOps (s : VerifierSetup E Digest) :
    ∀ (ops : List (List OpSlot)) (c : Carry E Digest),
      ((ops.foldl (advance s) c).seenOps, (ops.foldl (advance s) c).idx) =
        (opsLanes s.geometry ops).foldl
          (fun acc P => (s.hash (.chain .ops acc.2 acc.1 P), acc.2 + 1)) (c.seenOps, c.idx)
  | [], _ => rfl
  | o :: rest, c => advanceAll_seenOps s rest (advance s c o)

theorem advanceAll_products (s : VerifierSetup E Digest) :
    ∀ (ops : List (List OpSlot)) (c : Carry E Digest),
      (ops.foldl (advance s) c).read = c.read * product s.geometry c.eta
          (((runOps c.ts ops).map (MemOp.read s.geometry) : List Tuple) +
            Multiset.replicate (runPads ops) padTuple) ∧
        (ops.foldl (advance s) c).write = c.write * product s.geometry c.eta
          (((runOps c.ts ops).map (MemOp.write s.geometry) : List Tuple) +
            Multiset.replicate (runPads ops) padTuple)
  | [], c => by simp [runOps, runPads, product]
  | o :: rest, c => by
    obtain ⟨hRead, hWrite⟩ := advanceAll_products s rest (advance s c o)
    rw [List.foldl_cons, hRead, hWrite]
    simp only [advance, opsFactors_eq, runOps, runPads, List.map_cons, List.sum_cons,
      List.map_append, ← Multiset.coe_add, Multiset.replicate_add, product_add]
    constructor <;> ring

/-- The fields of the carry after the open and the steps `ops`. -/
theorem advanceAll_opened (ctx : Context E Digest) (proposal : Digest × Digest)
    (ops : List (List OpSlot)) (initial final : List (List ScanSlot)) :
    (ops.foldl (advance ctx.setup) (openCarry ctx proposal)).ts = (ops.map activeLength).sum ∧
      (ops.foldl (advance ctx.setup) (openCarry ctx proposal)).proposed = proposal ∧
      (ops.foldl (advance ctx.setup) (openCarry ctx proposal)).seenOps =
        chainRoot ctx.hash .ops ctx.planDigest (opsLanes ctx.plan.toGeometry ops) ∧
      ((product ctx.plan.toGeometry (ops.foldl (advance ctx.setup) (openCarry ctx proposal)).eta
          (chunkTuples ctx.plan.toGeometry 0 initial) *
            (ops.foldl (advance ctx.setup) (openCarry ctx proposal)).write =
          (ops.foldl (advance ctx.setup) (openCarry ctx proposal)).read *
            product ctx.plan.toGeometry (ops.foldl (advance ctx.setup) (openCarry ctx proposal)).eta
              (chunkTuples ctx.plan.toGeometry 0 final)) ↔
        ((View.multisets ctx.plan.toGeometry ⟨proposal, ops, ⟨initial, final⟩⟩).withPads
          (runPads ops)).ProductEq ctx.plan.toGeometry (ctx.eta 0 (etaInput ctx proposal))) := by
  obtain ⟨hTs, hEta, hProp⟩ := advanceAll_fixed ctx.setup ops (openCarry ctx proposal)
  obtain ⟨hRead, hWrite⟩ := advanceAll_products ctx.setup ops (openCarry ctx proposal)
  refine ⟨hTs.trans (Nat.zero_add _), hProp, congrArg Prod.fst
    (advanceAll_seenOps ctx.setup ops (openCarry ctx proposal)), ?_⟩
  rw [hEta, hRead, hWrite]
  simp only [openCarry, one_mul]
  rfl

theorem close_eq_some {ctx : Context E Digest} {c : Carry E Digest} {scan : Scan}
    {out : ℕ × Digest} :
    close ctx c scan = some out ↔
      (scan.Shaped ctx.plan.toGeometry ∧ c.seenOps = c.proposed.1 ∧
        chainRoot ctx.hash .mem ctx.planDigest (scanLanes ctx.plan.toGeometry scan.initial) =
          ctx.initRoot ∧
        chainRoot ctx.hash .mem ctx.planDigest (scanLanes ctx.plan.toGeometry scan.final) =
          c.proposed.2 ∧
        product ctx.plan.toGeometry c.eta (chunkTuples ctx.plan.toGeometry 0 scan.initial) *
            c.write =
          c.read * product ctx.plan.toGeometry c.eta (chunkTuples ctx.plan.toGeometry 0 scan.final)) ∧
      (c.ts, c.proposed.2) = out := by
  unfold close
  split_ifs with checks
  · exact ⟨fun h => ⟨checks, Option.some.inj h⟩, fun h => congrArg some h.2⟩
  · exact ⟨fun h => (by cases h), fun h => absurd h.1 checks⟩

/-- The steps and the close of a run succeed exactly when its view passes the close checks with
its challenge. The close then outputs the run's count of active operations and its FS proposal. -/
theorem finalCarry_close {ctx : Context E Digest} {proposal : Digest × Digest}
    {run : List (Invocation σ)} {scan : Scan} {out : ℕ × Digest} :
    (∃ c, finalCarry ctx proposal run = some c ∧ close ctx c scan = some out) ↔
      (view proposal run scan).ClosesAt ctx ((view proposal run scan).eta ctx) ∧
        out = (((run.map Invocation.ops).map activeLength).sum, proposal.2) := by
  obtain ⟨hTs, hProp, hSeen, hProd⟩ :=
    advanceAll_opened ctx proposal (run.map Invocation.ops) scan.initial scan.final
  constructor
  · rintro ⟨c, steps, closed⟩
    obtain ⟨rows, rfl⟩ := (foldlM_step _ _ _ _).mp steps
    obtain ⟨⟨shaped, ops, initial, final, products⟩, rfl⟩ := close_eq_some.mp closed
    rw [hSeen, hProp] at ops
    rw [hProp] at final
    exact ⟨⟨rows, shaped, ops, initial, final, hProd.mp products⟩, by rw [hTs, hProp]⟩
  · rintro ⟨closes, rfl⟩
    refine ⟨_, (foldlM_step _ _ _ _).mpr ⟨closes.rows, rfl⟩, close_eq_some.mpr ⟨⟨closes.shaped,
      ?_, closes.initialRoot, ?_, hProd.mpr closes.products⟩, by rw [hTs, hProp]⟩⟩
    · rw [hSeen, hProp]
      exact closes.opsRoot
    · rw [hProp]
      exact closes.finalRoot

end ProtogaLattice.Protocols.Memory.WholeRun
