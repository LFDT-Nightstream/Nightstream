import ProtogaLattice.Spec.Nebula.Memory.WholeRun
import ProtogaLattice.Proofs.Nebula.Memory.Scans

/-!
# Deterministic memory soundness of the whole-run check

Decision record: `paper/decisions/DR-037-whole-run-memory.md`, plan item 1. An accepted extracted
run refines the reference machine, or the hash has a collision among the run's chain inputs and the
`D_init` chain, or the run's challenge passed the product test although its multisets are not
balanced. The run has one challenge, so there is one bad-challenge alternative, not one per
SuperNeo segment. Its ops chain has one link a step, so its inputs are canonical below
`S_max · N`, not below `N` (`runInputs_canonical`). -/

namespace ProtogaLattice.Protocols.Memory.WholeRun

variable {E Digest σ : Type} [CommRing E]

/-- What an accepted run attests: one execution from the initial state and the plan images, over
the run's ports, that ends in the statement's final state, timestamp, and memory root. -/
structure Attests (ctx : Context E Digest) (app : Application ctx.plan.toGeometry σ)
    (stmt : Statement σ Digest) (run : List (Invocation σ)) : Prop where
  executes : ∃ final : Machine,
    Executes ctx.plan.toGeometry app stmt.initial (initialMachine ctx.plan)
      (run.map Invocation.ports) stmt.final final ∧
    final.ts = stmt.finalTs ∧
    memoryRoot ctx.hash ctx.plan.toGeometry ctx.planDigest final.memory = stmt.finalRoot

/-- The run's challenge passes the product test, but its multisets are not balanced. -/
def BadChallenge (ctx : Context E Digest) (v : View Digest) : Prop :=
  ¬ (v.multisets ctx.plan.toGeometry).Balanced ∧
    ((v.multisets ctx.plan.toGeometry).withPads (runPads v.ops)).ProductEq ctx.plan.toGeometry
      (v.eta ctx)

/-- Every hash input that the verifier and the run compute: the `D_init` chain and the run's
three chains. -/
def runInputs (ctx : Context E Digest) (v : View Digest) : List (HashInput Digest) :=
  Memory.chainInputs ctx.hash .mem ctx.planDigest
      (memoryLanes ctx.plan.toGeometry (initialMemory ctx.plan)) ++
    v.chainInputs ctx

/-- A collision among the run's own hash inputs. -/
def RunCollision (ctx : Context E Digest) (v : View Digest) : Prop :=
  CollisionIn ctx.hash (runInputs ctx v) (runInputs ctx v)

/-- The active operations of rows that hold are fresh and valid. -/
theorem runOps_rows {p : Geometry} :
    ∀ {ts : ℕ} {ops : List (List OpSlot)}, RunRows p ts ops →
      ∀ o ∈ runOps ts ops, o.rt < o.wt ∧ o.access.Valid p
  | _, [], _ => by simp [runOps]
  | _, c :: rest, ⟨step, rows⟩ => by
    intro o member
    rcases List.mem_append.1 member with member | member
    · obtain ⟨s, slot, port, -⟩ := mem_activeOps member
      exact ⟨step.fresh o member, port_valid (step.slots s slot) (step.fit s slot) port⟩
    · exact runOps_rows rows o member

/-- Rows that hold give operation lanes of the plan's shape. -/
theorem runRows_shaped {p : Geometry} :
    ∀ {ts : ℕ} {ops : List (List OpSlot)}, RunRows p ts ops → OpsShaped p ops
  | _, [], _ => fun _ member => absurd member List.not_mem_nil
  | _, _ :: _, ⟨step, rows⟩ => fun c member => by
    rcases List.mem_cons.1 member with rfl | member
    · exact ⟨step.length, step.fit⟩
    · exact runRows_shaped rows c member

/-- Every hash input of an accepted run is canonical below the index bound `S_max · N` (the input
range of the framing). The ops chain has one link a step, up to `S_max · N`, and the memory chains
have `N`. -/
theorem runInputs_canonical {ctx : Context E Digest} {app : Application ctx.plan.toGeometry σ}
    {stmt : Statement σ Digest} {proposal : Digest × Digest} {run : List (Invocation σ)}
    {scan : Scan} (valid : ctx.plan.Valid) (accepted : Accepts ctx app stmt proposal run scan) :
    ∀ x ∈ runInputs ctx (view proposal run scan),
      x.Canonical ctx.plan.laneLength (ctx.plan.sMax * ctx.plan.n) := by
  obtain ⟨closes, -⟩ := finalCarry_close.mp accepted.terminal
  have chunks : ctx.plan.n ≤ ctx.plan.sMax * ctx.plan.n :=
    Nat.le_mul_of_pos_left _ valid.positive.2.2.2
  have scans {cs : List (List ScanSlot)} (shaped : ScansShaped ctx.plan.toGeometry cs)
      (length : cs.length = ctx.plan.n) :
      ∀ x ∈ Memory.chainInputs ctx.hash .mem ctx.planDigest (scanLanes ctx.plan.toGeometry cs),
        x.Canonical ctx.plan.laneLength (ctx.plan.sMax * ctx.plan.n) :=
    Memory.chainInputs_canonical _ _ _ (by rw [scanLanes, List.length_map, length]; exact chunks)
      (scanLanes_shape shaped)
  intro x member
  simp only [runInputs, View.chainInputs, List.mem_append] at member
  rcases member with initial | (ops | initial) | final
  · exact (initialInputs_canonical valid _ _ x initial).mono chunks
  · refine Memory.chainInputs_canonical _ _ _ ?_ (opsLanes_shape (runRows_shaped closes.rows)) x ops
    show ((run.map Invocation.ops).map fun c => pack (opsLane ctx.plan.toGeometry c)).length ≤ _
    rw [List.length_map, List.length_map, accepted.steps]
    exact accepted.stepsRange.2
  · exact scans closes.shaped.initial closes.shaped.initialLength x initial
  · exact scans closes.shaped.final closes.shaped.finalLength x final

/-- A replay of a run's accesses along its application thread is an execution. -/
theorem executes_of_replay {p : Geometry} {app : Application p σ} {s s' : σ} {m m' : Machine}
    {run : List (Invocation σ)} (thread : AppThread app s run s')
    (replay : accessAll p m (run.flatMap fun inv => inv.ports.filterMap id) = some m') :
    Executes p app s m (run.map Invocation.ports) s' m' := by
  induction run generalizing s m with
  | nil =>
    have same : s = s' := thread
    simp only [List.flatMap_nil, accessAll_nil, Option.some.injEq] at replay
    subst same replay
    exact Executes.nil s m
  | cons inv rest ih =>
    obtain ⟨step, thread⟩ := thread
    rw [List.flatMap_cons, accessAll_append, Option.bind_eq_some_iff] at replay
    obtain ⟨mid, first, replay⟩ := replay
    rw [List.map_cons]
    exact Executes.step step first (ih thread replay)

/-- Deterministic memory soundness of the whole-run check, with the final machine. For a valid plan,
an accepted run executes to a machine that holds the run's final scan below `R + M`, with one
timestamp a run operation, or two of its hash inputs collide, or its challenge is bad. -/
theorem soundness_scan {ctx : Context E Digest} {app : Application ctx.plan.toGeometry σ}
    {stmt : Statement σ Digest} {proposal : Digest × Digest} {run : List (Invocation σ)}
    {scan : Scan} (valid : ctx.plan.Valid) (accepted : Accepts ctx app stmt proposal run scan) :
    (∃ final : Machine, Executes ctx.plan.toGeometry app stmt.initial (initialMachine ctx.plan)
        (run.map Invocation.ports) stmt.final final ∧
      Set.EqOn final.memory (scanMemory ctx.plan.toGeometry scan.final) (Set.Iio ctx.plan.cells) ∧
      final.ts = 0 + (runOps 0 (run.map Invocation.ops)).length) ∨
      RunCollision ctx (view proposal run scan) ∨ BadChallenge ctx (view proposal run scan) := by
  obtain ⟨closes, -⟩ := finalCarry_close.mp accepted.terminal
  by_cases balanced : ((view proposal run scan).multisets ctx.plan.toGeometry).Balanced
  swap
  · exact Or.inr (Or.inr ⟨balanced, closes.products⟩)
  by_cases collision : RunCollision ctx (view proposal run scan)
  · exact Or.inr (Or.inl collision)
  have init : scan.initial = scansOf ctx.plan.toGeometry (initialMemory ctx.plan) :=
    (initialScans_eq_or_collision valid closes.shaped.initial closes.initialRoot).resolve_right
      fun hit => collision (hit.mono (fun _ member => List.mem_append_right _
        (List.mem_append_left _ (List.mem_append_right _ member)))
        fun _ member => List.mem_append_left _ member)
  have start : Set.EqOn (initialMachine ctx.plan).memory
      (scanMemory ctx.plan.toGeometry scan.initial) (Set.Iio ctx.plan.cells) := by
    rw [init]
    exact (scanMemory_scansOf valid.toValid _).symm
  obtain ⟨final, replay, agree, ts⟩ := scans_replay valid.toValid closes.shaped.initialLength
    closes.shaped.initial closes.shaped.finalLength closes.shaped.final (ts := 0)
    (ops := runOps 0 (run.map Invocation.ops))
    (by rw [runOps_eq_segmentOps]; exact segmentOps_wt 0 _)
    (fun o member => (runOps_rows closes.rows o member).1)
    (fun o member => (runOps_rows closes.rows o member).2) balanced start rfl
  have accesses : (runOps 0 (run.map Invocation.ops)).map MemOp.access =
      run.flatMap fun inv => inv.ports.filterMap id := by
    rw [runOps_eq_segmentOps, segmentOps_access]
    simp [Invocation.ports, List.flatMap_map, List.filterMap_map, Function.comp_def]
  rw [accesses] at replay
  exact Or.inl ⟨final, executes_of_replay accepted.application replay, agree, ts⟩

/-- Deterministic memory soundness of the whole-run check. For a valid plan, an accepted run
attests to its statement, or two of its hash inputs collide, or its challenge is bad. -/
theorem soundness {ctx : Context E Digest} {app : Application ctx.plan.toGeometry σ}
    {stmt : Statement σ Digest} {proposal : Digest × Digest} {run : List (Invocation σ)}
    {scan : Scan} (valid : ctx.plan.Valid) (accepted : Accepts ctx app stmt proposal run scan) :
    Attests ctx app stmt run ∨ RunCollision ctx (view proposal run scan) ∨
      BadChallenge ctx (view proposal run scan) := by
  obtain ⟨closes, out⟩ := finalCarry_close.mp accepted.terminal
  obtain ⟨finalTs, finalRoot⟩ := Prod.mk.inj out
  rcases soundness_scan valid accepted with ⟨final, exec, agree, ts⟩ | hit | bad
  · refine Or.inl ⟨final, exec, ?_, ?_⟩
    · rw [ts, finalTs, runOps_eq_segmentOps, segmentOps_length, List.map_map, Nat.zero_add]
      rfl
    · rw [memoryRoot_scanMemory ctx.hash valid.toValid ctx.planDigest closes.shaped.finalLength
        closes.shaped.final agree, finalRoot]
      exact closes.finalRoot
  · exact Or.inr (Or.inl hit)
  · exact Or.inr (Or.inr bad)

end ProtogaLattice.Protocols.Memory.WholeRun
