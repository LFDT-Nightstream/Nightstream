import ProtogaLattice.Spec.Nebula.Memory.WholeRun
import ProtogaLattice.Proofs.Nebula.Memory.Trace

/-!
# Completeness of the whole-run check

Decision record: `paper/decisions/DR-037-whole-run-memory.md`, plan item 1. Every reference
execution of `1 … S_max · N` steps, with one port list of width `B_ops` per step, has a proposal, a
run and a scan that pass every check, for every hash function and every challenge function. The
honest run puts each access's current cell stamp in `rt`, the chunks of the memories before the
first step and after the last in the scan, and the honest roots in the proposal. -/

namespace ProtogaLattice.Protocols.Memory.WholeRun

variable {E Digest σ : Type} [CommRing E]

/-- The statement that an honest execution of `steps` steps proves. -/
def honestStatement (ctx : Context E Digest) (initial final : σ) (machine : Machine) (steps : ℕ) :
    Statement σ Digest :=
  ⟨steps, initial, final, machine.ts,
    memoryRoot ctx.hash ctx.plan.toGeometry ctx.planDigest machine.memory⟩

/-- The slots of step `i`, with each access's current cell stamp, and the state after the step. -/
def honestInvocation (p : Geometry) (ms : ℕ → Machine) (st : ℕ → σ)
    (steps : List (List (Option PortAccess))) (i : ℕ) : Invocation σ :=
  ⟨honestSlots p (ms i) (steps.getD i []), st (i + 1)⟩

def honestRun (p : Geometry) (ms : ℕ → Machine) (st : ℕ → σ)
    (steps : List (List (Option PortAccess))) : List (Invocation σ) :=
  (List.range steps.length).map (honestInvocation p ms st steps)

/-- The chunks of the memories before the first step and after step `last`. -/
def honestScan (p : Geometry) (ms : ℕ → Machine) (last : ℕ) : Scan :=
  ⟨scansOf p (ms 0).memory, scansOf p (ms last).memory⟩

/-- The proposal of an honest run: its ops root and the root of the memory after its last step. -/
def honestProposal (ctx : Context E Digest) (ms : ℕ → Machine)
    (steps : List (List (Option PortAccess))) : Digest × Digest :=
  (chainRoot ctx.hash .ops ctx.planDigest (opsLanes ctx.plan.toGeometry
      ((List.range steps.length).map fun i =>
        honestSlots ctx.plan.toGeometry (ms i) (steps.getD i []))),
    memoryRoot ctx.hash ctx.plan.toGeometry ctx.planDigest (ms steps.length).memory)

section Honest

variable {p : Plan} {steps : List (List (Option PortAccess))} {ms : ℕ → Machine} {st : ℕ → σ}

theorem honest_opsRows (width : ∀ ports ∈ steps, ports.length = p.bOps)
    (bound : steps.length * p.bOps < 2 ^ p.wTs) (tr : Trace p steps ms) {i : ℕ}
    (hi : i < steps.length) :
    OpsRows p.toGeometry (ms i).ts (honestSlots p.toGeometry (ms i) (steps.getD i [])) := by
  have next : (ms i).ts + (stepAccesses steps i).length < 2 ^ p.wTs := by
    rw [← trace_ts_succ tr hi]
    exact trace_ts_lt width bound tr hi
  have slots := honestSlots_fit (trace_below tr i hi.le) next (trace_valid tr hi)
  refine ⟨?_, fun s hs => (slots s hs).1, fun s hs => (slots s hs).2, ?_, ?_⟩
  · rw [honestSlots_length]
    exact width _ (getD_mem hi)
  · rw [activeOps_honestSlots]
    exact (honest_balanced p.toGeometry (trace_below tr i hi.le) (tr.next i hi)).2.1
  · rw [activeLength, honestSlots_filterMap]
    exact next

theorem honest_runRows (width : ∀ ports ∈ steps, ports.length = p.bOps)
    (bound : steps.length * p.bOps < 2 ^ p.wTs) (tr : Trace p steps ms) :
    ∀ len i₀, i₀ + len ≤ steps.length →
      RunRows p.toGeometry (ms i₀).ts
        ((List.range' i₀ len).map fun i => honestSlots p.toGeometry (ms i) (steps.getD i []))
  | 0, _, _ => trivial
  | len + 1, i₀, h => by
    have hi : i₀ < steps.length := by omega
    have ts : (ms i₀).ts + activeLength (honestSlots p.toGeometry (ms i₀) (steps.getD i₀ [])) =
        (ms (i₀ + 1)).ts := by
      rw [trace_ts_succ tr hi, activeLength, honestSlots_filterMap]
      rfl
    rw [List.range'_succ, List.map_cons]
    refine ⟨honest_opsRows width bound tr hi, ?_⟩
    rw [ts]
    exact honest_runRows width bound tr len (i₀ + 1) (by omega)

omit [CommRing E] in
theorem honestRun_ports :
    (honestRun p.toGeometry ms st steps).map Invocation.ports = steps := by
  refine List.ext_getElem (by simp [honestRun]) fun i _ hi => ?_
  simp [honestRun, honestInvocation, Invocation.ports, honestSlots_ports, hi]

omit [CommRing E] in
theorem honestRun_app {app : Application p.toGeometry σ}
    (stStep : ∀ i < steps.length, app.Step (st i) (steps.getD i []) (st (i + 1))) :
    ∀ len i₀, i₀ + len ≤ steps.length →
      AppThread app (st i₀) ((List.range' i₀ len).map (honestInvocation p.toGeometry ms st steps))
        (st (i₀ + len))
  | 0, _, _ => rfl
  | len + 1, i₀, h => by
    rw [List.range'_succ, List.map_cons]
    refine ⟨?_, ?_⟩
    · have step := stStep i₀ (by omega)
      rwa [← honestSlots_ports p.toGeometry (ms i₀) (steps.getD i₀ [])] at step
    · have rest := honestRun_app stStep len (i₀ + 1) (by omega)
      rwa [show i₀ + 1 + len = i₀ + (len + 1) by omega] at rest

end Honest

section Closes

variable {ctx : Context E Digest} {steps : List (List (Option PortAccess))} {ms : ℕ → Machine}
  {st : ℕ → σ}

omit [CommRing E] in
theorem honestRun_ops :
    (honestRun ctx.plan.toGeometry ms st steps).map Invocation.ops =
      ((List.range steps.length).map (honestRecords ctx.plan.toGeometry ms steps)).map
        StepRecords.ops := by
  simp only [honestRun, List.map_map]
  rfl

theorem honest_closes (valid : ctx.plan.Valid)
    (width : ∀ ports ∈ steps, ports.length = ctx.plan.bOps)
    (bound : steps.length * ctx.plan.bOps < 2 ^ ctx.plan.wTs) (tr : Trace ctx.plan steps ms)
    (η : E) :
    (view (honestProposal ctx ms steps) (honestRun ctx.plan.toGeometry ms st steps)
      (honestScan ctx.plan.toGeometry ms steps.length)).ClosesAt ctx η := by
  have start : (ms 0).ts = 0 := by
    rw [tr.start]
    rfl
  refine ⟨?_, ⟨by simp [view, honestScan, scansOf], by simp [view, honestScan, scansOf],
    scansOf_shaped valid.toValid (trace_fits valid width bound tr (Nat.zero_le _)),
    scansOf_shaped valid.toValid (trace_fits valid width bound tr le_rfl)⟩, ?_, ?_, ?_, ?_⟩
  · have rows := honest_runRows width bound tr steps.length 0 (by omega)
    rw [← List.range_eq_range', start] at rows
    show RunRows _ 0 ((honestRun ctx.plan.toGeometry ms st steps).map Invocation.ops)
    rw [honestRun, List.map_map]
    exact rows
  · show _ = chainRoot _ _ _ (opsLanes _ _)
    rw [view, honestRun_ops, List.map_map]
    rfl
  · show chainRoot _ _ _ (scanLanes _ (scansOf _ (ms 0).memory)) = _
    rw [tr.start, Context.initRoot, memoryRoot, memoryLanes_eq]
    rfl
  · rw [honestProposal, memoryRoot, memoryLanes_eq]
    rfl
  · refine productEq_of_balanced _ _ ((Multisets.withPads_balanced _ _).mpr ?_)
    have balanced := segment_balanced valid tr (i₀ := 0) (len := steps.length) (by omega)
    rw [Nat.zero_add, start, ← List.range_eq_range'] at balanced
    show chunkTuples _ 0 (scansOf _ (ms 0).memory) +
        (((runOps 0 ((honestRun ctx.plan.toGeometry ms st steps).map Invocation.ops)).map
          (MemOp.write _) : List Tuple) : Multiset Tuple) =
      (((runOps 0 ((honestRun ctx.plan.toGeometry ms st steps).map Invocation.ops)).map
          (MemOp.read _) : List Tuple) : Multiset Tuple) +
        chunkTuples _ 0 (scansOf _ (ms steps.length).memory)
    rw [honestRun_ops, ← segmentOps_eq_runOps]
    exact balanced

end Closes

/-- Completeness of the whole-run check, with the honest scan's final chunks: those of the final
memory. -/
theorem completeness_scan {ctx : Context E Digest} {app : Application ctx.plan.toGeometry σ}
    {s₀ s : σ} {final : Machine} {steps : List (List (Option PortAccess))}
    (valid : ctx.plan.Valid) (width : ∀ ports ∈ steps, ports.length = ctx.plan.bOps)
    (range : 1 ≤ steps.length ∧ steps.length ≤ ctx.plan.sMax * ctx.plan.n)
    (exec : Executes ctx.plan.toGeometry app s₀ (initialMachine ctx.plan) steps s final) :
    ∃ (proposal : Digest × Digest) (run : List (Invocation σ)) (scan : Scan),
      Accepts ctx app (honestStatement ctx s₀ s final steps.length) proposal run scan ∧
        run.map Invocation.ports = steps ∧
        scan.final = scansOf ctx.plan.toGeometry final.memory := by
  obtain ⟨next, last, st, st0, stStep, stLast⟩ := executes_trace exec
  have tr : Trace ctx.plan steps (machineAt ctx.plan.toGeometry (initialMachine ctx.plan) steps) :=
    ⟨rfl, next⟩
  have bound : steps.length * ctx.plan.bOps < 2 ^ ctx.plan.wTs :=
    lt_of_le_of_lt (Nat.mul_le_mul_right _ range.2) valid.timestampRange
  obtain ⟨c, carry, closed⟩ :=
    finalCarry_close.mpr ⟨honest_closes (st := st) valid width bound tr _, rfl⟩
  have ts : (((honestRun ctx.plan.toGeometry
      (machineAt ctx.plan.toGeometry (initialMachine ctx.plan) steps) st steps).map
        Invocation.ops).map activeLength).sum = final.ts := by
    rw [honestRun_ops, List.map_map, List.map_map, ← last]
    exact sum_activeCount tr _ le_rfl
  rw [ts, honestProposal, last] at closed
  refine ⟨_, _, _, ⟨by simp [honestRun, honestStatement], range, ⟨c, carry, closed⟩, ?_⟩, honestRun_ports,
    by rw [honestScan, last]⟩
  have thread := honestRun_app (ms := machineAt ctx.plan.toGeometry (initialMachine ctx.plan) steps)
    stStep steps.length 0 (by omega)
  rw [Nat.zero_add, ← List.range_eq_range', st0, stLast] at thread
  exact thread

/-- Completeness of the whole-run check. -/
theorem completeness {ctx : Context E Digest} {app : Application ctx.plan.toGeometry σ}
    {s₀ s : σ} {final : Machine} {steps : List (List (Option PortAccess))}
    (valid : ctx.plan.Valid) (width : ∀ ports ∈ steps, ports.length = ctx.plan.bOps)
    (range : 1 ≤ steps.length ∧ steps.length ≤ ctx.plan.sMax * ctx.plan.n)
    (exec : Executes ctx.plan.toGeometry app s₀ (initialMachine ctx.plan) steps s final) :
    ∃ (proposal : Digest × Digest) (run : List (Invocation σ)) (scan : Scan),
      Accepts ctx app (honestStatement ctx s₀ s final steps.length) proposal run scan ∧
        run.map Invocation.ports = steps :=
  let ⟨proposal, run, scan, accepts, ports, _⟩ := completeness_scan valid width range exec
  ⟨proposal, run, scan, accepts, ports⟩

end ProtogaLattice.Protocols.Memory.WholeRun
