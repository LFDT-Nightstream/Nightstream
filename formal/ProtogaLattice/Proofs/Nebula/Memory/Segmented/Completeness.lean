import ProtogaLattice.Proofs.Nebula.Memory.Segmented.Context
import ProtogaLattice.Proofs.Nebula.Memory.WholeRun.Completeness

/-!
# Completeness of the segmented check

Decision record: `paper/decisions/DR-038-incremental-memory.md`, Route A. Every reference execution
split into segments of `1 … S_max · N` steps, with one port list of width `B_ops` per step, has segments
that pass every check, for every hash function and every challenge function. Segment `k` is DR-037's
honest run (`WholeRun.completeness_scan`) under `segmentContext`, opened from the values the previous
segment ended with and with its timestamps from `0`. -/

namespace ProtogaLattice.Protocols.Memory.Segmented

open WholeRun

variable {E Digest σ : Type} [CommRing E]

/-- An execution over two lists of steps runs the first, then the second. -/
theorem executes_split {p : Geometry} {app : Application p σ} :
    ∀ {s s' : σ} {m m' : Machine} {ports rest : List (List (Option PortAccess))},
      Executes p app s m (ports ++ rest) s' m' →
        ∃ s₁ m₁, Executes p app s m ports s₁ m₁ ∧ Executes p app s₁ m₁ rest s' m'
  | s, _, m, _, [], _, exec => ⟨s, m, .nil s m, exec⟩
  | _, _, _, _, _ :: _, _, exec => by
    cases exec with
    | step app_step accesses rest =>
      obtain ⟨s₁, m₁, first, second⟩ := executes_split rest
      exact ⟨s₁, m₁, .step app_step accesses first, second⟩

/-- The steps of one segment: each of width `B_ops`, and `1 … S_max · N` of them. -/
def PartShaped (p : Plan) (part : List (List (Option PortAccess))) : Prop :=
  (∀ ports ∈ part, ports.length = p.bOps) ∧ 1 ≤ part.length ∧ part.length ≤ p.sMax * p.n

/-- The segments from index `k` of an execution from `m` split into `parts`: they chain from the root of
`m`'s values to the root of the final machine's values. -/
theorem chain_complete {ctx : Context E Digest} {app : Application ctx.plan.toGeometry σ}
    (valid : ctx.plan.Valid) :
    ∀ (parts : List (List (List (Option PortAccess)))) (k : ℕ) {s₀ s : σ} {m final : Machine},
      (∀ g < ctx.plan.cells, (m.memory g).value < 2 ^ 32) → (∀ part ∈ parts, PartShaped ctx.plan part) →
      Executes ctx.plan.toGeometry app s₀ m parts.flatten s final →
      ∃ segments : List (Segment σ Digest),
        ChainAccepts ctx app k
            (memoryRoot ctx.hash ctx.plan.toGeometry ctx.planDigest (handoff m.memory)) s₀ segments s
            (memoryRoot ctx.hash ctx.plan.toGeometry ctx.planDigest (handoff final.memory)) ∧
          segments.map Segment.ports = parts
  | [], k, s₀, _, m, _, _, _, exec => by
    cases exec
    exact ⟨[], .nil k _ s₀, rfl⟩
  | part :: rest, k, s₀, s, m, final, fits, shaped, exec => by
    rw [List.flatten_cons] at exec
    obtain ⟨s₁, m₁, first, second⟩ := executes_split exec
    obtain ⟨width, range⟩ := shaped part (List.mem_cons_self ..)
    have agree : ValuesAgree ctx.plan.toGeometry m (initialMachine (handoffPlan ctx.plan m.memory)) := by
      rw [initialMachine_handoffPlan]
      exact valuesAgree_handoff _ m 0
    obtain ⟨m₂, exec₂, agree₂⟩ := values_executes first agree
    have valid' := handoffPlan_valid valid fits
    obtain ⟨proposal, run, scan, accepts, ports, scanFinal⟩ :=
      completeness_scan (ctx := segmentContext ctx k m.memory) (app := app) valid' width range exec₂
    have fits₁ : ∀ g < ctx.plan.cells, (m₁.memory g).value < 2 ^ 32 := by
      obtain ⟨next, last, -⟩ := executes_trace exec₂
      have tr : Trace (handoffPlan ctx.plan m.memory) part
          (machineAt ctx.plan.toGeometry (initialMachine (handoffPlan ctx.plan m.memory)) part) :=
        ⟨rfl, next⟩
      intro g hg
      rw [agree₂ g hg, ← last]
      exact trace_values valid' tr part.length le_rfl g hg
    obtain ⟨segments, chain, segmentPorts⟩ :=
      chain_complete valid rest (k + 1) fits₁ (fun q hq => shaped q (List.mem_cons_of_mem _ hq)) second
    have out : handoffRoot ctx scan.final =
        memoryRoot ctx.hash ctx.plan.toGeometry ctx.planDigest (handoff m₁.memory) := by
      rw [handoffRoot, scanFinal]
      change chainRoot _ _ _ (scanLanes _ (handoffScans (scansOf ctx.plan.toGeometry m₂.memory))) = _
      rw [← scansOf_handoff, ← memoryRoot_handoff]
      exact memoryRoot_handoff_congr ctx valid.toValid fun g hg => (agree₂ g hg).symm
    obtain ⟨c, carry, closed⟩ := accepts.terminal
    refine ⟨⟨proposal, run, scan⟩ :: segments, .cons ⟨?_, ⟨relabel k (memoryRoot ctx.hash ctx.plan.toGeometry ctx.planDigest (handoff m.memory)) c, m₂.ts,
      memoryRoot ctx.hash ctx.plan.toGeometry ctx.planDigest m₂.memory, ?_, ?_⟩,
      accepts.application⟩ chain, ?_⟩
    · rw [accepts.steps]
      exact range
    · rw [← finalCarry_segment, carry]
      rfl
    · rw [close_segment ctx k m.memory, close_relabel, closed, out]
      rfl
    · simp only [List.map_cons, Segment.ports, segmentPorts]
      rw [ports]

/-- Completeness of the segmented check. On a valid plan, an execution from the plan images split
into a nonempty list of segments of `1 … S_max · N` steps of port width `B_ops` has segments with
those ports that the check accepts, for any hash and challenge function, with the count of segments
and the handoff root of the final values in the statement. -/
theorem completeness {ctx : Context E Digest} {app : Application ctx.plan.toGeometry σ}
    {s₀ s : σ} {final : Machine} {parts : List (List (List (Option PortAccess)))}
    (valid : ctx.plan.Valid) (shaped : ∀ part ∈ parts, PartShaped ctx.plan part) (nonempty : parts ≠ [])
    (exec : Executes ctx.plan.toGeometry app s₀ (initialMachine ctx.plan) parts.flatten s final) :
    ∃ segments : List (Segment σ Digest),
      Segmented.Accepts ctx app
          ⟨parts.length, s₀, s,
            memoryRoot ctx.hash ctx.plan.toGeometry ctx.planDigest (handoff final.memory)⟩ segments ∧
        segments.map Segment.ports = parts := by
  obtain ⟨segments, chain, ports⟩ :=
    chain_complete valid parts 0 (fun g hg => (initialMemory_fits valid g hg).1) shaped exec
  rw [show (initialMachine ctx.plan).memory = initialMemory ctx.plan from rfl,
    handoff_initialMemory] at chain
  refine ⟨segments, ⟨by rw [← ports, List.length_map], ?_, chain⟩, ports⟩
  cases parts with
  | nil => exact absurd rfl nonempty
  | cons _ _ => exact Nat.succ_pos _

end ProtogaLattice.Protocols.Memory.Segmented
