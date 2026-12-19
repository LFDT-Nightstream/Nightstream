import W24CompactExecutionBase

set_option autoImplicit false

namespace ProtogaLattice.Akita.Fresh24.Compact

open NightstreamFPrime.Spec.Compression.Akita (Table)
open ProtogaLattice.Exec ProtogaLattice.Exec.IVC.CompactLane
open ProtogaLattice.Exec.IVC.CompactLane.Direct.ThreeRun (Registered)
open ProtogaLattice.Protocols.Memory
open ProtogaLattice.Exec.Memory
open Fin.CommRing

attribute [local instance] Circuit.fact_nonSquare_v1

private theorem traceOfExecution {σ : Type} {p : Geometry} {app : Application p σ}
    {a b : σ} {u v : Machine} {ports : List (List (Option PortAccess))}
    (h : ProtogaLattice.Protocols.Memory.Executes p app a u ports b v) :
    ∃ z : Fin (ports.length + 1) → σ × Machine,
      z 0 = (a, u) ∧ z (Fin.last ports.length) = (b, v) ∧
      ∀ j : Fin ports.length,
        app.Step (z j.castSucc).1 (ports.get j) (z j.succ).1 ∧
        accessAll p (z j.castSucc).2 ((ports.get j).filterMap id) = some (z j.succ).2 := by
  induction h with
  | nil x m => exact ⟨fun _ => (x, m), rfl, rfl, fun j => Fin.elim0 j⟩
  | @step s t _ m m' _ row rest step access _ ih =>
    obtain ⟨z, h₀, hₙ, adjacent⟩ := ih
    refine ⟨Fin.cons (s, m) z, rfl, ?_, ?_⟩
    · exact (Fin.cons_succ _ _ (Fin.last rest.length)).trans hₙ
    · intro j
      cases j using Fin.cases with
      | zero =>
        simp only [Fin.castSucc_zero, Fin.cons_zero, Fin.cons_succ, h₀, List.get_cons_zero]
        exact ⟨step, access⟩
      | succ i =>
        simp only [Fin.cons_succ]
        exact adjacent i

private theorem chainLength {σ W D : Type} (f : ℕ → MemoryStep σ W D)
    (one : ∀ j, (f j).invocations.length = 1) (k : ℕ) :
    (MemoryStep.chain f k).invocations.length = k + 1 := by
  induction k with
  | zero => exact one 0
  | succ k ih =>
    simp only [MemoryStep.chain, MemoryStep.append, List.length_append, ih, one]

variable (r : Registered) (w : Table)

theorem invocationCount (i : Fin 3) (a : (compactTypes (r.lane i)).Witness) :
    (runOf (memory r i).read [a]).length = (memory r i).n := by
  simp only [runOf, List.flatMap_cons, List.flatMap_nil, List.append_nil]
  unfold memory
  dsimp only [IVC.HeterogeneousCreate.Run.read, MemoryApp.joinedRead, MemoryApp.blockRead]
  rw [chainLength _ (fun _ => rfl)]
  exact Nat.sub_add_cancel (r.claims.run i).slot

def LinkedTrace (i : Fin 3) (a : (compactTypes (r.lane i)).Witness) : Prop :=
  let d := memory r i
  let ports := (runOf d.read [a]).map Invocation.ports
  let p := d.ctx.plan.toGeometry
  0 < d.n ∧ ports.length = d.n ∧ d.n = d.claim.segments * d.ctx.plan.n ∧
    ∃ z : Fin (ports.length + 1) → (Fin (r.claims.run i).app.width → Memory.F) × Machine,
      z 0 = (d.claim.initial, initialMachine d.ctx.plan) ∧
      (z (Fin.last ports.length)).1 = d.claim.final ∧
      (z (Fin.last ports.length)).2.ts = d.claim.finalTs ∧
      memoryRoot d.ctx.hash p d.ctx.planDigest (z (Fin.last ports.length)).2.memory = d.claim.finalRoot ∧
      ∀ j : Fin ports.length,
        let before := z j.castSucc
        let after := z j.succ
        d.app.Step before.1 (ports.get j) after.1 ∧
        accessAll p before.2 ((ports.get j).filterMap id) = some after.2 ∧
        ((r.claims.run i).app.model.Step before.1 (ports.get j) after.1 ∨
          ports.get j = idlePorts p ∧ after = before)

theorem linkedTrace (i : Fin 3) (a : (compactTypes (r.lane i)).Witness)
    (att : Attests (memory r i).ctx (memory r i).app ((memory r i).claim.statement (memory r i).n)
      (runOf (memory r i).read [a])) : LinkedTrace r i a := by
  obtain ⟨final, steps, timestamp, root⟩ := att.executes
  obtain ⟨z, first, last, next⟩ := traceOfExecution steps
  have count := (r.claims.frame.checked i).checks.stepCount
  rw [one_mul] at count
  refine ⟨(r.claims.run i).slot, (List.length_map _).trans (invocationCount r i a), count,
    z, first, congrArg Prod.fst last, ?_, ?_, ?_⟩
  · rw [last]
    exact timestamp
  · rw [last]
    exact root
  · intro j
    obtain ⟨step, access⟩ := next j
    refine ⟨step, access, ?_⟩
    rcases step with ⟨_, _, _, _, _, active, _⟩ | ⟨idle, same⟩
    · exact Or.inl active
    · refine Or.inr ⟨idle, Prod.ext same ?_⟩
      rw [idle] at access
      simpa only [idlePorts, List.filterMap_replicate, id_eq, accessAll_nil, Option.some.injEq]
        using access.symm

def Invocations : Prop :=
  ∃ ws : (i : Fin 3) → (compactTypes (r.lane i)).Witness, ∀ i,
    r.evidence w i = .inl (ws i) ∧
    (compactScheme (r.lane i)).valid (r.claims.claim i).z0 (ws i) ∧
    (compactScheme (r.lane i)).step (r.claims.claim i).z0 (ws i) = (r.claims.claim i).zn ∧
    LinkedTrace r i (ws i)

def InvocationHistory : Prop := ∃ t : Table, ClearedRows r t ∧ Invocations r t

theorem invocations (ok : Executes r w) : Invocations r w := by
  obtain ⟨ws, h⟩ := executions r w ok
  exact ⟨ws, fun i => ⟨(h i).1, (h i).2.1, (h i).2.2.1, linkedTrace r i (ws i) (h i).2.2.2⟩⟩

theorem invocationHistory (ok : TrueStatement r) : InvocationHistory r := by
  obtain ⟨t, cleared, runs⟩ := ok
  exact ⟨t, cleared, invocations r t runs⟩

private theorem executionOfTrace {σ : Type} {p : Geometry} {app : Application p σ}
    {ports : List (List (Option PortAccess))} (z : Fin (ports.length + 1) → σ × Machine)
    (adjacent : ∀ j : Fin ports.length,
      app.Step (z j.castSucc).1 (ports.get j) (z j.succ).1 ∧
      accessAll p (z j.castSucc).2 ((ports.get j).filterMap id) = some (z j.succ).2) :
    ProtogaLattice.Protocols.Memory.Executes p app (z 0).1 (z 0).2 ports
      (z (Fin.last ports.length)).1 (z (Fin.last ports.length)).2 := by
  induction ports with
  | nil => exact .nil _ _
  | cons row rest ih =>
    exact .step (adjacent 0).1 (adjacent 0).2
      (ih (fun i => z i.succ) (fun i => adjacent i.succ))

theorem executionsOfInvocations (h : Invocations r w) : Executes r w := by
  obtain ⟨ws, proof⟩ := h
  intro i
  obtain ⟨e, valid, step, _, _, _, z, first, last, timestamp, root, next⟩ := proof i
  refine ⟨ws i, e, valid, step, ⟨_, ?_, timestamp, root⟩⟩
  have run := executionOfTrace (app := (memory r i).app)
    (ports := (runOf (memory r i).read [ws i]).map Invocation.ports) z
    (fun j => ⟨(next j).1, (next j).2.1⟩)
  rw [first, last] at run
  exact run

theorem invocationHistory_iff : InvocationHistory r ↔ TrueStatement r := by
  refine ⟨?_, invocationHistory r⟩
  rintro ⟨t, cleared, h⟩
  exact ⟨t, cleared, executionsOfInvocations r t h⟩

#audit_axioms ProtogaLattice.Akita.Fresh24.Compact.invocationCount
#audit_axioms ProtogaLattice.Akita.Fresh24.Compact.linkedTrace
#audit_axioms ProtogaLattice.Akita.Fresh24.Compact.invocations
#audit_axioms ProtogaLattice.Akita.Fresh24.Compact.invocationHistory
#audit_axioms ProtogaLattice.Akita.Fresh24.Compact.executionsOfInvocations
#audit_axioms ProtogaLattice.Akita.Fresh24.Compact.invocationHistory_iff

end ProtogaLattice.Akita.Fresh24.Compact
