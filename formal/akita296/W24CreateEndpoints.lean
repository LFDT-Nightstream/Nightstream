import W24CreateTypes
import W24Invocation
import W24PieceSecurity
import W24HistoryRecovery

set_option autoImplicit false
set_option maxRecDepth 16384
set_option maxHeartbeats 800000

namespace ProtogaLattice.Akita.Fresh24.Transaction

open NightstreamFPrime.Spec.Compression.Akita (Table)
open Exec.Memory (F Digest)
open Protocols.Memory
open Fin.CommRing

noncomputable section

variable {width : ℕ} {T : Protocols.IVC.Types}
  (d : PieceMemoryData (Fin 3 → F) Digest (Fin width → F) (Fin 42 → F) T)
  (ws : List T.Witness)

def RunEndpoints (e : Endpoints) (i : Fin 3) : Prop :=
  e.initial i = List.ofFn d.claim.initial ∧ e.final i = List.ofFn d.claim.final ∧
    ∃ m : Machine,
      Executes d.ctx.plan.toGeometry d.app d.claim.initial (initialMachine d.ctx.plan)
        ((runOf d.read ws).map Invocation.ports) d.claim.final m ∧
      m.ts = d.claim.finalTs ∧
      memoryRoot d.ctx.hash d.ctx.plan.toGeometry d.ctx.planDigest m.memory = d.claim.finalRoot

private theorem runEndpoints_of_attests {e : Endpoints} {i : Fin 3} {steps : ℕ}
    (ok : Attests d.ctx d.app (d.claim.statement steps) (runOf d.read ws))
    (first : e.initial i = List.ofFn d.claim.initial)
    (last : e.final i = List.ofFn d.claim.final) : RunEndpoints d ws e i :=
  ⟨first, last, ok.executes⟩

section Small

variable (r : Exec.IVC.CompactLane.Direct.ThreeRun.Registered)

def smallEndpoints : Endpoints where
  initial i := List.ofFn (r.claims.frame.checked i).claim.initial
  final i := List.ofFn (r.claims.frame.checked i).claim.final

def SmallRuns (e : Endpoints) : Prop :=
  ∃ t : Table, Compact.ClearedRows r t ∧ Compact.Invocations r t ∧
    ∀ i, ∃ a, r.evidence t i = .inl a ∧ RunEndpoints (Compact.memory r i) [a] e i

theorem smallEndpoints_of_invocationHistory (h : Compact.InvocationHistory r) :
    SmallRuns r (smallEndpoints r) := by
  obtain ⟨t, cleared, runs⟩ := h
  refine ⟨t, cleared, runs, fun i => ?_⟩
  obtain ⟨a, evidence, _, _, att⟩ := Compact.executionsOfInvocations r t runs i
  exact ⟨a, evidence, runEndpoints_of_attests (Compact.memory r i) [a] att rfl rfl⟩

end Small

section Linked

variable (r : Pieces.V2.Registered)

def linkedEndpoints : Endpoints where
  initial := ![List.ofFn r.m.coord.claim.initial, List.ofFn r.m.utxo.claim.initial,
    List.ofFn r.m.interleaving.claim.initial]
  final := ![List.ofFn r.m.coord.claim.final, List.ofFn r.m.utxo.claim.final,
    List.ofFn r.m.interleaving.claim.final]

def LinkedRuns (e : Endpoints) : Prop :=
  ∃ t : Table, r.ClearedRows t ∧ ∃ w : Pieces.Witnesses r.C,
    (∀ c, r.evidence t c = .inl (w c)) ∧ Pieces.Runs r.C r.m w ∧
    RunEndpoints (Pieces.coord r.C r.m) [w 0, w 1] e 0 ∧
    RunEndpoints (Pieces.utxo r.C r.m) [w 2, w 3] e 1 ∧
    RunEndpoints (Pieces.interleaving r.C r.m) [w 4] e 2

theorem linkedEndpoints_of_trueStatement (h : Starstream.TrueStatement r) :
    LinkedRuns r (linkedEndpoints r) := by
  obtain ⟨t, cleared, w, evidence, runs⟩ := (Pieces.V2.history_iff r).mp h
  refine ⟨t, cleared, w, evidence, runs, ?_⟩
  obtain ⟨_, _, _, coord, utxo, interleaving⟩ := runs
  exact ⟨runEndpoints_of_attests _ _ coord.2.2.2.2 rfl rfl,
    runEndpoints_of_attests _ _ utxo.2.2.2.2 rfl rfl,
    runEndpoints_of_attests _ _ interleaving.2.2.2.2 rfl rfl⟩

end Linked

section History

variable {Id : Type} {n : ℕ} (r : History.Registered n)

def historyEndpoints : Endpoints where
  initial i := List.ofFn (r.checked i).claim.initial
  final i := List.ofFn (r.checked i).claim.final

def HistoryRuns (e : Endpoints) : Prop :=
  ∃ tables : Fin n → Table, (∀ j, History.Slice.ClearedRows (r, j) (tables j)) ∧
    r.Executed tables ∧ ∀ i, RunEndpoints (r.data i) (r.witnesses tables i) e i

theorem historyEndpoints_of_valid (cfg : History.Policy Id n) (entry : Id)
    (h : History.Valid cfg entry) :
    HistoryRuns (cfg.registry entry) (historyEndpoints (cfg.registry entry)) := by
  obtain ⟨tables, cleared, runs⟩ := h
  refine ⟨tables, cleared, runs, fun i => ?_⟩
  exact runEndpoints_of_attests _ _ ((cfg.registry entry).attests tables runs i).2 rfl rfl

end History

#audit_axioms ProtogaLattice.Akita.Fresh24.Transaction.smallEndpoints_of_invocationHistory
#audit_axioms ProtogaLattice.Akita.Fresh24.Transaction.linkedEndpoints_of_trueStatement
#audit_axioms ProtogaLattice.Akita.Fresh24.Transaction.historyEndpoints_of_valid

end
end ProtogaLattice.Akita.Fresh24.Transaction
