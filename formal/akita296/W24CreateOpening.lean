import W24CreateEvents

set_option autoImplicit false
set_option maxRecDepth 16384
set_option synthInstance.maxSize 512
set_option maxHeartbeats 250000

namespace ProtogaLattice.Akita.Fresh24.Transaction

open W24 (SetupVector)
open Starstream (source)
open Fin.CommRing
attribute [local instance] Exec.Circuit.fact_nonSquare_v1
attribute [local instance low] Classical.propDecidable

noncomputable section

variable {Id Seed : Type} {n : ℕ} (tx : Id → Create)

namespace Small

open Factored.Small.Ideal (Protocol)
open Factored.Small.Ideal.Short

variable [Nonempty Id] (cfg : Protocol Id) (a : Producer Id Seed) (s : SetupVector)
  (sample : Sample Id Seed) (v : Result cfg)

def OpenedCreate : Prop :=
  let r := (cfg.registry v.reading.packet.entry).registered
  ExecutesCreate (tx v.reading.packet.entry) (smallEndpoints r) fun e =>
    ∃ ω, Starstream.recover cfg.registry s (reduction cfg a s sample.1) sample.2 = some ω ∧
      Factored.Small.Ideal.Raw.Opened cfg s v.reading.packet ω ∧
      ∀ i, ∃ w, r.evidence (source ω) i = .inl w ∧ RunEndpoints (Compact.memory r i) [w] e i

theorem recovered_iff :
    OpenedCreate tx cfg a s sample v ↔ Recovered cfg a s sample v ∧
      check (tx v.reading.packet.entry)
        (smallEndpoints (cfg.registry v.reading.packet.entry).registered) = true := by
  unfold OpenedCreate
  apply execution_iff
  constructor
  · rintro ⟨ω, recovered, opened, _⟩
    exact ⟨ω, recovered, opened⟩
  · rintro ⟨ω, recovered, opened⟩
    refine ⟨ω, recovered, opened, fun i => ?_⟩
    obtain ⟨w, evidence, _, _, att⟩ :=
      Compact.executionsOfInvocations (cfg.registry v.reading.packet.entry).registered (source ω) opened.2.2 i
    exact ⟨w, evidence, rfl, rfl, att.executes⟩

theorem executed_of_opened (h : OpenedCreate tx cfg a s sample v) :
    let r := (cfg.registry v.reading.packet.entry).registered
    ExecutesCreate (tx v.reading.packet.entry) (smallEndpoints r) (SmallRuns r) := by
  obtain ⟨⟨ω, _, opened, endpoints⟩, boundary⟩ := h
  exact ⟨⟨source ω, opened.2.1, opened.2.2, endpoints⟩, boundary⟩

end Small

namespace Linked

open Pieces.V2.Linked.Verifier

variable [Nonempty Id] (cfg : Protocol Id) (a : Producer Id Seed) (s : SetupVector)
  (sample : Sample Id Seed) (v : Result cfg)

def OpenedCreate : Prop :=
  let r := cfg.registry v.reading.packet.entry
  ExecutesCreate (tx v.reading.packet.entry) (linkedEndpoints r) fun e =>
    ∃ ω, Starstream.recover cfg.registry s (reduction cfg a s sample.1) sample.2 = some ω ∧
      Opened cfg s v ω ∧ ∃ w : Pieces.Witnesses r.C,
        (∀ c, r.evidence (source ω) c = .inl (w c)) ∧ Pieces.Runs r.C r.m w ∧
        RunEndpoints (Pieces.coord r.C r.m) [w 0, w 1] e 0 ∧
        RunEndpoints (Pieces.utxo r.C r.m) [w 2, w 3] e 1 ∧
        RunEndpoints (Pieces.interleaving r.C r.m) [w 4] e 2

theorem recovered_iff :
    OpenedCreate tx cfg a s sample v ↔ Recovered cfg a s sample v ∧
      check (tx v.reading.packet.entry)
        (linkedEndpoints (cfg.registry v.reading.packet.entry)) = true := by
  unfold OpenedCreate
  apply execution_iff
  constructor
  · rintro ⟨ω, recovered, opened, _⟩
    exact ⟨ω, recovered, opened⟩
  · rintro ⟨ω, recovered, opened⟩
    obtain ⟨w, evidence, runs⟩ := opened.2.2
    refine ⟨ω, recovered, opened, w, evidence, runs, ?_⟩
    obtain ⟨_, _, _, coord, utxo, interleaving⟩ := runs
    exact ⟨⟨rfl, rfl, coord.2.2.2.2.executes⟩, ⟨rfl, rfl, utxo.2.2.2.2.executes⟩,
      ⟨rfl, rfl, interleaving.2.2.2.2.executes⟩⟩

theorem executed_of_opened (h : OpenedCreate tx cfg a s sample v) :
    let r := cfg.registry v.reading.packet.entry
    ExecutesCreate (tx v.reading.packet.entry) (linkedEndpoints r) (LinkedRuns r) := by
  obtain ⟨⟨ω, _, opened, runs⟩, boundary⟩ := h
  exact ⟨⟨source ω, opened.2.1, runs⟩, boundary⟩

end Linked

namespace Multi

open History

variable (cfg : Policy Id n) (a : Producer Id Seed n) (s : SetupVector)
  (sample : Sample Id Seed n) (v : Outcome cfg)

def OpenedCreate : Prop :=
  let r := cfg.registry v.bundle.entry
  ExecutesCreate (tx v.bundle.entry) (historyEndpoints r) fun e =>
    ∃ ω : Fin n → root.Weak, (∀ i, Opened cfg a s sample v i (ω i)) ∧
      let tables := fun i => source (ω i)
      r.Executed tables ∧ ∀ i, RunEndpoints (r.data i) (r.witnesses tables i) e i

theorem recovered_iff :
    OpenedCreate tx cfg a s sample v ↔ Recovered cfg a s sample v ∧
      check (tx v.bundle.entry) (historyEndpoints (cfg.registry v.bundle.entry)) = true := by
  unfold OpenedCreate
  apply execution_iff
  constructor
  · rintro ⟨ω, opened, runs, _⟩
    exact ⟨ω, opened, runs⟩
  · rintro ⟨ω, opened, runs⟩
    refine ⟨ω, opened, runs, fun i => ?_⟩
    exact ⟨rfl, rfl, ((cfg.registry v.bundle.entry).attests _ runs i).2.executes⟩

theorem executed_of_opened (h : OpenedCreate tx cfg a s sample v) :
    let r := cfg.registry v.bundle.entry
    ExecutesCreate (tx v.bundle.entry) (historyEndpoints r) (HistoryRuns r) := by
  obtain ⟨⟨ω, opened, runs⟩, boundary⟩ := h
  exact ⟨⟨fun i => source (ω i), fun i => (opened i).2.1, runs⟩, boundary⟩

end Multi
end
end ProtogaLattice.Akita.Fresh24.Transaction

#audit_axioms ProtogaLattice.Akita.Fresh24.Transaction.Small.recovered_iff
#audit_axioms ProtogaLattice.Akita.Fresh24.Transaction.Small.executed_of_opened
#audit_axioms ProtogaLattice.Akita.Fresh24.Transaction.Linked.recovered_iff
#audit_axioms ProtogaLattice.Akita.Fresh24.Transaction.Linked.executed_of_opened
#audit_axioms ProtogaLattice.Akita.Fresh24.Transaction.Multi.recovered_iff
#audit_axioms ProtogaLattice.Akita.Fresh24.Transaction.Multi.executed_of_opened
