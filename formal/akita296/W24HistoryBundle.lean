import W24HistoryReader
import W24HistoryMemory
import W24HistoryQueries

set_option autoImplicit false
set_option maxRecDepth 16384
set_option maxHeartbeats 1300000

namespace ProtogaLattice.Akita.Fresh24.History

open NightstreamFPrime.Spec.Compression.Akita
open NightstreamFPrime.Spec.Compression.Akita.Replay
open W24Link
open W24Link.Work.Law (Stage stage)
open ProtogaLattice.Exec
open Starstream (Registration)
open Factored.Small (Submission widths tails)
open Factored.Small.Ideal
open Factored.Small.Ideal.Short (Job Point masked Input DigestValue Hash positions resolve back resolves
  select select_fibres Clean)
open Pieces.V2.Linked.Verifier (Oracle Experiment)
attribute [local instance] Circuit.fact_nonSquare_v1
attribute [local instance low] Classical.propDecidable
attribute [local irreducible] Factored.Small.read masked resolve Bytes.array

noncomputable section

abbrev SlotId (Id : Type) (n : ℕ) := Id × Fin n

structure Policy (Id : Type) (n : ℕ) where
  length_le : n ≤ 64
  registry : Id → Registered n
  schedule : SlotId Id n → Factored.Small.Ideal.Schedule
  session : SlotId Id n → List UInt8 → DirectBytes.Draws → Fin 4 → Zq

structure Bundle (Id : Type) (n : ℕ) where
  entry : Id
  proof : Fin n → ByteArray

variable {Id : Type} {n : ℕ}

def Bundle.piece (b : Bundle Id n) (i : Fin n) : Raw.Packet (SlotId Id n) :=
  ⟨(b.entry, i), b.proof i⟩

def Policy.config (cfg : Policy Id n) : Config (SlotId Id n) (Slice n) :=
  ⟨fun k => (cfg.registry k.1, k.2), cfg.schedule, cfg.session⟩

structure Outcome (cfg : Policy Id n) where
  bundle : Bundle Id n
  readings : Fin n → Option (Result cfg.config)

def Outcome.Accepted {cfg : Policy Id n} (x : Outcome cfg) : Prop :=
  ∀ i, ∃ v, x.readings i = some v ∧ v.Accepted

variable (cfg : Policy Id n) (p : Experiment (SlotId Id n) (Bundle Id n))

def tests (b : Bundle Id n) (i : Fin n) := verify cfg.config (b.piece i)

def check : Experiment (SlotId Id n) (Outcome cfg) :=
  p.follow fun b => (Digest.Run.collect (tests cfg b)).follow fun out => .done ⟨b, out⟩

theorem check_counts (lim : p.Bound 1023 1023) :
    (check cfg p).Bound (1023 + n * 568) (1023 + n * 2) := by
  refine Digest.Run.Bound.follow (r := n * 568 + 0) (s := n * 2 + 0) lim fun b => ?_
  have each : ∀ i, (tests cfg b i).Bound 568 2 := fun _ => verify_bound ..
  exact (Digest.Run.Bound.collect each).follow (r := 0) (s := 0) fun _ => .done _ _ _

theorem check_bound (lim : p.Bound 1023 1023) : (check cfg p).Bound 37375 1151 := by
  have le := cfg.length_le
  exact (check_counts cfg p lim).mono (by omega) (by omega)

variable (fs : Oracle (SlotId Id n)) (hash : Hash)

theorem checked :
    (check cfg p).eval fs hash = ⟨p.eval fs hash, fun i => (tests cfg (p.eval fs hash) i).eval fs hash⟩ := by
  rw [check, Digest.Run.eval_follow, Digest.Run.eval_follow, Digest.Run.eval_collect]
  rfl

theorem piece_result (i : Fin n) :
    let x := (check cfg p).eval fs hash
    (verify cfg.config (x.bundle.piece i)).eval fs hash = x.readings i := by
  rw [checked]
  rfl

theorem covers (i : Fin n) :
    let x := (check cfg p).eval fs hash
    ∀ key ∈ (verify cfg.config (x.bundle.piece i)).trace fs hash,
      key ∈ (check cfg p).trace fs hash := by
  rw [checked]
  intro x key mem
  rw [check, Digest.Run.trace_follow, Digest.Run.trace_follow]
  exact List.mem_append_right _ (List.mem_append_left _
    (Digest.Run.trace_mem (tests cfg (p.eval fs hash)) fs hash i mem))

#audit_axioms ProtogaLattice.Akita.Fresh24.History.check_counts
#audit_axioms ProtogaLattice.Akita.Fresh24.History.check_bound
#audit_axioms ProtogaLattice.Akita.Fresh24.History.checked
#audit_axioms ProtogaLattice.Akita.Fresh24.History.piece_result
#audit_axioms ProtogaLattice.Akita.Fresh24.History.covers
end
end ProtogaLattice.Akita.Fresh24.History
