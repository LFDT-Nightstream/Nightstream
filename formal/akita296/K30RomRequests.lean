import K30RomObserve
import K30RomPacket

set_option autoImplicit false
set_option maxRecDepth 8192
set_option maxHeartbeats 230000
set_option synthInstance.maxSize 512

namespace ProtogaLattice.Akita.K30.Change.Rom

open Exec Exec.IVC Exec.IVC.Lane Protocols.IVC Live
open NightstreamFPrime.Spec.Compression.Akita
open NightstreamFPrime.Spec.RandomOracle (OracleComp)
attribute [local instance] Circuit.fact_nonSquare_v1 fieldAlgebra K30.quadratic

noncomputable section

variable (b : Setup) {Root Proof Link : Type} (reg : Registry b Root Proof Link)
  (a : Seed) (extra : ∀ c, Extra b Root Proof Link a c)

def requests : List (Gate.Ticket Root Proof Link) :=
  (List.finRange 4).flatMap fun c =>
    Fresh.keys (Fresh.target (b.programs.app c) (List.ofFn a) (extra c).fresh) (extra c).receipt

theorem requests_length : (requests b a extra).length = 64 := by
  simp only [requests, List.length_flatMap, List.finRange, List.map_ofFn, Function.comp_def,
    Fresh.keys_length, List.sum_ofFn]
  decide

theorem requests_nodup (adm : ∀ c, Fresh.admissible
    (Fresh.scopedTest (Fresh.PCS.test (reg.commitment a c)) (a, c))
    (Fresh.key (b.programs.app c) (List.ofFn a))
    (Fresh.target (b.programs.app c) (List.ofFn a) (extra c).fresh) (extra c).receipt) :
    (requests b a extra).Nodup := by
  apply List.nodup_flatMap.mpr
  constructor
  · intro c _
    exact List.nodup_ofFn.mpr fun _ _ eq => (adm c).1 (congrArg Fresh.point eq)
  · apply (List.nodup_finRange 4).imp
    intro i j ne
    exact Fresh.rekey_disjoint _ _ _ _ _ _ _ _ _ _ (adm i) (adm j)
      (.inl fun eq => ne (congrArg Prod.snd eq))

variable (h h' : Gate.Table Root Proof Link) (s : Supply) (packet : Packet b Root Proof Link a)
  (test : Serialized.Test) (fs : Serialized.Oracle b a) (hash : Compact.Hash)

theorem verifier_congr (same : ∀ k ∈ requests b a packet.2, h k = h' k) :
    verifier b reg a h s packet test fs hash ↔ verifier b reg a h' s packet test fs hash := by
  have eq : accepts b reg a h packet.2 = accepts b reg a h' packet.2 := by
    funext v
    apply propext
    unfold accepts Gate.check
    refine forall_congr' fun c => and_congr_right fun _ => and_congr_right fun _ =>
      and_congr_right fun _ => ?_
    rw [Fresh.paid_iff, Fresh.paid_iff]
    refine forall_congr' fun k => forall_congr' fun mem => ?_
    rw [same k (List.mem_flatMap.mpr ⟨c, List.mem_finRange c, mem⟩)]
  unfold verifier
  rw [eq]

def ticketVerifier : OracleComp (Gate.Ticket Root Proof Link) (Fin (2 ^ 20)) Prop :=
  Fresh.finish (.queryAll () (requests b a packet.2)) fun log _ =>
    verifier b reg a (Observe.answer 0 log) s packet test fs hash

theorem ticketVerifier_queries :
    (ticketVerifier b reg a s packet test fs hash).queries h = requests b a packet.2 := by
  rw [ticketVerifier, Fresh.finish_queries]
  exact OracleComp.queries_thenQueries (fun _ => requests b a packet.2) h (.done ())

theorem ticketVerifier_bound :
    (ticketVerifier b reg a s packet test fs hash).QueryBound 64 := by
  apply Fresh.finish_bound
  exact OracleComp.QueryBound.thenQueries (bound := 0) (count := 64)
    (points := fun _ => requests b a packet.2) (fun _ => (requests_length b a packet.2).le)
    (.done () 0)

theorem ticketVerifier_run :
    (ticketVerifier b reg a s packet test fs hash).run h ↔ verifier b reg a h s packet test fs hash := by
  have queries := ticketVerifier_queries b reg a h s packet test fs hash
  rw [ticketVerifier, Fresh.finish_queries] at queries
  rw [ticketVerifier, Fresh.finish_run, Fresh.observed, queries]
  exact verifier_congr b reg a _ h s packet test fs hash fun k hk =>
    (Observe.answer_map _ h _ k hk).symm

end
end ProtogaLattice.Akita.K30.Change.Rom

#audit_axioms ProtogaLattice.Akita.K30.Change.Rom.requests
#audit_axioms ProtogaLattice.Akita.K30.Change.Rom.requests_length
#audit_axioms ProtogaLattice.Akita.K30.Change.Rom.requests_nodup
#audit_axioms ProtogaLattice.Akita.K30.Change.Rom.verifier_congr
#audit_axioms ProtogaLattice.Akita.K30.Change.Rom.ticketVerifier
#audit_axioms ProtogaLattice.Akita.K30.Change.Rom.ticketVerifier_queries
#audit_axioms ProtogaLattice.Akita.K30.Change.Rom.ticketVerifier_bound
#audit_axioms ProtogaLattice.Akita.K30.Change.Rom.ticketVerifier_run
