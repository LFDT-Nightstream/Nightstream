import K30ChangeCompactCompile
import K30ChangeExperiment

set_option autoImplicit false
set_option maxRecDepth 8192
set_option maxHeartbeats 1200000
set_option synthInstance.maxSize 512

namespace ProtogaLattice.Akita.K30.Change.Rom.Observe

open NightstreamFPrime.Spec.RandomOracle (OracleComp)
open NightstreamFPrime.Spec.Compression.Akita.Replay.Simulate
open Fresh24.W24.HistoryObserver (bind_queries)
open Compact
attribute [local instance low] Classical.propDecidable
attribute [local instance] ProtogaLattice.Exec.Circuit.fact_nonSquare_v1

noncomputable section

def answer {K V : Type} (fallback : V) (log : List (K × V)) (key : K) : V :=
  match log with
  | [] => fallback
  | (k, v) :: tail => if k = key then v else answer fallback tail key

theorem answer_map {K V : Type} (fallback : V) (table : K → V) (keys : List K)
    (key : K) (asked : key ∈ keys) :
    table key = answer fallback (keys.map fun k => (k, table k)) key := by
  induction keys with
  | nil => simp at asked
  | cons k tail ih =>
    rw [List.map_cons, answer]
    split
    · subst k
      rfl
    · exact ih ((List.mem_cons.mp asked).resolve_left (Ne.symm ‹k ≠ key›))

variable {D : Deployment} {M X A B : Type} (φ : Key D M → TypedReply × B → B)
  (aux : Point D M → B) (hash : Hash) (run : Experiment D M B A)

def replay (log : List (Key D M × TypedReply)) : A :=
  ((comp resolve (fun p => φ p.base) aux hash run (fun _ => none) []).run
    (answer (Classical.ofNonempty : TypedReply) log)).1

theorem replay_logOf (output : A → Submission D X M) (table : Key D M → TypedReply) :
    replay φ aux hash run (logOf (compile φ aux hash run output) table) =
      run.eval (oracle resolve (fun p => φ p.base) table aux hash run []) hash := by
  rw [replay, logOf, compile, bind_queries, OracleComp.queries, List.append_nil,
    OracleComp.run_congr table _ _ (answer_map _ table _), comp_run]
  exact simulate_oracle resolve (fun p => φ p.base) table aux hash run []

end
end ProtogaLattice.Akita.K30.Change.Rom.Observe

#audit_axioms ProtogaLattice.Akita.K30.Change.Rom.Observe.answer
#audit_axioms ProtogaLattice.Akita.K30.Change.Rom.Observe.answer_map
#audit_axioms ProtogaLattice.Akita.K30.Change.Rom.Observe.replay
#audit_axioms ProtogaLattice.Akita.K30.Change.Rom.Observe.replay_logOf
