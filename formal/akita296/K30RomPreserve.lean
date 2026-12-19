import K30RomObserve
import K30ChangeCompactAnswers

set_option autoImplicit false
set_option maxRecDepth 8192
set_option maxHeartbeats 1200000
set_option synthInstance.maxSize 512

namespace ProtogaLattice.Akita.K30.Change.Rom.Observe

open NightstreamFPrime.Spec.RandomOracle (OracleComp)
open NightstreamFPrime.Spec.Compression.Akita.Digest (Run)
open NightstreamFPrime.Spec.Compression.Akita.Replay.Simulate
open Fresh24.W24.HistoryObserver (bind_queries)
open Compact
attribute [local instance low] Classical.propDecidable
attribute [local instance] ProtogaLattice.Exec.Circuit.fact_nonSquare_v1

noncomputable section

variable {D : Deployment} {M Raw X Y W : Type}
  (cfg : Config D M Raw Y) (p : Experiment D M TypedReply X) (project : X → Raw)
  (aux : Oracle D M) (hash : Hash)

private def full : Experiment D M TypedReply (X × Option (Reading Y)) :=
  p.follow fun x => (verify cfg (project x)).map fun v => (x, v)

private theorem forget {A : Type} (x : X) (run : Experiment D M TypedReply A) :
    (run.map fun v => (x, v)).map Prod.snd = run := by
  induction run with
  | done => rfl
  | challenge a _ ih => exact congrArg (Run.challenge a) (funext ih)
  | digest m _ ih => exact congrArg (Run.digest m) (funext ih)

private theorem full_check :
    (full cfg p project).map Prod.snd = check cfg (p.map project) := by
  induction p with
  | done x => exact forget x (verify cfg (project x))
  | challenge a _ ih => exact congrArg (Run.challenge a) (funext ih)
  | digest m _ ih => exact congrArg (Run.digest m) (funext ih)

private theorem queries_map {A B : Type} (run : Experiment D M TypedReply A) (f : A → B)
    (table : Key D M → TypedReply) (cache : Cache (Point D M) (Key D M))
    (record : List (Input × DigestValue)) :
    (comp resolve (fun pt => projection pt.base) aux hash (run.map f) cache record).queries table =
    (comp resolve (fun pt => projection pt.base) aux hash run cache record).queries table := by
  induction run generalizing cache record with
  | done => rfl
  | digest m _ ih => exact ih (hash m) cache _
  | challenge a _ ih =>
    rw [Run.map, comp_challenge, comp_challenge]
    cases (cache a).getD (resolve record a) with
    | none => exact ih _ _ _
    | some k => exact congrArg (k :: ·) (ih _ _ _)

def restore (log : List (Key D M × TypedReply)) : X :=
  (replay projection aux hash (full cfg p project) log).1

theorem restore_logOf (output : Option (Reading Y) → Submission D W M)
    (table : Key D M → TypedReply) :
    restore cfg p project aux hash
      (logOf (compile projection aux hash (check cfg (p.map project)) output) table) =
    p.eval (simulated cfg (p.map project) hash table aux) hash := by
  have logs : logOf (compile projection aux hash (check cfg (p.map project)) output) table =
      logOf (compile projection aux hash (full cfg p project) (output ∘ Prod.snd)) table := by
    rw [← full_check, logOf, logOf, compile, compile, bind_queries, bind_queries,
      queries_map, OracleComp.queries, OracleComp.queries]
  rw [restore, logs, replay_logOf, full, Run.eval_follow, Run.eval_map]
  unfold simulated oracle
  rw [← full_check, simulate_map]
  rfl

end
end ProtogaLattice.Akita.K30.Change.Rom.Observe

#audit_axioms ProtogaLattice.Akita.K30.Change.Rom.Observe.restore
#audit_axioms ProtogaLattice.Akita.K30.Change.Rom.Observe.restore_logOf
