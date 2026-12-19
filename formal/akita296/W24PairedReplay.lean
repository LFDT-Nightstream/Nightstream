import W24LinkedVerifier
import W24ShortProgram

set_option autoImplicit false
set_option maxRecDepth 16384
set_option maxHeartbeats 1200000

namespace ProtogaLattice.Akita.Fresh24.Factored.Small.Ideal.Paired

open NightstreamFPrime.Spec.Compression.Akita.Replay.Simulate
open NightstreamFPrime.Spec.RandomOracle (OracleComp)
open Factored.Small (Submission project project_bound project_output)
open Factored.Small.Ideal.Short (Hash resolve select)
open Pieces.V2.Linked.Verifier (Experiment Oracle)

attribute [local instance low] Classical.propDecidable

noncomputable section

section
variable {P Y A B : Type} (f : A → B)

private def adapt : OracleComp P Y A → Adaptive.Run P (fun _ => Y) B
  | .done x => .done (f x)
  | .query k next => .query k fun y => adapt (next y)

private theorem adapt_bound {p : OracleComp P Y A} {n : ℕ}
    (bound : p.QueryBound n) : (adapt f p).Bound n := by
  induction bound with
  | done => exact .done _ _
  | query _ _ _ _ ih => exact .query _ _ _ ih

private theorem adapt_run (p : OracleComp P Y A) (fs : P → Y) :
    (adapt f p).run fs = f (p.run fs) := by
  induction p with
  | done => rfl
  | query k _ ih => exact ih (fs k)
end

variable {Id O : Type} (p : Experiment Id O) (out : O → Submission Id)
  (hash : Hash) (aux : Oracle Id) (tape : Tape Id)

def replay : Starstream.Producer Id :=
  let program : Program Id (Submission Id) :=
    adapt (fun result => out result.1) (comp resolve select aux hash p (fun _ => none) [])
  project (program.compile emit tape)

theorem replay_bound {q h : ℕ} (lim : p.Bound q h) : (replay p out hash aux tape).QueryBound q := by
  apply project_bound
  apply compile_bound
  exact adapt_bound _ (comp_bound resolve select aux hash lim (fun _ => none) [])

theorem replay_run (table : Starstream.Oracle Id) :
    (replay p out hash aux tape).run table =
      (out (p.eval (oracle resolve select (feed tape table) aux hash p []) hash)).pages := by
  simp only [replay, project_output, compile_run, adapt_run, comp_run, simulate_oracle]

#audit_axioms ProtogaLattice.Akita.Fresh24.Factored.Small.Ideal.Paired.replay_bound
#audit_axioms ProtogaLattice.Akita.Fresh24.Factored.Small.Ideal.Paired.replay_run
end
end ProtogaLattice.Akita.Fresh24.Factored.Small.Ideal.Paired
