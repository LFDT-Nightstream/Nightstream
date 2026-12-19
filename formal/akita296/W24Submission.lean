import W24FactoredRunSmall
import W24CompactSecurity

/-! Akita Definition 10.15. Project the kind-17 prover onto its page sequence
without replaying the prover or changing any query, including on private retries. -/

set_option autoImplicit false
set_option maxRecDepth 8192

namespace ProtogaLattice.Akita.Fresh24.Factored.Small
open NightstreamFPrime.Spec.Compression.Akita
open NightstreamFPrime.Spec.Compression.Akita.Extract (Address transcript)
open NightstreamFPrime.Spec.RandomOracle (OracleComp)
open NightstreamFPrime.Spec.Checkpoint (Protocol)
open ProtogaLattice.Exec
open Starstream (Transcript Program Oracle Producer)
open W24 (SetupVector)
attribute [local instance] Circuit.fact_nonSquare_v1
local notation "E" => Fq2 Memory.fieldModulus 2

noncomputable section

structure Submission (Id : Type) where
  raw : ByteArray
  pages : ℕ → Starstream.Message Id

abbrev Prover (Id : Type) := OracleComp (Address (Starstream.Message Id) 568)
  (Option W24Link.Coord → Replay.CodeSlot E) (Submission Id)

abbrev Attack (Id Seed : Type) := SetupVector → Seed → Prover Id

variable {Id Seed : Type}

def project : Prover Id → Producer Id
  | .done result => .done result.pages
  | .query addr k => .query addr fun reply => project (k reply)

theorem project_output (p : Prover Id) (table : Oracle Id) :
    (project p).run table = (p.run table).pages := by
  induction p with
  | done => rfl
  | query addr _ ih => exact ih (table addr)

theorem project_queries (p : Prover Id) (table : Oracle Id) :
    (project p).queries table = p.queries table := by
  induction p with
  | done => rfl
  | query addr _ ih => exact congrArg (addr :: ·) (ih (table addr))

theorem project_bound {p : Prover Id} {q : ℕ} (bound : p.QueryBound q) :
    (project p).QueryBound q := by
  induction bound with
  | done => exact .done _ _
  | query _ _ _ _ ih => exact .query _ _ _ ih

def program (attack : Attack Id Seed) : Program Id Seed :=
  fun s seed => project (attack s seed)

theorem limited (attack : Attack Id Seed) {q : ℕ}
    (bound : ∀ s seed, (attack s seed).QueryBound q) : Starstream.Limited (program attack) q :=
  fun s seed => project_bound (bound s seed)

def path (registry : Id → Compact.Statement) (s : SetupVector) (sub : Submission Id)
    (table : Oracle Id) : Transcript Id :=
  (transcript 568 (Starstream.Accepted registry s)).path sub.pages table 568

theorem fixed_run (registry : Id → Compact.Statement) (s : SetupVector)
    (p : Prover Id) (table : Oracle Id) :
    Starstream.original registry s (project p) table = path registry s (p.run table) table := by
  unfold Starstream.original Protocol.final Protocol.input
  rw [project_output]
  rfl

theorem first_page (registry : Id → Compact.Statement) (s : SetupVector)
    (p : Prover Id) (table : Oracle Id) :
    (Starstream.original registry s (project p) table).wire 0 = (p.run table).pages 0 := by
  rw [Starstream.first_original, project_output]

#audit_axioms ProtogaLattice.Akita.Fresh24.Factored.Small.project_output
#audit_axioms ProtogaLattice.Akita.Fresh24.Factored.Small.project_queries
#audit_axioms ProtogaLattice.Akita.Fresh24.Factored.Small.project_bound
#audit_axioms ProtogaLattice.Akita.Fresh24.Factored.Small.fixed_run
#audit_axioms ProtogaLattice.Akita.Fresh24.Factored.Small.first_page
end
end ProtogaLattice.Akita.Fresh24.Factored.Small
