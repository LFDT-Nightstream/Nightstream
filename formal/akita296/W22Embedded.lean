import W22AuthorizedLedger
import W22Body

set_option autoImplicit false
set_option maxRecDepth 8192
set_option maxHeartbeats 1000000
set_option synthInstance.maxSize 512

namespace ProtogaLattice.Akita.Automatic.Authorized.Embedded

open Exec Ledger
open W22.BodyCodec (reader)
local notation "bytes" => W22.BodyCodec.width
open scoped BigOperators
attribute [local instance] Circuit.fact_nonSquare_v1 K30.fieldAlgebra K30.quadratic
attribute [local instance low] Classical.propDecidable

noncomputable section

variable (d : Setup)
local notation "R" => registry d

abbrev Producers (Tape : Seed → Type) :=
  ∀ a, Supply → Tape a → W22.Public.Prover ((R).direct a) bytes

def embed (a : Seed) (p : W22.Public.Prover ((R).direct a) bytes) : Prover R a bytes :=
  match p with
  | .done o => .done ⟨none, o⟩
  | .query key next => .query none key fun v => embed a (next v)

theorem embed_run (a : Seed) (p : W22.Public.Prover ((R).direct a) bytes)
    (o : Tables R a bytes) : (embed d a p).run o = ⟨none, p.run (o none)⟩ := by
  induction p with
  | done => rfl
  | query key next ih => exact ih (o none key)

theorem embed_queries (a : Seed) (p : W22.Public.Prover ((R).direct a) bytes)
    (o : Tables R a bytes) :
    (embed d a p).queries o = (p.queries (o none)).map fun key => ⟨none, key⟩ := by
  induction p with
  | done => rfl
  | query key next ih => exact congrArg (List.cons ⟨none, key⟩) (ih (o none key))

theorem embed_bound (a : Seed) {p : W22.Public.Prover ((R).direct a) bytes}
    {q b : ℕ} (bound : p.QueryBound q) (le : q ≤ b) :
    (embed d a p).QueryBound b := by
  induction bound generalizing b with
  | done => exact .done _ _
  | query key next q _ ih =>
    cases b with
    | zero => omega
    | succ b => exact .query none key _ b fun x => ih x (Nat.le_of_succ_le_succ le)

variable {Tape : Seed → Type} (p : Producers d Tape)

def compile : Family R bytes (∀ a, Tape a) := fun a s t => embed d a (p a s (t a))

theorem compile_run (a : Seed) (s : Supply) (t : ∀ a, Tape a) (o : Tables R a bytes) :
    (compile d p a s t).run o = ⟨none, (p a s (t a)).run (o none)⟩ :=
  embed_run d a _ o

theorem original_eq (a : Seed) (s : Supply) (t : ∀ a, Tape a) (b : Bank R a bytes) :
    Ledger.original R (compile d p) a s t b =
      directOutput R a ((p a s (t a)).run (oracle R a b none)).output := by
  unfold Ledger.original submitted
  rw [compile_run]
  rfl

theorem compile_bound (budget : ∀ a s t, (p a s t).QueryBound (2^20 + 507))
    (a : Seed) (s : Supply) (t : ∀ a, Tape a) :
    (compile d p a s t).QueryBound (2^21) :=
  embed_bound d a (budget a s (t a)) (by decide)

end
end ProtogaLattice.Akita.Automatic.Authorized.Embedded

#audit_axioms ProtogaLattice.Akita.Automatic.Authorized.Embedded.embed_run
#audit_axioms ProtogaLattice.Akita.Automatic.Authorized.Embedded.embed_queries
#audit_axioms ProtogaLattice.Akita.Automatic.Authorized.Embedded.embed_bound
#audit_axioms ProtogaLattice.Akita.Automatic.Authorized.Embedded.compile_run
#audit_axioms ProtogaLattice.Akita.Automatic.Authorized.Embedded.original_eq
#audit_axioms ProtogaLattice.Akita.Automatic.Authorized.Embedded.compile_bound
