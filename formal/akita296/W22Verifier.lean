import W22Presentation

set_option autoImplicit false
set_option maxRecDepth 8192
set_option maxHeartbeats 1800000
set_option synthInstance.maxSize 512

namespace ProtogaLattice.Akita.W22.Public

open NightstreamFPrime.Spec (fieldModulus)
open NightstreamFPrime.Spec.Compression.Akita.Extract
open NightstreamFPrime.Spec.Compression.Akita
open scoped BigOperators
open Exec Exec.IVC Exec.IVC.Lane.JointHistory
open Fresh24.Transaction
open NightstreamFPrime.Spec.RandomOracle (OracleComp)
open K30 (retries queries)
attribute [local instance] Circuit.fact_nonSquare_v1
local notation "Q" => Params.v1Modulus
local notation "E" => Fq2 Memory.fieldModulus 2

noncomputable section

variable (r : Early.Registered) (h : Early.Shape (Early.describe r)) (tx : Create)

abbrev Response := Option Coord → Replay.CodeSlot E
abbrev Oracle (bytes : ℕ) := Address (Wire r bytes) 507 → Response
abbrev Coins (bytes : ℕ) := W22.Coins (Wire r bytes) retries
abbrev Prover (bytes : ℕ) := OracleComp (Address (Wire r bytes) 507) Response (Proof r bytes)
abbrev Family (bytes : ℕ) (Tape : Type) := Supply → Tape → Prover r bytes

def lane (c : Fin 3) : Fin r.k := Fin.cast h.arity.symm c

def endpoints (o : Output r) : Endpoints :=
  ⟨fun c => List.ofFn (Application.run r (lane r h c)).initial,
    fun c => List.ofFn (o (lane r h c)).final⟩

variable {bytes : ℕ} (parse : Reader (Body bytes)) (s : Supply)
  (p : Prover r bytes) (oracle : Oracle r bytes)

def verify (proof : Proof r bytes) (o : Oracle r bytes) : Prop :=
  check tx (endpoints r h proof.output) = true ∧
    (format r h parse).Accepted s (stream r proof) o

def compile (a : Prover r bytes) : W22.Prover (Wire r bytes) :=
  match a with
  | .done proof => .done (stream r proof)
  | .query key next => .query key fun v => compile (next v)

theorem compile_run : (compile r p).run oracle = stream r (p.run oracle) := by
  induction p with
  | done => rfl
  | query key next ih => exact ih (oracle key)

theorem compile_queries : (compile r p).queries oracle = p.queries oracle := by
  induction p with
  | done => rfl
  | query key next ih => exact congrArg (key :: ·) (ih (oracle key))

theorem compile_bound {q : ℕ} (bounded : p.QueryBound q) : (compile r p).QueryBound q := by
  induction bounded with
  | done => exact .done _ _
  | query _ _ _ _ ih => exact .query _ _ _ ih

theorem reject_transaction (proof : Proof r bytes) {roots : Roots} {io : Root}
    (boundary : Boundary (endpoints r h proof.output) roots io) (wrong : io ≠ commitment tx roots) :
    ¬ verify r h tx parse s proof oracle :=
  fun accepted => wrong ((check_at_boundary boundary).mp accepted.1)

theorem reject_endpoints (proof : Proof r bytes)
    (wrong : check tx (endpoints r h proof.output) = false) :
    ¬ verify r h tx parse s proof oracle :=
  fun accepted => Bool.noConfusion (wrong.symm.trans accepted.1)

end
end ProtogaLattice.Akita.W22.Public

#audit_axioms ProtogaLattice.Akita.W22.Public.compile_run
#audit_axioms ProtogaLattice.Akita.W22.Public.compile_queries
#audit_axioms ProtogaLattice.Akita.W22.Public.compile_bound
#audit_axioms ProtogaLattice.Akita.W22.Public.reject_transaction
#audit_axioms ProtogaLattice.Akita.W22.Public.reject_endpoints
