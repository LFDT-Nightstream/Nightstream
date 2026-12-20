import W24CouplingLaw

/-! Akita, Appendix E.1. The extra random tape is indexed by address, so
a repeated request receives exactly the same encoded answer. -/

set_option autoImplicit false
namespace ProtogaLattice.Akita.Fresh24.Adaptive

open NightstreamFPrime.Spec.RandomOracle (OracleComp)
open NightstreamFPrime.Spec.Compression.Akita.Replay (expect_coupled)
open NightstreamFPrime.Spec.Checkpoint (expect_pair)
open scoped BigOperators

inductive Run (Key : Type) (Bytes : Key → Type) (Output : Type)
  | done (out : Output)
  | query (key : Key) (next : Bytes key → Run Key Bytes Output)

variable {Key Reply Output : Type} {Bytes : Key → Type}

abbrev Table (Bytes : Key → Type) := (a : Key) → Bytes a

namespace Run

def run (fs : Table Bytes) : Run Key Bytes Output → Output
  | .done out => out
  | .query a k => (k (fs a)).run fs

def queries (fs : Table Bytes) : Run Key Bytes Output → List Key
  | .done _ => []
  | .query a k => a :: (k (fs a)).queries fs

inductive Bound : Run Key Bytes Output → ℕ → Prop
  | done (out : Output) (n : ℕ) : Bound (.done out) n
  | query (a : Key) (k : Bytes a → Run Key Bytes Output) (n : ℕ)
      (each : ∀ x, Bound (k x) n) : Bound (.query a k) (n + 1)

variable (emit : (a : Key) → Reply × Bytes a → Bytes a)

def feed (aux : Table Bytes) (table : Key → Reply) : Table Bytes := fun a => emit a (table a, aux a)

def compile (aux : Table Bytes) : Run Key Bytes Output → OracleComp Key Reply Output
  | .done out => .done out
  | .query a k => .query a fun r => (k (emit a (r, aux a))).compile aux

theorem compile_run (aux : Table Bytes) (table : Key → Reply) (p : Run Key Bytes Output) :
    (p.compile emit aux).run table = p.run (feed emit aux table) := by
  induction p with
  | done => rfl
  | query a _ ih => exact ih (emit a (table a, aux a))

theorem compile_queries (aux : Table Bytes) (table : Key → Reply) (p : Run Key Bytes Output) :
    (p.compile emit aux).queries table = p.queries (feed emit aux table) := by
  induction p with
  | done => rfl
  | query a _ ih => exact congrArg (a :: ·) (ih (emit a (table a, aux a)))

theorem compile_bound (aux : Table Bytes) {p : Run Key Bytes Output} {n : ℕ} (h : p.Bound n) :
    (p.compile emit aux).QueryBound n := by
  induction h with
  | done => exact .done _ _
  | query a _ _ _ ih => exact .query _ _ _ fun r => ih (emit a (r, aux a))

variable [Fintype Key] [DecidableEq Key] [Fintype Reply] [Nonempty Reply]
  [∀ a, Fintype (Bytes a)] [∀ a, Nonempty (Bytes a)]

private def zip : Table Bytes × (Key → Reply) ≃ ((a : Key) → Reply × Bytes a) where
  toFun x a := (x.2 a, x.1 a)
  invFun z := (fun a => (z a).2, fun a => (z a).1)
  left_inv _ := rfl
  right_inv _ := rfl

theorem law
    (fibres : ∀ a y, Nat.card {x // emit a x = y} = Fintype.card Reply)
    (f : Table Bytes → ℝ) :
    (𝔼 aux : Table Bytes, 𝔼 table : Key → Reply, f (feed emit aux table)) = 𝔼 fs, f fs := by
  rw [← expect_pair (fun x : Table Bytes × (Key → Reply) => f (feed emit x.1 x.2))]
  exact (Fintype.expect_equiv zip _ _ (fun _ => rfl)).trans (expect_coupled emit fibres f)

theorem adaptive
    (fibres : ∀ a y, Nat.card {x // emit a x = y} = Fintype.card Reply)
    (p : Run Key Bytes Output) (f : Table Bytes → Output → ℝ) :
    (𝔼 aux : Table Bytes, 𝔼 table : Key → Reply, f (feed emit aux table) ((p.compile emit aux).run table)) =
      𝔼 fs, f fs (p.run fs) := by
  simp only [compile_run]
  exact law emit fibres fun fs => f fs (p.run fs)

#audit_axioms ProtogaLattice.Akita.Fresh24.Adaptive.Run.compile_run
#audit_axioms ProtogaLattice.Akita.Fresh24.Adaptive.Run.compile_queries
#audit_axioms ProtogaLattice.Akita.Fresh24.Adaptive.Run.compile_bound
#audit_axioms ProtogaLattice.Akita.Fresh24.Adaptive.Run.law
#audit_axioms ProtogaLattice.Akita.Fresh24.Adaptive.Run.adaptive

end Run
end ProtogaLattice.Akita.Fresh24.Adaptive
