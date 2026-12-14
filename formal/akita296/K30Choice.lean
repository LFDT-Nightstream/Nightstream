import NightstreamFPrime.Spec.RandomOracle
import tests.Meta.AxiomAudit

set_option autoImplicit false

namespace ProtogaLattice.Akita.Choice

open NightstreamFPrime.Spec.RandomOracle

variable {I : Type}

abbrev Tables (Key Reply : I → Type) := ∀ i, Key i → Reply i

inductive Producer (Key Reply : I → Type) (Out : Type) where
  | done (x : Out)
  | query (i : I) (key : Key i) (next : Reply i → Producer Key Reply Out)

namespace Producer

variable {Key Reply : I → Type} {Out B : Type}

def run (tables : Tables Key Reply) : Producer Key Reply Out → Out
  | .done x => x
  | .query i key next => (next (tables i key)).run tables

def queries (tables : Tables Key Reply) : Producer Key Reply Out → List (Σ i, Key i)
  | .done _ => []
  | .query i key next => ⟨i, key⟩ :: (next (tables i key)).queries tables

def observed (tables : Tables Key Reply) :
    Producer Key Reply Out → List (Σ i, Key i × Reply i)
  | .done _ => []
  | .query i key next =>
    ⟨i, key, tables i key⟩ :: (next (tables i key)).observed tables

inductive QueryBound : Producer Key Reply Out → ℕ → Prop where
  | done (x : Out) (bound : ℕ) : QueryBound (.done x) bound
  | query (i : I) (key : Key i) (next : Reply i → Producer Key Reply Out) (bound : ℕ)
      (each : ∀ answer, QueryBound (next answer) bound) :
      QueryBound (.query i key next) (bound + 1)

theorem QueryBound.queries_length_le {p : Producer Key Reply Out} {q : ℕ}
    (bounded : p.QueryBound q) (tables : Tables Key Reply) :
    (p.queries tables).length ≤ q := by
  induction bounded with
  | done => exact Nat.zero_le _
  | query i key _ _ _ ih => exact Nat.succ_le_succ (ih (tables i key))

theorem QueryBound.observed_length_le {p : Producer Key Reply Out} {q : ℕ}
    (bounded : p.QueryBound q) (tables : Tables Key Reply) :
    (p.observed tables).length ≤ q := by
  induction bounded with
  | done => exact Nat.zero_le _
  | query i key _ _ _ ih => exact Nat.succ_le_succ (ih (tables i key))

private theorem increase {K R : Type} {p : OracleComp K R B} {q : ℕ}
    (bounded : p.QueryBound q) : p.QueryBound (q + 1) := by
  induction bounded with
  | done => exact .done _ _
  | query _ _ _ _ ih => exact .query _ _ _ ih

variable [DecidableEq I] (p : Producer Key Reply Out) (i : I) (side : Tables Key Reply)

def project (p : Producer Key Reply Out) (i : I) (side : Tables Key Reply)
    (decode : Out → B) : OracleComp (Key i) (Reply i) B :=
  match p with
  | .done x => .done (decode x)
  | .query j key next =>
    if h : j = i then
      .query (h ▸ key) fun answer => project (next (h.symm ▸ answer)) i side decode
    else project (next (side j key)) i side decode

/-- Replay consumes one local answer per query in the selected domain, in order.
A truncated local log stops replay at the first missing answer. -/
def observeFrom (p : Producer Key Reply Out) (i : I) (side : Tables Key Reply)
    (log : List (Key i × Reply i)) : List (Σ j, Key j × Reply j) :=
  match p with
  | .done _ => []
  | .query j key next =>
    if h : j = i then
      match log with
      | [] => []
      | (_, answer) :: rest =>
        ⟨j, key, h.symm ▸ answer⟩ :: observeFrom (next (h.symm ▸ answer)) i side rest
    else ⟨j, key, side j key⟩ :: observeFrom (next (side j key)) i side log

theorem QueryBound.project {p : Producer Key Reply Out} {q : ℕ} (bounded : p.QueryBound q)
    (i : I) (side : Tables Key Reply) (decode : Out → B) :
    (p.project i side decode).QueryBound q := by
  induction bounded with
  | done => exact .done _ _
  | query j key next q _ ih =>
    by_cases h : j = i
    · subst j
      simp only [Producer.project]
      exact .query _ _ q ih
    · rw [Producer.project, dite_eq_right h]
      exact increase (ih (side j key))

variable (decode : Out → B) (table : Key i → Reply i)

theorem project_update :
    p.project i (Function.update side i table) decode = p.project i side decode := by
  induction p with
  | done => rfl
  | query j key next ih =>
    by_cases h : j = i
    · subst j
      simp [project, ih]
    · simp [project, h, ih]

theorem run_project :
    (p.project i side decode).run table = decode (p.run (Function.update side i table)) := by
  induction p with
  | done => rfl
  | query j key next ih =>
    by_cases h : j = i
    · subst j
      simp only [project, run, Function.update_self]
      exact ih _
    · simp only [project, dite_eq_right h, run, Function.update_of_ne h]
      exact ih _

theorem queries_project :
    ((p.project i side decode).queries table).map (Sigma.mk i) =
      (p.queries (Function.update side i table)).filter (fun k => k.1 == i) := by
  induction p with
  | done => rfl
  | query j key next ih =>
    by_cases h : j = i
    · subst j
      simp [project, OracleComp.queries, queries, ih]
    · simp [project, queries, h, ih]

theorem observeFrom_project :
    p.observeFrom i side (((p.project i side decode).queries table).map fun k => (k, table k)) =
      p.observed (Function.update side i table) := by
  induction p with
  | done => rfl
  | query j key next ih =>
    by_cases h : j = i
    · subst j
      simp [project, OracleComp.queries, observeFrom, observed, ih]
    · simp [project, observeFrom, observed, h, ih]

theorem observeFrom_update (log : List (Key i × Reply i)) :
    p.observeFrom i (Function.update side i table) log = p.observeFrom i side log := by
  induction p generalizing log with
  | done => rfl
  | query j key next ih =>
    by_cases h : j = i
    · subst j
      cases log <;> simp [observeFrom, ih]
    · simp [observeFrom, h, ih]

end Producer
end ProtogaLattice.Akita.Choice

#audit_axioms ProtogaLattice.Akita.Choice.Producer.QueryBound.queries_length_le
#audit_axioms ProtogaLattice.Akita.Choice.Producer.QueryBound.observed_length_le
#audit_axioms ProtogaLattice.Akita.Choice.Producer.QueryBound.project
#audit_axioms ProtogaLattice.Akita.Choice.Producer.project_update
#audit_axioms ProtogaLattice.Akita.Choice.Producer.run_project
#audit_axioms ProtogaLattice.Akita.Choice.Producer.queries_project
#audit_axioms ProtogaLattice.Akita.Choice.Producer.observeFrom_project
#audit_axioms ProtogaLattice.Akita.Choice.Producer.observeFrom_update
