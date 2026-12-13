import W24AuxiliaryCache
import W24ReplayPass

set_option autoImplicit false

namespace ProtogaLattice.Akita.Fresh24.Auxiliary

open Adaptive (Table Run)
open NightstreamFPrime.Spec.RandomOracle (OracleComp)

section

variable {Point Addr D Y O U : Type} {Cell : Addr → Type} (f : O → U)
  (seed : Table (Value (Point := Point) D Y Cell))

def report : Program Point D Y Cell O → Program Point D Y Cell (U × List Addr)
  | .done out => .done (f out, [])
  | .query k next => .query k fun x =>
      (report (next x)).bind fun z => .done (z.1, k.address.toList ++ z.2)

theorem report_run (p : Program Point D Y Cell O) :
    (report f p).run seed = (f (observe p seed).1, (observe p seed).2) := by
  induction p with
  | done => rfl
  | query k _ ih =>
    simp only [report, Adaptive.Run.run, Adaptive.Run.run_bind, ih, observe, Adaptive.Run.queries,
      List.filterMap_cons]
    cases k.address <;> rfl

theorem report_bound {n : ℕ} {p : Program Point D Y Cell O} (h : p.Bound n) :
    (report f p).Bound n := by
  induction h with
  | done => exact .done _ _
  | query _ _ _ _ ih =>
    exact .query _ _ _ fun x => Adaptive.Run.Bound.bind (m := 0) (ih x) (fun _ => .done _ _)

end

variable {K T U Z : Type} {V : K → Type} (call : T → Run K V U)

def execute : OracleComp T U Z → Run K V Z
  | .done z => .done z
  | .query t next => (call t).bind fun u => execute (next u)

variable (seed : Table V) (reply : T → U)
  (exact_call : ∀ t, (call t).run seed = reply t)
  {n : ℕ} (cost : ∀ t, (call t).Bound n)

include exact_call in
theorem execute_run (driver : OracleComp T U Z) :
    (execute call driver).run seed = driver.run reply := by
  induction driver with
  | done => rfl
  | query t _ ih =>
    rw [execute, Adaptive.Run.run_bind, exact_call]
    exact ih (reply t)

private theorem length_le {p : Run K V U} {m : ℕ} (h : p.Bound m) :
    (p.queries seed).length ≤ m := by
  induction h with
  | done => exact Nat.zero_le _
  | query k _ _ _ ih => exact Nat.succ_le_succ (ih (seed k))

include exact_call cost in
theorem execute_cost (driver : OracleComp T U Z) :
    ((execute call driver).queries seed).length ≤ (driver.queries reply).length * n := by
  induction driver with
  | done => exact Nat.zero_le _
  | query t _ ih =>
    rw [execute, Adaptive.Run.queries_bind, List.length_append, exact_call, OracleComp.queries,
      List.length_cons, Nat.succ_mul, Nat.add_comm]
    exact Nat.add_le_add (ih (reply t)) (length_le seed (cost t))

include exact_call in
theorem execute_agrees (driver : OracleComp T U Z) (other : Table V)
    (same : ∀ k ∈ (execute call driver).queries seed, other k = seed k) :
    ∀ t ∈ driver.queries reply, (call t).run other = reply t := by
  induction driver with
  | done => simp [OracleComp.queries]
  | query t next ih =>
    rw [execute, Adaptive.Run.queries_bind, exact_call] at same
    intro j hj
    rw [OracleComp.queries, List.mem_cons] at hj
    rcases hj with rfl | h
    · exact (replay_agrees seed (call _) other fun _ hk =>
        same _ (List.mem_append_left _ hk)).1.trans (exact_call _)
    · exact ih (reply t) (fun _ hk => same _ (List.mem_append_right _ hk)) _ h

variable [DecidableEq K]

def sparse (driver : OracleComp T U Z) := memo (execute call driver) []

structure Faithful (driver : OracleComp T U Z) (limit : ℕ) : Prop where
  output : (sparse call driver).run seed = driver.run reply
  unique : ((sparse call driver).queries seed).Nodup
  entries : ((sparse call driver).queries seed).length ≤ ((execute call driver).queries seed).length
  lookups : ((execute call driver).queries seed).length ≤ (driver.queries reply).length * limit
  agrees : ∀ other : Table V, (∀ k ∈ (sparse call driver).queries seed, other k = seed k) →
    ∀ t ∈ driver.queries reply, (call t).run other = reply t

include exact_call cost in
theorem faithful (driver : OracleComp T U Z) : Faithful call seed reply driver n := by
  obtain ⟨out, unique, len, hit⟩ := memo_exact seed (execute call driver) [] (by simp [Valid, lookup])
  exact ⟨out.trans (execute_run call seed reply exact_call driver), unique, len,
    execute_cost call seed reply exact_call cost driver,
    fun other same => execute_agrees call seed reply exact_call driver other
      fun k hk => same k ((hit k).mpr ⟨hk, rfl⟩)⟩

end ProtogaLattice.Akita.Fresh24.Auxiliary

#audit_axioms ProtogaLattice.Akita.Fresh24.Auxiliary.report_run
#audit_axioms ProtogaLattice.Akita.Fresh24.Auxiliary.report_bound
#audit_axioms ProtogaLattice.Akita.Fresh24.Auxiliary.execute_run
#audit_axioms ProtogaLattice.Akita.Fresh24.Auxiliary.execute_cost
#audit_axioms ProtogaLattice.Akita.Fresh24.Auxiliary.execute_agrees
#audit_axioms ProtogaLattice.Akita.Fresh24.Auxiliary.faithful
