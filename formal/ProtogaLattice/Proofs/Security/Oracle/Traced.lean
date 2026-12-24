import ProtogaLattice.Proofs.Security.Oracle.Trace

/-!
# A computation that returns its own trace, and a value read back from it

Paper: ePrint 2023/1646, Theorem 1, whose reduction outputs the first vertex of a transcript
that fails: an adversary may end with any function of the answers it received, at no query.

* `OracleComp.traced A`: `A` with its queries and answers in the result. It has the result, the
  trace and the query bound of `A` (`run_traced`, `trace_traced`, `QueryBound.traced`).
* `OracleComp.trace_eq_of_trace`: a trace depends on the table through its own answers alone,
  as a run does (`run_eq_of_trace`).
* `tableOf d tr`: the table that answers a query with the first answer the list `tr` gives it,
  and as `d` elsewhere. `tableOf_trace`: it gives every query of a trace the trace's answer.
* `OracleComp.readBack A d f`: `A`, then `f` of the table of its trace. Where `f` depends on the
  table through the answers of the trace of `A` alone, its result on `O` is `f O`
  (`run_readBack`), with the trace and the query bound of `A` (`trace_readBack`,
  `QueryBound.readBack`).
-/

namespace ProtogaLattice.RoK

/-- The table that answers a query with the first answer the list `tr` gives it, and as `d`
where `tr` has none. -/
def tableOf {T F : Type*} [DecidableEq T] (d : T → F) (tr : List (T × F)) : T → F :=
  fun t => ((tr.find? fun e => e.1 = t).map Prod.snd).getD (d t)

namespace OracleComp

variable {T F α β : Type*}

/-- `A` with its queries and their answers in the result, oldest first. -/
def traced : OracleComp T F α → OracleComp T F (α × List (T × F))
  | .pure a => .pure (a, [])
  | .query t k => .query t fun u => (k u).traced.bind fun p => .pure (p.1, (t, u) :: p.2)

/-- The result of `traced A` is the result of `A` and its trace. -/
@[simp] theorem run_traced (A : OracleComp T F α) (O : T → F) :
    A.traced.run O = (A.run O, A.trace O) := by
  induction A with
  | pure a => rfl
  | query t k ih =>
    show (((k (O t)).traced.bind fun p => .pure (p.1, (t, O t) :: p.2)).run O) = _
    rw [run_bind, ih]
    rfl

/-- `traced A` asks the queries of `A`. -/
@[simp] theorem trace_traced (A : OracleComp T F α) (O : T → F) :
    A.traced.trace O = A.trace O := by
  induction A with
  | pure a => rfl
  | query t k ih =>
    show (t, O t) :: ((k (O t)).traced.bind fun p => .pure (p.1, (t, O t) :: p.2)).trace O = _
    rw [trace_bind, ih]
    simp [trace]

theorem QueryBound.traced {A : OracleComp T F α} {Q : ℕ} (h : A.QueryBound Q) :
    A.traced.QueryBound Q := by
  induction h with
  | pure a Q => exact .pure _ Q
  | query _ ih =>
    exact .query fun u => (ih u).bind (Ensures.of_forall (fun _ => trivial) _)
      fun p (_ : True) => .pure _ 0

/-- A trace depends on the table through its own answers alone: a table that gives every query of
the trace on `O` the same answer gives the same trace. -/
theorem trace_eq_of_trace {A : OracleComp T F α} {O O' : T → F}
    (h : ∀ e ∈ A.trace O, O' e.1 = e.2) : A.trace O' = A.trace O := by
  induction A with
  | pure a => rfl
  | query t k ih =>
    have ht : O' t = O t := h (t, O t) (List.mem_cons_self ..)
    show (t, O' t) :: (k (O' t)).trace O' = (t, O t) :: (k (O t)).trace O
    rw [ht]
    exact congrArg _ (ih (O t) fun e he => h e (List.mem_cons_of_mem _ he))

variable [DecidableEq T]

/-- The table of a trace gives every query of the trace the trace's answer. -/
theorem tableOf_trace (d : T → F) (A : OracleComp T F α) (O : T → F) :
    ∀ e ∈ A.trace O, tableOf d (A.trace O) e.1 = e.2 := by
  intro e he
  unfold tableOf
  cases hf : (A.trace O).find? (fun e' => e'.1 = e.1) with
  | none =>
    have := List.find?_eq_none.mp hf e he
    simp at this
  | some e' =>
    have hmem := List.mem_of_find?_eq_some hf
    have hkey : e'.1 = e.1 := by simpa using List.find?_some hf
    rw [Option.map_some, Option.getD_some, eq_of_mem_trace hmem, hkey, eq_of_mem_trace he]

/-- `A`, then `f` of the table of its trace, with `d` where the trace has no answer. -/
def readBack (A : OracleComp T F α) (d : T → F) (f : (T → F) → β) : OracleComp T F β :=
  A.traced.bind fun p => .pure (f (tableOf d p.2))

/-- **A value that depends on the table through a computation's answers is that computation's to
return.** If `f` is the same on every table that gives each query of the trace of `A` on `O` the
answer `O` gives, the result of `readBack A d f` on `O` is `f O`. -/
theorem run_readBack (A : OracleComp T F α) (d : T → F) {f : (T → F) → β} {O : T → F}
    (hf : ∀ O' : T → F, (∀ e ∈ A.trace O, O' e.1 = e.2) → f O' = f O) :
    (A.readBack d f).run O = f O := by
  rw [readBack, run_bind, run_traced]
  exact hf _ (tableOf_trace d A O)

/-- `readBack A d f` asks the queries of `A`. -/
@[simp] theorem trace_readBack (A : OracleComp T F α) (d : T → F) (f : (T → F) → β)
    (O : T → F) : (A.readBack d f).trace O = A.trace O := by
  rw [readBack, trace_bind, trace_traced]
  simp [trace]

theorem QueryBound.readBack {A : OracleComp T F α} {Q : ℕ} (h : A.QueryBound Q) (d : T → F)
    (f : (T → F) → β) : (A.readBack d f).QueryBound Q :=
  h.traced.bind (Ensures.of_forall (fun _ => trivial) _) fun _ (_ : True) => .pure _ 0

end OracleComp

end ProtogaLattice.RoK
