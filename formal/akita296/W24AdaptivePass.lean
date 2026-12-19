import W24AdaptiveOracle

set_option autoImplicit false

namespace ProtogaLattice.Akita.Fresh24.Adaptive.Run

variable {Key A B : Type} {Values : Key → Type}

def bind (p : Run Key Values A) (f : A → Run Key Values B) : Run Key Values B :=
  match p with
  | .done x => f x
  | .query a k => .query a fun x => (k x).bind f

theorem run_bind (p : Run Key Values A) (f : A → Run Key Values B) (fs : Table Values) :
    (p.bind f).run fs = (f (p.run fs)).run fs := by
  induction p with
  | done => rfl
  | query a _ ih => exact ih (fs a)

theorem Bound.mono {p : Run Key Values A} {n m : ℕ} (hp : p.Bound n) (le : n ≤ m) :
    p.Bound m := by
  induction hp generalizing m with
  | done => exact .done _ _
  | query a k n _ ih =>
    cases m with
    | zero => omega
    | succ m => exact .query a k m fun x => ih x (Nat.le_of_succ_le_succ le)

theorem Bound.bind {p : Run Key Values A} {f : A → Run Key Values B} {n m : ℕ}
    (hp : p.Bound n) (hf : ∀ x, (f x).Bound m) : (p.bind f).Bound (n + m) := by
  induction hp with
  | done x n => exact (hf x).mono (Nat.le_add_left m n)
  | query a k n _ ih =>
    rw [Nat.succ_add]
    exact .query _ _ _ ih

variable {n : ℕ} {Output : Fin n → Type}
    (addr : (i : Fin n) → ((j : Fin n) → Output j) → Key)
    (decode : ∀ i y, Values (addr i y) → Output i)
    (initial : (j : Fin n) → Output j)

private def pass : (k : ℕ) → k ≤ n → ((j : Fin n) → Output j) →
    Run Key Values ((j : Fin n) → Output j)
  | 0, _, y => .done y
  | k + 1, h, y =>
    let i : Fin n := ⟨n - (k + 1), by omega⟩
    .query (addr i y) fun x => pass k (by omega) (Function.update y i (decode i y x))

def gather : Run Key Values ((j : Fin n) → Output j) :=
  pass addr decode n le_rfl initial

private theorem pass_bound (k : ℕ) (h : k ≤ n) : (pass addr decode k h initial).Bound k := by
  induction k generalizing initial with
  | zero => exact .done _ _
  | succ k ih =>
    rw [pass]
    exact .query _ _ _ fun _ => ih _ _

theorem gather_bound : (gather addr decode initial).Bound n :=
  pass_bound addr decode initial n le_rfl

variable (fs : Table Values)

private theorem pass_queries (k : ℕ) (h : k ≤ n) :
    ((pass addr decode k h initial).queries fs).length = k := by
  induction k generalizing initial with
  | zero => rfl
  | succ k ih =>
    rw [pass]
    exact congrArg Nat.succ (ih _ _)

theorem gather_queries : ((gather addr decode initial).queries fs).length = n :=
  pass_queries addr decode initial fs n le_rfl

private theorem pass_reads (k : ℕ) (h : k ≤ n) :
    let y := (pass addr decode k h initial).run fs
    (∀ i : Fin n, i.val < n - k → y i = initial i) ∧
    ∀ i : Fin n, n - k ≤ i.val → ∃ u, (∀ j : Fin n, j.val < i.val → u j = y j) ∧
      y i = decode i u (fs (addr i u)) ∧ addr i u ∈ (pass addr decode k h initial).queries fs := by
  induction k generalizing initial with
  | zero => exact ⟨fun _ _ => rfl, fun i hi => by omega⟩
  | succ k ih =>
    let t : Fin n := ⟨n - (k + 1), by omega⟩
    let next := Function.update initial t (decode t initial (fs (addr t initial)))
    obtain ⟨keep, read⟩ := ih next (by omega)
    have prior (j : Fin n) (lt : j.val < t.val) :
        (pass addr decode k (by omega) next).run fs j = initial j :=
      (keep j (by dsimp [t] at lt; omega)).trans (Function.update_of_ne (Fin.ne_of_lt lt) _ _)
    refine ⟨prior, fun i hi => ?_⟩
    by_cases eq : i = t
    · subst i
      exact ⟨initial, fun j lt => (prior j lt).symm,
        (keep t (by dsimp [t]; omega)).trans (Function.update_self _ _ _), List.mem_cons_self⟩
    · obtain ⟨u, agree, value, member⟩ := read i (by
        have ne : i.val ≠ t.val := fun e => eq (Fin.ext e)
        dsimp [t] at ne
        omega)
      exact ⟨u, agree, value, List.mem_cons_of_mem _ member⟩

theorem gather_asked :
    let y := (gather addr decode initial).run fs
    ∀ i : Fin n, ∃ u, (∀ j : Fin n, j.val < i.val → u j = y j) ∧
      y i = decode i u (fs (addr i u)) ∧ addr i u ∈ (gather addr decode initial).queries fs :=
  fun i => (pass_reads addr decode initial fs n le_rfl).2 i (by omega)

theorem gather_reads :
    let y := (gather addr decode initial).run fs
    ∀ i : Fin n, ∃ u, (∀ j : Fin n, j.val < i.val → u j = y j) ∧
      y i = decode i u (fs (addr i u)) := by
  intro y i
  obtain ⟨u, agree, value, _⟩ := gather_asked addr decode initial fs i
  exact ⟨u, agree, value⟩

#audit_axioms ProtogaLattice.Akita.Fresh24.Adaptive.Run.run_bind
#audit_axioms ProtogaLattice.Akita.Fresh24.Adaptive.Run.Bound.mono
#audit_axioms ProtogaLattice.Akita.Fresh24.Adaptive.Run.Bound.bind
#audit_axioms ProtogaLattice.Akita.Fresh24.Adaptive.Run.gather_bound
#audit_axioms ProtogaLattice.Akita.Fresh24.Adaptive.Run.gather_queries
#audit_axioms ProtogaLattice.Akita.Fresh24.Adaptive.Run.gather_asked
#audit_axioms ProtogaLattice.Akita.Fresh24.Adaptive.Run.gather_reads

end ProtogaLattice.Akita.Fresh24.Adaptive.Run
