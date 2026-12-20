import W24Auxiliary

set_option autoImplicit false

namespace ProtogaLattice.Akita.Fresh24.Auxiliary

open Adaptive (Table Run)

variable {K O : Type} {V : K → Type} [DecidableEq K]

abbrev Cache (V : K → Type) := List (Sigma V)

def lookup (k : K) : Cache V → Option (V k)
  | [] => none
  | ⟨j, x⟩ :: rest => if h : j = k then some (h ▸ x) else lookup k rest

def memo : Run K V O → Cache V → Run K V O
  | .done out, _ => .done out
  | .query k next, c =>
    match lookup k c with
    | some x => memo (next x) c
    | none => .query k fun x => memo (next x) (⟨k, x⟩ :: c)

variable (seed : Table V)

def Valid (c : Cache V) := ∀ k x, lookup k c = some x → x = seed k

private theorem save {c : Cache V} (valid : Valid seed c) (k : K) :
    Valid seed (⟨k, seed k⟩ :: c) := by
  intro j x hx
  by_cases eq : k = j
  · subst j
    simpa [lookup] using (congrArg id hx.symm)
  · exact valid _ _ (by simpa [lookup, eq] using hx)

theorem memo_exact (p : Run K V O) (c : Cache V) (valid : Valid seed c) :
    (memo p c).run seed = p.run seed ∧
    ((memo p c).queries seed).Nodup ∧
    ((memo p c).queries seed).length ≤ (p.queries seed).length ∧
    ∀ j, j ∈ (memo p c).queries seed ↔ j ∈ p.queries seed ∧ lookup j c = none := by
  induction p generalizing c with
  | done => simp [memo, Adaptive.Run.run, Adaptive.Run.queries]
  | query k next ih =>
    rw [memo, Adaptive.Run.run, Adaptive.Run.queries]
    cases h : lookup k c with
    | some x =>
      have eq := valid _ _ h
      subst x
      obtain ⟨out, unique, cost, hit⟩ := ih (seed k) c valid
      refine ⟨out, unique, cost.trans (Nat.le_succ _), fun j => ?_⟩
      rw [hit]
      by_cases he : j = k
      · subst j
        simp [h]
      · simp [he]
    | none =>
      obtain ⟨out, unique, cost, hit⟩ := ih (seed k) _ (save seed valid k)
      simp only [Adaptive.Run.run, Adaptive.Run.queries, List.nodup_cons, List.length_cons]
      refine ⟨out, ⟨?_, unique⟩, Nat.succ_le_succ cost, fun j => ?_⟩
      · rw [hit]
        simp [lookup]
      · rw [List.mem_cons, hit]
        by_cases he : j = k
        · subst j
          simp [h]
        · simp [lookup, he, Ne.symm he]

omit [DecidableEq K] in
theorem replay_agrees (p : Run K V O) (other : Table V)
    (same : ∀ k ∈ p.queries seed, other k = seed k) :
    p.run other = p.run seed ∧ p.queries other = p.queries seed := by
  induction p with
  | done => exact ⟨rfl, rfl⟩
  | query k next ih =>
    rw [Adaptive.Run.queries] at same
    have step := ih (seed k) fun j hj => same j (List.mem_cons_of_mem _ hj)
    simp only [Adaptive.Run.run, Adaptive.Run.queries, same k List.mem_cons_self, step.1, step.2,
      and_self]

theorem memo_agrees (p : Run K V O) (other : Table V)
    (same : ∀ k ∈ (memo p []).queries seed, other k = seed k) :
    p.run other = p.run seed ∧ p.queries other = p.queries seed := by
  have hit := (memo_exact seed p [] (by simp [Valid, lookup])).2.2.2
  exact replay_agrees seed p other fun k hk => same k ((hit k).mpr ⟨hk, rfl⟩)

end ProtogaLattice.Akita.Fresh24.Auxiliary

#audit_axioms ProtogaLattice.Akita.Fresh24.Auxiliary.memo_exact
#audit_axioms ProtogaLattice.Akita.Fresh24.Auxiliary.replay_agrees
#audit_axioms ProtogaLattice.Akita.Fresh24.Auxiliary.memo_agrees
