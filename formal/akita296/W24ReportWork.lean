import W24ReportExperiment

set_option autoImplicit false

namespace ProtogaLattice.Akita.Fresh24.W24
open NightstreamFPrime.Spec.Checkpoint
open NightstreamFPrime.Spec.RandomOracle (OracleComp)
attribute [local instance low] Classical.propDecidable

noncomputable section
namespace Steps

variable {α β : Type}

def bind (f : α → Steps β) : Steps α → Steps β
  | .done x => f x
  | .step next => .step (fun u => bind f (next u))

def reserve (next : Unit → Steps α) : ℕ → Steps α
  | 0 => .step next
  | n + 1 => .step (fun _ => reserve next n)

def Within (work : Steps α) (value : α) (price : ℕ) : Prop :=
  work.result = value ∧ work.cost ≤ price

variable {a : α} {b : β} {p q : ℕ} {work : Steps α}

theorem Within.mono (h : work.Within a p) (le : p ≤ q) : work.Within a q :=
  ⟨h.1, h.2.trans le⟩

theorem done_within (x : α) (n : ℕ) : (done x).Within x n := ⟨rfl, Nat.zero_le n⟩

theorem Within.bind {f : α → Steps β} (h : work.Within a p) (j : (f a).Within b q) :
    (work.bind f).Within b (p + q) := by
  have claim : (work.bind f).result = (f work.result).result ∧
      (work.bind f).cost = work.cost + (f work.result).cost := by
    clear h
    induction work with
    | done x => simp [Steps.bind, result, cost]
    | step next ih =>
      simp only [Steps.bind, result, cost, (ih ()).1, (ih ()).2]
      exact ⟨trivial, by omega⟩
  exact ⟨claim.1.trans (h.1.symm ▸ j.1), by rw [claim.2, h.1]; exact Nat.add_le_add h.2 j.2⟩

theorem reserve_within (n : ℕ) {f : Unit → Steps α} (h : (f ()).Within a p) :
    (reserve f n).Within a (n + 1 + p) := by
  induction n with
  | zero =>
    change (f ()).result = a ∧ (f ()).cost + 1 ≤ 0 + 1 + p
    exact ⟨h.1, by have := h.2; omega⟩
  | succ n ih =>
    change (reserve f n).result = a ∧ (reserve f n).cost + 1 ≤ n + 1 + 1 + p
    exact ⟨ih.1, by have := ih.2; omega⟩

def paid (n : ℕ) (f : Unit → α) : Steps α := reserve (fun u => .done (f u)) n

theorem paid_within (n : ℕ) (f : Unit → α) : (paid n f).Within (f ()) (n + 1) :=
  reserve_within n (f := fun u => .done (f u)) (done_within (f ()) 0)

variable {Addr Reply : Type}

def oracle (price : ℕ) (table : Addr → Reply) : OracleComp Addr Reply α → Steps α
  | .done out => .done out
  | .query address next => reserve (fun _ => oracle price table (next (table address))) price

theorem oracle_within (price : ℕ) (table : Addr → Reply) (program : OracleComp Addr Reply α) :
    (oracle price table program).Within (program.run table)
      ((price + 1) * (program.queries table).length) := by
  induction program with
  | done out => exact done_within _ _
  | query address next ih =>
    simp only [oracle, OracleComp.queries, OracleComp.run, List.length_cons,
      Nat.mul_succ, Nat.add_comm _ (price + 1)]
    exact reserve_within price (ih (table address))

def search (attempt : α → Steps (Option β)) : (budget : ℕ) →
    (Fin budget → α) → Steps (Option (α × β))
  | 0, _ => .done none
  | n + 1, tape =>
    (attempt (tape 0)).bind fun
      | some y => .done (some (tape 0, y))
      | none => search attempt n (Fin.tail tape)

theorem search_within {attempt : α → Steps (Option β)} {value : α → Option β} {runs : α → ℕ}
    (h : ∀ x, (attempt x).Within (value x) (p * runs x))
    (budget : ℕ) (tape : Fin budget → α) :
    (search attempt budget tape).Within
      ((firstPass (fun x => (value x).isSome) budget tape).bind fun x =>
        (value x).map (fun y => (x, y)))
      (p * loopCost (fun x => (value x).isSome) runs budget tape) := by
  induction budget with
  | zero => exact done_within _ _
  | succ n ih =>
    rw [search, firstPass, loopCost, Nat.mul_add]
    refine (h _).bind ?_
    cases eq : value (tape 0) with
    | none => simpa only [Option.isSome_none, Bool.false_eq_true, ite_false] using ih (Fin.tail tape)
    | some y =>
      simp only [Option.isSome_some, ite_true, Option.bind_some, eq, Option.map_some]
      exact done_within _ _

def collect [DecidableEq α] (read : α → Steps β) (fallback : β) : List α → Steps (α → β)
  | [] => .done (fun _ => fallback)
  | x :: xs => (read x).bind fun y =>
    (collect read fallback xs).bind fun tail =>
      .step (fun _ => .done (Function.update tail x y))

theorem collect_within [DecidableEq α] {read : α → Steps β} {value : α → β}
    {price : α → ℕ} (h : ∀ x, (read x).Within (value x) (price x))
    (fallback : β) (xs : List α) :
    (collect read fallback xs).Within (fun x => if x ∈ xs then value x else fallback)
      (xs.map (fun x => price x + 1)).sum := by
  induction xs with
  | nil =>
    simp only [collect, List.not_mem_nil, ite_false]
    exact done_within _ _
  | cons x xs ih =>
    rw [collect, List.map_cons, List.sum_cons, Nat.add_assoc, Nat.add_comm 1]
    refine (h x).bind (ih.bind ?_)
    refine ⟨?_, le_rfl⟩
    funext y
    by_cases same : y = x <;> simp [same, result, Function.update]

end Steps
end
end ProtogaLattice.Akita.Fresh24.W24
