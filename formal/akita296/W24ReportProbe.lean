import W24ReportCells

set_option autoImplicit false

namespace ProtogaLattice.Akita.Fresh24.W24.Lazy
open NightstreamFPrime.Spec.RandomOracle (OracleComp)
open NightstreamFPrime.Spec.Checkpoint
attribute [local instance low] Classical.propDecidable

namespace Probe
variable {K V A C α β γ : Type} {σ : K → V} {n m : ℕ}

def bind (q : OracleComp K V α) (next : α → OracleComp K V β) : OracleComp K V β :=
  match q with
  | .done x => next x
  | .query k f => .query k (fun v => bind (f v) next)

def Reads (σ : K → V) (q : OracleComp K V α) (x : α) (n : ℕ) :=
  q.run σ = x ∧ (q.queries σ).length ≤ n

theorem done (x : α) (n : ℕ) : Reads σ (.done x) x n := ⟨rfl, Nat.zero_le _⟩

theorem Reads.mono {q : OracleComp K V α} {x : α} (h : Reads σ q x n) (le : n ≤ m) :
    Reads σ q x m := ⟨h.1, h.2.trans le⟩

theorem ask {f : V → OracleComp K V α} {k : K} {x : α} (h : Reads σ (f (σ k)) x n) :
    Reads σ (.query k f) x (n + 1) :=
  ⟨h.1, Nat.succ_le_succ h.2⟩

theorem Reads.bind {q : OracleComp K V α} {x : α} {next : α → OracleComp K V β} {y : β}
    (h : Reads σ q x n) (j : Reads σ (next x) y m) :
    Reads σ (Probe.bind q next) y (n + m) := by
  induction q generalizing n with
  | done a =>
    have eq : a = x := h.1
    subst a
    exact j.mono (Nat.le_add_left _ _)
  | query k f ih =>
    cases n with
    | zero => exact False.elim (Nat.not_succ_le_zero _ h.2)
    | succ n =>
      rw [Nat.succ_add]
      exact ask (ih (σ k) ⟨h.1, Nat.le_of_succ_le_succ h.2⟩)

def gather [DecidableEq C] (read : C → OracleComp K V α) (default : α) :
    List C → OracleComp K V (C → α)
  | [] => .done (fun _ => default)
  | c :: cs => bind (read c) fun x => bind (gather read default cs)
      fun xs => .done (Function.update xs c x)

theorem gather_reads [DecidableEq C] {read : C → OracleComp K V α}
    {value : C → α} {cost : C → ℕ} (h : ∀ c, Reads σ (read c) (value c) (cost c))
    (default : α) (cs : List C) :
    Reads σ (gather read default cs) (fun c => if c ∈ cs then value c else default)
      (cs.map cost).sum := by
  induction cs with
  | nil => simp only [gather, List.not_mem_nil, ite_false]; exact done _ _
  | cons c cs ih =>
    rw [gather, List.map_cons, List.sum_cons]
    refine (h c).bind ?_
    refine Reads.mono (ih.bind (m := 0) ?_) (Nat.le_refl _)
    refine ⟨?_, Nat.zero_le _⟩
    funext i
    by_cases eq : i = c <;> simp [OracleComp.run, Function.update, eq]

def search (trial : α → OracleComp K V (Option β)) :
    (budget : ℕ) → (Fin budget → α) → OracleComp K V (Option β)
  | 0, _ => .done none
  | b + 1, tape => bind (trial (tape 0)) fun
    | some y => .done (some y)
    | none => search trial b (Fin.tail tape)

theorem search_reads {trial : α → OracleComp K V (Option β)} {value : γ → Option β}
    {decode : α → γ} {cost : γ → ℕ}
    (h : ∀ a, Reads σ (trial a) (value (decode a)) (n * cost (decode a)))
    (budget : ℕ) (tape : Fin budget → α) :
    Reads σ (search trial budget tape)
      ((firstPass (fun x => (value x).isSome) budget (decode ∘ tape)).bind value)
      (n * loopCost (fun x => (value x).isSome) cost budget (decode ∘ tape)) := by
  induction budget with
  | zero => exact done _ _
  | succ b ih =>
    rw [search, firstPass, loopCost, Nat.mul_add]
    refine (h _).bind ?_
    simp only [Function.comp_apply]
    by_cases hv : value (decode (tape 0)) = none
    · simp only [hv, Option.isSome_none, Bool.false_eq_true, ite_false]
      exact ih (Fin.tail tape)
    · obtain ⟨y, hy⟩ := Option.ne_none_iff_exists'.mp hv
      simp only [hy, Option.isSome_some, ite_true, Option.bind_some]
      exact done _ _

variable [DecidableEq C] [Fintype C] [Nonempty V]

noncomputable def row (names : C → K) :=
  gather (fun c => OracleComp.query (names c) OracleComp.done) (Classical.arbitrary V)
    Finset.univ.toList

theorem row_reads (names : C → K) : Reads σ (row names) (σ ∘ names) (Fintype.card C) := by
  have h := gather_reads (σ := σ) (read := fun c => OracleComp.query (names c) OracleComp.done)
    (cost := fun _ => 1) (value := σ ∘ names) (fun _ => ⟨rfl, le_rfl⟩)
    (Classical.arbitrary V) Finset.univ.toList
  simpa [row, Function.comp_def] using h

noncomputable def walk (names : A → C → K) :
    OracleComp A (C → V) α → OracleComp K V α
  | .done x => .done x
  | .query a f => bind (row (names a)) (fun reply => walk names (f reply))

theorem walk_reads (names : A → C → K) (q : OracleComp A (C → V) α) :
    Reads σ (walk names q) (q.run (fill σ names))
      (Fintype.card C * (q.queries (fill σ names)).length) := by
  induction q with
  | done x => exact done _ _
  | query a f ih =>
    rw [walk, OracleComp.queries, List.length_cons, Nat.mul_succ, Nat.add_comm]
    exact (row_reads _).bind (ih (fill σ names a))

end Probe
end ProtogaLattice.Akita.Fresh24.W24.Lazy
