import W24ReplayFoldPresentation

/-! Exact counts for successful games. Based on SuperNeo #296, 68b0b0d,
`Replay.JoinCount.DrawsLe` (Apache-2.0). -/

set_option autoImplicit false
set_option maxRecDepth 8192
set_option maxHeartbeats 800000

namespace ProtogaLattice.Akita.Fresh24.W24Link

open NightstreamFPrime.Spec.Compression (Game)
open NightstreamFPrime.Spec.Compression.Game (Move)
open NightstreamFPrime.Spec.Compression.Akita
open NightstreamFPrime.Spec.Compression.Akita.Extract

noncomputable section

namespace DrawCount

variable {α β : Type} {n m : ℕ}

def Exact (valid : α → Prop) : Game α → ℕ → Prop
  | .pure a, n => valid a → n = 0
  | @Game.recv _ _ _ next, n => ∀ x, Exact valid (next x) n
  | @Game.draw _ _ _ _ _ next, n => 0 < n ∧ ∀ x, Exact valid (next x) (n - 1)

abbrev Success (g : Game (Option α)) := Exact (· ≠ none) g

theorem Exact.count {g : Game α} {valid : α → Prop} {path : List Move} {x : α}
    (h : Exact valid g n) (run : g.Runs path x) (ok : valid x) :
    Factored.count path = n := by
  induction g generalizing path n with
  | pure a =>
    cases path with
    | nil =>
      change a = x at run
      subst a
      exact (h ok).symm
    | cons head tail => cases head <;> exact run.elim
  | recv M next ih =>
    cases path with
    | nil => exact run.elim
    | cons head tail =>
      cases head with
      | draw => exact run.elim
      | recv =>
        obtain ⟨_, rest⟩ := run
        change Factored.count tail = n
        exact ih _ (h _) rest
  | draw C bad next ih =>
    cases path with
    | nil => exact run.elim
    | cons head tail =>
      cases head with
      | recv => exact run.elim
      | draw =>
        obtain ⟨_, rest⟩ := run
        exact (congrArg Nat.succ (ih _ (h.2 _) rest)).trans (Nat.sub_add_cancel h.1)

theorem Exact.bind {g : Game α} {f : α → Game β} {valid : α → Prop} {keep : β → Prop}
    (first : Exact valid g n)
    (second : ∀ x k, (valid x → k = m) → Exact keep (f x) k) :
    Exact keep (g.bind f) (n + m) := by
  induction g generalizing n with
  | pure x => exact second x (n + m) fun live => by rw [first live, zero_add]
  | recv M next ih => exact fun x => ih x (first x)
  | draw C bad next ih =>
    refine ⟨Nat.lt_of_lt_of_le first.1 (Nat.le_add_right n m), fun x => ?_⟩
    rw [show n + m - 1 = n - 1 + m by have := first.1; omega]
    exact ih x (first.2 x)

theorem allBind {g : Game α} {f : α → Game (Option β)}
    (first : Exact (fun _ => True) g n) (second : ∀ x, Success (f x) m) :
    Success (g.bind f) (n + m) :=
  first.bind fun x _ live => (live trivial).symm ▸ second x

theorem successBind {g : Game (Option α)} {f : Option α → Game (Option β)}
    (first : Success g n) (failed : f none = .pure none)
    (second : ∀ x, Success (f (some x)) m) :
    Success (g.bind f) (n + m) := by
  refine first.bind ?_
  rintro (_ | a) k live
  · rw [failed]
    exact fun h => (h rfl).elim
  · rw [live (by simp)]
    exact second a

theorem reject : Success (.pure (none : Option α)) n := fun h => (h rfl).elim

theorem pure (x : Option α) : Success (.pure x) 0 := fun _ => rfl

theorem branch {p : Prop} [Decidable p] {yes no : Game (Option α)}
    (good : Success yes n) (bad : Success no n) :
    Success (if p then yes else no) n := by split <;> assumption

variable {K : Type} [Field K] [Fintype K] [DecidableEq K]

theorem plain (d : ℕ) (round : List K → Polynomial K) :
    ∀ (n : ℕ) (point : List K) (v : K), Success (Game.sumcheck d round n point v) n
  | 0, _, _ => pure _
  | n + 1, _, _ => fun _ => branch ⟨Nat.succ_pos _, fun _ => plain d round n _ _⟩ reject

theorem extra (d : ℕ) (round : List K → Polynomial K) (bad : List K → Finset K) :
    ∀ (n : ℕ) (point : List K) (v : K), Success (sumcheckWith d round bad n point v) n
  | 0, _, _ => pure _
  | n + 1, _, _ => fun _ => branch ⟨Nat.succ_pos _, fun _ => extra d round bad n _ _⟩ reject

theorem equality (d : ℕ) (round : List K → Polynomial K) (bad : List K → Finset K) (τ : List K) :
    ∀ (n : ℕ) (point : List K) (v : K),
      Exact (fun _ => True) (eqSumcheck d round bad τ n point v) n
  | 0, _, _ => fun _ => rfl
  | n + 1, _, _ => fun _ => ⟨Nat.succ_pos _, fun _ => equality d round bad τ n _ _⟩

end DrawCount

#audit_axioms ProtogaLattice.Akita.Fresh24.W24Link.DrawCount.Exact.count
#audit_axioms ProtogaLattice.Akita.Fresh24.W24Link.DrawCount.Exact.bind
#audit_axioms ProtogaLattice.Akita.Fresh24.W24Link.DrawCount.allBind
#audit_axioms ProtogaLattice.Akita.Fresh24.W24Link.DrawCount.successBind
#audit_axioms ProtogaLattice.Akita.Fresh24.W24Link.DrawCount.reject
#audit_axioms ProtogaLattice.Akita.Fresh24.W24Link.DrawCount.pure
#audit_axioms ProtogaLattice.Akita.Fresh24.W24Link.DrawCount.branch
#audit_axioms ProtogaLattice.Akita.Fresh24.W24Link.DrawCount.plain
#audit_axioms ProtogaLattice.Akita.Fresh24.W24Link.DrawCount.extra
#audit_axioms ProtogaLattice.Akita.Fresh24.W24Link.DrawCount.equality

end
end ProtogaLattice.Akita.Fresh24.W24Link
