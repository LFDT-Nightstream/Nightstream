import tests.Meta.AxiomAudit

namespace ProtogaLattice.Akita.Fresh24.NativeControl

inductive Call | bind | outer | root | suffix | finish deriving Repr, DecidableEq, Inhabited
inductive Source | unset | error | residual | finish deriving Repr, DecidableEq, Inhabited
structure State where
  calls : List Call
  source : Source
  deriving Repr, DecidableEq, Inhabited
structure Node where
  call : Option Call
  writes : Option Source
  returns : Bool
  next : List Nat
  deriving Inhabited

def State.step (s : State) (n : Node) : State :=
  ⟨n.call.elim s.calls (· :: s.calls), n.writes.getD s.source⟩

def Permitted (s : State) : Prop :=
  s.source = .error ∨ s.source = .residual ∨ (s.source = .finish ∧
    (s.calls = [.finish, .suffix, .root, .bind] ∨
     s.calls = [.finish, .suffix, .root, .outer, .bind]))

instance (s : State) : Decidable (Permitted s) := by unfold Permitted; infer_instance

abbrev Graph := Array Node
abbrev Invariant := Array (List State)

inductive Reaches (g : Graph) (entry : Nat) : Nat → State → Prop where
  | start : Reaches g entry entry ⟨[], .unset⟩
  | next {i j s} : Reaches g entry i s → j ∈ (g[i]?.getD default).next →
      Reaches g entry j (s.step (g[i]?.getD default))

def row (inv : Invariant) (i : Nat) := inv[i]?.getD []

def check (g : Graph) (inv : Invariant) : Bool :=
  (List.range g.size).all fun i =>
    let n := g[i]?.getD default
    (row inv i).all fun s =>
      (!n.returns || decide (Permitted s)) &&
      n.next.all fun j => decide (j < g.size ∧ s.step n ∈ row inv j)

theorem sound {g : Graph} {inv : Invariant} {entry i : Nat} {s : State}
    (h : check g inv = true) (start : entry < g.size ∧ (⟨[], .unset⟩ : State) ∈ row inv entry)
    (path : Reaches g entry i s) (returns : (g[i]?.getD default).returns = true) : Permitted s := by
  simp only [check, List.all_eq_true, List.mem_range, Bool.and_eq_true, decide_eq_true_eq] at h
  have invariant {p : Nat} {a : State} (run : Reaches g entry p a) : p < g.size ∧ a ∈ row inv p := by
    induction run with
    | start => exact start
    | next prev edge ih => exact (h _ ih.1 _ ih.2).2 _ edge
  obtain ⟨lt, member⟩ := invariant path
  simpa [returns] using (h i lt s member).1

end ProtogaLattice.Akita.Fresh24.NativeControl
