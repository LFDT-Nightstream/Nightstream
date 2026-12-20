import K30FreshCoupling

set_option autoImplicit false
set_option maxRecDepth 8192
set_option maxHeartbeats 1000000
set_option synthInstance.maxSize 512

namespace ProtogaLattice.Akita.K30.Fresh

open Exec Exec.IVC Exec.IVC.AdaptiveFoldGame Math Relations Protocols Protocols.IVC
open scoped Matrix
attribute [local instance] Circuit.fact_nonSquare_v1

noncomputable section

namespace Arithmetic

open Classical
open scoped BigOperators

namespace Tree

variable {Addr Z K X Y : Type}

def observe (finish : List (Addr ⊕ Z) → X → Tree Addr Z K Y) :
    Tree Addr Z K X → List (Addr ⊕ Z) → Tree Addr Z K Y
  | .done out, rev => finish rev.reverse out
  | .ticket p next, rev => .ticket p fun y => observe finish (next y) (.inl p :: rev)
  | .extra z next, rev => .extra z fun y => observe finish (next y) (.inr z :: rev)

variable (finish : List (Addr ⊕ Z) → X → Tree Addr Z K Y) (t : Tree Addr Z K X)
  (h : Addr → Ticket) (view : Z → K)

theorem observe_bound {q n : ℕ} (bounded : t.Bounded q)
    (more : ∀ log x, (finish log x).Bounded n) (rev : List (Addr ⊕ Z)) :
    (observe finish t rev).Bounded (q + n) := by
  induction bounded generalizing rev with
  | done x q =>
    rw [Nat.add_comm, observe]
    suffices ∀ {b} {s : Tree Addr Z K Y}, s.Bounded b → s.Bounded (b + q) from this (more ..)
    intro b s hs
    induction hs with
    | done => exact .done _ _
    | ticket _ _ _ _ ih => rw [Nat.succ_add]; exact .ticket _ _ _ ih
    | extra _ _ _ _ ih => rw [Nat.succ_add]; exact .extra _ _ _ ih
  | ticket _ _ _ _ ih => rw [Nat.succ_add, observe]; exact .ticket _ _ _ fun y => ih y _
  | extra _ _ _ _ ih => rw [Nat.succ_add, observe]; exact .extra _ _ _ fun y => ih y _

theorem observe_run (rev : List (Addr ⊕ Z)) :
    (observe finish t rev).run h view =
      (finish (rev.reverse ++ t.queries h view) (t.run h view)).run h view := by
  induction t generalizing rev with
  | done => simp [observe, queries, run]
  | ticket p _ ih =>
    simpa only [observe, run, queries, List.reverse_cons, List.append_assoc,
      List.singleton_append] using ih (h p) (.inl p :: rev)
  | extra z _ ih =>
    simpa only [observe, run, queries, List.reverse_cons, List.append_assoc,
      List.singleton_append] using ih (view z) (.inr z :: rev)

theorem observe_log (rev : List (Addr ⊕ Z)) :
    (observe finish t rev).queries h view =
      t.queries h view ++ (finish (rev.reverse ++ t.queries h view)
        (t.run h view)).queries h view := by
  induction t generalizing rev with
  | done => simp [observe, queries, run]
  | ticket p _ ih =>
    simpa only [observe, run, queries, List.reverse_cons, List.append_assoc,
      List.singleton_append, List.cons_append, List.nil_append] using
      congrArg (List.cons (Sum.inl p : Addr ⊕ Z)) (ih (h p) (.inl p :: rev))
  | extra z _ ih =>
    simpa only [observe, run, queries, List.reverse_cons, List.append_assoc,
      List.singleton_append, List.cons_append, List.nil_append] using
      congrArg (List.cons (Sum.inr z : Addr ⊕ Z)) (ih (view z) (.inr z :: rev))

variable {n : ℕ}

def sample : {m : ℕ} → (Fin m → Z) → ((Fin m → K) → X) → Tree Addr Z K X
  | 0, _, f => .done (f Fin.elim0)
  | _ + 1, z, f => .extra (z 0) fun y => sample (fun i => z i.succ) (fun g => f (Fin.cons y g))

theorem sample_bound (z : Fin n → Z) (f : (Fin n → K) → X) :
    (sample (Addr := Addr) z f).Bounded n := by
  induction n with
  | zero => exact .done _ _
  | succ n ih => exact .extra _ _ _ fun _ => ih _ _

theorem sample_run (z : Fin n → Z) (f : (Fin n → K) → X) :
    (sample z f).run h view = f (fun i => view (z i)) := by
  induction n with
  | zero => exact congrArg f (Subsingleton.elim _ _)
  | succ n ih =>
    rw [sample, run, ih]
    exact congrArg f (Fin.cons_self_tail (fun i => view (z i)))

end Tree

end Arithmetic

end
end ProtogaLattice.Akita.K30.Fresh

#audit_axioms ProtogaLattice.Akita.K30.Fresh.Arithmetic.Tree.observe
#audit_axioms ProtogaLattice.Akita.K30.Fresh.Arithmetic.Tree.observe_bound
#audit_axioms ProtogaLattice.Akita.K30.Fresh.Arithmetic.Tree.observe_run
#audit_axioms ProtogaLattice.Akita.K30.Fresh.Arithmetic.Tree.observe_log
#audit_axioms ProtogaLattice.Akita.K30.Fresh.Arithmetic.Tree.sample
#audit_axioms ProtogaLattice.Akita.K30.Fresh.Arithmetic.Tree.sample_bound
#audit_axioms ProtogaLattice.Akita.K30.Fresh.Arithmetic.Tree.sample_run
