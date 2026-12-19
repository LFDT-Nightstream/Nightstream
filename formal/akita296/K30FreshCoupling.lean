import K30FreshMask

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

abbrev Ticket := Fin (2 ^ 20)

inductive Tree (Addr Z K Out : Type) where
  | done (out : Out)
  | ticket (p : Addr) (next : Ticket → Tree Addr Z K Out)
  | extra (z : Z) (next : K → Tree Addr Z K Out)

variable {I K Addr Z Out : Type}

namespace Tree

inductive Bounded : Tree Addr Z K Out → ℕ → Prop where
  | done (out : Out) (q : ℕ) : Bounded (.done out) q
  | ticket (p : Addr) (next : Ticket → Tree Addr Z K Out) (q : ℕ)
      (rest : ∀ y, Bounded (next y) q) : Bounded (.ticket p next) (q + 1)
  | extra (z : Z) (next : K → Tree Addr Z K Out) (q : ℕ)
      (rest : ∀ y, Bounded (next y) q) : Bounded (.extra z next) (q + 1)

def run (h : Addr → Ticket) (view : Z → K) : Tree Addr Z K Out → Out
  | .done out => out
  | .ticket p next => (next (h p)).run h view
  | .extra z next => (next (view z)).run h view

def queries (h : Addr → Ticket) (view : Z → K) : Tree Addr Z K Out → List (Addr ⊕ Z)
  | .done _ => []
  | .ticket p next => .inl p :: (next (h p)).queries h view
  | .extra z next => .inr z :: (next (view z)).queries h view

theorem length_le {p : Tree Addr Z K Out} {q : ℕ} (bound : p.Bounded q)
    (h : Addr → Ticket) (view : Z → K) : (p.queries h view).length ≤ q := by
  induction bound with
  | done => exact Nat.zero_le _
  | ticket _ _ _ _ ih => exact Nat.succ_le_succ (ih _)
  | extra _ _ _ _ ih => exact Nat.succ_le_succ (ih _)

end Tree

variable [Field K]

def bit (K : Type) [Field K] (y : Ticket) : K := if y = 0 then 1 else 0

def diagonal (K : Type) [Field K] (decode : I → Option Addr) (h : Addr → Ticket) : I → K :=
  fun i => ((decode i).map (fun p => bit K (h p))).getD 0

def shift (d : I → K) (c : Mask I K) : Mask I K := fun i j => d i * c i j

def visible (s : Finset I) (d : I → K) : I → K :=
  fun i => if i ∈ s then d i else 0

variable [Fintype I]

def reply (seed c : Mask I K) (known v : I → K) : K :=
  value (seed - shift known c) known v

theorem coupled (M : Mask I K) (d v : I → K) (c final : Mask I K) (s : Finset I)
    (fixed : ∀ i ∈ s, final i = c i) (diag : ∀ i, final i i = 0)
    (rep : ∀ i ∉ s, v i = dot (final i) v) :
    reply (M + shift d final) c (visible s d) v = value M d v := by
  unfold reply value
  apply Finset.sum_congr rfl
  intro i _
  have change (j : I) :
      row (M + shift d final - shift (visible s d) c) i j =
        row M i j + (d i - visible s d i) * final i j := by
    by_cases known : i ∈ s
    · simp [row, shift, visible, known, fixed i known]
    · by_cases eq : i = j
      · subst j
        simp [row, diag]
      · simp [row, shift, visible, known, eq]
  have weight : dot (row (M + shift d final - shift (visible s d) c) i) v =
      dot (row M i) v + (d i - visible s d i) * dot (final i) v := by
    simp only [dot, change, add_mul, mul_assoc, Finset.sum_add_distrib, Finset.mul_sum]
  rw [weight]
  by_cases hi : i ∈ s
  · simp [visible, hi]
  · rw [← rep i hi]
    ring

end Arithmetic

end
end ProtogaLattice.Akita.K30.Fresh

#audit_axioms ProtogaLattice.Akita.K30.Fresh.Arithmetic.Tree
#audit_axioms ProtogaLattice.Akita.K30.Fresh.Arithmetic.Tree.Bounded
#audit_axioms ProtogaLattice.Akita.K30.Fresh.Arithmetic.Tree.run
#audit_axioms ProtogaLattice.Akita.K30.Fresh.Arithmetic.Tree.queries
#audit_axioms ProtogaLattice.Akita.K30.Fresh.Arithmetic.Tree.length_le
#audit_axioms ProtogaLattice.Akita.K30.Fresh.Arithmetic.bit
#audit_axioms ProtogaLattice.Akita.K30.Fresh.Arithmetic.diagonal
#audit_axioms ProtogaLattice.Akita.K30.Fresh.Arithmetic.shift
#audit_axioms ProtogaLattice.Akita.K30.Fresh.Arithmetic.visible
#audit_axioms ProtogaLattice.Akita.K30.Fresh.Arithmetic.reply
#audit_axioms ProtogaLattice.Akita.K30.Fresh.Arithmetic.coupled
