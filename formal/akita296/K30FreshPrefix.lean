import K30FreshAccess
import K30FreshSupport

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

attribute [local instance] cubeOrder

structure Basis (K : Type) (m : ℕ) where
  count : ℕ
  wires : Fin count → Wire K m
  coefficients : Wire K m → Vector K count

namespace Basis

variable {K : Type} [Field K] {m : ℕ}

def empty (K : Type) (m : ℕ) : Basis K m :=
  ⟨0, Fin.elim0, fun _ => #v[]⟩

variable (s : Basis K m)

def eval (w : Vector K s.count) (i : Cube m) : K :=
  ∑ j, w[j.val] * feature (s.wires j) i

def residual (z : Wire K m) (i : Cube m) : K :=
  feature z i + s.eval (s.coefficients z) i

def Models (b : Book (Cube m) K) : Prop :=
  ∀ z i, s.residual z i = b.residual (feature z) i

theorem empty_models : (empty K m).Models (Book.empty (Cube m) K) := by
  intro z i
  simp [empty, residual, eval, Book.residual, Book.empty, dot]
  exact Finset.sum_of_isEmpty _

def pivot [DecidableEq K] (z : Wire K m) : Option (Cube m) :=
  let w := s.coefficients z
  firstSupport (Fin.cons z s.wires) (Fin.cons 1 fun j => w[j.val])

theorem pivot_eq [DecidableEq K] (b : Book (Cube m) K) (model : s.Models b) (z : Wire K m) :
    s.pivot z = b.pick (feature z) := by
  have exp (i : Cube m) :
      (∑ j : Fin (s.count + 1),
        (Fin.cons (1 : K) (fun j : Fin s.count => (s.coefficients z)[j.val]) : Fin (s.count + 1) → K) j *
        feature ((Fin.cons z s.wires : Fin (s.count + 1) → Wire K m) j) i) = b.residual (feature z) i := by
    rw [← model z i]
    simp only [Fin.sum_univ_succ, Fin.cons_zero, Fin.cons_succ, one_mul, residual, eval]
  cases hp : s.pivot z with
  | none =>
    dsimp only [pivot] at hp
    rw [eq_comm, Book.pick_none_iff]
    intro i
    exact (exp i).symm.trans ((firstSupport_none_iff ..).mp hp i)
  | some i =>
    dsimp only [pivot] at hp
    have first := firstSupport_spec _ _ hp
    simp only [exp] at first
    cases h : b.pick (feature z) with
    | none => exact (first.1 ((b.pick_none_iff _).mp h i)).elim
    | some j =>
      have second := b.pick_spec (feature z) h
      exact congrArg some ((cubeOrder m).le_antisymm i j (first.2 j second.1) (second.2 i first.1))

def insert (z : Wire K m) (i : Cube m) : Basis K m :=
  let u := s.coefficients z
  let denom := feature z i + s.eval u i
  ⟨s.count + 1, Fin.cons z s.wires, fun t =>
    let w := s.coefficients t
    let a := (feature t i + s.eval w i) / denom
    Vector.ofFn (Fin.cons (-a) (fun j : Fin s.count => w[j.val] - a * u[j.val]))⟩

theorem insert_residual (z : Wire K m) (i : Cube m) (t : Wire K m) (j : Cube m) :
    (s.insert z i).residual t j =
      s.residual t j - s.residual t i / s.residual z i * s.residual z j := by
  let a := s.residual t i / s.residual z i
  have reduce :
      (s.insert z i).residual t j =
        feature t j + (-a * feature z j + (s.eval (s.coefficients t) j -
          a * s.eval (s.coefficients z) j)) := by
    simp only [residual, insert, eval, Vector.getElem_ofFn, a]
    erw [Fin.sum_univ_succ (n := s.count)]
    simp only [Fin.eta, Fin.cons_zero, Fin.cons_succ, Finset.mul_sum,
      ← Finset.sum_sub_distrib, sub_mul, mul_assoc]
  rw [reduce]
  change _ = feature t j + s.eval (s.coefficients t) j - a *
    (feature z j + s.eval (s.coefficients z) j)
  ring

variable [DecidableEq K]

def next (z : Wire K m) : Basis K m :=
  match s.pivot z with
  | none => s
  | some i => s.insert z i

theorem next_models (b : Book (Cube m) K) (model : s.Models b) (z : Wire K m) :
    (s.next z).Models (b.step (feature z)) := by
  unfold next
  rw [s.pivot_eq b model]
  cases hp : b.pick (feature z) with
  | none => simpa only [Book.step, hp] using model
  | some i =>
    intro t j
    exact (s.insert_residual z i t j).trans (by
      rw [model, model, model, model, b.residual_step _ _ hp])

variable {Addr : Type} (decode : Cube m → Option Addr)

def access : Basis K m → List (Addr ⊕ Wire K m) → List Addr
  | _, [] => []
  | b, .inl p :: qs => p :: b.access qs
  | b, .inr z :: qs => ((b.pivot z).bind decode).toList ++ (b.next z).access qs

theorem access_eq (b : Book (Cube m) K) (model : s.Models b)
    (qs : List (Addr ⊕ Wire K m)) : s.access decode qs = b.access feature decode qs := by
  induction qs generalizing s b with
  | nil => rfl
  | cons q qs ih =>
    cases q with
    | inl p => exact congrArg (List.cons p) (ih s b model)
    | inr z =>
      rw [access, Book.access, s.pivot_eq b model, ih _ _ (s.next_models b model z)]

theorem trace_eq (qs : List (Addr ⊕ Wire K m)) :
    (empty K m).access decode qs = (Book.empty _ _).access feature decode qs :=
  access_eq _ decode _ empty_models qs

end Basis

end Arithmetic

end
end ProtogaLattice.Akita.K30.Fresh

#audit_axioms ProtogaLattice.Akita.K30.Fresh.Arithmetic.Basis
#audit_axioms ProtogaLattice.Akita.K30.Fresh.Arithmetic.Basis.empty
#audit_axioms ProtogaLattice.Akita.K30.Fresh.Arithmetic.Basis.eval
#audit_axioms ProtogaLattice.Akita.K30.Fresh.Arithmetic.Basis.residual
#audit_axioms ProtogaLattice.Akita.K30.Fresh.Arithmetic.Basis.Models
#audit_axioms ProtogaLattice.Akita.K30.Fresh.Arithmetic.Basis.empty_models
#audit_axioms ProtogaLattice.Akita.K30.Fresh.Arithmetic.Basis.pivot
#audit_axioms ProtogaLattice.Akita.K30.Fresh.Arithmetic.Basis.pivot_eq
#audit_axioms ProtogaLattice.Akita.K30.Fresh.Arithmetic.Basis.insert
#audit_axioms ProtogaLattice.Akita.K30.Fresh.Arithmetic.Basis.insert_residual
#audit_axioms ProtogaLattice.Akita.K30.Fresh.Arithmetic.Basis.next
#audit_axioms ProtogaLattice.Akita.K30.Fresh.Arithmetic.Basis.next_models
#audit_axioms ProtogaLattice.Akita.K30.Fresh.Arithmetic.Basis.access
#audit_axioms ProtogaLattice.Akita.K30.Fresh.Arithmetic.Basis.access_eq
#audit_axioms ProtogaLattice.Akita.K30.Fresh.Arithmetic.Basis.trace_eq
