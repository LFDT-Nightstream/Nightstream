import K30FreshQuadrature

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

namespace Sampling

variable {K : Type} [Field K] {m n : ℕ}

structure Frame (K : Type) (m : ℕ) where
  basis : Basis K m
  active : Finset (Cube m)
  count : ℕ
  wires : Fin count → Wire K m
  weights : Wire K m → Vector K count
  replies : Fin count → K

namespace Frame

def empty (K : Type) (m : ℕ) : Frame K m :=
  ⟨Basis.empty K m, ∅, 0, Fin.elim0, fun _ => #v[], Fin.elim0⟩

variable (s : Frame K m)

def points (z : Wire K m) : Fin (s.count + 1) → Wire K m := Fin.cons z s.wires

def coeff (w : Vector K s.count) : Fin (s.count + 1) → K := Fin.cons 1 fun t => w[t.val]

def residual (z : Wire K m) := moment (s.points z) (s.coeff (s.weights z))

def Agrees (M : Mask (Cube m) K) (d : Cube m → K) : Prop :=
  ∀ t, evaluate M d (s.wires t) = s.replies t

structure Good : Prop where
  span : ∃ b : Book (Cube m) K, s.basis.Models b ∧ s.active = b.used ∧
    ∀ t, b.represents b.used (feature (s.wires t))
  zero : ∀ t i j, i ≠ j → s.residual (s.wires t) i j = 0
  direction : ∀ i j, i ≠ j → ∃ N : Mask (Cube m) K,
    ∀ z, evaluate N 0 z = s.residual z i j

theorem empty_good : (empty K m).Good := by
  refine ⟨⟨Book.empty _ _, Basis.empty_models, rfl, fun t => Fin.elim0 t⟩,
    fun t => Fin.elim0 t, ?_⟩
  intro i j ne
  refine ⟨impulseMask K i j, fun z => ?_⟩
  rw [impulse_eval z ne]
  unfold residual moment
  rw [Fin.sum_univ_succ]
  simp only [points, coeff, Fin.cons_zero, Fin.cons_succ, one_mul]
  symm
  exact (congrArg (_ + ·) (Finset.sum_eq_zero fun t _ => Fin.elim0 t)).trans (add_zero _)

variable [DecidableEq K]

def extend (z : Wire K m) : Frame K m :=
  { s with basis := s.basis.next z, active := (s.basis.pivot z).toFinset ∪ s.active }

def pivot (z : Wire K m) : Option (Cube m × Cube m) :=
  choose (s.points z) (s.coeff (s.weights z)) (s.extend z).active

theorem covers (ok : s.Good) (z : Wire K m) :
    ∃ b : Book (Cube m) K, (s.extend z).basis.Models b ∧ (s.extend z).active = b.used ∧
      ∀ t, b.represents b.used (feature (s.points z t)) := by
  obtain ⟨b, model, active, past⟩ := ok.span
  refine ⟨b.step (feature z), s.basis.next_models b model z, ?_, ?_⟩
  · ext i
    simp [extend, b.step_used, s.basis.pivot_eq b model, active]
  · intro t
    refine Fin.cases ?_ (fun k => ?_) t
    · simpa only [points, Fin.cons_zero] using b.cover (feature z)
    · simp only [points, Fin.cons_succ]
      intro i hi
      exact b.preserve (feature z) (Finset.Subset.refl _) (past k) i
        (fun inside => hi (b.subset_step _ inside))

theorem extend_good (ok : s.Good) (z : Wire K m) : (s.extend z).Good := by
  obtain ⟨b, model, active, covered⟩ := s.covers ok z
  refine ⟨⟨b, model, active, ?_⟩, ok.zero, ok.direction⟩
  change ∀ t : Fin s.count, b.represents b.used (feature (s.wires t))
  intro t
  simpa only [points, Fin.cons_succ] using covered t.succ

def determined (d : Cube m → K) (z : Wire K m) : K :=
  (∑ i ∈ (s.extend z).active, d i * s.residual z i i) -
    ∑ t, (s.weights z)[t.val] * s.replies t

theorem determined_eq (ok : s.Good) (z : Wire K m) (noneLeft : s.pivot z = none)
    {M : Mask (Cube m) K} {d : Cube m → K} (agrees : s.Agrees M d) :
    s.determined d z = evaluate M d z := by
  obtain ⟨b, _, active, covered⟩ := s.covers ok z
  rw [pivot, active] at noneLeft
  unfold Agrees at agrees
  unfold determined residual
  rw [active, ← sum_diagonal M d _ _ b covered noneLeft, Fin.sum_univ_succ]
  simp only [points, coeff, Fin.cons_zero, Fin.cons_succ, one_mul, agrees, add_sub_cancel_right]

end Frame

end Sampling

end Arithmetic

end
end ProtogaLattice.Akita.K30.Fresh

#audit_axioms ProtogaLattice.Akita.K30.Fresh.Arithmetic.Sampling.Frame
#audit_axioms ProtogaLattice.Akita.K30.Fresh.Arithmetic.Sampling.Frame.empty
#audit_axioms ProtogaLattice.Akita.K30.Fresh.Arithmetic.Sampling.Frame.points
#audit_axioms ProtogaLattice.Akita.K30.Fresh.Arithmetic.Sampling.Frame.coeff
#audit_axioms ProtogaLattice.Akita.K30.Fresh.Arithmetic.Sampling.Frame.residual
#audit_axioms ProtogaLattice.Akita.K30.Fresh.Arithmetic.Sampling.Frame.Agrees
#audit_axioms ProtogaLattice.Akita.K30.Fresh.Arithmetic.Sampling.Frame.Good
#audit_axioms ProtogaLattice.Akita.K30.Fresh.Arithmetic.Sampling.Frame.empty_good
#audit_axioms ProtogaLattice.Akita.K30.Fresh.Arithmetic.Sampling.Frame.extend
#audit_axioms ProtogaLattice.Akita.K30.Fresh.Arithmetic.Sampling.Frame.pivot
#audit_axioms ProtogaLattice.Akita.K30.Fresh.Arithmetic.Sampling.Frame.covers
#audit_axioms ProtogaLattice.Akita.K30.Fresh.Arithmetic.Sampling.Frame.extend_good
#audit_axioms ProtogaLattice.Akita.K30.Fresh.Arithmetic.Sampling.Frame.determined
#audit_axioms ProtogaLattice.Akita.K30.Fresh.Arithmetic.Sampling.Frame.determined_eq
