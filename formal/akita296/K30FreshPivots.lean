import K30FreshMask

set_option autoImplicit false

namespace ProtogaLattice.Akita.K30.Fresh.Arithmetic

noncomputable section

structure Book (I K : Type) [Field K] where
  used : Finset I
  coeff : Mask I K
  support : ∀ i j, j ∉ used → coeff i j = 0
  diag : ∀ i, coeff i i = 0

namespace Book

def empty (I K : Type) [Field K] : Book I K where
  used := ∅
  coeff := fun _ _ => 0
  support _ _ _ := rfl
  diag _ := rfl

variable {I K : Type} [Fintype I] [Field K] (b : Book I K)

def represents (s : Finset I) (w : I → K) : Prop :=
  ∀ i ∉ s, w i = dot (b.coeff i) w

variable [LinearOrder I]

def residual (v : I → K) (i : I) : K :=
  if i ∈ b.used then 0 else v i - dot (b.coeff i) v

open Classical in
private def candidates (v : I → K) : Finset I :=
  Finset.univ.filter fun i => b.residual v i ≠ 0

private theorem mem_candidates (v : I → K) (i : I) :
    i ∈ b.candidates v ↔ b.residual v i ≠ 0 := by
  simp [candidates]

def pick (v : I → K) : Option I :=
  if h : (b.candidates v).Nonempty then some ((b.candidates v).min' h) else none

theorem pick_none_iff (v : I → K) : b.pick v = none ↔ ∀ i, b.residual v i = 0 := by
  unfold pick
  split
  next h =>
    obtain ⟨i, hi⟩ := h
    exact iff_of_false (by simp) (fun hz => (b.mem_candidates v i).mp hi (hz i))
  next h =>
    simpa [Finset.Nonempty, mem_candidates] using h

theorem pick_spec (v : I → K) {j : I} (hp : b.pick v = some j) :
    b.residual v j ≠ 0 ∧ ∀ i, b.residual v i ≠ 0 → j ≤ i := by
  unfold pick at hp
  split at hp
  next h =>
    cases Option.some.inj hp
    exact ⟨(b.mem_candidates v _).mp (Finset.min'_mem _ h),
      fun i hi => Finset.min'_le _ i ((b.mem_candidates v i).mpr hi)⟩
  next => contradiction

theorem pick_unused (v : I → K) {j : I} (hp : b.pick v = some j) : j ∉ b.used :=
  fun hj => (b.pick_spec v hp).1 (by simp [residual, hj])

private def extend (v : I → K) (j : I) : Book I K where
  used := insert j b.used
  coeff i := if i ∈ insert j b.used then b.coeff i else fun k =>
    b.coeff i k + b.residual v i / b.residual v j * ((if k = j then 1 else 0) - b.coeff j k)
  support i k hk := by
    obtain ⟨hne, h⟩ := not_or.mp (mt Finset.mem_insert.mpr hk)
    split <;> simp [hne, b.support _ k h]
  diag i := by
    split
    · exact b.diag i
    next hi =>
      obtain ⟨hne, h⟩ := not_or.mp (mt Finset.mem_insert.mpr hi)
      simp [hne, b.diag, b.support j i h]

def step (v : I → K) : Book I K :=
  match b.pick v with
  | none => b
  | some j => b.extend v j

theorem step_used (v : I → K) : (b.step v).used = (b.pick v).toFinset ∪ b.used := by
  unfold step
  cases b.pick v <;> simp [extend]

theorem subset_step (v : I → K) : b.used ⊆ (b.step v).used := by
  rw [step_used]
  exact Finset.subset_union_right

theorem frozen_step (v : I → K) (i : I) (hi : i ∈ (b.step v).used) :
    (b.step v).coeff i = b.coeff i := by
  unfold step at hi ⊢
  cases hp : b.pick v with
  | none => rfl
  | some j =>
    rw [hp] at hi
    change i ∈ insert j b.used at hi
    simp only [extend, ite_eq_left hi]

theorem frozen (v : I → K) (i : I) (hi : i ∈ b.used) : (b.step v).coeff i = b.coeff i :=
  b.frozen_step v i (b.subset_step v hi)

private theorem dot_extend (u v : I → K) (i j : I) (hi : i ∉ insert j b.used) :
    dot ((b.extend u j).coeff i) v =
      dot (b.coeff i) v + b.residual u i / b.residual u j * (v j - dot (b.coeff j) v) := by
  simp only [extend, ite_eq_right hi, dot, add_mul, mul_assoc, sub_mul, Finset.sum_add_distrib,
    ← Finset.mul_sum, Finset.sum_sub_distrib]
  simp [ite_mul]

theorem residual_step (u v : I → K) {j : I} (hp : b.pick u = some j) (i : I) :
    (b.step u).residual v i =
      b.residual v i - (b.residual v j / b.residual u j) * b.residual u i := by
  have nz := (b.pick_spec u hp).1
  have hj : j ∉ b.used := b.pick_unused u hp
  unfold step
  rw [hp]
  by_cases hi : i ∈ insert j b.used
  · have zero : (b.extend u j).residual v i = 0 := by simp [residual, extend, hi]
    rw [zero]
    rcases Finset.mem_insert.mp hi with rfl | h
    · rw [div_mul_cancel₀ _ nz, sub_self]
    · simp [residual, h]
  · have h : i ∉ b.used := fun hm => hi (Finset.mem_insert_of_mem hm)
    have h' : i ∉ (b.extend u j).used := hi
    change (b.extend u j).residual v i = _
    rw [residual, ite_eq_right h', b.dot_extend u v i j hi]
    simp only [residual, ite_eq_right h, ite_eq_right hj]
    ring

theorem cover (v : I → K) : (b.step v).represents (b.step v).used v := by
  intro i hi
  apply sub_eq_zero.mp
  have hz : (b.step v).residual v i = 0 := by
    cases hp : b.pick v with
    | none => simpa [step, hp] using (b.pick_none_iff v).mp hp i
    | some j => rw [b.residual_step v v hp, div_self (b.pick_spec v hp).1, one_mul, sub_self]
  simpa [residual, hi] using hz

theorem preserve (v : I → K) {s : Finset I} {w : I → K} (sub : s ⊆ b.used)
    (ok : b.represents s w) : (b.step v).represents s w := by
  intro i hi
  have hw := ok i hi
  unfold step
  cases hp : b.pick v with
  | none => exact hw
  | some j =>
    by_cases h : i ∈ insert j b.used
    · simpa only [extend, ite_eq_left h] using hw
    · have hj := b.pick_unused v hp
      rw [b.dot_extend v w i j h, ← ok j (fun hs => hj (sub hs)), sub_self, mul_zero, add_zero]
      exact hw

end Book
end
end ProtogaLattice.Akita.K30.Fresh.Arithmetic

#audit_axioms ProtogaLattice.Akita.K30.Fresh.Arithmetic.Book
#audit_axioms ProtogaLattice.Akita.K30.Fresh.Arithmetic.Book.used
#audit_axioms ProtogaLattice.Akita.K30.Fresh.Arithmetic.Book.coeff
#audit_axioms ProtogaLattice.Akita.K30.Fresh.Arithmetic.Book.support
#audit_axioms ProtogaLattice.Akita.K30.Fresh.Arithmetic.Book.diag
#audit_axioms ProtogaLattice.Akita.K30.Fresh.Arithmetic.Book.empty
#audit_axioms ProtogaLattice.Akita.K30.Fresh.Arithmetic.Book.represents
#audit_axioms ProtogaLattice.Akita.K30.Fresh.Arithmetic.Book.residual
#audit_axioms ProtogaLattice.Akita.K30.Fresh.Arithmetic.Book.pick
#audit_axioms ProtogaLattice.Akita.K30.Fresh.Arithmetic.Book.pick_none_iff
#audit_axioms ProtogaLattice.Akita.K30.Fresh.Arithmetic.Book.pick_spec
#audit_axioms ProtogaLattice.Akita.K30.Fresh.Arithmetic.Book.pick_unused
#audit_axioms ProtogaLattice.Akita.K30.Fresh.Arithmetic.Book.step
#audit_axioms ProtogaLattice.Akita.K30.Fresh.Arithmetic.Book.step_used
#audit_axioms ProtogaLattice.Akita.K30.Fresh.Arithmetic.Book.subset_step
#audit_axioms ProtogaLattice.Akita.K30.Fresh.Arithmetic.Book.frozen_step
#audit_axioms ProtogaLattice.Akita.K30.Fresh.Arithmetic.Book.frozen
#audit_axioms ProtogaLattice.Akita.K30.Fresh.Arithmetic.Book.residual_step
#audit_axioms ProtogaLattice.Akita.K30.Fresh.Arithmetic.Book.cover
#audit_axioms ProtogaLattice.Akita.K30.Fresh.Arithmetic.Book.preserve
