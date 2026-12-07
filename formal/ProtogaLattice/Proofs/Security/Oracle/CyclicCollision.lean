import ProtogaLattice.Proofs.Security.Oracle.Collision
import Mathlib.Algebra.Group.Fin.Basic

/-!
# Deterministic cyclic order for the second challenge of a public-coin rewind

ACK21 §3.1 and HyperNova Definition 7. For a uniformly selected starting column, the scans
after accepting starts cover disjoint portions of a fixed cycle. Their mean uses at most one
additional oracle query, including a row with only one accepting column.
-/

namespace ProtogaLattice.RoK.CyclicCollision

open Finset Fintype
variable {β : Type*} [DecidableEq β] (C : Finset β) [NeZero C.card]
variable (enum : Fin C.card ≃ ↥C)

def order (x i : Fin C.card) : β := (enum (x+i)).val

omit [NeZero C.card] in
theorem order_mem (x : Fin C.card) : order C enum x ∈ colOrders C := by
  refine mem_filter.mpr ⟨mem_piFinset.mpr (fun i => (enum (x+i)).property),?_⟩
  intro i j same
  exact add_left_cancel (enum.injective (Subtype.ext same))

omit [DecidableEq β] in
theorem same_start (x i : Fin C.card) : order C enum x i = (enum x).val ↔ i = 0 := by
  constructor
  · intro h
    exact add_left_cancel (show x+i=x+0 by rw [add_zero]; exact enum.injective (Subtype.ext h))
  · rintro rfl
    simp [order]

variable {α : Type*} (H : α → β → Prop) [DecidableRel H] (row : α)

def visited (x : Fin C.card) : Finset (Fin C.card) :=
  {i | H row (enum x).val ∧ i ≠ 0 ∧ ∀ j < i, j = 0 ∨ ¬ H row (order C enum x j)}

theorem cost (x : Fin C.card) :
    gameCost H (row,(enum x).val,order C enum x) = 1 + (visited C enum H row x).card := by
  unfold gameCost visited
  by_cases good : H row (enum x).val <;> simp [good,same_start]

omit [DecidableEq β] in
theorem inside {x y i k : Fin C.card} (first : i < k) (i0 : i ≠ 0)
    (equal : x+i=y+k) : ∃ j < k, j ≠ 0 ∧ y+j=x := by
  let j : Fin C.card := ⟨k.val-i.val,by omega⟩
  have iv : 0 < i.val := Nat.pos_of_ne_zero (fun h => i0 (Fin.ext (by simpa using h)))
  have less : i.val < k.val := first
  have sum : j+i = k := by
    apply Fin.ext
    rw [Fin.val_add]; dsimp only [j]
    rw [Nat.sub_add_cancel less.le,Nat.mod_eq_of_lt k.isLt]
  refine ⟨j,show j.val < k.val by dsimp [j]; omega,?_,?_⟩
  · intro zero
    have z := congrArg Fin.val zero
    change k.val-i.val=0 at z
    omega
  · apply add_right_cancel (b := i)
    rw [add_assoc,sum,equal]

omit [DecidableEq β] in
theorem injective_visits :
    Set.InjOn (fun p : (_ : Fin C.card) × Fin C.card => p.1+p.2)
      ↑(univ.sigma (visited C enum H row)) := by
  rintro ⟨x,i⟩ hx ⟨y,k⟩ hy eqn
  have a := mem_filter.mp (mem_sigma.mp hx).2
  have b := mem_filter.mp (mem_sigma.mp hy).2
  change x+i=y+k at eqn
  have impossible {x i y k : Fin C.card} (lt : i < k) (eqn : x+i=y+k) (pos : i ≠ 0)
      (start : H row (enum x).val)
      (clear : ∀ j < k, j=0 ∨ ¬ H row (order C enum y j)) : False := by
    obtain ⟨j,small,nz,hit⟩ := inside C lt pos eqn
    have h := (clear j small).resolve_left nz
    exact h (by simpa only [order,hit] using start)
  rcases lt_trichotomy i k with lt | same | gt
  · exact (impossible lt eqn a.2.2.1 a.2.1 b.2.2.2).elim
  · subst k
    obtain rfl := add_right_cancel eqn
    rfl
  · exact (impossible gt eqn.symm b.2.2.1 b.2.1 a.2.2.2).elim

/-- The original query and cyclic scan average at most two queries per uniform starting column. -/
theorem sum_cost :
    ∑ x : Fin C.card, gameCost H (row,(enum x).val,order C enum x) ≤ 2*C.card := by
  have bound : (univ.sigma (visited C enum H row)).card ≤ C.card := by
    rw [← card_image_of_injOn (injective_visits C enum H row)]
    exact (card_le_univ _).trans_eq (Fintype.card_fin _)
  rw [card_sigma] at bound
  simp only [cost,sum_add_distrib,sum_const,card_univ,Fintype.card_fin,nsmul_eq_mul,mul_one]
  change C.card + _ ≤ 2*C.card
  omega

omit [DecidableRel H] [NeZero C.card] in
theorem wins_iff (x : Fin C.card) : GameWins H (row,(enum x).val,order C enum x) ↔
    H row (enum x).val ∧ ∃ y : ↥C, y.val ≠ (enum x).val ∧ H row y.val := by
  change (_ ∧ _) ↔ (_ ∧ _)
  refine and_congr_right fun _ => ⟨?_,?_⟩
  · rintro ⟨i,diff,good⟩
    exact ⟨enum (x+i),diff,good⟩
  · rintro ⟨y,diff,good⟩
    obtain ⟨j,hit⟩ := exists_eq_of_mem_colOrders (order_mem C enum x) y.property
    exact ⟨j, by simpa only [hit] using diff, by simpa only [hit] using good⟩

omit [NeZero C.card] in
open Classical in
/-- Per row at most one accepting start fails to find a distinct accepting challenge. -/
theorem accepted_misses :
    (univ.filter (fun x : Fin C.card => H row (enum x).val ∧
      ¬ GameWins H (row,(enum x).val,order C enum x))).card ≤ 1 := by
  apply card_le_one.mpr
  intro x hx y hy
  by_contra ne
  obtain ⟨good,bad⟩ := (mem_filter.mp hx).2
  have goodY := (mem_filter.mp hy).2.1
  exact bad ((wins_iff C enum H row x).mpr ⟨good,enum y,
    fun h => ne (enum.injective (Subtype.ext h.symm)),goodY⟩)

omit [NeZero C.card] in
theorem second (x : Fin C.card) (won : GameWins H (row,(enum x).val,order C enum x)) :
    let y := gameSecond H (row,(enum x).val,order C enum x)
    y ∈ C ∧ y ≠ (enum x).val ∧ H row y := by
  classical
  have valid : (row,(enum x).val,order C enum x) ∈ gameCoins {row} C :=
    mem_product.mpr ⟨mem_singleton_self _,mem_product.mpr ⟨(enum x).property,order_mem C enum x⟩⟩
  exact gameSecond_spec H valid won

end ProtogaLattice.RoK.CyclicCollision
