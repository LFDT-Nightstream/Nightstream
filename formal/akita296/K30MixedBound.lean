import K30Mixed
import K30Uniform

set_option autoImplicit false
set_option maxRecDepth 16384
set_option maxHeartbeats 900000
set_option synthInstance.maxSize 512

namespace ProtogaLattice.Akita.K30.Mixed

open Exec Exec.IVC.Lane.RecursiveFold
open NightstreamFPrime.Spec.Compression.Akita
open Bundle.Application (probability)
open Fresh24.W24 (Located)
open Families (project)
open scoped BigOperators
attribute [local instance] Circuit.fact_nonSquare_v1 fieldAlgebra quadratic
attribute [local instance low] Classical.propDecidable

noncomputable section

variable {a : Program} {Wire : Type} (f : Mixed a Wire) (s : Supply) (p : Prover a Wire)
  (t : Coins a Wire)

abbrev Kernel (s : Supply) := Σ row : K30Schedule.Registered, Located s (view row).views

noncomputable def solve : Option (Kernel s) :=
  (List.finRange 3).findSome? fun c => ((f.route c).solve s (project p c t) (t c)).map
    fun hit => ⟨(a.admitted c).row hit.1, hit.2⟩

theorem solve_iff : (f.solve s p t).isSome ↔ f.MSIS s p t := by
  simp only [solve, List.isSome_findSome?, List.any_eq_true, List.mem_finRange, true_and,
    Option.isSome_map, MSIS, Route.MSIS]

noncomputable def pair : Option Collision :=
  ((List.finRange 3).filterMap (f.collision s p t)).find? fun y => decide y.Wins

theorem pair_iff : (f.pair s p t).isSome ↔ f.Hash s p t := by
  rw [pair, List.find?_isSome]
  constructor
  · rintro ⟨y, mem, win⟩
    obtain ⟨c, _, found⟩ := List.mem_filterMap.mp mem
    exact ⟨c, y, found, of_decide_eq_true win⟩
  · rintro ⟨c, y, found, win⟩
    exact ⟨y, List.mem_filterMap.mpr ⟨c, List.mem_finRange _, found⟩, decide_eq_true win⟩

noncomputable def targets := (List.finRange 3).flatMap (f.requests s p t)

theorem targets_iff :
    (∃ x ∈ f.targets s p t, Fresh24.Round.Target.RelationAt 145 x (Fresh24.Round.Target.challenge x)) ↔
      f.Memory s p t := by
  constructor
  · rintro ⟨x, mem, wins⟩
    obtain ⟨c, _, found⟩ := List.mem_flatMap.mp mem
    exact ⟨c, x, found, wins⟩
  · rintro ⟨c, x, mem, wins⟩
    exact ⟨x, List.mem_flatMap.mpr ⟨c, List.mem_finRange _, mem⟩, wins⟩

variable [Finite Wire] {q : ℕ}

private theorem indicator (p : Prop) (a b : Decidable p) :
    @ite ℝ p a 1 0 = @ite ℝ p b 1 0 := by rw [Subsingleton.elim a b]

theorem skipped (bounded : p.QueryBound q) (limit : q ≤ queries) :
    probability (f.Skipped s p) ≤ 9 / 2 ^ 20 := by
  have union := Families.union_le p bounded (fun c => (f.route c).Skipped s)
    (bound := fun _ => 3 / 2^20) (fun c v hv => by
      have count : (Fintype.card (a.lane c).Index : ℝ) ≤ 3 := by exact_mod_cast a.packets c
      exact ((f.route c).statistical s v hv limit).trans (div_le_div_of_nonneg_right count (by positivity)))
  rw [Finset.sum_const, Finset.card_univ, Fintype.card_fin, nsmul_eq_mul] at union
  refine le_of_eq_of_le ?_ (union.trans (by norm_num : (↑(3:ℕ) : ℝ) * (3 / 2^20) ≤ 9 / 2^20))
  exact Finset.expect_congr rfl fun _ _ => indicator _ _ _

noncomputable def primitive :=
  probability (f.MSIS s p) + probability (f.Hash s p) + probability (f.Memory s p)

private theorem cover {Ω : Type} [Fintype Ω] (u v w x y : Ω → Prop)
    (h : ∀ t, u t → v t ∨ w t ∨ x t ∨ y t) :
    probability u ≤ probability v + (probability w + probability x + probability y) := by
  unfold probability
  rw [← Finset.expect_add_distrib, ← Finset.expect_add_distrib, ← Finset.expect_add_distrib]
  refine Finset.expect_le_expect fun t _ => ?_
  have := h t
  split_ifs <;> norm_num
  tauto

theorem loss (standard : a.Standard) (bounded : p.QueryBound q) (limit : q ≤ queries) :
    probability (f.Missed s p) ≤ 9 / 2^20 + f.primitive s p :=
  (cover _ _ _ _ _ (fun t => f.classify s p t standard)).trans
    (add_le_add_left (f.skipped s p bounded limit) _)

theorem false_le : probability (f.FalseAcceptance s p) ≤ probability (f.Missed s p) := by
  refine Finset.expect_le_expect fun coin _ => ?_
  split
  · rename_i bad
    rw [ite_eq_left (f.false_misses s p coin bad)]
  · split <;> norm_num

theorem ten (standard : a.Standard) (bounded : p.QueryBound q) (limit : q ≤ queries)
    (msis : probability (f.MSIS s p) ≤ 1 / 2^12)
    (hash : probability (f.Hash s p) ≤ 1 / 2^12)
    (memory : probability (f.Memory s p) ≤ 1 / 2^12) :
    probability (f.FalseAcceptance s p) ≤ probability (f.Missed s p) ∧
    probability (f.Missed s p) ≤ 777 / 2^20 ∧ (777 : ℝ) / 2^20 < 1 / 2^10 := by
  refine ⟨f.false_le s p, (f.loss s p standard bounded limit).trans ?_, by norm_num⟩
  exact (add_le_add le_rfl (add_le_add (add_le_add msis hash) memory)).trans (by norm_num)

end
end ProtogaLattice.Akita.K30.Mixed

#audit_axioms ProtogaLattice.Akita.K30.Mixed.solve_iff
#audit_axioms ProtogaLattice.Akita.K30.Mixed.pair_iff
#audit_axioms ProtogaLattice.Akita.K30.Mixed.targets_iff
#audit_axioms ProtogaLattice.Akita.K30.Mixed.skipped
#audit_axioms ProtogaLattice.Akita.K30.Mixed.loss
#audit_axioms ProtogaLattice.Akita.K30.Mixed.false_le
#audit_axioms ProtogaLattice.Akita.K30.Mixed.ten
