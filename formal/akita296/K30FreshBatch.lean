import K30FreshJointRate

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

attribute [local instance] cubeOrder pointSpace
attribute [local irreducible] Application.lane

namespace Batch

open ChangeLane Lane

variable {Root Proof Link K : Type} {m : ℕ} [Field K] {r : Change.Programs}
    (D : Setup Root Proof Link K m) (b : Model r Root Proof Link (D.acc 0))
    {Ω : Type}

abbrev Position := Fin 4 × Fin 2

abbrev Results (s : Seed) := ∀ c, Output D b c s

abbrev Program (s : Seed) :=
  Domain.Prover (PCS.Tag Root Link) (Proof × Proof) K m (Results D b s)

abbrev Family (Ω : Type) := ∀ s, Ω → Program D b s

variable (p : Family D b Ω)

def lane (c : Fin 4) : Source D b c Ω :=
  fun s ω => Tree.observe (fun _ out => .done (out c)) (p s ω) []

theorem lane_bound {q : ℕ} (count : ∀ s ω, (p s ω).Bounded q) (c : Fin 4) (s : Seed) (ω : Ω) :
    (lane D b p c s ω).Bounded q :=
  Tree.observe_bound _ _ (count s ω) (n := 0) (fun _ _ => .done _ _) []

theorem lane_run (w : Seed × Ω) (h : H Root Proof Link) (V : Wire K m → K) (c : Fin 4) :
    let t := p w.1 w.2
    let u := lane D b p c w.1 w.2
    u.run h V = t.run h V c ∧ u.queries h V = t.queries h V := by
  simp only [lane, Tree.observe_run, Tree.observe_log, Tree.run, Tree.queries,
    List.append_nil, and_self]

variable [DecidableEq K]

def lost : Event Root Proof Link K m Ω := fun w h M =>
  let u := p w.1 w.2
  let V := D.oracle M h
  ∃ i : Position, ∃ z f,
    let S := verifier D b i.1 w.1
    let R := relationsAt D b i.1 w.1 h M
    u.run h V i.1 = some z ∧ z.1.steps = 3 ∧ Route.valid S R z.1 ∧
    Route.checked S R z.2 i.2.val 2 (Route.start S R z.1) = some f ∧
    ¬ validOpening D b i.1 w.1 f (Lane.read D b i.1 w.1 (u.queries h V) f)

theorem lost_iff (w : Seed × Ω) (h : H Root Proof Link) (M : Randomness K m) :
    lost D b p w h M ↔ ∃ i : Position,
      miss D b i.1 i.2 (lane D b p i.1) (Lane.read D b i.1) w h M := by
  refine exists_congr fun i => ?_
  obtain ⟨result, log⟩ := lane_run D b p w h (D.oracle M h) i.1
  simp only [miss, reached, result, log]
  exact ⟨fun ⟨z, f, out, n, ok, fold, bad⟩ => ⟨f, ⟨z, out, n, ok, fold⟩, bad⟩,
    fun ⟨f, ⟨z, out, n, ok, fold⟩, bad⟩ => ⟨z, f, out, n, ok, fold, bad⟩⟩

def reported : Event Root Proof Link K m Ω := fun w h M =>
  ∃ i : Position, reportedOnce D b i.1 i.2 (lane D b p i.1) w h M

def scarce (i : Position) : Event Root Proof Link K m Ω :=
  lucky D b i.1 i.2 (lane D b p i.1)

theorem classify (w : Seed × Ω) (h : H Root Proof Link) (M : Randomness K m)
    (bad : lost D b p w h M) :
    reported D b p w h M ∨ ∃ i, scarce D b p i w h M := by
  obtain ⟨i, f, hit, wrong⟩ := (lost_iff D b p w h M).mp bad
  have fail : failed D b i.1 i.2 (lane D b p i.1) w h M := by
    rw [← Lane.observed D b i.1 i.2 (lane D b p i.1)]
    exact ⟨f, hit, fun ok => wrong (Lane.preserves D b i.1 w.1 _ f ok)⟩
  by_cases rare : scarce D b p i w h M
  · exact .inr ⟨i, rare⟩
  refine .inl ⟨i, (reportedOnce_iff D b i.1 i.2 (lane D b p i.1) w h M).mpr ?_⟩
  unfold scarce at rare
  have reports := Lane.classify D b i.1 i.2 _ w h M fail
  tauto

variable [Finite Root] [Finite Proof] [Finite Link] [Fintype K] [Fintype Ω] [Nonempty Ω]

omit [Field K] [DecidableEq K] [Nonempty Ω] in
private theorem union_bound {f e : Event Root Proof Link K m Ω}
    (other : Position → Event Root Proof Link K m Ω)
    (subset : ∀ w h M, f w h M → e w h M ∨ ∃ i, other i w h M)
    {a : ℝ} (bound : ∀ i, probability (other i) ≤ a) :
    probability f ≤ probability e + 8 * a := by
  have size : (∑ i, probability (other i)) ≤ 8 * a := by
    refine (Finset.sum_le_sum fun i _ => bound i).trans ?_
    norm_num [Finset.sum_const, Position]
  refine le_trans ?_ (add_le_add le_rfl size)
  unfold probability
  simp only [← Finset.expect_sum_comm, ← Finset.expect_add_distrib]
  refine Finset.expect_le_expect fun w _ => Finset.expect_le_expect fun h _ =>
    Finset.expect_le_expect fun M _ => ?_
  have pos (i : Position) : (0 : ℝ) ≤ if other i w h M then 1 else 0 := by split <;> norm_num
  have sum := Finset.sum_nonneg (s := Finset.univ) (fun i _ => pos i)
  by_cases hit : f w h M
  · rw [ite_eq_left hit]
    rcases subset w h M hit with report | ⟨i, ok⟩
    · rw [ite_eq_left report]
      exact le_add_of_nonneg_right sum
    have one := Finset.single_le_sum (fun i _ => pos i) (Finset.mem_univ i)
    rw [ite_eq_left ok] at one
    exact one.trans (le_add_of_nonneg_left (by split <;> norm_num))
  · rw [ite_eq_right hit]
    exact add_nonneg (by split <;> norm_num) sum

theorem reduction {q : ℕ} (count : ∀ s ω, (p s ω).Bounded q) (budget : q + 16 ≤ 2 ^ 40) :
    probability (lost D b p) ≤ probability (reported D b p) + 1 / 2 ^ 23 := by
  have small (i : Position) : probability (scarce D b p i) ≤ 1 / 2 ^ 26 :=
    Finset.expect_le Finset.univ_nonempty fun w _ =>
      Lane.rare_le D b i.1 w.1 i.2 (lane D b p i.1 w.1 w.2) (lane_bound D b p count i.1 w.1 w.2)
        budget
  exact (union_bound (scarce D b p) (classify D b p) small).trans (add_le_add le_rfl (by norm_num))

theorem per_position {q : ℕ} (count : ∀ s ω, (p s ω).Bounded q) (budget : q + 16 ≤ 2 ^ 40)
    (caps : ∀ c k, jointRate D b c k (lane D b p c) q ≤ 5 / 2 ^ 23) :
    probability (lost D b p) ≤ 41 / 2 ^ 23 ∧ probability (lost D b p) < 1 / 2 ^ 17 := by
  have totals (i : Position) : probability (reportedOnce D b i.1 i.2 (lane D b p i.1)) ≤
      5 / 2 ^ 23 := by
    rw [← jointRate_eq D b i.1 i.2 _ (lane_bound D b p count i.1)]
    exact caps i.1 i.2
  let empty : Event Root Proof Link K m Ω := fun _ _ _ => False
  have bound : probability (reported D b p) ≤ probability empty + 8 * (5 / 2 ^ 23) :=
    union_bound (fun i => reportedOnce D b i.1 i.2 (lane D b p i.1))
      (fun _ _ _ ok => .inr ok) totals
  have zero : probability empty = 0 := by simp [probability, empty]
  rw [zero] at bound
  have h := (reduction D b p count budget).trans (add_le_add bound le_rfl)
  exact ⟨h.trans (by norm_num), h.trans_lt (by norm_num)⟩

end Batch

end Arithmetic

end
end ProtogaLattice.Akita.K30.Fresh

#audit_axioms ProtogaLattice.Akita.K30.Fresh.Arithmetic.Batch.Position
#audit_axioms ProtogaLattice.Akita.K30.Fresh.Arithmetic.Batch.Results
#audit_axioms ProtogaLattice.Akita.K30.Fresh.Arithmetic.Batch.Program
#audit_axioms ProtogaLattice.Akita.K30.Fresh.Arithmetic.Batch.Family
#audit_axioms ProtogaLattice.Akita.K30.Fresh.Arithmetic.Batch.lane
#audit_axioms ProtogaLattice.Akita.K30.Fresh.Arithmetic.Batch.lane_bound
#audit_axioms ProtogaLattice.Akita.K30.Fresh.Arithmetic.Batch.lane_run
#audit_axioms ProtogaLattice.Akita.K30.Fresh.Arithmetic.Batch.lost
#audit_axioms ProtogaLattice.Akita.K30.Fresh.Arithmetic.Batch.lost_iff
#audit_axioms ProtogaLattice.Akita.K30.Fresh.Arithmetic.Batch.reported
#audit_axioms ProtogaLattice.Akita.K30.Fresh.Arithmetic.Batch.scarce
#audit_axioms ProtogaLattice.Akita.K30.Fresh.Arithmetic.Batch.classify
#audit_axioms ProtogaLattice.Akita.K30.Fresh.Arithmetic.Batch.reduction
#audit_axioms ProtogaLattice.Akita.K30.Fresh.Arithmetic.Batch.per_position
