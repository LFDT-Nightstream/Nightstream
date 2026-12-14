import K30TerminalBounds

set_option autoImplicit false
set_option maxRecDepth 512
set_option maxHeartbeats 450000
set_option synthInstance.maxSize 512

namespace ProtogaLattice.Akita.K30.Terminal

open Exec Exec.IVC Exec.IVC.Lane Exec.IVC.Lane.RecursiveFold
open NightstreamFPrime.Spec.Compression.Akita
open Bundle.Application (probability)
open scoped BigOperators
attribute [local instance] Circuit.fact_nonSquare_v1 fieldAlgebra quadratic
attribute [local instance low] Classical.propDecidable

noncomputable section

abbrev Family (d : Deployment) (Msg Tape : Type) := Supply → Tape → Prover d Msg
abbrev Event (d : Deployment) (Msg Tape : Type) := Supply → Tape → Coins d Msg → Prop

variable (d : Deployment) {Msg Tape : Type} (parse : Parsing Msg) (p : Family d Msg Tape)

noncomputable def report : Uniform.Report (Tape × Coins d Msg) :=
  fun s aux => solve d parse s (p s aux.1) aux.2

variable [Finite Msg] [Fintype Tape]

noncomputable def chance (event : Event d Msg Tape) : ℝ :=
  𝔼 s : Supply, 𝔼 z : Tape, probability (event s z)

theorem mono {a b : Event d Msg Tape} (h : ∀ s z t, a s z t → b s z t) :
    chance d a ≤ chance d b := by
  refine Finset.expect_le_expect fun s _ => Finset.expect_le_expect fun z _ =>
    Finset.expect_le_expect fun t _ => ?_
  split
  · rename_i hit
    rw [ite_eq_left (h s z t hit)]
  · split <;> norm_num

theorem union (a b : Event d Msg Tape) :
    chance d (fun s z t => a s z t ∨ b s z t) ≤ chance d a + chance d b := by
  unfold chance probability
  rw [← Finset.expect_add_distrib]
  refine Finset.expect_le_expect fun s _ => ?_
  rw [← Finset.expect_add_distrib]
  refine Finset.expect_le_expect fun z _ => ?_
  rw [← Finset.expect_add_distrib]
  refine Finset.expect_le_expect fun t _ => ?_
  by_cases ha : a s z t <;> by_cases hb : b s z t <;> norm_num [ha, hb]

variable {ι : Type} [Fintype ι]

theorem union_fin (a : ι → Event d Msg Tape) :
    chance d (fun s z t => ∃ i, a i s z t) ≤ ∑ i, chance d (a i) := by
  unfold chance probability
  simp only [← Finset.expect_sum_comm]
  refine Finset.expect_le_expect fun s _ => Finset.expect_le_expect fun z _ =>
    Finset.expect_le_expect fun t _ => ?_
  split
  next hit =>
    obtain ⟨i, hi⟩ := hit
    have one := Finset.single_le_sum (f := fun j => if a j s z t then (1 : ℝ) else 0)
      (s := Finset.univ) (fun _ _ => by split <;> norm_num) (Finset.mem_univ i)
    rwa [ite_eq_left hi] at one
  next => exact Finset.sum_nonneg fun _ _ => by split <;> norm_num

theorem any_le (a : ι → Event d Msg Tape) {bound : ℝ} (h : ∀ i, chance d (a i) ≤ bound) :
    chance d (fun s z t => ∃ i, a i s z t) ≤ Fintype.card ι * bound := by
  refine (union_fin d a).trans ((Finset.sum_le_sum fun i _ => h i).trans ?_)
  rw [Finset.sum_const, Finset.card_univ, nsmul_eq_mul]

theorem skips [Nonempty Tape] (bounded : ∀ s z, (p s z).QueryBound queries) :
    chance d (fun s z t => Skipped d parse s (p s z) t) ≤ 3 / 2^20 := by
  refine le_trans (b := 𝔼 _ : Supply, 𝔼 _ : Tape, (3 : ℝ) / 2^20) ?_ ?_
  · exact Finset.expect_le_expect fun s _ => Finset.expect_le_expect fun z _ =>
      skipped_le d parse s (p s z) (bounded s z)
  · simp only [Finset.expect_const, Finset.univ_nonempty, le_refl]

noncomputable def advantage (i : Uniform.Index) : ℝ := Uniform.advantage (report d parse p) i

theorem matrix :
    chance d (fun s z t => MSIS d parse s (p s z) t) = ∑ i, advantage d parse p i := by
  unfold advantage
  rw [chance, ← Uniform.shared_eq]
  refine Finset.expect_congr rfl fun s _ => ?_
  rw [← Finset.univ_product_univ, Finset.expect_product]
  refine Finset.expect_congr rfl fun z _ => Finset.expect_congr rfl fun t _ => ?_
  simp only [report, solve_iff]

theorem family_le (pointwise : ∀ i, advantage d parse p i ≤ 1 / (324 * 2^12)) :
    (∑ i, advantage d parse p i) ≤ 1 / 2^12 := by
  unfold advantage
  rw [← Uniform.shared_eq]
  exact (Uniform.shared_le _ _ pointwise).trans (by norm_num)

theorem knowledge [Nonempty Tape] (bounded : ∀ s z, (p s z).QueryBound queries) :
    chance d (fun s z t => Miss d parse s (p s z) t) ≤
      3 / 2^20 + ∑ i, advantage d parse p i := by
  rw [← matrix]
  exact (mono d (fun s z t => classify d parse s (p s z) t)).trans
    ((union d _ _).trans (add_le_add (skips d parse p bounded) le_rfl))

end
end ProtogaLattice.Akita.K30.Terminal

#audit_axioms ProtogaLattice.Akita.K30.Terminal.mono
#audit_axioms ProtogaLattice.Akita.K30.Terminal.union
#audit_axioms ProtogaLattice.Akita.K30.Terminal.union_fin
#audit_axioms ProtogaLattice.Akita.K30.Terminal.any_le
#audit_axioms ProtogaLattice.Akita.K30.Terminal.skips
#audit_axioms ProtogaLattice.Akita.K30.Terminal.matrix
#audit_axioms ProtogaLattice.Akita.K30.Terminal.family_le
#audit_axioms ProtogaLattice.Akita.K30.Terminal.knowledge
