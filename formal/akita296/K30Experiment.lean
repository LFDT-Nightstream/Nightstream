import K30MixedResources

set_option autoImplicit false
set_option maxRecDepth 16384
set_option maxHeartbeats 900000
set_option synthInstance.maxSize 512

namespace ProtogaLattice.Akita.K30.Experiment

open Exec Exec.IVC.Lane.RecursiveFold
open NightstreamFPrime.Spec.Compression.Akita
open Bundle.Application (probability)
open Mixed (Prover Coins)
open scoped BigOperators
attribute [local instance] Circuit.fact_nonSquare_v1 fieldAlgebra quadratic
attribute [local instance low] Classical.propDecidable

variable {a : Program} {Wire Tape : Type}
  (f : Supply → Mixed a Wire) (p : Supply → Tape → Prover a Wire)

abbrev Event (a : Program) (Wire : Type) :=
  Mixed a Wire → Supply → Prover a Wire → Coins a Wire → Prop

noncomputable def report : Uniform.Report (Tape × Coins a Wire) :=
  fun s aux => (f s).solve s (p s aux.1) aux.2

variable [Finite Wire] [Fintype Tape]

noncomputable def chance (event : Event a Wire) : ℝ :=
  𝔼 s : Supply, 𝔼 z : Tape, probability (event (f s) s (p s z))

theorem matrix :
    chance f p Mixed.MSIS = ∑ i, Uniform.advantage (report f p) i := by
  rw [chance, ← Uniform.shared_eq]
  refine Finset.expect_congr rfl fun s _ => ?_
  rw [← Finset.univ_product_univ, Finset.expect_product]
  refine Finset.expect_congr rfl fun z _ => Finset.expect_congr rfl fun t _ => ?_
  simp only [report, Mixed.solve_iff]

theorem false_le : chance f p Mixed.FalseAcceptance ≤ chance f p Mixed.Missed :=
  Finset.expect_le_expect fun s _ =>
    Finset.expect_le_expect fun z _ => (f s).false_le s (p s z)

theorem loss [Nonempty Tape] (standard : a.Standard) (bounded : ∀ s z, (p s z).QueryBound queries) :
    chance f p Mixed.Missed ≤ 9 / 2^20 + ((∑ i, Uniform.advantage (report f p) i) +
      chance f p Mixed.Hash + chance f p Mixed.Memory) := by
  rw [← matrix]
  calc
    _ ≤ 𝔼 s, 𝔼 z, (9 / 2^20 + (f s).primitive s (p s z)) :=
      Finset.expect_le_expect fun s _ => Finset.expect_le_expect fun z _ =>
        (f s).loss s _ standard (bounded s z) le_rfl
    _ = _ := by
      simp only [chance, Mixed.primitive, Finset.expect_add_distrib, Finset.expect_const,
        Finset.univ_nonempty]

theorem ten [Nonempty Tape] (standard : a.Standard) (bounded : ∀ s z, (p s z).QueryBound queries)
    (msis : (∑ i, Uniform.advantage (report f p) i) ≤ 1 / 2^12)
    (hash : chance f p Mixed.Hash ≤ 1 / 2^12)
    (memory : chance f p Mixed.Memory ≤ 1 / 2^12) :
    chance f p Mixed.FalseAcceptance ≤ chance f p Mixed.Missed ∧
    chance f p Mixed.Missed ≤ 777 / 2^20 ∧ (777 : ℝ) / 2^20 < 1 / 2^10 := by
  refine ⟨false_le f p, (loss f p standard bounded).trans ?_, by norm_num⟩
  exact (add_le_add le_rfl (add_le_add (add_le_add msis hash) memory)).trans (by norm_num)

theorem family (pointwise : ∀ i, Uniform.advantage (report f p) i ≤ 1 / (324 * 2^12)) :
    (∑ i, Uniform.advantage (report f p) i) ≤ 1 / 2^12 := by
  rw [← Uniform.shared_eq]
  exact (Uniform.shared_le _ _ pointwise).trans (by norm_num)

end ProtogaLattice.Akita.K30.Experiment

#audit_axioms ProtogaLattice.Akita.K30.Experiment.matrix
#audit_axioms ProtogaLattice.Akita.K30.Experiment.false_le
#audit_axioms ProtogaLattice.Akita.K30.Experiment.loss
#audit_axioms ProtogaLattice.Akita.K30.Experiment.ten
#audit_axioms ProtogaLattice.Akita.K30.Experiment.family
