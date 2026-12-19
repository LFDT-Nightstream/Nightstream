import W22Bound
import W22Uniform

set_option autoImplicit false
set_option maxRecDepth 8192
set_option maxHeartbeats 1800000
set_option synthInstance.maxSize 512

namespace ProtogaLattice.Akita.W22

open NightstreamFPrime.Spec (fieldModulus)
open NightstreamFPrime.Spec.Compression.Akita.Extract
open NightstreamFPrime.Spec.Compression.Akita
open scoped BigOperators
open K30 (queries retries)
open K30.Bundle.Application (probability)
attribute [local instance] Exec.Circuit.fact_nonSquare_v1
attribute [local instance low] Classical.propDecidable

noncomputable section

abbrev Family (Wire Tape : Type) := Supply → Tape → Prover Wire
abbrev Event (Wire Tape : Type) := Supply → Tape → Coins Wire retries → Prop

variable {Wire Tape : Type} (f : Format Wire) (p : Family Wire Tape)

def Format.miss : Event Wire Tape := fun s z t =>
  f.Accepted s ((p s z).run t.1) t.1 ∧ ¬ f.Good s (p s z) t

noncomputable def Format.report : Uniform.Report (Tape × Coins Wire retries) :=
  fun s aux => f.solve s (p s aux.1) aux.2

def Format.hit : Event Wire Tape := fun s z t => (f.solve s (p s z) t).isSome

theorem Format.reduce (s : Supply) (z : Tape) (t : Coins Wire retries) (bad : f.miss p s z t) :
    f.Skipped s (p s z) t ∨ f.hit p s z t := by
  cases out : f.output s (p s z) t with
  | none => exact .inl ⟨bad.1, out⟩
  | some w => exact .inr (((f.result s (p s z) t w out).2).resolve_left bad.2)

variable [Finite Wire] [Fintype Tape]

noncomputable def chance (e : Event Wire Tape) : ℝ := 𝔼 s : Supply, 𝔼 z : Tape, probability (e s z)

theorem mono {a b : Event Wire Tape} (h : ∀ s z t, a s z t → b s z t) :
    chance a ≤ chance b := by
  refine Finset.expect_le_expect fun s _ => Finset.expect_le_expect fun z _ =>
    Finset.expect_le_expect fun t _ => ?_
  split
  · next hit => rw [ite_eq_left (h s z t hit)]
  · split <;> norm_num

theorem union (a b : Event Wire Tape) :
    chance (fun s z t => a s z t ∨ b s z t) ≤ chance a + chance b := by
  unfold chance probability
  rw [← Finset.expect_add_distrib]
  refine Finset.expect_le_expect fun s _ => ?_
  rw [← Finset.expect_add_distrib]
  refine Finset.expect_le_expect fun z _ => ?_
  rw [← Finset.expect_add_distrib]
  refine Finset.expect_le_expect fun t _ => ?_
  by_cases ha : a s z t <;> by_cases hb : b s z t <;> norm_num [ha, hb]

noncomputable def Format.advantage : ℝ := ∑ i, Uniform.advantage (f.report p) i

theorem Format.matrix : chance (f.hit p) = f.advantage p := by
  rw [Format.advantage, ← Uniform.shared_eq]
  refine Finset.expect_congr rfl fun s _ => ?_
  rw [← Finset.univ_product_univ, Finset.expect_product]
  refine Finset.expect_congr rfl fun _ _ => Finset.expect_congr rfl fun _ _ => ?_
  exact ite_congr rfl (fun _ => rfl) (fun _ => rfl)

theorem Format.knowledge [Nonempty Tape] (bounded : ∀ s z, (p s z).QueryBound queries) :
    chance (f.miss p) ≤ 1 / 2^35 + f.advantage p := by
  rw [← Format.matrix]
  refine (mono (f.reduce p)).trans ((union _ _).trans (add_le_add ?_ le_rfl))
  refine le_trans (b := 𝔼 _ : Supply, 𝔼 _ : Tape, (1 : ℝ) / 2^35) ?_ ?_
  · exact Finset.expect_le_expect fun s _ =>
      Finset.expect_le_expect fun z _ => f.skipped_le s (p s z) (bounded s z)
  · simp only [Finset.expect_const, Finset.univ_nonempty, le_refl]

end
end ProtogaLattice.Akita.W22

#audit_axioms ProtogaLattice.Akita.W22.Format.reduce
#audit_axioms ProtogaLattice.Akita.W22.mono
#audit_axioms ProtogaLattice.Akita.W22.union
#audit_axioms ProtogaLattice.Akita.W22.Format.matrix
#audit_axioms ProtogaLattice.Akita.W22.Format.knowledge
