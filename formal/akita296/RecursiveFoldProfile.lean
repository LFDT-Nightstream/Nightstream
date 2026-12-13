import RecursiveFoldLimits

set_option autoImplicit false
set_option maxRecDepth 8192
set_option maxHeartbeats 1000000

namespace ProtogaLattice.Exec.IVC.Lane.RecursiveFold.Registration

open Exec.Memory Akita.Fresh24 Akita.Fresh24.Transaction Params
attribute [local instance] Circuit.fact_nonSquare_v1

variable {e : ℕ} (r : Registration e 3) (s : r.Submission) (w : r.Witnesses)

def Profile : Prop :=
  (∃ a : WasmSize, (r.run 0).plan.toGeometry = a.geometry) ∧
  (∃ b : WasmSize, (r.run 1).plan.toGeometry = b.geometry) ∧
  (r.run 2).plan.toGeometry = interleaving

theorem gates (profile : r.Profile) : r.Gates 145 := by
  obtain ⟨⟨a, first⟩, ⟨b, second⟩, third⟩ := profile
  intro c
  fin_cases c
  · erw [first]
    cases a <;> decide +kernel
  · erw [second]
    cases b <;> decide +kernel
  · erw [third]
    decide +kernel

private theorem step_cap (c : Fin 3) :
    r.prior c + 1 ≤ (r.run c).plan.sMax * (r.run c).plan.n := by
  have checks := (r.checked c).checks
  refine (Nat.le_mul_of_pos_right _ (r.run c).slot).trans ?_
  rw [checks.stepCount]
  exact Nat.mul_le_mul_right _ checks.segmentsRange.2

private theorem chain_cap (c : Fin 3) :
    (r.memoryReport w c).chain.length ≤ (1 + (r.run c).plan.sMax * 3) * ((r.run c).plan.n + 1) :=
  (r.chain_count w c).trans (Nat.mul_le_mul_right _ (Nat.add_le_add_left
    (Nat.mul_le_mul_right _ (r.checked c).checks.segmentsRange.2) 1))

theorem profile_limits (profile : r.Profile) :
    r.total ≤ 121 ∧ r.packets + 1 ≤ 5 ∧ (r.requests w).length ≤ 68 ∧
      ((List.finRange 3).flatMap (r.candidates s w)).length ≤ 133 ∧
      (∑ c, (r.memoryReport w c).chain.length ^ 2) ≤ 116873 := by
  obtain ⟨⟨a, first⟩, ⟨b, second⟩, third⟩ := profile
  have wasm (z : WasmSize) : z.geometry.sMax * z.geometry.n ≤ 30 ∧ z.geometry.sMax ≤ 30 ∧
      (1 + z.geometry.sMax * 3) * (z.geometry.n + 1) ≤ 182 := by cases z <;> decide +kernel
  have count : r.total ≤ 121 := by
    have h0 := r.step_cap 0
    have h1 := r.step_cap 1
    have h2 := r.step_cap 2
    rw [first] at h0
    rw [second] at h1
    rw [third, interleaving_eq] at h2
    rw [total, Fin.sum_univ_three]
    have := (wasm a).1
    have := (wasm b).1
    dsimp at h2
    omega
  refine ⟨count, by unfold packets; omega, ?_, ?_, ?_⟩
  · rw [r.requests_count]
    refine (Finset.sum_le_sum fun c _ => (r.checked c).checks.segmentsRange.2).trans ?_
    change (∑ c, (r.run c).plan.sMax) ≤ 68
    rw [Fin.sum_univ_three, first, second, third]
    exact Nat.add_le_add (Nat.add_le_add (wasm a).2.1 (wasm b).2.1) (show interleaving.sMax ≤ 8 by decide +kernel)
  · simp only [List.length_flatMap, List.finRange, List.map_ofFn, Function.comp_def, List.sum_ofFn]
    refine (Finset.sum_le_sum fun c _ => r.candidates_count s w c).trans ?_
    rw [Finset.sum_add_distrib]
    exact Nat.add_le_add count (show (∑ _ : Fin 3, (4 : ℕ)) ≤ 12 by simp)
  · refine (Finset.sum_le_sum fun c _ => Nat.pow_le_pow_left (r.chain_cap w c) 2).trans ?_
    rw [Fin.sum_univ_three, first, second, third]
    exact Nat.add_le_add (Nat.add_le_add (Nat.pow_le_pow_left (wasm a).2.2 2)
      (Nat.pow_le_pow_left (wasm b).2.2 2)) (show _ ≤ 225 ^ 2 by decide +kernel)

end ProtogaLattice.Exec.IVC.Lane.RecursiveFold.Registration

#audit_axioms ProtogaLattice.Exec.IVC.Lane.RecursiveFold.Registration.gates
#audit_axioms ProtogaLattice.Exec.IVC.Lane.RecursiveFold.Registration.profile_limits
