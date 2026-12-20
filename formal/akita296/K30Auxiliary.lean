import K30Ten

set_option autoImplicit false
set_option maxRecDepth 16384
set_option maxHeartbeats 1000000
set_option synthInstance.maxSize 512

namespace ProtogaLattice.Akita.K30.Program

open Exec Exec.IVC.Lane.RecursiveFold
open Fresh24 Fresh24.Transaction Params
open scoped BigOperators
attribute [local instance] Circuit.fact_nonSquare_v1 fieldAlgebra quadratic

variable (a : Program)

theorem step_cap (c : Fin 3) :
    a.prior c + 1 ≤ (a.run c).plan.sMax * (a.run c).plan.n := by
  have checks := (a.checked c).checks
  refine (Nat.le_mul_of_pos_right _ (a.run c).slot).trans ?_
  rw [checks.stepCount]
  exact Nat.mul_le_mul_right _ checks.segmentsRange.2

theorem trace_limits (standard : a.Standard) :
    (∑ c, a.prior c) ≤ 121 ∧
    (∑ c, (a.checked c).claim.segments) ≤ 68 ∧
    (∑ c, ((1 + (a.run c).plan.sMax * 3) * ((a.run c).plan.n + 1))^2) ≤ 116873 := by
  obtain ⟨⟨x, first⟩, ⟨y, second⟩, third⟩ := standard
  have wasm (z : WasmSize) : z.geometry.sMax * z.geometry.n ≤ 30 ∧ z.geometry.sMax ≤ 30 ∧
      (1 + z.geometry.sMax * 3) * (z.geometry.n + 1) ≤ 182 := by cases z <;> decide +kernel
  refine ⟨?_, ?_, ?_⟩
  · have h0 := a.step_cap 0
    have h1 := a.step_cap 1
    have h2 := a.step_cap 2
    rw [first] at h0
    rw [second] at h1
    rw [third, interleaving_eq] at h2
    rw [Fin.sum_univ_three]
    have := (wasm x).1
    have := (wasm y).1
    dsimp at h2
    omega
  · refine (Finset.sum_le_sum fun c _ => (a.checked c).checks.segmentsRange.2).trans ?_
    change (∑ c, (a.run c).plan.sMax) ≤ 68
    rw [Fin.sum_univ_three, first, second, third]
    exact Nat.add_le_add (Nat.add_le_add (wasm x).2.1 (wasm y).2.1)
      (show interleaving.sMax ≤ 8 by decide +kernel)
  · rw [Fin.sum_univ_three, first, second, third]
    exact Nat.add_le_add (Nat.add_le_add (Nat.pow_le_pow_left (wasm x).2.2 2)
      (Nat.pow_le_pow_left (wasm y).2.2 2)) (show _ ≤ 225 ^ 2 by decide +kernel)

theorem limits (standard : a.Standard) (h : a.Headers) (w : a.Witnesses) :
    (∑ c, ((a.lane c).requests (w c)).length) ≤ 68 ∧
    (∑ c, ((a.lane c).candidates (h c) (w c) 0).length) ≤ 133 ∧
    (∑ c, ((a.lane c).memoryReport (w c) 0).chain.length ^ 2) ≤ 116873 := by
  obtain ⟨steps, segments, pairs⟩ := a.trace_limits standard
  refine ⟨?_, ?_, ?_⟩
  · simp only [Registration.requests_count, Fin.sum_univ_one]
    exact segments
  · refine (Finset.sum_le_sum fun c _ => (a.lane c).candidates_count (h c) (w c) 0).trans ?_
    rw [Finset.sum_add_distrib]
    exact Nat.add_le_add steps (show (∑ _ : Fin 3, (4 : ℕ)) ≤ 12 by simp)
  · refine le_trans (Finset.sum_le_sum fun c _ => Nat.pow_le_pow_left ?_ 2) pairs
    exact ((a.lane c).chain_count (w c) 0).trans (Nat.mul_le_mul_right _
      (Nat.add_le_add_left (Nat.mul_le_mul_right _ (a.checked c).checks.segmentsRange.2) 1))

end ProtogaLattice.Akita.K30.Program

#audit_axioms ProtogaLattice.Akita.K30.Program.step_cap
#audit_axioms ProtogaLattice.Akita.K30.Program.trace_limits
#audit_axioms ProtogaLattice.Akita.K30.Program.limits
