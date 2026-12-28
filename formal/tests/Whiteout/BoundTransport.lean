import tests.Whiteout.BoundPolicy

/-! # Response bounds for the registered create transport -/

namespace Whiteout.BoundTransport
open Whiteout.Native Finset
local notation "Q" => ProtogaLattice.Params.v1Modulus
noncomputable section

run_cmd do
  let ns := Lean.mkPrivateNameCore `tests.Whiteout.BindingPCS `Whiteout.BindingPCS
  Lean.Elab.Command.modifyScope fun s => { s with openDecls := .simple ns [] :: s.openDecls }

run_cmd do
  let ns := Lean.mkPrivateNameCore `tests.Whiteout.BoundPolicy `Whiteout.BoundPolicy
  Lean.Elab.Command.modifyScope fun s => { s with openDecls := .simple ns [] :: s.openDecls }

run_cmd do
  let ns := Lean.mkPrivateNameCore `tests.Whiteout.SetupLayout `Whiteout.SetupLayout
  Lean.Elab.Command.modifyScope fun s => { s with openDecls := .simple ns [] :: s.openDecls }

-- akita-zk-common/src/pad_commit/setup.rs, plan_for_residual and nonzero_digit_bound.
private def outerCells := 15 * 5 * 256 * 16

private def padDigits := (816 + 64 - 1) * 32

private def responseLength :=
  let regularCols := ((816 - operands.length) * 32 + 255) / 256
  let maskCols := 64 * 32 / 256
  15 * 256 * 256 + outerCells + 81 * 256 +
    (regularCols + operands.length * maskCols + maskCols + 89) * 256

-- akita-params/src/zk/l2_plan.rs, solve_for_dimension with CommittedLayout.
private def witnessSq :=
  live (shape 2) * 4^2 + outerCells * 8^2 + (81 * 256 + padDigits + 89 * 256) * 8^2

-- akita-params/src/zk/transport.rs, ceil_sqrt_u32, gaussian_width, z_l2_sq_bound and z_linf_bound.
private def ceilSqrt (n : ℕ) :=
  let k := Nat.sqrt n
  k + if k * k = n then 0 else 1

private def sigma := ceilSqrt (witnessSq * 16)

private def zL2Sq :=
  sigma^2 * (responseLength + 2 * Nat.sqrt (89 * responseLength) + 180)

private def zLinf :=
  let log2n := 1 + Nat.size (responseLength - 1)
  ceilSqrt ((sigma^2 * 355 * (40 + log2n) + 255) / 256)

private theorem geometry_eq :
    responseLength = 1410304 ∧ responseLength = 64 * Native.slices ∧ witnessSq = 39866368 := by
  decide

private theorem sigma_eq : sigma = 25256 := by
  rw [sigma,geometry_eq.2.2]
  have floor : Nat.sqrt (39866368 * 16) = 25255 := (Nat.eq_sqrt.mpr (by decide)).symm
  unfold ceilSqrt
  rw [floor]
  decide

private theorem z_l2_sq_bound : zL2Sq = 913991147879040 := by
  have floor : Nat.sqrt (89 * 1410304) = 11203 := (Nat.eq_sqrt.mpr (by decide)).symm
  rw [zL2Sq,sigma_eq,geometry_eq.1,floor]
  decide

private theorem z_linf_bound : zLinf = 234183 := by
  unfold zLinf
  rw [sigma_eq,geometry_eq.1]
  change ceilSqrt 54841486123 = 234183
  have floor : Nat.sqrt 54841486123 = 234182 := (Nat.eq_sqrt.mpr (by decide)).symm
  unfold ceilSqrt
  rw [floor]
  decide

-- akita-params/src/zk/l2_plan.rs, ResponseBounds::new.
private theorem transport_ranges :
    1 ≤ responseLength ∧ responseLength ≤ 2^27 ∧ witnessSq * 16 < 2^128 ∧
    1 ≤ sigma ∧ sigma ≤ 2^20 - 1 ∧ zL2Sq < Q ∧ Q < 2^128 ∧
    sigma^2 * 355 * (40 + (1 + Nat.size (responseLength - 1))) < 2^128 ∧ zLinf < 2^31 := by
  rw [z_l2_sq_bound,z_linf_bound,sigma_eq,geometry_eq.1,geometry_eq.2.2]
  decide

private theorem policy_radius : policy.H = Real.sqrt (zL2Sq : ℝ) := by
  rw [z_l2_sq_bound,Nat.cast_ofNat]
  rfl

-- akita-params/src/zk/transport.rs, WEAK_OPENING_FACTOR.
private theorem weak_opening_factor : 8 * 192 = 4 * policy.G := by
  change (8:ℝ) * 192 = 4 * 384
  norm_num

private theorem no_wrap (t : ℕ → ℤ) (cap : ∀ j, j < 2^21 → (t j).natAbs ≤ zLinf) :
    Completion.squaredLength t < Q := by
  have total := sum_le_card_nsmul (range (2^21)) (fun j => (t j).natAbs^2)
    (zLinf^2) (fun j hj => Nat.pow_le_pow_left (cap j (mem_range.mp hj)) 2)
  apply total.trans_lt
  rw [card_range,smul_eq_mul,z_linf_bound]
  decide

variable (z : Fin 1410304 → ℤ) (a : Fin 1666944 → ℤ)

private theorem signed_no_wrap (cap : ∀ i, (z i).natAbs ≤ 234183) :
    Completion.squaredLength (Sources.digits (signedSources z a)) < Q := by
  rw [(signed_columns z a (fun i => (cap i).trans (by decide))).1]
  apply no_wrap
  intro j _
  rw [z_linf_bound]
  change (if h : j < 1410304 then z ⟨j,h⟩ else (0 : ℤ)).natAbs ≤ 234183
  split
  · exact cap _
  · decide

private theorem signed_size :
    policy.size (responseVector (Sources.digits (signedSources z a))) ≤
      Real.sqrt (Completion.squaredLength (Sources.digits (signedSources z a)) : ℝ) :=
  response_size _

private theorem signed_radius {w : Completion.Columns} {p : Opening.Payload}
    (cap : ∀ i, (z i).natAbs ≤ 234183) (valid : Opening.Valid p)
    (represents : ∀ j, j < 2^21 → w.z j = (Sources.digits (signedSources z a) j : ℤ))
    (eq : Completion.dot w.z w.z = Completion.reportedNorm p) :
    policy.size (responseVector (Sources.digits (signedSources z a))) ≤ policy.H := by
  have h := (Completion.exact_norm valid ⟨represents,signed_no_wrap z a cap⟩ eq).2
  rw [policy_radius,z_l2_sq_bound]
  exact (signed_size z a).trans (Real.sqrt_le_sqrt (Nat.cast_le.mpr h))

end
end Whiteout.BoundTransport
