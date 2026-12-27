import tests.Whiteout.LinearTensor

/-! # Contraction of native pad columns, slots and lanes -/

namespace Whiteout.LinearPad

open ProtogaLattice.Exec ProtogaLattice.Exec.IVC.Lane CompressedArgument
open ProtogaLattice.Compression.Lib ProtogaLattice.Math Whiteout.Native Whiteout.FiatShamir
attribute [local instance] Circuit.fact_nonSquare_v1 baseModule
local notation "Q" => ProtogaLattice.Params.v1Modulus
noncomputable section

run_cmd do
  let ns := Lean.mkPrivateNameCore `tests.Whiteout.Authentication `Whiteout.Auth
  Lean.Elab.Command.modifyScope fun s => { s with openDecls := .simple ns [] :: s.openDecls }

run_cmd do
  let ns := Lean.mkPrivateNameCore `tests.Whiteout.LinearTensor `Whiteout.Tensor
  Lean.Elab.Command.modifyScope fun s => { s with openDecls := .simple ns [] :: s.openDecls }

open Finset

-- crates/akita-zk-common/src/completion/weights.rs, PadAdjoint::new.
private def column (p : List E) (c : ℕ) : E :=
  if c * 4 < slices then eqAt (p.drop 8) c else 0

private def slot (p : List E) (r : ℕ) : E := eqAt (p.take 2) r

private def lanes (p : List E) : ExtRing :=
  (Nega.cf E 64).symm fun t => eqAt ((p.drop 2).take 6) t.val

private theorem position_eq (p : List E) (c r : ℕ) (hr : r < 4) (t : Fin 64) :
    eqAt p (Cut.position 4 c r t.val) =
      eqAt (p.drop 8) c * slot p r * eqAt ((p.drop 2).take 6) t.val := by
  rw [Cut.position_parts, ← ProtogaLattice.Compression.Verifier.eqAt_split 2,
    show (2 : ℕ)^2 = 4 by decide, Nat.add_mul_mod_self_left, Nat.mod_eq_of_lt hr,
    Nat.add_mul_div_left _ _ (by decide), Nat.div_eq_of_lt hr, zero_add,
    ← ProtogaLattice.Compression.Verifier.eqAt_split 6 (p.drop 2),
    show (2 : ℕ)^6 = 64 by decide, Nat.add_mul_mod_self_left, Nat.mod_eq_of_lt t.isLt,
    Nat.add_mul_div_left _ _ (by decide), Nat.div_eq_of_lt t.isLt, zero_add, List.drop_drop, slot]
  change _ * (_ * eqAt (p.drop 8) c) = _
  ring

private theorem block_eq (p : List E) (c r : ℕ) (hr : r < 4) :
    ∑ k, basis k • (block (c * 4 + r) (0, zPoint p k)) =
      (column p c * slot p r) • lanes p := by
  by_cases h : c * 4 < slices
  · have live : c * 4 + r < slices := by unfold slices at *; omega
    apply (Nega.cf E 64).injective
    funext t
    have addr : physical ⟨c * 4 + r, live⟩ t = Cut.position 4 c r t.val := by
      unfold physical
      rw [show (c * 4 + r) / 4 = c by omega, show (c * 4 + r) % 4 = r by omega]
    rw [map_sum, Finset.sum_apply]
    simp only [map_smul, Pi.smul_apply, smul_eq_mul, block,
      LinearMap.coe_mk, AddHom.coe_mk, dite_eq_left live, cf_baseMap, zPoint,
      LinearEquiv.apply_symm_apply, component, restore, addr, column, ite_eq_left h, lanes]
    exact position_eq p c r hr t
  · have dead : ¬ c * 4 + r < slices := by omega
    simp [block, dead, column, h]

private theorem scaled_block (p : List E) (c r : ℕ) (hr : r < 4) (a : ExtRing) :
    ∑ k, basis k • (a * block (c * 4 + r) (0, zPoint p k)) =
      (column p c * slot p r) • (a * lanes p) := by
  simp only [← mul_smul_comm, ← mul_sum, block_eq p c r hr]

-- crates/akita-zk-common/src/completion/weights.rs, PadAdjoint::scalar_radix.
private def scalarColumn (p : List E) (c : Fin 8) : E :=
  ∑ r : Fin 4, radix (finProdFinEquiv (c, r)) * slot p r.val

private def scalarRadix (p : List E) (i : ℕ) : E :=
  ∑ c : Fin 8, column p (padStart / 256 + 99 + i * 8 + c.val) * scalarColumn p c

private def scalarPad (p : List E) (i : ℕ) : ExtRing :=
  scalarRadix p i • lanes p

private theorem scalarPad_eq (p : List E) (i : ℕ) :
    scalarPad p i = ∑ k, basis k • (packed 99 i (n := slices) (0, zPoint p k)) := by
  simp only [packed, LinearMap.sum_apply, times_apply, smul_sum]
  rw [sum_comm (s := (univ : Finset (Fin 2))),
    ← Equiv.sum_comp (finProdFinEquiv : Fin 8 × Fin 4 ≃ Fin 32), Fintype.sum_prod_type]
  simp only [scalarPad, scalarRadix, scalarColumn, mul_sum, sum_smul]
  refine sum_congr rfl fun c _ => sum_congr rfl fun r _ => ?_
  have addr : sliceOf 99 i (finProdFinEquiv (c, r)) =
      (padStart / 256 + 99 + i * 8 + c.val) * 4 + r.val := by
    change padStart / 64 + 99 * 4 + i * 32 + (r.val + 4 * c.val) = _
    unfold padStart
    omega
  rw [addr, scaled_block _ _ _ r.isLt, scalar, ← Algebra.smul_def, smul_smul]
  congr 1
  ring

-- crates/akita-zk-common/src/completion/weights.rs, PadAdjoint::eval_terms.
private def regularWeight (p : List E) (s : ℕ) : ExtRing :=
  ∑ h : Fin 32, let j := s * 32 + h.val
    (radix h * slot p (j % 4)) • (negaTwR (axis (coordinate j)) * lanes p)

private def regularPad (p : List E) (i : ℕ) : ExtRing :=
  column p (padStart / 256 + i / 8) • regularWeight p (i % 8)

private theorem regularPad_eq (p : List E) (i : ℕ) :
    regularPad p i = ∑ k, basis k • (regular i (n := slices) (0, zPoint p k)) := by
  simp only [regular, LinearMap.sum_apply, times_apply, smul_sum]
  rw [sum_comm (s := (univ : Finset (Fin 2))), regularPad, regularWeight, smul_sum]
  refine sum_congr rfl fun h _ => ?_
  let j := i % 8 * 32 + h.val
  have addr : sliceIndex (regularIndex i h) = (padStart / 256 + i / 8) * 4 + j % 4 := by
    rw [(regular_location i h).1]
    unfold j padStart
    omega
  have coord : coordinate (regularIndex i h) = coordinate j := by
    rw [Fin.ext_iff, (regular_location i h).2]
    change _ = j / 4 % 64
    unfold j
    omega
  rw [addr, coord]
  simp only [scale, LinearMap.coe_mk, AddHom.coe_mk, ← mul_assoc]
  rw [scaled_block _ _ _ (Nat.mod_lt j (by decide)), mul_assoc (scalar _), scalar,
    ← Algebra.smul_def, smul_smul, smul_smul]
  congr 1
  ring

private def laneDot (p : List E) (weights : Fin 64 → E) : E :=
  ∑ t, eqAt ((p.drop 2).take 6) t.val * weights t

private theorem scalarPad_ct (p : List E) (i : ℕ) (weights : Fin 64 → E) :
    ct (negaTwR weights * scalarPad p i) = laneDot p weights * scalarRadix p i := by
  rw [scalarPad, mul_smul_comm, map_smul, smul_eq_mul, ct_dot, mul_comm, laneDot]
  refine congrArg (· * scalarRadix p i) (sum_congr rfl fun t _ => ?_)
  change weights t * Nega.cf E 64 (lanes p) t = _
  rw [lanes, LinearEquiv.apply_symm_apply, mul_comm]

private def padWeight (p : List E) (s : ℕ) (weights : Fin 64 → E) : E :=
  let rotated := lanes p * negaTwR weights
  ∑ h : Fin 32, let j := s * 32 + h.val
    radix h * (slot p (j % 4) * coeff (coordinate j) rotated)

private theorem regularPad_ct (p : List E) (i : ℕ) (weights : Fin 64 → E) :
    ct (negaTwR weights * regularPad p i) =
      column p (padStart / 256 + i / 8) * padWeight p (i % 8) weights := by
  rw [regularPad, mul_smul_comm, map_smul, smul_eq_mul, regularWeight, mul_sum, map_sum]
  refine congrArg (column p (padStart / 256 + i / 8) * ·) ?_
  unfold padWeight
  refine sum_congr rfl fun h _ => ?_
  dsimp only
  rw [mul_smul_comm, map_smul, smul_eq_mul, mul_assoc (radix h), ← ct_axis]
  rw [mul_left_comm (negaTwR weights), mul_comm (negaTwR weights)]

end
end Whiteout.LinearPad
