import ProtogaLattice.Proofs.History.Checkpoint.Sampling.SiteLaw

/-! # Exact bit-tape multiplicity for the unused-word sampler -/

namespace ProtogaLattice.Exec.IVC.CheckpointCoinWeight
open InteractiveGame CheckpointUnusedSampler CheckpointBlockFamily CheckpointPermutation Finset Fintype
open scoped BigOperators Classical

def copies {m : ℕ} (width : ℕ) (i : Fin m) :=
  2^width / m + if i.val < 2^width % m then 1 else 0

theorem mod_mass {m : ℕ} (room : 0 < m) (width : ℕ) (good : Fin m → Bool) :
    (𝔼 bits : Fin width → Bool, if good (modSample room width bits) then (1:ℝ) else 0) =
      ((∑ i ∈ univ.filter (fun i => good i), copies width i : ℕ) : ℝ) / 2^width := by
  rw [Fintype.expect_eq_sum_div_card]
  simp only [Fintype.card_fun,Fintype.card_bool,Fintype.card_fin,Nat.cast_pow,Nat.cast_ofNat]
  congr 1
  rw [←sum_fiberwise univ (modSample room width) (fun b => if good (modSample room width b) then (1:ℝ) else 0)]
  conv_rhs => rw [sum_filter,Nat.cast_sum]
  apply Finset.sum_congr rfl
  intro i _
  rw [Finset.sum_congr rfl (fun b hb => by rw [(mem_filter.mp hb).2]),sum_const,nsmul_eq_mul]
  have eqn := modSample_fiber room width i
  rw [Nat.card_eq_fintype_card,Fintype.card_subtype] at eqn
  change _ = copies width i at eqn
  rw [eqn]
  cases good i <;> simp

def tickets (b : Block) (h : List (Block × Block)) (slack : ℕ) (good : ↥(available b h) → Bool) : ℕ :=
  let plan := samplerPlan b h
  let word := plan.2.trans (availableEquiv b h)
  ∑ i ∈ univ.filter (fun i => good (word i)), copies (drawWidth b h slack) i

theorem draw_mass (b : Block) (h : List (Block × Block)) (room : h.length < Params.v1Modulus^5)
    (slack : ℕ) (good : ↥(available b h) → Bool) :
    (𝔼 bits, if good (draw b h room slack bits) then (1:ℝ) else 0) =
      (tickets b h slack good : ℝ) / 2^(drawWidth b h slack) :=
  mod_mass (plan_positive b h room) (drawWidth b h slack) (fun i => good (availableEquiv b h ((samplerPlan b h).2 i)))

end ProtogaLattice.Exec.IVC.CheckpointCoinWeight
