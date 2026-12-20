import ProtogaLattice.Proofs.Compression.Transfer.SeededCheckpoint

/-! # Accumulated loss for false histories in one compressed batch -/

namespace ProtogaLattice.Exec.IVC.Lane.BatchHistory
open Finset ProtogaLattice.Math ProtogaLattice.Relations ProtogaLattice.Protocols
  ProtogaLattice.Protocols.IVC ProtogaLattice.Compression ProtogaLattice.Compression.Game
  ProtogaLattice.Compression.Verifier ProtogaLattice.Exec.Compress
  ProtogaLattice.Exec.Compress.Lane ProtogaLattice.Exec.Circuit
  ProtogaLattice.Exec.IVC.AdaptiveFoldGame SeededCheckpointTransfer
open scoped BigOperators Classical
attribute [local instance] fact_nonSquare_v1
set_option maxRecDepth 4096

variable {Ω : Type} [Fintype Ω]

theorem union {k : ℕ} (E : Fin k → Ω → Prop) :
    chance (fun r => ∃ c, E c r) ≤ ∑ c, chance (E c) := by
  unfold chance
  rw [← expect_sum_comm]
  refine expect_le_expect fun r _ => ?_
  split
  next hit =>
    obtain ⟨c,hc⟩ := hit
    exact le_trans (le_of_eq (ite_eq_left (e := (0:ℝ)) hc).symm)
      (single_le_sum (f := fun i => if E i r then (1:ℝ) else 0)
        (fun _ _ => by split <;> norm_num) (mem_univ c))
  · exact sum_nonneg fun _ _ => by split <;> norm_num

theorem terminal {u v : ℝ} (H K : Ω → Prop) (hash : chance H ≤ u) (sis : chance K ≤ v) :
    (((univ.filter fun r => H r ∨ K r).card : ℝ) / Fintype.card Ω) ≤ u+v := by
  have drop : chance (fun r => H r ∨ K r) ≤ chance H + chance K := by
    unfold chance
    rw [← expect_add_distrib]
    refine expect_le_expect fun r _ => ?_
    by_cases h : H r <;> by_cases k : K r <;> norm_num [h,k]
  have freq (f : Ω → Prop) [DecidablePred f] : chance f =
      ((univ.filter f).card : ℝ) / Fintype.card Ω := by
    rw [chance,Fintype.expect_eq_sum_div_card]
    congr 1
    rw [← Finset.sum_boole]
    refine sum_congr rfl fun i _ => ?_
    by_cases h : f i <;> simp [h]
  rw [freq] at drop
  exact drop.trans (add_le_add hash sis)

noncomputable def laneLoss (Q : ℕ) (fold miss digest cap msis hash kernel : ℝ) :=
  63 * fold + Q * (1/2^120) + (miss + digest + cap + msis) + (hash + kernel)

theorem whole {k : ℕ} (E : Fin k → Ω → Prop) {bound : ℝ}
    (each : ∀ c, chance (E c) ≤ bound) :
    chance (fun r => ∃ c, E c r) ≤ k * bound := by
  have total := (union E).trans (sum_le_sum fun c _ => each c)
  rwa [sum_const,card_univ,Fintype.card_fin,nsmul_eq_mul] at total

noncomputable def foldRate (w : ℕ) : ℝ := (w+1)/2^23
noncomputable def eventRate (w : ℕ) : ℝ := (w+1)/2^20
noncomputable def ceiling (w : ℕ) : ℝ := (111*(w+1)+8)/2^18

theorem curve {k Q : ℕ} (runs : k ≤ 32) (queries : Q ≤ 2^100) (w : ℕ) :
    k * laneLoss Q (foldRate w) (eventRate w) (eventRate w) (eventRate w)
      (eventRate w) (eventRate w) (eventRate w) ≤ ceiling w := by
  have h : (Q:ℝ) ≤ 2^100 := by exact_mod_cast queries
  have n : (k:ℝ) ≤ 32 := by exact_mod_cast runs
  unfold laneLoss foldRate eventRate ceiling
  apply le_trans (mul_le_mul_of_nonneg_right n (by positivity))
  linarith

theorem ten {w : ℕ} (small : w < 2^10) : ceiling w < 1/2 := by
  have h : (w:ℝ) ≤ 1023 := by exact_mod_cast (show w ≤ 1023 by omega)
  unfold ceiling
  linarith

theorem inverse {w : ℕ} {success : ℝ} (le : success ≤ ceiling w) :
    (2^18*success - 119)/111 ≤ (w:ℝ) := by
  unfold ceiling at le
  linarith

end ProtogaLattice.Exec.IVC.Lane.BatchHistory
