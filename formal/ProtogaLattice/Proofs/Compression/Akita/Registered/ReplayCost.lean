import ProtogaLattice.Proofs.Compression.Akita.Registered.CheckpointCost

/-! # Execution counts and full-replay budgets under Akita's checkpoint hypotheses

For compression, Akita (ePrint 2026/1983), Theorem 10.17 and Remark 10.50,
equations (160) and (216), include attached work under the checkpoint hypotheses.
For folding, `InteractiveGame.Checkpoint.Adaptive.executions` gives 3Q+4 in its
ideal table model under the query, row, final-key, check, binding and visit conditions.
The registered work theorem assumes that budget separately at each predecessor. -/

namespace ProtogaLattice.Exec.IVC.Lane.AkitaCheckpoint

def calls (K Q : ℕ) := K + (Q+1)*(K-1)

def bindingWork (K Q perRun : ℕ) := (Q+3)*K*perRun

def foldWork (Q perRun : ℕ) := 63*(3*Q+4)*perRun

theorem grow (K Q perRun : ℕ) :
    calls K Q * perRun ≤ (Q+2)*K*perRun ∧ (Q+2)*K*perRun ≤ bindingWork K Q perRun := by
  constructor
  · apply Nat.mul_le_mul_right
    unfold calls
    calc K + (Q+1)*(K-1) ≤ K + (Q+1)*K := by gcongr; omega
      _ = _ := by ring
  · unfold bindingWork
    gcongr
    omega

theorem fold_scale {b : ℕ} (large : 10 ≤ b) :
    2^(2*b+7) < foldWork (2^b) (2^b) ∧ foldWork (2^b) (2^b) < 2^(2*b+8) := by
  have q : 1024 ≤ 2^b := Nat.pow_le_pow_right (by decide : 0 < 2) large
  rw [two_mul, pow_add _ (b+b), pow_add _ (b+b), pow_add _ b b]
  unfold foldWork
  constructor
  · calc 2^b * 2^b * 2^7 = 128 * 2^b * 2^b := by ring
      _ < _ := Nat.mul_lt_mul_of_pos_right (by omega) (by positivity)
  · calc _ < 256 * 2^b * 2^b := Nat.mul_lt_mul_of_pos_right (by omega) (by positivity)
      _ = _ := by ring

theorem replay_scale {b K : ℕ} (large : 10 ≤ b)
    (lo : 362308310138880 ≤ K) (hi : K ≤ 1879013896224768) :
    2^(2*b+48) < calls K (2^b) * 2^b ∧
    calls K (2^b) * 2^b ≤ bindingWork K (2^b) (2^b) ∧
    bindingWork K (2^b) (2^b) < 2^(2*b+51) := by
  have q : 1024 ≤ 2^b := Nat.pow_le_pow_right (by decide : 0 < 2) large
  rw [two_mul, pow_add _ (b+b), pow_add _ (b+b), pow_add _ b b]
  obtain ⟨cost,limit⟩ := grow K (2^b) (2^b)
  refine ⟨?_,cost.trans limit,?_⟩
  · calc 2^b * 2^b * 2^48 = 2^b * 2^48 * 2^b := by ring
      _ < _ := by
        apply Nat.mul_lt_mul_of_pos_right _ (by positivity)
        unfold calls
        have step : 2^b * 2^48 ≤ (2^b + 1)*(K-1) := Nat.mul_le_mul (by omega) (by omega)
        omega
  · calc bindingWork K (2^b) (2^b)
        ≤ (2^b+3)*1879013896224768*2^b := by unfold bindingWork; gcongr
      _ < 2^b * 2^51 * 2^b := Nat.mul_lt_mul_of_pos_right (by omega) (by positivity)
      _ = _ := by ring

theorem schedule_scale (row : ℕ × ℕ) (selected : row ∈ CompressedSchedule.rows)
    {b : ℕ} (large : 10 ≤ b) :
    ∃ K, treeAt row = some K ∧
      2^(2*b+48) < calls K (2^b) * 2^b ∧
      calls K (2^b) * 2^b ≤ bindingWork K (2^b) (2^b) ∧
      bindingWork K (2^b) (2^b) < 2^(2*b+51) := by
  obtain ⟨K,eq,lo,hi⟩ := supported row selected
  exact ⟨K,eq,replay_scale large lo hi⟩

end ProtogaLattice.Exec.IVC.Lane.AkitaCheckpoint
