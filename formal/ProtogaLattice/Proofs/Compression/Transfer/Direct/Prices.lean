import ProtogaLattice.Proofs.Compression.Transfer.SuccessCurve

/-! # The ten-bit budget with table recovery charged to each report -/

namespace ProtogaLattice.Exec.IVC.Lane.BatchHistory

open AkitaCheckpoint InteractiveGame.Checkpoint
set_option maxRecDepth 4096

def jointFold (Q t : ℕ) : SolverCost :=
  ⟨(replayFold Q t).fixed + (replayAkita Q t).fixed,0⟩

def jointAkita (Q t : ℕ) : SolverCost :=
  ⟨2 * (replayAkita Q t).fixed,0⟩

theorem direct_ten_budget {k : ℕ} (limit : k ≤ 32) :
    successBound k (2^21) (2^34) 137 118
      (jointFold (2^21) (2^34)) (jointAkita (2^21) (2^34)) (2^22) < 1/2^10 := by
  norm_num [successBound,fixedLoss,slope,sharedLoss,adaptiveRate,Adaptive.lossBound,
    Params.v1Modulus_eq,jointFold,jointAkita,replayFold,replayAkita,foldWork,bindingWork]
  have le : (k : ℝ) ≤ 32 := by exact_mod_cast limit
  linarith only [le]

end ProtogaLattice.Exec.IVC.Lane.BatchHistory
