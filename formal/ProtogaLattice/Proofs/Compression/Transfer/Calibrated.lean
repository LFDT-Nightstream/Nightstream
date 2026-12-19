import ProtogaLattice.Proofs.Compression.Transfer.CutoffRange

/-! # Conditional numerical thresholds for the same false-history experiment -/

namespace ProtogaLattice.Exec.IVC.Lane.BatchHistory

open AkitaCheckpoint InteractiveGame.Checkpoint CutoffRange
set_option maxRecDepth 4096

theorem harder_opening {a b : ℕ} (h : a ≤ b)
    (k Q H hf : ℕ) (fold : SolverCost) (openingWork : ℕ) (u : ℝ) :
    successBound k Q H hf b fold ⟨openingWork,0⟩ u ≤
    successBound k Q H hf a fold ⟨openingWork,0⟩ u := by
  simp only [successBound,fixedLoss,slope,sharedLoss,Nat.cast_zero,zero_div]
  gcongr
  norm_num

theorem small_impossible (H : ℕ) :
    (1:ℝ)/2^10 ≤ successBound 32 H H 137 127 (replayFold H (2^32)) (replayAkita H (2^32)) (2^22) := by
  rw [full]
  apply impossible
  · unfold queryPrice
    positivity
  · norm_num [queryPrice,fixedLoss,sharedLoss,adaptiveRate,Adaptive.lossBound,Params.v1Modulus_eq,
      replayFold,replayAkita,foldWork,bindingWork]

theorem small_range (H : ℕ) :
    successBound 32 H H 137 128 (replayFold H (2^32)) (replayAkita H (2^32)) (2^22) < 1/2^10 ↔
      9385652786 ≤ H ∧ H ≤ 18842781519 := by
  rw [full]
  apply interval
  · unfold queryPrice
    positivity
  all_goals norm_num [loss,queryPrice,fixedLoss,sharedLoss,adaptiveRate,Adaptive.lossBound,
    Params.v1Modulus_eq,replayFold,replayAkita,foldWork,bindingWork]

theorem small_exponent (ha : ℕ) :
    (∃ H, successBound 32 H H 137 ha (replayFold H (2^32)) (replayAkita H (2^32)) (2^22) < 1/2^10) ↔
      128 ≤ ha := by
  constructor
  · rintro ⟨H,hit⟩
    by_contra! below
    have step := harder_opening (show ha ≤ 127 by omega) 32 H H 137
      (replayFold H (2^32)) (replayAkita H (2^32)).fixed (2^22)
    exact (not_lt_of_ge (small_impossible H)) (step.trans_lt hit)
  · intro h
    have step := harder_opening h 32 (2^34) (2^34) 137
      (replayFold (2^34) (2^32)) (replayAkita (2^34) (2^32)).fixed (2^22)
    exact ⟨2^34,step.trans_lt ((small_range (2^34)).mpr (by decide))⟩

theorem small_queries :
    successBound 32 (2^24) (2^34) 137 118
      (replayFold (2^24) (2^32)) (replayAkita (2^24) (2^32)) (2^22) < 1/2^10 := by
  norm_num [successBound,fixedLoss,slope,sharedLoss,adaptiveRate,Adaptive.lossBound,
    Params.v1Modulus_eq,replayFold,replayAkita,foldWork,bindingWork]

theorem small_half :
    successBound 32 (2^29) (2^29) 137 118
      (replayFold (2^29) (2^32)) (replayAkita (2^29) (2^32)) (2^22) < 1/2^5 := by
  norm_num [successBound,fixedLoss,slope,sharedLoss,adaptiveRate,Adaptive.lossBound,
    Params.v1Modulus_eq,replayFold,replayAkita,foldWork,bindingWork]

theorem forty_impossible (H : ℕ) :
    (1:ℝ)/2^10 ≤ successBound 32 H H 137 190 (replayFold H (2^64)) (replayAkita H (2^64)) (2^40) := by
  rw [full]
  apply impossible
  · unfold queryPrice
    positivity
  · norm_num [queryPrice,fixedLoss,sharedLoss,adaptiveRate,Adaptive.lossBound,Params.v1Modulus_eq,
      replayFold,replayAkita,foldWork,bindingWork]

theorem forty_half :
    successBound 32 (2^50) (2^50) 137 190
      (replayFold (2^50) (2^64)) (replayAkita (2^50) (2^64)) (2^40) < 1/2^8 := by
  norm_num [successBound,fixedLoss,slope,sharedLoss,adaptiveRate,Adaptive.lossBound,
    Params.v1Modulus_eq,replayFold,replayAkita,foldWork,bindingWork]

theorem hundred_impossible (H : ℕ) :
    1 ≤ successBound 32 H H 177 214 (replayFold H (2^100)) (replayAkita H (2^100)) (2^100) := by
  rw [full]
  apply impossible
  · unfold queryPrice
    positivity
  · norm_num [queryPrice,fixedLoss,sharedLoss,adaptiveRate,Adaptive.lossBound,Params.v1Modulus_eq,
      replayFold,replayAkita,foldWork,bindingWork]

theorem hundred_linear :
    successBound 32 (2^106) (2^106) 137 118 ⟨0,2^29⟩ ⟨0,2^15⟩ (2^100) < 28/100 := by
  norm_num [successBound,fixedLoss,slope,sharedLoss,adaptiveRate,Adaptive.lossBound,Params.v1Modulus_eq]

theorem fast_opening {a b : ℕ} (h : a ≤ b)
    (k Q H hf ha : ℕ) (fold : SolverCost) {u : ℝ} (positive : 0 ≤ u) :
    successBound k Q H hf ha fold ⟨0,a⟩ u ≤ successBound k Q H hf ha fold ⟨0,b⟩ u := by
  simp only [successBound,fixedLoss,slope]
  gcongr

theorem hundred_maximum (a : ℕ) :
    (∃ H, successBound 32 H H 137 107 ⟨0,2^29⟩ ⟨0,a⟩ (2^100) < 1/2) ↔ a ≤ 44 := by
  constructor
  · rintro ⟨H,hit⟩
    by_contra! more
    have step := fast_opening (show 45 ≤ a by omega) 32 H H 137 107 ⟨0,2^29⟩ (by positivity : (0:ℝ) ≤ 2^100)
    have nope : (1:ℝ)/2 ≤ successBound 32 H H 137 107 ⟨0,2^29⟩ ⟨0,45⟩ (2^100) := by
      rw [linear]
      apply impossible
      · unfold queryPrice
        positivity
      · norm_num [queryPrice,fixedLoss,sharedLoss,adaptiveRate,Adaptive.lossBound,Params.v1Modulus_eq]
    exact not_lt_of_ge nope (step.trans_lt hit)
  · intro h
    refine ⟨2^106,(fast_opening h _ _ _ _ _ _ (by positivity)).trans_lt ?_⟩
    norm_num [successBound,fixedLoss,slope,sharedLoss,adaptiveRate,Adaptive.lossBound,Params.v1Modulus_eq]

end ProtogaLattice.Exec.IVC.Lane.BatchHistory
