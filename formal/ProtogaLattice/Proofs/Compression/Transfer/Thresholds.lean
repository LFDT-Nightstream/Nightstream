import ProtogaLattice.Proofs.Compression.Transfer.Calibrated
import ProtogaLattice.Proofs.Compression.Transfer.Cutoff

/-! # Relative sizes of the two cutoffs in the full-replay budget -/

namespace ProtogaLattice.Exec.IVC.Lane.BatchHistory

open AkitaCheckpoint InteractiveGame.Checkpoint CutoffRange ReplayWork
set_option maxRecDepth 4096

def workCut (g Q : ℕ) := g*(Q+1)-1

theorem workCut_succ {g : ℕ} (pos : 0 < g) (Q : ℕ) :
    workCut g Q + 1 = g*(Q+1) := Nat.sub_add_cancel (Nat.mul_pos pos (Nat.succ_pos Q))

theorem queries_within {g : ℕ} (pos : 0 < g) (Q : ℕ) (A : Solver) (count : A.Coins → ℕ)
    (paid : ∀ r, g * count r ≤ A.cost r) (r : A.Coins) (runs : A.cost r ≤ workCut g Q) :
    count r ≤ Q := by
  by_contra! h
  have more := Nat.mul_le_mul_left g h
  have le := (more.trans (paid r)).trans runs
  rw [← workCut_succ pos Q] at le
  omega

theorem relative (k Q hf ha t : ℕ) {g : ℕ} (pos : 0 < g) (u : ℝ) :
    successBound k Q (workCut g Q) hf ha (replayFold Q t) (replayAkita Q t) u =
      loss (fixedLoss k 0 hf ha (replayFold 0 t) (replayAkita 0 t)) (queryPrice k hf ha t) (u/g) Q := by
  rw [← full]
  have size : (↑(workCut g Q) : ℝ) + 1 = g*((Q:ℝ)+1) := by exact_mod_cast workCut_succ pos Q
  simp only [successBound,slope,size,replayFold,replayAkita,Nat.cast_zero,mul_zero,zero_div,zero_add,← div_div]
  ring

theorem minimum_ratio {k hf ha t : ℕ} {u p : ℝ} (threshold testQ : ℕ)
    (lo : 1 < threshold) (work : 0 ≤ u)
    (low : (p - fixedLoss k 0 hf ha (replayFold 0 t) (replayAkita 0 t) + queryPrice k hf ha t)^2 ≤
      4*queryPrice k hf ha t*(u/↑(threshold-1 : ℕ)))
    (high : successBound k testQ (workCut threshold testQ) hf ha (replayFold testQ t)
      (replayAkita testQ t) u < p) (g : ℕ) (pos : 0 < g) :
    (∃ Q, successBound k Q (workCut g Q) hf ha (replayFold Q t) (replayAkita Q t) u < p) ↔
      threshold ≤ g := by
  have increasing {i j : ℕ} (i0 : 0 < i) (ij : i ≤ j) :
      u/(j:ℝ) ≤ u/(i:ℝ) := by gcongr
  constructor
  · rintro ⟨Q,hit⟩
    by_contra! less
    rw [relative _ _ _ _ _ pos] at hit
    apply not_lt_of_ge (impossible Q (by unfold queryPrice; positivity) low)
    apply lt_of_le_of_lt _ hit
    exact add_le_add le_rfl (div_le_div_of_nonneg_right
      (increasing pos (by omega)) (by positivity))
  · intro h
    refine ⟨testQ,?_⟩
    rw [relative _ _ _ _ _ pos]
    rw [relative _ _ _ _ _ (show 0 < threshold by omega)] at high
    exact lt_of_le_of_lt (add_le_add le_rfl
      (div_le_div_of_nonneg_right (increasing (by omega) h) (by positivity))) high

theorem small_ratio (g : ℕ) (pos : 0 < g) :
    (∃ Q, successBound 32 Q (workCut g Q) 137 118 (replayFold Q (2^32)) (replayAkita Q (2^32))
      (2^22) < 1/2^10) ↔ 910 ≤ g := by
  refine minimum_ratio 910 13776346 (by decide) (by positivity) ?_ ?_ g pos
  all_goals norm_num [successBound,fixedLoss,slope,sharedLoss,queryPrice,adaptiveRate,
    Adaptive.lossBound,Params.v1Modulus_eq,replayFold,replayAkita,foldWork,bindingWork,workCut]

theorem forty_ratio (g : ℕ) (pos : 0 < g) :
    (∃ Q, successBound 32 Q (workCut g Q) 137 190 (replayFold Q (2^64)) (replayAkita Q (2^64))
      (2^40) < 1/2^10) ↔ 7 ≤ g := by
  refine minimum_ratio 7 495258974293714 (by decide) (by positivity) ?_ ?_ g pos
  all_goals norm_num [successBound,fixedLoss,slope,sharedLoss,queryPrice,adaptiveRate,
    Adaptive.lossBound,Params.v1Modulus_eq,replayFold,replayAkita,foldWork,bindingWork,workCut]

theorem hundred_ratio (g : ℕ) (pos : 0 < g) :
    (∃ Q, successBound 32 Q (workCut g Q) 177 214 (replayFold Q (2^100)) (replayAkita Q (2^100))
      (2^100) < 1/2) ↔ 2649977380797 ≤ g := by
  refine minimum_ratio 2649977380797 1914627099989063242 (by decide) (by positivity) ?_ ?_ g pos
  all_goals norm_num [successBound,fixedLoss,slope,sharedLoss,queryPrice,adaptiveRate,
    Adaptive.lossBound,Params.v1Modulus_eq,replayFold,replayAkita,foldWork,bindingWork,workCut]

end ProtogaLattice.Exec.IVC.Lane.BatchHistory
