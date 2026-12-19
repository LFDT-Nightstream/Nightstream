import ProtogaLattice.Proofs.Compression.Transfer.SuccessCurve

/-! # Exact integer cutoffs when work and query limits coincide -/

namespace ProtogaLattice.Exec.IVC.Lane.BatchHistory.CutoffRange

open AkitaCheckpoint InteractiveGame.Checkpoint
set_option maxRecDepth 4096

noncomputable def loss (B C u : ℝ) (H : ℕ) :=
  B + C*H + u/((H:ℝ)+1)

variable {B C u p : ℝ} {x y z : ℕ}

theorem below : loss B C u x < p ↔ u < (p - B - C*x)*((x:ℝ)+1) := by
  rw [loss,← lt_sub_iff_add_lt',div_lt_iff₀ (by positivity)]
  ring_nf

theorem impossible (H : ℕ) (pos : 0 < C) (test : (p-B+C)^2 ≤ 4*C*u) :
    p ≤ loss B C u H := by
  rw [← not_lt,below,not_lt]
  apply le_of_mul_le_mul_left _ (show 0 < 4*C by positivity)
  nlinarith only [test,sq_nonneg (2*C*((H:ℝ)+1)-(p-B+C))]

theorem between (nonneg : 0 ≤ C) (left : loss B C u x < p) (right : loss B C u z < p)
    (xy : x ≤ y) (yz : y ≤ z) : loss B C u y < p := by
  rw [below] at left right ⊢
  have hxy : (x:ℝ) ≤ y := by exact_mod_cast xy
  have hyz : (y:ℝ) ≤ z := by exact_mod_cast yz
  rcases le_total (C*(2*(y:ℝ)+1)) (p-B) with h|h
  · refine left.trans_le ?_
    have grow : 0 ≤ p-B-C*(x+y+1) := by
      nlinarith only [h,mul_le_mul_of_nonneg_left hxy nonneg]
    nlinarith only [mul_nonneg (sub_nonneg.mpr hxy) grow]
  · refine right.trans_le ?_
    have fall : 0 ≤ C*(y+z+1)-(p-B) := by
      nlinarith only [h,mul_le_mul_of_nonneg_left hyz nonneg]
    nlinarith only [mul_nonneg (sub_nonneg.mpr hyz) fall]

theorem interval {l r : ℕ} (H : ℕ) (nonneg : 0 ≤ C)
    (prev : p ≤ loss B C u (l-1)) (first : loss B C u l < p)
    (last : loss B C u r < p) (next : p ≤ loss B C u (r+1)) :
    loss B C u H < p ↔ l ≤ H ∧ H ≤ r := by
  refine ⟨fun hit => ⟨?_,?_⟩,fun ⟨lo,hi⟩ => between nonneg first last lo hi⟩
  · by_contra! less
    exact not_lt_of_ge prev (between nonneg hit first (by omega) (by omega))
  · by_contra! more
    exact not_lt_of_ge next (between nonneg last hit (by omega) (by omega))

noncomputable def queryPrice (k hf ha t : ℕ) : ℝ :=
  k * (63 * ((25:ℝ)/(Params.v1Modulus:ℝ)^2 + 2/2^128) +
    189*t/2^hf) + 1/2^120 + 1879013896224768*t/2^ha

theorem shape (k H hf ha t f a : ℕ) (u : ℝ) :
    successBound k H H hf ha ⟨(replayFold H t).fixed,f⟩ ⟨(replayAkita H t).fixed,a⟩ u =
    loss (fixedLoss k 0 hf ha (replayFold 0 t) (replayAkita 0 t) +
      (k*f/2^hf + a/2^ha : ℝ)*u) (queryPrice k hf ha t) u H := by
  have m : (↑(2^128-1 : ℕ) : ℝ) + 1 = 2^128 := by norm_num
  simp only [successBound,fixedLoss,slope,sharedLoss,loss,queryPrice,adaptiveRate,
    Adaptive.lossBound,m,replayFold,replayAkita,foldWork,bindingWork]
  push_cast
  ring

theorem full (k H hf ha t : ℕ) (u : ℝ) :
    successBound k H H hf ha (replayFold H t) (replayAkita H t) u =
      loss (fixedLoss k 0 hf ha (replayFold 0 t) (replayAkita 0 t)) (queryPrice k hf ha t) u H := by
  simpa only [replayFold,replayAkita,Nat.cast_zero,mul_zero,zero_div,zero_add,zero_mul,add_zero] using shape k H hf ha t 0 0 u

theorem linear (k H hf ha f a : ℕ) (u : ℝ) :
    successBound k H H hf ha ⟨0,f⟩ ⟨0,a⟩ u =
      loss (fixedLoss k 0 hf ha ⟨0,0⟩ ⟨0,0⟩ + (k*f/2^hf + a/2^ha : ℝ)*u)
        (queryPrice k hf ha 0) u H := by
  simpa only [replayFold,replayAkita,bindingWork,foldWork,Nat.mul_zero,Nat.zero_add] using
    shape k H hf ha 0 f a u

end ProtogaLattice.Exec.IVC.Lane.BatchHistory.CutoffRange
