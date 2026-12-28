import tests.Whiteout.Transport

/-! # Adaptive residue labels in the transport sampler -/

namespace Whiteout.Sampler
noncomputable section

variable {X L Label Mask : Type}

def Stage.Preserves (s : Stage X L) (mask : X → Mask) : Prop :=
  ∀ l n, mask (s.source.symm (l,n)) = mask (s.dest.symm (l,n)) ∧
         mask (s.source.symm (l,n+1)) = mask (s.dest.symm (l,n))

private theorem preserve_run {mask : X → Mask} {steps : ℕ → Stage X L}
    (initial : X → ℝ) (filter : Mask → ℝ) (n : ℕ)
    (h : ∀ j, j < n → (steps j).Preserves mask) (x : X) :
    run steps (fun y => filter (mask y) * initial y) n x =
    filter (mask x) * run steps initial n x := by
  induction n generalizing x with
  | zero => rfl
  | succ n ih =>
    obtain ⟨⟨l,k⟩, rfl⟩ := (steps n).dest.symm.surjective x
    obtain ⟨stayEq, downEq⟩ := h n (by omega) l k
    specialize ih (fun j hj => h j (by omega))
    change (steps n).push (run steps (fun y => filter (mask y) * initial y) n) _ =
      _ * (steps n).push (run steps initial n) _
    simp only [Stage.push, Equiv.apply_symm_apply, ih, stayEq, downEq]
    ring

variable [Fintype Label]

theorem adaptive_label [DecidableEq Label] (mask : X → Mask) (label : Mask → Label)
    (steps : Label → ℕ → Stage X L) (density : Label → ℕ → X → ℝ) (initial : X → ℝ)
    (sameStart : ∀ l, density l 0 = initial) (n : ℕ)
    (preserves : ∀ l j, j < n → (steps l j).Preserves mask)
    (valid : ∀ l j, j < n → (steps l j).Valid (density l j) (density l (j + 1))) (x : X) :
    (∑ l, run (steps l) (fun y => if label (mask y) = l then initial y else 0) n x) =
      ((moveEnvelope * dummyEnvelope)⁻¹)^n * density (label (mask x)) n x := by
  refine Eq.trans (Finset.sum_congr rfl ?_) (Fintype.sum_ite_eq (label (mask x))
    (fun l => ((moveEnvelope * dummyEnvelope)⁻¹)^n * density l n x))
  intro l _
  have select := preserve_run initial (fun m => if label m = l then 1 else 0)
    n (preserves l) x
  simp only [ite_mul, one_mul, zero_mul] at select
  rw [select, ← sameStart l, iterate_exact (steps l) (density l) n (valid l)]

theorem uniform_label [Nonempty Label] (steps : Label → ℕ → Stage X L)
    (density : Label → ℕ → X → ℝ) (n : ℕ) (hn : n ≤ 64)
    (valid : ∀ l j, j < n → (steps l j).Valid (density l j) (density l (j + 1)))
    (normalized : ∀ l, ∑' x, density l n x = 1) :
    let joint := fun l x => run (steps l) (density l 0) n x / Fintype.card Label
    let success := ∑ l, ∑' x, joint l x
    9866 / 10000 < success ∧
      ∀ l x, joint l x / success = density l n x / Fintype.card Label := by
  let p := ((moveEnvelope * dummyEnvelope)⁻¹)^n
  have exactMass (l : Label) (x : X) :
      run (steps l) (density l 0) n x = p * density l n x :=
    iterate_exact (steps l) (density l) n (valid l) x
  have pos : (Fintype.card Label : ℝ) ≠ 0 := by exact_mod_cast Fintype.card_ne_zero
  have norm (l : Label) :
      (∑' x, run (steps l) (density l 0) n x / Fintype.card Label) = p / Fintype.card Label := by
    simp only [exactMass, div_eq_mul_inv, tsum_mul_right, tsum_mul_left, normalized, mul_one]
  have mass : (∑ _ : Label, p / (Fintype.card Label : ℝ)) = p := by
    rw [Finset.sum_const, Finset.card_univ, nsmul_eq_mul, mul_div_cancel₀ _ pos]
  have low : 9866 / 10000 < p := success_64 n hn
  dsimp only
  simp only [norm, mass]
  refine ⟨low, fun l x => ?_⟩
  have hp : p ≠ 0 := ne_of_gt (lt_trans (by norm_num) low)
  rw [exactMass, div_right_comm, mul_div_cancel_left₀ _ hp]

end
end Whiteout.Sampler
