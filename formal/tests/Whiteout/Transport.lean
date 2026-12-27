import tests.Whiteout.Sampler

/-! # Exact density transport over a sequence of stages -/

namespace Whiteout.Sampler
noncomputable section

def theta (r : ℝ) := total (weight (1 / 16) 0 r)

structure Stage (X L : Type) where
  source : X ≃ L × ℤ
  dest : X ≃ L × ℤ
  residue : Fin 4
  κ : L → ℝ
  τ : L → ℝ
  scale : L → ℝ
  oldMass : ℝ
  newMass : ℝ

variable {X L : Type}

def Stage.A (s : Stage X L) (l : L) := weight (s.κ l) (s.τ l) 0
def Stage.B (s : Stage X L) (l : L) := weight (s.κ l) (s.τ l) s.residue.val

structure Stage.Valid (s : Stage X L) (old target : X → ℝ) : Prop where
  positive : 0 < s.oldMass ∧ 0 < s.newMass
  thetaPos : 0 < theta 0 ∧ 0 < theta s.residue.val
  thetaRatio : theta 0 / theta s.residue.val ≤ dummyEnvelope
  normalization : s.newMass * theta 0 = s.oldMass * theta s.residue.val
  curvature : ∀ l, 0 ≤ s.κ l
  lineMass : ∀ l, 0 < total (s.A l) ∧ 0 < total (s.B l)
  envelope : ∀ l, ratio (s.A l) (s.B l) ≤ moveEnvelope
  prior : ∀ l n, old (s.source.symm (l,n)) = s.scale l * s.A l n / s.oldMass
  posterior : ∀ l n, target (s.dest.symm (l,n)) = s.scale l * s.B l n / s.newMass

def Stage.dummy (s : Stage X L) := theta 0 / (dummyEnvelope * theta s.residue.val)

def Stage.push (s : Stage X L) (mass : X → ℝ) (x : X) : ℝ :=
  let (l,n) := s.dest x
  (mass (s.source.symm (l,n)) * stay (s.A l) (s.B l) moveEnvelope n +
   mass (s.source.symm (l,n+1)) * down (s.A l) (s.B l) moveEnvelope (n+1)) * s.dummy

theorem Stage.transport {s : Stage X L} {old target : X → ℝ} (h : s.Valid old target)
    (c : ℝ) (x : X) :
    s.push (fun y => c * old y) x = c * (moveEnvelope * dummyEnvelope)⁻¹ * target x := by
  obtain ⟨⟨l,n⟩, rfl⟩ := s.dest.symm.surjective x
  have positive := h.lineMass l
  have r4 : (s.residue.val : ℝ) < 4 := by exact_mod_cast s.residue.isLt
  have balance : s.A l n * stay (s.A l) (s.B l) moveEnvelope n +
      s.A l (n+1) * down (s.A l) (s.B l) moveEnvelope (n+1) = s.B l n / moveEnvelope :=
    (gaussian_moves (h.curvature l) (Nat.cast_nonneg _) r4
      positive.1 positive.2 (h.envelope l) n).2.2.2
  have correction := (dummy_correction (by norm_num [moveEnvelope] : 0 < moveEnvelope)
    (by norm_num [dummyEnvelope] : 0 < dummyEnvelope)
    h.positive.1 h.positive.2 h.thetaPos.1 h.thetaPos.2 h.thetaRatio h.normalization
    (s.scale l * s.B l n)).2.2
  rw [Stage.push, Equiv.apply_symm_apply, h.posterior]
  dsimp only
  rw [h.prior, h.prior, mul_assoc c (moveEnvelope * dummyEnvelope)⁻¹, ← correction, Stage.dummy]
  conv_rhs => rw [mul_div_assoc, ← balance]
  ring

def run (steps : ℕ → Stage X L) (initial : X → ℝ) (n : ℕ) : X → ℝ :=
  Nat.rec initial (fun j mass => (steps j).push mass) n

theorem iterate_exact (steps : ℕ → Stage X L) (density : ℕ → X → ℝ) (n : ℕ)
    (valid : ∀ j, j < n → (steps j).Valid (density j) (density (j + 1))) (x : X) :
    run steps (density 0) n x = ((moveEnvelope * dummyEnvelope)⁻¹)^n * density n x := by
  induction n generalizing x with
  | zero => simp [run]
  | succ n ih =>
    have eq : run steps (density 0) n =
        fun y => ((moveEnvelope * dummyEnvelope)⁻¹)^n * density n y :=
      funext (ih (fun j hj => valid j (by omega)))
    change (steps n).push (run steps (density 0) n) x = _
    rw [eq, Stage.transport (valid n (by omega)), pow_succ]

theorem on_success (steps : ℕ → Stage X L) (density : ℕ → X → ℝ) (n : ℕ) (hn : n ≤ 64)
    (valid : ∀ j, j < n → (steps j).Valid (density j) (density (j + 1)))
    (normalized : ∑' x, density n x = 1) :
    let output := run steps (density 0) n
    let success := ∑' x, output x
    9866 / 10000 < success ∧ ∀ x, output x / success = density n x := by
  have mass : ∑' x, run steps (density 0) n x = ((moveEnvelope * dummyEnvelope)⁻¹)^n := by
    simp only [iterate_exact steps density n valid, tsum_mul_left, normalized, mul_one]
  dsimp only
  rw [mass]
  have low := success_64 n hn
  refine ⟨low, fun x => ?_⟩
  rw [iterate_exact steps density n valid, mul_div_cancel_left₀]
  exact ne_of_gt (lt_trans (by norm_num) low)

end
end Whiteout.Sampler
