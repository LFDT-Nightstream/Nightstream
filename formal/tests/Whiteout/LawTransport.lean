import tests.Whiteout.PrivateAttempts
import tests.Whiteout.Transport

/-! # Joint label and capped response law for exact transport -/

namespace Whiteout.LawTransport
open Whiteout.Privacy Whiteout.Retry Whiteout.Sampler
attribute [local instance] Game.finite
noncomputable section

run_cmd do
  for m in [`PrivateLaw, `PrivateAttempts] do
    let ns := Lean.mkPrivateNameCore (`tests.Whiteout ++ m) (`Whiteout ++ m)
    Lean.Elab.Command.modifyScope fun s => { s with openDecls := .simple ns [] :: s.openDecls }

variable {Label Z L M : Type}

private structure Plan (L : Type) (n : Label → ℕ) (target : Label → Z → ℝ) where
  steps : Label → ℕ → Stage Z L
  density : Label → ℕ → Z → ℝ
  valid : ∀ l j, j < n l → (steps l j).Valid (density l j) (density l (j + 1))
  ends : ∀ l, density l (n l) = target l

private def output {n : Label → ℕ} {target : Label → Z → ℝ} (p : Plan L n target)
    (l : Label) := run (p.steps l) (p.density l 0) (n l)

private def scaled (n : Label → ℕ) (target : Label → Z → ℝ) (l : Label) (z : Z) :=
  ((moveEnvelope * dummyEnvelope)⁻¹) ^ n l * target l z

private theorem exact_output {n : Label → ℕ} {target : Label → Z → ℝ} (p : Plan L n target) :
    output p = scaled n target := by
  funext l z
  rw [output, iterate_exact (p.steps l) (p.density l) (n l) (p.valid l), p.ends]
  rfl

private def Bounded (cap : Label → Finset Z) (w : Label → Z → ℝ) :=
  ∀ l, (∀ z, 0 ≤ w l z) ∧ ∑ z ∈ cap l, w l z ≤ 1

private theorem scaled_bounded (cap : Label → Finset Z) (n : Label → ℕ) (target : Label → Z → ℝ)
    (hnonneg : ∀ l z, 0 ≤ target l z) (hnorm : ∀ l, ∑' z, target l z = 1) :
    Bounded cap (scaled n target) := by
  intro l
  have summable : Summable (target l) := by
    by_contra h
    exact zero_ne_one ((tsum_eq_zero_of_not_summable h).symm.trans (hnorm l))
  have total := (summable.sum_le_tsum (cap l) (fun z _ => hnonneg l z)).trans_eq (hnorm l)
  have lo : 0 ≤ (moveEnvelope * dummyEnvelope)⁻¹ := by norm_num [moveEnvelope, dummyEnvelope]
  have hi : (moveEnvelope * dummyEnvelope)⁻¹ ≤ 1 := by norm_num [moveEnvelope, dummyEnvelope]
  refine ⟨fun z => mul_nonneg (pow_nonneg lo _) (hnonneg l z), ?_⟩
  unfold scaled
  rw [← Finset.mul_sum]
  exact (mul_le_of_le_one_right (pow_nonneg lo _) total).trans (pow_le_one₀ lo hi)

private def draw (cap : Label → Finset Z) (w : Label → Z → ℝ) (hw : Bounded cap w)
    (l : Label) : Game (Attempt (Label × Z)) where
  tape := Option ↥(cap l)
  coins := {
    weight := fun t => match t with
      | none => 1 - ∑ z ∈ cap l, w l z
      | some z => w l z
    nonneg := by
      rintro (_ | z)
      · exact sub_nonneg.mpr (hw l).2
      · exact (hw l).1 z
    total := by
      rw [Fintype.sum_option]
      simp only [Finset.sum_coe_sort, sub_add_cancel]
  }
  out := fun t => match t with
    | none => .retryable
    | some z => .success (l,z)

private def sample (prior : Game (Attempt Label)) (cap : Label → Finset Z)
    (w : Label → Z → ℝ) (hw : Bounded cap w) : Game (Attempt (Label × Z)) :=
  prior.bind fun a => match a with
    | .fatal => .pure .fatal
    | .retryable => .pure .retryable
    | .success l => draw cap w hw l

variable (prior : Game (Attempt Label)) (cap : Label → Finset Z)
    (n : Label → ℕ) (target : Label → Z → ℝ)

private def idealTrial (hnonneg : ∀ l z, 0 ≤ target l z) (hnorm : ∀ l, ∑' z, target l z = 1) :
    Game (Attempt (Label × Z)) :=
  sample prior cap (scaled n target) (scaled_bounded cap n target hnonneg hnorm)

variable {n target} (p : Plan L n target) (q : Plan M n target)
    (hnonneg : ∀ l z, 0 ≤ target l z) (hnorm : ∀ l, ∑' z, target l z = 1)

private def trial : Game (Attempt (Label × Z)) :=
  sample prior cap (output p) (by rw [exact_output]; exact scaled_bounded cap n target hnonneg hnorm)

private theorem trial_eq_ideal :
    trial prior cap p hnonneg hnorm = idealTrial prior cap n target hnonneg hnorm := by
  unfold trial idealTrial
  congr 1
  exact exact_output p

private theorem trial_mean (f : Attempt (Label × Z) → ℝ) :
    (trial prior cap p hnonneg hnorm).mean f =
      prior.mean (fun a => match a with
        | .fatal => f .fatal
        | .retryable => f .retryable
        | .success l =>
          (1 - ∑ z ∈ cap l, scaled n target l z) * f .retryable +
            ∑ z ∈ cap l, scaled n target l z * f (.success (l,z))) := by
  rw [trial_eq_ideal, idealTrial, sample, Game.mean_bind]
  apply congrArg prior.mean
  funext a
  cases a with
  | fatal | retryable => exact Game.mean_pure _ _
  | success l =>
    delta draw Game.mean
    rw [Fintype.sum_option]
    rw [Finset.sum_coe_sort (cap l) (fun z => scaled n target l z * f (.success (l,z)))]

open scoped Classical in
private theorem accepted (l : Label) (z : Z) :
    mass (trial prior cap p hnonneg hnorm) (.success (l,z)) =
      mass prior (.success l) * (if z ∈ cap l then scaled n target l z else 0) := by
  rw [mass, trial_mean, mass, mul_comm, ← scale]
  apply congrArg prior.mean
  funext a
  cases a with
  | retryable | fatal => simp
  | success k =>
    by_cases e : k = l
    · subst k
      simp [mul_ite]
    · simp [e]

private theorem failed :
    mass (trial prior cap p hnonneg hnorm) .fatal = mass prior .fatal ∧
    mass (trial prior cap p hnonneg hnorm) .retryable =
      prior.mean (fun a => match a with
        | .fatal => 0
        | .retryable => 1
        | .success l => 1 - ∑ z ∈ cap l, scaled n target l z) := by
  constructor <;> rw [mass, trial_mean] <;> apply congrArg prior.mean <;>
    funext a <;> cases a <;> simp

private theorem same_trial (f : Attempt (Label × Z) → ℝ) :
    (trial prior cap p hnonneg hnorm).mean f = (trial prior cap q hnonneg hnorm).mean f := by
  rw [trial_eq_ideal, trial_eq_ideal]

private theorem same_inner (attempts : ℕ) (f : Counted (Label × Z) → ℝ) :
    (inner (trial prior cap p hnonneg hnorm) attempts).mean f =
      (inner (idealTrial prior cap n target hnonneg hnorm) attempts).mean f := by
  rw [trial_eq_ideal]

end
end Whiteout.LawTransport
