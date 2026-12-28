import tests.Whiteout.CoinTransport

/-! # Finite word attempts compared on all capped results and retry counts -/

namespace Whiteout.CoinSelected
open Whiteout.Privacy Whiteout.Sampler Whiteout.Execution Whiteout.Retry
open scoped Classical
noncomputable section

run_cmd do
  for m in [`CoinGate,`CoinStage,`CoinTransport,`LawTransport,`PrivateAttempts] do
    let ns := Lean.mkPrivateNameCore (`tests.Whiteout ++ m) (`Whiteout ++ m)
    Lean.Elab.Command.modifyScope fun s => { s with openDecls := .simple ns [] :: s.openDecls }

variable {T X L : Type}

private def retain (S : Finset X) (t : T) (x : Option X) : Attempt (T × X) :=
  match x with
  | none => .retryable
  | some z => if z ∈ S then .success (t,z) else .retryable

private theorem retain_value (S : Finset X) (t : T) (p : X → ℝ) (f : Attempt (T × X) → ℝ) :
    value p (f ∘ retain S t) =
      (1 - ∑ z ∈ S, p z) * f .retryable + ∑ z ∈ S, p z * f (.success (t,z)) := by
  have off (z : X) (hz : z ∉ S) :
      p z * ((f ∘ retain S t) (some z) - (f ∘ retain S t) none) = 0 := by
    simp [retain,hz]
  rw [value,tsum_eq_sum off]
  have eq : (∑ z ∈ S, p z * ((f ∘ retain S t) (some z) - (f ∘ retain S t) none)) =
      ∑ z ∈ S, p z * (f (.success (t,z)) - f .retryable) :=
    Finset.sum_congr rfl fun z hz => by simp [retain,hz]
  rw [eq]
  simp only [Function.comp_apply,retain,mul_sub,Finset.sum_sub_distrib,← Finset.sum_mul]
  ring

private def attempt (prior : Game (Attempt T)) (cap : T → Finset X) (out : T → Game (Option X)) :=
  prior.bind fun a => match a with
    | .fatal => Game.pure .fatal
    | .retryable => Game.pure .retryable
    | .success t => (out t).map (retain (cap t) t)

variable (prior : Game (Attempt T)) (cap : T → Finset X)
    {n : T → ℕ} {target : T → X → ℝ} (p : Plan L n target)
    (nn : ∀ t z, 0 ≤ target t z) (total : ∀ t, ∑' z, target t z = 1)

private theorem trial_close (out : T → Game (Option X)) {e : ℝ} (he : 0 ≤ e)
    (bound : ∀ t, Approx (out t) (output p t) e) :
    Close (attempt prior cap out) (idealTrial prior cap n target nn total) e := by
  intro f hf
  rw [← trial_eq_ideal prior cap p nn total,trial_mean]
  delta attempt
  rw [Game.mean_bind,← prior.mean_const e]
  apply Game.mean_error
  intro a
  cases a with
  | fatal | retryable => simpa only [Game.mean_pure,sub_self,abs_zero] using he
  | success t =>
    have h := bound t (f ∘ retain (cap t) t) (fun _ => hf _) ⟨cap t,by
      intro x hx
      simp [retain,hx]⟩
    rw [exact_output,retain_value] at h
    change |((out t).map (retain (cap t) t)).mean f - _| ≤ e
    rw [Game.map,Game.mean_bind]
    simpa only [Game.mean_pure,Function.comp_def] using h

private theorem repeated {a b : Game (Attempt X)} {e : ℝ} (he : 0 ≤ e) (h : Close a b e)
    (m : ℕ) : Close (inner a m) (inner b m) (m * e) := by
  induction m with
  | zero =>
    intro f hf
    rw [Nat.cast_zero,zero_mul]
    exact (show Close (Game.pure (⟨.retryable,0⟩ : Recorded X ℕ))
      (Game.pure ⟨.retryable,0⟩) 0 from by intro g _; simp) f hf
  | succ m ih =>
    have change (x : Attempt X) :
        Close (resume (inner a m) x) (resume (inner b m) x) (m * e) := by
      cases x with
      | retryable => exact ih.map bump
      | fatal | success =>
        intro f _
        delta resume
        simp only [sub_self,abs_zero]
        exact mul_nonneg (Nat.cast_nonneg _) he
    have c := h.bind (e := fun _ => m * e) change
    rw [Game.mean_const] at c
    rw [Nat.cast_succ,add_mul,one_mul]
    exact c

variable {N : ℕ} [NeZero N]

private def selected (g : T → ℕ → X → Gates N) (start : T → Game (Option X)) (m : ℕ) :=
  inner (attempt prior cap (fun t => finiteRun (Plan.steps p t) (g t) (start t) (n t))) m

private theorem selected_close (g : T → ℕ → X → Gates N) (start : T → Game (Option X))
    (m : ℕ) (k : ℕ) (limit : ∀ t, n t ≤ k) {ε η e : ℝ}
    (he : 0 ≤ ε) (hd : 0 ≤ η) (hs : 0 ≤ e)
    (initial : ∀ t, Approx (start t) (Plan.density p t 0) e)
    (cert : ∀ t j, j < n t → Accurate (Plan.steps p t j) (g t j) ε η) :
    Close (selected prior cap p g start m) (inner (idealTrial prior cap n target nn total) m)
      (m * (e + k * ((ε + 1/N) + (ε + 1/N) + η))) := by
  apply repeated (by positivity)
  apply trial_close prior cap p nn total _ (by positivity)
  intro t f ht hf
  have v := transport (Plan.steps p t) (g t) (Plan.density p t) (n t)
    (Plan.valid p t) (cert t) he hd (initial t) f ht hf
  exact v.trans (add_le_add le_rfl
    (mul_le_mul_of_nonneg_right (Nat.cast_le.mpr (limit t)) (by positivity)))

end
end Whiteout.CoinSelected
