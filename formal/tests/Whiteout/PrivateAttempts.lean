import tests.Whiteout.PrivateLaw

/-! # Bounded rejection with a hidden state shared across Sigma attempts -/

namespace Whiteout.PrivateAttempts
open Whiteout.Privacy Whiteout.Execution Whiteout.Retry
attribute [local instance] Game.finite
noncomputable section

run_cmd do
  let ns := Lean.mkPrivateNameCore `tests.Whiteout.PrivateLaw `Whiteout.PrivateLaw
  Lean.Elab.Command.modifyScope fun s => { s with openDecls := .simple ns [] :: s.openDecls }

variable {X H : Type}
private abbrev Counted (X : Type) := Recorded X ℕ

private def bump (v : Counted X) : Counted X := ⟨v.outcome,v.visible+1⟩

private def resume (rest : Game (Counted X)) : Attempt X → Game (Counted X)
  | .retryable => rest.map bump
  | .fatal => .pure ⟨.fatal,1⟩
  | .success x => .pure ⟨.success x,1⟩

private def inner (one : Game (Attempt X)) : ℕ → Game (Counted X) :=
  Nat.rec (motive := fun _ => Game (Counted X)) (.pure ⟨.retryable,0⟩)
    (fun _ rest => one.bind (resume rest))

private theorem difference {T : Type} (g : Game T) (a b : T → ℝ) :
    g.mean a - g.mean b = g.mean fun t => a t - b t := by
  simp only [Game.mean,mul_sub,Finset.sum_sub_distrib]

private theorem scale {T : Type} (g : Game T) (c : ℝ) (a : T → ℝ) :
    g.mean (fun t => c * a t) = c * g.mean a := by
  simp only [Game.mean,Finset.mul_sum,mul_left_comm c]

private theorem change_tail (g : Game (Attempt X)) (a b : Game (Counted X)) (f : Counted X → ℝ) :
    (g.bind (resume a)).mean f - (g.bind (resume b)).mean f =
      g.mean again * (a.mean (f ∘ bump) - b.mean (f ∘ bump)) := by
  rw [Game.mean_bind,Game.mean_bind,difference,mul_comm,← scale]
  apply congrArg g.mean
  funext t
  cases t <;> simp [resume,Game.map,Game.mean_bind,Game.mean_pure,Function.comp_def,again]

variable (hidden : Game H) (one : H → Game (Attempt X)) (ideal : Game (Attempt X))

private def spread := hidden.mean fun h => |(one h).mean again - ideal.mean again|

private def budget : ℕ → ℝ :=
  Nat.rec (motive := fun _ => ℝ) 0 fun _ previous =>
    deficit (hidden.bind one) ideal + spread hidden one ideal + ideal.mean again * previous

private theorem mixture (u : H → Game (Counted X)) (v : Game (Counted X)) {ε : ℝ}
    (tail : Close (hidden.bind u) v ε) (f : Counted X → ℝ) (hf : Test f) :
    |(hidden.bind fun h => (one h).bind (resume (u h))).mean f -
      ((hidden.bind one).bind (resume v)).mean f| ≤
      spread hidden one ideal + ideal.mean again * ε := by
  let b := f ∘ bump
  have hb : Test b := fun _ => hf _
  let d := fun h => (u h).mean b - v.mean b
  have bound (h : H) : |d h| ≤ 1 := by
    obtain ⟨l,r⟩ := (u h).range hb
    obtain ⟨s,t⟩ := v.range hb
    dsimp [d]
    exact abs_le.mpr ⟨by linarith,by linarith⟩
  have compare := hidden.mean_error (f := fun h => (one h).mean again * d h)
    (h := fun h => ideal.mean again * d h)
    (e := fun h => |(one h).mean again - ideal.mean again|) fun h => by
      rw [← sub_mul,abs_mul]
      exact mul_le_of_le_one_right (abs_nonneg _) (bound h)
  have pos : 0 ≤ ideal.mean again := (ideal.range (by intro a; cases a <;> simp [again])).1
  have rest : |hidden.mean (fun h => ideal.mean again * d h)| ≤ ideal.mean again * ε := by
    have eq : hidden.mean (fun h => ideal.mean again * d h) =
        ideal.mean again * ((hidden.bind u).mean b - v.mean b) := by
      rw [Game.mean_bind,← hidden.mean_const (v.mean b),difference,scale]
    rw [eq,abs_mul,abs_of_nonneg pos]
    exact mul_le_mul_of_nonneg_left (tail b hb) pos
  have eq : (hidden.bind fun h => (one h).bind (resume (u h))).mean f -
      ((hidden.bind one).bind (resume v)).mean f =
      hidden.mean (fun h => (one h).mean again * d h) := by
    rw [Game.mean_bind,Game.mean_bind,Game.mean_bind,difference]
    apply congrArg hidden.mean
    funext h
    simpa only [Game.mean_bind] using change_tail (one h) (u h) v f
  rw [eq]
  have tri := (abs_sub_le _ _ (0 : ℝ)).trans (add_le_add compare
    (show |hidden.mean (fun h => ideal.mean again * d h) - 0| ≤ ideal.mean again * ε by
      rwa [sub_zero]))
  rw [sub_zero] at tri
  exact tri

private theorem shared (n : ℕ) :
    Close (hidden.bind fun h => inner (one h) n) (inner ideal n) (budget hidden one ideal n) := by
  induction n with
  | zero =>
    intro f _
    let base : Game (Counted X) := .pure ⟨.retryable,0⟩
    change |(hidden.bind fun _ => base).mean f - base.mean f| ≤ 0
    rw [Game.mean_bind,Game.mean_const,sub_self,abs_zero]
  | succ n ih =>
    intro f hf
    change _ ≤ deficit (hidden.bind one) ideal + spread hidden one ideal +
      ideal.mean again * budget hidden one ideal n
    rw [add_assoc,add_comm (deficit _ _)]
    exact (abs_sub_le _ _ _).trans (add_le_add
      (mixture hidden one ideal _ _ ih f hf)
      (process (joint (hidden.bind one) ideal) (resume (inner ideal n)) f hf))

private theorem capped :
    deficit (hidden.bind fun h => inner (one h) 32) (inner ideal 32) ≤ budget hidden one ideal 32 :=
  minimal (shared hidden one ideal 32)

end
end Whiteout.PrivateAttempts
