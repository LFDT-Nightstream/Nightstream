import tests.Whiteout.CoinStage

/-! # Accumulated transport error against the countable ideal density -/

namespace Whiteout.CoinTransport
open Whiteout.Privacy Whiteout.Sampler
noncomputable section

run_cmd do
  for m in [`CoinGate,`CoinStage] do
    let ns := Lean.mkPrivateNameCore (`tests.Whiteout ++ m) (`Whiteout ++ m)
    Lean.Elab.Command.modifyScope fun s => { s with openDecls := .simple ns [] :: s.openDecls }

variable {X L : Type}

private def Limited (f : Option X → ℝ) := ∃ t : Finset X, ∀ x ∉ t, f (some x) = f none

private def value (p : X → ℝ) (f : Option X → ℝ) :=
  f none + ∑' x, p x * (f (some x) - f none)

private def Approx (g : Game (Option X)) (p : X → ℝ) (e : ℝ) :=
  ∀ f, Test f → Limited f → |g.mean f - value p f| ≤ e

private theorem limited_step (s : Stage X L) {f : Option X → ℝ} (hf : Limited f) :
    Limited (expectedStep s f) := by
  classical
  obtain ⟨t,ht⟩ := hf
  refine ⟨t.image (nextDown s).symm ∪ t.image (nextStay s).symm, ?_⟩
  intro x hx
  have off (e : X ≃ X) (ne : x ∉ t.image e.symm) : f (some (e x)) = f none := by
    apply ht
    intro h
    exact ne (by simpa using Finset.mem_image_of_mem e.symm h)
  simp only [expectedStep]
  delta mix
  simp only [off (nextDown s) (fun h => hx (Finset.mem_union_left _ h)),
    off (nextStay s) (fun h => hx (Finset.mem_union_right _ h)),sub_self,mul_zero,add_zero]

private theorem reindex_two (u v : X ≃ X) (a b : X → ℝ)
    (aa : Summable a) (bb : Summable b) :
    (∑' x, (a (u x) + b (v x))) = ∑' x, (a x + b x) := by
  have ha : Summable fun x => a (u x) := u.summable_iff.mpr aa
  have hb : Summable fun x => b (v x) := v.summable_iff.mpr bb
  exact (ha.tsum_add hb).trans ((congrArg₂ (· + ·) (u.tsum_eq a)
    (v.tsum_eq b)).trans (aa.tsum_add bb).symm)

private theorem transport_dual (s : Stage X L) (p : X → ℝ) {f : Option X → ℝ}
    (hf : Limited f) : value p (expectedStep s f) = value (s.push p) f := by
  classical
  let a := fun y : X => p ((nextStay s).symm y) * stayAt s ((nextStay s).symm y) *
    s.dummy * (f (some y) - f none)
  let b := fun y : X => p ((nextDown s).symm y) * downAt s ((nextDown s).symm y) *
    s.dummy * (f (some y) - f none)
  obtain ⟨t,ht⟩ := hf
  have aa : Summable a := summable_of_ne_finset_zero (s := t) fun x hx => by simp [a,ht x hx]
  have bb : Summable b := summable_of_ne_finset_zero (s := t) fun x hx => by simp [b,ht x hx]
  have lhs : value p (expectedStep s f) =
      f none + ∑' x, (a (nextStay s x) + b (nextDown s x)) := by
    rw [value,show expectedStep s f none = f none from rfl]
    apply congrArg (f none + ·)
    apply tsum_congr
    intro x
    simp only [a,b,Equiv.symm_apply_apply,expectedStep]
    delta mix
    ring
  have reindex := reindex_two (nextStay s) (nextDown s) a b aa bb
  refine lhs.trans ((congrArg (f none + ·) reindex).trans ?_)
  rw [value]
  apply congrArg (f none + ·)
  apply tsum_congr
  intro y
  obtain ⟨⟨l,i⟩,rfl⟩ := s.dest.symm.surjective y
  simp only [a,b,Stage.push]
  delta nextStay nextDown stayAt downAt
  simp only [Equiv.symm_trans,
    Equiv.trans_apply,Equiv.symm_symm,Equiv.apply_symm_apply,Equiv.prodCongr_symm,
    Equiv.prodCongr_apply,Prod.map_apply,Equiv.refl_symm,Equiv.refl_apply,Equiv.subRight_symm_apply]
  ring

variable {N : ℕ} [NeZero N]

private theorem advance {s : Stage X L} {old new : X → ℝ} (h : s.Valid old new)
    {g : X → Gates N} {ε η e : ℝ} (cert : Accurate s g ε η) (he : 0 ≤ ε) (hd : 0 ≤ η)
    {a : Game (Option X)} {p : X → ℝ} (ha : Approx a p e) :
    Approx (a.bind (step s g)) (s.push p) (e + ((ε + 1/N) + (ε + 1/N) + η)) := by
  intro f ht hf
  rw [Game.mean_bind,← transport_dual s p hf,add_comm e]
  refine (abs_sub_le _ (a.mean (expectedStep s f)) _).trans (add_le_add ?_
    (ha _ (valid_test h ht) (limited_step s hf)))
  exact (a.mean_error (e := fun _ => (ε + 1/N) + (ε + 1/N) + η)
    (one h cert he hd ht)).trans_eq (a.mean_const _)

private def finiteRun (s : ℕ → Stage X L) (g : ℕ → X → Gates N)
    (start : Game (Option X)) : ℕ → Game (Option X) :=
  Nat.rec (motive := fun _ => Game (Option X)) start (fun j a => a.bind (step (s j) (g j)))

private theorem transport (s : ℕ → Stage X L) (g : ℕ → X → Gates N)
    (density : ℕ → X → ℝ) (n : ℕ) (valid : ∀ j, j < n → (s j).Valid (density j) (density (j+1)))
    {ε η e : ℝ} (cert : ∀ j, j < n → Accurate (s j) (g j) ε η) (he : 0 ≤ ε) (hd : 0 ≤ η)
    {start : Game (Option X)} (ha : Approx start (density 0) e) :
    Approx (finiteRun s g start n) (run s (density 0) n)
      (e + n * ((ε + 1/N) + (ε + 1/N) + η)) := by
  induction n with
  | zero => rw [Nat.cast_zero,zero_mul,add_zero]; exact ha
  | succ n ih =>
    have prev := ih (fun j hj => valid j (by omega)) (fun j hj => cert j (by omega))
    rw [Nat.cast_succ,add_mul,one_mul,← add_assoc]
    exact advance (valid n (by omega)) (cert n (by omega)) he hd prev

end
end Whiteout.CoinTransport
