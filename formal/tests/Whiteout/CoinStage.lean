import tests.Whiteout.CoinGate

/-! # One finite transport step relative to the exact down and stay masses -/

namespace Whiteout.CoinStage
open Whiteout.Privacy Whiteout.Sampler
noncomputable section

run_cmd do
  for m in [`CoinWord,`CoinGate] do
    let ns := Lean.mkPrivateNameCore (`tests.Whiteout ++ m) (`Whiteout ++ m)
    Lean.Elab.Command.modifyScope fun s => { s with openDecls := .simple ns [] :: s.openDecls }

variable {X L : Type}

private def stayAt (s : Stage X L) (x : X) :=
  stay (s.A (s.source x).1) (s.B (s.source x).1) moveEnvelope (s.source x).2

private def downAt (s : Stage X L) (x : X) :=
  down (s.A (s.source x).1) (s.B (s.source x).1) moveEnvelope (s.source x).2

private def nextStay (s : Stage X L) := s.source.trans s.dest.symm

private def nextDown (s : Stage X L) :=
  (s.source.trans (Equiv.prodCongr (Equiv.refl L) (Equiv.subRight (1 : ℤ)))).trans s.dest.symm

private def expectedStep (s : Stage X L) (f : Option X → ℝ) (x : Option X) : ℝ :=
  match x with
  | none => f none
  | some y =>
    mix (downAt s y) (downAt s y + stayAt s y) s.dummy
      (f (some (nextDown s y))) (f (some (nextStay s y))) (f none)

private def step {N : ℕ} [NeZero N] (s : Stage X L) (g : X → Gates N) (x : Option X) :=
  match x with
  | none => Game.pure none
  | some y => draw (g y) (some (nextDown s y)) (some (nextStay s y)) none

private theorem rates {s : Stage X L} {old new : X → ℝ} (h : s.Valid old new) (x : X) :
    0 ≤ downAt s x ∧ 0 ≤ stayAt s x ∧ downAt s x + stayAt s x ≤ 1 ∧
      0 ≤ s.dummy ∧ s.dummy ≤ 1 := by
  let l := (s.source x).1
  have v := gaussian_moves (h.curvature l) (Nat.cast_nonneg _)
    (by exact_mod_cast s.residue.isLt : (s.residue.val : ℝ) < 4)
    (h.lineMass l).1 (h.lineMass l).2 (h.envelope l) (s.source x).2
  have pos : 0 < dummyEnvelope := by norm_num [dummyEnvelope]
  exact ⟨v.1,v.2.1,v.2.2.1,div_nonneg h.thetaPos.1.le (mul_pos pos h.thetaPos.2).le,
    (div_le_one (mul_pos pos h.thetaPos.2)).mpr ((div_le_iff₀ h.thetaPos.2).mp h.thetaRatio)⟩

private theorem valid_test {s : Stage X L} {old new : X → ℝ} (h : s.Valid old new)
    {f : Option X → ℝ} (hf : Test f) : Test (expectedStep s f) := by
  rintro (_|x)
  · exact hf none
  obtain ⟨a,b,c,d,e⟩ := rates h x
  have r := sub_nonneg.mpr ((mul_le_of_le_one_right (add_nonneg a b) e).trans c)
  have bound {p q r u v w : ℝ} (hp : 0 ≤ p) (hq : 0 ≤ q) (hr : 0 ≤ r)
      (sum : p + q + r = 1) (hu : 0 ≤ u ∧ u ≤ 1) (hv : 0 ≤ v ∧ v ≤ 1)
      (hw : 0 ≤ w ∧ w ≤ 1) : 0 ≤ p*u + q*v + r*w ∧ p*u + q*v + r*w ≤ 1 :=
    ⟨add_nonneg (add_nonneg (mul_nonneg hp hu.1) (mul_nonneg hq hv.1))
       (mul_nonneg hr hw.1), (add_le_add (add_le_add (mul_le_of_le_one_right hp hu.2)
         (mul_le_of_le_one_right hq hv.2)) (mul_le_of_le_one_right hr hw.2)).trans_eq sum⟩
  have v := bound (mul_nonneg a d) (mul_nonneg b d) r (by ring)
    (hf (some (nextDown s x))) (hf (some (nextStay s x))) (hf none)
  simp only [expectedStep]
  delta mix
  constructor <;> linarith [v.1,v.2]

private structure Accurate {N : ℕ} (s : Stage X L) (g : X → Gates N) (ε η : ℝ) : Prop where
  minus : ∀ x, |(Gates.minus (g x) : ℝ) / Gates.scale (g x) - downAt s x| ≤ ε
  keep : ∀ x, |(Gates.keep (g x) : ℝ) / Gates.scale (g x) - (downAt s x + stayAt s x)| ≤ ε
  dummy : ∀ x, |fraction N (Gates.dummy (g x)) - s.dummy| ≤ η

private theorem one {s : Stage X L} {old new : X → ℝ} (h : s.Valid old new)
    {N : ℕ} [NeZero N] {g : X → Gates N} {ε η : ℝ} (cert : Accurate s g ε η)
    (he : 0 ≤ ε) (hd : 0 ≤ η) {f : Option X → ℝ} (hf : Test f) (x : Option X) :
    |(step s g x).mean f - expectedStep s f x| ≤ (ε + 1/N) + (ε + 1/N) + η := by
  cases x with
  | none =>
    rw [step,Game.mean_pure,expectedStep,sub_self,abs_zero]
    positivity
  | some y =>
    obtain ⟨a,b,c,_,_⟩ := rates h y
    let v := g y
    let m := cut N (Gates.scale v) (Gates.minus v)
    let k := cut N (Gates.scale v) (Gates.keep v)
    have lo := le_add_of_nonneg_right (a := downAt s y) b
    have hm : |fraction N m - downAt s y| ≤ ε + 1/N :=
      cut_error (Gates.pos v) (lo.trans c) (cert.minus y)
    have hk : |fraction N k - (downAt s y + stayAt s y)| ≤ ε + 1/N :=
      cut_error (Gates.pos v) c (cert.keep y)
    have hmin : |fraction N (min m k) - downAt s y| ≤ ε + 1/N := by
      rcases le_total m k with lt | lt
      · rwa [min_eq_left lt]
      rw [min_eq_right lt,abs_sub_le_iff]
      have le : fraction N k ≤ fraction N m :=
        div_le_div_of_nonneg_right (Nat.cast_le.mpr lt) (Nat.cast_nonneg _)
      rw [abs_sub_le_iff] at hm hk
      constructor <;> linarith
    have hdummy : 0 ≤ fraction N (Gates.dummy v) ∧ fraction N (Gates.dummy v) ≤ 1 :=
      ⟨div_nonneg (Nat.cast_nonneg _) (Nat.cast_nonneg _),
        (div_le_one (by exact_mod_cast NeZero.pos N : (0 : ℝ) < N)).mpr
          (Nat.cast_le.mpr (Gates.fits v))⟩
    rw [step,exact_word,expectedStep]
    exact (perturb a lo c hdummy (hf _) (hf _) (hf none)).trans
      (add_le_add (add_le_add hmin hk) (cert.dummy y))

end
end Whiteout.CoinStage
