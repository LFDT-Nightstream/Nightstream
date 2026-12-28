import tests.Whiteout.CoinExp
import tests.Whiteout.CoinPayload
import tests.Whiteout.CoinTail
import tests.Whiteout.CoinBudget

/-! # Independent starting pair for a create attempt and its countable target -/

namespace Whiteout.CoinVector
open Whiteout.Privacy
noncomputable section

run_cmd do
  for m in [`CoinCdt,`CoinTail,`CoinExp,`CoinCoset,`CoinExponent,`CoinPayload,
      `CoinBudget,`CoinTransport] do
    let ns := Lean.mkPrivateNameCore (`tests.Whiteout ++ m) (`Whiteout ++ m)
    let hidden := if m == `CoinCoset then [`raw,`split,`value] else if m == `CoinTail then [`normalized] else []
    Lean.Elab.Command.modifyScope fun s => { s with openDecls := .simple ns hidden :: s.openDecls }

private def liftLaw (f : ℤ → ℝ) := raw f / raw (fun _ => 1)

private theorem summable_lift (f : ℤ → ℝ) (hf : Test f) : Summable (point f) := by
  have ps := (small_rays f hf (fun j => split (.inr (.inl j))) (fun _ => Or.inl rfl)).1
  have ns := (small_rays f hf (fun j => split (.inr (.inr j))) (fun _ => Or.inr rfl)).1
  have sum : Summable (fun i : ℕ ⊕ ℕ => point f (split (.inr i))) := Summable.sum _ ps ns
  exact split.summable_iff.mp (Summable.sum (fun i => point f (split i)) (hasSum_fintype _).summable sum)

private theorem lift_range (f : ℤ → ℝ) (hf : Test f) : 0 ≤ liftLaw f ∧ liftLaw f ≤ 1 := by
  let g := fun _ : ℤ => (1:ℝ)
  have hg : Test g := fun _ => ⟨zero_le_one,le_rfl⟩
  have pos : 0 ≤ raw f := tsum_nonneg fun i => mul_nonneg (Real.exp_nonneg _) (hf _).1
  have le : raw f ≤ raw g := (summable_lift f hf).tsum_le_tsum (fun i =>
    mul_le_mul_of_nonneg_left (hf (4*i)).2 (Real.exp_nonneg _)) (summable_lift g hg)
  exact ⟨div_nonneg pos (pos.trans le),div_le_one_of_le₀ le (pos.trans le)⟩

private def prod (law : (ℤ → ℝ) → ℝ) : (n : ℕ) → ((Fin n → ℤ) → ℝ) → ℝ :=
  Nat.rec (motive := fun n => ((Fin n → ℤ) → ℝ) → ℝ) (fun f => f Fin.elim0)
    fun _ tail f => law (fun a => tail (fun x => f (Fin.cons (α := fun _ => ℤ) a x)))

private theorem range_prod (law : (ℤ → ℝ) → ℝ)
    (range : ∀ f, Test f → 0 ≤ law f ∧ law f ≤ 1)
    (n : ℕ) (f : (Fin n → ℤ) → ℝ) (hf : Test f) :
    0 ≤ prod law n f ∧ prod law n f ≤ 1 := by
  induction n with
  | zero => exact hf _
  | succ n ih => exact range _ fun _ => ih _ fun _ => hf _

private theorem tensor (d : Game ℤ) (law : (ℤ → ℝ) → ℝ) (e : ℝ)
    (range : ∀ f, Test f → 0 ≤ law f ∧ law f ≤ 1)
    (h : ∀ f, Test f → |d.mean f - law f| ≤ e)
    (n : ℕ) (f : (Fin n → ℤ) → ℝ) (hf : Test f) :
    |(independent d n).mean f - prod law n f| ≤ n * e := by
  induction n with
  | zero =>
    change |(Game.pure Fin.elim0).mean f - f Fin.elim0| ≤ _
    rw [Game.mean_pure,sub_self,abs_zero,Nat.cast_zero,zero_mul]
  | succ n ih =>
    let add := Fin.cons (α := fun _ => ℤ) (n := n)
    let k := fun a => prod law n (fun v => f (add a v))
    change |(d.bind fun a => (independent d n).map (add a)).mean f - law k| ≤ _
    rw [Game.mean_bind,Nat.cast_succ,add_mul,one_mul]
    refine (abs_sub_le _ (d.mean k) _).trans (add_le_add ?_
      (h _ (fun a => range_prod law range n (fun v => f (add a v)) (fun _ => hf _))))
    rw [← d.mean_const (n * e)]
    apply Game.mean_error
    intro a
    rw [Game.map,Game.mean_bind]
    simp only [Game.mean_pure]
    exact ih _ fun _ => hf _

private def drawLift := Game.uniform fun u => Game.pure (start u)
private def drawTrial := trial (mantissa (fun v => (ref v).1)) (shift (fun v => (ref v).2))
private theorem quarter : 1/4 ≤ success drawTrial := acceptance _ _ all_inputs
private def normalizeTrial (d : Game (Option ℤ)) (h : 1/4 ≤ success d) : Game ℤ :=
  normalized d (quarter_pos h)

private theorem meanTrial (d : Game (Option ℤ)) (h : 1/4 ≤ success d) (f : ℤ → ℝ) :
    (normalizeTrial d h).mean f = given d f := normalized_mean d _ f

private def drawPayload : Game ℤ := normalizeTrial drawTrial quarter

private theorem coordinate (f : ℤ → ℝ) (hf : Test f) :
    |drawPayload.mean f - gaussian f| ≤ 936 * (1/2^193) := by
  rw [drawPayload,meanTrial]
  exact returned _ _ all_inputs f hf

private abbrev C := Fin 64 → ℤ
private abbrev Z := Fin 1410304 → ℤ

private def initialPair : Game (C × Z) :=
  (independent drawLift 64).bind fun c => (independent drawPayload 1410304).map (Prod.mk c)

private def targetPair (f : C × Z → ℝ) :=
  prod liftLaw 64 fun c => prod gaussian 1410304 (fun z => f (c,z))

private theorem joint (f : C × Z → ℝ) (hf : Test f) :
    |initialPair.mean f - targetPair f| ≤ initCost := by
  let test := fun c => prod gaussian 1410304 (fun z => f (c,z))
  have h := tensor drawLift liftLaw _ lift_range start_full 64 test
    (fun c => range_prod gaussian gaussian_unit 1410304 _ fun _ => hf _)
  have step (c : C) :
      |((independent drawPayload 1410304).map (Prod.mk c)).mean f - test c| ≤
        (↑(1410304:ℕ):ℝ) * (936 * (1/2^193)) := by
    rw [Game.map,Game.mean_bind]
    simp only [Game.mean_pure]
    exact tensor drawPayload gaussian (936 * (1/2^193)) gaussian_unit coordinate 1410304 (fun z => f (c,z)) (fun z => hf (c,z))
  rw [initialPair,Game.mean_bind]
  have b := (independent drawLift 64).mean_error (e := fun _ => (↑(1410304:ℕ):ℝ) * (936 * (1/2^193))) step
  rw [Game.mean_const] at b
  exact ((abs_sub_le _ _ _).trans (add_le_add b h)).trans (by norm_num [initCost])

private theorem starting {X : Type} (place : C × Z → Option X) (p : X → ℝ)
    (dens : ∀ f, Test f → Limited f → targetPair (f ∘ place) = value p f) :
    Approx (initialPair.map place) p initCost := by
  intro f hf fin
  rw [Game.map,Game.mean_bind,← dens f hf fin]
  simp only [Game.mean_pure]
  exact joint _ fun _ => hf _

end
end Whiteout.CoinVector
