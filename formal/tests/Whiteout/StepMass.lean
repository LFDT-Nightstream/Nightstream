import tests.Whiteout.CoinVector

/-! # Joint lift and payload density for the starting pair -/

namespace Whiteout.StepMass
open Whiteout.Privacy Whiteout.Sampler
noncomputable section

run_cmd do
  for m in [`CoinVector,`CoinTransport,`CoinTail,`CoinCoset] do
    let ns := Lean.mkPrivateNameCore (`tests.Whiteout ++ m) (`Whiteout ++ m)
    let hidden := if m == `CoinCoset then [`value,`split,`raw] else []
    Lean.Elab.Command.modifyScope fun s => { s with openDecls := .simple ns hidden :: s.openDecls }

private theorem sum_pair {X Y : Type} {p : X → ℝ} {q : Y → ℝ} {a b : ℝ}
    (hp : HasSum p a) (hq : HasSum q b) (pp : 0 ≤ p) (pq : 0 ≤ q) :
    HasSum (fun z : X × Y => p z.1 * q z.2) (a*b) :=
  hp.mul hq (hp.summable.mul_of_nonneg hq.summable pp pq)

private theorem sum_prod {n : ℕ} (w : Fin n → ℤ → ℝ)
    (hw : ∀ j, Summable (w j)) (hp : ∀ j, 0 ≤ w j) :
    HasSum (fun x : Fin n → ℤ => ∏ j, w j (x j)) (∏ j, ∑' a, w j a) := by
  induction n with
  | zero => simp
  | succ n ih =>
    let e := Fin.consEquiv (n := n) (fun _ => ℤ)
    have ht := ih (fun j => w j.succ) (fun j => hw j.succ) (fun j => hp j.succ)
    have pos : 0 ≤ (fun x : Fin n → ℤ => ∏ j, w j.succ (x j)) :=
      fun x => Finset.prod_nonneg fun j _ => hp _ _
    rw [Fin.prod_univ_succ]
    apply e.hasSum_iff.mp
    refine (sum_pair (hw 0).hasSum ht (hp 0) pos).congr_fun ?_
    intro x
    simp only [Function.comp_apply,e,Fin.consEquiv_apply,Fin.prod_univ_succ,Fin.cons_zero,Fin.cons_succ]

private theorem summable_shift (r : ℤ) : Summable (weight (1/16) 0 r) := by
  have inj : Function.Injective fun i : ℤ => 4*i+r := by
    intro i j h
    change 4*i+r = 4*j+r at h
    omega
  refine Summable.of_nonneg_of_le (fun _ => Real.exp_nonneg _) ?_
    (summable_kernel.comp_injective inj)
  intro i
  delta weight
  simp only [Function.comp_apply,kernel,Real.exp_le_exp,Int.cast_add,Int.cast_mul,Int.cast_ofNat]
  linarith only [sq_nonneg (4*(i:ℝ)+r)]

private def denom (r : C) : ℝ :=
  (∏ j, theta (r j)) * normalizer ^ Nat.card (Fin 1410304)

private def mass (r : C) (x : C × Z) : ℝ :=
  ((∏ j, weight (1/16) 0 (r j) (x.1 j)) * (∏ i, kernel (x.2 i))) / denom r

private theorem denom_pos (r : C) : 0 < denom r := by
  have pos : 0 < normalizer := lt_of_lt_of_le (by norm_num) denominator_lower
  refine mul_pos (Finset.prod_pos ?_) (pow_pos pos _)
  intro j _
  exact (summable_shift (r j)).tsum_pos (fun _ => Real.exp_nonneg _) 0 (Real.exp_pos _)

private theorem normal (r : C) : (∀ x, 0 ≤ mass r x) ∧ ∑' x, mass r x = 1 := by
  have hc := sum_prod (fun j => weight (1/16) 0 (r j)) (fun j => summable_shift (r j))
    (fun _ _ => Real.exp_nonneg _)
  have hz := sum_prod (fun _ : Fin 1410304 => kernel) (fun _ => summable_kernel)
    (fun _ _ => Real.exp_nonneg _)
  rw [Finset.prod_const,Finset.card_univ,← Nat.card_eq_fintype_card] at hz
  have pc : 0 ≤ (fun c : C => ∏ j, weight (1/16) 0 (r j) (c j)) :=
    fun _ => Finset.prod_nonneg fun _ _ => Real.exp_nonneg _
  have pz : 0 ≤ (fun z : Z => ∏ i, kernel (z i)) :=
    fun _ => Finset.prod_nonneg fun _ _ => Real.exp_nonneg _
  have h := sum_pair hc hz pc pz
  exact ⟨fun x => div_nonneg (mul_nonneg (pc x.1) (pz x.2)) (denom_pos r).le,
    (h.div_const (denom r)).tsum_eq.trans (div_self (denom_pos r).ne')⟩

private theorem pair {X Y : Type} {p : X → ℝ} {q : Y → ℝ}
    (hp : Summable p) (hq : Summable q) (pp : 0 ≤ p) (pq : 0 ≤ q)
    (a b : ℝ) (f : X × Y → ℝ) (hf : Test f) :
    (∑' x, p x * ((∑' y, q y * f (x,y)) / b)) / a =
      (∑' z, p z.1 * q z.2 * f z) / (a*b) := by
  have pos (z : X × Y) : 0 ≤ p z.1 * q z.2 := mul_nonneg (pp _) (pq _)
  have h : Summable (fun z : X × Y => p z.1 * q z.2 * f z) :=
    Summable.of_nonneg_of_le (fun z => mul_nonneg (pos z) (hf z).1)
      (fun z => mul_le_of_le_one_right (pos z) (hf z).2) (hp.mul_of_nonneg hq pp pq)
  rw [h.tsum_prod,mul_comm a b,← div_div]
  apply congrArg (· / a)
  rw [← tsum_div_const]
  apply tsum_congr
  intro x
  simp only [mul_assoc,tsum_mul_left,mul_div_assoc]

private theorem prod_law (law : (ℤ → ℝ) → ℝ) (u : ℤ → ℤ) (w : ℤ → ℝ)
    (hw : Summable w) (hp : 0 ≤ w) (d : ℝ)
    (hl : ∀ f, law f = (∑' a, w a * f (u a)) / d)
    (n : ℕ) (f : (Fin n → ℤ) → ℝ) (hf : Test f) :
    prod law n f =
      (∑' x : Fin n → ℤ, (∏ j, w (x j)) * f (u ∘ x)) / d^n := by
  induction n with
  | zero =>
    rw [(hasSum_unique _).tsum_eq]
    change f Fin.elim0 = _
    simp
    exact congrArg f (Subsingleton.elim _ _)
  | succ n ih =>
    let e := Fin.consEquiv (n := n) (fun _ => ℤ)
    let q := fun x : Fin n → ℤ => ∏ j, w (x j)
    let g := fun z : ℤ × (Fin n → ℤ) => f (u ∘ e z)
    have hq : Summable q := (sum_prod (fun _ : Fin n => w) (fun _ => hw) (fun _ => hp)).summable
    have pq : 0 ≤ q := fun _ => Finset.prod_nonneg fun _ _ => hp _
    have h := pair hw hq hp pq d (d^n) g (fun _ => hf _)
    change law (fun a => prod law n (fun x => f (Fin.cons (α := fun _ => ℤ) a x))) = _
    rw [hl]
    refine Eq.trans ?_ (h.trans ?_)
    · apply congrArg (· / d)
      apply tsum_congr
      intro a
      rw [ih _ (fun _ => hf _)]
      simp only [q,g,e,Fin.consEquiv_apply,Fin.comp_cons]
    · rw [pow_succ',← e.tsum_eq (fun x => (∏ j, w (x j)) * f (u ∘ x))]
      apply congrArg (· / (d * d^n))
      apply tsum_congr
      intro z
      simp only [q,g,e,Fin.consEquiv_apply,Fin.prod_univ_succ,Fin.cons_zero,Fin.cons_succ]

private theorem lift_law (f : ℤ → ℝ) :
    liftLaw f = (∑' a, weight (1/16) 0 0 a * f (4*a)) / theta 0 := by
  have h (i : ℤ) : Real.exp ((i:ℝ)^2 * (-1/2)) = weight (1/16) 0 0 i := by
    delta weight
    congr 1
    ring
  delta liftLaw theta
  simp only [raw,point,h,mul_one,total]

private theorem pair_law (n : ℕ) (f : C × (Fin n → ℤ) → ℝ) (hf : Test f) :
    (prod liftLaw 64 fun c => prod gaussian n fun z => f ((fun j => c j / 4),z)) =
      (∑' x : C × (Fin n → ℤ),
        ((∏ j, weight (1/16) 0 0 (x.1 j)) * (∏ i, kernel (x.2 i))) * f x) /
        (theta 0 ^ 64 * normalizer ^ n) := by
  let w := weight (1/16) 0 0
  have hw : Summable w := by simpa only [Int.cast_zero,w] using summable_shift 0
  let p := fun c : C => ∏ j, w (c j)
  let q := fun z : Fin n → ℤ => ∏ i, kernel (z i)
  have hc : Summable p := (sum_prod (fun _ : Fin 64 => w) (fun _ => hw)
    (fun _ _ => Real.exp_nonneg _)).summable
  have hz : Summable q := (sum_prod (fun _ : Fin n => kernel) (fun _ => summable_kernel)
    (fun _ _ => Real.exp_nonneg _)).summable
  have pc : 0 ≤ p := fun _ => Finset.prod_nonneg fun _ _ => Real.exp_nonneg _
  have pz : 0 ≤ q := fun _ => Finset.prod_nonneg fun _ _ => Real.exp_nonneg _
  have lift := prod_law liftLaw (4*·) w hw (fun _ => Real.exp_nonneg _) _ lift_law
  have payload := prod_law gaussian id kernel summable_kernel (fun _ => Real.exp_nonneg _)
    normalizer (fun _ => rfl)
  rw [lift _ _ (fun _ => range_prod gaussian gaussian_unit n _ fun _ => hf _)]
  refine Eq.trans ?_ (pair hc hz pc pz (theta 0 ^ 64) (normalizer ^ n) f hf)
  apply congrArg (· / theta 0 ^ 64)
  apply tsum_congr
  intro c
  rw [payload _ _ (fun _ => hf _)]
  simp only [Function.comp_apply,Int.mul_ediv_cancel_left _ (by decide : (4:ℤ) ≠ 0),Function.id_comp]
  rfl

private def place (c : C × Z) : Option (C × Z) := some ((fun j => c.1 j / 4),c.2)

private theorem density_value {X : Type} (p : X → ℝ) (hp : ∑' x, p x = 1)
    (f : Option X → ℝ) (hl : Limited f) :
    (∑' x, p x * f (some x)) = value p f := by
  have hs : Summable p := by
    by_contra h
    exact one_ne_zero (hp.symm.trans (tsum_eq_zero_of_not_summable h))
  obtain ⟨t,ht⟩ := hl
  have ht' : Summable (fun x => p x * (f (some x) - f none)) :=
    summable_of_ne_finset_zero (s := t) fun x hx => by rw [ht x hx,sub_self,mul_zero]
  have h := (hs.mul_right (f none)).tsum_add ht'
  simpa only [← mul_add,add_sub_cancel,tsum_mul_right,hp,one_mul,value] using h

private theorem placed (f : Option (C × Z) → ℝ) (hf : Test f) (hl : Limited f) :
    targetPair (f ∘ place) = value (mass 0) f := by
  refine Eq.trans (pair_law 1410304 (fun x => f (some x)) (fun x => hf _)) ?_
  rw [← density_value _ (normal 0).2 f hl]
  simp only [mass,denom,Pi.zero_apply,Int.cast_zero,Finset.prod_const,Finset.card_univ,
    Nat.card_eq_fintype_card,Fintype.card_fin,div_mul_eq_mul_div,tsum_div_const]

end
end Whiteout.StepMass
