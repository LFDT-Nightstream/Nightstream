import tests.Whiteout.CoinRays
import tests.Whiteout.CoinTail

/-! # Full and one-sided Gaussian sums behind transport rays -/

namespace Whiteout.CoinRayTail
noncomputable section

run_cmd do
  for m in [`CoinRays,`CoinTail] do
    let ns := Lean.mkPrivateNameCore (`tests.Whiteout ++ m) (`Whiteout ++ m)
    Lean.Elab.Command.modifyScope fun s => { s with openDecls := .simple ns [] :: s.openDecls }

run_cmd do
  let ns := Lean.mkPrivateNameCore `tests.Whiteout.CoinRays `Whiteout.CoinRays
  Lean.Elab.Command.modifyScope fun s =>
    { s with openDecls := .explicit `fromQ192 (ns ++ `decode) :: s.openDecls }

-- akita-zk-prover/src/gaussian/transport/steps.rs:119–160 at 5658dae258a29b1d407a54559b15ae7ae068dc04
private def gap (h n a b : ℝ) := (b-a)*((b+a)*h + 2*n)
private def term (sq h n a b : ℝ) := Real.exp (-(gap h n a b) / (32*sq))
private def rate (sq h n b step : ℝ) :=
  Real.exp (-(step * ((2*b + step)*h + 2*n)) / (32*sq))
private def decay (sq h : ℝ) := Real.exp (-(32*h) / (32*sq))

private def later (sq h n a b step : ℝ) (i : ℕ) :=
  term sq h n a (b + step * ((i : ℝ)+1))

private def admissible (h n b step : ℝ) :=
  (step = 4 ∨ step = -4) ∧ -(8*h) ≤ step * (b*h+n)

variable {sq h n a b step : ℝ} {w r d : Seed}

private theorem path (orient : admissible h n b step)
    (hw : Seed.ideal w = term sq h n a b) (hr : Seed.ideal r = rate sq h n b step)
    (hd : Seed.ideal d = decay sq h) (i : ℕ) :
    (idealPath w r d i).1 = term sq h n a (b + step*i) ∧
    (idealPath w r d i).2 = rate sq h n (b + step*i) step := by
  induction i with
  | zero =>
    rw [Nat.cast_zero,mul_zero,add_zero]
    exact ⟨hw,hr⟩
  | succ i ih =>
    change (idealPath w r d i).1 * (idealPath w r d i).2 = _ ∧
      (idealPath w r d i).2 * Seed.ideal d = _
    rw [ih.1,ih.2,hd,Nat.cast_succ]
    constructor
    · rw [term,rate,← Real.exp_add,term,← add_div,gap,gap]
      congr 2
      ring
    · rw [rate,decay,← Real.exp_add,rate,← add_div]
      congr 2
      rcases orient.1 with e | e <;> rw [e] <;> ring

private theorem finite_ray (orient : admissible h n b step)
    (hw : Seed.ideal w = term sq h n a b) (hr : Seed.ideal r = rate sq h n b step)
    (hd : Seed.ideal d = decay sq h) :
    idealRay w r d = ∑ i ∈ Finset.range 21, later sq h n a b step i := by
  apply Finset.sum_congr rfl
  intro i _
  rw [(path orient hw hr hd (i+1)).1,Nat.cast_succ,later]

private theorem outward (orient : admissible h n b step) (j : ℕ)
    : (86 + 4*(j : ℝ))*h ≤ |(b + step*(22+j))*h + n| := by
  have o := orient.2
  rcases orient.1 with e | e <;> rw [e] at o ⊢
  · exact le_trans (by linarith) (le_abs_self _)
  · exact le_trans (by linarith) (neg_le_abs _)

private theorem tail_outward (o : (step = 4 ∨ step = -4) ∧ 0 ≤ step * (b*h+n)) (j : ℕ) :
    (88 + 4*(j : ℝ))*h ≤ |(b + step*(22+j))*h + n| := by
  obtain ⟨e | e,ho⟩ := o <;> rw [e] at ho ⊢
  · exact le_trans (by linarith) (le_abs_self _)
  · exact le_trans (by linarith) (neg_le_abs _)

private theorem exponent_decay (positive : 0 < sq) (bound : sq ≤ h)
    (orient : admissible h n b step) (hw : Seed.ideal w = term sq h n a b) (j : ℕ) :
    -(gap h n a (b + step*((j : ℝ)+22))) / (32*sq) ≤ -128 + j*(-1) := by
  have init : 0 ≤ gap h n a b := by
    have u : term sq h n a b ≤ 1 := hw ▸ (le_abs_self _).trans (Seed.bound w)
    rw [term,Real.exp_le_one_iff,div_le_iff₀ (by positivity),zero_mul] at u
    exact neg_nonpos.mp u
  have shifted : gap h n a (b + step*((j : ℝ)+22)) =
      gap h n a b + 2*((j : ℝ)+22)*(step*(b*h+n)) + 16*(j+22:ℝ)^2*h := by
    rw [gap,gap]
    rcases orient.1 with e | e <;> rw [e] <;> ring
  have z := mul_le_mul_of_nonneg_left orient.2 (by positivity : (0 : ℝ) ≤ 2*((j:ℝ)+22))
  have j0 : 0 ≤ (j : ℝ) := by positivity
  have hp := positive.trans_le bound
  rw [div_le_iff₀ (by positivity),shifted]
  linarith [mul_nonneg (sq_nonneg (j : ℝ)) hp.le,mul_nonneg j0 hp.le,
    mul_le_mul_of_nonneg_left bound j0]

private def envelope (i : ℕ) := 1 / 2^184 * (1/2 : ℝ)^i

private theorem discarded (positive : 0 < sq) (bound : sq ≤ h)
    (orient : admissible h n b step) (hw : Seed.ideal w = term sq h n a b)
    (j : ℕ) : later sq h n a b step (j+21) ≤ envelope j := by
  have half : Real.exp (-1) ≤ 1 / 2 := by
    rw [Real.exp_neg,← one_div]
    exact one_div_le_one_div_of_le (by positivity) (by linarith [Real.add_one_le_exp 1])
  rw [later,term,Nat.cast_add,Nat.cast_ofNat,show (j : ℝ) + 21 + 1 = j+22 by ring]
  refine (Real.exp_monotone (exponent_decay positive bound orient hw j)).trans ?_
  rw [Real.exp_add,Real.exp_nat_mul]
  exact mul_le_mul first_tail (pow_le_pow_left₀ (Real.exp_nonneg _) half j)
    (pow_nonneg (Real.exp_nonneg _) _) (by positivity)

private theorem approximation (positive : 0 < sq) (bound : sq ≤ h)
    (orient : admissible h n b step) (hw : Seed.ideal w = term sq h n a b)
    (hr : Seed.ideal r = rate sq h n b step) (hd : Seed.ideal d = decay sq h) :
    Summable (later sq h n a b step) ∧
    |idealRay w r d - ∑' j, later sq h n a b step j| ≤ 2 / 2^184 := by
  let f := later sq h n a b step
  have henv : Summable envelope :=
    (summable_geometric_of_lt_one (by norm_num : (0 : ℝ) ≤ 1/2) (by norm_num)).mul_left _
  have g (j : ℕ) : 0 ≤ f (j+21) := Real.exp_nonneg _
  have le := discarded positive bound orient hw
  have tail := Summable.of_nonneg_of_le g le henv
  have s : Summable f := (summable_nat_add_iff 21).mp tail
  refine ⟨s,?_⟩
  change |idealRay w r d - ∑' j, f j| ≤ _
  rw [finite_ray orient hw hr hd,← s.sum_add_tsum_nat_add 21]
  change |(∑ i ∈ Finset.range 21, f i) - (_ + _)| ≤ _
  rw [sub_add_cancel_left,abs_neg,abs_of_nonneg (tsum_nonneg g)]
  refine (tail.tsum_le_tsum le henv).trans ?_
  unfold envelope
  rw [tsum_mul_left,tsum_geometric_of_lt_one (by norm_num) (by norm_num)]
  norm_num

private theorem ideal_bound (w r d : Seed) : |idealRay w r d| ≤ 21 := by
  refine (Finset.abs_sum_le_sum_abs _ _).trans
    ((Finset.sum_le_card_nsmul _ _ (1 : ℝ) (fun i _ => (updates w r d (i+1)).2.1)).trans ?_)
  norm_num

private theorem whole_bound {z : ℝ} {m : ℕ} (hm : m ≤ 2) (w d : Seed)
    (ratios : Fin m → Seed)
    (tail : |Seed.ideal w + (∑ i, idealRay w (ratios i) d) - z| ≤ omitted) :
    |z| ≤ 50 := by
  have u : |∑ i, idealRay w (ratios i) d| ≤ 2*21 := by
    refine (Finset.abs_sum_le_sum_abs _ _).trans
      ((Finset.sum_le_card_nsmul _ _ (21:ℝ) (fun i _ => ideal_bound _ _ _)).trans ?_)
    rw [Finset.card_univ,Fintype.card_fin,nsmul_eq_mul]
    exact mul_le_mul_of_nonneg_right (by exact_mod_cast hm) (by norm_num)
  have w1 := abs_le.mp (Seed.bound w)
  have tail' := abs_le.mp tail
  have u' := abs_le.mp u
  have tiny : omitted ≤ 1 := by norm_num [omitted]
  rw [abs_le]
  constructor <;> linarith

private def oneTarget (sq h n a b step : ℝ) :=
  ∑' i : ℕ, term sq h n a (b + step * i)
private def fullTarget (sq h n a b : ℝ) :=
  ∑' i : ℤ, term sq h n a (b + 4 * i)

private theorem head_and_rest (s : Summable (later sq h n a b step)) :
    Summable (fun i : ℕ => term sq h n a (b + step*i)) ∧
    oneTarget sq h n a b step = term sq h n a b + ∑' i, later sq h n a b step i := by
  let f := fun i : ℕ => term sq h n a (b + step*i)
  have eq : (fun i => f (i+1)) = later sq h n a b step := by
    funext i
    simp only [f,Nat.cast_succ,later]
  have sm : Summable f := (summable_nat_add_iff 1).mp (eq.symm ▸ s)
  refine ⟨sm,?_⟩
  change (∑' i, f i) = _
  rw [← sm.sum_add_tsum_nat_add 1,eq,Finset.sum_range_one]
  simp only [f,Nat.cast_zero,mul_zero,add_zero]

private theorem full_split (left : Summable (later sq h n a b (-4)))
    (right : Summable (later sq h n a b 4)) :
    fullTarget sq h n a b = term sq h n a b +
      ((∑' j, later sq h n a b (-4) j) + ∑' j, later sq h n a b 4 j) := by
  let f := fun i : ℤ => term sq h n a (b + 4*i)
  have e : (fun i : ℕ => f i) = fun i : ℕ => term sq h n a (b + 4*i) := by
    funext i
    simp only [f,Int.cast_natCast]
  have e' : (fun i : ℕ => f (-(i+1))) = later sq h n a b (-4) := by
    funext i
    simp only [f,later,Int.cast_neg,Int.cast_add,Int.cast_natCast,Int.cast_one,mul_neg,neg_mul]
  have z := tsum_of_nat_of_neg_add_one (f := f)
    (by rw [e]; exact (head_and_rest right).1) (by rw [e']; exact left)
  rw [e,e'] at z
  change fullTarget sq h n a b = oneTarget sq h n a b 4 +
    ∑' j, later sq h n a b (-4) j at z
  rw [z,(head_and_rest right).2]
  ring

private theorem full_left (center : |b*h+n| ≤ 2*h) : admissible h n b (-4) :=
  ⟨Or.inr rfl,by linarith [(abs_le.mp center).2]⟩

private theorem full_right (center : |b*h+n| ≤ 2*h) : admissible h n b 4 :=
  ⟨Or.inl rfl,by linarith [(abs_le.mp center).1]⟩

private def pair (left right : Seed) (i : Fin 2) := if i.val = 0 then left else right

private def full (sq h n a b : ℝ) (positive : 0 < sq) (bound : sq ≤ h)
    (center : |b*h+n| ≤ 2*h) (w left right d : Seed)
    (hw : Seed.ideal w = term sq h n a b) (hl : Seed.ideal left = rate sq h n b (-4))
    (hr : Seed.ideal right = rate sq h n b 4) (hd : Seed.ideal d = decay sq h) : Series := by
  have l := approximation positive bound (full_left center) hw hl hd
  have r' := approximation positive bound (full_right center) hw hr hd
  have near : |Seed.ideal w + (∑ i, idealRay w (pair left right i) d) -
      fullTarget sq h n a b| ≤ omitted := by
    rw [hw,full_split l.1 r'.1,Fin.sum_univ_two,add_sub_add_left_eq_sub]
    change |idealRay w left d + idealRay w right d - _| ≤ _
    rw [add_sub_add_comm]
    refine (abs_add_le _ _).trans ((add_le_add l.2 r'.2).trans ?_)
    norm_num [omitted]
  exact Series.mk 2 le_rfl w (pair left right) d (fullTarget sq h n a b)
    (whole_bound le_rfl _ _ _ near) near

private def side (sq h n b step : ℝ) (positive : 0 < sq) (bound : sq ≤ h)
    (direction : step = 4 ∨ step = -4) (away : 0 ≤ step * (b*h+n)) (w r d : Seed)
    (hw : Seed.ideal w = term sq h n 0 b) (hr : Seed.ideal r = rate sq h n b step)
    (hd : Seed.ideal d = decay sq h) : Series := by
  have orient : admissible h n b step := ⟨direction,by linarith⟩
  have l := approximation positive bound orient hw hr hd
  have near : |Seed.ideal w + (∑ _i : Fin 1, idealRay w r d) -
      oneTarget sq h n 0 b step| ≤ omitted := by
    rw [hw,(head_and_rest l.1).2,add_sub_add_left_eq_sub,Fin.sum_univ_one]
    exact l.2.trans (by norm_num [omitted])
  exact Series.mk 1 (by decide) w (fun _ => r) d (oneTarget sq h n 0 b step)
    (whole_bound (by decide : 1 ≤ 2) w d (fun _ => r) near) near

private theorem peak_center (positive : 0 < sq) (low : sq ≤ h) (high : h ≤ 2*sq)
    (center : |b*h+n| ≤ 2*h) (a : ℝ) : 3/4 ≤ term sq h n a b := by
  have hp : 0 < h := positive.trans_le low
  have bound := pow_le_pow_left₀ (abs_nonneg _) center 2
  rw [sq_abs] at bound
  have hg : gap h n a b ≤ 4*h := by
    refine le_of_mul_le_mul_right ?_ hp
    rw [gap]
    linarith [sq_nonneg (a*h+n)]
  refine le_trans ?_ (Real.add_one_le_exp _)
  rw [← sub_le_iff_le_add,le_div_iff₀ (by positivity)]
  linarith

private theorem full_lower (positive : 0 < sq) (low : sq ≤ h) (high : h ≤ 2*sq)
    (center : |b*h+n| ≤ 2*h) (w : Seed) (hw : Seed.ideal w = term sq h n a b) :
    3/4 ≤ fullTarget sq h n a b := by
  have both (e : ℝ) (o : admissible h n b e) : Summable (later sq h n a b e) := by
    have henv : Summable envelope :=
      (summable_geometric_of_lt_one (by norm_num : (0 : ℝ) ≤ 1/2) (by norm_num)).mul_left _
    exact (summable_nat_add_iff 21).mp (Summable.of_nonneg_of_le
      (fun _ => Real.exp_nonneg _) (discarded positive low o hw) henv)
  rw [full_split (both _ (full_left center)) (both _ (full_right center))]
  exact (peak_center positive low high center a).trans (le_add_of_nonneg_right
    (add_nonneg (tsum_nonneg fun _ => Real.exp_nonneg _) (tsum_nonneg fun _ => Real.exp_nonneg _)))

private def start (h n : ℝ) (peak offset : ℤ) : ℤ :=
  let above := peak + (offset-peak)%4
  if (above : ℝ)*h+n > 2*h then above-4 else above

private theorem closest {peak : ℤ} (offset : ℤ) (hp : 0 < h)
    (nearest : |(peak : ℝ)*h+n| ≤ h/2) :
    |(start h n peak offset : ℝ)*h+n| ≤ 2*h ∧
    ∃ j : ℤ, start h n peak offset = offset + 4*j := by
  let above := peak + (offset-peak)%4
  have hh : (peak : ℝ) ≤ above := by exact_mod_cast (show peak ≤ above by unfold above; omega)
  have hu : (above : ℝ) ≤ peak + 3 := by
    exact_mod_cast (show above ≤ peak + 3 by unfold above; omega)
  have lo := mul_le_mul_of_nonneg_right hh hp.le
  have up := mul_le_mul_of_nonneg_right hu hp.le
  have u := abs_le.mp nearest
  change |(↑(if (above : ℝ)*h+n > 2*h then above-4 else above) : ℝ)*h+n| ≤ 2*h ∧
    ∃ j : ℤ, (if (above : ℝ)*h+n > 2*h then above-4 else above) = offset + 4*j
  split
  · constructor
    · rw [Int.cast_sub,Int.cast_ofNat,abs_le]
      constructor <;> linarith
    · exact ⟨-((offset-peak)/4)-1,by unfold above; omega⟩
  · constructor
    · rw [abs_le]
      constructor <;> linarith
    · exact ⟨-((offset-peak)/4),by unfold above; omega⟩

private theorem class_weight {κ τ : ℝ} {i : ℤ} (r : ℝ) (j : ℤ)
    (kh : h = 16*sq*κ) (nh : n = 16*sq*(τ+κ*4*i)) (positive : 0 < sq) (a : ℝ) :
    term sq h n a (r+4*j) = Whiteout.Sampler.weight κ τ r (i+j) /
      Whiteout.Sampler.weight κ τ a i := by
  delta Whiteout.Sampler.weight
  rw [term,gap,kh,nh,
    ← Real.exp_sub,Int.cast_add]
  congr 1
  field_simp
  ring

private theorem class_total {κ τ : ℝ} {i : ℤ} (r : ℝ) (j : ℤ)
    (kh : h = 16*sq*κ) (nh : n = 16*sq*(τ+κ*4*i)) (positive : 0 < sq) (a : ℝ) :
    fullTarget sq h n a (r+4*j) = Whiteout.Sampler.total (Whiteout.Sampler.weight κ τ r) /
      Whiteout.Sampler.weight κ τ a i := by
  rw [fullTarget,Whiteout.Sampler.total,← (Equiv.addLeft (i+j)).tsum_eq
    (Whiteout.Sampler.weight κ τ r),← tsum_div_const]
  apply tsum_congr
  intro k
  rw [show r + 4*(j:ℝ) + 4*k = r+4*↑(j+k) by push_cast; ring,
    class_weight _ _ kh nh positive]
  change _ = Whiteout.Sampler.weight κ τ r (i+j+k) / _
  rw [add_assoc]

private def halves (i : ℤ) : (ℕ ⊕ ℕ) ≃ ℤ :=
  Equiv.ofBijective (Sum.elim (fun j => i + (j : ℕ)) (fun j => i - ((j : ℕ)+1))) (by
    constructor
    · rintro (j | j) (k | k) h <;> simp only [Sum.elim_inl,Sum.elim_inr] at h
      all_goals first | omega | congr 1; omega
    · intro z
      by_cases hz : z < i
      · exact ⟨.inr (i-z-1).toNat,by simp; omega⟩
      · exact ⟨.inl (z-i).toNat,by simp; omega⟩)

private theorem above_below (f : ℤ → ℝ) (i : ℤ) (mass : 0 < Whiteout.Sampler.total f) :
    Whiteout.Sampler.below f i = (∑' j : ℕ, f (i-((j : ℤ)+1))) ∧
    Whiteout.Sampler.total f - Whiteout.Sampler.below f i = (∑' j : ℕ, f (i+j)) := by
  have s : Summable f := by
    by_contra hn
    exact mass.ne' (tsum_eq_zero_of_not_summable hn)
  have lt : Summable (fun j : ℕ => f (i-((j : ℤ)+1))) :=
    s.comp_injective (i := fun j : ℕ => i-((j : ℤ)+1)) (fun _ _ eq => by dsimp only at eq; omega)
  have ge : Summable (fun j : ℕ => f (i+j)) :=
    s.comp_injective (i := fun j : ℕ => i+(j : ℤ)) (fun _ _ eq => by dsimp only at eq; omega)
  have totalEq : Whiteout.Sampler.total f =
      (∑' j : ℕ, f (i+j)) + ∑' j : ℕ, f (i-((j : ℤ)+1)) := by
    rw [Whiteout.Sampler.total,← (halves i).tsum_eq f]
    exact Summable.tsum_sum (f := fun j => f (halves i j)) ge lt
  have eq : Whiteout.Sampler.below f i = ∑' j : ℕ, f (i-((j : ℤ)+1)) := by
    let g := fun j => if j < i then f j else 0
    have u : (fun j : ℕ => g (halves i (.inl j))) = fun _ => 0 := by
      funext j
      change (if i+(j : ℤ) < i then _ else _) = _
      rw [ite_eq_right (by omega)]
    have v : (fun j : ℕ => g (halves i (.inr j))) = fun j : ℕ => f (i-((j : ℤ)+1)) := by
      funext j
      change (if i-((j : ℤ)+1) < i then _ else _) = _
      rw [ite_eq_left (by omega)]
      rfl
    change (∑' j, g j) = _
    rw [← (halves i).tsum_eq g,Summable.tsum_sum (f := fun j => g (halves i j))
      (by change Summable (fun j : ℕ => g (halves i (.inl j))); rw [u]; exact summable_zero)
      (by change Summable (fun j : ℕ => g (halves i (.inr j))); rw [v]; exact lt),
      u,v,tsum_zero,zero_add]
  exact ⟨eq,by rw [totalEq,eq,add_sub_cancel_right]⟩

private theorem tail_classes {κ τ : ℝ} {i : ℤ} (r : ℝ) (positive : 0 < sq)
    (kh : h = 16*sq*κ) (nh : n = 16*sq*(τ+κ*4*i))
    (mass : 0 < Whiteout.Sampler.total (Whiteout.Sampler.weight κ τ r)) :
    let f := Whiteout.Sampler.weight κ τ r
    let den := Whiteout.Sampler.weight κ τ 0 i
    oneTarget sq h n 0 (r-4) (-4) = Whiteout.Sampler.below f i / den ∧
    oneTarget sq h n 0 r 4 = (Whiteout.Sampler.total f - Whiteout.Sampler.below f i) / den := by
  obtain ⟨lo,hi⟩ := above_below _ i mass
  dsimp only
  constructor
  · rw [lo,← tsum_div_const,oneTarget]
    apply tsum_congr
    intro j
    rw [show r-4 + -4*(j : ℝ) = r+4*↑(-((j:ℤ)+1)) by push_cast; ring,
      class_weight _ _ kh nh positive,← sub_eq_add_neg]
  · rw [hi,← tsum_div_const,oneTarget]
    apply tsum_congr
    intro j
    rw [← Int.cast_natCast, class_weight _ _ kh nh positive]

private theorem full_error (positive : 0 < sq) (bound : sq ≤ h)
    (center : |b*h+n| ≤ 2*h) (w left right d : Seed)
    (hw : Seed.ideal w = term sq h n a b) (hl : Seed.ideal left = rate sq h n b (-4))
    (hr : Seed.ideal right = rate sq h n b 4) (hd : Seed.ideal d = decay sq h) :
    |fromQ192 (Seed.value w + (ray w left d + ray w right d)) - fullTarget sq h n a b| ≤
    2*omitted := by
  have e := sum_error (full sq h n a b positive bound center w left right d hw hl hr hd)
  change |fromQ192 (Seed.value w + ∑ i, ray w (pair left right i) d) -
    fullTarget sq h n a b| ≤ 2*omitted at e
  rw [Fin.sum_univ_two] at e
  exact e

private theorem side_error (positive : 0 < sq) (bound : sq ≤ h)
    (direction : step = 4 ∨ step = -4) (away : 0 ≤ step * (b*h+n)) (w r d : Seed)
    (hw : Seed.ideal w = term sq h n 0 b) (hr : Seed.ideal r = rate sq h n b step)
    (hd : Seed.ideal d = decay sq h) :
    |fromQ192 (Seed.value w + ray w r d) - oneTarget sq h n 0 b step| ≤ 2*omitted := by
  have e := sum_error (side sq h n b step positive bound direction away w r d hw hr hd)
  change |fromQ192 (Seed.value w + ∑ _i : Fin 1, ray w r d) -
    oneTarget sq h n 0 b step| ≤ 2*omitted at e
  rw [Fin.sum_univ_one] at e
  exact e

private theorem center_nonneg {peak : ℤ} (site : ℤ) (hp : 0 < h)
    (nearest : |(peak : ℝ)*h+n| ≤ h/2) : 0 ≤ gap h n peak site := by
  have u := abs_le.mp nearest
  have eq : gap h n peak site =
      ((site : ℝ)-peak) * (((site : ℝ)-peak)*h + 2*((peak:ℝ)*h+n)) := by
    rw [gap]
    ring
  rw [eq]
  rcases lt_trichotomy site peak with e | e | e
  · have le : (site : ℝ) + 1 ≤ peak := by exact_mod_cast (show site + 1 ≤ peak by omega)
    exact mul_nonneg_of_nonpos_of_nonpos (by linarith)
      (by linarith [mul_le_mul_of_nonneg_right le hp.le])
  · rw [e,sub_self,zero_mul]
  · have le : (peak : ℝ) + 1 ≤ site := by exact_mod_cast (show peak + 1 ≤ site by omega)
    exact mul_nonneg (by linarith) (by linarith [mul_le_mul_of_nonneg_right le hp.le])

private theorem ratio_nonneg (orient : admissible h n b step) :
    0 ≤ step*((2*b+step)*h+2*n) := by
  have o := orient.2
  rcases orient.1 with e | e <;> rw [e] at o ⊢ <;> linarith

private theorem tail_origin (hp : 0 < h) {r : ℝ} (lo : 0 ≤ r) (hi : r < 4) :
    let origin := if 0 < n then r else r-4
    let direction : ℝ := if 0 < n then 4 else -4
    0 ≤ gap h n 0 origin ∧ 0 ≤ direction * (origin*h+n) := by
  dsimp only
  split
  · rw [gap,sub_zero,add_zero]
    have pos := mul_nonneg lo hp.le
    exact ⟨mul_nonneg lo (by linarith),by linarith⟩
  · rw [gap,sub_zero,add_zero]
    have neg := mul_nonpos_of_nonpos_of_nonneg (sub_nonpos.mpr hi.le) hp.le
    exact ⟨mul_nonneg_of_nonpos_of_nonpos (by linarith) (by linarith),by linarith⟩

private theorem full_form {κ τ : ℝ} {i : ℤ} (offset : ℝ) (index : ℤ)
    (residue : b = offset + 4*index) (kh : h = 16*sq*κ) (nh : n = 16*sq*(τ+κ*4*i))
    (positive : 0 < sq) (low : sq ≤ h) (high : h ≤ 2*sq)
    (center : |b*h+n| ≤ 2*h) (w left right d : Seed)
    (hw : Seed.ideal w = term sq h n a b) (hl : Seed.ideal left = rate sq h n b (-4))
    (hr : Seed.ideal right = rate sq h n b 4) (hd : Seed.ideal d = decay sq h) :
    let s := full sq h n a b positive low center w left right d hw hl hr hd
    Series.ideal s = Whiteout.Sampler.total (Whiteout.Sampler.weight κ τ offset) *
      (Whiteout.Sampler.weight κ τ a i)⁻¹ ∧
    1/2 ≤ Whiteout.Sampler.moveEnvelope * Series.ideal s := by
  constructor
  · change fullTarget sq h n a b = _
    rw [residue,class_total offset index kh nh positive,div_eq_mul_inv]
  · change 1/2 ≤ Whiteout.Sampler.moveEnvelope * fullTarget sq h n a b
    have lower := full_lower positive low high center w hw
    delta Whiteout.Sampler.moveEnvelope
    linarith

private theorem side_form {κ τ : ℝ} {i : ℤ} (offset : ℝ)
    (kh : h = 16*sq*κ) (nh : n = 16*sq*(τ+κ*4*i))
    (mass : 0 < Whiteout.Sampler.total (Whiteout.Sampler.weight κ τ offset))
    (positive : 0 < sq) (bound : sq ≤ h)
    (origin : b = if 0 < n then offset else offset - 4)
    (dir : step = if 0 < n then 4 else -4)
    (direction : step = 4 ∨ step = -4) (away : 0 ≤ step * (b*h+n)) (w r d : Seed)
    (hw : Seed.ideal w = term sq h n 0 b) (hr : Seed.ideal r = rate sq h n b step)
    (hd : Seed.ideal d = decay sq h) :
    let s := side sq h n b step positive bound direction away w r d hw hr hd
    let f := Whiteout.Sampler.weight κ τ offset
    Series.ideal s = (if 0 < n then Whiteout.Sampler.total f - Whiteout.Sampler.below f i
      else Whiteout.Sampler.below f i) / Whiteout.Sampler.weight κ τ 0 i := by
  dsimp only
  change oneTarget sq h n 0 b step = _
  rw [origin,dir]
  split
  · exact (tail_classes offset positive kh nh mass).2
  · exact (tail_classes offset positive kh nh mass).1

end
end Whiteout.CoinRayTail
