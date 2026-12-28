import tests.Whiteout.CoinBand
import tests.Whiteout.CoinPayload

/-! # Expected rejection work and the first exhausted fallback reserve -/

namespace Whiteout.CoinProgress
open Whiteout.Privacy Filter Topology
attribute [local instance] Game.finite
noncomputable section

run_cmd do
  for m in [`CoinBand,`CoinPayload] do
    let ns := Lean.mkPrivateNameCore (`tests.Whiteout ++ m) (`Whiteout ++ m)
    Lean.Elab.Command.modifyScope fun s => { s with openDecls := .simple ns [] :: s.openDecls }

private structure Batch (X P L : Type) where
  left : X → ℕ
  width : X → ℕ
  cap : ∀ x, width x ≤ 2^14
  propose : X → Game P
  threshold : (x : X) → P → Fin (width x) → Word
  lows : X → Game L
  accept : (x : X) → P → (Fin (width x) → Word) → L → Fin (width x) → Bool
  advance : (x : X) → P → (Fin (width x) → Word) → L → X
  debit : ∀ x p u l, left (advance x p u l) +
    (∑ i, if accept x p u l i then 1 else 0) ≤ left x

variable {X P L : Type} (b : Batch X P L)

private abbrev Draw (x : X) := P × (Fin (b.width x) → Word) × L

private def draw (x : X) : Game (Draw b x) :=
  (b.propose x).bind fun p => Game.uniform fun u => (b.lows x).map fun l => (p,u,l)

private def quarter :=
  ∀ x i, 1 / 4 ≤ (draw b x).mean fun d =>
    if b.accept x d.1 d.2.1 d.2.2 i then 1 else 0

private def step (s : X × Bool) : Game (X × Bool) :=
  (draw b s.1).map fun d =>
    (b.advance s.1 d.1 d.2.1 d.2.2,
      s.2 || decide (5 ≤ hits (b.threshold s.1 d.1) d.2.1))

private def offer (s : X × Bool) : Game Offers :=
  if s.2 then Game.pure ⟨0,Fin.elim0⟩
  else (b.propose s.1).map fun p => ⟨b.width s.1,b.threshold s.1 p⟩

private def states (x : X) : ℕ → Game (X × Bool) :=
  Nat.rec (motive := fun _ => Game (X × Bool)) (Game.pure (x,false))
    fun _ g => g.bind (step b)

private def batches (x : X) (j : ℕ) := (states b x j).bind (offer b)

private def trials (s : X × Bool) : ℝ := b.width s.1
private def work (s : X × Bool) : ℝ := b.left s.1
private def remaining (x : X) (j : ℕ) := (states b x j).mean (work b)
private def failed (s : X × Bool) : ℝ := if s.2 then 1 else 0

private theorem cap (x : X) (j : ℕ) (i : (batches b x j).tape) :
    ((batches b x j).out i).1 ≤ 2^14 := by
  have ok (s : X × Bool) (t : (offer b s).tape) : ((offer b s).out t).1 ≤ 2^14 := by
    revert t
    rw [offer]
    by_cases hs : s.2 = true
    · rw [ite_eq_left hs]
      exact fun _ => Nat.zero_le _
    · rw [ite_eq_right hs]
      exact fun _ => b.cap s.1
  exact ok _ i.2

private theorem mean_map {Y : Type} (g : Game X) (f : X → Y) (h : Y → ℝ) :
    (g.map f).mean h = g.mean fun x => h (f x) := by
  simp only [Game.map,Game.mean_bind,Game.mean_pure]

private theorem high_lane {n : ℕ} (i : Fin n) (f : Word → ℝ) :
    average (fun u : Fin n → Word => f (u i)) = average f := by
  cases n with
  | zero => exact Fin.elim0 i
  | succ n =>
    let e := (Equiv.swap i 0).arrowCongr (Equiv.refl Word)
    have swap : average (fun u : Fin (n+1) → Word => f (u i)) =
        average (fun u : Fin (n+1) → Word => f (u 0)) := by
      unfold average
      rw [← Equiv.sum_comp e (fun u => f (u i))]
      simp only [e,Equiv.arrowCongr_apply,Function.comp_apply,Equiv.refl_apply,
        Equiv.symm_swap,Equiv.swap_apply_left]
    rw [swap,splitWords]
    apply congrArg average
    funext u
    simp [average]

private def scalar {A D Y : Type} (gp : Game A) (gl : Game D)
    (accept : A → Word → D → Option Y) :=
  gp.bind fun p => Game.uniform fun u => gl.map (accept p u)

private theorem quarter_of_scalar {A D Y : Type} (gp : Game A) (gl : Game D)
    (accept : A → Word → D → Option Y)
    (proposal : (x : X) → Fin (b.width x) → P → A)
    (low : (x : X) → Fin (b.width x) → L → D)
    (hp : ∀ x i f, (b.propose x).mean (fun p => f (proposal x i p)) = gp.mean f)
    (hl : ∀ x i f, (b.lows x).mean (fun l => f (low x i l)) = gl.mean f)
    (lane : ∀ x i p u l, b.accept x p u l i =
      (accept (proposal x i p) (u i) (low x i l)).isSome)
    (lower : 1/4 ≤ success (scalar gp gl accept)) : quarter b := by
  intro x i
  refine lower.trans_eq ?_
  let keep : Option Y → ℝ := fun o => o.elim 0 (fun _ => 1)
  change (scalar gp gl accept).mean keep = _
  rw [scalar,Game.mean_bind,draw,Game.mean_bind,← hp x i]
  apply congrArg (b.propose x).mean
  funext p
  rw [Game.mean_uniform,Game.mean_uniform,← high_lane i]
  apply congrArg average
  funext u
  rw [mean_map,mean_map,← hl x i]
  apply congrArg (b.lows x).mean
  funext l
  dsimp only
  rw [lane]
  cases accept (proposal x i p) (u i) (low x i l) <;> rfl

private theorem marginal {A : Type} (g : Game A) {n : ℕ} (i : Fin n) (f : A → ℝ) :
    (independent g n).mean (fun v => f (v i)) = g.mean f := by
  induction n with
  | zero => exact Fin.elim0 i
  | succ n ih =>
    change (g.bind fun a => (independent g n).map
      (Fin.cons (α := fun _ => A) a)).mean (fun v => f (v i)) = _
    rw [Game.mean_bind]
    cases i using Fin.cases with
    | zero => simp only [mean_map,Fin.cons_zero,Game.mean_const]
    | succ j => simp only [mean_map,Fin.cons_succ,ih,Game.mean_const]

private theorem iid_quarter {A D Y : Type} {n : ℕ}
    (k : Batch X (Fin n → A) (Fin n → D)) (gp : Game A) (gl : Game D)
    (accept : A → Word → D → Option Y)
    (hp : ∀ x, k.propose x = independent gp n)
    (hl : ∀ x, k.lows x = independent gl n)
    (idx : (x : X) → Fin (k.width x) → Fin n)
    (lane : ∀ x i p u l, k.accept x p u l i =
      (accept (p (idx x i)) (u i) (l (idx x i))).isSome)
    (lower : 1/4 ≤ success (scalar gp gl accept)) : quarter k := by
  apply quarter_of_scalar k gp gl accept (fun x i p => p (idx x i))
    (fun x i l => l (idx x i)) _ _ lane lower
  · intro x i f
    rw [hp]
    exact marginal gp (idx x i) f
  · intro x i f
    rw [hl]
    exact marginal gl (idx x i) f

private theorem single_progress (h : quarter b) (s : X × Bool) :
    trials b s ≤ 4 * (work b s - (step b s).mean (work b)) := by
  let g := draw b s.1
  let win := fun (d : Draw b s.1) (i : Fin (b.width s.1)) =>
    if b.accept s.1 d.1 d.2.1 d.2.2 i then (1 : ℝ) else 0
  let rest := fun d : Draw b s.1 => (b.left (b.advance s.1 d.1 d.2.1 d.2.2) : ℝ)
  have many : trials b s * (1/4) ≤ g.mean (fun d => ∑ i, win d i) := by
    have count := Finset.sum_le_sum (s := Finset.univ) fun i _ => h s.1 i
    simp only [Finset.sum_const,Finset.card_univ,Fintype.card_fin,nsmul_eq_mul] at count
    refine count.trans_eq ?_
    simp only [Game.mean,Finset.mul_sum]
    exact Finset.sum_comm
  have debit (d : Draw b s.1) : (∑ i, win d i) ≤ work b s - rest d := by
    rw [le_sub_iff_add_le,add_comm]
    have hd := Nat.cast_le (α := ℝ) |>.mpr (b.debit s.1 d.1 d.2.1 d.2.2)
    simpa only [Nat.cast_add,Nat.cast_sum,Nat.cast_ite,Nat.cast_one,Nat.cast_zero,
      win,work,rest] using hd
  have bound := many.trans (g.mono debit)
  have diff : g.mean (fun d => work b s - rest d) = work b s - g.mean rest := by
    simp only [Game.mean,mul_sub,Finset.sum_sub_distrib,← Finset.sum_mul,g.coins.total,one_mul]
  rw [diff] at bound
  rw [step,mean_map]
  change trials b s ≤ 4 * (work b s - g.mean rest)
  linarith

private theorem expected_progress (h : quarter b) (x : X) (j : ℕ) :
    (states b x j).mean (trials b) ≤ 4 * (remaining b x j - remaining b x (j+1)) := by
  refine ((states b x j).mono (single_progress b h)).trans_eq ?_
  change _ = 4 * ((states b x j).mean (work b) -
    ((states b x j).bind (step b)).mean (work b))
  rw [Game.mean_bind]
  simp only [Game.mean,mul_sub,Finset.sum_sub_distrib,Finset.mul_sum]
  exact congrArg₂ (· - ·)
    (Finset.sum_congr rfl fun _ _ => mul_left_comm _ _ _)
    (Finset.sum_congr rfl fun _ _ => Finset.sum_congr rfl fun _ _ => mul_left_comm _ _ _)

private theorem progress (h : quarter b) (x : X) (j : ℕ) :
    (batches b x j).mean active ≤ 4 * (remaining b x j - remaining b x (j+1)) := by
  rw [batches,Game.mean_bind]
  refine le_trans ?_ (expected_progress b h x j)
  apply Game.mono
  intro s
  rw [offer]
  by_cases hs : s.2 = true
  · rw [ite_eq_left hs,Game.mean_pure]
    exact Nat.cast_nonneg _
  · rw [ite_eq_right hs,mean_map]
    change (b.propose s.1).mean (fun _ => if b.width s.1 = 0 then 0 else 1) ≤
      (b.width s.1 : ℝ)
    rw [Game.mean_const]
    split
    · exact Nat.cast_nonneg _
    · next hn => exact_mod_cast Nat.one_le_iff_ne_zero.mpr hn

private theorem nonneg (x : X) (j : ℕ) : 0 ≤ remaining b x j :=
  ((states b x j).mean_const 0).ge.trans ((states b x j).mono fun _ => Nat.cast_nonneg _)

private theorem trials_nonneg (x : X) (j : ℕ) : 0 ≤ (states b x j).mean (trials b) :=
  ((states b x j).mean_const 0).ge.trans ((states b x j).mono fun _ => Nat.cast_nonneg _)

private theorem trials_partial (h : quarter b) (x : X) (m : ℕ) :
    ∑ j ∈ Finset.range m, (states b x j).mean (trials b) ≤ 4 * b.left x := by
  refine (Finset.sum_le_sum fun i _ => expected_progress b h x i).trans ?_
  rw [← Finset.mul_sum, Finset.sum_range_sub']
  refine mul_le_mul_of_nonneg_left ((sub_le_self _ (nonneg b x m)).trans_eq ?_) (by norm_num)
  exact Game.mean_pure (x,false) (work b)

private theorem trials_summable (h : quarter b) (x : X) :
    Summable fun j => (states b x j).mean (trials b) :=
  summable_of_sum_range_le (trials_nonneg b x) (trials_partial b h x)

private theorem expected_trials (h : quarter b) (x : X) :
    (∑' j, (states b x j).mean (trials b)) ≤ 4 * b.left x :=
  Real.tsum_le_of_sum_range_le (trials_nonneg b x) (trials_partial b h x)

private theorem volume (x : X) {attempts count : ℕ}
    (init : b.left x ≤ attempts * count) (ha : attempts ≤ 32) (hc : count ≤ 2^27) :
    remaining b x 0 ≤ 32 * 2^27 := by
  have h : remaining b x 0 = b.left x := Game.mean_pure (x,false) (work b)
  rw [h]
  exact_mod_cast init.trans (Nat.mul_le_mul ha hc)

private theorem budget (h : quarter b) (x : X) {attempts count : ℕ}
    (init : b.left x ≤ attempts * count) (ha : attempts ≤ 32) (hc : count ≤ 2^27) :
    (∑' j, (batches b x j).mean exposure) ≤ 1 / (2 : ℝ)^197 :=
  run_budget _ _ (cap b x) (nonneg b x) (progress b h x) (volume b x init ha hc)

private theorem create_budget (h : quarter b) (x : X)
    (init : b.left x ≤ 32 * 1410304) :
    (∑' j, (batches b x j).mean exposure) ≤ 1 / (2 : ℝ)^203 := by
  refine (unbounded _ _ (cap b x) (nonneg b x) (progress b h x)).trans ?_
  have v : remaining b x 0 ≤ 32 * 1410304 := by
    rw [show remaining b x 0 = b.left x from Game.mean_pure (x,false) (work b)]
    exact_mod_cast init
  exact (mul_le_mul_of_nonneg_right (mul_le_mul_of_nonneg_left v (by norm_num : (0:ℝ) ≤ 4))
    (by positivity : (0:ℝ) ≤ 1 / 2^231)).trans (by norm_num)

private theorem first_step (s : X × Bool) :
    (step b s).mean failed = failed s + (offer b s).mean exposure := by
  rw [step, mean_map, offer]
  by_cases hs : s.2 = true
  · rw [ite_eq_left hs, Game.mean_pure]
    have none : exposure ⟨0,Fin.elim0⟩ = 0 := by
      simp [exposure,tailProb,average,hits]
    rw [none,add_zero]
    simp only [failed,hs,Bool.true_or,ite_true,Game.mean_const]
  · rw [ite_eq_right hs, mean_map, show failed s = 0 from ite_eq_right hs,
      zero_add,draw,Game.mean_bind]
    apply congrArg (b.propose s.1).mean
    funext p
    rw [Game.mean_uniform]
    change average _ = tailProb (b.threshold s.1 p) 5
    rw [tailProb]
    apply congrArg average
    funext u
    rw [mean_map]
    have no : s.2 = false := Bool.eq_false_iff.mpr hs
    simp only [failed,no,Bool.false_or,decide_eq_true_eq,Game.mean_const]

private theorem first_sum (x : X) (m : ℕ) :
    (states b x m).mean failed = ∑ j ∈ Finset.range m, (batches b x j).mean exposure := by
  induction m with
  | zero =>
    rw [Finset.sum_range_zero]
    exact Game.mean_pure (x,false) failed
  | succ m ih =>
    rw [Finset.sum_range_succ,← ih,batches,Game.mean_bind]
    change ((states b x m).bind (step b)).mean failed = _
    rw [Game.mean_bind]
    simp only [first_step]
    simp only [Game.mean,mul_add,Finset.sum_add_distrib]

private theorem first_nonneg (x : X) (j : ℕ) : 0 ≤ (batches b x j).mean exposure := by
  refine ((batches b x j).mean_const 0).ge.trans ((batches b x j).mono fun _ => ?_)
  unfold exposure tailProb average
  exact div_nonneg (Finset.sum_nonneg fun _ _ => by split <;> norm_num) (by positivity)

private theorem first_summable (x : X) : Summable fun j => (batches b x j).mean exposure := by
  apply summable_of_sum_range_le (c := 1) (first_nonneg b x)
  intro m
  rw [← first_sum]
  exact ((states b x m).range (f := failed) (by intro s; unfold failed; split <;> simp)).2

private theorem first_limit (x : X) :
    Tendsto (fun m => (states b x m).mean failed) atTop
      (𝓝 (∑' j, (batches b x j).mean exposure)) := by
  exact (first_summable b x).hasSum.tendsto_sum_nat.congr (fun m => (first_sum b x m).symm)

private theorem gap {Y : Type} (x : X) (m : ℕ)
    (fast ref : X × Bool → Y) (agree : ∀ y, fast (y,false) = ref (y,false))
    {f : Y → ℝ} (hf : Test f) :
    |(states b x m).mean (f ∘ fast) - (states b x m).mean (f ∘ ref)| ≤
      (states b x m).mean failed := by
  have err (s : X × Bool) : |f (fast s) - f (ref s)| ≤ failed s := by
    rcases s with ⟨y,_|_⟩
    · simp [agree,failed]
    · exact abs_sub_le_iff.mpr
        ⟨(sub_le_self _ (hf _).1).trans (hf _).2,(sub_le_self _ (hf _).1).trans (hf _).2⟩
  exact (states b x m).mean_error err

private theorem coupled {Y : Type} (h : quarter b) (x : X) {attempts count : ℕ}
    (init : b.left x ≤ attempts * count) (ha : attempts ≤ 32) (hc : count ≤ 2^27)
    (m : ℕ) (fast ref : X × Bool → Y) (agree : ∀ y, fast (y,false) = ref (y,false)) :
    Close ((states b x m).map fast) ((states b x m).map ref) (1 / (2 : ℝ)^197) := by
  intro f hf
  rw [mean_map,mean_map]
  refine (gap b x m fast ref agree hf).trans ?_
  rw [first_sum]
  exact ((first_summable b x).sum_le_tsum _ (fun i _ => first_nonneg b x i)).trans
    (budget b h x init ha hc)

private def terminal := ∀ x, b.width x = 0 → ∀ p u l, b.advance x p u l = x

private theorem termination (h : quarter b) (x : X)
    (ready : ∀ y, b.width y = 0 → b.left y = 0) :
    Tendsto (fun j => (states b x j).mean fun s => if b.left s.1 = 0 then 0 else 1)
      atTop (𝓝 0) := by
  apply Summable.tendsto_atTop_zero
  refine Summable.of_nonneg_of_le (fun j => ?_) (fun j => ?_) (trials_summable b h x)
  · exact ((states b x j).range (f := fun s => if b.left s.1 = 0 then 0 else 1)
      (by intro s; dsimp only; split <;> simp)).1
  · apply Game.mono
    intro s
    unfold trials
    split
    · exact Nat.cast_nonneg _
    · next hn => exact_mod_cast Nat.one_le_iff_ne_zero.mpr (mt (ready s.1) hn)

private theorem change_le (done : terminal b) {f : X × Bool → ℝ} (hf : Test f)
    (s : X × Bool) : |(step b s).mean f - f s| ≤ trials b s := by
  by_cases h : b.width s.1 = 0
  · have no (t u : Fin (b.width s.1) → Word) : hits t u = 0 := by
      have : IsEmpty (Fin (b.width s.1)) := by rw [h]; infer_instance
      simp [hits]
    rw [step,mean_map]
    simp [done _ h,no,trials,h,Game.mean_const]
  · have one : 1 ≤ trials b s := by
      unfold trials
      exact_mod_cast Nat.one_le_iff_ne_zero.mpr h
    have r := (step b s).range hf
    exact (abs_sub_le_iff.mpr ⟨(sub_le_self _ (hf s).1).trans r.2,
      (sub_le_self _ r.1).trans (hf s).2⟩).trans one

private def value (x : X) (f : X × Bool → ℝ) : ℝ :=
  (∑' j, ((states b x (j+1)).mean f - (states b x j).mean f)) + (states b x 0).mean f

private theorem value_limit (h : quarter b) (done : terminal b) (x : X)
    {f : X × Bool → ℝ} (hf : Test f) :
    Tendsto (fun j => (states b x j).mean f) atTop (𝓝 (value b x f)) := by
  let a := fun j => (states b x j).mean f
  have inc : Summable fun j => a (j+1) - a j := by
    apply Summable.of_norm_bounded (trials_summable b h x)
    intro j
    rw [Real.norm_eq_abs]
    change |((states b x j).bind (step b)).mean f - (states b x j).mean f| ≤ _
    rw [Game.mean_bind]
    exact (states b x j).mean_error (change_le b done hf)
  apply (inc.hasSum.tendsto_sum_nat.add_const (a 0)).congr
  intro j
  rw [Finset.sum_range_sub a, sub_add_cancel]

private theorem limit_gap {Y : Type} (h : quarter b) (done : terminal b) (x : X)
    (fast ref : X × Bool → Y) (agree : ∀ y, fast (y,false) = ref (y,false))
    {f : Y → ℝ} (hf : Test f) :
    |value b x (f ∘ fast) - value b x (f ∘ ref)| ≤ ∑' j, (batches b x j).mean exposure := by
  apply le_of_tendsto_of_tendsto'
    ((value_limit b h done x (f := f ∘ fast) (fun _ => hf _)).sub
      (value_limit b h done x (f := f ∘ ref) (fun _ => hf _))).abs (first_limit b x)
  exact fun j => gap b x j fast ref agree hf

private theorem coupled_limit {Y : Type} (h : quarter b) (done : terminal b)
    (x : X) {attempts count : ℕ} (init : b.left x ≤ attempts * count)
    (ha : attempts ≤ 32) (hc : count ≤ 2^27)
    (fast ref : X × Bool → Y) (agree : ∀ y, fast (y,false) = ref (y,false))
    {f : Y → ℝ} (hf : Test f) :
    |value b x (f ∘ fast) - value b x (f ∘ ref)| ≤ 1 / (2 : ℝ)^197 :=
  (limit_gap b h done x fast ref agree hf).trans (budget b h x init ha hc)

end
end Whiteout.CoinProgress
