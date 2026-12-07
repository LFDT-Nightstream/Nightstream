import ProtogaLattice.Proofs.History.Checkpoint.Replay.Zero.Retry

/-! # Initial projection errors at the first marked return of a fixed capacity profile -/
namespace ProtogaLattice.Exec.IVC.CheckpointZeroRetry
open AdaptiveFoldGame.HistoryAdaptiveFork.ChosenFile Finset Fintype
open scoped BigOperators
theorem search_stopped {α : Type} [Fintype α] [Nonempty α] (test : α → Bool) (score : α → ℝ) (n : ℕ) :
    (𝔼 t : Retry.Tape α n, ((Retry.search test n t).1.map score).getD 0) =
      (𝔼 x, if test x then score x else 0) * (𝔼 t : Retry.Tape α n, ((Retry.search test n t).2:ℝ)) := by
  rw [Retry.cost]
  induction n with
  | zero => simp [Retry.search,Retry.calls]
  | succ n ih =>
    rw [Retry.mean_step]
    have step (x : α) : (𝔼 t : Retry.Tape α n, ((Retry.search test (n+1) (x,t)).1.map score).getD 0) =
        (if test x then score x else 0) + (if test x then (0:ℝ) else 1)*(𝔼 t : Retry.Tape α n, ((Retry.search test n t).1.map score).getD 0) := by
      cases hx : test x <;> simp [Retry.search,hx]
    simp_rw [step]
    rw [expect_add_distrib,←expect_mul,ih]
    change _ + Retry.rejects test * _ = _
    rw [Retry.calls]
    ring
theorem selected_mask {α : Type} [Fintype α] [Nonempty α] (test : α → Bool) (score : α → α → ℝ)
    (ε : ℝ) (pos : ∀ x y, 0 ≤ score x y) (small : ∀ x, (𝔼 y, score x y) ≤ ε) (n : ℕ) :
    (𝔼 x, if test x then (𝔼 t : Retry.Tape α n, ((Retry.search test n t).1.map (score x)).getD 0) else 0) ≤ ε := by
  let work := 𝔼 t : Retry.Tape α n, ((Retry.search test n t).2:ℝ)
  have hwork : 0 ≤ work := expect_nonneg fun _ _ => by positivity
  have epos : 0 ≤ ε := (expect_nonneg (s := univ) (fun y _ => pos (Classical.choice inferInstance) y)).trans (small _)
  have wt := (CheckpointEntryRetry.retry_test test (fun _ => ()) n 1 (fun _ => by simp)).2
  apply le_trans (b := 𝔼 x, (if test x then work else 0)*ε) (expect_le_expect ?_) ?_
  · intro x _
    cases hx : test x
    · simp
    · simp only [ite_true,search_stopped]
      rw [mul_comm work]
      apply mul_le_mul_of_nonneg_right _ hwork
      apply le_trans (b := 𝔼 y, score x y) (expect_le_expect ?_) (small x)
      intro y _
      cases test y <;> simp [pos]
  · rw [←expect_mul]
    exact (mul_le_mul_of_nonneg_right wt epos).trans_eq (one_mul ε)

open CheckpointInitialWalk CheckpointInitialResample CheckpointPermutation
open scoped Classical
variable {h : History} {x : Block} {cs : Profile}

set_option maxRecDepth 4000 in
theorem profile_mask (ok : FreshProfile h x cs) (base : Completion h x cs)
    (mark : Completion h x cs → Bool) (score : Completion h x cs → Completion h x cs → ℝ)
    (pos : ∀ p q, 0 ≤ score p q) (unit : ∀ p q, score p q ≤ 1)
    (padding n : ℕ) (ε : ℝ)
    (small : ∀ p, (𝔼 b, score p (withRates ok p (sample padding b))) ≤ ε) :
    (𝔼 p, if mark p then (𝔼 t : Retry.Tape (CheckpointWalkTrial.Coin padding) n,
      let world := fun b => withRates ok p (sample padding b)
      ((Retry.search (fun b => mark (world b)) n t).1.map (fun b => score p (world b))).getD 0) else 0) ≤
        ε + 1/2^padding := by
  let e := separate ok
  let : Nonempty (Reference h x cs) := ⟨(e base).1⟩
  rw [independent ok]
  apply Finset.expect_le Finset.univ_nonempty
  intro ref _
  let w := fun b => e.symm (ref,sample padding b)
  let test := fun b => mark (w b)
  let loss := fun r : Rates => let p := e.symm (ref,r)
    if mark p then (𝔼 t : Retry.Tape (CheckpointWalkTrial.Coin padding) n,
      ((Retry.search test n t).1.map (fun b => score p (w b))).getD 0) else 0
  simp only [withRates,Equiv.apply_symm_apply]
  change (𝔼 r, loss r) ≤ _
  have bounds (r : Rates) : 0 ≤ loss r ∧ loss r ≤ 1 := by
    dsimp only [loss]
    split
    · constructor
      · apply expect_nonneg; intro t _; cases (Retry.search test n t).1 <;> simp [pos]
      · apply Finset.expect_le Finset.univ_nonempty; intro t _; cases (Retry.search test n t).1 <;> simp [unit]
    · norm_num
  have bias := sample_bias padding loss (fun r => (bounds r).1) (fun r => (bounds r).2)
  have mask := selected_mask test (fun b c => score (w b) (w c)) ε (fun b c => pos _ _) (fun b => by
    simpa only [w,e,withRates,Equiv.apply_symm_apply] using small (w b)) n
  change (𝔼 b, loss (sample padding b)) ≤ ε at mask
  linarith [(abs_le.mp bias).1]

open Protocols.IVC LaneCost AdaptiveFoldGame CheckpointZeroReplay CheckpointSavedPair OracleSpec
attribute [local instance] Circuit.fact_nonSquare_v1
variable (k : KeyInput) (A : OracleComp Mixed (Option (Submission k.app (List.ofFn k.seed))))

noncomputable def projected (r : Submission k.app (List.ofFn k.seed)) (b : Rates) : ℝ :=
  let c := CheckpointInitialUniform.pack b
  if CheckpointRealInitial.residual k.app (List.ofFn k.seed) r.1 (zeroCandidate k r) c.1 c.2.1 c.2.2.1 = 0 then 1 else 0

theorem projected_root (r : Submission k.app (List.ofFn k.seed)) :
    (𝔼 b, projected k r b) ≤ 27/(Params.v1Modulus:ℝ)^2 :=
  CheckpointZeroFresh.adaptive_root k.app (List.ofFn k.seed) r.1 (fun _ _ => r.1)
    (fun _ _ => (zeroCandidate k r).1) (fun _ _ => rfl)

noncomputable def maskingScore (x : Block) (p q : Equiv.Perm Block) : ℝ :=
  match (raw k A).run p with
  | some r => projected k r (rates q x)
  | none => 0

noncomputable def profileScore (ok : FreshProfile h x cs) (p : Completion h x cs) (padding n : ℕ) : ℝ :=
  if mark k A x p.val then
    𝔼 t : Retry.Tape (CheckpointWalkTrial.Coin padding) n,
      let world := fun b => withRates ok p (sample padding b)
      ((Retry.search (fun b => mark k A x (world b).val) n t).1.map
        (fun b => maskingScore k A x p.val (world b).val)).getD 0
  else 0

private theorem projected_interval (r : Submission k.app (List.ofFn k.seed)) (b : Rates) :
    0 ≤ projected k r b ∧ projected k r b ≤ 1 := by
  dsimp only [projected]; split <;> norm_num

theorem masking_interval (x : Block) (p q : Equiv.Perm Block) :
    0 ≤ maskingScore k A x p q ∧ maskingScore k A x p q ≤ 1 := by
  unfold maskingScore
  split
  · exact projected_interval _ _ _
  · norm_num

theorem fixed_profile_masking (ok : FreshProfile h x cs) (base : Completion h x cs) (padding n : ℕ) :
    (𝔼 p, profileScore k A ok p padding n) ≤ (27/(Params.v1Modulus:ℝ)^2 + 1/2^padding) + 1/2^padding := by
  apply profile_mask ok base (fun p => mark k A x p.val) (fun p q => maskingScore k A x p.val q.val)
    (fun p q => (masking_interval k A x p.val q.val).1) (fun p q => (masking_interval k A x p.val q.val).2)
  intro p
  unfold maskingScore
  cases ret : (raw k A).run p.val with
  | none => rw [Fintype.expect_const]; positivity
  | some r =>
    simp only [(realized ok p _).2.2]
    have bias := sample_bias padding (projected k r) (fun b => (projected_interval k r b).1) (fun b => (projected_interval k r b).2)
    linarith [(abs_le.mp bias).2,projected_root k r]

open CheckpointShiftedRate CheckpointInitialAverage
noncomputable def atSite (padding n : ℕ) : SiteScore := fun {h} p x =>
  if ok : FreshProfile h x (profile p.val x) then profileScore k A ok ⟨p.val,p.property,rfl⟩ padding n else 0

theorem site_interval (padding n : ℕ) (p : Worlds h) (x : Block) :
    0 ≤ atSite k A padding n p x ∧ atSite k A padding n p x ≤ 1 := by
  have opts {α : Type} (o : Option α) (f : α → Equiv.Perm Block) :
      0 ≤ (o.map (fun b => maskingScore k A x p.val (f b))).getD 0 ∧
      (o.map (fun b => maskingScore k A x p.val (f b))).getD 0 ≤ 1 := by
    cases o
    · norm_num
    · exact masking_interval k A x _ _
  unfold atSite profileScore
  split
  · split
    · constructor
      · apply expect_nonneg; intro b _; exact (opts _ _).1
      · apply Finset.expect_le Finset.univ_nonempty; intro b _; exact (opts _ _).2
    · norm_num
  · norm_num

open CheckpointBlockWork CheckpointVerifierBudget CheckpointBlockChosen CheckpointBlockVisits CheckpointBlockExposure
  CheckpointEmbeddedSite CheckpointInitialRate in
theorem selected_masking (padding n S : ℕ) (budget : MixedBound A S) :
    let N := S+2*rowCost k.app (List.ofFn k.seed)
    N < Params.v1Modulus^5 →
    (𝔼 p, selectedScore k A (atSite k A padding n) p) ≤ capacityLoss N +
      N*((27/(Params.v1Modulus:ℝ)^2 + 1/2^padding) + 1/2^padding) := by
  intro N room
  let δ : ℝ := (27/(Params.v1Modulus:ℝ)^2 + 1/2^padding) + 1/2^padding
  have pos : 0 ≤ δ := by unfold δ; positivity
  apply selected_mean k A _ (fun _ p x => (site_interval k A padding n p x).1)
    (fun _ p x => (site_interval k A padding n p x).2) S budget _ room
  apply charges_bound _ δ pos N room _ _ [] ⟨Equiv.refl _,by simp [RoK.Agrees]⟩ N
    (mixed_bound k.app _ _ _ (guard_budget k.app _ A S budget)) (by simp)
  intro x next h fresh fits live size
  apply (restrict_mean live.some fresh (fun p => atSite k A padding n p x) δ pos 0 le_rfl N size
    (room_walk room) _ _).trans_eq (by rw [zero_mul,add_zero])
  · intro cs ok inh
    have eq (p : Completion h x cs) : atSite k A padding n ⟨p.val,p.property.1⟩ x = profileScore k A ok p padding n := by
      obtain ⟨p,agree,rfl⟩ := p
      simp only [atSite,dite_eq_left ok]
    simp_rw [eq]
    exact fixed_profile_masking k A ok inh.some padding n
  · intro p off
    simp only [atSite,dite_eq_right off,le_refl]

end ProtogaLattice.Exec.IVC.CheckpointZeroRetry
