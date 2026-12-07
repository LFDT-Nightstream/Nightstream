import ProtogaLattice.Proofs.History.Checkpoint.Replay.Initial.ReturnDensity
import ProtogaLattice.Proofs.History.Checkpoint.Replay.Cost.StageCharge

/-! # Transport of rerun event probabilities through a file-selected initial prefix -/

namespace ProtogaLattice.Exec.IVC.CheckpointPrefixTransport
open AdaptiveFoldGame HistoryAdaptiveFork.ChosenFile CheckpointBlockVisits CheckpointBlockChosen CheckpointPermutation
  CheckpointBlockWork CheckpointBlockVisit CheckpointBlockExposure CheckpointStageCharge CheckpointInitialWalk
  RoK RoK.PermQuery Finset Fintype
open scoped Classical BigOperators

theorem weighted_charges {α : Type} (charge : Measure α) (score : World → ℝ) (pos : ∀ p, 0 ≤ score p)
    (localBound : ∀ x next h (f : x ∉ h.map Prod.fst) (r : h.length < Params.v1Modulus^5)
      (_ : CheckpointBlockVisit.Completion h), (𝔼 p, charge x next h f r p) ≤ 𝔼 p : CheckpointBlockVisit.Completion h, score p.val)
    (prog : Run α) (h : CheckpointBlockVisits.History) (p₀ : CheckpointBlockVisit.Completion h) (N : ℕ) (bound : prog.QueryBound N) :
    (𝔼 p, charges charge prog h p) ≤ N * 𝔼 p : CheckpointBlockVisit.Completion h, score p.val := by
  induction bound generalizing h with
  | pure _ N =>
    simp only [charges,expect_const_zero]
    exact mul_nonneg (Nat.cast_nonneg _) (expect_nonneg fun p _ => pos p.val)
  | @query t next N bound ih =>
    have here : (𝔼 p : CheckpointBlockVisit.Completion h, atQuery charge t next h p) ≤
        𝔼 p : CheckpointBlockVisit.Completion h, score p.val := by
      have lo := expect_nonneg (s := univ) (fun (p : CheckpointBlockVisit.Completion h) _ => pos p.val)
      cases t with
      | inr b => simpa only [atQuery,expect_const_zero] using lo
      | inl x =>
        by_cases f : x ∉ h.map Prod.fst
        · by_cases r : h.length < Params.v1Modulus^5
          · simpa only [atQuery,dite_eq_left f,dite_eq_left r] using localBound x next h f r p₀
          · simpa only [atQuery,dite_eq_left f,dite_eq_right r,expect_const_zero] using lo
        · simpa only [atQuery,dite_eq_right f,expect_const_zero] using lo
    let rest (p : CheckpointBlockVisit.Completion h) := charges charge (next (answer p.val t)) _ (descend h t p)
    have diff : (𝔼 p : CheckpointBlockVisit.Completion h, (rest p - N*score p.val)) ≤ 0 := by
      let : Nonempty (CheckpointBlockVisit.Completion h) := ⟨p₀⟩
      apply expect_partition (fun p : CheckpointBlockVisit.Completion h => answer p.val t)
      intro b live
      let e := afterEquiv t h b
      rw [Fintype.expect_equiv e _ (fun p => charges charge (next b) _ p - N*score p.val)
        (fun u => congrArg (fun z => z - N*score u.val.val) (extend_value charge next t h b u))]
      rw [expect_sub_distrib,←mul_expect,sub_nonpos]
      exact ih b _ (e live.some)
    rw [expect_sub_distrib,←mul_expect] at diff
    change (𝔼 p : CheckpointBlockVisit.Completion h, (atQuery charge t next h p + rest p)) ≤ _
    rw [expect_add_distrib,Nat.cast_succ,add_mul,one_mul]
    linarith only [here,diff]

open CheckpointInitialResample CheckpointReturnDensity
variable (score : World → ℝ) (lo : ∀ p, 0 ≤ score p) (hi : ∀ p, score p ≤ 1) (padding : ℕ)

include lo hi in
theorem profile_mean {h x cs} (ok : FreshProfile h x cs) (base : CheckpointInitialResample.Completion h x cs) :
    (𝔼 p, returnChance ok (fun w => score w.val) padding p) ≤
      (𝔼 p : CheckpointInitialResample.Completion h x cs, score p.val) + 1/2^padding := by
  let : Nonempty (Reference h x cs) := ⟨((separate ok) base).1⟩
  rw [independent ok,independent ok (fun p => score p.val),←Fintype.expect_const (ι := Reference h x cs) (1/(2:ℝ)^padding),←expect_add_distrib]
  apply expect_le_expect
  intro ref _
  let e := separate ok
  let test := fun r => score (e.symm (ref,r)).val
  have same (r : Rates) : returnChance ok (fun w => score w.val) padding (e.symm (ref,r)) =
      𝔼 b, test (sample padding b) := by simp only [returnChance,withRates,e,Equiv.apply_symm_apply,test]
  change (𝔼 r : Rates, returnChance ok (fun w => score w.val) padding (e.symm (ref,r))) ≤ (𝔼 r, test r) + 1/2^padding
  simp_rw [same]
  rw [Fintype.expect_const]
  exact (sub_le_iff_le_add'.mp (abs_le.mp (sample_bias padding test (fun _ => lo _) (fun _ => hi _))).2)

noncomputable def resampled {α} : Measure α := fun x _ h _ _ p =>
  if ok : FreshProfile h x (profile p.val x) then
    returnChance ok (fun w => score w.val) padding ⟨p.val,p.property,rfl⟩ else 0

include lo hi in
theorem local_mean {α : Type} (x next h fresh fits) (base : CheckpointBlockVisit.Completion h) :
    (𝔼 p, resampled (α := α) score padding x next h fresh fits p) ≤
      (𝔼 p : CheckpointBlockVisit.Completion h, score p.val) + 1/2^padding := by
  let : Nonempty (CheckpointBlockVisit.Completion h) := ⟨base⟩
  rw [←sub_le_iff_le_add',←expect_sub_distrib]
  let key := fun p : CheckpointBlockVisit.Completion h => profile p.val x
  apply expect_partition key
  intro cs live
  let : Nonempty {p : CheckpointBlockVisit.Completion h // key p = cs} := live
  let e := Equiv.subtypeSubtypeEquivSubtypeInter (fun p : World => Agrees p h) (fun p => profile p x = cs)
  by_cases ok : FreshProfile h x cs
  · rw [Fintype.expect_equiv e _ (fun p : CheckpointInitialResample.Completion h x cs =>
        returnChance ok (fun w => score w.val) padding p - score p.val) (fun p => by
          obtain ⟨⟨p,old⟩,hp⟩ := p
          change profile p x = cs at hp
          subst cs
          simp only [resampled,dite_eq_left ok]; rfl),expect_sub_distrib]
    exact sub_le_iff_le_add'.mpr (profile_mean score lo hi padding ok (e live.some))
  · apply expect_le univ_nonempty
    intro p _
    have off : ¬FreshProfile h x (profile p.val.val x) := by
      change ¬FreshProfile h x (key p.val)
      rw [p.property]; exact ok
    simp only [resampled,dite_eq_right off,zero_sub]
    linarith [lo p.val.val,show (0:ℝ) ≤ 1/2^padding by positivity]

include lo hi in
theorem selected_mean (a : Application) (seed : List UInt8) (A : Producer a seed) (N : ℕ)
    (budget : MixedBound (CheckpointPermutation.guard a seed (verified a seed A)) N) :
    (𝔼 p : World, measured a seed (CheckpointInitialBlock.rawInput a seed) A (resampled score padding) p) ≤
      N*((𝔼 p : World, score p) + 1/2^padding) := by
  let : Nonempty (CheckpointBlockVisit.Completion []) := ⟨emptyCompletion.symm (Equiv.refl Block)⟩
  let charge : Meter a seed := resampled score padding
  have pos x next h f r p : 0 ≤ charge x next h f r p := by
    unfold charge resampled
    split
    · exact expect_nonneg fun _ _ => lo _
    · exact le_rfl
  let stat := fun p => score p + 1/2^padding
  have bound := weighted_charges charge stat (fun p => add_nonneg (lo p) (by positivity))
    (fun x next h f r p => by
      rw [show (𝔼 q : CheckpointBlockVisit.Completion h, stat q.val) = (𝔼 q : CheckpointBlockVisit.Completion h, score q.val) + 1/2^padding by
        let : Nonempty (CheckpointBlockVisit.Completion h) := ⟨p⟩
        simp only [stat,expect_add_distrib,Fintype.expect_const]]
      exact local_mean score lo hi padding x next h f r p)
    (forward (checkedProgram a seed A)) [] (emptyCompletion.symm (Equiv.refl Block)) N (mixed_bound a seed _ N budget)
  have eq := Fintype.expect_equiv emptyCompletion.symm _ (fun p => measured a seed (CheckpointInitialBlock.rawInput a seed) A charge p.val) (fun _ => rfl)
  apply eq.le.trans ((expect_le_expect (s := univ) (fun p _ => point a seed _ A charge pos p)).trans (bound.trans_eq ?_))
  rw [←Fintype.expect_equiv emptyCompletion.symm stat (fun p => stat p.val) (fun _ => rfl)]
  simp only [stat,expect_add_distrib,Fintype.expect_const]

end ProtogaLattice.Exec.IVC.CheckpointPrefixTransport
