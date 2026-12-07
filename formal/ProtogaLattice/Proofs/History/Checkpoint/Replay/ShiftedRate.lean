import ProtogaLattice.Proofs.History.Checkpoint.Replay.Initial.Match
import ProtogaLattice.Proofs.History.Checkpoint.Replay.Scan.Rate
import ProtogaLattice.Proofs.History.Checkpoint.Replay.Initial.Average

/-! # Raw-scan miss rates after resampling an initial checkpoint -/

namespace ProtogaLattice.Exec.IVC.CheckpointShiftedRate
open CheckpointInitialWalk CheckpointInitialResample CheckpointPermutation Finset Fintype
open scoped BigOperators Classical
variable {h : History} {x : Block} {cs : Profile}

theorem profile_mean (ok : FreshProfile h x cs) (stat : Completion h x cs → ℝ) :
    (𝔼 p : Completion h x cs, 𝔼 b : CheckpointInitialWalk.Rates, stat (withRates ok p b)) = 𝔼 p, stat p := by
  rw [independent ok (fun p => 𝔼 b : CheckpointInitialWalk.Rates, stat (withRates ok p b)), independent ok stat]
  apply expect_congr rfl
  intro ref _
  simp only [withRates,Equiv.apply_symm_apply,Fintype.expect_const]

theorem profile_sample [Nonempty (Completion h x cs)] (ok : FreshProfile h x cs) (stat : Completion h x cs → ℝ) (slack : ℕ)
    (lo : ∀ q, 0 ≤ stat q) (hi : ∀ q, stat q ≤ 1) :
    (𝔼 p : Completion h x cs, 𝔼 b : CheckpointWalkTrial.Coin slack, stat (withRates ok p (sample slack b))) ≤
      (𝔼 p, stat p) + 1/2^slack := by
  have per (p : Completion h x cs) : (𝔼 b, stat (withRates ok p (sample slack b))) ≤
      (𝔼 y, stat (withRates ok p y)) + 1/2^slack := by
    let score := fun y => stat (withRates ok p y)
    have bias := (abs_le.mp (sample_bias slack score (fun y => lo _) (fun y => hi _))).2
    dsimp only [score] at bias
    linarith
  have mean := expect_le_expect (s := univ) (fun p _ => per p)
  rw [expect_add_distrib,profile_mean,Fintype.expect_const] at mean
  exact mean

open CheckpointInitialAverage
noncomputable def shift (stat : Equiv.Perm Block → ℝ) (slack : ℕ) (p : Worlds h) (x : Block) : ℝ :=
  if ok : FreshProfile h x (profile p.val x) then
    𝔼 b : CheckpointWalkTrial.Coin slack, stat (withRates ok ⟨p.val,p.property,rfl⟩ (sample slack b)).val
  else 1

theorem shift_bound (p₀ : Worlds h) (fresh : x ∉ h.map Prod.fst)
    (stat : Equiv.Perm Block → ℝ) (lo : ∀ q, 0 ≤ stat q) (hi : ∀ q, stat q ≤ 1)
    (N slack : ℕ) (size : h.length ≤ N) (room : N+6 ≤ Params.v1Modulus^12) :
    (𝔼 p : Worlds h, shift stat slack p x) ≤ (𝔼 p : Worlds h, stat p.val) + (1/2^slack + capLoss N) := by
  let err := fun p : Worlds h => shift stat slack p x - stat p.val
  have good (cs : Profile) (ok : FreshProfile h x cs) (live : Nonempty (Completion h x cs)) :
      (𝔼 p : Completion h x cs, err ⟨p.val,p.property.1⟩) ≤ 1/2^slack := by
    have per (p : Completion h x cs) : err ⟨p.val,p.property.1⟩ =
        (𝔼 b : CheckpointWalkTrial.Coin slack, stat (withRates ok p (sample slack b)).val) - stat p.val := by
      obtain ⟨v,agree,rfl⟩ := p
      simp only [err,shift,dite_eq_left ok]
    simp_rw [per]
    rw [expect_sub_distrib]
    linarith [profile_sample ok (fun p => stat p.val) slack (fun _ => lo _) (fun _ => hi _)]
  have dirty (p : Worlds h) (off : ¬ FreshProfile h x (profile p.val x)) : err p ≤ 1 := by
    dsimp only [err,shift]
    rw [dite_eq_right off]
    linarith [lo p.val]
  have bound := restrict_mean p₀ fresh err (1/2^slack) (by positivity) 1 (by norm_num) N size room good dirty
  dsimp only [err] at bound
  rw [expect_sub_distrib,one_mul] at bound
  linarith

open CheckpointBlockVisits CheckpointBlockChosen CheckpointBlockVisit RoK.PermQuery RoK.SelectedCheckpoint
variable {α : Type} (stat : Equiv.Perm Block → ℝ) (padding : ℕ)

noncomputable def total : Measure α := fun x _ _ _ _ p => shift stat padding p x
noncomputable def excess : Measure α := fun x _ _ _ _ p => shift stat padding p x - stat p.val

theorem charge_budget (score : {h : CheckpointBlockVisits.History} → Worlds h → Block → ℝ)
    (nonneg : ∀ p, 0 ≤ stat p) (a : Run α) (h : CheckpointBlockVisits.History)
    (p : CheckpointBlockVisit.Completion h) (N : ℕ) (budget : a.QueryBound N) :
    charges (fun x _ _ _ _ p => score p x) a h p ≤ charges (fun x _ _ _ _ p => score p x - stat p.val) a h p + N * stat p.val := by
  induction budget generalizing h with
  | pure v N =>
    simp only [charges,zero_add]
    exact mul_nonneg (Nat.cast_nonneg _) (nonneg _)
  | @query t k N _ ih =>
    have here : atQuery (fun x _ _ _ _ p => score p x) t k h p ≤ atQuery (fun x _ _ _ _ p => score p x - stat p.val) t k h p + stat p.val := by
      cases t with
      | inr => simpa only [atQuery,zero_add] using nonneg p.val
      | inl x =>
        by_cases fresh : x ∉ h.map Prod.fst
        · by_cases fits : h.length < Params.v1Modulus^5
          · simp only [atQuery,dite_eq_left fresh,dite_eq_left fits,sub_add_cancel,le_refl]
          · simpa only [atQuery,dite_eq_left fresh,dite_eq_right fits,zero_add] using nonneg p.val
        · simpa only [atQuery,dite_eq_right fresh,zero_add] using nonneg p.val
    have tail := ih (answer p.val t) _ (descend h t p)
    change _ ≤ _ + N * stat p.val at tail
    simp only [charges,Nat.cast_add,Nat.cast_one,add_mul,one_mul]
    linarith

private theorem shift_nonneg (lo : ∀ q, 0 ≤ stat q) (h : CheckpointBlockVisits.History) (p : Worlds h) (x : Block) :
    0 ≤ shift stat padding p x := by
  unfold shift
  split
  · exact expect_nonneg (fun _ _ => lo _)
  · norm_num

theorem visited (lo : ∀ q, 0 ≤ stat q) (hi : ∀ q, stat q ≤ 1) (a : Run α) (N : ℕ) (budget : a.QueryBound N)
    (room : N < Params.v1Modulus^5) :
    (𝔼 p : Worlds [], charges (total stat padding) a [] p) ≤
      N * ((𝔼 p : Worlds [], stat p.val) + (1/2^padding + capLoss N)) := by
  let p₀ : Worlds [] := ⟨Equiv.refl _,by simp [RoK.Agrees]⟩
  have enough : N+6 ≤ Params.v1Modulus^12 := by
    have := (by decide +kernel : Params.v1Modulus^5+6 ≤ Params.v1Modulus^12)
    omega
  have base := charges_bound (excess (α := α) stat padding) (1/2^padding + capLoss N)
    (by unfold capLoss; positivity) N room (a := a) (h := []) (p₀ := p₀) (N := N) (bounded := budget) (fits := by simp)
  have small := base (fun x _ h fresh _ live size => by
    have b := shift_bound (Classical.choice live) fresh stat lo hi N padding size enough
    change (𝔼 p : Worlds h, (shift stat padding p x - stat p.val)) ≤ _
    rw [expect_sub_distrib]
    linarith)
  have per := expect_le_expect (s := univ) (fun p _ => charge_budget stat (fun p x => shift stat padding p x) lo a [] p N budget)
  change (𝔼 p : Worlds [], charges (total stat padding) a [] p) ≤
    𝔼 p : Worlds [], (charges (excess stat padding) a [] p + N*stat p.val) at per
  rw [expect_add_distrib,←mul_expect] at per
  linarith [mul_add (N:ℝ) (𝔼 p : Worlds [], stat p.val) (1/2^padding + capLoss N)]
open Protocols.IVC LaneCost AdaptiveFoldGame HistoryAdaptiveFork.ChosenFile CheckpointBlockExposure
  CheckpointBlockWork CheckpointBlockMatch CheckpointEmbeddedSite CheckpointVerifierBudget CheckpointSavedPair
  OracleSpec OracleComp
variable (k : KeyInput) (A : OracleComp Mixed (Option (Submission k.app (List.ofFn k.seed))))
local notation "seed" => List.ofFn k.seed
local notation "G" => guarded k A

abbrev SiteScore := {h : CheckpointBlockVisits.History} → Worlds h → Block → ℝ

noncomputable def siteMeasure (score : SiteScore) : Measure α := fun x _ _ _ _ p => score p x

noncomputable def selectedScore (score : SiteScore) (p : Equiv.Perm Block) : ℝ :=
  match (raw k A).run p with
  | none => 0
  | some r =>
    let x := CheckpointInitialBlock.rawInput k.app seed r.1 p
    match (inspect x (forward G) []).run (answer p) with
    | .found s => if old : RoK.Agrees p s.before then score ⟨p,old⟩ x else 1
    | _ => 1

noncomputable def fileScore := selectedScore k A (fun p x => shift stat padding p x)

private theorem file_charge (score : SiteScore) (lo : ∀ h (p : Worlds h) x, 0 ≤ score p x)
    (hi : ∀ h (p : Worlds h) x, score p x ≤ 1)
    (p : Equiv.Perm Block) (S : ℕ) (budget : MixedBound A S)
    (room : S+2*rowCost k.app seed < Params.v1Modulus^5) :
    selectedScore k A score p ≤ (if ¬Clean k.app seed G p then (1:ℝ) else 0) +
      charges (siteMeasure score) (forward G) [] ⟨p,by simp [RoK.Agrees]⟩ := by
  have pos := charges_nonneg (siteMeasure (α := Option (Submission k.app seed)) score)
    (fun x _ h _ _ pp => lo h pp x) (forward G) [] ⟨p,by simp [RoK.Agrees]⟩
  unfold selectedScore
  cases got : (raw k A).run p with
  | none => dsimp only; split <;> linarith
  | some r =>
    let x := CheckpointInitialBlock.rawInput k.app seed r.1 p
    by_cases clean : Clean k.app seed G p
    · rw [ite_eq_right (not_not_intro clean),zero_add]
      obtain ⟨s,site,old,fresh,_,_,_⟩ := CheckpointAbsorbedSite.returned_history k.app seed
        (CheckpointInitialBlock.absorbedOps k.app seed) (CheckpointInitialBlock.tail k.app seed)
        (CheckpointInitialBlock.file_ops k.app seed) (CheckpointInitialBlock.query k.app seed) p A r
        ((raw_value k A p).symm.trans got) clean
      change (inspect x (forward G) []).run (answer p) = .found s at site
      have found : (locate x (forward G) []).run (answer p) = .found s := by simpa only [inspect,List.map_nil,List.not_mem_nil,ite_false] using site
      have len := found_length x G [] p s _ (mixed_bound k.app seed _ _ (guard_budget k.app seed A S budget)) found
      have valid : s.before.length < Params.v1Modulus^5 := (show s.before.length ≤ _ by simpa only [List.length_nil,zero_add] using len).trans_lt room
      dsimp only
      change (match (inspect x (forward G) []).run (answer p) with
        | .found s => if old : RoK.Agrees p s.before then score ⟨p,old⟩ x else 1
        | _ => 1) ≤ _
      simp only [site,dite_eq_left old]
      have bill := located_charge (siteMeasure score) (fun x _ h _ _ pp => lo h pp x)
        x G [] (⟨p,by simp [RoK.Agrees]⟩ : Worlds []) s old found
      change x ∉ s.before.map Prod.fst at fresh
      simpa only [atQuery,dite_eq_left fresh,dite_eq_left valid,siteMeasure] using bill
    · rw [ite_eq_left clean]
      dsimp only
      split <;> try linarith
      split
      next ok => exact (hi _ ⟨p,ok⟩ x).trans (by linarith)
      next => linarith

theorem selected_mean (score : SiteScore) (lo : ∀ h (p : Worlds h) x, 0 ≤ score p x)
    (hi : ∀ h (p : Worlds h) x, score p x ≤ 1) (S : ℕ) (budget : MixedBound A S) (rate : ℝ) :
    let N := S+2*rowCost k.app seed
    N < Params.v1Modulus^5 →
    (𝔼 p : Worlds [], charges (siteMeasure score) (forward G) [] p) ≤ rate →
    (𝔼 p, selectedScore k A score p) ≤ capacityLoss N + rate := by
  intro N room visit
  have bound := mixed_bound k.app seed _ N (guard_budget k.app seed A S budget)
  let cost := fun p : Equiv.Perm Block => charges (siteMeasure score) (forward G) [] ⟨p,by simp [RoK.Agrees]⟩
  have enough := room.le.trans (Nat.pow_le_pow_right (by decide : 0 < Params.v1Modulus) (by decide : 5 ≤ 12))
  have limit := CheckpointBlockCoverage.capacity_loss (tag k.app seed) (forward G) N bound enough
  have cast := (Rat.cast_le (K := ℝ)).mpr limit
  push_cast at cast
  have dirty : (𝔼 p : Equiv.Perm Block, if ¬Clean k.app seed G p then (1:ℝ) else 0) ≤ capacityLoss N := by
    rw [Fintype.expect_eq_sum_div_card,Finset.sum_boole,Fintype.card_perm]
    simpa only [Clean,not_not,capacityLoss,Nat.cast_pow,Nat.cast_add] using cast
  have per := expect_le_expect (s := univ) (fun p _ => file_charge k A score lo hi p S budget room)
  rw [expect_add_distrib] at per
  apply per.trans (add_le_add dirty _)
  change (𝔼 p, cost p) ≤ _
  rw [Fintype.expect_equiv emptyCompletion.symm cost (fun p => cost p.val) (fun _ => rfl)]
  exact visit

theorem file_mean (lo : ∀ p, 0 ≤ stat p) (hi : ∀ p, stat p ≤ 1) (S : ℕ) (budget : MixedBound A S) :
    let N := S+2*rowCost k.app seed
    N < Params.v1Modulus^5 → (𝔼 p, fileScore stat padding k A p) ≤
      capacityLoss N + N*((𝔼 p, stat p) + (1/2^padding + capLoss N)) := by
  intro N room
  apply selected_mean k A (fun p x => shift stat padding p x) (shift_nonneg stat padding lo) _ S budget _ room
  · have visit := visited stat padding lo hi (forward G) N (mixed_bound k.app seed _ N (guard_budget k.app seed A S budget)) room
    rw [←Fintype.expect_equiv emptyCompletion.symm stat (fun p => stat p.val) (fun _ => rfl)] at visit
    exact visit
  · intro h p x
    unfold shift
    split
    · exact (expect_le_expect (g := fun _ => (1:ℝ)) (fun _ _ => hi _)).trans_eq (Fintype.expect_const _)
    · rfl

theorem selected_scan (S padding slack n cap : ℕ) (budget : MixedBound A S) :
    let R := rowCost k.app seed
    let N := S+2*R
    N < Params.v1Modulus^5 → S+R+S+1+n*(S+R) ≤ cap →
    (𝔼 p, fileScore (fun q => CheckpointScanRate.gameRate k A q slack n cap) padding k A p) ≤
      capacityLoss N + N*(CheckpointScanRate.idealLoss k S slack n + (1/2^padding + capLoss N)) := by
  intro R N room fuel
  let score := fun p => CheckpointScanRate.gameRate k A p slack n cap
  have lo (p) : 0 ≤ score p := expect_nonneg (fun _ _ => by split <;> norm_num)
  have hi (p) : score p ≤ 1 :=
    (expect_le_expect (g := fun _ => (1:ℝ)) (fun _ _ => by split <;> norm_num)).trans_eq (Fintype.expect_const _)
  have fits := room.le.trans (Nat.pow_le_pow_right (by decide : 0 < Params.v1Modulus) (by decide : 5 ≤ 12))
  have inner := CheckpointScanRate.ideal_game k A S slack n cap budget (Nat.le_add_right S _ |>.trans_lt room) fits fuel
  have outer := file_mean score padding k A lo hi S budget room
  change (𝔼 p, score p) ≤ CheckpointScanRate.idealLoss k S slack n at inner
  apply outer.trans
  change capacityLoss N + (N:ℝ)*((𝔼 p, score p) + (1/2^padding + capLoss N)) ≤ _
  gcongr


theorem covered_cases (f : File k.app seed) (p : Equiv.Perm Block) (slack n cap : ℕ)
    (bits : Retry.Tape (CheckpointNestedBlock.Coin slack) n) :
    let bounded := CheckpointScanRate.boundedReturn k A p
    let pair := (CheckpointPairFuel.cutoff cap (CheckpointRepeatedScan.run k A slack n bits)).run p
    let uncovered := CheckpointRepeatedCoverage.scanCovered k A f slack n cap bits p = false
    (if uncovered then (1:ℝ) else 0) =
      (if (CheckpointScanRate.game k A slack n cap bits).run p then 1 else 0) +
      (if ¬bounded ∧ uncovered then 1 else 0) +
      (if bounded ∧ pair.isSome ∧ uncovered then 1 else 0) := by
  intro bounded pair uncovered
  rw [CheckpointScanRate.game_value]
  change _ = (if decide bounded && pair.isNone then _ else _) + _ + _
  have empty (h : pair = none) : uncovered := by
    change pair.any _ = false
    rw [h]
    rfl
  cases h : pair <;> by_cases b : bounded <;> simp [h,b,empty]

open CheckpointInitialBlock HistoryFoldCollision in
theorem returned_identity (A : OracleComp Mixed (Option (Submission k.app (List.ofFn k.seed))))
    (p q : Equiv.Perm Block) (r t : Submission k.app (List.ofFn k.seed))
    (s : Site Block (Option (Submission k.app (List.ofFn k.seed))))
    (one : (raw k A).run p = some r) (two : (raw k A).run q = some t)
    (cleanP : Clean k.app (List.ofFn k.seed) (guarded k A) p)
    (cleanQ : Clean k.app (List.ofFn k.seed) (guarded k A) q)
    (hf : r.1.folds < 64) (hg : t.1.folds < 64)
    (site : (inspect (rawInput k.app (List.ofFn k.seed) r.1 p) (forward (guarded k A)) []).run
      (RoK.PermQuery.answer p) = .found s)
    (agree : RoK.Agrees q s.before)
    (same : rawInput k.app (List.ofFn k.seed) r.1 p = rawInput k.app (List.ofFn k.seed) t.1 q) :
    fileStatement k.app (List.ofFn k.seed) r.1 = fileStatement k.app (List.ofFn k.seed) t.1 ∨
      (CheckpointTerminalRows.DigestCollision k.app (List.ofFn k.seed) r.1 t.1 ∧
        CheckpointPhysicalReport.checkBytes k.app (List.ofFn k.seed)
          (CheckpointReplayMatch.digestBytes k.app (List.ofFn k.seed) r.1 t.1) = true) := by
  have sameOrCollision := (returned_statement k.app (List.ofFn k.seed) A p q r t s ((raw_value k A p).symm.trans one)
    ((raw_value k A q).symm.trans two) cleanP cleanQ hf hg site agree same).2
  exact sameOrCollision.imp_right fun collision => ⟨collision,CheckpointReplayMatch.checked_digest _ _ _ _ collision⟩

end ProtogaLattice.Exec.IVC.CheckpointShiftedRate
