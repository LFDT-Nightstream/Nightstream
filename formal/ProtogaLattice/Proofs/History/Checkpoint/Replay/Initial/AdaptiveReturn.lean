import ProtogaLattice.Proofs.History.Checkpoint.Replay.Initial.ReturnDensity

/-! # Retrying the initial address selected by the capped pair's original file -/

namespace ProtogaLattice.Exec.IVC.CheckpointAdaptiveReturn
open AdaptiveFoldGame HistoryAdaptiveFork.ChosenFile CheckpointBlockChosen CheckpointPermutation
  CheckpointNestedBlock CheckpointBlockMatch CheckpointPairCertificate CheckpointPairProgram
  CheckpointBlockLeaf CheckpointReplayResidual CheckpointInitialWalk CheckpointInitialResample
  CheckpointReturnDensity Finset Fintype
open scoped BigOperators Classical

variable (a : Application) (seed : List UInt8) (A : Producer a seed) (slack n L : ℕ)
  (bits : Retry.Tape (Coin slack) n)

noncomputable def forkResult {h : History} {x : Block} {cs : Profile} (ok : FreshProfile h x cs)
    (p : Completion h x cs) (padding k : ℕ) (tape : Retry.Tape (CheckpointWalkTrial.Coin padding) k) : Option World :=
  let mark := returnsTo a seed A slack n L bits x
  let world := fun b => (withRates ok p (sample padding b)).val
  if mark p.val then
    ((Retry.search (fun b => mark (world b)) k tape).1.filter (fun b => decide (sample padding b ≠ rates p.val x))).map world
  else none

theorem result_support {h : History} {x : Block} {cs : Profile} (ok : FreshProfile h x cs)
    (p : Completion h x cs) (padding k : ℕ) (tape : Retry.Tape (CheckpointWalkTrial.Coin padding) k)
    (q : World) (hit : forkResult a seed A slack n L bits ok p padding k tape = some q) :
    RoK.Agrees q h ∧ profile q x = cs ∧ rates q x ≠ rates p.val x ∧
      ∃ v u, (attemptPair a seed A slack n L bits).run p.val = some v ∧
        (attemptPair a seed A slack n L bits).run q = some u ∧ Clean a seed (guardedRun a seed A) p.val ∧
        Clean a seed (guardedRun a seed A) q ∧ initialAddress a seed p.val v = x ∧ initialAddress a seed q u = x := by
  unfold forkResult at hit
  dsimp only at hit
  split at hit
  next first =>
    obtain ⟨b,kept,rfl⟩ := Option.map_eq_some_iff.mp hit
    obtain ⟨found,distinct⟩ := Option.filter_eq_some_iff.mp kept
    have second := search_read _ k tape b found
    obtain ⟨v,hv,c,xv⟩ := of_decide_eq_true first
    obtain ⟨u,hu,d,xu⟩ := of_decide_eq_true second
    obtain ⟨ag,prof,rate⟩ := realized ok p (sample padding b)
    exact ⟨ag,prof,(fun eq => (of_decide_eq_true distinct) (rate.symm.trans eq)),v,u,hv,hu,c,d,xv,xu⟩
  next => contradiction

theorem loss_eq {h : History} {x : Block} {cs : Profile} (ok : FreshProfile h x cs)
    (p : Completion h x cs) (padding k : ℕ) :
    forkLoss ok (fun z => returnsTo a seed A slack n L bits x z.val) padding k p =
      𝔼 tape, if returnsTo a seed A slack n L bits x p.val ∧
        (forkResult a seed A slack n L bits ok p padding k tape).isNone then (1:ℝ) else 0 := by
  unfold forkLoss forkResult
  dsimp only
  split
  next first =>
    apply expect_congr rfl
    intro tape _
    simp only [first,true_and,Option.isNone_map]
    cases (Retry.search _ k tape).1 with
    | none => simp [Retry.miss]
    | some b =>
      by_cases same : sample padding b = rates p.val x <;> simp [Retry.miss,same]
  next first => simp [first]

open CheckpointStageCharge CheckpointBlockWork

noncomputable def siteLoss (padding k : ℕ) : Meter a seed :=
  fun x _ h _ _ p =>
    let mark := returnsTo a seed A slack n L bits x
    if ok : FreshProfile h x (profile p.val x) then
      forkLoss ok (fun u => mark u.val) padding k ⟨p.val,p.property,rfl⟩
    else if mark p.val then 1 else 0

theorem compatible_loss (padding k : ℕ) (cs : Profile) (h : History) (x : Block)
    (fresh : x ∉ h.map Prod.fst) (room : h.length < Params.v1Modulus^5)
    (ok : FreshProfile h x cs) (p : Completion h x cs) (next) :
    siteLoss a seed A slack n L bits padding k x next h fresh room ⟨p.val,p.property.1⟩ =
      forkLoss ok (fun u => returnsTo a seed A slack n L bits x u.val) padding k p := by
  obtain ⟨w,agree,rfl⟩ := p
  simp only [siteLoss,dite_eq_left ok]

noncomputable def retryBound (padding k : ℕ) : ℝ :=
  1 / ((k:ℝ)+1) + (1 / (Fintype.card Rates : ℝ) + 1/2^padding) + 1/2^padding

theorem site_nonneg (padding k : ℕ) (x next h fresh fits p) :
    0 ≤ siteLoss a seed A slack n L bits padding k x next h fresh fits p := by
  unfold siteLoss
  dsimp only
  split
  · unfold forkLoss
    dsimp only
    split
    · apply expect_nonneg
      intro bs _
      cases (Retry.search _ k bs).1 <;> simp [Retry.miss]; split <;> norm_num
    · exact le_rfl
  · split <;> norm_num

theorem selected_loss (padding k N : ℕ)
    (budget : MixedBound (CheckpointPermutation.guard a seed (CheckpointBlockExposure.verified a seed A)) N) (room : N < Params.v1Modulus^5) :
    (𝔼 p : World, measured a seed (CheckpointInitialBlock.rawInput a seed) A
      (siteLoss a seed A slack n L bits padding k) p) ≤ N*(retryBound padding k + CheckpointInitialAverage.capLoss N) := by
  apply CheckpointStageCharge.original_mean _ _ _ _ _
  · exact site_nonneg a seed A slack n L bits padding k
  · unfold retryBound CheckpointInitialAverage.capLoss
    positivity
  · exact budget
  · exact room
  · intro x next h fresh fits live size
    have pos : 0 ≤ retryBound padding k := by unfold retryBound; positivity
    have bound := CheckpointInitialAverage.restrict_mean live.some fresh
      (siteLoss a seed A slack n L bits padding k x next h fresh fits) _ pos 1 zero_le_one N size
      (CheckpointInitialRate.room_walk room)
    rw [one_mul] at bound
    apply bound
    · intro cs ok live'
      simp_rw [compatible_loss a seed A slack n L bits padding k cs h x fresh fits ok]
      exact fixed_checkpoint ok live'.some _ padding k
    · intro p off
      simp only [siteLoss,dite_eq_right off]
      split <;> norm_num


open RoK.SelectedCheckpoint RoK.PermQuery CheckpointBlockExposure
noncomputable def originalLoss (padding k : ℕ) (p : World) : ℝ :=
  match (attemptPair a seed A slack n L bits).run p with
  | none => 0
  | some v =>
    if escape a seed A p then 0 else
    let x := initialAddress a seed p v
    match (inspect x (scanProgram a seed A) []).run (RoK.PermQuery.answer p) with
    | .found s => if valid : RoK.Agrees p s.before ∧ x ∉ s.before.map Prod.fst ∧ s.before.length < Params.v1Modulus^5 then
        siteLoss a seed A slack n L bits padding k x s.next s.before valid.2.1 valid.2.2 ⟨p,valid.1⟩ else 1
    | _ => 1

theorem original_le (padding k N : ℕ)
    (budget : MixedBound (CheckpointPermutation.guard a seed (CheckpointBlockExposure.verified a seed A)) N)
    (room : N < Params.v1Modulus^5) (p : World) :
    originalLoss a seed A slack n L bits padding k p ≤
      measured a seed (CheckpointInitialBlock.rawInput a seed) A (siteLoss a seed A slack n L bits padding k) p := by
  let B := scanProgram a seed A
  unfold originalLoss
  cases pair : (attemptPair a seed A slack n L bits).run p with
  | none =>
    unfold measured
    dsimp only
    cases (forward (checkedProgram a seed A)).run (RoK.PermQuery.answer p) with
    | none => exact le_rfl
    | some row =>
      dsimp only
      split
      · exact le_rfl
      · split
        next s =>
          split
          · exact site_nonneg a seed A slack n L bits padding k _ _ _ _ _ _
          · exact le_rfl
        exact le_rfl
  | some v =>
    have raw := (support a seed p A slack n bits v (uncapped a seed A slack n L p bits v pair)).2.2.2.1
    unfold measured
    simp only [raw]
    by_cases esc : escape a seed A p
    · simp [esc]
    simp only [ite_eq_right esc]
    let x := initialAddress a seed p v
    have accepted := (CheckpointBlockExposure.verified_row a seed p A v.original).mp (CheckpointFixedRow.verified_output a seed p A v.original raw)
    obtain ⟨s,site,agree,fresh,_,_⟩ := CheckpointInitialBlock.accepted_history a seed p A v.original accepted.1 accepted.2 esc
    change (inspect x B []).run (RoK.PermQuery.answer p) = .found s at site
    have located := site
    rw [inspect,ite_eq_right (by simp)] at located
    have size := found_length x (checkedProgram a seed A) [] p s N (mixed_bound a seed _ _ budget) located
    have fits : s.before.length < Params.v1Modulus^5 := by simp only [List.length_nil,zero_add] at size; omega
    have live : RoK.Agrees p s.before ∧ x ∉ s.before.map Prod.fst ∧ s.before.length < Params.v1Modulus^5 := ⟨agree,fresh,fits⟩
    simp only [← show x = initialAddress a seed p v from rfl, ← show B = scanProgram a seed A from rfl,
      site,dite_eq_left live,le_refl]

theorem adaptive_loss (padding k N : ℕ)
    (budget : MixedBound (CheckpointPermutation.guard a seed (CheckpointBlockExposure.verified a seed A)) N)
    (room : N < Params.v1Modulus^5) :
    (𝔼 p : World, originalLoss a seed A slack n L bits padding k p) ≤
      N*(retryBound padding k + CheckpointInitialAverage.capLoss N) :=
  (expect_le_expect (fun p _ => original_le a seed A slack n L bits padding k N budget room p)).trans
    (selected_loss a seed A slack n L bits padding k N budget room)

noncomputable def failedReturn (padding k : ℕ) (p : World) : ℝ :=
  (if ((attemptPair a seed A slack n L bits).run p).isSome ∧ escape a seed A p then 1 else 0) +
    originalLoss a seed A slack n L bits padding k p

theorem from_original_run (padding k N : ℕ)
    (budget : MixedBound (CheckpointPermutation.guard a seed (CheckpointBlockExposure.verified a seed A)) N)
    (room : N < Params.v1Modulus^5) :
    (𝔼 p : World, failedReturn a seed A slack n L bits padding k p) ≤
      capacityLoss N + N*(retryBound padding k + CheckpointInitialAverage.capLoss N) := by
  simp only [failedReturn,expect_add_distrib]
  apply add_le_add _ (adaptive_loss a seed A slack n L bits padding k N budget room)
  have cap := cap_mean a seed A N (mixed_bound a seed _ N budget) room
  have law := Fintype.expect_equiv emptyCompletion
    (fun p => if escape a seed A p.val then (1:ℝ) else 0)
    (fun p => if escape a seed A p then (1:ℝ) else 0) (fun _ => rfl)
  rw [law] at cap
  refine le_trans (expect_le_expect (s := univ) ?_) cap
  intro p _
  by_cases off : escape a seed A p <;> simp [off]; split <;> norm_num

end ProtogaLattice.Exec.IVC.CheckpointAdaptiveReturn
