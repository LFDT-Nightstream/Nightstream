import ProtogaLattice.Proofs.History.Checkpoint.Replay.Initial.AdaptiveReturn

/-! # Forward queries spent rerunning the capped pair at the selected initial address -/

namespace ProtogaLattice.Exec.IVC.CheckpointReturnWork
open AdaptiveFoldGame HistoryAdaptiveFork.ChosenFile CheckpointBlockChosen CheckpointPermutation
  CheckpointNestedBlock CheckpointBlockMatch CheckpointPairCertificate CheckpointPairProgram
  CheckpointBlockLeaf CheckpointReplayResidual CheckpointInitialWalk CheckpointInitialResample
  CheckpointReturnDensity CheckpointAdaptiveReturn CheckpointBlockExposure CheckpointStageCharge
  CheckpointBlockWork Finset Fintype
open scoped BigOperators Classical
variable {h : History} {x : Block} {cs : Profile} (ok : FreshProfile h x cs)

noncomputable def attempts (mark : Completion h x cs → Bool) (padding k : ℕ) (p : Completion h x cs)
    (tape : Retry.Tape (CheckpointWalkTrial.Coin padding) k) : ℕ :=
  if mark p then (Retry.search (fun b => mark (withRates ok p (sample padding b))) k tape).2 else 0

theorem mean (base : Completion h x cs) (mark : Completion h x cs → Bool) (padding k : ℕ) :
    (𝔼 p, 𝔼 tape, (attempts ok mark padding k p tape : ℝ)) ≤ 1 + k*(1/2^padding) := by
  let : Nonempty (Reference h x cs) := ⟨((separate ok) base).1⟩
  rw [independent ok]
  apply Finset.expect_le Finset.univ_nonempty
  intro ref _
  let e := separate ok
  let draw := sample padding
  let test := fun b => mark (e.symm (ref,draw b))
  let w (r : Rates) : ℝ := if mark (e.symm (ref,r)) then 1 else 0
  let cost := 𝔼 tape : Retry.Tape (CheckpointWalkTrial.Coin padding) k, ((Retry.search test k tape).2 : ℝ)
  have avg (r : Rates) : (𝔼 tape, (attempts ok mark padding k (e.symm (ref,r)) tape : ℝ)) = w r * cost := by
    simp only [attempts,withRates,e,Equiv.apply_symm_apply,w,test,draw,cost]
    split <;> simp
  change (𝔼 r : Rates, 𝔼 tape, (attempts ok mark padding k (e.symm (ref,r)) tape : ℝ)) ≤ _
  simp_rw [avg]
  rw [←expect_mul]
  have weighted := (CheckpointEntryRetry.retry_test test draw k _ (fun b => sample_atom padding (draw b))).2
  have mul (b) : (if test b then cost else 0) = w (draw b) * cost := by
    dsimp only [test,w]; split <;> simp
  change (𝔼 b, if test b then cost else 0) ≤ 1 at weighted
  simp_rw [mul] at weighted
  rw [←expect_mul] at weighted
  have bias := sample_bias padding w (fun r => by unfold w; split <;> norm_num) (fun r => by unfold w; split <;> norm_num)
  have lo : 0 ≤ cost := expect_nonneg fun _ _ => Nat.cast_nonneg _
  have hi : cost ≤ (k:ℝ) := Finset.expect_le Finset.univ_nonempty fun bs _ => by exact_mod_cast search_calls_le test k bs
  have compare := mul_le_mul_of_nonneg_right (abs_le.mp bias).1 lo
  have budget := mul_le_mul_of_nonneg_left hi (by positivity : 0 ≤ (1:ℝ)/2^padding)
  change (𝔼 b, w (sample padding b)) * cost ≤ 1 at weighted
  nlinarith only [compare,budget,weighted]

variable (a : Application) (seed : List UInt8) (A : Producer a seed) (slack n L : ℕ)
  (bits : Retry.Tape (Coin slack) n) (padding k : ℕ)

noncomputable def queries {h : History} {x : Block} {cs : Profile} (ok : FreshProfile h x cs)
    (p : Completion h x cs) (tape : Retry.Tape (CheckpointWalkTrial.Coin padding) k) : ℕ :=
  let mark := returnsTo a seed A slack n L bits x
  let world := fun b => (withRates ok p (sample padding b)).val
  if mark p.val then searchCost (fun b => mark (world b))
    (fun b => ((attemptPair a seed A slack n L bits).trace (world b)).length) k tape else 0

theorem queries_le {h : History} {x : Block} {cs : Profile} (ok : FreshProfile h x cs)
    (p : Completion h x cs) (tape : Retry.Tape (CheckpointWalkTrial.Coin padding) k) :
    queries a seed A slack n L bits padding k ok p tape ≤
      L * attempts ok (fun z => returnsTo a seed A slack n L bits x z.val) padding k p tape := by
  unfold queries attempts
  dsimp only
  split
  · exact searchCost_le _ _ L (fun b => trace_bound _ (CheckpointPairFuel.cutoff_bound L _)) k tape
  · simp

noncomputable def siteWork : Meter a seed :=
  fun x _ h _ _ p => if ok : FreshProfile h x (profile p.val x) then
    𝔼 tape, (queries a seed A slack n L bits padding k ok ⟨p.val,p.property,rfl⟩ tape : ℝ)
  else 0

theorem at_profile (h : History) (x : Block) (cs : Profile) (ok : FreshProfile h x cs)
    (p : Completion h x cs) (next fresh fits) :
    siteWork a seed A slack n L bits padding k x next h fresh fits ⟨p.val,p.property.1⟩ =
      𝔼 tape, (queries a seed A slack n L bits padding k ok p tape : ℝ) := by
  obtain ⟨q,ag,rfl⟩ := p
  simp only [siteWork,dite_eq_left ok]

theorem original_work (N : ℕ)
    (budget : MixedBound (CheckpointPermutation.guard a seed (verified a seed A)) N) (room : N < Params.v1Modulus^5) :
    (𝔼 p : World, measured a seed (CheckpointInitialBlock.rawInput a seed) A
      (siteWork a seed A slack n L bits padding k) p) ≤ N*(L*(1+k*(1/2^padding))) := by
  apply CheckpointStageCharge.original_mean _ _ _ _ _
  · intro x next h fresh fits p
    unfold siteWork
    split
    · exact expect_nonneg fun _ _ => Nat.cast_nonneg _
    · exact le_rfl
  · positivity
  · exact budget
  · exact room
  · intro x next h fresh fits live size
    have bound := CheckpointInitialAverage.restrict_mean live.some fresh
      (siteWork a seed A slack n L bits padding k x next h fresh fits) (L*(1+k*(1/2^padding))) (by positivity) 0 le_rfl N size
      (CheckpointInitialRate.room_walk room)
    rw [zero_mul,add_zero] at bound
    apply bound
    · intro cs ok live'
      simp_rw [at_profile a seed A slack n L bits padding k h x cs ok]
      have per := expect_le_expect (s := univ) fun p _ => expect_le_expect (s := univ) fun tape _ =>
        (Nat.cast_le (α := ℝ)).mpr (queries_le a seed A slack n L bits padding k ok p tape)
      simp only [Nat.cast_mul,←mul_expect] at per
      exact per.trans (mul_le_mul_of_nonneg_left (mean ok live'.some _ padding k) (Nat.cast_nonneg _))
    · intro p off
      simp only [siteWork,dite_eq_right off,le_refl]

end ProtogaLattice.Exec.IVC.CheckpointReturnWork
