import ProtogaLattice.Proofs.History.Checkpoint.Replay.Parent.Target
import ProtogaLattice.Proofs.History.Checkpoint.Replay.Scan.Rate

/-! # Original-run probability of a failed parent's bounded raw return -/

namespace ProtogaLattice.Exec.IVC.CheckpointParentReturnRate
open Math Protocols Protocols.IVC LaneCost AdaptiveFoldGame HistoryAdaptiveFork.ChosenFile CheckpointPermutation
  CheckpointSavedPair CheckpointFailedPrediction CheckpointBlockWork CheckpointVerifierBudget CheckpointRepeatedAddress
  CheckpointRepeatedFork CheckpointBlockMatch CheckpointEmbeddedSite CheckpointScanRate CheckpointBlockExposure
  RoK.SelectedCheckpoint RoK.PermQuery CheckpointBlockVisit CheckpointBlockChosen CheckpointBlockFamily
  CheckpointNestedBlock OracleComp OracleSpec Finset Fintype
open scoped Classical BigOperators
variable (k : KeyInput) (B : OracleComp Mixed CheckpointClearFileProducer.Arguments)
variable (limits : ℕ → CheckpointHistoryReplay.Limits) (caps tries : ℕ → ℕ) (history : CheckpointCheckedSeeded.Coins limits tries)
local notation "A" => producer k B limits caps tries history
local notation "seed" => List.ofFn k.seed
local notation "G" => guarded k A
local notation "P" => forward (simulateQ (lower k.app seed) A)
local notation "Q" => Params.v1Modulus

attribute [local irreducible] available
set_option maxRecDepth 4000 in
theorem exhausted (p : World) (eligible : admits k A p) (clean : Clean k.app seed G p) (n : ℕ) :
    (selectedStats k A p n).1 = 1 := by
  obtain ⟨r,x,s,selected,found,old,fresh,room,good⟩ := eligible
  obtain ⟨t,hit⟩ := Option.isSome_iff_exists.mp good
  have atOriginal := Option.filter_eq_some_iff.mp hit
  have orig : (raw k A).run p = some t :=
    (CheckpointPairOracle.lower_law p (CheckpointPairOracle.of_lowered _)).1.trans
      (((located x P [] p (by simp [RoK.Agrees]) (by simp) s found).2.2 p old).1.trans atOriginal.1)
  have consistent := unique_prefix k A p x s found clean
  have none (xs) : attempt (⟨p,old⟩ : Completion s.before) fresh room (read k x s.next s.before) n xs = none := by
    cases got : attempt (⟨p,old⟩ : Completion s.before) fresh room (read k x s.next s.before) n xs with
    | none => rfl
    | some pair =>
      obtain ⟨q,u⟩ := pair
      obtain ⟨alt,ok,_,_,diff⟩ := alternative k A p x s found old fresh room n xs q u got
      exact (diff (CheckpointParentTarget.incompatible_challenges k B limits caps tries history s.before x p q t u
        orig alt consistent (of_decide_eq_true atOriginal.2) ok).symm).elim
  let b := key x s.before (⟨p,old⟩ : Completion s.before)
  let : Nonempty (UnusedWords b s.before) := ⟨⟨CheckpointFinalBlock.finalWords b,original_available (hub_free (p x) s.before room)⟩⟩
  simp only [selectedStats,selected,dite_eq_left (And.intro old (And.intro fresh room)),ite_eq_left good,none,
    Option.isNone_none,ite_true,Fintype.expect_const]

theorem ideal_mass (S n : ℕ) (budget : MixedBound A S) (room : S < Q^5) (fits : S+2*rowCost k.app seed ≤ Q^12) :
    (𝔼 p : World, if boundedReturn k A p then (1:ℝ) else 0) ≤
      capacityLoss (S+2*rowCost k.app seed) + ((1+1/2^171)/5^64)*((Q:ℝ)^16/(Q^16-(S+rowCost k.app seed) : ℕ)) +
      S*CheckpointBlockVisit.loss S n := by
  let N := S+2*rowCost k.app seed
  let T := S+rowCost k.app seed
  have dirty := CheckpointBlockCoverage.capacity_loss (tag k.app seed) (forward G) N
    (mixed_bound k.app seed _ N (guard_budget k.app seed A S budget)) fits
  have cast := Rat.cast_le (K := ℝ) |>.mpr dirty
  push_cast at cast
  have dirtyRate : (𝔼 p : World, if ¬Clean k.app seed G p then (1:ℝ) else 0) ≤ capacityLoss N := by
    rw [Fintype.expect_eq_sum_div_card,Finset.sum_boole,Fintype.card_perm]
    simpa only [Clean,not_not,capacityLoss,Nat.cast_pow,Nat.cast_add] using cast
  have space : T < Q^16 := (show T ≤ N by dsimp [T,N]; omega).trans_lt (fits.trans_lt (by decide +kernel))
  have predicted := CheckpointSavedPrediction.ideal_win k A S budget space
  have retry := (ideal_retry k A S n budget room).1
  have per (p : World) : (if boundedReturn k A p then (1:ℝ) else 0) ≤
      ((if ¬Clean k.app seed G p then 1 else 0) + CheckpointSavedPrediction.win k A p) + (selectedStats k A p n).1 := by
    have pos : 0 ≤ CheckpointSavedPrediction.win k A p := by unfold CheckpointSavedPrediction.win; split <;> norm_num
    have spent : 0 ≤ (selectedStats k A p n).1 := by
      unfold selectedStats
      split <;> dsimp only
      split <;> try dsimp only
      split
      all_goals first | exact Finset.expect_nonneg (fun _ _ => by split <;> norm_num) | norm_num
    by_cases elig : admits k A p
    · by_cases clean : Clean k.app seed G p
      · rw [exhausted k B limits caps tries history p elig clean n,ite_eq_right (not_not_intro clean)]
        split <;> linarith
      · rw [ite_eq_left clean]
        split <;> linarith
    · have out := outside k A p S budget room
      simp only [elig,not_false_eq_true,and_true] at out
      linarith
  have avg := Finset.expect_le_expect (s := univ) (fun p _ => per p)
  simp_rw [expect_add_distrib] at avg
  exact avg.trans (add_le_add (add_le_add dirtyRate predicted) retry)

noncomputable def bound (S : ℕ) : ℝ :=
  let N := S+2*rowCost k.app seed
  let atom : ℝ := (1+1/2^171)/5^64
  capacityLoss N + atom*((Q:ℝ)^16/(Q^16-(S+rowCost k.app seed) : ℕ)) +
    S*(atom*((Q:ℝ)^5/(Q^5-S : ℕ)))

private theorem remove_retry (mass base : ℝ) (S : ℕ) (each : ∀ n : ℕ, mass ≤ base + S*(1/((n:ℝ)+1))) : mass ≤ base := by
  apply le_of_not_gt
  intro gap
  obtain ⟨n,hn⟩ := exists_nat_gt ((S:ℝ)/(mass-base))
  have denom : 0 < mass-base := sub_pos.mpr gap
  have h := (div_lt_iff₀ denom).mp hn
  have less : (S:ℝ) / ((n:ℝ)+1) < mass-base := (div_lt_iff₀ (by positivity)).mpr (by nlinarith)
  have limit := each n
  rw [←div_eq_mul_one_div] at limit
  linarith

theorem ideal (S : ℕ) (budget : MixedBound A S) (room : S < Q^5) (fits : S+2*rowCost k.app seed ≤ Q^12) :
    (𝔼 p : World, if boundedReturn k A p then (1:ℝ) else 0) ≤ bound k S := by
  let mass := 𝔼 p : World, if boundedReturn k A p then (1:ℝ) else 0
  have each (n : ℕ) : mass ≤ bound k S + S*(1/((n:ℝ)+1)) := by
    apply (ideal_mass k B limits caps tries history S n budget room fits).trans_eq
    unfold bound CheckpointBlockVisit.loss
    ring
  exact remove_retry mass (bound k S) S each

open CheckpointSavedPrediction CheckpointFinalBlock in
noncomputable def test : CheckpointPairOracle.Calls Bool :=
  (CheckpointPairOracle.lower (selectRow k A)).bind fun
    | none => .pure false
    | some (r,x) => .query x fun b => .pure (decide (r.1.folds < 64 ∧ predicts k r (finalWords b)))

open CheckpointSavedPrediction CheckpointFinalBlock in
theorem test_value (p : World) : (test k B limits caps tries history).run p = decide (boundedReturn k A p) := by
  have front : CheckpointPairOracle.Forward (selectRow k A) := by
    apply CheckpointPairOracle.forward_bind (CheckpointPairOracle.of_lowered _) _
    rintro (_ | r)
    · exact .pure _
    · exact CheckpointPairOracle.forward_map (CheckpointPairOracle.input_forward k.app seed r) _
  have law := (CheckpointPairOracle.lower_law p (CheckpointPairOracle.of_lowered (simulateQ (lower k.app seed) A))).1
  change (raw k A).run p = _ at law
  rw [test,RoK.OracleComp.run_bind,(CheckpointPairOracle.lower_law p front).1,selectRow,RoK.OracleComp.run_bind,←law]
  cases ret : (raw k A).run p with
  | none => simp [boundedReturn,ret]; rfl
  | some r => simp only [RoK.OracleComp.run_map,input_value,RoK.OracleComp.run,boundedReturn,ret,Option.some.injEq,exists_eq_left']

open CheckpointSavedPrediction in
theorem test_cost (S : ℕ) (budget : MixedBound A S) : (test k B limits caps tries history).QueryBound (S+rowCost k.app seed+1) := by
  apply ((select_cost k A S budget).mapQuery (Sum.elim id id)).bind (RoK.OracleComp.Ensures.of_forall (fun _ => trivial) _)
  rintro (_ | ⟨r,x⟩) _
  · exact .pure _ _
  · exact .query (fun _ => .pure _ _)

open CheckpointHistoryReplay HistoryChainSoundness in
theorem deployed (S : ℕ) (budget : MixedBound B S)
    (inv : Invariant 64 (InitialHistoryRecord.record ⟨k,CheckpointClearHistory.original k (CheckpointClearFileProducer.producer k B) CheckpointDeployedWorld.world⟩))
    (depth : (CheckpointClearHistory.original k (CheckpointClearFileProducer.producer k B) CheckpointDeployedWorld.world).steps ≤ 64) :
    let T := S+∑ j ∈ Finset.range 64, tries j*caps j
    let game := test k B limits caps tries history
    let rate := fun p : World => if game.run p then (1:ℝ) else 0
    T < Q^5 → T+2*rowCost k.app seed ≤ Q^12 →
    game.QueryBound (T+rowCost k.app seed+1) ∧
    (if ((raw k A).run CheckpointDeployedWorld.world).isSome then (1:ℝ) else 0) ≤
      (rate CheckpointDeployedWorld.world - 𝔼 p, rate p) + bound k T := by
  intro T game rate room fits
  have calls : MixedBound A T := (mapBudget ..).2 (CheckpointSavedOpening.calls k limits caps tries _ history S
    (CheckpointClearFileProducer.budget k B S budget))
  refine ⟨test_cost k B limits caps tries history T calls,?_⟩
  have law (p : World) : rate p = if boundedReturn k A p then (1:ℝ) else 0 := by
    simp only [rate,game,test_value,decide_eq_true_eq]
  have avg := ideal k B limits caps tries history T calls room fits
  simp_rw [←law] at avg
  have atPinned : (if ((raw k A).run CheckpointDeployedWorld.world).isSome then (1:ℝ) else 0) = rate CheckpointDeployedWorld.world := by
    rw [law]
    cases h : (raw k A).run CheckpointDeployedWorld.world with
    | none => simp [boundedReturn,h]
    | some r =>
      obtain ⟨small,ok⟩ := CheckpointFailedPrediction.checked_return k B limits caps tries history inv depth r h
      simp only [ite_eq_left (show boundedReturn k A _ from ⟨r,h,small,ok⟩),Option.isSome_some,ite_true]
  rw [atPinned]
  linarith

open CheckpointHistoryReplay HistoryChainSoundness in
theorem reached_loss (S : ℕ) (budget : MixedBound B S)
    (inv : Invariant 64 (InitialHistoryRecord.record ⟨k,CheckpointClearHistory.original k (CheckpointClearFileProducer.producer k B) CheckpointDeployedWorld.world⟩))
    (depth : (CheckpointClearHistory.original k (CheckpointClearFileProducer.producer k B) CheckpointDeployedWorld.world).steps ≤ 64) :
    let T := S+∑ j ∈ Finset.range 64, tries j*caps j
    let game := test k B limits caps tries
    let rate := fun tape (p : World) => if (game tape).run p then (1:ℝ) else 0
    T < Q^5 → T+2*rowCost k.app seed ≤ Q^12 →
    (∀ tape, (game tape).QueryBound (T+rowCost k.app seed+1)) ∧
    (𝔼 tape, if originalFailure k B limits caps tries tape then (1:ℝ) else 0) ≤
      (𝔼 tape, rate tape CheckpointDeployedWorld.world) - (𝔼 tape, 𝔼 p, rate tape p) + bound k T := by
  intro T game rate room fits
  have step := fun tape => deployed k B limits caps tries tape S budget inv depth room fits
  refine ⟨fun tape => (step tape).1,?_⟩
  have per (tape) : (if originalFailure k B limits caps tries tape then (1:ℝ) else 0) ≤
      (rate tape CheckpointDeployedWorld.world - 𝔼 p, rate tape p) + bound k T := by
    apply le_trans _ (step tape).2
    split
    next bad =>
      obtain ⟨_,_,_,gate⟩ := bad
      rw [raw_value,(mixed k.app seed CheckpointDeployedWorld.world _).1,producer,evalWithAnswerFn_map]
      exact le_of_eq (ite_eq_left gate).symm
    next => split <;> norm_num
  have avg := Finset.expect_le_expect (s := univ) (fun t _ => per t)
  simpa only [expect_add_distrib,expect_sub_distrib,Fintype.expect_const] using avg

end ProtogaLattice.Exec.IVC.CheckpointParentReturnRate
