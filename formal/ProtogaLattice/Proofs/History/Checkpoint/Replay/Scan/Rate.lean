import ProtogaLattice.Proofs.History.Checkpoint.Replay.Repeated.Coverage

/-! # Original-run coverage of the bounded finite-bit replay scan -/

namespace ProtogaLattice.Exec.IVC.CheckpointScanRate
open Protocols.IVC LaneCost AdaptiveFoldGame HistoryAdaptiveFork.ChosenFile CheckpointRepeatedAddress
  CheckpointRepeatedFork CheckpointRepeatedScan CheckpointBlockVisit CheckpointBlockVisits CheckpointBlockFamily
  CheckpointBlockChosen CheckpointBlockSampling CheckpointUnusedSampler CheckpointFinalBlock CheckpointBlockWork CheckpointVerifierBudget
  CheckpointPermutation CheckpointBlockExposure CheckpointNestedBlock RoK.SelectedCheckpoint RoK.PermQuery
  OracleSpec OracleComp
open scoped Classical BigOperators
attribute [local irreducible] available
variable (k : KeyInput)
local notation "seed" => List.ofFn k.seed
local notation "Q" => Params.v1Modulus
local notation "Row" => Submission k.app seed
variable (A : OracleComp Mixed (Option (Submission k.app (List.ofFn k.seed))))
local notation "P" => forward (simulateQ (lower k.app seed) A)

def admits (p : World) : Prop :=
  ∃ (r : Row) (x : Block) (s : Site Block (Option Row)),
    (checkpoint k A).run (answer p) = some (r,x,.found s) ∧
    (locate x P []).run (answer p) = .found s ∧ RoK.Agrees p s.before ∧
    x ∉ s.before.map Prod.fst ∧ s.before.length < Q^5 ∧ (read k x s.next s.before p).isSome

set_option maxRecDepth 4000 in
theorem located_rate (p : World) (eligible : admits k A p) (S slack n cap : ℕ) (bound : MixedBound A S)
    (fuel : S + rowCost k.app seed + S + 1 + n*(S+rowCost k.app seed) ≤ cap) :
    (𝔼 bits, if ((CheckpointPairFuel.cutoff cap (CheckpointRepeatedScan.run k A slack n bits)).run p).isNone then (1:ℝ) else 0) ≤
      (selectedStats k A p n).1 + n*(1/2^slack) := by
  obtain ⟨r,x,s,selected,found,old,fresh,room,good⟩ := eligible
  let base : Completion s.before := ⟨p,old⟩
  let check := read k x s.next s.before
  let b := key x s.before base
  let sample := trial base fresh room check slack n
  let stat := fun opt : Option (World × Row) => if opt.isNone then (1:ℝ) else 0
  have exactTape (bits) : (if ((CheckpointPairFuel.cutoff cap (CheckpointRepeatedScan.run k A slack n bits)).run p).isNone then (1:ℝ) else 0) = stat (sample bits).1 := by
    have law := located_run k A p r x s selected found old fresh room S bound slack n bits
    have count : (sample bits).2 ≤ n := (trial_count base fresh room check slack n bits).trans_le (search_calls_le ..)
    have fits := law.2.trans ((Nat.add_le_add_left (Nat.mul_le_mul_right _ count) _).trans fuel)
    rw [CheckpointPairFuel.cutoff_value p cap _ fits,law.1]
    cases hit : (sample bits).1 <;> simp only [stat,←hit,Option.isNone_map]
  simp_rw [exactTape]
  let raw := fun ys => stat (attempt base fresh room check n ys)
  let : Nonempty (UnusedWords b s.before) := ⟨⟨finalWords b,original_available (hub_free (p x) s.before room)⟩⟩
  have gap := sample_retries (CheckpointUnusedSampler.draw b s.before room (padding b s.before slack)) (1/2^(padding b s.before slack))
    (CheckpointUnusedSampler.draw_bias b s.before room (padding b s.before slack)) n raw
    (fun ys => by dsimp only [raw,stat]; split <;> norm_num) (fun ys => by dsimp only [raw,stat]; split <;> norm_num)
  rw [Fintype.expect_equiv (coinsEquiv b s.before room slack n) (fun bits => stat (sample bits).1) (fun bits => raw (mapTape (CheckpointUnusedSampler.draw b s.before room (padding b s.before slack)) n bits)) (fun _ => rfl)]
  have ref : (selectedStats k A p n).1 = 𝔼 ys, raw ys := by simp only [selectedStats,selected,dite_eq_left (show _ ∧ _ ∧ _ from ⟨old,fresh,room⟩),good,ite_true]; rfl
  rw [ref]
  have bias := mul_le_mul_of_nonneg_left (padBias b s.before slack) (Nat.cast_nonneg (α := ℝ) n)
  linarith [(abs_le.mp gap).2]

noncomputable def miss (p : World) (slack n cap : ℕ) : ℝ :=
  𝔼 bits, if ((CheckpointPairFuel.cutoff cap (CheckpointRepeatedScan.run k A slack n bits)).run p).isNone then (1:ℝ) else 0

theorem original_rate (event : World → Prop) (S slack n cap : ℕ) (budget : MixedBound A S) (room : S < Q^5)
    (fuel : S + rowCost k.app seed + S + 1 + n*(S+rowCost k.app seed) ≤ cap) :
    (𝔼 p, if event p then miss k A p slack n cap else 0) ≤
      (𝔼 p, if event p ∧ ¬admits k A p then (1:ℝ) else 0) +
        (S * CheckpointBlockVisit.loss S n + n*(1/2^slack)) := by
  have per (p : World) :
      (if event p then miss k A p slack n cap else 0) ≤ (if event p ∧ ¬admits k A p then (1:ℝ) else 0) +
        ((selectedStats k A p n).1 + n*(1/2^slack)) := by
    have nonneg : 0 ≤ (selectedStats k A p n).1 := by
      unfold selectedStats
      split
      · split
        · dsimp only
          split
          · exact Finset.expect_nonneg (fun _ _ => by split <;> norm_num)
          · rfl
        · rfl
      · rfl
    have pos : (0:ℝ) ≤ n*(1/2^slack) := by positivity
    by_cases seen : event p
    · by_cases ok : admits k A p
      · simpa only [miss,seen,ok,not_true_eq_false,and_false,ite_true,ite_false,zero_add] using
          located_rate k A p ok S slack n cap budget fuel
      · rw [ite_eq_left seen,ite_eq_left ⟨seen,ok⟩]
        have one : miss k A p slack n cap ≤ 1 := by
          unfold miss
          apply (Finset.expect_le_expect (g := fun _ => (1:ℝ)) _).trans
          · rw [Fintype.expect_const]
          · intro b _
            split <;> norm_num
        linarith
    · simp only [seen,false_and,ite_false,zero_add]
      linarith
  calc
    _ ≤ (𝔼 p, ((if event p ∧ ¬admits k A p then (1:ℝ) else 0) + ((selectedStats k A p n).1 + n*(1/2^slack)))) :=
      Finset.expect_le_expect (fun p _ => per p)
    _ ≤ _ := by
      rw [Finset.expect_add_distrib,Finset.expect_add_distrib,Fintype.expect_const]
      exact add_le_add (le_refl _) (add_le_add (ideal_retry k A S n budget room).1 (le_refl _))

open CheckpointSavedPair CheckpointSavedPrediction CheckpointBlockMatch CheckpointEmbeddedSite

def boundedReturn (p : World) : Prop :=
  ∃ r, (raw k A).run p = some r ∧ r.1.folds < 64 ∧ predicts k r (finalWords (p (finalInput k.app seed r.1 p)))

theorem outside (p : World) (S : ℕ) (budget : MixedBound A S) (room : S < Q^5) :
    (if boundedReturn k A p ∧ ¬admits k A p then (1:ℝ) else 0) ≤
      (if ¬Clean k.app seed (guarded k A) p then 1 else 0) + CheckpointSavedPrediction.win k A p := by
  have pos : 0 ≤ CheckpointSavedPrediction.win k A p := by unfold CheckpointSavedPrediction.win; split <;> norm_num
  split
  next bad =>
    obtain ⟨⟨r,got,small,good⟩,no⟩ := bad
    by_cases clean : Clean k.app seed (guarded k A) p
    · rw [ite_eq_right (not_not_intro clean),zero_add]
      by_cases seen : producerRead k A p
      · obtain ⟨u,s,out,found,report,old,fresh,_,_⟩ := recovered k A p seen
        cases Option.some.inj (got.symm.trans out)
        have size := CheckpointBlockChosen.found_length _ _ [] p s S (mixed_bound k.app seed A S budget) found
        have yes := original k A p r s got found clean small good
        exact (no ⟨r,_,s,report,found,old,fresh,(show s.before.length ≤ S by simpa only [List.length_nil,zero_add] using size).trans_lt room,
          by rw [yes]; rfl⟩).elim
      · have unread : finalInput k.app seed r.1 p ∉ (prefixLog k.app seed r.1 p (raw k A)).map Prod.fst := by
          intro address
          exact escapes k A p ⟨r,got,fun mem => seen ⟨r,got,mem⟩,address⟩ clean
        rw [returned_value k A p r got,ite_eq_left ⟨unread,good⟩]
    · rw [ite_eq_left clean]
      linarith
  next => split <;> linarith

theorem bounded_return_miss (S slack n cap : ℕ) (budget : MixedBound A S) (room : S < Q^5)
    (fuel : S + rowCost k.app seed + S + 1 + n*(S+rowCost k.app seed) ≤ cap) :
    let N := S + rowCost k.app seed
    let G := S + 2*rowCost k.app seed
    G ≤ Q^12 → (𝔼 p, if boundedReturn k A p then miss k A p slack n cap else 0) ≤
      capacityLoss G + ((1+1/2^171)/5^64)*((Q:ℝ)^16/(Q^16-N : ℕ)) +
        (S * CheckpointBlockVisit.loss S n + n*(1/2^slack)) := by
  intro N G fits
  apply (original_rate k A (boundedReturn k A) S slack n cap budget room fuel).trans
  apply add_le_add _ (le_refl _)
  have limit := CheckpointBlockCoverage.capacity_loss (tag k.app seed) (forward (guarded k A)) G
    (mixed_bound k.app seed _ G (guard_budget k.app seed A S budget)) fits
  have cast := Rat.cast_le (K := ℝ) |>.mpr limit
  push_cast at cast
  have dirty : (𝔼 p : World, if ¬Clean k.app seed (guarded k A) p then (1:ℝ) else 0) ≤ capacityLoss G := by
    rw [Fintype.expect_eq_sum_div_card,Finset.sum_boole,Fintype.card_perm]
    simpa only [Clean,not_not,capacityLoss,Nat.cast_pow,Nat.cast_add] using cast
  have space : N < Q^16 := by
    have low : N ≤ G := by dsimp only [N,G]; omega
    exact (low.trans fits).trans_lt (by decide +kernel)
  have mean := Finset.expect_le_expect (s := Finset.univ) (fun p _ => outside k A p S budget room)
  rw [Finset.expect_add_distrib] at mean
  exact mean.trans (add_le_add dirty (ideal_win k A S budget space))

noncomputable def game (slack n cap : ℕ) (bits : Retry.Tape (Coin slack) n) : CheckpointPairOracle.Calls Bool :=
  (CheckpointPairOracle.lower (selectRow k A)).bind fun
    | none => .pure false
    | some (r,x) => .query x fun b =>
      if r.1.folds < 64 ∧ predicts k r (finalWords b) then
        Option.isNone <$> CheckpointPairFuel.cutoff cap (CheckpointRepeatedScan.run k A slack n bits)
      else .pure false

theorem game_cost (S slack n cap : ℕ) (bits : Retry.Tape (Coin slack) n) (budget : MixedBound A S) :
    (game k A slack n cap bits).QueryBound (S + rowCost k.app seed + (cap+1)) := by
  apply ((select_cost k A S budget).mapQuery (Sum.elim id id)).bind (RoK.OracleComp.Ensures.of_forall (fun _ => trivial) _)
  rintro (_ | ⟨r,x⟩) _
  · exact .pure _ _
  · apply RoK.OracleComp.QueryBound.query
    intro b
    split
    · exact (CheckpointPairFuel.cutoff_bound cap _).map
    · exact .pure _ _

theorem game_value (p : World) (slack n cap : ℕ) (bits : Retry.Tape (Coin slack) n) :
    (game k A slack n cap bits).run p =
      (decide (boundedReturn k A p) && ((CheckpointPairFuel.cutoff cap (CheckpointRepeatedScan.run k A slack n bits)).run p).isNone) := by
  have front : CheckpointPairOracle.Forward (selectRow k A) := by
    apply CheckpointPairOracle.forward_bind (CheckpointPairOracle.of_lowered _) _
    rintro (_ | r)
    · exact .pure _
    · exact CheckpointPairOracle.forward_map (CheckpointPairOracle.input_forward k.app seed r) _
  have rawLaw := (CheckpointPairOracle.lower_law p (CheckpointPairOracle.of_lowered (simulateQ (lower k.app seed) A))).1
  change (raw k A).run p = _ at rawLaw
  rw [game,RoK.OracleComp.run_bind,(CheckpointPairOracle.lower_law p front).1,selectRow,RoK.OracleComp.run_bind,←rawLaw]
  cases ret : (raw k A).run p with
  | none => simp [boundedReturn,ret]; rfl
  | some r =>
    simp only [RoK.OracleComp.run_map,input_value,RoK.OracleComp.run,boundedReturn,ret,Option.some.injEq,
      exists_eq_left']
    split <;> rename_i h
    · simp [h.1,h.2,RoK.OracleComp.run_map]
    · simp only [h,decide_false,Bool.false_and,RoK.OracleComp.run]

noncomputable def gameRate (p : World) (slack n cap : ℕ) : ℝ :=
  𝔼 bits, if (game k A slack n cap bits).run p then (1:ℝ) else 0

theorem game_rate (p : World) (slack n cap : ℕ) :
    gameRate k A p slack n cap = if boundedReturn k A p then miss k A p slack n cap else 0 := by
  unfold gameRate miss
  by_cases ok : boundedReturn k A p <;> simp only [game_value,ok,decide_true,decide_false,Bool.true_and,
    Bool.false_and,ite_true,Bool.false_eq_true,ite_false,Finset.expect_const_zero]

noncomputable def idealLoss (S slack n : ℕ) : ℝ :=
  capacityLoss (S + 2*rowCost k.app seed) +
    ((1+1/2^171)/5^64)*((Q:ℝ)^16/(Q^16-(S+rowCost k.app seed) : ℕ)) +
    (S * CheckpointBlockVisit.loss S n + n*(1/2^slack))

theorem ideal_game (S slack n cap : ℕ) (budget : MixedBound A S) (room : S < Q^5)
    (fits : S + 2*rowCost k.app seed ≤ Q^12)
    (fuel : S + rowCost k.app seed + S + 1 + n*(S+rowCost k.app seed) ≤ cap) :
    (𝔼 p, gameRate k A p slack n cap) ≤ idealLoss k S slack n := by
  simp_rw [game_rate]
  exact bounded_return_miss k A S slack n cap budget room fuel fits

open CheckpointFailedPrediction CheckpointHistoryReplay HistoryChainSoundness
variable (B : OracleComp Mixed CheckpointClearFileProducer.Arguments)
variable (limits : ℕ → Limits) (caps tries : ℕ → ℕ) (tape : CheckpointCheckedSeeded.Coins limits tries)
local notation "F" => CheckpointFailedPrediction.producer k B limits caps tries tape
local notation "pinned" => CheckpointDeployedWorld.world

theorem reached_miss (inv : Invariant 64 (InitialHistoryRecord.record
      ⟨k,CheckpointClearHistory.original k (CheckpointClearFileProducer.producer k B) pinned⟩))
    (depth : (CheckpointClearHistory.original k (CheckpointClearFileProducer.producer k B) pinned).steps ≤ 64)
    (S slack n cap : ℕ) (budget : MixedBound B S) :
    let T := S + ∑ j ∈ Finset.range 64, tries j * caps j
    let ideal := 𝔼 p, gameRate k F p slack n cap
    T < Q^5 → T + 2*rowCost k.app seed ≤ Q^12 →
    T + rowCost k.app seed + T + 1 + n*(T+rowCost k.app seed) ≤ cap →
    (∀ bits, (game k F slack n cap bits).QueryBound (T + rowCost k.app seed + (cap+1))) ∧
    (if ((raw k F).run pinned).isSome then miss k F pinned slack n cap else 0) ≤
      (gameRate k F pinned slack n cap - ideal) + idealLoss k T slack n := by
  intro T ideal room fits fuel
  have limit : MixedBound F T := (mapBudget ..).2 (CheckpointSavedOpening.calls k limits caps tries _ tape S
    (CheckpointClearFileProducer.budget k B S budget))
  refine ⟨fun bits => game_cost k F T slack n cap bits limit,?_⟩
  have rate := ideal_game k F T slack n cap limit room fits fuel
  have actual : (if ((raw k F).run pinned).isSome then miss k F pinned slack n cap else 0) =
      gameRate k F pinned slack n cap := by
    rw [game_rate]
    cases got : (raw k F).run pinned with
    | none => simp [boundedReturn,got]
    | some r =>
      obtain ⟨small,good⟩ := checked_return k B limits caps tries tape inv depth r got
      rw [ite_eq_left (show boundedReturn k F pinned from ⟨r,got,small,good⟩)]
      rfl
  rw [actual]
  dsimp only [ideal]
  linarith

end ProtogaLattice.Exec.IVC.CheckpointScanRate
