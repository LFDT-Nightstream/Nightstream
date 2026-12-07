import ProtogaLattice.Proofs.History.Checkpoint.Replay.Verified.Rows

/-! # Binding reports at the alternate selected by a finite saved-child retry -/

namespace ProtogaLattice.Exec.IVC.CheckpointVerifiedAlternate
open Math Protocols Protocols.IVC RoK LaneCost AdaptiveFoldGame HistoryAdaptiveFork.ChosenFile
  HistoryFoldCollision CheckpointBlockLeaf CheckpointBlockExposure CheckpointPermutation CheckpointParentGate
  CheckpointSavedPair CheckpointVerifierBudget CheckpointBlockWork CheckpointBlockChosen CheckpointZeroReplay
  CheckpointEmbeddedSite SelectedCheckpoint PermQuery Finset Fintype CheckpointBlockVisits CheckpointBlockVisit
  CheckpointPhysicalReport CheckpointZeroDistribution
open CheckpointBlockMatch (Clean)
set_option maxRecDepth 4096
open scoped BigOperators Classical
attribute [local instance] Circuit.fact_nonSquare_v1
variable (k : KeyInput)
local notation "seed" => List.ofFn k.seed
local notation "Row" => Submission k.app seed
local notation "Q" => Params.v1Modulus
variable (A : OracleComp Mixed (Option (Submission k.app (List.ofFn k.seed))))
local notation "V" => verified k.app seed A
local notation "P" => checked k V
local notation "G" => guarded k V

noncomputable def miss (q : World) (nr pr : ℕ) (bits : Retry.Tape (CheckpointFullTrial.Coin pr) nr) : ℝ :=
  if Clean k.app seed G q then CheckpointVerifiedRows.failed k A q nr pr bits else 1

private theorem miss_interval (q : World) (n pad : ℕ) (bits : Retry.Tape (CheckpointFullTrial.Coin pad) n) :
    0 ≤ miss k A q n pad bits ∧ miss k A q n pad bits ≤ 1 := by
  unfold miss CheckpointVerifiedRows.failed
  split <;> first | split <;> norm_num | norm_num

theorem returned_miss (S n pad firstTries firstPad : ℕ) (budget : MixedBound A S) :
    let R := rowCost k.app seed
    let Nv := (S+33*R)+2*R
    let N := ((S+33*R)+33*R)+2*R
    let tries := 1/((n:ℝ)+1) + n*(1/2^pad)
    let rows := Nv*(tries + CheckpointVerifiedRows.finalLoss Nv) + 2*(Nv*(tries + CheckpointPairRing.affineLoss Nv))
    N < Q^5 →
    (𝔼 p, returnedMass k P (fun q => 𝔼 bits, miss k A q n pad bits) firstPad firstTries p) ≤
      capacityLoss N + N*((capacityLoss Nv + rows) + 2*(1/2^firstPad)) := by
  intro R Nv N tries rows room
  have nv : Nv < Q^5 := lt_of_le_of_lt (by dsimp [Nv,N]; omega) room
  have vb := verified_budget k.app seed A S budget
  have metered := mixed_bound k.app seed _ Nv (guard_budget k.app seed V _ vb)
  have cap := CheckpointBlockCoverage.capacity_loss (tag k.app seed) (forward G) Nv metered
    (nv.le.trans (Nat.pow_le_pow_right (by decide : 0 < Q) (by decide : 5 ≤ 12)))
  have cast := (Rat.cast_le (K := ℝ)).mpr cap
  push_cast at cast
  have dirty : (𝔼 p : World, if ¬Clean k.app seed G p then (1:ℝ) else 0) ≤ capacityLoss Nv := by
    rw [Fintype.expect_eq_sum_div_card,Finset.sum_boole,Fintype.card_perm]
    simpa only [Clean,not_not,capacityLoss,Nat.cast_pow,Nat.cast_add] using cast
  have point q b : miss k A q n pad b ≤ (if ¬Clean k.app seed G q then (1:ℝ) else 0) +
      CheckpointVerifiedRows.failed k A q n pad b := by
    unfold miss CheckpointVerifiedRows.failed
    by_cases h : Clean k.app seed G q <;> simp only [h,not_true_eq_false,not_false_eq_true,ite_true,ite_false,zero_add,le_refl]
    split <;> norm_num
  have avg := expect_le_expect (s := univ) (fun q _ => expect_le_expect (s := univ) (fun b _ => point q b))
  simp_rw [expect_add_distrib,Fintype.expect_const] at avg
  have rate := avg.trans (add_le_add dirty (CheckpointVerifiedRows.row_bound k A S n pad budget nv))
  let stat := fun q => 𝔼 b, miss k A q n pad b
  have low q : 0 ≤ stat q := expect_nonneg fun b _ => (miss_interval k A q n pad b).1
  have high q : stat q ≤ 1 := Finset.expect_le Finset.univ_nonempty fun b _ => (miss_interval k A q n pad b).2
  exact (returned_transfer k P stat low high firstPad firstTries _ (calls k V _ vb) room).trans
    (add_le_add_right (mul_le_mul_of_nonneg_left (add_le_add_left rate _) (by positivity)) _)
open CheckpointZeroRound (reportBytes)

noncomputable def remaining (p : World) (r : Row) (out : Option World)
    (nr pr ns ps nv pv : ℕ) (rb : Retry.Tape (CheckpointFullTrial.Coin pr) nr)
    (sb : Retry.Tape (CheckpointFullTrial.Coin ps) ns) (vb : Retry.Tape (CheckpointFullTrial.Coin pv) nv) : ℝ :=
  match out with
  | none => 1
  | some q => if ∃ t, returnsAt k P (CheckpointInitialBlock.rawInput k.app seed r.1 p) q t ∧
      ((∃ bs ∈ reportBytes k r t, checkBytes k.app seed bs = true) ∨
       (∃ bs, CheckpointZeroRound.firstReport k P q nr pr rb = some bs ∧ checkBytes k.app seed bs = true) ∨
       (∃ bs, CheckpointGatedRetry.selected k V q ns ps sb = some bs ∧ checkBytes k.app seed bs = true) ∨
       ∃ bs, CheckpointVerifiedRows.retry k A q nv pv vb = some bs ∧ checkBytes k.app seed bs = true) then 0 else 1

theorem after_return (p q : World) (r : Row) (nr pr ns ps nv pv : ℕ) (rb sb vb) :
    remaining k A p r (some q) nr pr ns ps nv pv rb sb vb ≤
      CheckpointGatedRetry.remaining k V p r (some q) nr pr ns ps rb sb + miss k A q nv pv vb := by
  unfold remaining CheckpointGatedRetry.remaining miss
  dsimp only
  split
  · unfold CheckpointVerifiedRows.failed
    split <;> split <;> (first | split <;> norm_num | norm_num)
  next no =>
    split
    next got =>
      obtain ⟨t,atX,ev | wrong | round | stack⟩ := got
      · exact (no ⟨t,atX,.inl ev⟩).elim
      · by_cases clean : Clean k.app seed G q
        swap
        · simp [clean]
        obtain ⟨_,bad⟩ := wrong
        obtain ⟨ret,depth,_,zero,opening⟩ := atX.1
        have original := ((CheckpointParentGate.returned k V q t).1 ret).1
        have good : usable k V q t := ⟨original,depth,clean,zero,opening⟩
        have child : CheckpointVerifiedRows.child k A q = some t := Option.filter_eq_some_iff.mpr ⟨original,decide_eq_true good⟩
        have disc : CheckpointVerifiedRows.discrepancy k A q = some t := Option.filter_eq_some_iff.mpr ⟨child,decide_eq_true bad⟩
        cases h : CheckpointVerifiedRows.retry k A q nv pv vb with
        | none => simp [clean,CheckpointVerifiedRows.failed,disc,h]
        | some bs => exact (no ⟨t,atX,.inr (.inr (.inr ⟨bs,h,CheckpointVerifiedRows.retry_checked k A q nv pv vb bs h⟩))⟩).elim
      · exact (no ⟨t,atX,.inr (.inl round)⟩).elim
      · exact (no ⟨t,atX,.inr (.inr (.inl stack))⟩).elim
    next =>
      unfold CheckpointVerifiedRows.failed
      split <;> (first | split <;> norm_num | norm_num)

noncomputable def extractionLoss (p : World) (n pad nr pr ns ps nv pv : ℕ) : ℝ :=
  match (raw k V).run p with
  | none => 0
  | some r => if openingEligible k r then
      if usable k P p r then
        𝔼 b, 𝔼 rb, 𝔼 sb, 𝔼 vb, remaining k A p r (CheckpointZeroRetry.retry k P p r pad n b) nr pr ns ps nv pv rb sb vb
      else 1
    else 0

theorem extraction_le (p : World) (n pad nr pr ns ps nv pv : ℕ) :
    extractionLoss k A p n pad nr pr ns ps nv pv ≤ CheckpointGatedRetry.extractionLoss k V p n pad nr pr ns ps +
      returnedMass k P (fun q => 𝔼 vb, miss k A q nv pv vb) pad n p := by
  let stat := fun q => 𝔼 vb, miss k A q nv pv vb
  have positive := returnedMass_nonneg k P stat
    (fun q => expect_nonneg fun b _ => (miss_interval k A q nv pv b).1) pad n p
  unfold extractionLoss CheckpointGatedRetry.extractionLoss
  cases got : (raw k V).run p with
  | none => exact le_add_of_nonneg_right positive
  | some r =>
    by_cases active : openingEligible k r
    swap
    · simpa only [ite_eq_right active] using (le_add_of_nonneg_right positive (a := (0:ℝ)))
    by_cases use : usable k P p r
    swap
    · simpa only [ite_eq_left active,ite_eq_right use] using (le_add_of_nonneg_right positive (a := (1:ℝ)))
    simp only [ite_eq_left active,ite_eq_left use,returnedMass,use.1]
    rw [←expect_add_distrib]
    apply expect_le_expect
    intro b _
    cases hit : CheckpointZeroRetry.retry k P p r pad n b with
    | none => simp [remaining,CheckpointGatedRetry.remaining]
    | some q =>
      simp only [Option.map_some,Option.getD_some]
      rw [←Fintype.expect_const (ι := Retry.Tape (CheckpointFullTrial.Coin pr) nr) (𝔼 vb, miss k A q nv pv vb),
        ←expect_add_distrib]
      apply expect_le_expect
      intro rb _
      rw [←Fintype.expect_const (ι := Retry.Tape (CheckpointFullTrial.Coin ps) ns) (𝔼 vb, miss k A q nv pv vb),
        ←expect_add_distrib]
      apply expect_le_expect
      intro sb _
      rw [←Fintype.expect_const (ι := Retry.Tape (CheckpointFullTrial.Coin pv) nv) (CheckpointGatedRetry.remaining k V p r (some q) nr pr ns ps rb sb),
        ←expect_add_distrib]
      exact expect_le_expect fun vb _ => after_return k A p q r nr pr ns ps nv pv rb sb vb

theorem saved_bound (B : OracleComp Mixed CheckpointClearFileProducer.Arguments)
    (limits : ℕ → CheckpointHistoryReplay.Limits) (caps tries : ℕ → ℕ)
    (history : CheckpointCheckedSeeded.Coins limits tries) (pad n roundPad roundTries stackPad stackTries rowPad rowTries S : ℕ) (budget : MixedBound B S) :
    let source := CheckpointSavedRoot.producer k B limits caps tries history
    let R := rowCost k.app seed
    let Nv := (S + ∑ j ∈ Finset.range 64, tries j * caps j + 33*R) + 2*R
    let N := ((S + ∑ j ∈ Finset.range 64, tries j * caps j + 33*R) + 33*R) + 2*R
    let initial := (capacityLoss N + N*(CheckpointAdaptiveReturn.retryBound pad n + CheckpointInitialAverage.capLoss N)) +
      (capacityLoss N + N*((27/(Params.v1Modulus:ℝ)^2 + 1/2^pad) + 1/2^pad))
    let rounds := 25*(N*(1/((roundTries:ℝ)+1) + roundTries*(1/2^roundPad) + CheckpointRoundUniform.rootLoss N))
    let stacking := N*(1/((stackTries:ℝ)+1) + stackTries*(1/2^stackPad) + CheckpointLambdaUniform.rootLoss N)
    let retries := 1/((rowTries:ℝ)+1) + rowTries*(1/2^rowPad)
    let rows := Nv*(retries + CheckpointVerifiedRows.finalLoss Nv) + 2*(Nv*(retries + CheckpointPairRing.affineLoss Nv))
    N < Params.v1Modulus^5 → (𝔼 p, extractionLoss k source p n pad roundTries roundPad stackTries stackPad rowTries rowPad) ≤
      capacityLoss N + (initial + (capacityLoss N + N*(rounds + 2*(1/2^pad)))) +
        (capacityLoss N + N*(stacking + 2*(1/2^pad))) +
        (capacityLoss N + N*((capacityLoss Nv + rows) + 2*(1/2^pad))) := by
  intro source R Nv N initial rounds stacking retries rows room
  have joined := expect_le_expect (s := univ) (fun p _ =>
    extraction_le k source p n pad roundTries roundPad stackTries stackPad rowTries rowPad)
  rw [expect_add_distrib] at joined
  exact joined.trans (add_le_add
    (CheckpointGatedRetry.verified_extraction k B limits caps tries history pad n roundPad roundTries stackPad stackTries S budget room)
    (returned_miss k source _ rowTries rowPad n pad (CheckpointSavedRoot.calls k B limits caps tries history S budget) room))

end ProtogaLattice.Exec.IVC.CheckpointVerifiedAlternate
