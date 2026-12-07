import ProtogaLattice.Proofs.History.Checkpoint.Replay.Zero.Distribution

/-! # Rechecking the parent fold equations when replaying a saved submission -/

namespace ProtogaLattice.Exec.IVC.CheckpointParentGate
open Protocols.IVC LaneCost AdaptiveFoldGame HistoryAdaptiveFork.ChosenFile HistoryAddressResume
  HistoryFoldCollision HistoryByteSubmission HistoryCheckpointBytes CheckpointSavedPair CheckpointPermutation CheckpointBlockExposure
  CheckpointVerifierBudget CheckpointBlockWork CheckpointScanResidual OracleSpec OracleComp
open scoped Classical BigOperators
attribute [local instance] Circuit.fact_nonSquare_v1
variable (k : KeyInput)
local notation "seed" => List.ofFn k.seed
local notation "Row" => Submission k.app seed
variable (A : OracleComp Mixed (Option (Submission k.app (List.ofFn k.seed))))

noncomputable def holds (r : Row) (c : StackChallenges Params.v1Modulus 2 64 6 25 3) :=
  let X := k.app.lane seed
  let f := r.1
  laneHolds X.idx X.bits 2 X.dk.cs f.fresh.2 f.running c.α c.βlo c.γ c.ρ c.lam f.proof.msgs
    f.proof.v1 f.proof.v0 f.proof.Y1 f.proof.Y0

noncomputable def test (r : Row) := holds k r <$>
  HistoryChallengeSchedule.run (k.app.lane seed).xof (fileStatement k.app seed r.1) r.1.proof

theorem test_value (p : Equiv.Perm Block) (r : Row) :
    evalWithAnswerFn (answer (Duplex.oracle ⟨p⟩ (tag k.app seed))) (test k r) = true ↔ ParentChecks k r.1 p := by
  let H := Duplex.oracle ⟨p⟩ (tag k.app seed)
  let X := LaneReplyFork.withOracle (k.app.lane seed).xof H
  have run := HistoryChallengeSchedule.run_eq X (fileStatement k.app seed r.1) r.1.proof
  rw [LaneReplyFork.withOracle_reads] at run
  rw [test,evalWithAnswerFn_map]
  change holds k r (evalWithAnswerFn (answer H) (HistoryChallengeSchedule.run X _ _)) = true ↔ _
  rw [run]
  simp only [holds,laneHolds,Bool.and_eq_true,decide_eq_true_eq]
  change (_ ∧ _) ∧ _ ↔ _ ∧ _ ∧ _
  exact and_assoc

noncomputable def checked := (do
  let some r ← A | return none
  if ← simulateQ byteCalls (test k r) then return some r else return none : OracleComp Mixed (Option Row))

theorem returned (p : Equiv.Perm Block) (r : Row) :
    (raw k (checked k A)).run p = some r ↔ (raw k A).run p = some r ∧ ParentChecks k r.1 p := by
  rw [raw_value,raw_value,(mixed k.app seed p _).1,(mixed k.app seed p A).1]
  let H := Duplex.oracle ⟨p⟩ (tag k.app seed)
  let M := mixedAnswers H p
  have eq : (⟨fun q => evalWithAnswerFn M (byteCalls q)⟩ : QueryImpl HistoryAddressResume.Spec Id) = answer H := by ext q; rfl
  change evalWithAnswerFn M (checked k A) = _ ↔ _
  rw [checked,evalWithAnswerFn_bind]
  cases out : evalWithAnswerFn M A with
  | none => simp
  | some row =>
    change (evalWithAnswerFn M (simulateQ byteCalls (test k row) >>= _) = some r) ↔ _
    rw [evalWithAnswerFn_bind,evalWithAnswerFn_simulateQ,eq]
    cases ok : evalWithAnswerFn (answer H) (test k row)
    · simp only [Bool.false_eq_true,ite_false,evalWithAnswerFn_pure,reduceCtorEq,false_iff,not_and]
      intro e yes
      have er := Option.some.inj e
      subst r
      exact Bool.false_ne_true (ok.symm.trans ((test_value k p row).2 yes))
    · simp only [ite_true,evalWithAnswerFn_pure,Option.some.injEq]
      exact ⟨fun e => e ▸ ⟨rfl,(test_value k p row).1 ok⟩,And.left⟩

theorem calls (S : ℕ) (bound : MixedBound A S) :
    MixedBound (checked k A) (S + 33*rowCost k.app seed) := by
  apply appendBudget bound
  intro out
  cases out with
  | none => exact isQueryBound_pure ..
  | some r =>
    have all := verified_file_budget k.app seed r
    unfold HistoryJointOracle.check at all
    rw [simulateQ_map,mapBudget] at all
    have check : MixedBound (simulateQ byteCalls (test k r)) (33*rowCost k.app seed) := by
      rw [test,simulateQ_map,mapBudget]; exact all
    exact appendBudget check (n := 0) (fun b => by cases b <;> exact isQueryBound_pure ..)

open CheckpointBlockChosen CheckpointZeroReplay CheckpointZeroDistribution CheckpointBlockLeaf CheckpointEndRead
  CheckpointPhysicalReport CheckpointRoundCausal
local notation "P" => checked k A

def readingMismatch (t : Row) (q : Equiv.Perm Block) : Prop :=
  let H := leafOracle k.app seed q
  let uv := zeroCandidate k t
  (∃ i : Fin 5, t.1.proof.v1 i.castSucc ≠ CheckpointEndRead.readings k.app seed H t.1 1 uv.2 i.castSucc) ∨
    t.1.proof.v0 (Fin.last 5) ≠ CheckpointEndRead.readings k.app seed H t.1 (RqC.toRq t.1.running.u) uv.1 (Fin.last 5)

theorem terminal_iff (t : Row) (q : Equiv.Perm Block) (ret : usable k P q t) :
    terminalDiscrepancy k t q ↔ readingMismatch k t q := by
  have eq := ((returned k A q t).1 ret.1).2.1
  exact ⟨fun h => h.resolve_left (not_not_intro eq),Or.inr⟩

noncomputable def unresolved (p : Equiv.Perm Block) (r : Row) (out : Option (Equiv.Perm Block))
    (roundTries roundPad : ℕ) (bits : Retry.Tape (CheckpointFullTrial.Coin roundPad) roundTries) : ℝ :=
  match out with
  | none => 1
  | some q => if ∃ t, returnsAt k P (CheckpointInitialBlock.rawInput k.app seed r.1 p) q t ∧
      (evidence k r t ∨ readingMismatch k t q ∨ ∃ bs,
        CheckpointZeroRound.firstReport k P q roundTries roundPad bits = some bs ∧ checkBytes k.app seed bs = true) then 0 else 1

private theorem unresolved_eq (p : Equiv.Perm Block) (r : Row) (out : Option (Equiv.Perm Block))
    (roundTries roundPad : ℕ) (bits : Retry.Tape (CheckpointFullTrial.Coin roundPad) roundTries) :
    unresolved k A p r out roundTries roundPad bits = remaining k P p r out roundTries roundPad bits := by
  cases out with
  | none => rfl
  | some q =>
    unfold unresolved remaining
    dsimp only
    congr 1
    apply propext
    apply exists_congr
    intro t
    exact and_congr_right fun atX => or_congr_right (or_congr_left (terminal_iff k A t q atX.1).symm)

noncomputable def readingLoss (p : Equiv.Perm Block) (pad n roundPad roundTries : ℕ) : ℝ :=
  match (raw k P).run p with
  | none => 0
  | some r => if usable k P p r then
      𝔼 b, 𝔼 bits, unresolved k A p r (CheckpointZeroRetry.retry k P p r pad n b) roundTries roundPad bits
    else 0

theorem readings_bound (pad n roundPad roundTries S : ℕ) (budget : MixedBound A S) :
    let R := rowCost k.app seed
    let N := (S + 33*R) + 2*R
    let initial := (capacityLoss N + N*(CheckpointAdaptiveReturn.retryBound pad n + CheckpointInitialAverage.capLoss N)) +
      (capacityLoss N + N*((27/(Params.v1Modulus:ℝ)^2 + 1/2^pad) + 1/2^pad))
    let rounds := 25*(N*(1/((roundTries:ℝ)+1) + roundTries*(1/2^roundPad) + CheckpointRoundUniform.rootLoss N))
    N < Params.v1Modulus^5 → (𝔼 p, readingLoss k A p pad n roundPad roundTries) ≤
      initial + (capacityLoss N + N*(rounds + 2*(1/2^pad))) := by
  intro R N initial rounds room
  simp_rw [readingLoss,unresolved_eq]
  exact original_two_stage k (checked k A) pad n roundPad roundTries _ (calls k A S budget) room

theorem saved_readings (B : OracleComp Mixed CheckpointClearFileProducer.Arguments)
    (limits : ℕ → CheckpointHistoryReplay.Limits) (caps tries : ℕ → ℕ)
    (history : CheckpointCheckedSeeded.Coins limits tries) (pad n roundPad roundTries S : ℕ) (budget : MixedBound B S) :
    let producer := CheckpointSavedSite.producer k B limits caps tries history
    let R := rowCost k.app seed
    let N := ((S + ∑ j ∈ Finset.range 64, tries j * caps j) + 33*R) + 2*R
    let initial := (capacityLoss N + N*(CheckpointAdaptiveReturn.retryBound pad n + CheckpointInitialAverage.capLoss N)) +
      (capacityLoss N + N*((27/(Params.v1Modulus:ℝ)^2 + 1/2^pad) + 1/2^pad))
    let rounds := 25*(N*(1/((roundTries:ℝ)+1) + roundTries*(1/2^roundPad) + CheckpointRoundUniform.rootLoss N))
    N < Params.v1Modulus^5 → (𝔼 p, readingLoss k producer p pad n roundPad roundTries) ≤
      initial + (capacityLoss N + N*(rounds + 2*(1/2^pad))) :=
  readings_bound k (CheckpointSavedSite.producer k B limits caps tries history) pad n roundPad roundTries _
    (CheckpointSavedSite.calls k B limits caps tries history S budget)

open CheckpointHistoryReplay HistoryChainSoundness CheckpointSavedSite in
theorem preserves_reached (B : OracleComp Mixed CheckpointClearFileProducer.Arguments)
    (limits : ℕ → Limits) (caps tries : ℕ → ℕ) (bits : CheckpointCheckedSeeded.Coins limits tries)
    (x y : HashInput k.lane.types) :
    let base := CheckpointClearFileProducer.producer k B
    let H := CheckpointDeployedWorld.world
    let root := CheckpointClearHistory.original k base H
    let A := CheckpointSavedSite.producer k B limits caps tries bits
    Invariant 64 (InitialHistoryRecord.record ⟨k,root⟩) → root.steps ≤ 64 →
    evalWithAnswerFn (CheckpointPermutation.answers H) (simulateQ (lower k.app seed)
      (CheckpointCheckedHistory.run k limits caps tries base bits)) = some (.collision x y) →
    (spongePair k.lane x y).domain = .accumulator → 2 ≤ x.iteration →
    ∃ f W w, CheckpointReachedAccumulator.fromOpening k root x y f W w ∧
      (raw k (checked k A)).run H = some (submission k (f,W,w)) := by
  intro base H root A inv depth hit domain later
  have safe := reachedCounterSafe k.app seed root (depth.trans_lt (by decide : 64 < Params.v1Modulus))
    (CheckpointCheckedHistory.returned_from k limits caps tries base inv bits _ hit).2
  obtain ⟨f,W,w,saved,src⟩ := CheckpointSavedOpening.captured k limits caps tries B inv bits x y hit
  refine ⟨f,W,w,src,(returned k A H _).2 ⟨?_,?_⟩⟩
  · rw [raw_value,(mixed k.app seed H _).1]
    change evalWithAnswerFn _ (CheckpointSavedSite.producer k B limits caps tries bits) = _
    rw [CheckpointSavedSite.producer,evalWithAnswerFn_map]
    exact congrArg (Option.map (submission k)) saved
  · have same : k.lane.stateElems x = k.lane.stateElems y := by
      by_contra ne
      rw [spongePair,ite_eq_right ne] at domain
      cases domain
    obtain ⟨key,count,_,_,_⟩ := k.lane.stateElems_eq safe.1 safe.2 same
    rw [src.2.2.2.2.2.2.2.2.1] at key count
    let io := (k.app.relation seed).read w
    change x.key = io.1.key at key
    change x.iteration = io.1.iteration+1 at count
    exact parent_checks k f w src.2.2.2.2.2.2.2.1.2 (key.symm.trans src.2.2.1) (Nat.lt_of_succ_lt_succ (later.trans_eq count))

open CheckpointBlockMatch CheckpointEmbeddedSite
def openingEligible (r : Row) : Prop :=
  r.1.folds < 64 ∧ r.1.fresh.1 = 0 ∧ CheckpointAdaptiveRow.opens k r.1.running.cm 16384 r.2

noncomputable def gateLoss (p : Equiv.Perm Block) : ℝ :=
  if ∃ r, (raw k A).run p = some r ∧ openingEligible k r ∧ ¬ParentChecks k r.1 p then 1 else 0

noncomputable def dirtyLoss (p : Equiv.Perm Block) : ℝ :=
  if ∃ r, (raw k A).run p = some r ∧ openingEligible k r ∧ ParentChecks k r.1 p ∧
    ¬Clean k.app seed (guarded k P) p then 1 else 0

noncomputable def originalLoss (p : Equiv.Perm Block) (pad n roundPad roundTries : ℕ) : ℝ :=
  match (raw k A).run p with
  | none => 0
  | some r => if openingEligible k r then
      if usable k P p r then
        𝔼 b, 𝔼 bits, unresolved k A p r (CheckpointZeroRetry.retry k P p r pad n b) roundTries roundPad bits
      else 1
    else 0

private theorem value (p : Equiv.Perm Block) :
    (raw k P).run p = ((raw k A).run p).filter fun r => decide (ParentChecks k r.1 p) := by
  apply Option.ext
  intro r
  exact (returned k A p r).trans (by simp only [Option.filter_eq_some_iff,decide_eq_true_eq])

theorem partition (p : Equiv.Perm Block) (pad n roundPad roundTries : ℕ) :
    originalLoss k A p pad n roundPad roundTries = gateLoss k A p + dirtyLoss k A p +
      readingLoss k A p pad n roundPad roundTries := by
  unfold originalLoss gateLoss dirtyLoss readingLoss
  rw [value]
  cases got : (raw k A).run p with
  | none => simp
  | some r =>
    simp only [Option.some.injEq,exists_eq_left',Option.filter_some,decide_eq_true_eq]
    by_cases test : ParentChecks k r.1 p
    swap
    · have no : ¬usable k P p r := fun h => test (((returned k A p r).1 h.1).2)
      by_cases active : openingEligible k r <;> simp [test,active,no]
    have bound : usable k P p r ↔ openingEligible k r ∧ Clean k.app seed (guarded k P) p := by
      have ret := (returned k A p r).2 ⟨got,test⟩
      simp only [usable,ret,true_and,openingEligible]
      tauto
    by_cases active : openingEligible k r <;> by_cases clean : Clean k.app seed (guarded k P) p <;>
      simp only [test,active,clean,bound,and_true,and_false,not_true_eq_false,not_false_eq_true,
        ite_true,ite_false,zero_add,add_zero]

theorem dirty_bound (S : ℕ) (budget : MixedBound A S) :
    let N := (S + 33*rowCost k.app seed) + 2*rowCost k.app seed
    N < Params.v1Modulus^5 → (𝔼 p, dirtyLoss k A p) ≤ capacityLoss N := by
  intro N room
  let G := guarded k P
  have metered := mixed_bound k.app seed _ N (guard_budget k.app seed P _ (calls k A S budget))
  have cap := CheckpointBlockCoverage.capacity_loss (tag k.app seed) (forward G) N metered
    (room.le.trans (Nat.pow_le_pow_right (by decide : 0 < Params.v1Modulus) (by decide : 5 ≤ 12)))
  have cast := (Rat.cast_le (K := ℝ)).mpr cap
  push_cast at cast
  have dirty : (𝔼 p : Equiv.Perm Block, if ¬Clean k.app seed G p then (1:ℝ) else 0) ≤ capacityLoss N := by
    rw [Fintype.expect_eq_sum_div_card,Finset.sum_boole,Fintype.card_perm]
    simpa only [Clean,not_not,capacityLoss,Nat.cast_pow,Nat.cast_add] using cast
  apply le_trans _ dirty
  apply Finset.expect_le_expect
  intro p _
  unfold dirtyLoss
  split
  next hit =>
    obtain ⟨r,_,_,_,bad⟩ := hit
    exact (ite_eq_left bad).ge
  next => split <;> norm_num

theorem accounted_bound (pad n roundPad roundTries S : ℕ) (budget : MixedBound A S) :
    let R := rowCost k.app seed
    let N := (S + 33*R) + 2*R
    let initial := (capacityLoss N + N*(CheckpointAdaptiveReturn.retryBound pad n + CheckpointInitialAverage.capLoss N)) +
      (capacityLoss N + N*((27/(Params.v1Modulus:ℝ)^2 + 1/2^pad) + 1/2^pad))
    let rounds := 25*(N*(1/((roundTries:ℝ)+1) + roundTries*(1/2^roundPad) + CheckpointRoundUniform.rootLoss N))
    N < Params.v1Modulus^5 → (𝔼 p, originalLoss k A p pad n roundPad roundTries) ≤
      ((𝔼 p, gateLoss k A p) + capacityLoss N) + (initial + (capacityLoss N + N*(rounds + 2*(1/2^pad)))) := by
  intro R N initial rounds room
  simp_rw [partition,Finset.expect_add_distrib]
  exact add_le_add (add_le_add_right (dirty_bound k A S budget room) _)
    (readings_bound k A pad n roundPad roundTries S budget room)

theorem saved_accounted (B : OracleComp Mixed CheckpointClearFileProducer.Arguments)
    (limits : ℕ → CheckpointHistoryReplay.Limits) (caps tries : ℕ → ℕ)
    (history : CheckpointCheckedSeeded.Coins limits tries) (pad n roundPad roundTries S : ℕ) (budget : MixedBound B S) :
    let producer := CheckpointSavedSite.producer k B limits caps tries history
    let R := rowCost k.app seed
    let N := ((S + ∑ j ∈ Finset.range 64, tries j * caps j) + 33*R) + 2*R
    let initial := (capacityLoss N + N*(CheckpointAdaptiveReturn.retryBound pad n + CheckpointInitialAverage.capLoss N)) +
      (capacityLoss N + N*((27/(Params.v1Modulus:ℝ)^2 + 1/2^pad) + 1/2^pad))
    let rounds := 25*(N*(1/((roundTries:ℝ)+1) + roundTries*(1/2^roundPad) + CheckpointRoundUniform.rootLoss N))
    N < Params.v1Modulus^5 → (𝔼 p, originalLoss k producer p pad n roundPad roundTries) ≤
      ((𝔼 p, gateLoss k producer p) + capacityLoss N) + (initial + (capacityLoss N + N*(rounds + 2*(1/2^pad)))) :=
  accounted_bound k (CheckpointSavedSite.producer k B limits caps tries history) pad n roundPad roundTries _
    (CheckpointSavedSite.calls k B limits caps tries history S budget)

end ProtogaLattice.Exec.IVC.CheckpointParentGate
