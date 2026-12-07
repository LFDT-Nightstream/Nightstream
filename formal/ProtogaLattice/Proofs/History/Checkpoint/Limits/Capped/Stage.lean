import ProtogaLattice.Proofs.History.Checkpoint.Limits.Loss
import ProtogaLattice.Proofs.History.Checkpoint.Replay.Pair.Mean

/-! # Charging the actual output mismatch of a capped predecessor call -/

namespace ProtogaLattice.Exec.IVC.CheckpointCappedStage
open AdaptiveFoldGame HistoryAdaptiveFork.ChosenFile CheckpointBlockWork CheckpointReachedPair
  CheckpointReachedPath CheckpointVerifierBudget CheckpointPermutation CheckpointBlockChosen
  CheckpointNestedBlock AdaptiveChildStage LaneCost CheckpointHistoryReplay
  HistoryChainSoundness HistoryCheckpointBytes CheckpointBlockLeaf InitialHistoryRecord
  CheckpointLimitedPath Protocols.IVC Finset Fintype
open scoped BigOperators Classical

variable (setup : KeyInput) (c : Limits) (stage : Stage setup)
local notation "seed" => List.ofFn setup.seed
local notation "original" => CheckpointPairOpening.program setup.app seed (submit setup stage) c.slack c.inner

noncomputable def next (L : ℕ) (bits : c.Tape) : Stage setup :=
  step setup stage (CheckpointPairFuel.cutoff L (original bits))

noncomputable def answer (L : ℕ) (bits : c.Tape) (p : World) : Opening (2^19) :=
  ((((CheckpointPairFuel.cutoff L (original bits)).run p).map Prod.snd).getD (.inl (fun _ => 0,fun _ => 0)))

theorem next_value (L : ℕ) (bits : c.Tape) (p : World) :
    stateAt setup (next setup c stage L bits) p = advance (stateAt setup stage p,answer setup c stage L bits p) :=
  step_value ..

theorem next_budget (S L : ℕ) (bits : c.Tape) (budget : MixedBound stage S) :
    MixedBound (next setup c stage L bits) (S+L) := by
  unfold next step
  apply appendBudget budget
  intro record
  apply (mapBudget _ _ _).mpr
  exact CheckpointPairFuel.embed_bound (CheckpointPairFuel.cutoff_bound ..)

def Miss (L : ℕ) (bits : c.Tape) (p : World) : Prop :=
  ∃ f, (StageProjection.split (stateAt setup stage p).2).2 = some f ∧
    checkedUnder setup.app seed (LaneReplyFork.withOracle setup.lane.xof (leafOracle setup.app seed p)) f f.witness ∧
    ¬f.Extracted (setup.app.relation seed) (answer setup c stage L bits p)

theorem step_opens (L : ℕ) (bits : c.Tape) (p : World) (d : ℕ)
    (inv : Invariant d (stateAt setup stage p))
    (verified : ¬rejected setup c stage bits p) (found : ¬Miss setup c stage L bits p) :
    Opens (stateAt setup stage p) (answer setup c stage L bits p) := by
  by_contra notOpen
  obtain ⟨f,pending,ok,bad⟩ := HistoryOpeningChain.miss_of_invariant inv _ notOpen
  exact found ⟨f,pending,Classical.not_not.mp (fun failed => verified ⟨f,pending,ok,failed⟩),bad⟩

def changed (L : ℕ) (bits : c.Tape) (p : World) : Prop :=
  (CheckpointPairFuel.cutoff L (original bits)).run p ≠ (original bits).run p

theorem exhausted {T F V : Type} (P : T → F) (L : ℕ) (program : RoK.OracleComp T F (Option V))
    (over : L < (program.trace P).length) : (CheckpointPairFuel.cutoff L program).run P = none := by
  induction L generalizing program with
  | zero => cases program with
    | pure => simp [RoK.OracleComp.trace] at over
    | query => rfl
  | succ L ih => cases program with
    | pure => simp [RoK.OracleComp.trace] at over
    | query x k => exact ih (k (P x)) (Nat.lt_of_succ_lt_succ over)

theorem changed_iff (L : ℕ) (bits : c.Tape) (p : World) :
    changed setup c stage L bits p ↔ L < ((original bits).trace p).length ∧ ((original bits).run p).isSome := by
  unfold changed
  by_cases over : L < ((original bits).trace p).length
  · rw [exhausted p L _ over]
    cases (original bits).run p <;> simp [over]
  · simp [over,CheckpointPairFuel.cutoff_value p L _ (Nat.le_of_not_gt over)]

noncomputable def mismatch (L : ℕ) : ℝ := 𝔼 p : World, 𝔼 bits, if changed setup c stage L bits p then (1:ℝ) else 0

noncomputable def traceTail (L : ℕ) : ℝ :=
  𝔼 p : World, 𝔼 bits : c.Tape, if L < ((original bits).trace p).length then (1:ℝ) else 0

theorem mismatch_le_trace (L : ℕ) : mismatch setup c stage L ≤ traceTail setup c stage L := by
  apply expect_le_expect fun p _ => expect_le_expect fun bits _ => ?_
  by_cases fits : ((original bits).trace p).length ≤ L
  · have same : ¬ changed setup c stage L bits p := fun ne => ne (CheckpointPairFuel.cutoff_value p L _ fits)
    simp [same,not_lt_of_ge fits]
  · simp only [Nat.lt_of_not_ge fits,ite_true]
    split <;> norm_num

set_option maxRecDepth 8192 in
theorem mismatch_le_mean (S L : ℕ) (budget : MixedBound stage S) (room : checkedBudget setup S < Params.v1Modulus^5) :
    mismatch setup c stage L ≤ CheckpointPairMean.meanLimit (checkedBudget setup S) c.inner c.slack / (L+1) := by
  apply le_trans _ (CheckpointPairMean.cutoff_loss setup.app seed (submit setup stage) (checkedBudget setup S) c.slack c.inner L (CheckpointReachedBudget.checked setup stage S budget) room)
  apply expect_le_expect fun p _ => expect_le_expect fun b _ => ?_
  change (if changed setup c stage L b p then (1:ℝ) else 0) ≤ _
  by_cases h : changed setup c stage L b p
  · rw [ite_eq_left h]
    dsimp only
    unfold changed at h
    rw [ite_eq_left h]
  · rw [ite_eq_right h]
    dsimp only
    unfold changed at h
    rw [ite_eq_right h]

theorem mismatch_zero (S L : ℕ) (budget : MixedBound stage S) (enough : CheckpointPairFuel.limit (checkedBudget setup S) c.inner ≤ L) :
    mismatch setup c stage L = 0 := by
  have same (p : World) (bits : c.Tape) : ¬changed setup c stage L bits p := by
    intro differs
    apply differs
    apply CheckpointPairFuel.cutoff_value
    rw [CheckpointPairOpening.trace]
    exact (CheckpointPairCalls.run_bound setup.app seed (submit setup stage) _ p _ _ bits
      (CheckpointReachedBudget.checked setup stage S budget)).trans enough
  simp [mismatch,same]

noncomputable def stageCharge (S L : ℕ) : ℝ :=
  if checkedBudget setup S < Params.v1Modulus^5 then
    min 1 (CheckpointLimitedLoss.stageCharge setup c stage S + mismatch setup c stage L)
  else 1

theorem mismatch_le_one (L : ℕ) : mismatch setup c stage L ≤ 1 := by
  apply expect_le univ_nonempty fun p _ => expect_le univ_nonempty fun bits _ => ?_
  split <;> norm_num

theorem stageCharge_le (S L : ℕ) (room : checkedBudget setup S < Params.v1Modulus^5) {ε : ℝ}
    (tail : mismatch setup c stage L ≤ ε) :
    stageCharge setup c stage S L ≤ min 1 (CheckpointLimitedLoss.stageCharge setup c stage S + min 1 ε) := by
  rw [stageCharge,ite_eq_left room]
  exact min_le_min_left _ (add_le_add (le_refl _) (le_min (mismatch_le_one ..) tail))

theorem stageCharge_le_mean (S L : ℕ) (budget : MixedBound stage S) (room : checkedBudget setup S < Params.v1Modulus^5) :
    stageCharge setup c stage S L ≤ min 1 (CheckpointLimitedLoss.stageCharge setup c stage S +
      min 1 (CheckpointPairMean.meanLimit (checkedBudget setup S) c.inner c.slack / (L+1))) :=
  stageCharge_le setup c stage S L room (mismatch_le_mean setup c stage S L budget room)

theorem strict_charge (S L : ℕ) (budget : MixedBound stage S)
    (enough : CheckpointPairFuel.limit (checkedBudget setup S) c.inner ≤ L) :
    stageCharge setup c stage S L = min 1 (CheckpointLimitedLoss.stageCharge setup c stage S) := by
  unfold stageCharge
  by_cases room : checkedBudget setup S < Params.v1Modulus^5
  · rw [ite_eq_left room,mismatch_zero setup c stage S L budget enough,add_zero]
  · simp only [room,ite_false,CheckpointLimitedLoss.stageCharge,min_self]

theorem stage_bound (S L : ℕ) (budget : MixedBound stage S) :
    (𝔼 p : World, 𝔼 bits, if Miss setup c stage L bits p then (1:ℝ) else 0) ≤ stageCharge setup c stage S L := by
  have unit : (𝔼 p : World, 𝔼 bits, if Miss setup c stage L bits p then (1:ℝ) else 0) ≤ 1 := by
    apply expect_le univ_nonempty fun p _ => expect_le univ_nonempty fun bits _ => ?_
    split <;> norm_num
  unfold stageCharge
  split
  next room =>
    apply le_min unit
    have point (p : World) (bits : c.Tape) :
        (if Miss setup c stage L bits p then (1:ℝ) else 0) ≤ (if missed setup c stage bits p then 1 else 0) +
          (if changed setup c stage L bits p then 1 else 0) := by
      by_cases differs : changed setup c stage L bits p
      · simp only [differs,ite_true]; split <;> split <;> norm_num
      · have out := Classical.not_not.mp differs
        have eq : answer setup c stage L bits p = CheckpointReachedPair.answer setup stage c.slack c.inner bits p := by
          unfold answer CheckpointReachedPair.answer
          rw [out,CheckpointPairOpening.value]
        have equivalent : Miss setup c stage L bits p ↔ missed setup c stage bits p := by
          unfold Miss CheckpointHistoryReplay.missed CheckpointReachedPair.Miss
          rw [eq]
        simp only [equivalent,differs,ite_false,add_zero,le_refl]
    have avg := expect_le_expect (s := univ) fun p _ => expect_le_expect (s := univ) fun bits _ => point p bits
    simp_rw [expect_add_distrib] at avg
    exact avg.trans (add_le_add (CheckpointLimitedLoss.stage_bound setup c stage S budget) (le_refl _))
  next => exact unit

end ProtogaLattice.Exec.IVC.CheckpointCappedStage
