import ProtogaLattice.Proofs.History.Checkpoint.Replay.Pair.Terminal
import ProtogaLattice.Proofs.History.Checkpoint.Replay.Probes.Capped
import ProtogaLattice.Proofs.History.Checkpoint.Recovery.PredecessorRounds

/-! # Batching the six terminal readings at the original capped pair’s lambda query -/

namespace ProtogaLattice.Exec.IVC.CheckpointTerminalBatch
open AdaptiveFoldGame HistoryAdaptiveFork.ChosenFile CheckpointBlockChosen CheckpointPermutation CheckpointBlockWork
  CheckpointBlockExposure CheckpointPairCertificate CheckpointPairProgram CheckpointBlockLeaf CheckpointBlockMatch
  CheckpointReplayResidual CheckpointTerminalPair CheckpointStageCharge Finset Fintype
open CheckpointNestedBlock
open scoped Classical BigOperators

variable (a : Application) (seed : List UInt8)

noncomputable def probe : CheckpointCappedProbe.Probe (File a seed) (Reading a seed) World Block :=
  ⟨CheckpointLambdaBlock.rawInput a seed,root a seed⟩

variable (A : Producer a seed) (slack n L : ℕ) (tape : Retry.Tape (Coin slack) n)

theorem stable : CheckpointCappedProbe.Stable a seed (probe a seed) A slack n L tape := by
  intro p q v u hv hu cleanP cleanQ s site agree same
  rcases transfer a seed p q v u A slack n L tape tape hv hu cleanP cleanQ s site agree same with eqn | win
  · exact Or.inl (fun y => by change root a seed p v y = root a seed q u y; simp only [root,eqn])
  · exact Or.inr win

theorem located : CheckpointCappedProbe.Located a seed (probe a seed) A slack n L tape := by
  intro p v hv clean
  have raw := (support a seed p A slack n tape v (uncapped a seed A slack n L p tape v hv)).2.2.2.1
  obtain ⟨got,ok⟩ := (verified_row a seed p A _).mp (CheckpointFixedRow.verified_output a seed p A _ raw)
  obtain ⟨s,site,_⟩ := CheckpointLambdaBlock.accepted_history a seed p A v.original got ok clean
  exact ⟨s,site⟩

theorem rare (N : ℕ) (room : N < Params.v1Modulus^16) :
    CheckpointCappedProbe.Rare a seed (probe a seed) N (CheckpointLambdaUniform.rootLoss N) := by
  intro p v h size
  let c := comparison a seed p v
  change (𝔼 y : CheckpointFullOutput.Unused h, CheckpointFullRetry.flag (root a seed p v y.val)) ≤ _
  change (𝔼 y : CheckpointFullOutput.Unused h, CheckpointFullRetry.flag (decide (c.advertised ≠ c.recovered ∧
    CheckpointValueMix.mix a seed (CheckpointLambdaUniform.triples y.val) c.advertised =
      CheckpointValueMix.mix a seed (CheckpointLambdaUniform.triples y.val) c.recovered))) ≤ _
  by_cases eqn : c.advertised = c.recovered
  · simp only [eqn,ne_self_iff_false,false_and,decide_false,CheckpointFullRetry.flag,Bool.false_eq_true,ite_false,expect_const_zero]
    unfold CheckpointLambdaUniform.rootLoss
    positivity
  · have yes : (c.advertised ≠ c.recovered) = True := eq_true eqn
    simp only [yes,true_and,CheckpointFullRetry.flag,decide_eq_true_eq]
    exact CheckpointLambdaUniform.unused_root a seed c.advertised c.recovered eqn h N size room

noncomputable def badRows (p : World) : ℝ :=
  if ∃ v, (attemptPair a seed A slack n L tape).run p = some v ∧ Clean a seed (guardedRun a seed A) p ∧
    WrongRow a seed p v then 1 else 0

theorem point (p : World) : CheckpointPredecessorRounds.terminal a seed A slack n L tape p ≤
    badRows a seed A slack n L tape p + CheckpointCappedProbe.crossing a seed (probe a seed) A slack n L tape p := by
  have lo : 0 ≤ badRows a seed A slack n L tape p := by unfold badRows; split <;> norm_num
  have lo' : 0 ≤ CheckpointCappedProbe.crossing a seed (probe a seed) A slack n L tape p := by
    unfold CheckpointCappedProbe.crossing; split <;> norm_num
  unfold CheckpointPredecessorRounds.terminal
  split
  next yes =>
    obtain ⟨v,hv,clean,wrong⟩ := yes
    rcases alternatives a seed p v A slack n L tape hv wrong with row | hit
    · rw [badRows,ite_eq_left ⟨v,hv,clean,row⟩]; linarith
    · rw [CheckpointCappedProbe.crossing,ite_eq_left ⟨v,hv,clean,hit⟩]; linarith
  next => exact add_nonneg lo lo'

theorem terminal_loss (k padding N : ℕ) (budget : MixedBound (CheckpointPermutation.guard a seed (verified a seed A)) N)
    (room : N < Params.v1Modulus^5) :
    (𝔼 p : World, CheckpointPredecessorRounds.terminal a seed A slack n L tape p) ≤
      (𝔼 p, badRows a seed A slack n L tape p) +
      (N*(1/((k:ℝ)+1) + k*(1/2^padding) + CheckpointLambdaUniform.rootLoss N) +
       𝔼 p, measured a seed (CheckpointLambdaBlock.rawInput a seed) A
        (CheckpointCappedProbe.reports a seed (probe a seed) A slack n L tape k padding) p) := by
  have le := expect_le_expect (s := univ) (fun p _ => point a seed A slack n L tape p)
  rw [expect_add_distrib] at le
  exact le.trans (add_le_add_right (CheckpointCappedProbe.adaptive a seed (probe a seed) A slack n L tape
    (stable a seed A slack n L tape) (located a seed A slack n L tape) k padding N budget room _
    (by unfold CheckpointLambdaUniform.rootLoss; positivity)
    (rare a seed N (room.trans_le (Nat.pow_le_pow_right (by decide : 0 < Params.v1Modulus) (by decide : 5 ≤ 16))))) _)

end ProtogaLattice.Exec.IVC.CheckpointTerminalBatch
