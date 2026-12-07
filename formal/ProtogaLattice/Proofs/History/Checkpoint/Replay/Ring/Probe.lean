import ProtogaLattice.Proofs.History.Checkpoint.Replay.Pair.Ring
import ProtogaLattice.Proofs.History.Checkpoint.Replay.Pair.TerminalBatch
import ProtogaLattice.Proofs.History.Checkpoint.Block.Wide

/-! # Binding the affine ring tests before the sigma and final-alpha replies -/

namespace ProtogaLattice.Exec.IVC.CheckpointRingProbe
open HistoryCheckpointBytes AdaptiveFoldGame HistoryAdaptiveFork.ChosenFile HistoryFoldCollision CheckpointBlockChosen CheckpointBlockVisit
  CheckpointPermutation CheckpointBlockWork CheckpointBlockExposure CheckpointFinalBlock CheckpointBlockFamily
  CheckpointNestedBlock CheckpointPairProgram CheckpointBlockLeaf CheckpointPairCertificate CheckpointReplayResidual
  CheckpointRoundCausal CheckpointBlockMatch CheckpointJointSum CheckpointPairRing RoK.SelectedCheckpoint
open scoped Classical BigOperators

inductive Stage | sigma | alpha

variable (a : Application) (seed : List UInt8)

noncomputable def probe (stage : Stage) : CheckpointCappedProbe.Probe (File a seed) (Reading a seed) World Block :=
  match stage with
  | .sigma => ⟨CheckpointSigmaBlock.rawInput a seed,fun p v => let r := sigmaRows a seed p v; ringRoot (r (CheckpointPairRing.select r))⟩
  | .alpha => ⟨finalInput a seed,fun p v => let r := alphaRows a seed p v; ringRoot (r (CheckpointPairRing.select r))⟩

theorem inputs (f g : File a seed) (idx : f.folds = g.folds) (fr : f.fresh = g.fresh)
    (digest : (a.lane seed).xof.digest f.running = (a.lane seed).xof.digest g.running) :
    fileStatement a seed f = fileStatement a seed g ∨ CheckpointTerminalRows.DigestCollision a seed f g := by
  by_cases run : f.running = g.running
  · exact Or.inl (by simp only [fileStatement,idx,fr,run])
  · exact Or.inr ⟨run,digest⟩

variable (A : Producer a seed) (slack n L : ℕ) (tape : Retry.Tape (Coin slack) n)

theorem located (stage : Stage) : CheckpointCappedProbe.Located a seed (probe a seed stage) A slack n L tape := by
  intro p v hv clean
  have raw := (support a seed p A slack n tape v (uncapped a seed A slack n L p tape v hv)).2.2.2.1
  obtain ⟨got,ok⟩ := (verified_row a seed p A _).mp (CheckpointFixedRow.verified_output a seed p A _ raw)
  cases stage with
  | sigma =>
    dsimp only [CheckpointCappedProbe.address,probe]
    obtain ⟨s,hit,_⟩ := CheckpointSigmaBlock.accepted_history a seed p A v.original got ok clean
    exact ⟨s,hit⟩
  | alpha =>
    dsimp only [CheckpointCappedProbe.address,probe]
    obtain ⟨s,hit,_⟩ := CheckpointBlockChronology.accepted_history a seed p A v.original got ok clean
    exact ⟨s,hit⟩

theorem stable (stage : Stage) : CheckpointCappedProbe.Stable a seed (probe a seed stage) A slack n L tape := by
  intro p q v u hv hu cleanP cleanQ s site agree same
  have rawP := (support a seed p A slack n tape v (uncapped a seed A slack n L p tape v hv)).2.2.2.1
  have rawQ := (support a seed q A slack n tape u (uncapped a seed A slack n L q tape u hu)).2.2.2.1
  have one := CheckpointFixedRow.verified_output a seed p A _ rawP
  have two := CheckpointFixedRow.verified_output a seed q A _ rawQ
  have dv := CheckpointFileSchedule.accepted_index a seed v.original.1 ((verified_row a seed p A v.original).mp one).2
  have du := CheckpointFileSchedule.accepted_index a seed u.original.1 ((verified_row a seed q A u.original).mp two).2
  have shared := CheckpointPairAgreement.shared a seed p q v u A slack n L tape tape hv hu cleanP cleanQ
  cases stage with
  | sigma =>
    dsimp only [CheckpointCappedProbe.address,probe] at site same
    have key := CheckpointSigmaBlock.compatible_sigma a seed A p q v.original u.original s one two cleanP cleanQ site agree same
    obtain ⟨value,y1,y0⟩ := CheckpointRingCausal.compatible a seed .sigma _ _ key
    have gamma := (CheckpointRound.compatible a seed _ _ 24 (CheckpointValueAddress.compatible a seed _ _ value).1).1
    obtain ⟨idx,fr,dig⟩ := CheckpointGammaFork.same_inputs a seed _ _ gamma dv du
    rcases shared (inputs a seed _ _ idx fr dig) with ⟨st,ws⟩ | win
    case inr => exact Or.inr win
    have run : v.original.1.running = u.original.1.running := congrArg (fun z => z.acc) st
    obtain ⟨beta,rho,lam⟩ := CheckpointSigmaBlock.physical_prior a seed A p q v.original u.original s
      one two cleanP cleanQ site agree same
    have eqn : sigmaRows a seed p v = sigmaRows a seed q u := by
      funext b
      simp only [sigmaRows,row,witnessRow,run,y1,y0,ws,beta,rho,lam]
    exact Or.inl (fun y => by dsimp only [probe]; rw [eqn])
  | alpha =>
    dsimp only [CheckpointCappedProbe.address,probe] at site same
    have key := matching_checkpoints a seed v.original.1 u.original.1 dv du
      (compatible_blocks a seed A p q v.original u.original s one two cleanP cleanQ site agree same)
    obtain ⟨idx,fr,dig⟩ := same_inputs a seed v.original.1 key dv du
    rcases shared (inputs a seed _ _ idx fr dig) with ⟨st,ws⟩ | win
    case inr => exact Or.inr win
    have run : v.original.1.running = u.original.1.running := congrArg (fun z => z.acc) st
    have prior := CheckpointBlockWide.matched_challenges a seed p q A v.original u.original s one two cleanP site agree key run
    have pr := same_proof a seed v.original.1 u.original.1 key
    have eqn : alphaRows a seed p v = alphaRows a seed q u := by
      funext b
      simp only [alphaRows,sigmaRows,row,witnessRow,challenges,ws,←run,←pr,prior]
    exact Or.inl (fun y => by dsimp only [probe]; rw [eqn])

open CheckpointStageCharge Finset Fintype
variable (stage : Stage)

noncomputable def reportCharge (k padding : ℕ) (p : World) :=
  measured a seed (probe a seed stage).input A (CheckpointCappedProbe.reports a seed (probe a seed stage) A slack n L tape k padding) p

noncomputable def loss (k padding N : ℕ) : ℝ :=
  N*(1/((k:ℝ)+1) + k*(1/2^padding) + affineLoss N) + 𝔼 p, reportCharge a seed A slack n L tape stage k padding p

theorem crossing_loss (k padding N : ℕ) (budget : MixedBound (CheckpointPermutation.guard a seed (verified a seed A)) N)
    (room : N < Params.v1Modulus^5) :
    (𝔼 p : World, CheckpointCappedProbe.crossing a seed (probe a seed stage) A slack n L tape p) ≤
      loss a seed A slack n L tape stage k padding N := by
  apply CheckpointCappedProbe.adaptive a seed (probe a seed stage) A slack n L tape (stable a seed A slack n L tape stage) (located a seed A slack n L tape stage) k padding N budget room
  · unfold affineLoss; positivity
  · intro p v h size
    have fits := room.trans_le (Nat.pow_le_pow_right (by decide : 0 < Params.v1Modulus) (by decide : 5 ≤ 16))
    cases stage <;> exact ring_mass _ h N size fits

noncomputable def digest (p : World) : ℝ :=
  if ∃ v, (attemptPair a seed A slack n L tape).run p = some v ∧
    CheckpointPhysicalReport.checkBytes a seed (CheckpointReplayMatch.digestBytes a seed v.original.1 v.alternate.1) = true then 1 else 0

theorem crossing_hit (p : World) (v : Reading a seed) (s : Stage)
    (hv : (attemptPair a seed A slack n L tape).run p = some v) (clean : Clean a seed (guardedRun a seed A) p)
    (hit : (probe a seed s).rejects p v (p ((probe a seed s).input v.original.1 p)) = true) :
    CheckpointCappedProbe.crossing a seed (probe a seed s) A slack n L tape p = 1 :=
  ite_eq_left ⟨v,hv,clean,hit⟩

theorem row_point (p : World) :
    CheckpointTerminalBatch.badRows a seed A slack n L tape p ≤ digest a seed A slack n L tape p +
      CheckpointCappedProbe.crossing a seed (probe a seed .sigma) A slack n L tape p +
      CheckpointCappedProbe.crossing a seed (probe a seed .alpha) A slack n L tape p := by
  have d : 0 ≤ digest a seed A slack n L tape p := by unfold digest; split <;> norm_num
  have pos (s : Stage) : 0 ≤ CheckpointCappedProbe.crossing a seed (probe a seed s) A slack n L tape p := by
    unfold CheckpointCappedProbe.crossing; split <;> norm_num
  unfold CheckpointTerminalBatch.badRows
  split
  next yes =>
    obtain ⟨v,hv,clean,wrong⟩ := yes
    rcases identities a seed p v A slack n L tape hv clean with col | eqns
    · rw [digest,ite_eq_left ⟨v,hv,col⟩]
      exact (le_add_of_nonneg_right (pos .sigma)).trans (le_add_of_nonneg_right (pos .alpha))
    rcases row_roots a seed p v wrong eqns with sig | alp
    · rw [crossing_hit a seed A slack n L tape p v .sigma hv clean (by simpa only [probe] using sig)]
      exact (le_add_of_nonneg_left d).trans (le_add_of_nonneg_right (pos .alpha))
    · rw [crossing_hit a seed A slack n L tape p v .alpha hv clean (by simpa only [probe] using alp)]
      exact le_add_of_nonneg_left (add_nonneg d (pos .sigma))
  next => exact add_nonneg (add_nonneg d (pos .sigma)) (pos .alpha)

noncomputable def terminalBound (k padding N : ℕ) : ℝ :=
  (𝔼 p : World, digest a seed A slack n L tape p) +
    loss a seed A slack n L tape .sigma k padding N + loss a seed A slack n L tape .alpha k padding N +
    (N*(1/((k:ℝ)+1) + k*(1/2^padding) + CheckpointLambdaUniform.rootLoss N) +
      𝔼 p, measured a seed (CheckpointLambdaBlock.rawInput a seed) A
        (CheckpointCappedProbe.reports a seed (CheckpointTerminalBatch.probe a seed) A slack n L tape k padding) p)

theorem terminal (k padding N : ℕ) (budget : MixedBound (CheckpointPermutation.guard a seed (verified a seed A)) N)
    (room : N < Params.v1Modulus^5) :
    (𝔼 p : World, CheckpointPredecessorRounds.terminal a seed A slack n L tape p) ≤
      terminalBound a seed A slack n L tape k padding N := by
  have pt := expect_le_expect (s := univ) (fun p _ => row_point a seed A slack n L tape p)
  rw [expect_add_distrib,expect_add_distrib] at pt
  have rows := pt.trans (add_le_add (add_le_add_right (crossing_loss a seed A slack n L tape .sigma k padding N budget room) _)
    (crossing_loss a seed A slack n L tape .alpha k padding N budget room))
  exact (CheckpointTerminalBatch.terminal_loss a seed A slack n L tape k padding N budget room).trans (add_le_add_left rows _)

open CheckpointFailedCandidate CheckpointAdaptiveReturn CheckpointOriginalCrossing CheckpointPredecessorRounds

noncomputable def candidateBound (padding k roundRetries roundPadding ringRetries ringPadding N : ℕ) : ℝ :=
  capacityLoss N +
      N*(retryBound padding k + CheckpointInitialAverage.capLoss N) + (𝔼 p, bindings a seed A slack n L tape padding k p) +
      k*(27/(Params.v1Modulus:ℝ)^2 + 1/2^padding +
        (N*(terminalBound a seed A slack n L tape ringRetries ringPadding N + 1/2^padding) +
         N*(25*(N*(1/((roundRetries:ℝ)+1) + roundRetries*(1/2^roundPadding) + CheckpointRoundUniform.rootLoss N)) +
           (∑ j : Fin 25, 𝔼 p, measured a seed (CheckpointRoundBlock.rawInput a seed j) A
             (reports a seed j A slack n L tape roundRetries roundPadding) p) + 1/2^padding)))

theorem predecessor (padding k roundRetries roundPadding ringRetries ringPadding N : ℕ)
    (budget : MixedBound (CheckpointPermutation.guard a seed (verified a seed A)) N) (room : N < Params.v1Modulus^5) :
    (𝔼 p : World, invalidPair a seed A slack n L tape p) ≤
      candidateBound a seed A slack n L tape padding k roundRetries roundPadding ringRetries ringPadding N := by
  unfold candidateBound
  refine (failed_predecessor a seed A slack n L tape padding k roundRetries roundPadding N budget room).trans ?_
  gcongr
  exact CheckpointRingProbe.terminal a seed A slack n L tape ringRetries ringPadding N budget room

end ProtogaLattice.Exec.IVC.CheckpointRingProbe
