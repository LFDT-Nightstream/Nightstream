import ProtogaLattice.Proofs.History.Checkpoint.Replay.Ring.Probe
import ProtogaLattice.Proofs.History.Checkpoint.Limits.Capped.Stage

/-! # Probability of returning a pair before the extraction cutoff -/

namespace ProtogaLattice.Exec.IVC.CheckpointPairPresence
open AdaptiveFoldGame HistoryAdaptiveFork.ChosenFile CheckpointBlockChosen CheckpointBlockWork CheckpointBlockVisit
  CheckpointBlockExposure CheckpointSelectedCharge CheckpointNestedBlock CheckpointPermutation CheckpointFinalBlock
  CheckpointPairCertificate CheckpointPairProgram CheckpointBlockYield CheckpointBlockFamily CheckpointPairFuel
  RoK.SelectedCheckpoint Finset Fintype
open scoped Classical BigOperators
variable (a : Application) (seed : List UInt8) (A : Producer a seed) (slack n : ℕ)

noncomputable def gain : Meter a seed := fun x next h fresh room p =>
  𝔼 bits, win (branch fresh room (report a seed x next h) slack n bits p.val)

theorem measured_le (p : World) :
    measured a seed A (gain a seed slack n) p ≤ 𝔼 bits, win ((CheckpointPairProgram.run a seed A slack n bits).run p) := by
  simp_rw [CheckpointPairProgram.value,win,Option.isSome_map]
  let B := forward (checkedProgram a seed A)
  have lo : 0 ≤ 𝔼 bits, if ((CheckpointPhysicalPair.counted a seed A slack n bits p).1).isSome then (1:ℝ) else 0 :=
    expect_nonneg fun _ _ => by split <;> norm_num
  unfold measured CheckpointStageCharge.measured
  dsimp only
  cases raw : B.run (RoK.PermQuery.answer p) with
  | none => exact lo
  | some r =>
    dsimp only
    split
    · exact lo
    · let x := finalInput a seed r.1 p
      cases site : (inspect x B []).run (RoK.PermQuery.answer p) with
      | found s =>
        simp only [←show x = finalInput a seed r.1 p from rfl]
        split
        next live =>
          apply expect_le_expect
          intro bits _
          unfold CheckpointPhysicalPair.counted
          simp only [←show B = forward (checkedProgram a seed A) from rfl,raw,
            ←show x = finalInput a seed r.1 p from rfl,site,dite_eq_left live,
            CheckpointPhysicalPair.resume,Option.isSome_map]
          rw [branch_win (⟨p,live.1⟩ : Completion s.before)]
          unfold win
          split
          · exact le_rfl
          · split <;> norm_num
        next => exact lo
      | previous | inverse | absent =>
        simpa only [←show x = finalInput a seed r.1 p from rfl,←show B = forward (checkedProgram a seed A) from rfl,site] using lo

noncomputable def retryCharge (N n slack : ℕ) : ℝ := capacityLoss N + N*(CheckpointBlockVisit.loss N n + n*(1/2^slack))

theorem raw (N : ℕ) (budget : MixedBound (CheckpointPermutation.guard a seed (verified a seed A)) N)
    (room : N < Params.v1Modulus^5) :
    (𝔼 p : World, accepted a seed A p) - retryCharge N n slack ≤
      𝔼 p : World, 𝔼 bits, win ((CheckpointPairProgram.run a seed A slack n bits).run p) := by
  refine le_trans (b := 𝔼 p, measured a seed A (gain a seed slack n) p) ?_ (expect_le_expect fun p _ => measured_le a seed A slack n p)
  refine recovery a seed A (gain a seed slack n) ?_ _ (by unfold CheckpointBlockVisit.loss; positivity) N budget room ?_
  · intro x next h fresh fits p
    exact expect_le univ_nonempty (fun bits _ => CheckpointFourRate.branch_le p fresh fits (report a seed x next h) slack n bits)
  · intro x next h fresh fits live size
    have bound := finite_loss live.some fresh fits (report a seed x next h) slack n
    have mono := CheckpointBlockVisits.loss_mono size room n
    change (𝔼 p : Completion h, win (report a seed x next h p.val)) -
      (𝔼 p : Completion h, 𝔼 bits, win (branch fresh fits (report a seed x next h) slack n bits p.val)) ≤ _
    linarith

theorem cutoff_map {T F V W : Type} (g : V → W) (fuel : ℕ) (P : RoK.OracleComp T F (Option V)) :
    cutoff fuel (Option.map g <$> P) = Option.map g <$> cutoff fuel P := by
  induction fuel generalizing P with
  | zero => cases P <;> rfl
  | succ fuel ih =>
    cases P with
    | pure v => rfl
    | query x next =>
      apply congrArg (RoK.OracleComp.query x)
      funext b
      exact ih (next b)

theorem capped (N L : ℕ) (budget : MixedBound (CheckpointPermutation.guard a seed (verified a seed A)) N)
    (room : N < Params.v1Modulus^5) :
    (𝔼 p : World, accepted a seed A p) - (retryCharge N n slack + CheckpointPairMean.meanLimit N n slack/(L+1)) ≤
      𝔼 p : World, 𝔼 bits, win ((attemptPair a seed A slack n L bits).run p) := by
  have pt (p : World) (bits : Retry.Tape (Coin slack) n) :
      let prog := CheckpointPairOpening.program a seed A slack n bits
      win ((CheckpointPairProgram.run a seed A slack n bits).run p) ≤ win ((attemptPair a seed A slack n L bits).run p) +
        (if (cutoff L prog).run p ≠ prog.run p then 1 else 0) := by
    intro prog
    cases h : (attemptPair a seed A slack n L bits).run p with
    | some v =>
      simp only [win,Option.isSome_some,ite_true]
      split <;> split <;> norm_num
    | none =>
      cases old : (CheckpointPairProgram.run a seed A slack n bits).run p with
      | none => simp only [win,Option.isSome_none,Bool.false_eq_true,ite_false,zero_add]; split <;> norm_num
      | some v =>
        have ne : (cutoff L prog).run p ≠ prog.run p := by
          unfold prog CheckpointPairOpening.program
          rw [cutoff_map,RoK.OracleComp.run_map,RoK.OracleComp.run_map,show (cutoff L (CheckpointPairProgram.run a seed A slack n bits)).run p = none from h,old]
          simp
        simp [win,ne]
  have compare := expect_le_expect (s := univ) (fun p _ => expect_le_expect (s := univ) (fun bits _ => pt p bits))
  simp_rw [expect_add_distrib] at compare
  linarith only [compare,raw a seed A slack n N budget room,CheckpointPairMean.cutoff_loss a seed A N slack n L budget room]

end ProtogaLattice.Exec.IVC.CheckpointPairPresence
