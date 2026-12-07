import ProtogaLattice.Proofs.History.Checkpoint.Replay.Pair.Presence

/-! # Checked binding-report loss for the reached, capped predecessor extractor -/

namespace ProtogaLattice.Exec.IVC.CheckpointReachedBinding
open AdaptiveFoldGame HistoryAdaptiveFork.ChosenFile HistoryFoldCollision CheckpointBlockChosen CheckpointBlockWork
  CheckpointBlockExposure CheckpointBlockYield CheckpointFinalBlock CheckpointBlockLeaf CheckpointFailedCandidate
  CheckpointPairCertificate CheckpointNestedBlock CheckpointPermutation CheckpointReachedPair
  CheckpointLimitedPath CheckpointHistoryReplay CheckpointVerifierBudget CheckpointPairPresence CheckpointRingProbe LaneCost
  AdaptiveChildStage InitialHistoryRecord Finset Fintype
open scoped Classical BigOperators
variable (setup : KeyInput) (c : Limits) (stage : Stage setup) (L : ℕ)
local notation "seed" => List.ofFn setup.seed
local notation "A" => submit setup stage
local notation "pair" => attemptPair setup.app seed A c.slack c.inner L

theorem point (tape : c.Tape) (p : World) :
    (if CheckpointCappedStage.Miss setup c stage L tape p then (1:ℝ) else 0) ≤ accepted setup.app seed A p -
      win ((pair tape).run p) + invalidPair setup.app seed A c.slack c.inner L tape p := by
  have yes := CheckpointPhysicalPacket.accepted_iff (stateAt setup stage p) (packet setup stage) p (emits setup stage p)
  have nonneg : 0 ≤ invalidPair setup.app seed A c.slack c.inner L tape p := by unfold invalidPair; split <;> norm_num
  cases hit : (pair tape).run p with
  | none =>
    simp only [win,Option.isSome_none,Bool.false_eq_true,ite_false,sub_zero]
    split
    next miss =>
      obtain ⟨f,h,ok,_⟩ := miss
      exact (show accepted setup.app seed A p = 1 from yes.mpr ⟨f,h,ok⟩).ge.trans (le_add_of_nonneg_right nonneg)
    next => exact add_nonneg (by unfold accepted; split <;> norm_num) nonneg
  | some v =>
    have raw := (support setup.app seed p A c.slack c.inner tape v (uncapped setup.app seed A c.slack c.inner L p tape v hit)).2.2.2.1
    have checked := CheckpointFixedRow.verified_output setup.app seed p A v.original raw
    have acc := (accepted_original setup.app seed A p).2 ⟨v.original,(verified_row setup.app seed p A v.original).1 checked⟩
    simp only [acc,win,Option.isSome_some,ite_true,sub_self,zero_add]
    split
    next miss =>
      obtain ⟨f,pending,_,bad⟩ := miss
      have sel := (CheckpointPhysicalPacket.selected (stateAt setup stage p) (packet setup stage) p (emits setup stage p) v.original checked).1
      obtain rfl : f = v.original.1 := Option.some.inj (pending.symm.trans sel)
      have op : CheckpointCappedStage.answer setup c stage L tape p =
          asOpening (CheckpointReplayResidual.recovered setup.app seed v) := by
        unfold CheckpointCappedStage.answer CheckpointPairOpening.program
        rw [cutoff_map,RoK.OracleComp.run_map,show (CheckpointPairFuel.cutoff L _).run p = some v from hit]
        rfl
      exact (show invalidPair setup.app seed A c.slack c.inner L tape p = 1 from
        ite_eq_left ⟨v,hit,fun ok => bad (op.symm ▸ ok)⟩).ge
    next => exact nonneg

noncomputable def charge (ringRetries S : ℕ) : ℝ :=
  let N := checkedBudget setup S
  if N < Params.v1Modulus^5 then min 1
    (retryCharge N c.inner c.slack + CheckpointPairMean.meanLimit N c.inner c.slack/(L+1) +
      𝔼 tape : c.Tape, candidateBound setup.app seed A c.slack c.inner L tape c.slack c.initial c.rounds c.slack ringRetries c.slack N)
  else 1

theorem reached (ringRetries S : ℕ) (budget : MixedBound stage S) :
    (𝔼 p : World, 𝔼 tape : c.Tape, if CheckpointCappedStage.Miss setup c stage L tape p then (1:ℝ) else 0) ≤
      charge setup c stage L ringRetries S := by
  let N := checkedBudget setup S
  have cap : (𝔼 p : World, 𝔼 tape : c.Tape, if CheckpointCappedStage.Miss setup c stage L tape p then (1:ℝ) else 0) ≤ 1 :=
    expect_le univ_nonempty fun _ _ => expect_le univ_nonempty fun _ _ => by split <;> norm_num
  unfold charge
  dsimp only
  split
  next room =>
    refine le_min cap ?_
    have bound := CheckpointReachedBudget.checked setup stage S budget
    have present := CheckpointPairPresence.capped setup.app seed A c.slack c.inner N L bound room
    have each := expect_le_expect (s := univ) (fun p _ => expect_le_expect (s := univ) (fun tape _ => point setup c stage L tape p))
    simp_rw [expect_add_distrib,expect_sub_distrib,Fintype.expect_const] at each
    have invalid := expect_le_expect (s := univ) (fun tape _ => predecessor setup.app seed A c.slack c.inner L tape c.slack c.initial
      c.rounds c.slack ringRetries c.slack N bound room)
    rw [expect_comm] at invalid
    linarith only [each,present,invalid]
  next => exact cap

end ProtogaLattice.Exec.IVC.CheckpointReachedBinding
