import ProtogaLattice.Proofs.History.Checkpoint.Replay.Round.OriginalCrossing
import ProtogaLattice.Proofs.History.Checkpoint.Replay.Initial.PrefixTransport
import ProtogaLattice.Proofs.History.Checkpoint.Recovery.FailedCandidate

/-! # Round-crossing losses for the actual initial rerun of a failed predecessor -/

namespace ProtogaLattice.Exec.IVC.CheckpointPredecessorRounds
open AdaptiveFoldGame HistoryAdaptiveFork.ChosenFile CheckpointBlockChosen CheckpointBlockWork CheckpointBlockVisit
  CheckpointPairCertificate CheckpointPairProgram CheckpointReplayResidual CheckpointPermutation
  CheckpointReplayMatch CheckpointPhysicalReport CheckpointBlockExposure RoK.SelectedCheckpoint
  CheckpointNestedBlock CheckpointBlockLeaf CheckpointFinalBlock CheckpointBlockMatch CheckpointStageCharge
  CheckpointInitialWalk CheckpointInitialResample CheckpointAdaptiveReturn CheckpointFailedCandidate
  CheckpointOriginalCrossing CheckpointPrefixTransport Finset Fintype
open scoped Classical BigOperators

variable (a : Application) (seed : List UInt8) (A : Producer a seed) (slack n L : ℕ) (tape : Retry.Tape (Coin slack) n)

noncomputable def terminal (p : World) : ℝ :=
  if ∃ v, (attemptPair a seed A slack n L tape).run p = some v ∧ Clean a seed (guardedRun a seed A) p ∧
    CheckpointEndRead.ReadingMismatch a seed (leafOracle a seed p) v.original.1 (recovered a seed v) then 1 else 0

theorem split (p q : World) (v : Reading a seed) :
    CheckpointReplayRound.discrepancy a seed q A p v ((attemptPair a seed A slack n L tape).run q) ≤
      terminal a seed A slack n L tape q + anyCrossing a seed A slack n L tape q := by
  have pos : 0 ≤ terminal a seed A slack n L tape q := by unfold terminal; split <;> norm_num
  have pos' : 0 ≤ anyCrossing a seed A slack n L tape q := by unfold anyCrossing; split <;> norm_num
  unfold CheckpointReplayRound.discrepancy
  split
  next yes =>
    obtain ⟨u,hit,ok,_,bad | bad⟩ := yes
    · rw [anyCrossing,ite_eq_left ⟨u,hit,ok,bad⟩]; linarith
    · rw [terminal,ite_eq_left ⟨u,hit,ok,bad⟩]; linarith
  next => exact add_nonneg pos pos'

variable (padding k : ℕ)

noncomputable def bindings (p : World) : ℝ :=
  match (attemptPair a seed A slack n L tape).run p with
  | none => 0
  | some v =>
    if checkBytes a seed (digestBytes a seed v.original.1 v.alternate.1) then 1 else
    let x := initialAddress a seed p v
    match (inspect x (scanProgram a seed A) []).run (RoK.PermQuery.answer p) with
    | .found s => if agree : RoK.Agrees p s.before then
        if ok : FreshProfile s.before x (profile p x) then
          let world := fun b => (withRates ok ⟨p,agree,rfl⟩ (sample padding b)).val
          k*(𝔼 b, reportRate a seed v ((attemptPair a seed A slack n L tape).run (world b))) else 0
      else 0
    | _ => 0

noncomputable def sampledLoss (p : World) : ℝ :=
  measured a seed (CheckpointInitialBlock.rawInput a seed) A (resampled (terminal a seed A slack n L tape) padding) p +
  measured a seed (CheckpointInitialBlock.rawInput a seed) A (resampled (anyCrossing a seed A slack n L tape) padding) p

theorem selected_nonneg (score : World → ℝ) (pos : ∀ p, 0 ≤ score p) (p : World) :
    0 ≤ measured a seed (CheckpointInitialBlock.rawInput a seed) A (resampled score padding) p := by
  unfold measured
  dsimp only
  cases (scanProgram a seed A).run (RoK.PermQuery.answer p) with
  | none => exact le_rfl
  | some row =>
    dsimp only
    split
    · exact le_rfl
    · split
      next s =>
        split
        · unfold CheckpointPrefixTransport.resampled
          split
          · exact expect_nonneg fun _ _ => pos _
          · exact le_rfl
        · exact le_rfl
      exact le_rfl

theorem point (N : ℕ) (budget : MixedBound (CheckpointPermutation.guard a seed (verified a seed A)) N)
    (room : N < Params.v1Modulus^5) (p : World) :
    invalidPair a seed A slack n L tape p ≤ failedReturn a seed A slack n L tape padding k p +
      bindings a seed A slack n L tape padding k p + k*(27/(Params.v1Modulus:ℝ)^2 + 1/2^padding +
      sampledLoss a seed A slack n L tape padding p) := by
  have pre := invalid_point a seed A slack n L tape padding k p
  have sr : 0 ≤ sampledLoss a seed A slack n L tape padding p :=
    add_nonneg (selected_nonneg a seed A padding _ (fun _ => by unfold terminal; split <;> norm_num) p)
      (selected_nonneg a seed A padding _ (fun _ => by unfold anyCrossing; split <;> norm_num) p)
  have extra : 0 ≤ (k:ℝ)*(27/(Params.v1Modulus:ℝ)^2 + 1/2^padding + sampledLoss a seed A slack n L tape padding p) := by positivity
  cases hv : (attemptPair a seed A slack n L tape).run p with
  | none =>
    simp only [bindings,evidenceCharge,hv,add_zero] at pre ⊢
    linarith
  | some v =>
    by_cases collision : checkBytes a seed (digestBytes a seed v.original.1 v.alternate.1) = true
    · simp only [bindings,evidenceCharge,hv,ite_eq_left collision] at pre ⊢; linarith
    simp only [bindings,evidenceCharge,hv,ite_eq_right collision] at pre ⊢
    let x := initialAddress a seed p v
    let B := scanProgram a seed A
    cases site : (inspect x B []).run (RoK.PermQuery.answer p) with
    | previous | inverse | absent =>
      simp only [←show x = initialAddress a seed p v from rfl,←show B = scanProgram a seed A from rfl,site,add_zero] at pre ⊢
      linarith
    | found s =>
      simp only [←show x = initialAddress a seed p v from rfl,←show B = scanProgram a seed A from rfl,site] at pre ⊢
      split at pre
      next agree =>
        rw [dite_eq_left agree]
        split at pre
        next ok =>
          rw [dite_eq_left ok]
          let world := fun b => (withRates ok ⟨p,agree,rfl⟩ (sample padding b)).val
          have rp : 0 ≤ (𝔼 b, reportRate a seed v ((attemptPair a seed A slack n L tape).run (world b))) :=
            expect_nonneg fun _ _ => by unfold reportRate; split <;> norm_num
          by_cases dirty : escape a seed A p
          · have already : invalidPair a seed A slack n L tape p ≤ failedReturn a seed A slack n L tape padding k p := by
              unfold invalidPair failedReturn originalLoss
              simp only [hv,Option.some.injEq,exists_eq_left',Option.isSome_some,true_and,ite_eq_left dirty]
              split <;> norm_num
            exact le_trans already (by linarith only [extra,mul_nonneg (Nat.cast_nonneg k) rp])
          have raw := (support a seed p A slack n tape v (uncapped a seed A slack n L p tape v hv)).2.2.2.1
          have loc := site
          rw [inspect,ite_eq_right (by simp)] at loc
          have len := found_length x (checkedProgram a seed A) [] p s N (mixed_bound a seed _ N budget) loc
          simp only [List.length_nil,zero_add] at len
          have located := RoK.SelectedCheckpoint.located x B [] p (by simp [RoK.Agrees]) (by simp) s loc
          have live := And.intro agree (And.intro located.2.1 (len.trans_lt room))
          have disc := expect_le_expect (s := univ) (fun b _ => split a seed A slack n L tape p (world b) v)
          rw [expect_add_distrib] at disc
          unfold sampledCharge at pre
          unfold sampledLoss measured
          change B.run (RoK.PermQuery.answer p) = some v.original at raw
          simp only [←show B = scanProgram a seed A from rfl,raw,ite_eq_right dirty,
            ←show x = CheckpointInitialBlock.rawInput a seed v.original.1 p from rfl,site,dite_eq_left live,CheckpointPrefixTransport.resampled,dite_eq_left ok,
            CheckpointReturnDensity.returnChance]
          exact pre.trans (by dsimp only; linarith only [mul_le_mul_of_nonneg_left disc (Nat.cast_nonneg k)])
        next bad => rw [dite_eq_right bad]; linarith
      next bad => rw [dite_eq_right bad]; linarith

theorem failed_predecessor (roundRetries roundPadding N : ℕ)
    (budget : MixedBound (CheckpointPermutation.guard a seed (verified a seed A)) N) (room : N < Params.v1Modulus^5) :
    (𝔼 p : World, invalidPair a seed A slack n L tape p) ≤ capacityLoss N +
      N*(retryBound padding k + CheckpointInitialAverage.capLoss N) + (𝔼 p, bindings a seed A slack n L tape padding k p) +
      k*(27/(Params.v1Modulus:ℝ)^2 + 1/2^padding +
        (N*((𝔼 p, terminal a seed A slack n L tape p) + 1/2^padding) +
         N*(25*(N*(1/((roundRetries:ℝ)+1) + roundRetries*(1/2^roundPadding) + CheckpointRoundUniform.rootLoss N)) +
           (∑ j : Fin 25, 𝔼 p, measured a seed (CheckpointRoundBlock.rawInput a seed j) A
             (reports a seed j A slack n L tape roundRetries roundPadding) p) + 1/2^padding))) := by
  have original := expect_le_expect (s := univ) (fun p _ => point a seed A slack n L tape padding k N budget room p)
  simp only [sampledLoss,expect_add_distrib,←mul_expect,Fintype.expect_const] at original
  have term := selected_mean (terminal a seed A slack n L tape)
    (fun _ => by unfold terminal; split <;> norm_num) (fun _ => by unfold terminal; split <;> norm_num)
    padding a seed A N budget
  have rounds := selected_mean (anyCrossing a seed A slack n L tape)
    (fun _ => by unfold anyCrossing; split <;> norm_num) (fun _ => by unfold anyCrossing; split <;> norm_num)
    padding a seed A N budget
  have all := all_rounds a seed A slack n L tape roundRetries roundPadding N budget room
  have carried := rounds.trans (mul_le_mul_of_nonneg_left (add_le_add_left all (1/(2:ℝ)^padding)) (Nat.cast_nonneg N))
  exact original.trans (add_le_add (add_le_add_left (from_original_run a seed A slack n L tape padding k N budget room) _)
    (mul_le_mul_of_nonneg_left (add_le_add_right (add_le_add term carried) _) (Nat.cast_nonneg k)))

end ProtogaLattice.Exec.IVC.CheckpointPredecessorRounds
