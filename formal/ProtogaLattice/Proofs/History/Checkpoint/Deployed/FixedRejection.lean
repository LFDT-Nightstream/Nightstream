import ProtogaLattice.Proofs.History.Checkpoint.Deployed.ProposalLoss

/-! # Replay rejection for a fixed nonzero fresh commitment -/

namespace ProtogaLattice.Exec.IVC.CheckpointFixedRejection
open AdaptiveFoldGame HistoryAdaptiveFork.ChosenFile CheckpointBlockChosen CheckpointBlockVisit
  CheckpointNestedBlock CheckpointBlockFamily CheckpointBlockExposure CheckpointPermutation
  CheckpointReachedPair CheckpointHistoryReplay CheckpointWordCredit CheckpointProposalLoss
  CheckpointDeployedCutoff CheckpointSiteLaw LaneCost Protocols.IVC RoK.SelectedCheckpoint Finset Fintype
open OracleComp OracleSpec
open scoped BigOperators Classical
attribute [local instance] Circuit.fact_nonSquare_v1
variable (setup : KeyInput) (c : Limits) (r : State setup) (f : File setup.app (List.ofFn setup.seed))
local notation "world" => CheckpointDeployedWorld.world
local notation "seed" => List.ofFn setup.seed
local notation "stage" => (pure r : Stage setup)
local notation "addr" => finalAddress setup f
local notation "P" => checkedTrace setup stage

theorem reached (pending : (StageProjection.split r).2 = some f)
    (accepted : f.Accepted setup.lane.scheme (setup.app.relation seed)) (nonzero : f.fresh.1 ≠ 0)
    (space : ((P).trace (RoK.PermQuery.answer world)).length ≤ Params.v1Modulus^5) :
    ∃ s, (inspect addr P []).run (RoK.PermQuery.answer world) = .found s ∧
      ∃ (agree : RoK.Agrees world s.before) (fresh : addr ∉ s.before.map Prod.fst) (room : s.before.length < Params.v1Modulus^5),
        let b := key addr s.before (⟨world,agree⟩ : Completion s.before)
        1 - repeatBound b s.before c.slack ≤ siteRate setup c f s agree fresh room ∧
        invalidRate setup c f s agree fresh room = 0 ∧
        ∀ coin, (proposal (x := addr) (⟨world,agree⟩ : Completion s.before) fresh room
          (report setup.app seed addr s.next s.before) c.slack coin).join = none := by
  have atStage : (StageProjection.split (stateAt setup stage world).2).2 = some f := by
    simpa only [stateAt,simulateQ_pure,evalWithAnswerFn_pure] using pending
  obtain ⟨s,site,agree,fresh,size,raw⟩ := CheckpointLiveMass.live setup stage f atStage accepted
  let room := size.trans_le space
  let base : Completion s.before := ⟨world,agree⟩
  let read := report setup.app seed addr s.next s.before
  let one := proposal base fresh room read c.slack
  refine ⟨s,site,agree,fresh,room,?_⟩
  let A := submit setup stage
  have noPair (coin) : (one coin).join = none := by
    let e := coinsEquiv (key addr s.before base) s.before room c.slack 1
    let bits := e.symm (coin,())
    have empty := CheckpointFixedRow.empty setup.app seed A (f,f.witness)
      (CheckpointFixedRow.fixed_packet setup r f pending) nonzero c.slack 1 bits world
    rw [CheckpointPairOpening.value] at empty
    unfold CheckpointPhysicalPair.run CheckpointPhysicalPair.counted at empty
    dsimp only at empty
    rw [raw] at empty
    dsimp only at empty
    rw [site] at empty
    dsimp only at empty
    rw [dite_eq_left (show RoK.Agrees world s.before ∧ addr ∉ s.before.map Prod.fst ∧ s.before.length < Params.v1Modulus^5 from ⟨agree,fresh,room⟩)] at empty
    have noTrial : (trial base fresh room read c.slack 1 bits).1 = none := by
      change Option.map _ (Option.map (fun v => ((f,f.witness),v)) (trial base fresh room read c.slack 1 bits).1) = none at empty
      cases trialEq : (trial base fresh room read c.slack 1 bits).1 with
      | none => rfl
      | some v => simp [trialEq] at empty
    unfold trial at noTrial
    change (attemptRun base fresh room read 1 (CheckpointBlockSampling.mapTape _ 1 (e bits))).1 = none at noTrial
    rw [show e bits = (coin,()) from e.apply_symm_apply _] at noTrial
    change (CheckpointPathProbe.firstValue one 1 (coin,())).1.join = none at noTrial
    cases eqn : one coin <;> simpa only [CheckpointPathProbe.firstValue,eqn] using noTrial
  have partition (coin) : (if (one coin).isNone then (1:ℝ) else 0) +
      (if one coin = some none then 1 else 0) = 1 := by
    have h := noPair coin
    cases eqn : one coin with
    | none => simp
    | some v => cases v <;> simp_all
  have avg := expect_congr (s := univ) rfl (fun coin _ => partition coin)
  simp only [expect_add_distrib,Fintype.expect_const] at avg
  constructor
  · have repeated : (𝔼 coin, if one coin = some none then (1:ℝ) else 0) ≤
        repeatBound (key addr s.before base) s.before c.slack := by
      apply le_trans _ (repeat_mass (x := addr) base fresh room read c.slack)
      apply expect_le_expect
      intro coin _
      by_cases hit : one coin = some none
      · rw [ite_eq_left hit,ite_eq_left hit]
      · rw [ite_eq_right hit,ite_eq_right hit]
    have complement {a b u : ℝ} (sum : a + b = 1) (bound : b ≤ u) : 1 - u ≤ a := by linarith
    exact complement avg repeated
  · refine ⟨?_,noPair⟩
    unfold invalidRate invalid
    apply expect_congr rfl (g := fun _ => (0:ℝ)) _ |>.trans (Fintype.expect_const _)
    intro coin _
    change (if (one coin).join.any _ then (1:ℝ) else 0) = 0
    rw [noPair]
    rfl

end ProtogaLattice.Exec.IVC.CheckpointFixedRejection
