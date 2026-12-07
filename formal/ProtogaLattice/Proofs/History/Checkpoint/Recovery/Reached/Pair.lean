import ProtogaLattice.Proofs.History.Checkpoint.Physical.Packet
import ProtogaLattice.Proofs.History.Checkpoint.Replay.Pair.Yield

/-! # A two-report opening for the pending file of an oracle-dependent history record -/

namespace ProtogaLattice.Exec.IVC.CheckpointReachedPair
open AdaptiveFoldGame HistoryAdaptiveFork.ChosenFile HistoryCheckpointBytes CheckpointPermutation
  CheckpointBlockChosen CheckpointBlockExposure CheckpointBlockLeaf CheckpointBlockYield CheckpointBlockWork
  CheckpointNestedBlock CheckpointPhysicalPair AdaptiveChildStage LaneCost Protocols.IVC OracleComp OracleSpec Finset Fintype
open scoped BigOperators
variable (setup : KeyInput)
local notation "seed" => List.ofFn setup.seed
abbrev State := StageProjection.Result (ComputedRecursiveUpdate.T setup.app seed)
abbrev Stage := OracleComp Mixed (State setup)

def packet (stage : Stage setup) : CheckpointPhysicalPacket.Packet :=
  (fun s => AdaptiveFoldProjection.packet ⟨setup,s⟩) <$> stage

abbrev submit (stage : Stage setup) := CheckpointPhysicalPacket.producer setup (packet setup stage)
noncomputable def stateAt (stage : Stage setup) (p : World) : Record :=
  ⟨setup,evalWithAnswerFn (answers p) (simulateQ (lower setup.app seed) stage)⟩

theorem emits (stage : Stage setup) (p : World) :
    evalWithAnswerFn (answers p) (simulateQ (lower setup.app seed) (packet setup stage)) =
      AdaptiveFoldProjection.packet (stateAt setup stage p) := by
  simp only [packet,stateAt,(mixed setup.app seed p _).1,evalWithAnswerFn_map]

noncomputable def answer (stage : Stage setup) (slack n : ℕ) (inner : Retry.Tape (Coin slack) n) (p : World) :
    Opening (2^19) :=
  (((CheckpointPhysicalPair.run setup.app seed (submit setup stage) slack n inner p).1).map Prod.snd).getD (.inl (fun _ => 0,fun _ => 0))

def Miss (stage : Stage setup) (slack n : ℕ) (inner : Retry.Tape (Coin slack) n) (p : World) : Prop :=
  ∃ f, (StageProjection.split (stateAt setup stage p).2).2 = some f ∧
    checkedUnder setup.app seed (LaneReplyFork.withOracle (setup.app.lane seed).xof (leafOracle setup.app seed p)) f f.witness ∧
    ¬f.Extracted (setup.app.relation seed) (answer setup stage slack n inner p)

theorem success_opens (stage : Stage setup) (slack n : ℕ) (inner : Retry.Tape (Coin slack) n) (p : World)
    (good : Succeeded setup.app seed (submit setup stage) slack n inner p) :
    ¬Miss setup stage slack n inner p := by
  obtain ⟨row,o,checked,hit,opened⟩ := good
  obtain ⟨same,_⟩ := CheckpointPhysicalPacket.selected (stateAt setup stage p) (packet setup stage) p
    (emits setup stage p) row checked
  rintro ⟨f,pending,_,failed⟩
  obtain rfl : f = row.1 := Option.some.inj (pending.symm.trans same)
  exact failed (by simpa only [answer,hit,Option.map_some,Option.getD_some] using opened)

open scoped Classical in
theorem loss (stage : Stage setup) (slack n : ℕ) (inner : Retry.Tape (Coin slack) n) (p : World) :
    (if Miss setup stage slack n inner p then (1:ℝ) else 0) ≤ accepted setup.app seed (submit setup stage) p -
      (if Succeeded setup.app seed (submit setup stage) slack n inner p then 1 else 0) := by
  have yes := CheckpointPhysicalPacket.accepted_iff (stateAt setup stage p) (packet setup stage) p (emits setup stage p)
  by_cases ok : Succeeded setup.app seed (submit setup stage) slack n inner p
  · obtain ⟨row,o,checked,_,_⟩ := (show Succeeded setup.app seed (submit setup stage) slack n inner p from ok)
    have acc := (accepted_original setup.app seed (submit setup stage) p).2
      ⟨row,(verified_row setup.app seed p _ row).1 checked⟩
    simp only [ite_eq_right (success_opens setup stage slack n inner p ok),ite_eq_left ok,acc,sub_self,le_refl]
  · rw [ite_eq_right ok,sub_zero]
    split
    next bad =>
      obtain ⟨f,pend,valid,_⟩ := bad
      exact (yes.mpr ⟨f,pend,valid⟩).ge
    next => unfold accepted; split <;> norm_num

open scoped Classical in
theorem mean_miss (stage : Stage setup) (N n m k u z cap slack : ℕ)
    (budget : MixedBound (CheckpointPermutation.guard setup.app seed (verified setup.app seed (submit setup stage))) N)
    (room : N < Params.v1Modulus^5) :
    (𝔼 p : World, 𝔼 inner, if Miss setup stage slack n inner p then (1:ℝ) else 0) ≤
      CheckpointPhysicalYield.totalLoss N n m k u z cap slack +
      𝔼 p, 𝔼 inner, 𝔼 middle, 𝔼 sigma, 𝔼 lambda, 𝔼 rounds, 𝔼 bits,
        if FoundBreak setup.app seed (submit setup stage) slack n m k u z cap inner middle sigma lambda rounds bits p
        then (1:ℝ) else 0 := by
  classical
  have gap := expect_le_expect (s := univ) fun p _ => expect_le_expect (s := univ) fun inner _ =>
    loss setup stage slack n inner p
  simp_rw [expect_sub_distrib,Fintype.expect_const] at gap
  have recovery := CheckpointPairYield.from_original setup.app seed (submit setup stage) N n m k u z cap slack budget room
  linarith only [gap,recovery]

end ProtogaLattice.Exec.IVC.CheckpointReachedPair
