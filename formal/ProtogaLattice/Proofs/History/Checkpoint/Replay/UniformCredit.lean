import ProtogaLattice.Proofs.History.Checkpoint.Sampling.UniformWords
import ProtogaLattice.Proofs.History.Checkpoint.Replay.SingleProposal

/-! # Checked predecessor recovery from uniform replacement words -/

namespace ProtogaLattice.Exec.IVC.CheckpointUniformWords
open AdaptiveFoldGame HistoryAdaptiveFork.ChosenFile CheckpointBlockChosen CheckpointBlockVisit
  CheckpointNestedBlock CheckpointBlockExposure CheckpointPermutation CheckpointReachedPair
  CheckpointHistoryReplay CheckpointWordCredit CheckpointSiteLaw LaneCost Protocols.IVC
  RoK.SelectedCheckpoint Finset Fintype CheckpointCheckedStage CheckpointSingleProposal
open scoped BigOperators Classical
attribute [local instance] Circuit.fact_nonSquare_v1
local notation "world" => CheckpointDeployedWorld.world
local notation "Q" => Params.v1Modulus

variable (setup : KeyInput) (c : Limits) (stage : Stage setup) (L : ℕ)
  (f : FoldClaim setup.lane.types)
local notation "addr" => finalAddress setup f
local notation "seed" => List.ofFn setup.seed
local notation "P" => checkedTrace setup stage

section
variable (s : Site Block (Option (Row setup.app (List.ofFn setup.seed))))
  (agree : RoK.Agrees CheckpointDeployedWorld.world s.before)
local notation "base" => (Subtype.mk world agree : Completion s.before)
local notation "reader" => report setup.app seed addr s.next s.before

noncomputable def uniformHit : ℝ :=
  𝔼 y, if useful setup f (probe addr base reader y) then (1:ℝ) else 0

theorem credit_gap (fresh : addr ∉ s.before.map Prod.fst) (room : s.before.length < Q^5)
    (one : c.inner = 1) :
    |openingCredit setup f c s agree fresh room - uniformHit setup f s agree| ≤
      1/2^c.slack + s.before.length / (Q:ℝ)^5 := by
  let b := key addr s.before base
  let usable := fun y => useful setup f (fromWord base fresh room reader y)
  let extra := padding b s.before c.slack
  have count := CheckpointCoinWeight.draw_mass b s.before room extra usable
  conv_rhs at count => rw [width_eq b s.before room c.slack]
  have eq : (𝔼 bits, if useful setup f (proposal base fresh room reader c.slack bits)
      then (1:ℝ) else 0) = openingCredit setup f c s agree fresh room := by
    simp only [openingCredit,one,Retry.calls,mul_zero,add_zero,mul_one]
    exact count
  rw [← eq]
  exact transfer addr base reader fresh room c.slack (fun out => if useful setup f out then 1 else 0)
    (fun _ => by split <;> norm_num) (fun _ => by split <;> norm_num)

end

noncomputable def missBound : ℝ :=
  if ((P).trace (RoK.PermQuery.answer world)).length ≤ Q^5 then
    match (RoK.SelectedCheckpoint.inspect addr (P) []).run (RoK.PermQuery.answer world) with
    | .found s =>
      if agree : RoK.Agrees world s.before then
        min 1 (1 - uniformHit setup f s agree + (1/2^c.slack + s.before.length / (Q:ℝ)^5) +
          cutoffRisk setup c stage L)
      else 1
    | _ => 1
  else 1

theorem attempt_le (one : c.inner = 1)
    (pending : fileOf setup (stateAt setup stage world).2 = some f)
    (accepted : f.Accepted setup.lane.scheme (setup.app.relation seed)) :
    rate setup stage c L f ≤ missBound setup c stage L f := by
  have unit : rate setup stage c L f ≤ 1 :=
    expect_le univ_nonempty fun _ _ => by split <;> norm_num
  unfold missBound
  split
  next space =>
    obtain ⟨s,found,agree,fresh,room,loss⟩ := reached_bound setup stage f pending accepted c L space
    rw [found]
    dsimp only
    rw [dite_eq_left agree]
    refine le_min unit ?_
    have gap := (abs_le.mp (credit_gap setup c f s agree fresh room one)).1
    rw [rate_eq _ _ _ _ f pending accepted]
    linarith only [loss,gap,cutoff_risk setup c stage L]
  next => exact unit

theorem sampling_budget (n : ℕ) (short : n ≤ 2^109) :
    448 * ((1:ℝ)/2^128 + n / (Q:ℝ)^5) ≤ 1/2^119 := by
  have cap : (n:ℝ) ≤ 2^109 := by exact_mod_cast short
  calc
    _ ≤ 448 * ((1:ℝ)/2^128 + 2^109 / (Q:ℝ)^5) := by gcongr
    _ ≤ _ := by norm_num [Params.v1Modulus]

end ProtogaLattice.Exec.IVC.CheckpointUniformWords
