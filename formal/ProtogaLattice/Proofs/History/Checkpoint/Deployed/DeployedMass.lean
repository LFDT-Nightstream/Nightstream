import ProtogaLattice.Proofs.History.Checkpoint.Limits.Capped.History
import ProtogaLattice.Proofs.History.Checkpoint.Sampling.FixedMass

/-! # Reached-file recovery under the particular deployed permutation -/

namespace ProtogaLattice.Exec.IVC.CheckpointDeployedMass
open AdaptiveFoldGame HistoryAdaptiveFork.ChosenFile HistoryCheckpointBytes CheckpointBlockLeaf
  CheckpointBlockChosen CheckpointHistoryReplay CheckpointReachedPair CheckpointFixedMass
  LaneCost Protocols.IVC AdaptiveChildStage Finset Fintype
open scoped BigOperators Classical
attribute [local instance] Circuit.fact_nonSquare_v1
variable (setup : KeyInput)
local notation "seed" => List.ofFn setup.seed
local notation "pinned" => CheckpointDeployedWorld.world

noncomputable def score (stage : Stage setup) (out : Option (OpeningReport setup.app seed)) : ℝ :=
  let o := (out.map Prod.snd).getD (.inl (fun _ => 0,fun _ => 0))
  if ∃ f, (StageProjection.split (stateAt setup stage pinned).2).2 = some f ∧
    checkedUnder setup.app seed (LaneReplyFork.withOracle setup.lane.xof (leafOracle setup.app seed pinned)) f f.witness ∧
    ¬f.Extracted (setup.app.relation seed) o then 1 else 0

variable (c : Limits) (stage : Stage setup)
local notation "program" => CheckpointPairOpening.program setup.app seed (submit setup stage) c.slack c.inner

noncomputable def cutoffCorrection (L : ℕ) : ℝ :=
  𝔼 bits : c.Tape, if CheckpointCappedStage.changed setup c stage L bits pinned then
    score setup stage none - score setup stage ((program bits).run pinned) else 0

noncomputable def stageMass (L : ℕ) : ℝ :=
  value setup.app seed (submit setup stage) c.slack c.inner pinned (score setup stage) +
    cutoffCorrection setup c stage L

theorem stage_exact (L : ℕ) :
    (𝔼 bits : c.Tape, if CheckpointCappedStage.Miss setup c stage L bits pinned then (1:ℝ) else 0) =
      stageMass setup c stage L := by
  unfold stageMass
  rw [←exact_score,cutoffCorrection,←expect_add_distrib]
  apply expect_congr rfl
  intro bits _
  let P := program bits
  let cut := (CheckpointPairFuel.cutoff L P).run pinned
  have point : (if CheckpointCappedStage.Miss setup c stage L bits pinned then (1:ℝ) else 0) = score setup stage cut := by
    unfold score
    by_cases ok : CheckpointCappedStage.Miss setup c stage L bits pinned
    · exact (ite_eq_left ok).trans (ite_eq_left ok).symm
    · exact (ite_eq_right ok).trans (ite_eq_right ok).symm
  rw [point]
  change score setup stage cut = score setup stage (P.run pinned) + _
  by_cases diff : CheckpointCappedStage.changed setup c stage L bits pinned
  · rw [ite_eq_left diff]
    have spent := ((CheckpointCappedStage.changed_iff setup c stage L bits pinned).1 diff).1
    have empty : cut = none := CheckpointCappedStage.exhausted pinned L P spent
    rw [empty]
    ring
  · rw [ite_eq_right diff,add_zero]
    exact congrArg (score setup stage) (Classical.not_not.mp diff)

variable (schedule : ℕ → Limits) (cutoff : ℕ → ℕ)

noncomputable def mass : (d : ℕ) → Stage setup → ℝ
  | 0,_ => 0
  | d+1,current => stageMass setup (schedule d) current (cutoff d) +
    𝔼 bits, if CheckpointCappedStage.Miss setup (schedule d) current (cutoff d) bits pinned then 0 else
      mass d (CheckpointCappedStage.next setup (schedule d) current (cutoff d) bits)

theorem reached_exact (d : ℕ) (current : Stage setup) :
    (𝔼 tape : Tapes schedule d, if CheckpointCappedHistory.occurs setup schedule cutoff
      (CheckpointCappedHistory.missed setup) d current tape pinned then (1:ℝ) else 0) =
      mass setup schedule cutoff d current := by
  induction d generalizing current with
  | zero => simp [CheckpointCappedHistory.occurs,mass]
  | succ d ih =>
    rw [CheckpointHistoryLoss.tape_split schedule,mass,←stage_exact,←expect_add_distrib]
    apply expect_congr rfl
    intro b _
    let next := CheckpointCappedStage.next setup (schedule d) current (cutoff d) b
    by_cases here : CheckpointCappedStage.Miss setup (schedule d) current (cutoff d) b pinned
    · have hit (r : Tapes schedule d) : CheckpointCappedHistory.occurs setup schedule cutoff
          (CheckpointCappedHistory.missed setup) (d+1) current (b,r) pinned := Or.inl here
      simp [here,hit]
    · have later (r : Tapes schedule d) :
          CheckpointCappedHistory.occurs setup schedule cutoff (CheckpointCappedHistory.missed setup)
            (d+1) current (b,r) pinned ↔ CheckpointCappedHistory.occurs setup schedule cutoff
              (CheckpointCappedHistory.missed setup) d next r pinned := or_iff_right here
      simp_rw [later]
      simpa [here,next] using ih next

def ValidTerminal (A : CheckpointClearHistory.Producer setup) (bits : Tapes schedule 64) : Prop :=
  let claim := CheckpointClearHistory.original setup A pinned
  let final := stateAt setup (CheckpointCappedHistory.finish setup schedule cutoff 64
    (CheckpointClearHistory.start setup A) bits) pinned
  ∃ result, final.2.2 = .done result ∧ Reached setup.app seed claim (.done result) ∧
    result.Valid setup.lane.scheme (setup.app.relation seed) claim

theorem failure (A : CheckpointClearHistory.Producer setup)
    (accepted : clearAccepts setup.app seed (CheckpointClearHistory.original setup A pinned)) :
    (𝔼 bits, if ValidTerminal setup schedule cutoff A bits then (0:ℝ) else 1) ≤
      mass setup schedule cutoff 64 (CheckpointClearHistory.start setup A) := by
  rw [←reached_exact]
  apply expect_le_expect
  intro bits _
  by_cases valid : ValidTerminal setup schedule cutoff A bits
  · rw [ite_eq_left valid]
    split <;> norm_num
  · have hit : CheckpointCappedHistory.occurs setup schedule cutoff (CheckpointCappedHistory.missed setup)
        64 (CheckpointClearHistory.start setup A) bits pinned := by
      by_contra missed
      exact valid (CheckpointCappedHistory.deployed setup schedule cutoff A bits accepted missed)
    rw [ite_eq_right valid,ite_eq_left hit]

end ProtogaLattice.Exec.IVC.CheckpointDeployedMass
