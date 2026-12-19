import ProtogaLattice.Proofs.History.Checkpoint.Deployed.ProposalLoss
import ProtogaLattice.Proofs.History.Checkpoint.Replay.RetryLimits

/-! # A single deployed replacement proposal on the reached final block -/

namespace ProtogaLattice.Exec.IVC.CheckpointSingleProposal

open AdaptiveFoldGame HistoryAdaptiveFork.ChosenFile CheckpointBlockChosen CheckpointBlockVisit
  CheckpointNestedBlock CheckpointBlockFamily CheckpointBlockExposure CheckpointPermutation
  CheckpointReachedPair CheckpointHistoryReplay CheckpointWordCredit CheckpointProposalLoss
  CheckpointDeployedCutoff CheckpointSiteLaw LaneCost Protocols.IVC RoK.SelectedCheckpoint Finset Fintype
  CheckpointCheckedStage CheckpointMissCount
open scoped BigOperators Classical
attribute [local instance] Circuit.fact_nonSquare_v1
local notation "world" => CheckpointDeployedWorld.world
local notation "Q" => Params.v1Modulus

theorem repeat_ceiling (b : Block) (h : List (Block × Block)) (space : 2*h.length ≤ Q^5)
    (pad : ℕ) (slack : 128 ≤ pad) : repeatBound b h pad ≤ 1/2^127 := by
  have bound := available_size b h
  have many : Q^5 ≤ 2*(available b h).card := by omega
  have pos : 0 < (available b h).card := by
    have : 0 < Q^5 := by decide
    omega
  have ratio : (Q:ℝ)^5 / (available b h).card ≤ 2 :=
    (div_le_iff₀ (by exact_mod_cast pos)).2 (by exact_mod_cast many)
  have bias : (1:ℝ)/2^pad ≤ 1/2^128 :=
    div_le_div_of_nonneg_left (by norm_num) (by positivity) (pow_le_pow_right₀ (by norm_num) slack)
  unfold repeatBound
  exact (add_le_add (mul_le_mul_of_nonneg_left ratio (by positivity)) bias).trans (by norm_num)

variable (setup : KeyInput) (c : Limits) (stage : Stage setup) (L : ℕ)
local notation "seed" => List.ofFn setup.seed
local notation "trial" => CheckpointPairOpening.program setup.app seed (submit setup stage) c.slack c.inner
local notation "P" => checkedTrace setup stage

noncomputable def cutoffRisk : ℝ :=
  𝔼 bits : c.Tape, if L < ((trial bits).trace world).length then (1:ℝ) else 0

theorem cutoff_risk : CheckpointDeployedMass.cutoffCorrection setup c stage L ≤
    cutoffRisk setup c stage L := by
  apply expect_le_expect
  intro bits _
  split
  next changed =>
    rw [ite_eq_left ((CheckpointCappedStage.changed_iff ..).mp changed).1]
    simp only [CheckpointDeployedMass.score]
    split <;> split <;> norm_num
  next => split <;> norm_num

variable (f : FoldClaim setup.lane.types)
local notation "addr" => finalAddress setup f

theorem one_trial (pending : fileOf setup (stateAt setup stage world).2 = some f)
    (accepted : f.Accepted setup.lane.scheme (setup.app.relation seed))
    (one : c.inner = 1) (slack : 128 ≤ c.slack)
    (space : 2 * ((P).trace (RoK.PermQuery.answer world)).length ≤ Q^5) :
    ∃ s, (RoK.SelectedCheckpoint.inspect (finalAddress setup f) (checkedTrace setup stage) []).run (RoK.PermQuery.answer world) = .found s ∧
      ∃ (agree : RoK.Agrees world s.before) (fresh : addr ∉ s.before.map Prod.fst)
        (room : s.before.length < Q^5),
      rate setup stage c L f ≤ siteRate setup c f s agree fresh room +
        invalidRate setup c f s agree fresh room + 1/2^127 + cutoffRisk setup c stage L := by
  have fits : ((P).trace (RoK.PermQuery.answer world)).length ≤ Q^5 := by omega
  obtain ⟨s,found,agree,fresh,room,loss⟩ := reached_bound setup stage f pending accepted c L fits
  refine ⟨s,found,agree,fresh,room,?_⟩
  obtain ⟨u,seen,_,_,short,_⟩ := CheckpointLiveMass.live setup stage f pending accepted
  cases (RoK.SelectedCheckpoint.Result.found.inj (found.symm.trans seen))
  have size : 2*s.before.length ≤ Q^5 := (Nat.mul_le_mul_left 2 short.le).trans space
  let b := key addr s.before (⟨world,agree⟩ : Completion s.before)
  have rep := repeat_ceiling b s.before size c.slack slack
  have credit := credit_le setup c f s agree fresh room
  simp only [creditLower,one,Retry.calls,mul_zero,add_zero,mul_one] at credit
  rw [rate_eq _ _ _ _ f pending accepted]
  linarith only [loss,credit,rep,cutoff_risk setup c stage L]

open HistoryChainSoundness

def SiteBudget : Prop :=
  2 * ((P).trace (RoK.PermQuery.answer world)).length ≤ Q^5 ∧
  ∀ s, (RoK.SelectedCheckpoint.inspect (finalAddress setup f) (checkedTrace setup stage) []).run (RoK.PermQuery.answer world) = .found s →
    ∀ (agree : RoK.Agrees world s.before) (fresh : addr ∉ s.before.map Prod.fst)
      (room : s.before.length < Q^5),
    siteRate setup c f s agree fresh room + invalidRate setup c f s agree fresh room +
      1/2^127 + cutoffRisk setup c stage L ≤ 1/2

theorem accepted_at {k : ℕ} (inv : Invariant k (stateAt setup stage world))
    (pending : fileOf setup (stateAt setup stage world).2 = some f) :
    f.Accepted setup.lane.scheme (setup.app.relation seed) := by
  have good := inv.2
  change (StageProjection.split (_, (stateAt setup stage world).2.2)).2 = some f at pending
  cases h : (stateAt setup stage world).2.2 with
  | done => rw [h] at pending; contradiction
  | fold i z0 zi ws row =>
    rw [h] at pending good
    cases Option.some.inj (show some row = some f from pending)
    exact good.2.2.2.2.1

def ReachedSites (attempts : ℕ → ℕ) : (d : ℕ) → Stage setup → Prop
  | 0, _ => True
  | d+1, current =>
    (∀ row, fileOf setup (stateAt setup current world).2 = some row →
      SiteBudget setup c current L row) ∧
    ∀ bits, ReachedSites attempts d (next setup current c L (attempts d) bits)

theorem attempt_bound (attempts : ℕ → ℕ) (one : c.inner = 1) (slack : 128 ≤ c.slack)
    (d : ℕ) (inv : Invariant 64 (stateAt setup stage world))
    (sites : ReachedSites setup c L attempts d stage) :
    AttemptBound setup (fun _ => c) (fun _ => L) attempts (1/2) d stage := by
  induction d generalizing stage with
  | zero => trivial
  | succ d ih =>
    rw [ReachedSites] at sites
    rw [AttemptBound]
    constructor
    · intro row pending
      obtain ⟨space,budget⟩ := sites.1 row pending
      have valid := accepted_at setup stage row inv pending
      obtain ⟨s,found,agree,fresh,room,bound⟩ := one_trial setup c stage L row pending valid one slack space
      exact bound.trans (budget s found agree fresh room)
    · intro bits
      exact ih _ (safe_step setup stage c L 64 _ bits inv) (sites.2 bits)

end ProtogaLattice.Exec.IVC.CheckpointSingleProposal
