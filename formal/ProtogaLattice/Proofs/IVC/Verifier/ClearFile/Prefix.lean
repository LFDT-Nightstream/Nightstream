import ProtogaLattice.Proofs.History.Checkpoint.Replay.Growth
import ProtogaLattice.Proofs.IVC.Verifier.ClearFile.Average

/-! # Prefix length and sampler bias through 64 capped replay stages -/

namespace ProtogaLattice.Exec.IVC.AdaptiveFoldGame.Kind14Work
open Protocols.IVC Kind14History CheckpointHistoryReplay CheckpointChosenApplication
  CheckpointBlockWork CheckpointVerifierBudget CheckpointReachedPair CheckpointPermutation
  CheckpointCheckedHistory CheckpointWordCredit CheckpointUniformWords LaneCost Finset
attribute [local instance] Circuit.fact_nonSquare_v1
local notation "pinned" => CheckpointDeployedWorld.world
local notation "Q" => Params.v1Modulus

variable (w : ℕ) (k : KeyInput) (raw : Raw) (v : Kind14Arguments.Arguments)
local notation "seed" => List.ofFn k.seed
local notation "producer" => CheckpointClearFileProducer.producer k (replay (capped w raw) v)

theorem row_price : rowCost k.app seed = 1989 := by rfl

noncomputable def afterBatches (d : ℕ) (bits : CheckpointCheckedHistory.Coins (fun _ => single) (fun _ => 7) d) : Stage k :=
  CheckpointCheckedHistory.finish k (fun _ => single) (fun _ => w) (fun _ => 7) d (CheckpointClearHistory.start k producer) bits

theorem checked_prefix (d : ℕ) (bits : CheckpointCheckedHistory.Coins (fun _ => single) (fun _ => 7) d) :
    ((checkedTrace k (afterBatches w k raw v d bits)).trace (RoK.PermQuery.answer pinned)).length ≤
      w + d * (7*w) + 69615 := by
  have start := CheckpointClearHistory.start_budget k producer w
    (CheckpointClearFileProducer.budget k _ w (replay_bound _ v w (capped_bound w raw)))
  have bound := CheckpointCheckedHistory.calls k (fun _ => single) (fun _ => w) (fun _ => 7) d _ w start bits
  have cost := CheckpointReachedBudget.checked k _ _ bound
  have trace := trace_bound (RoK.PermQuery.answer pinned) (mixed_bound k.app seed _ _ cost)
  rw [row_price] at trace
  exact trace.trans (by simp)

variable (d : ℕ) (bits : CheckpointCheckedHistory.Coins (fun _ => single) (fun _ => 7) d)
local notation "current" => afterBatches w k raw v d bits
local notation "P" => checkedTrace k current

theorem short_trace (work : w ≤ 2^100) (depth : d ≤ 64) :
    ((P).trace (RoK.PermQuery.answer pinned)).length ≤ 2^109 := by
  apply (checked_prefix w k raw v d bits).trans
  calc
    _ ≤ 2^100 + 64 * (7*2^100) + 69615 := Nat.add_le_add_right
      (Nat.add_le_add work (Nat.mul_le_mul depth (Nat.mul_le_mul_left 7 work))) _
    _ ≤ _ := by decide

theorem reached_credit (work : w ≤ 2^100) (depth : d ≤ 64) (f : FoldClaim k.lane.types)
    (pending : CheckpointCheckedStage.fileOf k (stateAt k current pinned).2 = some f)
    (accepted : f.Accepted k.lane.scheme (k.app.relation seed)) :
    ∃ s, (RoK.SelectedCheckpoint.inspect (finalAddress k f) (checkedTrace k current) []).run
        (RoK.PermQuery.answer pinned) = .found s ∧
      ∃ (agree : RoK.Agrees pinned s.before) (fresh : finalAddress k f ∉ s.before.map Prod.fst)
        (room : s.before.length < Q^5),
      448 * |openingCredit k f single s agree fresh room - uniformHit k f s agree| ≤ 1/2^119 := by
  obtain ⟨s,found,agree,fresh,short,_⟩ := CheckpointLiveMass.live k current f pending accepted
  have size := short.trans_le (short_trace w k raw v d bits work depth)
  have room : s.before.length < Q^5 := size.trans (by decide)
  refine ⟨s,found,agree,fresh,room,?_⟩
  have gap := credit_gap k single f s agree fresh room rfl
  exact (mul_le_mul_of_nonneg_left gap (by norm_num : (0:ℝ) ≤ 448)).trans
    (sampling_budget _ size.le)

open CheckpointReplayGrowth

noncomputable def firstStage := CheckpointClearHistory.start k producer

theorem start_cost : cost k (firstStage w k raw v) = min w (raw.trace pinned).length := by
  unfold firstStage CheckpointClearHistory.start CheckpointClearFileProducer.producer replay
  erw [map_cost,map_cost,map_cost]
  change cost k (CheckpointReachedPath.embed (capped w raw)) = _
  rw [embed_cost,capped,RoK.OracleComp.trace_map,cutoff_length,RoK.OracleComp.trace_map]

theorem cutoff_obstruction (path : PendingPath k single w d (firstStage w k raw v) bits)
    (over : w < 2^d * min w (raw.trace pinned).length) (f : FoldClaim k.lane.types)
    (pending : CheckpointCheckedStage.fileOf k (stateAt k current pinned).2 = some f)
    (nonzero : f.fresh.1 ≠ 0) :
    CheckpointCheckedStage.loss k current single w 7 = 1 := by
  have spent := growth k (firstStage w k raw v) single w d bits path
  rw [start_cost] at spent
  have long : w < cost k current := (lt_min (Nat.lt_succ_self w) over).trans_le spent
  exact exhausted k current single w f pending nonzero (long.trans_le (checked_cost ..)) 7

end ProtogaLattice.Exec.IVC.AdaptiveFoldGame.Kind14Work
