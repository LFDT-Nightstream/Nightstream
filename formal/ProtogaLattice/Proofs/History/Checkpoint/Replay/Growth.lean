import ProtogaLattice.Proofs.History.Checkpoint.Replay.SingleProposal

/-! # Repeated prefix evaluation in the capped predecessor search -/

namespace ProtogaLattice.Exec.IVC.CheckpointReplayGrowth
open AdaptiveFoldGame HistoryAdaptiveFork.ChosenFile CheckpointBlockChosen CheckpointBlockExposure
  CheckpointPermutation CheckpointBlockWork CheckpointReachedPair CheckpointReachedPath
  CheckpointHistoryReplay CheckpointWordCredit CheckpointCheckedStage LaneCost
  OracleComp OracleSpec Protocols.IVC Finset Fintype
local notation "world" => CheckpointDeployedWorld.world
local notation "reply" => RoK.PermQuery.answer world

theorem cutoff_length {V : Type} (p : Block → Block) (L : ℕ) (a : RoK.OracleComp Block Block (Option V)) :
    ((CheckpointPairFuel.cutoff L a).trace p).length = min L (a.trace p).length := by
  induction L generalizing a with
  | zero => cases a <;> simp [CheckpointPairFuel.cutoff,RoK.OracleComp.trace]
  | succ L ih =>
    cases a with
    | pure => simp [CheckpointPairFuel.cutoff,RoK.OracleComp.trace]
    | query x k =>
      simp only [CheckpointPairFuel.cutoff,RoK.OracleComp.trace,List.length_cons,ih]
      omega

variable (k : KeyInput)
local notation "seed" => List.ofFn k.seed
local notation "lowered" => simulateQ (lower k.app seed)

noncomputable def cost {α : Type} (a : OracleComp Mixed α) :=
  ((forward (lowered a)).trace reply).length

theorem bind_cost {α β : Type} (a : OracleComp Mixed α) (b : α → OracleComp Mixed β) :
    cost k (a >>= b) = cost k a + cost k (b (evalWithAnswerFn (answers world) (lowered a))) := by
  rw [cost,simulateQ_bind,forward_bind,RoK.OracleComp.trace_bind,List.length_append,forward_run]
  rfl

theorem map_cost {α β : Type} (f : α → β) (a : OracleComp Mixed α) : cost k (f <$> a) = cost k a := by
  rw [cost,simulateQ_map,forward_map,RoK.OracleComp.trace_map]
  rfl

theorem embed_cost {α : Type} (a : RoK.OracleComp Block Block α) :
    cost k (embed a) = (a.trace world).length := by
  induction a with
  | pure => rfl
  | query t next ih =>
    change cost k (_ >>= _) = _
    rw [bind_cost]
    exact (Nat.add_comm 1 _).trans (congrArg Nat.succ (ih (world t)))

variable (stage : Stage k) (c : Limits) (L : ℕ)
local notation "P" => checkedTrace k stage
local notation "trial" => CheckpointPairOpening.program k.app seed (submit k stage) c.slack c.inner

theorem checked_cost : cost k stage ≤ ((P).trace reply).length := by
  change cost k stage ≤ cost k (CheckpointPermutation.guard k.app seed (verified k.app seed (submit k stage)))
  unfold CheckpointPermutation.guard CheckpointBlockExposure.verified
  rw [bind_cost,bind_cost]
  unfold submit CheckpointPhysicalPacket.producer packet
  rw [map_cost,map_cost]
  omega

theorem trial_cost (b : c.Tape) : ((P).trace reply).length ≤ ((trial b).trace world).length := by
  rw [CheckpointPairOpening.trace,CheckpointPairProgram.run]
  rw [RoK.OracleComp.trace_bind,List.length_append,
    (CheckpointPairOracle.lower_law world (CheckpointPairOracle.of_lowered _)).2]
  exact Nat.le_add_right _ _

variable (f : FoldClaim k.lane.types)

theorem next_cost (row : fileOf k (stateAt k stage world).2 = some f) (n : ℕ) (t : Retry.Tape c.Tape (n+1)) :
    cost k stage + min L (cost k stage) ≤ cost k (CheckpointCheckedStage.next k stage c L (n+1) t) := by
  rcases t with ⟨b,rest⟩
  unfold CheckpointCheckedStage.next
  rw [bind_cost,map_cost,embed_cost]
  apply Nat.add_le_add_left
  change _ ≤ ((selected k stage c L (n+1) (b,rest) (stateAt k stage world).2).trace world).length
  unfold CheckpointCheckedStage.selected
  rw [row]
  dsimp only
  rw [CheckpointPairOracle.first,RoK.OracleComp.trace_bind,List.length_append,CheckpointCheckedStage.probe,
    RoK.OracleComp.trace_map,cutoff_length]
  exact (min_le_min le_rfl ((checked_cost k stage).trans (trial_cost k stage c b))).trans
    (Nat.le_add_right _ _)

theorem exhausted (row : fileOf k (stateAt k stage world).2 = some f) (nonzero : f.fresh.1 ≠ 0)
    (over : L < ((P).trace reply).length) (n : ℕ) :
    CheckpointCheckedStage.loss k stage c L n = 1 := by
  have full : rate k stage c L f = 1 := by
    rw [rate,Retry.rejects,← Fintype.expect_const (ι := c.Tape) (1:ℝ)]
    apply expect_congr rfl
    intro b _
    have cut := CheckpointCappedStage.exhausted world L (trial b) (over.trans_le (trial_cost k stage c b))
    split
    next yes =>
      have valid := (check_iff k f _).mp yes
      rw [CheckpointCappedStage.answer,cut] at valid
      exact False.elim (CheckpointFixedRow.zero_invalid k.app seed f nonzero valid)
    next => exact Fintype.expect_const _
  rw [CheckpointCheckedStage.loss,row]
  simp [full]

open CheckpointCheckedHistory
local notation "coins" => CheckpointCheckedHistory.Coins (fun _ => c) (fun _ => 7)
local notation "run" => CheckpointCheckedHistory.finish k (fun _ => c) (fun _ => L) (fun _ => 7)

def PendingPath : (d : ℕ) → Stage k → coins d → Prop
  | 0, _, _ => True
  | d+1, a, (b,t) =>
    (fileOf k (stateAt k a world).2).isSome ∧
      PendingPath d (CheckpointCheckedStage.next k a c L 7 b) t

theorem growth (d : ℕ) (bits : coins d) (path : PendingPath k c L d stage bits) :
    min (L+1) (2^d * cost k stage) ≤ cost k (run d stage bits) := by
  induction d generalizing stage with
  | zero => simp [CheckpointCheckedHistory.finish]
  | succ d ih =>
    obtain ⟨b,t⟩ := bits
    rw [PendingPath] at path
    obtain ⟨g,row⟩ := Option.isSome_iff_exists.mp path.1
    have step : cost k stage + min L (cost k stage) ≤ cost k (CheckpointCheckedStage.next k stage c L 7 b) :=
      next_cost k stage c L g row 6 b
    rw [CheckpointCheckedHistory.finish,pow_succ,mul_assoc]
    apply le_trans _ (ih _ t path.2)
    by_cases small : cost k stage ≤ L
    · rw [min_eq_right small] at step
      exact min_le_min le_rfl (Nat.mul_le_mul_left _ (by omega))
    · have big : L+1 ≤ cost k (CheckpointCheckedStage.next k stage c L 7 b) := by omega
      exact le_min (min_le_left _ _) ((min_le_left _ _).trans
        (big.trans (Nat.le_mul_of_pos_left _ (by positivity))))

end ProtogaLattice.Exec.IVC.CheckpointReplayGrowth
