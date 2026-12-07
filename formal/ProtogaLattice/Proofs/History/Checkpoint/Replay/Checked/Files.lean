import ProtogaLattice.Proofs.History.Checkpoint.Replay.MissCount
import ProtogaLattice.Proofs.History.Recovery.RetryProgram
import ProtogaLattice.Proofs.History.Checkpoint.Recovery.Clear.FileProducer

/-! # Primitive evidence from checked retries over all folds of a kind-14 file -/

namespace ProtogaLattice.Exec.IVC.CheckpointCheckedFiles
open Protocols.IVC AdaptiveFoldGame LaneCost CheckpointHistoryReplay CheckpointBlockWork CheckpointPermutation
  CheckpointVerifierBudget CheckpointReachedPath CheckpointBlockLeaf OracleComp OracleSpec Finset
attribute [local instance] Circuit.fact_nonSquare_v1
open scoped BigOperators Classical
variable (key : KeyInput)
local notation "seed" => List.ofFn key.seed
local notation "world" => CheckpointDeployedWorld.world
local notation "Result" => Option (SpongePair ⊕ key.lane.types.Break)

def evidence : Option (Extraction key.lane.types) → Kind14RetryProgram.Program Result
  | some (.collision x y) =>
    (fun pair => some (.inl (if pair.left = pair.right then
      ⟨.accumulator,Circuit.laneAccElems 2 x.running,Circuit.laneAccElems 2 y.running⟩ else pair))) <$>
      Kind14RetryProgram.collision key x y
  | some (.broken b) => pure (some (.inr b))
  | _ => pure none

theorem evidence_calls (v : Option (Extraction key.lane.types)) : (evidence key v).QueryBound 330 := by
  cases v with
  | none => exact .pure _ _
  | some e =>
    cases e with
    | history => exact .pure _ _
    | broken => exact .pure _ _
    | collision x y => exact (Kind14RetryProgram.collision_calls key x y).map

theorem evidence_value (x y : HashInput key.lane.types) :
    (evidence key (some (.collision x y))).run world = some (.inl (spongePair key.lane x y)) := by
  rw [evidence,RoK.OracleComp.run_map,Kind14RetryProgram.collision_value]; rfl

theorem terminal_wins (c : Claim key.lane.types key.lane.types.RunningWitness) (e : Extraction key.lane.types)
    (valid : e.Valid key.lane.scheme (key.app.relation seed) c) (safe : counterSafe (.done e))
    (absent : ∀ ws, ¬(Extraction.history ws).Valid key.lane.scheme (key.app.relation seed) c) :
    CheckpointClearFileProducer.wins key ((evidence key (some e)).run world) := by
  cases e with
  | broken b => exact valid
  | collision x y => rw [evidence_value]; exact spongePair_wins key.lane rfl rfl rfl rfl x y safe.1 safe.2 valid.1 valid.2
  | history ws => exact (absent ws valid).elim

variable (A : OracleComp Mixed CheckpointClearFileProducer.Arguments) (schedule : ℕ → Limits) (cap attempts : ℕ → ℕ)
local notation "P" => CheckpointClearFileProducer.producer key A
local notation "args" => CheckpointClearFileProducer.original key A
local notation "extract" => CheckpointCheckedHistory.run key schedule cap attempts P
local notation "coins" => CheckpointCheckedHistory.Coins schedule attempts 64

noncomputable def report (t : coins) := extract t >>= fun out => embed (evidence key out)

attribute [local irreducible] CheckpointCheckedHistory.run CheckpointClearFileProducer.producer in
theorem calls (S : ℕ) (budget : MixedBound A S) (t : coins) :
    MixedBound (report key A schedule cap attempts t) ((S + ∑ j ∈ range 64, attempts j * cap j) + 330) := by
  apply appendBudget (CheckpointCheckedHistory.run_calls key schedule cap attempts P S (CheckpointClearFileProducer.budget key A S budget) t)
  exact fun v => CheckpointPairFuel.embed_bound (evidence_calls key v)

local notation "runAt" => fun prog => evalWithAnswerFn (answers world) (simulateQ (lower key.app seed) prog)

theorem reported (t : coins) :
    runAt (report key A schedule cap attempts t) = (evidence key (runAt (extract t))).run world := by
  dsimp only
  rw [(mixed key.app seed world _).1,report,evalWithAnswerFn_bind,embed_run,(mixed key.app seed world _).1]

theorem false_file_outcome :
    let submitted := args
    Kind14Verifier.verifyV1 key submitted.steps submitted.start submitted.finish submitted.file = some () →
    ¬Kind14Work.hasRun (CheckpointClearFileProducer.submission key.app submitted) key.seed →
    1 ≤ (𝔼 t : coins, if (runAt (extract t)).isNone then (1:ℝ) else 0) +
      𝔼 t : coins, if CheckpointClearFileProducer.wins key (runAt (report key A schedule cap attempts t)) then (1:ℝ) else 0 := by
  intro submitted ok absent
  have root := CheckpointClearFileProducer.original_claim key A
  have accepted := root.symm ▸ CheckpointClearFileProducer.accepted key args ok
  rw [←expect_add_distrib,←Fintype.expect_const (ι := coins) (1:ℝ)]
  apply expect_le_expect
  intro t _
  rw [reported]
  cases hit : runAt (extract t) with
  | none => simp only [Option.isNone_none,ite_true,Fintype.expect_const]; split <;> norm_num
  | some e =>
    obtain ⟨valid,safe⟩ := CheckpointCheckedHistory.returned key schedule cap attempts P accepted t e hit
    rw [root] at valid
    have won : CheckpointClearFileProducer.wins key ((evidence key (some e)).run world) := by
      apply terminal_wins key _ e valid safe
      rintro ws ⟨len,steps,last⟩
      obtain ⟨count,start,finish⟩ := CheckpointClearFileProducer.endpoints key args ok
      exact absent ⟨ws,_,start,len.trans count,steps,(congrArg List.ofFn last).trans finish⟩
    simp [won]

theorem false_file :
    let submitted := args
    Kind14Verifier.verifyV1 key submitted.steps submitted.start submitted.finish submitted.file = some () →
    ¬Kind14Work.hasRun (CheckpointClearFileProducer.submission key.app submitted) key.seed →
    1 ≤ CheckpointCheckedHistory.mass key schedule cap attempts 64 (CheckpointClearHistory.start key P) +
      𝔼 t : coins, if CheckpointClearFileProducer.wins key (runAt (report key A schedule cap attempts t)) then (1:ℝ) else 0 := by
  intro submitted ok absent
  have root := CheckpointClearFileProducer.original_claim key A
  have accepted := root.symm ▸ CheckpointClearFileProducer.accepted key args ok
  exact (false_file_outcome key A schedule cap attempts ok absent).trans
    (add_le_add (CheckpointCheckedHistory.no_output key schedule cap attempts P accepted) (le_refl _))

theorem false_file_by_length :
    let submitted := args
    Kind14Verifier.verifyV1 key submitted.steps submitted.start submitted.finish submitted.file = some () →
    ¬Kind14Work.hasRun (CheckpointClearFileProducer.submission key.app submitted) key.seed →
    1 ≤ min (CheckpointCheckedHistory.mass key schedule cap attempts 64 (CheckpointClearHistory.start key P))
      (CheckpointMissCount.meanMisses key schedule cap attempts 64 (CheckpointClearHistory.start key P) / (65 - submitted.steps.toNat : ℕ)) +
      𝔼 t : coins, if CheckpointClearFileProducer.wins key (runAt (report key A schedule cap attempts t)) then (1:ℝ) else 0 := by
  intro submitted ok absent
  have root := CheckpointClearFileProducer.original_claim key A
  have accepted := root.symm ▸ CheckpointClearFileProducer.accepted key args ok
  have loss := CheckpointMissCount.loss key schedule cap attempts P accepted
  rw [root,(CheckpointClearFileProducer.endpoints key args ok).1] at loss
  exact (false_file_outcome key A schedule cap attempts ok absent).trans
    (add_le_add (le_min (CheckpointCheckedHistory.no_output key schedule cap attempts P accepted) loss) (le_refl _))

end ProtogaLattice.Exec.IVC.CheckpointCheckedFiles
