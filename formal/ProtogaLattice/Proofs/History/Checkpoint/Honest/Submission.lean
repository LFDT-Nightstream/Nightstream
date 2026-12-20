import ProtogaLattice.Proofs.History.Checkpoint.Block.Chosen
import ProtogaLattice.Proofs.History.Checkpoint.Honest.Budget
import ProtogaLattice.Proofs.History.Checkpoint.Honest.Proof

/-! # A v1 fold submission computed through adaptive byte queries -/

namespace ProtogaLattice.Exec.IVC.HistoryHonest
open Protocols.IVC AdaptiveFoldGame HistoryFoldCollision HistoryAdaptiveFork.ChosenFile
  CheckpointBlockWork CheckpointBlockExposure CheckpointPermutation CheckpointVerifierBudget
  HistoryAddressResume HistoryChallengeSchedule OracleComp
open CheckpointBlockChosen (Producer)
open scoped Matrix
attribute [local instance] Circuit.fact_nonSquare_v1
set_option maxRecDepth 4096

variable (a : Application) (seed : List UInt8)
local notation "X" => a.lane seed
local notation "Q" => Params.v1Modulus
variable (ps : (a.lane seed).ProverState)

noncomputable def foldInput : LaneStatement Q 2 64 17 6 19 4 3 1 (X).dk.cs.w :=
  ⟨Duplex.bytesOfElems (List.ofFn (X).scheme.key), ps.run.index, ps.run.acc,
    (X).key *ᵥ ps.w, ps.fresh.2⟩

noncomputable def claims : StackClaimsProverC Q 2 64 6 25 3 10 1 :=
  laneHonestClaimsC (r := 2) 2 (X).lay (X).idx (X).bits (X).dk.cs ps.fresh.2 ps.run.acc ps.run.w ps.w

abbrev Draw (a : Application) (seed : List UInt8) :=
  let kh := mergedKh 2 (a.lane seed).dk.cs.degree
  StackProof Q 2 64 6 19 kh kh (4+2) 1 × StackChallenges Q 2 64 6 (6+19) 3

local notation "st" => foldInput a seed ps
local notation "P" => claims a seed ps

noncomputable def pack (z : Draw a seed) : Submission a seed :=
  let w := ps.run.w + z.2.c • ps.w
  (⟨ps.run.index,ps.run.acc,((X).key *ᵥ ps.w,ps.fresh.2),z.1,laneOut (X).idx (X).bits st z.2 z.1,w⟩,w)

noncomputable def issue : Program (Submission a seed) :=
  pack a seed ps <$> lane (X).xof 2 (X).dk.cs.degree (X).idx (X).bits st P

noncomputable def producer : Producer a seed :=
  some <$> simulateQ byteCalls (issue a seed ps)

variable (H : Transcript → ℕ → List UInt8)
local notation "hash" => LaneReplyFork.withOracle (LaneIVC.xof X) H
noncomputable def proof := laneFsProof hash 2 (X).dk.cs.degree (X).idx (X).bits st P
local notation "π₀" => proof a seed ps H

noncomputable def response : Submission a seed :=
  pack a seed ps (π₀,laneChallenges hash st π₀)

theorem issue_agrees :
    evalWithAnswerFn (answer H) (issue a seed ps) = response a seed ps H ∧
      runLog (answer H) (issue a seed ps) =
        runLog (answer H) (HistoryChallengeSchedule.run (X).xof st π₀) := by
  have agree := lane_agrees hash 2 (X).dk.cs.degree (X).idx (X).bits st P
  simp only [LaneReplyFork.withOracle_reads] at agree
  rw [issue,evalWithAnswerFn_map,runLog_map]
  exact ⟨congrArg (pack a seed ps) agree.1,agree.2⟩

theorem pack_schedule (z : Draw a seed) :
    chart (X).xof st z.1 = HistoryFileSchedule.reads a seed (pack a seed ps z).1 := by
  unfold HistoryFileSchedule.reads pack fileStatement foldInput
  dsimp only
  rfl

attribute [local irreducible] chart proof HistoryChallengeSchedule.run

theorem issue_schedule :
    addresses (runLog (answer H) (issue a seed ps)) =
      HistoryFileSchedule.reads a seed (response a seed ps H).1 := by
  rw [(issue_agrees a seed ps H).2,response,← pack_schedule,chart]
  exact run_addresses (X).xof st π₀ H (fun _ _ => [])

end ProtogaLattice.Exec.IVC.HistoryHonest
