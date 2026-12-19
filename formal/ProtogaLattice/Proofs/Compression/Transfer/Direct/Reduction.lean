import ProtogaLattice.Proofs.Compression.Transfer.Direct.Submission
import ProtogaLattice.Proofs.Compression.Transfer.Direct.Lane
import ProtogaLattice.Proofs.Compression.Transfer.Direct.SolverLoss

/-! # False acceptance charged to observable losses and solver wins -/

namespace ProtogaLattice.Exec.IVC.Lane.BatchHistory

open AdaptiveFoldGame Compression Compression.Game Protocols.IVC Circuit ReplayWork
open scoped BigOperators Classical
attribute [local instance] fact_nonSquare_v1
attribute [local irreducible] chance Finset.expect
set_option maxRecDepth 4096

variable {e k : ℕ} (h8 : 4 + 4 < 2^e) (B : Fin k → Block Params.v1Modulus 4)
  (spans : Fin k → List Span)

local notation "seed" => ScheduledFile.pinnedSeed
local notation "lanes" => v1Runs h8 seed B spans
local notation "cfg" => (RegisteredLayout.setup h8 B spans)

theorem direct_reduction (source : ClaimSource k) (key : CompressedTranscript.Key) (budget : ℕ)
    (hB : ∀ c, V1LaneFits h8 (B c) (spans c)) (H Q : ℕ)
    (A : Solver) (X : Readback A) (report : X.Tape → Option AkitaFamily.Report)
    (machines : AkitaFamily.Target → Paired X.Tape) (C : TableRead.Comparison X.Tape Q)
    (paths : ∀ c, FoldInput.Route ⟨e,h8,B c,spans c,hB c⟩ seed Q (2^128-1) (2^128-1)
      (fromResults h8 seed B spans cfg c (TableRead.result h8 B spans key budget source A H X)) 63)
    (emitters : ∀ c, Paired (paths c).chain.last.Tape) :
    let success := chance (fun r => ∃ s, source.read (A.output r) = some s ∧
      ∃ f, RegisteredReplay.verify s.statements (RegisteredLayout.inputs h8 B spans) key budget s.file = some f ∧
        ∃ c, let S := (lanes c).scheme
             let statement := s.statements c
             ¬ ∃ ws, ws.length = statement.steps ∧ S.ValidRun statement.z0 ws ∧
               ws.foldl S.step statement.z0 = statement.zn)
    let fold := fun c =>
      let last := (paths c).chain.last
      63 * adaptiveRate Q + (paths c).mismatchSum + chance (collision (lanes c).scheme last) +
        (emitters c).solverLoss (broken (v1LaneRelations h8 seed (B c) (spans c)) last)
          (keySolutionWins 17 (2^19) Params.v1.chainMSIS seed)
    let replay := Q * (1/2^120 : ℝ) +
      chance (C.gap (TableRead.preliminary h8 B spans key budget source A H X))
    let opening := chance (fun t =>
        TableRead.wrongEvaluation h8 B spans key budget source A H X t ∧ report t = none) +
      chance (fun t => AkitaFamily.digest (report t)) +
      chance (fun t => AkitaFamily.capacity (report t)) + AkitaFamily.solverLoss report machines
    success ≤ (∑ c, fold c) + replay + opening + A.mean / ((H:ℝ)+1) := by
  intro success fold replay opening
  let E := TableRead.falseExecution h8 B spans key budget
  have replayBound : chance (TableRead.replayLoss h8 B spans key budget source A H X) ≤ replay :=
    C.bound (TableRead.preliminary h8 B spans key budget source A H X)
      _ (by norm_num : (0:ℝ) ≤ 1/2^120)
      (TableRead.preliminary_risk h8 B spans key budget source A H X)
      (fun _ h => h)
  have openingBound : chance (TableRead.wrongEvaluation h8 B spans key budget source A H X) ≤ opening :=
    (AkitaFamily.split_reports report _).trans (add_le_add le_rfl (AkitaFamily.loss_covers report machines))
  let results := TableRead.result h8 B spans key budget source A H X
  have lanesBound (c : Fin k) : chance (fun t => FalseHistory c (results t) ∧
      allClear h8 seed B spans cfg (results t)) ≤ fold c :=
    (direct_lane h8 seed B spans cfg c results (TableRead.pre h8 B spans key budget source A H X c)
      (hB c) (paths c)).trans (add_le_add le_rfl ((emitters c).loss_covers _ _))
  have direct := TableRead.joint h8 B spans key budget source A H X lanesBound
  exact (A.cutoff H source.read E).trans
    (add_le_add (direct.trans (add_le_add (add_le_add le_rfl replayBound) openingBound)) le_rfl)

end ProtogaLattice.Exec.IVC.Lane.BatchHistory
