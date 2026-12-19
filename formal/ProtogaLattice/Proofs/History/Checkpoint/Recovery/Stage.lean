import ProtogaLattice.Proofs.History.Checkpoint.Recovery.Pending

/-! # From deployed predecessor replay to the adaptive opening chain -/

namespace ProtogaLattice.Exec.IVC.CheckpointPending

open AdaptiveFoldGame HistoryAdaptiveFork.ChosenFile HistoryAddressResume HistoryByteSubmission
  HistoryJointOracle HistoryFoldCollision CheckpointSupport OracleComp Protocols.IVC AdaptiveChildStage
  PhysicalBitProgram PhysicalRecursiveStage InitialHistoryRecord InitialHistoryChain CompactRecursiveChain
  HistoryChainExperiment HistoryOpeningChain HistoryChainLoss

attribute [local instance] Circuit.fact_nonSquare_v1

structure Replay (r : Record) where
  producer : Program (List Bool)
  produced : evalWithAnswerFn (answer r.1.lane.xof.toFS.oracle) producer = AdaptiveFoldProjection.packet r
  blocks : HistoryRawPath.Blocks
  attempts : ℕ
  retries : Retry.Tape CheckpointFinalEntry.Words attempts

namespace Replay

variable {r : Record} (replay : Replay r)

noncomputable def report :=
  (evalWithAnswerFn (answer r.1.lane.xof.toFS.oracle)
    (CheckpointPredecessor.extract r.1.app (List.ofFn r.1.seed) (fromPacket r.1 replay.producer)
      replay.blocks replay.attempts replay.retries 0 0 PUnit.unit)).1

noncomputable def opening := openingOf r.1.app (List.ofFn r.1.seed) replay.report

def Unrecovered : Prop :=
  let a := r.1.app
  let seed := List.ofFn r.1.seed
  let H := r.1.lane.xof.toFS.oracle
  let A := fromPacket r.1 replay.producer
  CheckpointOneFold.accepted a seed A H = 1 ∧
    CheckpointOneFold.recovered a seed A replay.blocks replay.attempts replay.retries H = 0

def DigestCollision : Prop :=
  ∃ f, (StageProjection.split r.2).2 = some f ∧
    digestReport r.1.app (List.ofFn r.1.seed) f replay.report

end Replay

/-- The retry law is the image of the machine's actual bit tape. No uniform ideal table
or independent challenge distribution is assumed for the deployed oracle. -/
def ReplayStages {a : ℕ → ℕ} (claim : Root a → Input) (depth : ℕ) (budget : Schedule)
    (retry digest : ℕ → ℚ) : Prop :=
  ∀ {j s}, j < depth → Prefix (initialState (rootEncoding a) claim) j s → UniformSeed s →
    ∀ p : MachineProfile, Nonempty (TapeMachine p s.enc raw (AdaptiveFoldProjection.packet ∘ s.record)) →
      ∃ (k : ℕ) (run : Run (fun _ => k)) (plan : (t : s.Tape) → Coins k → Replay (s.record t)),
        (budget j p).Admits (fun _ => k) run ∧
        (∀ t c, run (s.enc.encode t) c = openingEncoding.encode (plan t c).opening) ∧
        mass (fun u : s.Tape × Coins k => (plan u.1 u.2).Unrecovered) ≤ retry j ∧
        mass (fun u : s.Tape × Coins k => (plan u.1 u.2).DigestCollision) ≤ digest j

theorem one_stage {a : ℕ → ℕ} {claim : Root a → Input} {depth : ℕ} {budget : Schedule}
    {retry digest : ℕ → ℚ} (stages : ReplayStages claim depth budget retry digest) :
    OneStage claim depth budget (fun j => retry j + digest j) := by
  intro j s lt prior uniform p producer
  obtain ⟨k, run, plan, admitted, canonical, lost, collided⟩ := stages lt prior uniform p producer
  refine ⟨⟨k,run,fun t c => (plan t c).opening,admitted,canonical⟩, ?_⟩
  let miss := fun u : s.Tape × Coins k => missedFold (s.record u.1) (plan u.1 u.2).opening
  change mass miss ≤ _
  rw [mass_partition miss (fun u => (plan u.1 u.2).Unrecovered)]
  apply add_le_add
  · exact (mass_mono fun _ h => h.2).trans lost
  · refine le_trans (mass_mono ?_) collided
    intro u h
    let x := plan u.1 u.2
    exact (reached_miss (s.record u.1) x.producer x.blocks x.attempts x.retries x.produced h.1).resolve_left h.2

end ProtogaLattice.Exec.IVC.CheckpointPending
