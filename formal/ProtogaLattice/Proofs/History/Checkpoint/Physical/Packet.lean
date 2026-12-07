import ProtogaLattice.Proofs.History.Checkpoint.Recovery.Pending
import ProtogaLattice.Proofs.History.Checkpoint.Physical.Fold

/-! # The pending fold packet submitted to the physical permutation experiment -/

namespace ProtogaLattice.Exec.IVC.CheckpointPhysicalPacket
open AdaptiveFoldGame HistoryAdaptiveFork.ChosenFile HistoryCheckpointBytes CheckpointPermutation
  CheckpointBlockChosen CheckpointBlockExposure CheckpointBlockLeaf CheckpointBlockYield
  AdaptiveChildStage LaneCost Protocols.IVC OracleComp OracleSpec
abbrev Packet := OracleComp Mixed (List Bool)

def producer (setup : KeyInput) (packet : Packet) : Producer setup.app (List.ofFn setup.seed) :=
  (fun bytes => (CheckpointPending.readPacket setup bytes).map fun f => (f,f.witness)) <$> packet

theorem submitted (r : Record) (packet : Packet) (p : World)
    (emits : evalWithAnswerFn (answers p) (simulateQ (lower r.1.app (List.ofFn r.1.seed)) packet) =
      AdaptiveFoldProjection.packet r) :
    evalWithAnswerFn (answers p) (simulateQ (lower r.1.app (List.ofFn r.1.seed)) (producer r.1 packet)) =
      ((StageProjection.split r.2).2.map fun f => (f,f.witness)) := by
  rw [(mixed _ _ p _).1] at emits ⊢
  simp only [producer,evalWithAnswerFn_map,emits,CheckpointPending.read_packet]

theorem selected (r : Record) (packet : Packet) (p : World)
    (emits : evalWithAnswerFn (answers p) (simulateQ (lower r.1.app (List.ofFn r.1.seed)) packet) =
      AdaptiveFoldProjection.packet r) (row : Submission r.1.app (List.ofFn r.1.seed))
    (hit : evalWithAnswerFn (answers p) (simulateQ (lower r.1.app (List.ofFn r.1.seed))
      (verified r.1.app (List.ofFn r.1.seed) (producer r.1 packet))) = some row) :
    (StageProjection.split r.2).2 = some row.1 ∧ row.2 = row.1.witness := by
  obtain ⟨raw,_⟩ := (verified_row _ _ p _ row).mp hit
  rw [submitted r packet p emits] at raw
  obtain ⟨f,found,eq⟩ := Option.map_eq_some_iff.mp raw
  subst row
  exact ⟨found,rfl⟩

theorem accepted_iff (r : Record) (packet : Packet) (p : World)
    (emits : evalWithAnswerFn (answers p) (simulateQ (lower r.1.app (List.ofFn r.1.seed)) packet) =
      AdaptiveFoldProjection.packet r) :
    let a := r.1.app
    let seed := List.ofFn r.1.seed
    accepted a seed (producer r.1 packet) p = 1 ↔ ∃ f, (StageProjection.split r.2).2 = some f ∧
      checkedUnder a seed (LaneReplyFork.withOracle (a.lane seed).xof (leafOracle a seed p)) f f.witness := by
  dsimp only
  rw [accepted_original]
  simp only [submitted r packet p emits,Option.map_eq_some_iff]
  constructor
  · rintro ⟨row,⟨f,pending,rfl⟩,checked⟩
    exact ⟨f,pending,checked⟩
  · rintro ⟨f,pending,checked⟩
    exact ⟨(f,f.witness),⟨f,pending,rfl⟩,checked⟩

end ProtogaLattice.Exec.IVC.CheckpointPhysicalPacket
