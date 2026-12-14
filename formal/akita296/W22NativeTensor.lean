import W22NativePacking
import NightstreamFPrime.Spec.Compression.Akita.Replay.JoinShape

/-! W22 tensor frames and the statements they carry to the next fold. Uses SuperNeo
#296 `Replay.JoinShape.TensorFrame` and `Replay.LinkTrace.verifyProof_traceLink` (`68b0b0d`). -/

set_option autoImplicit false
set_option maxRecDepth 8192
set_option maxHeartbeats 1500000
namespace ProtogaLattice.Akita.W22.Native

open NightstreamFPrime.Spec.Compression.Lib
open NightstreamFPrime.Spec.Compression.Akita
open NightstreamFPrime.Spec.Compression.Akita.Replay
open Replayer

private abbrev sk := skeleton (layout22 0 0)

private def frameShape (level n c t next : ℕ) : Bool :=
  (sk[t]?).any (isTensorEnd (level + 1) n) &&
    roundsAt (sk.zipIdx.take t) ⟨level + 1, "tensor.sumcheck", none⟩ n 2 &&
    frees ((sk.zipIdx.take t).drop c) [⟨level, "fused.point", none⟩, ⟨level, "witness_evaluation", none⟩] [] &&
    frees ((sk.zipIdx.take next).drop t) (tensorKeys level) [⟨level + 1, "tensor.sumcheck", none⟩] &&
    decide (c ≤ t) && decide (t ≤ next)

private theorem frame {ops : Array Op} {level n c t next : ℕ}
    (erased : ops.toList.map Op.erase = sk) (shaped : frameShape level n c t next = true) :
    TensorFrame ops level n c t next := by
  unfold frameShape at shaped
  simp only [Bool.and_eq_true, decide_eq_true_eq] at shaped
  obtain ⟨⟨⟨⟨⟨found, rounds⟩, held⟩, kept⟩, before⟩, after⟩ := shaped
  have at_ := erased_check erased (erased_matched (fun _ h => isTensorEnd_sound h) found)
  simp only [Nat.add_sub_cancel] at at_
  exact ⟨at_, joined_roundsAt erased _ _ _ _ rounds, before, after, joined_frees erased _ _ _ _ held,
    joined_frees erased _ _ _ _ kept⟩


private theorem frames (stage : TraceStage) :
    frameShape stage.previous stage.rounds (fusedIndex (layout22 0 0) stage.previous)
      stage.tensorIndex (fusedIndex (layout22 0 0) stage.level) = true := by
  cases stage <;> decide +kernel

theorem tensorFrame {ops : Array Op} {plan : Array Run} {zMax rice : ℕ}
    (scripted : script (layout22 zMax rice) plan = .ok ops) (stage : TraceStage) :
    TensorFrame ops stage.previous stage.rounds (fusedIndex (layout22 zMax rice) stage.previous)
      stage.tensorIndex (fusedIndex (layout22 zMax rice) stage.level) :=
  frame (by rw [script_erase scripted]; rfl) (frames stage)

private theorem lastFrame :
    frameShape 5 trace₅.tail (fusedIndex (layout22 0 0) 5) 1389 (sk.length - 1) = true := by
  decide +kernel

theorem terminalFrame {ops : Array Op} {plan : Array Run} {zMax rice : ℕ}
    (scripted : script (layout22 zMax rice) plan = .ok ops) :
    TensorFrame ops 5 trace₅.tail (fusedIndex (layout22 zMax rice) 5) 1389 (ops.size - 1) := by
  have erased : ops.toList.map Op.erase = sk := by rw [script_erase scripted]; rfl
  rw [size_skeleton erased]
  exact frame erased lastFrame

end ProtogaLattice.Akita.W22.Native

#audit_axioms ProtogaLattice.Akita.W22.Native.tensorFrame
#audit_axioms ProtogaLattice.Akita.W22.Native.terminalFrame
