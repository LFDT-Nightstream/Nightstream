import W24ReplayFold

set_option autoImplicit false
set_option maxRecDepth 8192
set_option maxHeartbeats 2000000

namespace ProtogaLattice.Akita.Fresh24.W24Link

open NightstreamFPrime.Spec.Compression (Game)
open NightstreamFPrime.Spec.Compression.Game (Move)
open NightstreamFPrime.Spec.Compression.Lib
open NightstreamFPrime.Spec.Compression.Akita
open NightstreamFPrime.Spec.Compression.Akita.Extract
open NightstreamFPrime.Spec.Compression.Akita.Replay
open NightstreamFPrime.Spec.Checkpoint
open Replayer

noncomputable section

def previousLevel : Option TraceStage → Fin 6
  | some stage => stage.previous
  | none => 5

def tensorEndIndex (pub : Public) : Option TraceStage → ℕ
  | some stage => fusedIndex pub.layout stage.level
  | none => pub.ops.size - 1

def tensorState (pub : Public) (proof : ByteArray) (messages : Array Message) (stage : Option TraceStage) :=
  stateBefore pub proof messages pub.ops (tensorEndIndex pub stage)

private abbrev skeleton24 := skeleton (layout24 0 0)

private theorem lastFrame {zMax rice : ℕ} (pub : Public)
    (layout : pub.layout = layout24 zMax rice)
    (scripted : script pub.layout pub.plan = .ok pub.ops) :
    TensorFrame pub.ops 5 16 (fusedIndex pub.layout 5) 1569 (pub.ops.size - 1) := by
  have erased : pub.ops.toList.map Op.erase = skeleton24 := by
    rw [script_erase (layout ▸ scripted)]
    rfl
  have size : pub.ops.size - 1 = 1577 := (congrArg (· - 1) (size_skeleton erased)).trans
    (by decide +kernel : skeleton24.length - 1 = 1577)
  have at_ := erased_check erased (erased_matched (fun _ h => isTensorEnd_sound h)
    (by decide +kernel : (skeleton24[1569]?).any (isTensorEnd 6 16) = true))
  have index : fusedIndex pub.layout 5 = fusedIndex (layout24 0 0) 5 := by rw [layout]; rfl
  rw [index, size]
  refine ⟨at_, joined_roundsAt erased _ _ _ _ ?_, ?_, by decide,
    joined_frees erased _ _ _ _ ?_, joined_frees erased _ _ _ _ ?_⟩
  all_goals decide +kernel

theorem replayTensorFrame {zMax rice : ℕ} (pub : Public)
    (layout : pub.layout = layout24 zMax rice)
    (scripted : script pub.layout pub.plan = .ok pub.ops) (stage : Option TraceStage) :
    ∃ t, TensorFrame pub.ops (previousLevel stage) ((fold24 (previousLevel stage)).vars - 1)
      (fusedIndex pub.layout (previousLevel stage)) t (tensorEndIndex pub stage) := by
  cases stage with
  | none => exact ⟨1569, lastFrame pub layout scripted⟩
  | some stage =>
    have frame := tensorFrame (layout ▸ scripted) stage
    rw [← layout] at frame
    exact ⟨stage.tensorIndex, frame⟩

variable (E : Type) [Field E] [Algebra Zq E] [Degree2 E]

def foldResult (s : Replayer) (level : ℕ) : List E × E :=
  ((recordedIn s ⟨level, "fused.point", none⟩).toList.map Ext.into,
    (firstIn s ⟨level, "witness_evaluation", none⟩).into)

def tensorResult (s : Replayer) (level : ℕ) : List E × E × E :=
  let r2 := (recordedIn s ⟨level, "fused.point", none⟩).toList
  let ρ := (recordedIn s ⟨level + 1, "tensor.sumcheck.point", none⟩).toList
  let η := firstIn s ⟨level + 1, "tensor.eta", none⟩
  (ρ.map Ext.into, mle (ρ.map Ext.into) (tensorWeight (r2.tail.map Ext.into) η.into),
    (firstIn s ⟨level + 1, "tensor.final_claims", none⟩).into)

def tensorMoves (s : Replayer) (level ν : ℕ) : List Move :=
  let r2 := (recordedIn s ⟨level, "fused.point", none⟩).toList
  tensoredPath E ν (some (r2, firstIn s ⟨level, "witness_evaluation", none⟩))
    ((recordedIn s ⟨level + 1, "tensor.partials", none⟩).getD 0 Ext.zero)
    ((recordedIn s ⟨level + 1, "tensor.partials", none⟩).getD 1 Ext.zero)
    (firstIn s ⟨level + 1, "tensor.eta", none⟩)
    (roundsIn s ⟨level + 1, "tensor.sumcheck", none⟩)
    (firstIn s ⟨level + 1, "tensor.final_claims", none⟩)

variable {E} [Fintype E] [DecidableEq E]
  {pub : Public} {proof : ByteArray} {messages : Array Message} {full : Array Fq} {z : Array ℤ}

theorem tensor_of_checkpoints {zMax rice : ℕ} (layout : pub.layout = layout24 zMax rice)
    (scripted : script pub.layout pub.plan = .ok pub.ops)
    (cp : Checkpoints E pub proof messages full z)
    (stage : Option TraceStage) {g : Game (Option (List E × E))} {path : List Move}
    (runs : g.Runs path (some (foldResult E (foldState pub proof messages (previousLevel stage))
      (previousLevel stage)))) :
    let ℓ := previousLevel stage
    let ν := (fold24 ℓ).vars - 1
    let s := tensorState pub proof messages stage
    (g.bind fun
      | none => .pure none
      | some (r2, v) => tensorCheck ν (fun _ => 0) r2 v).Runs
      (path ++ tensorMoves E s ℓ ν) (some (tensorResult E s ℓ)) := by
  obtain ⟨t, at_, rounds, before, after, held, kept⟩ := replayTensorFrame pub layout scripted stage
  obtain ⟨ran, stepped⟩ := replay_step_ok pub proof messages cp.replayed at_
  exact (tensored_before pub proof (decode_aligned cp.decoded) rounds ran stepped before after
    held kept (fun _ => 0) runs).2.2

#audit_axioms ProtogaLattice.Akita.Fresh24.W24Link.replayTensorFrame
#audit_axioms ProtogaLattice.Akita.Fresh24.W24Link.tensor_of_checkpoints

end
end ProtogaLattice.Akita.Fresh24.W24Link
