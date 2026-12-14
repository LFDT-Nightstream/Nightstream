import W22NativeCheckpoints
import W22NativeMovesFits
import W22NativeReads
import W24ReplayCountGames

set_option autoImplicit false
set_option maxRecDepth 8192
set_option maxHeartbeats 800000

namespace ProtogaLattice.Akita.W22.Native

open NightstreamFPrime.Spec.Compression.Akita
open NightstreamFPrime.Spec.Compression.Akita.Replay
open Replayer
open NightstreamFPrime.Spec.Compression (Game)
open NightstreamFPrime.Spec.Compression.Game (Move)
open NightstreamFPrime.Spec.Compression.Akita.Extract
open Fresh24
open Fresh24.W24Link (foldResult tensorResult)

noncomputable section

structure ReplayDrawCounts (E : Type) [Field E] [Algebra Zq E] [Degree2 E]
    (pub : Public) (proof : ByteArray) (messages : Array Message) : Prop where
  draws₀ : Factored.count (rootMoves pub proof messages E) = 51
  draws₁ : Factored.count (foldMoves pub proof messages E 1) = 47
  draws₂ : Factored.count (joinedMoves pub proof messages E (some .third)) = 65
  draws₃ : Factored.count (joinedMoves pub proof messages E (some .fourth)) = 80
  draws₄ : Factored.count (joinedMoves pub proof messages E (some .fifth)) = 93
  draws₅ : Factored.count (joinedMoves pub proof messages E none) = 93

variable {E : Type} [Field E] [Fintype E] [DecidableEq E] [Algebra Zq E] [Degree2 E]
  {pub : Public} {proof : ByteArray} {messages : Array Message} {full : Array Fq} {z : Array ℤ}

theorem replayTensorFrame (cp : Checkpoints E pub proof messages full z) (stage : Option TraceStage) :
    ∃ t, TensorFrame pub.ops (previousLevel stage) ((fold22 (previousLevel stage)).vars - 1)
      (fusedIndex pub.layout (previousLevel stage)) t (tensorEndIndex pub stage) := by
  have scripted : script Registered.layout pub.plan = .ok pub.ops := cp.layout ▸ cp.scripted
  cases stage with
  | none =>
    rw [cp.layout]
    exact ⟨1389, terminalFrame scripted⟩
  | some stage =>
    rw [tensorEndIndex, cp.layout]
    exact ⟨stage.tensorIndex, tensorFrame scripted stage⟩

theorem tensor_of_checkpoints (cp : Checkpoints E pub proof messages full z)
    (stage : Option TraceStage) {g : Game (Option (List E × E))} {path : List Move}
    (runs : g.Runs path (some (foldResult E (foldState pub proof messages (previousLevel stage))
      (previousLevel stage)))) :
    let ℓ := previousLevel stage
    let ν := (fold22 ℓ).vars - 1
    let s := tensorState pub proof messages stage
    (g.bind fun
      | none => .pure none
      | some (r2, v) => tensorCheck ν (fun _ => 0) r2 v).Runs
      (path ++ tensorMoves E s ℓ ν) (some (tensorResult E s ℓ)) := by
  obtain ⟨t, at_, rounds, before, after, held, kept⟩ := replayTensorFrame cp stage
  obtain ⟨ran, stepped⟩ := replay_step_ok pub proof messages cp.replayed at_
  exact (tensored_before pub proof (decode_aligned cp.decoded) rounds ran stepped before after
    held kept (fun _ => 0) runs).2.2

theorem drawCounts_of_checkpoints (cp : Checkpoints E pub proof messages full z) :
    ReplayDrawCounts E pub proof messages where
  draws₀ := by
    have run := cp.root (fun _ => 0)
    dsimp only [rootPassed] at run
    exact W24Link.DrawCount.Exact.count (W24Link.DrawCount.fold ..) run (by simp)
  draws₁ := by
    have run := cp.packing .first (fun _ => 0)
    dsimp only [packingPassed] at run
    exact W24Link.DrawCount.Exact.count (W24Link.DrawCount.fold ..) run (by simp)
  draws₂ := by
    have run := cp.packing .second (fun _ => 0)
    dsimp only [packingPassed] at run
    have joined := tensor_of_checkpoints cp (some .third) run
    exact W24Link.DrawCount.Exact.count (W24Link.DrawCount.joined (W24Link.DrawCount.fold ..) _ _) joined (by simp)
  draws₃ := by
    have run := cp.traces .third (fun _ => 0)
    dsimp only [tracePassed] at run
    have joined := tensor_of_checkpoints cp (some .fourth) run
    exact W24Link.DrawCount.Exact.count (W24Link.DrawCount.joined (W24Link.DrawCount.foldSq ..) _ _) joined (by simp)
  draws₄ := by
    have run := cp.traces .fourth (fun _ => 0)
    dsimp only [tracePassed] at run
    have joined := tensor_of_checkpoints cp (some .fifth) run
    exact W24Link.DrawCount.Exact.count (W24Link.DrawCount.joined (W24Link.DrawCount.foldSq ..) _ _) joined (by simp)
  draws₅ := by
    have run := cp.traces .fifth (fun _ => 0)
    dsimp only [tracePassed] at run
    have joined := tensor_of_checkpoints cp none run
    exact W24Link.DrawCount.Exact.count (W24Link.DrawCount.joined (W24Link.DrawCount.foldSq ..) _ _) joined (by simp)

theorem stageDraws (cp : Checkpoints E pub proof messages full z) (level : Fin 6) :
    countDraws (stageMoves pub proof messages E level) =
      start level.succ - (start level.castSucc + 1) := by
  rw [W24Link.CellPath.count_eq]
  have counts := drawCounts_of_checkpoints cp
  match level with
  | 0 => exact counts.draws₀
  | 1 => exact counts.draws₁
  | 2 => exact counts.draws₂
  | 3 => exact counts.draws₃
  | 4 => exact counts.draws₄
  | 5 => exact counts.draws₅

#audit_axioms ProtogaLattice.Akita.W22.Native.replayTensorFrame
#audit_axioms ProtogaLattice.Akita.W22.Native.tensor_of_checkpoints
#audit_axioms ProtogaLattice.Akita.W22.Native.drawCounts_of_checkpoints
#audit_axioms ProtogaLattice.Akita.W22.Native.stageDraws

end
end ProtogaLattice.Akita.W22.Native
