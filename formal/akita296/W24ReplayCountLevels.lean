import W24ReplayCountGames

set_option autoImplicit false
set_option maxRecDepth 8192
set_option maxHeartbeats 800000

namespace ProtogaLattice.Akita.Fresh24.W24Link

open NightstreamFPrime.Spec.Compression.Akita
open NightstreamFPrime.Spec.Compression.Akita.Replay
open Replayer

noncomputable section

structure ReplayDrawCounts (E : Type) [Field E] [Algebra Zq E] [Degree2 E]
    (pub : Public) (proof : ByteArray) (messages : Array Message) : Prop where
  draws₀ : Factored.count (rootMoves pub proof messages E) = 73
  draws₁ : Factored.count (foldMoves pub proof messages E 1) = 72
  draws₂ : Factored.count (joinedMoves pub proof messages E (some .third)) = 86
  draws₃ : Factored.count (joinedMoves pub proof messages E (some .fourth)) = 84
  draws₄ : Factored.count (joinedMoves pub proof messages E (some .fifth)) = 77
  draws₅ : Factored.count (joinedMoves pub proof messages E none) = 93

variable {E : Type} [Field E] [Fintype E] [DecidableEq E] [Algebra Zq E] [Degree2 E]
  {pub : Public} {proof : ByteArray} {messages : Array Message} {full : Array Fq} {z : Array ℤ}

theorem drawCounts_of_checkpoints {zMax rice : ℕ} (layout : pub.layout = layout24 zMax rice)
    (scripted : script pub.layout pub.plan = .ok pub.ops)
    (cp : Checkpoints E pub proof messages full z) :
    ReplayDrawCounts E pub proof messages where
  draws₀ := by
    obtain ⟨_, _, run⟩ := cp.root (fun _ => 0) (fun _ => 0)
    have eq := DrawCount.Exact.count (DrawCount.root ..) run (by simp)
    exact eq
  draws₁ := by
    have run := cp.first (fun _ => 0)
    dsimp only [firstPassed] at run
    have eq := DrawCount.Exact.count (DrawCount.fold ..) run (by simp)
    exact eq
  draws₂ := by
    have run := cp.second (fun _ => 0)
    dsimp only [secondPassed] at run
    have joined := tensor_of_checkpoints layout scripted cp (some .third) run
    have eq := DrawCount.Exact.count (DrawCount.joined (DrawCount.fold ..) _ _) joined (by simp)
    exact eq
  draws₃ := by
    have run := cp.traces .third (fun _ => 0)
    dsimp only [tracePassed] at run
    rw [ite_eq_left (by decide : (fold24 TraceStage.third.level).euclidean = true)] at run
    have joined := tensor_of_checkpoints layout scripted cp (some .fourth) run
    have eq := DrawCount.Exact.count (DrawCount.joined (DrawCount.foldSq ..) _ _) joined (by simp)
    exact eq
  draws₄ := by
    have run := cp.traces .fourth (fun _ => 0)
    dsimp only [tracePassed] at run
    rw [ite_eq_right (by decide : ¬ (fold24 TraceStage.fourth.level).euclidean = true)] at run
    have joined := tensor_of_checkpoints layout scripted cp (some .fifth) run
    have eq := DrawCount.Exact.count (DrawCount.joined (DrawCount.fold ..) _ _) joined (by simp)
    exact eq
  draws₅ := by
    have run := cp.traces .fifth (fun _ => 0)
    dsimp only [tracePassed] at run
    rw [ite_eq_left (by decide : (fold24 TraceStage.fifth.level).euclidean = true)] at run
    have joined := tensor_of_checkpoints layout scripted cp none run
    have eq := DrawCount.Exact.count (DrawCount.joined (DrawCount.foldSq ..) _ _) joined (by simp)
    exact eq

#audit_axioms ProtogaLattice.Akita.Fresh24.W24Link.drawCounts_of_checkpoints

end
end ProtogaLattice.Akita.Fresh24.W24Link
