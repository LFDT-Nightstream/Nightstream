import W24ReadMovesLevel
import W24ReadMovesTensor
import W24ReplayCountGames

set_option autoImplicit false
set_option maxRecDepth 8192
set_option maxHeartbeats 1800000

namespace ProtogaLattice.Akita.Fresh24.W24Link.FieldReadout

open NightstreamFPrime.Spec.Compression.Game (Move)
open NightstreamFPrime.Spec.Compression.Akita
open NightstreamFPrime.Spec.Compression.Akita.Replay

noncomputable section

structure ReadsAll (E : Type) [Field E] [Algebra Zq E] [Degree2 E]
    (pub : Public) (proof : ByteArray) (messages : Array Message) : Prop where
  reads₀ : ReadPath E pub proof messages 76 (rootMoves pub proof messages E)
  reads₁ : ReadPath E pub proof messages 151 (foldMoves pub proof messages E 1)
  reads₂ : ReadPath E pub proof messages 224 (joinedMoves pub proof messages E (some .third))
  reads₃ : ReadPath E pub proof messages 311 (joinedMoves pub proof messages E (some .fourth))
  reads₄ : ReadPath E pub proof messages 396 (joinedMoves pub proof messages E (some .fifth))
  reads₅ : ReadPath E pub proof messages 474 (joinedMoves pub proof messages E none)

variable {E : Type} [Field E] [Algebra Zq E] [Degree2 E]
  {pub : Public} {proof : ByteArray} {messages : Array Message}
  {k n : ℕ}
local notation "Reads" => ReadPath E pub proof messages

theorem ReadPath.append_count {a b : List Move} (ha : Reads k a)
    (hb : Reads (k + Factored.count a) b) : Reads k (a ++ b) := by
  induction a generalizing k with
  | nil => exact hb
  | cons m a ih =>
    cases m with
    | recv => exact ih ha hb
    | draw =>
      rw [ReadPath] at ha
      rw [Factored.count, show k+(Factored.count a+1) = k+1+Factored.count a by omega] at hb
      exact ⟨ha.1, ih ha.2 hb⟩

variable {zMax rice : ℕ} {full : Array Fq} {z : Array ℤ} [Fintype E] [DecidableEq E]
  (layout : pub.layout = layout24 zMax rice)
  (scripted : script pub.layout pub.plan = .ok pub.ops)
  (cp : Checkpoints E pub proof messages full z)

include layout scripted cp

private theorem readJoined {a : Option TraceStage} (h : LevelSites k (previousLevel a))
    (count : Factored.count (foldMoves pub proof messages E (previousLevel a)) = n)
    (tail : TensorSites (k+n) a) :
    Reads k (joinedMoves pub proof messages E a) := by
  apply (readFoldMoves layout scripted cp h).append_count
  rw [count]
  exact TensorSites.read layout scripted cp tail

/-- Decoding and successful replay in the W24 checkpoints suffice to identify
all field draws of the six page paths. Weighting at stage 149 is separate. -/
theorem readsAll : ReadsAll E pub proof messages := by
  refine ⟨readRootMoves layout scripted cp, readFoldMoves layout scripted cp sites₁,
    readJoined layout scripted cp (n := 66) sites₂ ?_ tail₂,
    readJoined layout scripted cp (n := 65) sites₃ ?_ tail₃,
    readJoined layout scripted cp (n := 59) sites₄ ?_ tail₄,
    readJoined layout scripted cp (n := 76) sites₅ ?_ tail₅⟩
  · have run := cp.second (fun _ => 0)
    dsimp only [secondPassed] at run
    exact DrawCount.Exact.count (DrawCount.fold ..) run (by simp)
  · have run := cp.traces .third (fun _ => 0)
    dsimp only [tracePassed] at run
    rw [ite_eq_left (by decide : (fold24 TraceStage.third.level).euclidean = true)] at run
    exact DrawCount.Exact.count (DrawCount.foldSq ..) run (by simp)
  · have run := cp.traces .fourth (fun _ => 0)
    dsimp only [tracePassed] at run
    rw [ite_eq_right (by decide : ¬ (fold24 TraceStage.fourth.level).euclidean = true)] at run
    exact DrawCount.Exact.count (DrawCount.fold ..) run (by simp)
  · have run := cp.traces .fifth (fun _ => 0)
    dsimp only [tracePassed] at run
    rw [ite_eq_left (by decide : (fold24 TraceStage.fifth.level).euclidean = true)] at run
    exact DrawCount.Exact.count (DrawCount.foldSq ..) run (by simp)

#audit_axioms ProtogaLattice.Akita.Fresh24.W24Link.FieldReadout.ReadPath.append_count
#audit_axioms ProtogaLattice.Akita.Fresh24.W24Link.FieldReadout.readsAll

end
end ProtogaLattice.Akita.Fresh24.W24Link.FieldReadout
