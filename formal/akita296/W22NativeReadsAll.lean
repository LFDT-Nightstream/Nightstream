import W22NativeReadsLevel
import W22NativeMovesCount

set_option autoImplicit false
set_option maxRecDepth 8192
set_option maxHeartbeats 1800000

namespace ProtogaLattice.Akita.W22.Native

open NightstreamFPrime.Spec.Compression.Game (Move)
open NightstreamFPrime.Spec.Compression.Akita
open NightstreamFPrime.Spec.Compression.Akita.Replay

open Fresh24

noncomputable section

structure ReadsAll (E : Type) [Field E] [Algebra Zq E] [Degree2 E]
    (pub : Public) (proof : ByteArray) (messages : Array Message) : Prop where
  reads₀ : ReadPath E pub proof messages 72 (rootMoves pub proof messages E)
  reads₁ : ReadPath E pub proof messages 124 (foldMoves pub proof messages E 1)
  reads₂ : ReadPath E pub proof messages 172 (joinedMoves pub proof messages E (some .third))
  reads₃ : ReadPath E pub proof messages 238 (joinedMoves pub proof messages E (some .fourth))
  reads₄ : ReadPath E pub proof messages 319 (joinedMoves pub proof messages E (some .fifth))
  reads₅ : ReadPath E pub proof messages 413 (joinedMoves pub proof messages E none)

variable {E : Type} [Field E] [Algebra Zq E] [Degree2 E]
  {pub : Public} {proof : ByteArray} {messages : Array Message}
  {k n : ℕ}
local notation "Reads" => ReadPath E pub proof messages

variable {full : Array Fq} {z : Array ℤ} [Fintype E] [DecidableEq E]
    (cp : Checkpoints E pub proof messages full z)

include cp

private theorem readJoined {a : Option TraceStage} (h : LevelSites k (previousLevel a))
    (count : Factored.count (foldMoves pub proof messages E (previousLevel a)) = n)
    (tail : TensorSites (k+n) a) :
    Reads k (joinedMoves pub proof messages E a) := by
  apply (readFoldMoves cp.layout cp.scripted cp.replayed cp.decoded h).append_count
  rw [count]
  exact TensorSites.read cp.layout cp.scripted cp.replayed cp.decoded tail

theorem readsAll : ReadsAll E pub proof messages := by
  refine ⟨readFoldMoves cp.layout cp.scripted cp.replayed cp.decoded sites₀,
    readFoldMoves cp.layout cp.scripted cp.replayed cp.decoded sites₁,
    readJoined cp (n := 45) sites₂ ?_ tail₂,
    readJoined cp (n := 62) sites₃ ?_ tail₃,
    readJoined cp (n := 76) sites₄ ?_ tail₄,
    readJoined cp (n := 76) sites₅ ?_ tail₅⟩
  · have run := cp.packing .second (fun _ => 0)
    dsimp only [packingPassed] at run
    exact W24Link.DrawCount.Exact.count (W24Link.DrawCount.fold ..) run (by simp)
  · have run := cp.traces .third (fun _ => 0)
    dsimp only [tracePassed] at run
    exact W24Link.DrawCount.Exact.count (W24Link.DrawCount.foldSq ..) run (by simp)
  · have run := cp.traces .fourth (fun _ => 0)
    dsimp only [tracePassed] at run
    exact W24Link.DrawCount.Exact.count (W24Link.DrawCount.foldSq ..) run (by simp)
  · have run := cp.traces .fifth (fun _ => 0)
    dsimp only [tracePassed] at run
    exact W24Link.DrawCount.Exact.count (W24Link.DrawCount.foldSq ..) run (by simp)

theorem readsStage (level : Fin 6) :
    Reads (start level.castSucc + 1) (stageMoves pub proof messages E level) := by
  have all := readsAll cp
  match level with
  | 0 => exact all.reads₀
  | 1 => exact all.reads₁
  | 2 => exact all.reads₂
  | 3 => exact all.reads₃
  | 4 => exact all.reads₄
  | 5 => exact all.reads₅

#audit_axioms ProtogaLattice.Akita.W22.Native.readsAll
#audit_axioms ProtogaLattice.Akita.W22.Native.readsStage

end
end ProtogaLattice.Akita.W22.Native
