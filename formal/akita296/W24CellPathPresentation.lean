import W24CellPathFits

set_option autoImplicit false
set_option maxRecDepth 8192
set_option maxHeartbeats 500000

namespace ProtogaLattice.Akita.Fresh24.W24Link.CellPath

open NightstreamFPrime.Spec.Compression.Akita
open NightstreamFPrime.Spec.Compression.Akita.Extract
open NightstreamFPrime.Spec.Compression.Akita.Replay
open Replayer FieldReadout

variable {E A : Type} [Field E] [Fintype E] [DecidableEq E] [Algebra Zq E] [Degree2 E]
  (s : Supply) (d : Page A E 4 33 3029804899 → Data E)
  (payload : Page A E 4 33 3029804899 → (g : Fin 1) → (root.shape g).Payload)
  (wire : ℕ → Page A E 4 33 3029804899)
  {pub : Public} {proof : ByteArray} {messages : Array Message} {full : Array Fq} {z : Array ℤ}
  {zMax rice : ℕ} (layout : pub.layout = layout24 zMax rice)
  (scripted : script pub.layout pub.plan = .ok pub.ops)
  (cp : Checkpoints E pub proof messages full z)

local notation "state" => foldState pub proof messages
include layout scripted cp

theorem presented₀ {result : Option ((List E × E) × (List E × E))}
    (run : ((tier₀ s Page.read d payload).check (wire 75)
      (fun b => batchChallenge root (state 0) 0 b.1 b.2) (fun _ => 0)).Runs
        (rootMoves pub proof messages E) result)
    (reads : ReadPath E pub proof messages 76 (rootMoves pub proof messages E))
    (cells : ∀ j ≤ 73, (wire (76 + j)).cells = cellsOf (rootMoves pub proof messages E) j) :
    Presented pub proof messages (tier₀ s Page.read d payload) wire 75
      (fun b => batchChallenge root (state 0) 0 b.1 b.2) (rootMoves pub proof messages E) := by
  refine presented_of_cells rfl run reads packs₀ ?_
  rw [count_eq, (drawCounts_of_checkpoints layout scripted cp).draws₀]
  exact cells

theorem presented₁ {result : Option (List E × E)}
    (run : ((tier₁ s Page.read d).check (wire 150)
      (fun b => batchChallenge offload (state 1) 1 b.1 b.2) (fun _ => 0)).Runs
        (foldMoves pub proof messages E 1) result)
    (reads : ReadPath E pub proof messages 151 (foldMoves pub proof messages E 1))
    (cells : ∀ j ≤ 72, (wire (151 + j)).cells = cellsOf (foldMoves pub proof messages E 1) j) :
    Presented pub proof messages (tier₁ s Page.read d) wire 150
      (fun b => batchChallenge offload (state 1) 1 b.1 b.2) (foldMoves pub proof messages E 1) := by
  refine presented_of_cells rfl run reads (packs₁ layout scripted cp.replayed) ?_
  rw [count_eq, (drawCounts_of_checkpoints layout scripted cp).draws₁]
  exact cells

theorem presented₂ {result : Option (List E × E × E)}
    (run : ((tier₂ s Page.read d).check (wire 223)
      (packingChallenge (state 2)) (fun _ => 0)).Runs
        (joinedMoves pub proof messages E (some .third)) result)
    (reads : ReadPath E pub proof messages 224 (joinedMoves pub proof messages E (some .third)))
    (cells : ∀ j ≤ 86, (wire (224 + j)).cells = cellsOf (joinedMoves pub proof messages E (some .third)) j) :
    Presented pub proof messages (tier₂ s Page.read d) wire 223
      (packingChallenge (state 2)) (joinedMoves pub proof messages E (some .third)) := by
  refine presented_of_cells rfl run reads (packsJoined layout scripted cp.replayed (some .third)) ?_
  rw [count_eq, (drawCounts_of_checkpoints layout scripted cp).draws₂]
  exact cells

theorem presented₃ {result : Option (List E × E × E)}
    (run : ((tier₃ s Page.read d).check (wire 310)
      (traceChallenge (state 3) 3 trace₃.shape) (fun _ => 0)).Runs
        (joinedMoves pub proof messages E (some .fourth)) result)
    (reads : ReadPath E pub proof messages 311 (joinedMoves pub proof messages E (some .fourth)))
    (cells : ∀ j ≤ 84, (wire (311 + j)).cells = cellsOf (joinedMoves pub proof messages E (some .fourth)) j) :
    Presented pub proof messages (tier₃ s Page.read d) wire 310
      (traceChallenge (state 3) 3 trace₃.shape) (joinedMoves pub proof messages E (some .fourth)) := by
  refine presented_of_cells rfl run reads (packsJoined layout scripted cp.replayed (some .fourth)) ?_
  rw [count_eq, (drawCounts_of_checkpoints layout scripted cp).draws₃]
  exact cells

theorem presented₄ {result : Option (List E × E × E)}
    (run : ((tier₄ s Page.read d).check (wire 395)
      (traceChallenge (state 4) 4 trace₄.shape) (fun _ => 0)).Runs
        (joinedMoves pub proof messages E (some .fifth)) result)
    (reads : ReadPath E pub proof messages 396 (joinedMoves pub proof messages E (some .fifth)))
    (cells : ∀ j ≤ 77, (wire (396 + j)).cells = cellsOf (joinedMoves pub proof messages E (some .fifth)) j) :
    Presented pub proof messages (tier₄ s Page.read d) wire 395
      (traceChallenge (state 4) 4 trace₄.shape) (joinedMoves pub proof messages E (some .fifth)) := by
  refine presented_of_cells rfl run reads (packsJoined layout scripted cp.replayed (some .fifth)) ?_
  rw [count_eq, (drawCounts_of_checkpoints layout scripted cp).draws₄]
  exact cells

theorem presented₅ {result : Option (List E × E × E)}
    (run : ((tier₅ s Page.read d).check (wire 473)
      (traceChallenge (state 5) 5 trace₅.shape) (fun _ => 0)).Runs
        (joinedMoves pub proof messages E none) result)
    (reads : ReadPath E pub proof messages 474 (joinedMoves pub proof messages E none))
    (cells : ∀ j ≤ 93, (wire (474 + j)).cells = cellsOf (joinedMoves pub proof messages E none) j) :
    Presented pub proof messages (tier₅ s Page.read d) wire 473
      (traceChallenge (state 5) 5 trace₅.shape) (joinedMoves pub proof messages E none) := by
  refine presented_of_cells rfl run reads (packsJoined layout scripted cp.replayed none) ?_
  rw [count_eq, (drawCounts_of_checkpoints layout scripted cp).draws₅]
  exact cells

#audit_axioms ProtogaLattice.Akita.Fresh24.W24Link.CellPath.presented₀
#audit_axioms ProtogaLattice.Akita.Fresh24.W24Link.CellPath.presented₁
#audit_axioms ProtogaLattice.Akita.Fresh24.W24Link.CellPath.presented₂
#audit_axioms ProtogaLattice.Akita.Fresh24.W24Link.CellPath.presented₃
#audit_axioms ProtogaLattice.Akita.Fresh24.W24Link.CellPath.presented₄
#audit_axioms ProtogaLattice.Akita.Fresh24.W24Link.CellPath.presented₅

end ProtogaLattice.Akita.Fresh24.W24Link.CellPath
