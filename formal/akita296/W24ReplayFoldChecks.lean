import W24ReplayFoldTrace

set_option autoImplicit false
set_option maxRecDepth 8192
set_option maxHeartbeats 2000000

namespace ProtogaLattice.Akita.Fresh24.W24Link

open NightstreamFPrime.Spec.Compression.Akita
open NightstreamFPrime.Spec.Compression.Akita.Extract
open NightstreamFPrime.Spec.Compression.Akita.Replay
open NightstreamFPrime.Spec.Checkpoint
open Replayer

noncomputable section

variable {E Wire : Type} [Field E] [Fintype E] [DecidableEq E] [Algebra Zq E] [Degree2 E]
  (s : Supply) (read : Reader Wire) (d : Wire → Data E)
  (payload : Wire → (g : Fin 1) → (root.shape g).Payload)
  (p : Path E Wire) (pub : Public) (proof : ByteArray) (messages : Array Message)

local notation "state" => foldState pub proof messages
local notation "setup" => foldSetup pub
local notation "tailState" => tensorState pub proof messages

structure FoldPresentation : Prop where
  complete : p.rest.length = 568
  first : firstStatementIn pub proof messages E =
    (claim₁ s d (p.wire 150)).statement (keys₁ s) (Batch.OpenKey.ofSetup s offload)
  second : secondStatementIn pub proof messages E =
    (claim₂ d (p.wire 223)).statement (Key.ofSetup s packing.shape) (OpeningKey.ofSetup s packing.opening)
  statement₃ : traceStatementIn pub proof messages E .third =
    (claim₃ d (p.wire 310)).statement (Key.ofSetup s trace₃.shape) (OpeningKey.ofSetup s trace₃.opening)
  statement₄ : traceStatementIn pub proof messages E .fourth =
    (claim₄ d (p.wire 395)).statement (Key.ofSetup s trace₄.shape) (OpeningKey.ofSetup s trace₄.opening)
  statement₅ : traceStatementIn pub proof messages E .fifth =
    (claim₅ d (p.wire 473)).statement (Key.ofSetup s trace₅.shape) (OpeningKey.ofSetup s trace₅.opening)
  slice₀ : PresentsFold (tier₀ s read d payload) p 75 149
    (fun b => batchChallenge root (state 0) 0 b.1 b.2) (rootMoves pub proof messages E)
  draws₀ : Factored.count (rootMoves pub proof messages E) = 73
  result₀ : ((d (p.wire 149)).witnessRow.result, (d (p.wire 149)).prefixRow.result) =
    (foldResult E (state 0) 0, prefixResult E (state 0))
  slice₁ : PresentsFold (tier₁ s read d) p 150 223
    (fun b => batchChallenge offload (state 1) 1 b.1 b.2) (foldMoves pub proof messages E 1)
  draws₁ : Factored.count (foldMoves pub proof messages E 1) = 72
  result₁ : (d (p.wire 223)).row₂.result =
    foldResult E (state 1) 1
  slice₂ : PresentsFold (tier₂ s read d) p 223 310
    (packingChallenge (state 2)) (joinedMoves pub proof messages E (some .third))
  draws₂ : Factored.count (joinedMoves pub proof messages E (some .third)) = 86
  result₂ : ((d (p.wire 310)).row₃.tensor (d (p.wire 310)).scale₃) =
    tensorResult E (tailState (some .third)) 2
  slice₃ : PresentsFold (tier₃ s read d) p 310 395
    (traceChallenge (state 3) 3 trace₃.shape) (joinedMoves pub proof messages E (some .fourth))
  draws₃ : Factored.count (joinedMoves pub proof messages E (some .fourth)) = 84
  result₃ : ((d (p.wire 395)).row₄.tensor (d (p.wire 395)).scale₄) =
    tensorResult E (tailState (some .fourth)) 3
  slice₄ : PresentsFold (tier₄ s read d) p 395 473
    (traceChallenge (state 4) 4 trace₄.shape) (joinedMoves pub proof messages E (some .fifth))
  draws₄ : Factored.count (joinedMoves pub proof messages E (some .fifth)) = 77
  result₄ : ((d (p.wire 473)).row₅.tensor (d (p.wire 473)).scale₅) =
    tensorResult E (tailState (some .fifth)) 4
  slice₅ : PresentsFold (tier₅ s read d) p 473 567
    (traceChallenge (state 5) 5 trace₅.shape) (joinedMoves pub proof messages E none)
  draws₅ : Factored.count (joinedMoves pub proof messages E none) = 93
  result₅ : ((d (p.wire 567)).rowL.tensor (d (p.wire 567)).scaleL) =
    tensorResult E (tailState none) 5

structure FoldCarry : Prop where
  firstHandle : (d (p.wire 149)).commit₁ = (d (p.wire 76)).commit₁
  weightDraw : ∃ reply, p.reply 149 = some reply ∧
    (d (p.wire 150)).weight = sample (Coord → Replay.CodeSlot E) (Fin 2 → E) (view reply)
  keepPrefix : (d (p.wire 150)).prefixRow = (d (p.wire 149)).prefixRow
  keepWitness : (d (p.wire 150)).witnessRow = (d (p.wire 149)).witnessRow
  keepCommit : (d (p.wire 150)).commit₁ = (d (p.wire 149)).commit₁
  keepOpening : (d (p.wire 150)).opening₁ = (d (p.wire 149)).opening₁
  secondHandle : (d (p.wire 223)).commit₂ = (d (p.wire 151)).commit₂
  thirdHandle : (d (p.wire 310)).commit₃ = (d (p.wire 224)).commit₃
  fourthHandle : (d (p.wire 395)).commit₄ = (d (p.wire 311)).commit₄
  fifthHandle : (d (p.wire 473)).commit₅ = (d (p.wire 396)).commit₅

structure FoldLinks : Prop extends FoldCarry d p where
  weightWork : ∀ reply, p.reply 149 = some reply →
    reply none ∈ workZeros (Replay.CodeSlot E) (Root.rootBits 2)
  innerState : (d (p.wire 567)).state = (d (p.wire 474)).state

structure FoldChecks : Prop where
  setupFold : verifyFold (tier₀ s read d payload) p 75 149
    ((d (p.wire 149)).witnessRow.result, (d (p.wire 149)).prefixRow.result)
  twoGroupFold : verifyFold (tier₁ s read d) p 150 223
    (d (p.wire 223)).row₂.result
  packingFold : verifyFold (tier₂ s read d) p 223 310
    ((d (p.wire 310)).row₃.tensor (d (p.wire 310)).scale₃)
  traceFold₃ : verifyFold (tier₃ s read d) p 310 395
    ((d (p.wire 395)).row₄.tensor (d (p.wire 395)).scale₄)
  traceFold₄ : verifyFold (tier₄ s read d) p 395 473
    ((d (p.wire 473)).row₅.tensor (d (p.wire 473)).scale₅)
  traceFold₅ : verifyFold (tier₅ s read d) p 473 567
    ((d (p.wire 567)).rowL.tensor (d (p.wire 567)).scaleL)

variable {s read d payload p pub proof messages} {full : Array Fq} {z : Array ℤ}

theorem folds_of_checkpoints {zMax rice : ℕ}
    (layout : pub.layout = layout24 zMax rice)
    (scripted : script pub.layout pub.plan = .ok pub.ops)
    (cp : Checkpoints E pub proof messages full z)
    (rootMatch : (rootStatementIn pub proof messages E).over s =
      (claim₀ d payload (p.wire 75)).statement (keys s) (Batch.OpenKey.ofSetup s root))
    (h : FoldPresentation s read d payload p pub proof messages) :
    FoldChecks s read d payload p where
  setupFold := by
    rw [h.result₀]
    exact verifyFold_of_run _ _ h.complete (by decide : 149 ≤ 568) h.slice₀ h.draws₀
      (rootRun s read d payload p cp rootMatch)
  twoGroupFold := by
    rw [h.result₁]
    exact verifyFold_of_run _ _ h.complete (by decide : 223 ≤ 568) h.slice₁ h.draws₁
      (firstRun s read d p cp h.first)
  packingFold := by
    rw [h.result₂]
    exact verifyFold_of_run _ _ h.complete (by decide : 310 ≤ 568) h.slice₂ h.draws₂
      (secondRun s read d p layout scripted cp h.second)
  traceFold₃ := by
    rw [h.result₃]
    exact verifyFold_of_run _ _ h.complete (by decide : 395 ≤ 568) h.slice₃ h.draws₃
      (traceRun₃ s read d p layout scripted cp h.statement₃)
  traceFold₄ := by
    rw [h.result₄]
    exact verifyFold_of_run _ _ h.complete (by decide : 473 ≤ 568) h.slice₄ h.draws₄
      (traceRun₄ s read d p layout scripted cp h.statement₄)
  traceFold₅ := by
    rw [h.result₅]
    exact verifyFold_of_run _ _ h.complete (by decide : 567 ≤ 568) h.slice₅ h.draws₅
      (traceRun₅ s read d p layout scripted cp h.statement₅)

#audit_axioms ProtogaLattice.Akita.Fresh24.W24Link.folds_of_checkpoints

theorem checks_of_checkpoints {zMax rice : ℕ}
    {value : Wire → Fin 1 → E} {point : Wire → Fin 1 → List E}
    (layout : pub.layout = layout24 zMax rice)
    (scripted : script pub.layout pub.plan = .ok pub.ops)
    (cp : Checkpoints E pub proof messages full z)
    (rootMatch : (rootStatementIn pub proof messages E).over s =
      (claim₀ d payload (p.wire 75)).statement (keys s) (Batch.OpenKey.ofSetup s root))
    (rootPoint : point (p.wire 75) 0 = (d (p.wire 75)).row₀.coords)
    (rootValue : value (p.wire 75) 0 = (d (p.wire 75)).row₀.value)
    (h : FoldPresentation s read d payload p pub proof messages)
    (links : FoldLinks d p)
    (lastRun : terminalChecks s read d p) :
    Checks s read d payload value point p := by
  have folds := folds_of_checkpoints layout scripted cp rootMatch h
  obtain ⟨reply, at149, drawn⟩ := links.weightDraw
  exact ⟨h.complete, rootPoint, rootValue, folds.setupFold, links.firstHandle,
    ⟨reply, at149, links.weightWork reply at149, drawn⟩,
    links.keepPrefix, links.keepWitness, links.keepCommit, links.keepOpening, folds.twoGroupFold,
    links.secondHandle, folds.packingFold, links.thirdHandle, folds.traceFold₃, links.fourthHandle,
    folds.traceFold₄, links.fifthHandle, folds.traceFold₅, links.innerState, lastRun⟩

#audit_axioms ProtogaLattice.Akita.Fresh24.W24Link.checks_of_checkpoints

end
end ProtogaLattice.Akita.Fresh24.W24Link
