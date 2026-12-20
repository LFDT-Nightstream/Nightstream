import W24FieldReadoutPresentation
import W24SparseReadout

/-! Akita Theorem 10.45. These page checks inspect the transmitted fields
and the verifier's readouts without inspecting any extraction randomness. -/

set_option autoImplicit false
set_option maxRecDepth 8192
set_option maxHeartbeats 1000000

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
  (wire : ℕ → Wire) (pub : Public) (proof : ByteArray) (messages : Array Message)

local notation "state" => foldState pub proof messages
local notation "tailState" => tensorState pub proof messages

open FieldReadout

def Shown {Block : Type} {Ring : Block → Type} {Stmt Brk Wit Weak Result : Type}
    (T : Tier Block Ring Stmt Brk Wit Weak Wire Coord (CodeSlot E) (Option Result) Table)
    (a : ℕ) (c : (i : Block) → Ring i) (path : List NightstreamFPrime.Spec.Compression.Game.Move)
    (sent computed : Result) : Prop :=
  Presented pub proof messages T wire a c path ∧ sent = computed

structure PageFields : Prop where
  first : OffloadPayload pub proof messages (d (wire 150))
  second : FoldPayload pub proof messages packing.opening 2
    (d (wire 223)).commit₂ (d (wire 223)).opening₂
  fields₃ : FoldPayload pub proof messages trace₃.opening 3
    (d (wire 310)).commit₃ (d (wire 310)).opening₃
  fields₄ : FoldPayload pub proof messages trace₄.opening 4
    (d (wire 395)).commit₄ (d (wire 395)).opening₄
  fields₅ : FoldPayload pub proof messages trace₅.opening 5
    (d (wire 473)).commit₅ (d (wire 473)).opening₅
  path₀ : Shown wire pub proof messages (tier₀ s read d payload) 75
    (fun b => batchChallenge root (state 0) 0 b.1 b.2) (rootMoves pub proof messages E)
    ((d (wire 149)).witnessRow.result, (d (wire 149)).prefixRow.result)
    (foldResult E (state 0) 0, prefixResult E (state 0))
  path₁ : Shown wire pub proof messages (tier₁ s read d) 150
    (fun b => batchChallenge offload (state 1) 1 b.1 b.2) (foldMoves pub proof messages E 1)
    (d (wire 223)).row₂.result (foldResult E (state 1) 1)
  path₂ : Shown wire pub proof messages (tier₂ s read d) 223
    (packingChallenge (state 2)) (joinedMoves pub proof messages E (some .third))
    ((d (wire 310)).row₃.tensor (d (wire 310)).scale₃) (tensorResult E (tailState (some .third)) 2)
  path₃ : Shown wire pub proof messages (tier₃ s read d) 310
    (traceChallenge (state 3) 3 trace₃.shape) (joinedMoves pub proof messages E (some .fourth))
    ((d (wire 395)).row₄.tensor (d (wire 395)).scale₄) (tensorResult E (tailState (some .fourth)) 3)
  path₄ : Shown wire pub proof messages (tier₄ s read d) 395
    (traceChallenge (state 4) 4 trace₄.shape) (joinedMoves pub proof messages E (some .fifth))
    ((d (wire 473)).row₅.tensor (d (wire 473)).scale₅) (tensorResult E (tailState (some .fifth)) 4)
  path₅ : Shown wire pub proof messages (tier₅ s read d) 473
    (traceChallenge (state 5) 5 trace₅.shape) (joinedMoves pub proof messages E none)
    ((d (wire 567)).rowL.tensor (d (wire 567)).scaleL) (tensorResult E (tailState none) 5)

structure PageCarry : Prop where
  firstHandle : (d (wire 149)).commit₁ = (d (wire 76)).commit₁
  keepPrefix : (d (wire 150)).prefixRow = (d (wire 149)).prefixRow
  keepWitness : (d (wire 150)).witnessRow = (d (wire 149)).witnessRow
  keepCommit : (d (wire 150)).commit₁ = (d (wire 149)).commit₁
  keepOpening : (d (wire 150)).opening₁ = (d (wire 149)).opening₁
  secondHandle : (d (wire 223)).commit₂ = (d (wire 151)).commit₂
  thirdHandle : (d (wire 310)).commit₃ = (d (wire 224)).commit₃
  fourthHandle : (d (wire 395)).commit₄ = (d (wire 311)).commit₄
  fifthHandle : (d (wire 473)).commit₅ = (d (wire 396)).commit₅

variable {s read d payload wire pub proof messages} {p : Path E Wire}

theorem PageFields.presentation (h : PageFields s read d payload p.wire pub proof messages)
    (complete : p.rest.length = 568) (paid : Work.Match read p pub proof messages)
    (ordinary : Decoded pub proof messages p)
    (sparse : Coupling.SparseReadout s read d payload p pub proof messages) :
    ReplayPresentation s read d payload p pub proof messages where
  grind := paid
  first := h.first
  second := h.second
  fields₃ := h.fields₃
  fields₄ := h.fields₄
  fields₅ := h.fields₅
  path₀ := (tier₀_schedule s read d payload).pathMatch band₀ complete ordinary
    sparse.tier₀ h.path₀.1 h.path₀.2
  path₁ := (tier₁_schedule s read d).pathMatch band₁ complete ordinary
    sparse.tier₁ h.path₁.1 h.path₁.2
  path₂ := (tier₂_schedule s read d).pathMatch band₂ complete ordinary
    sparse.tier₂ h.path₂.1 h.path₂.2
  path₃ := (tier₃_schedule s read d).pathMatch band₃ complete ordinary
    sparse.tier₃ h.path₃.1 h.path₃.2
  path₄ := (tier₄_schedule s read d).pathMatch band₄ complete ordinary
    sparse.tier₄ h.path₄.1 h.path₄.2
  path₅ := (tier₅_schedule s read d).pathMatch band₅ complete ordinary
    sparse.tier₅ h.path₅.1 h.path₅.2

omit [DecidableEq E] [Algebra Zq E] [Degree2 E] in
theorem PageCarry.carry (h : PageCarry d p.wire)
    (weight : ∃ r, p.reply 149 = some r ∧
      (d (p.wire 150)).weight = sample (Coord → CodeSlot E) (Fin 2 → E) (view r)) :
    FoldCarry d p :=
  ⟨h.firstHandle, weight, h.keepPrefix, h.keepWitness, h.keepCommit, h.keepOpening,
    h.secondHandle, h.thirdHandle, h.fourthHandle, h.fifthHandle⟩

#audit_axioms ProtogaLattice.Akita.Fresh24.W24Link.PageFields.presentation
#audit_axioms ProtogaLattice.Akita.Fresh24.W24Link.PageCarry.carry

end
end ProtogaLattice.Akita.Fresh24.W24Link
