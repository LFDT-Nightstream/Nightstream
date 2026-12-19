import W22Checks
import W22NativeMoves

set_option autoImplicit false
set_option maxRecDepth 8192
set_option maxHeartbeats 800000

namespace ProtogaLattice.Akita.W22.Native

open NightstreamFPrime.Spec.Compression.Akita
open NightstreamFPrime.Spec.Compression.Akita.Extract
open NightstreamFPrime.Spec.Compression.Akita.Replay
open Replayer
open Fresh24.W24Link (foldResult tensorResult)

noncomputable section

section Statements

variable (pub : Public) (state : Fin 6 → Replayer) (E : Type) [Field E] [Algebra Zq E] [Degree2 E]

def rootStatementIn : root.Statement E :=
  batchStatementFor root (foldSetup pub 0) (claimPointIn (state 0) 0) (dataIn pub (state 0) 0)
    (fun k => .root (groupOrder 1 k).val) (rowsIn (state 0) 0 (fold22 0)) (claimsIn (state 0) 0 (fold22 0))

def packingStatementIn (stage : PackingStage) : Statement stage.spec.opening E :=
  let ℓ := stage.level
  let F := fold22 ℓ
  packStatementFor stage.spec.opening (foldSetup pub ℓ) (claimPointIn (state ℓ) ℓ 0)
    (dataIn pub (state ℓ) ℓ) .witness (rowsIn (state ℓ) ℓ F) (claimsIn (state ℓ) ℓ F)

def traceStatementIn (stage : TraceStage) : TraceStatement stage.spec.opening E :=
  let ℓ := stage.level
  let F := fold22 ℓ
  traceStatementFor stage.spec.opening (by cases stage <;> decide) (foldSetup pub ℓ)
    (traceValuesIn (state ℓ) ℓ F) (dataIn pub (state ℓ) ℓ) .witness
    (rowsIn (state ℓ) ℓ F) (claimsIn (state ℓ) ℓ F)

end Statements

variable {E Wire : Type} [Field E] [Algebra Zq E] [Degree2 E]
    (s : Supply) (d : Wire → Data E) (payload : Wire → (g : Fin 1) → (root.shape g).Payload)
    (p : Path E Wire) (pub : Public) (state : Fin 6 → Replayer) (last : Replayer)

structure FoldStatements : Prop where
  statement₀ : rootStatementIn pub state E =
    (claim₀ d payload (p.wire 71)).statement (keys s) (Batch.OpenKey.ofSetup s root)
  statement₁ : packingStatementIn pub state E .first =
    (claim₁ d (p.wire 123)).statement (Key.ofSetup s level₁.shape) (OpeningKey.ofSetup s level₁.opening)
  statement₂ : packingStatementIn pub state E .second =
    (claim₂ d (p.wire 171)).statement (Key.ofSetup s level₂.shape) (OpeningKey.ofSetup s level₂.opening)
  statement₃ : traceStatementIn pub state E .third =
    (claim₃ d (p.wire 237)).statement (Key.ofSetup s trace₃.shape) (OpeningKey.ofSetup s trace₃.opening)
  statement₄ : traceStatementIn pub state E .fourth =
    (claim₄ d (p.wire 318)).statement (Key.ofSetup s trace₄.shape) (OpeningKey.ofSetup s trace₄.opening)
  statement₅ : traceStatementIn pub state E .fifth =
    (claim₅ d (p.wire 412)).statement (Key.ofSetup s trace₅.shape) (OpeningKey.ofSetup s trace₅.opening)

structure FoldResults : Prop where
  result₀ : (d (p.wire 123)).row₁.result = foldResult E (state 0) 0
  result₁ : (d (p.wire 171)).row₂.result = foldResult E (state 1) 1
  result₂ : (d (p.wire 237)).row₃.tensor (d (p.wire 237)).scale₃ = tensorResult E (state 3) 2
  result₃ : (d (p.wire 318)).row₄.tensor (d (p.wire 318)).scale₄ = tensorResult E (state 4) 3
  result₄ : (d (p.wire 412)).row₅.tensor (d (p.wire 412)).scale₅ = tensorResult E (state 5) 4
  result₅ : (d (p.wire 506)).rowL.tensor (d (p.wire 506)).scaleL = tensorResult E last 5

structure FoldLinks : Prop where
  firstHandle : (d (p.wire 123)).commit₁ = (d (p.wire 72)).commit₁
  secondHandle : (d (p.wire 171)).commit₂ = (d (p.wire 124)).commit₂
  thirdHandle : (d (p.wire 237)).commit₃ = (d (p.wire 172)).commit₃
  fourthHandle : (d (p.wire 318)).commit₄ = (d (p.wire 238)).commit₄
  fifthHandle : (d (p.wire 412)).commit₅ = (d (p.wire 319)).commit₅
  innerState : (d (p.wire 506)).state = (d (p.wire 413)).state

end
end ProtogaLattice.Akita.W22.Native
