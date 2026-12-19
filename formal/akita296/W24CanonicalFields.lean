import W24CanonicalCells
import W24CanonicalData
import W24ReadMovesAll
import W24SetupKeys

/-! Akita §10.3. Derive the verifier's page checks by reading the
recorded messages and draws of each W24 level. -/

set_option autoImplicit false
set_option maxRecDepth 16384
set_option maxHeartbeats 1800000

namespace ProtogaLattice.Akita.Fresh24.W24Link.Canonical

open NightstreamFPrime.Spec.Compression.Game (Move)
open NightstreamFPrime.Spec.Compression.Akita
open NightstreamFPrime.Spec.Compression.Akita.Extract
open NightstreamFPrime.Spec.Compression.Akita.Replay
open NightstreamFPrime.Spec.Checkpoint
open Replayer

noncomputable section

variable {E A : Type} [Field E] [Fintype E] [DecidableEq E] [Algebra Zq E] [Degree2 E]
  {s : Supply} {d : Page A E 4 33 3029804899 → Data E}
  {payload : Page A E 4 33 3029804899 → (g : Fin 1) → (root.shape g).Payload}
  {p : Path E (Page A E 4 33 3029804899)}
  {pub : Public} {proof : ByteArray} {ms : Array Replay.Message} {full : Array Fq} {z : Array ℤ}
  {zMax rice : ℕ} {early : List Move} {log : W24Terminal.Log} {n : ℕ} {row : Row E 3 7 7 7}

omit [Field E] [Fintype E] [DecidableEq E] [Algebra Zq E] [Degree2 E] in
theorem carry {Wire : Type} {get : Wire → Data E} {wire : ℕ → Wire}
    (h : PageCarry id (fun k => get (wire k))) : PageCarry get wire :=
  ⟨h.firstHandle, h.keepPrefix, h.keepWitness, h.keepCommit, h.keepOpening,
    h.secondHandle, h.thirdHandle, h.fourthHandle, h.fifthHandle⟩

theorem fields
    (layout : pub.layout = layout24 zMax rice)
    (scripted : script pub.layout pub.plan = .ok pub.ops)
    (cp : Checkpoints E pub proof ms full z)
    (bound : ReplayKeys s pub proof ms E)
    (rows : selectedPayload pub.setupRows = (reg s).1)
    (rootMatch : (rootStatementIn pub proof ms E).over s =
      (claim₀ d payload (p.wire 75)).statement (keys s) (Batch.OpenKey.ofSetup s root))
    (data : CanonicalData.Matches pub proof ms log z n row (fun k => d (p.wire k)))
    (parts : Slices early pub proof ms (fun k => (p.wire k).cells)) :
    PageFields s Page.read d payload p.wire pub proof ms := by
  have reads := FieldReadout.readsAll layout scripted cp
  have first := firstStatement_of_fields (s := s) (p := p) (d := d) layout scripted cp
    ⟨data.first, bound.first.1, bound.first.2, rows⟩ data.carry.keepPrefix data.carry.keepWitness data.result₀
  have second := packingStatement_of_fields (s := s) (d := d) (wire := p.wire 223) cp
    ⟨data.second, bound.second.1, bound.second.2⟩ data.result₁
  have third := traceStatement_of_fields (s := s) cp .third (d (p.wire 310)).row₃ (d (p.wire 310)).scale₃
    (by decide) (by decide) (by decide)
    ⟨data.fields₃, (bound.traces .third).1, (bound.traces .third).2⟩ data.result₂
  have fourth := traceStatement_of_fields (s := s) cp .fourth (d (p.wire 395)).row₄ (d (p.wire 395)).scale₄
    (by decide) (by decide) (by decide)
    ⟨data.fields₄, (bound.traces .fourth).1, (bound.traces .fourth).2⟩ data.result₃
  have fifth := traceStatement_of_fields (s := s) cp .fifth (d (p.wire 473)).row₅ (d (p.wire 473)).scale₅
    (by decide) (by decide) (by decide)
    ⟨data.fields₅, (bound.traces .fifth).1, (bound.traces .fifth).2⟩ data.result₄
  refine ⟨data.first, data.second, data.fields₃, data.fields₄, data.fields₅,
    ⟨?_, data.result₀⟩, ⟨?_, data.result₁⟩, ⟨?_, data.result₂⟩, ⟨?_, data.result₃⟩,
    ⟨?_, data.result₄⟩, ⟨?_, data.result₅⟩⟩
  · exact CellPath.presented₀ s d payload p.wire layout scripted cp
      (rootRun s Page.read d payload p cp rootMatch) reads.reads₀ parts.rootCells
  · exact CellPath.presented₁ s d p.wire layout scripted cp
      (firstRun s Page.read d p cp first) reads.reads₁ parts.first
  · exact CellPath.presented₂ s d p.wire layout scripted cp
      (secondRun s Page.read d p layout scripted cp second) reads.reads₂ parts.second
  · exact CellPath.presented₃ s d p.wire layout scripted cp
      (traceRun₃ s Page.read d p layout scripted cp third) reads.reads₃ parts.third
  · exact CellPath.presented₄ s d p.wire layout scripted cp
      (traceRun₄ s Page.read d p layout scripted cp fourth) reads.reads₄ parts.fourth
  · exact CellPath.presented₅ s d p.wire layout scripted cp
      (traceRun₅ s Page.read d p layout scripted cp fifth) reads.reads₅ parts.fifth

#audit_axioms ProtogaLattice.Akita.Fresh24.W24Link.Canonical.carry
#audit_axioms ProtogaLattice.Akita.Fresh24.W24Link.Canonical.fields

end
end ProtogaLattice.Akita.Fresh24.W24Link.Canonical
