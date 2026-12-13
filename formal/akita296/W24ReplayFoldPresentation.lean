import W24ReplayFoldOffload

set_option autoImplicit false
set_option maxRecDepth 8192
set_option maxHeartbeats 2000000

namespace ProtogaLattice.Akita.Fresh24.W24Link

open NightstreamFPrime.Spec.Compression.Game (Move)
open NightstreamFPrime.Spec.Compression.Akita
open NightstreamFPrime.Spec.Compression.Akita.Extract
open NightstreamFPrime.Spec.Compression.Akita.Replay
open NightstreamFPrime.Spec.Checkpoint
open Replayer

noncomputable section

structure PresentedPath {Wire Slot Result : Type} [Fintype Slot]
    {Block : Type} {Ring : Block → Type} {Stmt Brk Wit Weak : Type}
    (T : Tier Block Ring Stmt Brk Wit Weak Wire Coord Slot (Option Result) Table)
    (p : Prefix Wire (Reply Slot) 568) (start stop : ℕ)
    (challenge : (b : Block) → Ring b) (path : List Move) (wireValue replayValue : Result) : Prop where
  slice : PresentsFold T p start stop challenge path
  draws : Factored.count path = stop - (start + 1)
  result : wireValue = replayValue

variable {E Wire : Type} [Field E] [Fintype E] [DecidableEq E] [Algebra Zq E] [Degree2 E]
  (s : Supply) (read : Reader Wire) (d : Wire → Data E)
  (payload : Wire → (g : Fin 1) → (root.shape g).Payload)
  (p : Path E Wire) (pub : Public) (proof : ByteArray) (messages : Array Message)

local notation "state" => foldState pub proof messages
local notation "tailState" => tensorState pub proof messages

structure FieldPresentation : Prop where
  complete : p.rest.length = 568
  first : OffloadFields s pub proof messages (d (p.wire 150))
  second : FoldFields s pub proof messages packing.opening 2
    (d (p.wire 223)).commit₂ (d (p.wire 223)).opening₂
  fields₃ : FoldFields s pub proof messages trace₃.opening 3
    (d (p.wire 310)).commit₃ (d (p.wire 310)).opening₃
  fields₄ : FoldFields s pub proof messages trace₄.opening 4
    (d (p.wire 395)).commit₄ (d (p.wire 395)).opening₄
  fields₅ : FoldFields s pub proof messages trace₅.opening 5
    (d (p.wire 473)).commit₅ (d (p.wire 473)).opening₅
  path₀ : PresentedPath (tier₀ s read d payload) p 75 149
    (fun b => batchChallenge root (state 0) 0 b.1 b.2) (rootMoves pub proof messages E)
    ((d (p.wire 149)).witnessRow.result, (d (p.wire 149)).prefixRow.result)
    (foldResult E (state 0) 0, prefixResult E (state 0))
  path₁ : PresentedPath (tier₁ s read d) p 150 223
    (fun b => batchChallenge offload (state 1) 1 b.1 b.2) (foldMoves pub proof messages E 1)
    (d (p.wire 223)).row₂.result (foldResult E (state 1) 1)
  path₂ : PresentedPath (tier₂ s read d) p 223 310
    (packingChallenge (state 2)) (joinedMoves pub proof messages E (some .third))
    ((d (p.wire 310)).row₃.tensor (d (p.wire 310)).scale₃) (tensorResult E (tailState (some .third)) 2)
  path₃ : PresentedPath (tier₃ s read d) p 310 395
    (traceChallenge (state 3) 3 trace₃.shape) (joinedMoves pub proof messages E (some .fourth))
    ((d (p.wire 395)).row₄.tensor (d (p.wire 395)).scale₄) (tensorResult E (tailState (some .fourth)) 3)
  path₄ : PresentedPath (tier₄ s read d) p 395 473
    (traceChallenge (state 4) 4 trace₄.shape) (joinedMoves pub proof messages E (some .fifth))
    ((d (p.wire 473)).row₅.tensor (d (p.wire 473)).scale₅) (tensorResult E (tailState (some .fifth)) 4)
  path₅ : PresentedPath (tier₅ s read d) p 473 567
    (traceChallenge (state 5) 5 trace₅.shape) (joinedMoves pub proof messages E none)
    ((d (p.wire 567)).rowL.tensor (d (p.wire 567)).scaleL) (tensorResult E (tailState none) 5)

variable {s read d payload p pub proof messages} {full : Array Fq} {z : Array ℤ}

theorem FieldPresentation.presentation {zMax rice : ℕ}
    (h : FieldPresentation s read d payload p pub proof messages)
    (layout : pub.layout = layout24 zMax rice)
    (scripted : script pub.layout pub.plan = .ok pub.ops)
    (cp : Checkpoints E pub proof messages full z) (links : FoldLinks d p) :
    FoldPresentation s read d payload p pub proof messages where
  complete := h.complete
  first := firstStatement_of_fields layout scripted cp h.first links.keepPrefix links.keepWitness h.path₀.result
  second := packingStatement_of_fields cp h.second h.path₁.result
  statement₃ := traceStatement_of_fields cp .third (d (p.wire 310)).row₃ (d (p.wire 310)).scale₃
    (by decide) (by decide) (by decide) h.fields₃ h.path₂.result
  statement₄ := traceStatement_of_fields cp .fourth (d (p.wire 395)).row₄ (d (p.wire 395)).scale₄
    (by decide) (by decide) (by decide) h.fields₄ h.path₃.result
  statement₅ := traceStatement_of_fields cp .fifth (d (p.wire 473)).row₅ (d (p.wire 473)).scale₅
    (by decide) (by decide) (by decide) h.fields₅ h.path₄.result
  slice₀ := h.path₀.slice
  draws₀ := h.path₀.draws
  result₀ := h.path₀.result
  slice₁ := h.path₁.slice
  draws₁ := h.path₁.draws
  result₁ := h.path₁.result
  slice₂ := h.path₂.slice
  draws₂ := h.path₂.draws
  result₂ := h.path₂.result
  slice₃ := h.path₃.slice
  draws₃ := h.path₃.draws
  result₃ := h.path₃.result
  slice₄ := h.path₄.slice
  draws₄ := h.path₄.draws
  result₄ := h.path₄.result
  slice₅ := h.path₅.slice
  draws₅ := h.path₅.draws
  result₅ := h.path₅.result

#audit_axioms ProtogaLattice.Akita.Fresh24.W24Link.FieldPresentation.presentation

open ProtogaLattice.Exec
attribute [local instance] Circuit.fact_nonSquare_v1
local notation "K" => Fq2 Memory.fieldModulus 2
local instance : Algebra Zq K := inferInstanceAs (Algebra (ZMod Memory.fieldModulus) K)
local instance : Degree2 K := challengeDegreeTwo

open DirectBytes (Widths Draws)
open Starstream (Registration Transcript opening registered)

/-- A caller supplies the recorded fields, prefix slices and cross-level wire copies.
The offload, packing and trace links reconstruct the five non-root statements. -/
theorem verifier_of_fields (s : Supply)
    {zMax rice : ℕ} (pub : Public) (proof : ByteArray)
    (layout : pub.layout = layout24 zMax rice)
    (accepted : verifyProof pub proof = .verdict .accept)
    {messages : Array Message} (decoded : decode pub.ops proof = .ok (messages, 0))
    {raw : ByteArray} {widths : Widths} {tails : Factored.Tails}
    {a : Factored.Argument raw widths tails} {draws : Draws}
    {Id A : Type} [Registration A] {registry : Id → A} {p : Transcript Id} {version : Factored.Version}
    (link : a.Linked draws registry p version)
    (ok : a.Checked (registered registry (p.wire 0)) draws)
    (group : pub.groups = #[(a.expand draws).statement draws])
    (key : RootKeys s pub.sealed proof messages)
    (opened : (opening (p.wire 75)).opening₀ = rootOpening pub.sealed proof messages)
    (present : FieldPresentation s Page.read opening Starstream.commitment p pub.sealed proof messages)
    (links : FoldLinks opening p)
    (lastRun : terminalChecks s Page.read opening p) :
    (Starstream.experiment registry s).accept p := by
  obtain ⟨_, ms, full, z, cp⟩ := checkpointsOfAccept K pub proof layout accepted
  have same : ms = messages := congrArg Prod.fst (Except.ok.inj (cp.decoded.symm.trans decoded))
  subst ms
  have scripted := verifyProof_scripted ((verifyProof_accept_iff pub proof).mp accepted).2
  have h := present.presentation layout scripted cp links
  exact verifier_of_linked s pub proof layout accepted decoded link ok group key opened h links lastRun

#audit_axioms ProtogaLattice.Akita.Fresh24.W24Link.verifier_of_fields

end
end ProtogaLattice.Akita.Fresh24.W24Link
