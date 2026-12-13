import W24SetupKeys
import W24ReplayCountLevels

set_option autoImplicit false
set_option maxRecDepth 8192
set_option maxHeartbeats 650000

namespace ProtogaLattice.Akita.Fresh24.W24Link

open NightstreamFPrime.Spec.Compression.Game (Move)
open NightstreamFPrime.Spec.Compression.Akita
open NightstreamFPrime.Spec.Compression.Akita.Extract
open NightstreamFPrime.Spec.Compression.Akita.Replay
open NightstreamFPrime.Spec.Checkpoint
open Replayer

noncomputable section

structure MatchedPath {Wire Slot Result : Type} [Fintype Slot]
    {Block : Type} {Ring : Block → Type} {Stmt Brk Wit Weak : Type}
    (T : Tier Block Ring Stmt Brk Wit Weak Wire Coord Slot (Option Result) Table)
    (p : Prefix Wire (Reply Slot) 568) (start stop : ℕ)
    (challenge : (b : Block) → Ring b) (path : List Move) (wireValue replayValue : Result) : Prop where
  slice : PresentsFold T p start stop challenge path
  result : wireValue = replayValue

variable {E Wire : Type} [Field E] [Fintype E] [DecidableEq E] [Algebra Zq E] [Degree2 E]
  (s : Supply) (read : Reader Wire) (d : Wire → Data E)
  (payload : Wire → (g : Fin 1) → (root.shape g).Payload)
  (p : Path E Wire) (pub : Public) (proof : ByteArray) (messages : Array Message)

local notation "state" => foldState pub proof messages
local notation "tailState" => tensorState pub proof messages

structure ReplayPresentation : Prop where
  first : OffloadPayload pub proof messages (d (p.wire 150))
  second : FoldPayload pub proof messages packing.opening 2
    (d (p.wire 223)).commit₂ (d (p.wire 223)).opening₂
  fields₃ : FoldPayload pub proof messages trace₃.opening 3
    (d (p.wire 310)).commit₃ (d (p.wire 310)).opening₃
  fields₄ : FoldPayload pub proof messages trace₄.opening 4
    (d (p.wire 395)).commit₄ (d (p.wire 395)).opening₄
  fields₅ : FoldPayload pub proof messages trace₅.opening 5
    (d (p.wire 473)).commit₅ (d (p.wire 473)).opening₅
  path₀ : MatchedPath (tier₀ s read d payload) p 75 149
    (fun b => batchChallenge root (state 0) 0 b.1 b.2) (rootMoves pub proof messages E)
    ((d (p.wire 149)).witnessRow.result, (d (p.wire 149)).prefixRow.result)
    (foldResult E (state 0) 0, prefixResult E (state 0))
  path₁ : MatchedPath (tier₁ s read d) p 150 223
    (fun b => batchChallenge offload (state 1) 1 b.1 b.2) (foldMoves pub proof messages E 1)
    (d (p.wire 223)).row₂.result (foldResult E (state 1) 1)
  path₂ : MatchedPath (tier₂ s read d) p 223 310
    (packingChallenge (state 2)) (joinedMoves pub proof messages E (some .third))
    ((d (p.wire 310)).row₃.tensor (d (p.wire 310)).scale₃) (tensorResult E (tailState (some .third)) 2)
  path₃ : MatchedPath (tier₃ s read d) p 310 395
    (traceChallenge (state 3) 3 trace₃.shape) (joinedMoves pub proof messages E (some .fourth))
    ((d (p.wire 395)).row₄.tensor (d (p.wire 395)).scale₄) (tensorResult E (tailState (some .fourth)) 3)
  path₄ : MatchedPath (tier₄ s read d) p 395 473
    (traceChallenge (state 4) 4 trace₄.shape) (joinedMoves pub proof messages E (some .fifth))
    ((d (p.wire 473)).row₅.tensor (d (p.wire 473)).scale₅) (tensorResult E (tailState (some .fifth)) 4)
  path₅ : MatchedPath (tier₅ s read d) p 473 567
    (traceChallenge (state 5) 5 trace₅.shape) (joinedMoves pub proof messages E none)
    ((d (p.wire 567)).rowL.tensor (d (p.wire 567)).scaleL) (tensorResult E (tailState none) 5)

variable {s read d payload p pub proof messages} {full : Array Fq} {z : Array ℤ}

theorem complete_of_reply {Wire Reply : Type} {t : Prefix Wire Reply 568}
    {r : Reply} (answered : t.reply 567 = some r) : t.rest.length = 568 := by
  have short := t.short
  by_contra h
  have missing : t.rest.length ≤ 567 := by omega
  simp [Prefix.reply, List.getElem?_eq_none missing] at answered

omit [DecidableEq E] in
theorem complete_of_terminal (lastRun : terminalChecks s read d p) : p.rest.length = 568 := by
  obtain ⟨_, _, _, answered, _⟩ := lastRun
  exact complete_of_reply answered

theorem ReplayPresentation.toFieldPresentation {zMax rice : ℕ}
    (h : ReplayPresentation s read d payload p pub proof messages)
    (bound : ReplayKeys s pub proof messages E)
    (rows : selectedPayload pub.setupRows = (reg s).1)
    (layout : pub.layout = layout24 zMax rice)
    (scripted : script pub.layout pub.plan = .ok pub.ops)
    (cp : Checkpoints E pub proof messages full z)
    (complete : p.rest.length = 568) :
    FieldPresentation s read d payload p pub proof messages := by
  have n := drawCounts_of_checkpoints layout scripted cp
  exact ⟨complete, ⟨h.first, bound.first.1, bound.first.2, rows⟩,
    ⟨h.second, bound.second.1, bound.second.2⟩,
    ⟨h.fields₃, (bound.traces .third).1, (bound.traces .third).2⟩,
    ⟨h.fields₄, (bound.traces .fourth).1, (bound.traces .fourth).2⟩,
    ⟨h.fields₅, (bound.traces .fifth).1, (bound.traces .fifth).2⟩,
    ⟨h.path₀.slice, n.draws₀, h.path₀.result⟩,
    ⟨h.path₁.slice, n.draws₁, h.path₁.result⟩,
    ⟨h.path₂.slice, n.draws₂, h.path₂.result⟩,
    ⟨h.path₃.slice, n.draws₃, h.path₃.result⟩,
    ⟨h.path₄.slice, n.draws₄, h.path₄.result⟩,
    ⟨h.path₅.slice, n.draws₅, h.path₅.result⟩⟩

theorem ReplayPresentation.of_accept {zMax rice : ℕ}
    (h : ReplayPresentation s read d payload p pub.sealed proof messages)
    (output : Pages.replay pub.seed = some s)
    (rows : selectedPayload pub.setupRows = (reg s).1)
    (layout : pub.layout = layout24 zMax rice)
    (accepted : verifyProof pub proof = .verdict .accept)
    (decoded : decode pub.ops proof = .ok (messages, 0))
    (lastRun : terminalChecks s read d p) :
    FieldPresentation s read d payload p pub.sealed proof messages := by
  obtain ⟨_, ms, f, response, cp⟩ := checkpointsOfAccept E pub proof layout accepted
  have same : ms = messages := congrArg Prod.fst (Except.ok.inj (cp.decoded.symm.trans decoded))
  subst ms
  have scripted := verifyProof_scripted ((verifyProof_accept_iff pub proof).mp accepted).2
  exact h.toFieldPresentation (replayKeys s pub proof messages E output) rows
    layout scripted cp (complete_of_terminal lastRun)

#audit_axioms ProtogaLattice.Akita.Fresh24.W24Link.complete_of_reply
#audit_axioms ProtogaLattice.Akita.Fresh24.W24Link.complete_of_terminal
#audit_axioms ProtogaLattice.Akita.Fresh24.W24Link.ReplayPresentation.toFieldPresentation
#audit_axioms ProtogaLattice.Akita.Fresh24.W24Link.ReplayPresentation.of_accept

end
end ProtogaLattice.Akita.Fresh24.W24Link
