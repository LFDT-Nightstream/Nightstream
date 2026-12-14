import W22StageClaims

/-! # Terminal statement and response on the W22 wire -/

set_option autoImplicit false
set_option maxRecDepth 8192
set_option maxHeartbeats 800000

namespace ProtogaLattice.Akita.W22.Native.Stage

open NightstreamFPrime.Spec.Compression.Akita
open NightstreamFPrime.Spec.Compression.Akita.Extract
open NightstreamFPrime.Spec.Compression.Akita.Replay
open Replayer
open Fresh24.W24Link (Row tensorResult)
open Fresh24.W24Terminal (Last rho factor target)
open private Fresh24.W24Link.segments from W24ReplayFoldFields

noncomputable section

variable {E Wire : Type} [Field E] [Algebra Zq E] [Degree2 E]
    {s : Supply} {pub : Public} {full : Array Fq} {z : Array ℤ}
    {state : Fin 6 → Replayer} {last : Replayer} {hidden : Last}

def terminalClaim (E : Type) [Field E] [Algebra Zq E] [Degree2 E]
    (last : Replayer) (full : Array Fq) (hidden : Last) : TerminalStatement terminal E :=
  TerminalStatement.ofPoint (m := 16) rfl (matrixOf terminal full)
    (stateOf terminal (terminalMessagesIn last 6) hidden.t)
    ((blockPoint terminal (rho last)).map Ext.into)
    ((positionPoint terminal (rho last)).map Ext.into)
    ((packPoint terminal (rho last)).map Ext.into) (factor E last) (target E last)

structure TerminalEvidence (E : Type) [Field E] [Algebra Zq E] [Degree2 E] (pub : Public)
    (last : Replayer) (full : Array Fq) (z : Array ℤ) (hidden : Last) : Prop where
  short : vecNormSq (zSource terminal z) ≤ normTerminal.limit
  digestE : ringDigest pub.digest hidden.e = (terminalMessagesIn last 6).eDigest
  digestT : rowsDigestOf terminal pub.digest hidden.t = (terminalMessagesIn last 6).tDigest
  equations : (terminalClaim E last full hidden).Accepts
    (partialsOf terminal (terminalMessagesIn last 6) hidden.e)
    (challengesOf terminal (terminalChallengesIn last 6)) (zSource terminal z)

theorem terminalEvidence [Fintype E] [DecidableEq E] (cp : ReplayChecks E pub state last full z) :
    ∃ b, TerminalEvidence E pub last full z b := by
  obtain ⟨short, _, _, _, _, _, e, t, de, dt, eq⟩ := cp.terminal
  exact ⟨⟨e, t⟩, short, de, dt, eq⟩

variable {x : Source E} {d : Wire → Data E} {p : Path E Wire}
    (data : ∀ k ≤ 507, d (p.wire k) = pages x k)
    (len : Lengths E x.state x.last)
    (matrix : (Key.ofSetup s terminal).inner = matrixOf terminal full)

include data len matrix

theorem terminal_statement :
    finalStatement s d (p.wire 506) = terminalClaim E x.last full x.hidden := by
  have out := (results data len).result₅
  have coords : (rho x.last).map Ext.into = (d (p.wire 506)).rowL.coords := by
    simpa [Row.tensor, tensorResult, rho, Row.coords] using congrArg Prod.fst out.symm
  obtain ⟨block, position, packed, _⟩ := Fresh24.W24Link.segments _ coords
  have st : (d (p.wire 506)).state =
      stateOf terminal (terminalMessagesIn x.last 6) x.hidden.t := by
    rw [data 506 (by decide)]
    rfl
  have vals : (factor E x.last, target E x.last) =
      ((d (p.wire 506)).scaleL, (d (p.wire 506)).rowL.value) := congrArg Prod.snd out.symm
  unfold finalStatement terminalClaim
  dsimp only
  rw [matrix, st, (Prod.mk.inj vals).1, (Prod.mk.inj vals).2]
  rw [← block, ← position, ← packed]
  rfl

theorem terminal_checks [Fintype E] {read : Reader Wire} {reply : Option Coord → CodeSlot E}
    (ev : TerminalEvidence E pub x.last full x.z x.hidden)
    (valid : read.nonce (p.wire 506) < responseTries)
    (got : p.reply 506 = some reply)
    (paid : reply none ∈ workZeros (CodeSlot E) (foldWorkBits 5 (setBits true 64)))
    (decoded : ∀ i, CodeSlot.kept64 (reply (some (indexL i))) =
      some (challengesOf terminal (terminalChallengesIn x.last 6) i)) :
    terminalChecks s read d p := by
  unfold terminalChecks
  dsimp only
  rw [terminal_statement data len matrix, data 506 (by decide), data 507 (by decide)]
  exact ⟨valid, ev.short, reply, got, paid, _, decoded, ev.equations.inner,
    ev.equations.evaluation, ev.equations.value⟩

end
end ProtogaLattice.Akita.W22.Native.Stage

#audit_axioms ProtogaLattice.Akita.W22.Native.Stage.terminalEvidence
#audit_axioms ProtogaLattice.Akita.W22.Native.Stage.terminal_statement
#audit_axioms ProtogaLattice.Akita.W22.Native.Stage.terminal_checks
