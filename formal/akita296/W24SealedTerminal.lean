import W24ReplayCountPresentation
import W24SetupKeys
import W24SubmissionSecurity
import W24Terminal

set_option autoImplicit false
set_option maxRecDepth 16384
set_option maxHeartbeats 650000

namespace ProtogaLattice.Akita.Fresh24.Factored.Small.Sealed

open NightstreamFPrime.Spec.Compression.Akita
open NightstreamFPrime.Spec.Compression.Akita.Extract (Page)
open NightstreamFPrime.Spec.Compression.Akita.Replay
open Replayer
open ProtogaLattice.Exec
open Starstream (Transcript opening)
open W24Terminal

attribute [local instance] Circuit.fact_nonSquare_v1

noncomputable section
local notation "K" => Fq2 Memory.fieldModulus 2
local instance : Algebra Zq K := inferInstanceAs (Algebra (ZMod Memory.fieldModulus) K)
local instance : Degree2 K := challengeDegreeTwo

variable {Id : Type} {pub : Public} {proof : ByteArray} {messages : Array Replay.Message}
  {full : Array Fq} {z : Array ℤ} {p : Transcript Id}

structure TerminalFields (pub : Public) (proof : ByteArray) (messages : Array Replay.Message)
    (full : Array Fq) (z : Array ℤ) (p : Transcript Id) : Prop where
  early : (opening (p.wire 474)).state =
    stateFrom (completion pub (before pub proof messages) full) (atStage pub proof messages 399)
  late : opening (p.wire 567) = at567 pub proof messages
    (completion pub (before pub proof messages) full) (opening (p.wire 567))
  nonce : ∃ msg, messages[(prior pub proof messages 5).next]? = some msg ∧
    msg.data = .nonce (Page.read.nonce (p.wire 567)) true
  payload : (opening (p.wire 568)).response = zSource terminal z
  reply : ∃ r, p.reply 567 = some r ∧ Decodes (before pub proof messages) r

theorem TerminalFields.checks {b : Last} {n : ℕ} {s : W24Link.Supply}
    (fields : TerminalFields pub proof messages full z p)
    (h : Materialized K pub proof messages full z b n
      (completion pub (before pub proof messages) full))
    (same : Matches s full)
    (paid : ∀ r, p.reply 567 = some r →
      r none ∈ Extract.workZeros (CodeSlot K) bits) :
    (opening (p.wire 567)).state = (opening (p.wire 474)).state ∧
      W24Link.terminalChecks s Page.read opening p := by
  obtain ⟨m, recorded, contents⟩ := fields.nonce
  obtain ⟨m', seen, actual⟩ := h.grinding.response
  have eq := Option.some.inj (recorded.symm.trans seen)
  subst m'
  have sent : Page.read.nonce (p.wire 567) = n := by
    have hn := contents.symm.trans actual
    injection hn
  obtain ⟨r, got, ok⟩ := fields.reply
  exact h.matching_path (read := Page.read) (d := opening) same p
    (opening (p.wire 567)) fields.early fields.late sent fields.payload got ⟨paid r got, ok⟩

#audit_axioms ProtogaLattice.Akita.Fresh24.Factored.Small.Sealed.TerminalFields.checks

end
end ProtogaLattice.Akita.Fresh24.Factored.Small.Sealed
