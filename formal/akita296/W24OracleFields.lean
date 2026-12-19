import W24OraclePrefix
import W24OraclePresentation

set_option autoImplicit false
set_option maxRecDepth 16384
set_option maxHeartbeats 1200000
namespace ProtogaLattice.Akita.Fresh24.Factored.Small.Ideal

open NightstreamFPrime.Spec.Compression.Akita
open NightstreamFPrime.Spec.Compression.Akita.Extract (Page)
open NightstreamFPrime.Spec.Compression.Akita.Replay
open ProtogaLattice.Exec
open Replayer
open Starstream (Transcript Oracle opening commitment)
open W24Terminal
open W24Link hiding opening
open Work.Law (Stage stage)

attribute [local instance] Circuit.fact_nonSquare_v1
noncomputable section
local notation "K" => PrefixLaw.K
local instance : Algebra Zq K := inferInstanceAs (Algebra (ZMod Memory.fieldModulus) K)
local instance : Degree2 K := challengeDegreeTwo

variable {Id : Type} {pub : Public} {proof : ByteArray} {messages : Array Replay.Message}
  {full : Array Fq} {z : Array ℤ} {p : Transcript Id} {s : Supply}
  {zMax rice : ℕ} (layout : pub.layout = layout24 zMax rice)
  (scripted : script pub.layout pub.plan = .ok pub.ops)
  (replayed : (replay pub pub.ops proof messages).1 = none)

def pages (sub : Submission Id) (n : ℕ) := if n ≤ 568 then sub.pages n else sub.pages 0

theorem frame_pages (sub : Submission Id) (table : Oracle Id) :
    (frame sub table).wire = pages sub := by
  funext k
  unfold pages
  split
  · exact wire sub table ‹_›
  · cases k with
    | zero => omega
    | succ k =>
      have empty : (frame sub table).rest[k]? = none := List.getElem?_eq_none (by rw [complete]; omega)
      rw [Extract.Prefix.wire, empty]
      rfl

structure Display (s : Supply) (sub : Submission Id) (pub : Public) (proof : ByteArray)
    (messages : Array Replay.Message) (full : Array Fq) (z : Array ℤ) : Prop where
  root : (opening (pages sub 75)).opening₀ = W24Link.rootOpening pub proof messages
  nonce : Nonces sub pub proof messages
  carry : PageCarry opening (pages sub)
  fieldRows : PageFields s Page.read opening commitment (pages sub) pub proof messages
  early : (opening (pages sub 474)).state =
    stateFrom (completion pub (before pub proof messages) full) (atStage pub proof messages 399)
  late : opening (pages sub 567) = at567 pub proof messages
    (completion pub (before pub proof messages) full) (opening (pages sub 567))
  lastNonce : ∃ msg, messages[(prior pub proof messages 5).next]? = some msg ∧
    msg.data = .nonce (Page.read.nonce (pages sub 567)) true
  response : (opening (pages sub 568)).response = zSource terminal z

include layout scripted replayed in
private theorem weight_at {kind : Coupling.Kind} (position : kind.position = 149)
    {r : Ideal.Reply} {u : kind.Bytes} (values : kind.Reads r u)
    (input : kind.Squeezes pub proof messages u)
    (data : Data K) (fields : OffloadPayload pub proof messages data) :
    data.weight = Extract.sample (Coord → CodeSlot K) (Fin 2 → K) (Extract.view r) := by
  have h : kind = .field 149 (by decide) (by decide) (by decide) :=
    Coupling.Kind.position_injective position
  subst kind
  exact FieldCoupling.weightDraw layout scripted replayed values input.1 input.2 data fields

variable {sub : Submission Id} (aux : Source Id) (table : Oracle Id)

include layout scripted replayed in
theorem weight (input : Inputs sub (feed aux table) pub proof messages)
    (data : Data K) (fields : OffloadPayload pub proof messages data) :
    ∃ r, (frame sub table).reply 149 = some r ∧
      data.weight = Extract.sample (Coord → CodeSlot K) (Fin 2 → K) (Extract.view r) := by
  let i : Stage := ⟨74, by decide⟩
  have eq : stage i = 149 := rfl
  exact ⟨_, reply sub table (by decide : 149 < 568),
    weight_at layout scripted replayed ((Coupling.position i).trans eq)
      (read_stream sub aux table i) (input i) data fields⟩

include layout scripted in
theorem Display.fields (check : Checkpoints K pub proof messages full z)
    (input : Inputs sub (feed aux table) pub proof messages)
    (h : Display s sub pub proof messages full z) :
    Sealed.Fields s pub proof (frame sub table) := by
  obtain ⟨paid, decoded⟩ := work sub aux table layout scripted check.replayed h.nonce input
  have sparse := Coupling.sparseReadout s Page.read opening commitment (frame sub table)
    layout scripted check.replayed (complete sub table) decoded
  have shown := h.fieldRows
  have carry := h.carry
  rw [← frame_pages sub table] at shown carry
  refine ⟨carry.carry (weight layout scripted check.replayed aux table input _ shown.first), ?_, ?_⟩
  · intro ms seen
    rw [check.decoded] at seen
    cases seen
    exact ⟨by rw [frame_pages]; exact h.root, shown.presentation (complete sub table) paid decoded sparse⟩
  · intro ms setup response seen got accepted
    rw [check.decoded] at seen
    cases seen
    rw [check.terminalSetup] at got
    cases got
    change Golomb.decode pub.layout.terminal.params
      (terminalMessagesIn (stateBefore pub proof messages pub.ops (pub.ops.size - 1)) 6).payload =
        some response at accepted
    rw [check.response] at accepted
    cases accepted
    refine ⟨?_, ?_, ?_, ?_, sparse.terminal⟩ <;> rw [frame_pages]
    · exact h.early
    · exact h.late
    · exact h.lastNonce
    · exact h.response

#audit_axioms ProtogaLattice.Akita.Fresh24.Factored.Small.Ideal.frame_pages
#audit_axioms ProtogaLattice.Akita.Fresh24.Factored.Small.Ideal.weight
#audit_axioms ProtogaLattice.Akita.Fresh24.Factored.Small.Ideal.Display.fields

end
end ProtogaLattice.Akita.Fresh24.Factored.Small.Ideal
