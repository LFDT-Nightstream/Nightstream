import W24SetupPin
import W24SealedTerminal

set_option autoImplicit false
set_option maxRecDepth 16384
set_option maxHeartbeats 1600000

namespace ProtogaLattice.Akita.Fresh24.Factored.Small.Sealed

open NightstreamFPrime.Spec.Compression.Akita
open NightstreamFPrime.Spec.Compression.Akita.Extract (Page)
open NightstreamFPrime.Spec.Compression.Akita.Replay
open Replayer
open ProtogaLattice.Exec
open Starstream (Transcript opening)
open W24Terminal
open DirectBytes (Draws)
open W24Link (Supply reg)

attribute [local instance] Circuit.fact_nonSquare_v1

noncomputable section
local notation "K" => Fq2 Memory.fieldModulus 2
local instance : Algebra Zq K := inferInstanceAs (Algebra (ZMod Memory.fieldModulus) K)
local instance : Degree2 K := challengeDegreeTwo

variable {Id : Type} {s : Supply} {pub : Public} {proof : ByteArray} {p : Transcript Id}

structure Fields (s : Supply) (pub : Public) (proof : ByteArray) (p : Transcript Id) : Prop where
  carry : W24Link.FoldCarry opening p
  folds : ∀ messages, Replay.decode pub.ops proof = .ok (messages, 0) →
    (opening (p.wire 75)).opening₀ = W24Link.rootOpening pub proof messages ∧
    W24Link.ReplayPresentation s Page.read opening Starstream.commitment p pub proof messages
  terminal : ∀ messages full z, Replay.decode pub.ops proof = .ok (messages, 0) →
    pub.setupFor pub.layout.terminal.setupCount = some full →
    Golomb.decode pub.layout.terminal.params
      (terminalMessagesIn (before pub proof messages) 6).payload = some z →
    TerminalFields pub proof messages full z p

theorem suffix_of_group {Id : Type} {s : Supply} {p : Transcript Id} {zMax rice : ℕ}
    (pub : Public) (proof witness : ByteArray) (rho : List K) (v : K)
    (layout : pub.layout = layout24 zMax rice)
    (setup : Pages.replay pub.seed = some s)
    (rows : selectedPayload pub.setupRows = (reg s).1)
    (group : pub.groups = #[openingGroup witness rho v])
    (committed : Starstream.commitment (p.wire 75) = fun i => payloadOf (root.shape i).chain _ _
      (commitmentRows witness (payloadCoefficients (root.shape i))))
    (point : (opening (p.wire 75)).row₀.coords = rho)
    (value : (opening (p.wire 75)).row₀.value = v)
    (accepted : verifyProof pub proof = .verdict .accept)
    (fields : Fields s pub.sealed proof p) :
    Suffix s p := by
  obtain ⟨ms, full, z, _, _, h⟩ := ofReplay K pub proof layout accepted
  have cp := h.checkpoints
  have scripted := verifyProof_scripted ((verifyProof_accept_iff pub proof).mp accepted).2
  have bound := W24Link.replayKeys s pub proof ms K setup
  obtain ⟨opened, displayed⟩ : _ ∧ W24Link.ReplayPresentation s Extract.Page.read opening
    Starstream.commitment p pub.sealed proof ms := fields.folds ms cp.decoded
  have rootMatch := W24Link.rootStatement_of_group s opening Starstream.commitment (p.wire 75)
    pub proof layout accepted cp.decoded group bound.rootKeys committed opened point value
  have t := fields.terminal ms full z cp.decoded cp.terminalSetup cp.response
  obtain ⟨state, last⟩ := t.checks h (Pages.terminal_match pub setup layout cp.terminalSetup)
    (fun _ got => displayed.grind.terminal_paid layout scripted cp got)
  have links : W24Link.FoldLinks opening p :=
    ⟨fields.carry, fun _ got => displayed.grind.weight_paid layout scripted cp got, state⟩
  obtain ⟨_, answered, _⟩ := t.reply
  have shownFields := displayed.toFieldPresentation bound rows
    layout scripted cp (W24Link.complete_of_reply answered)
  exact W24Link.checks_of_checkpoints (E := K) (pub := pub.sealed)
    (value := Starstream.value) (point := Starstream.point) layout scripted cp rootMatch rfl rfl
    (shownFields.presentation layout scripted cp links) links last

#audit_axioms ProtogaLattice.Akita.Fresh24.Factored.Small.Sealed.suffix_of_group
variable (registry : Id → Compact.Statement) {raw : ByteArray}
  {a : Body registry raw p} {draws : Draws}

theorem suffix_of_replay {zMax rice : ℕ} (pub : Public)
    (layout : pub.layout = layout24 zMax rice)
    (setup : Pages.replay pub.seed = some s)
    (rows : selectedPayload pub.setupRows = (reg s).1)
    (checks : PrefixChecks registry p a draws)
    (group : pub.groups = #[(a.expand draws).statement draws])
    (accepted : verifyProof pub a.akita.payload = .verdict .accept)
    (fields : Fields s pub.sealed a.akita.payload p) :
    Suffix s p := by
  exact suffix_of_group pub a.akita.payload a.witness.payload (List.ofFn draws.main) a.value
    layout setup rows group checks.last checks.pointAt checks.valueAt accepted fields

def Accepts (s : Supply) (raw : ByteArray) (p : Transcript Id) : Prop :=
  ∃ (a : Body registry raw p) (draws : Draws) (pub : Public) (zMax rice : ℕ),
    PrefixChecks registry p a draws ∧
    pub.layout = layout24 zMax rice ∧ Pages.replay pub.seed = some s ∧
    selectedPayload pub.setupRows = (reg s).1 ∧
    pub.groups = #[(a.expand draws).statement draws] ∧
    verifyProof pub a.akita.payload = .verdict .accept ∧
    Fields s pub.sealed a.akita.payload p

theorem to_clear (accepted : Accepts registry s raw p) : ClearAccepts registry s raw p := by
  obtain ⟨a, draws, pub, _, _, checks, layout, setup, rows, group, ok, fields⟩ := accepted
  exact ⟨a, draws, checks, suffix_of_replay registry pub layout setup rows checks group ok fields⟩

theorem to_typed (accepted : Accepts registry s raw p) :
    Starstream.Accepted registry s p :=
  Small.to_typed registry s (to_clear registry accepted)

def Pinned (s : Supply) : Prop :=
  Pages.replay Replay.Setup.sampleSeed = some s ∧
  selectedPayload verifierRows = (reg s).1

theorem pin_exists (certificate : SeedCommit.checkRegistry = true) : ∃ s, Pinned s := by
  obtain ⟨s, output, same⟩ := W24Link.pinnedReplay certificate
  exact ⟨s, output, same⟩

theorem of_pinned {source : Public} {zMax rice : ℕ} (pin : Pinned s)
    (selected : withPinnedPrefix source verifierRegistry offloadSlot = some pub)
    (layout : pub.layout = layout24 zMax rice)
    (checks : PrefixChecks registry p a draws)
    (group : pub.groups = #[(a.expand draws).statement draws])
    (accepted : verifyProof pub a.akita.payload = .verdict .accept)
    (fields : Fields s pub.sealed a.akita.payload p) :
    Accepts registry s raw p := by
  obtain ⟨seed, _, slot⟩ := withPinnedPrefix_fields selected
  have rows : pub.setupRows = verifierRows := Option.some.inj (slot.symm.trans offloadSlot_rows.1)
  exact ⟨a, draws, pub, zMax, rice, checks, layout, seed.symm ▸ pin.1,
    (congrArg selectedPayload rows).trans pin.2, group, accepted, fields⟩

#audit_axioms ProtogaLattice.Akita.Fresh24.Factored.Small.Sealed.pin_exists
#audit_axioms ProtogaLattice.Akita.Fresh24.Factored.Small.Sealed.of_pinned
#audit_axioms ProtogaLattice.Akita.Fresh24.Factored.Small.Sealed.suffix_of_replay
#audit_axioms ProtogaLattice.Akita.Fresh24.Factored.Small.Sealed.to_clear
#audit_axioms ProtogaLattice.Akita.Fresh24.Factored.Small.Sealed.to_typed

end
end ProtogaLattice.Akita.Fresh24.Factored.Small.Sealed
