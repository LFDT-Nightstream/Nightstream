import W24OracleFields
import W24TimelineSponge
import W24OffsetsReplay

/-! DR-034, kind 17. Use the registered W24 seed and offload rows. The
application session function is fixed before the prover chooses its entry. -/

set_option autoImplicit false
set_option maxRecDepth 16384
set_option maxHeartbeats 1500000
namespace ProtogaLattice.Akita.Fresh24.Factored.Small.Ideal

open NightstreamFPrime.Spec.Compression.Akita
open NightstreamFPrime.Spec.Compression.Akita.Replay
open ProtogaLattice.Exec
open Replayer W24Terminal
open Starstream (Oracle)
open W24Link (Supply)
open W24Link.PrefixLaw (K)
open DirectBytes (Draws)
attribute [local instance] Circuit.fact_nonSquare_v1
attribute [local irreducible] Circuit.CompactLane.rowsOf Circuit.CompactLane.slotOn Circuit.CompactLane.slotFC

noncomputable section

local instance : Algebra Zq K := inferInstanceAs (Algebra (ZMod Memory.fieldModulus) K)
local instance : Degree2 K := challengeDegreeTwo

structure Schedule where
  plan : Array Replay.Run
  descriptor : ByteArray
  root : Array RootGroup
  zMax : ℕ
  rice : ℕ

structure Protocol (Id : Type) where
  registry : Id → Compact.Statement
  schedule : Id → Schedule
  session : Id → List UInt8 → Draws → Fin 4 → Zq
  digest : ByteArray → ByteArray := Keccak.sha3_256

def idOf {Id : Type} (sub : Submission Id) := (sub.pages 0).data.1.1

/-- The session label and four little-endian words of `fresh_only::Main::value`. -/
def sessionBytes (words : Fin 4 → Zq) : ByteArray :=
  (List.ofFn words).foldl (fun out x => out ++ le64 x.val) "ProtogaLattice/v1/compress/akita".toUTF8

variable {Id : Type} (cfg : Protocol Id) (s : Supply) (sub : Submission Id)

def statementInput (entry : Id) {raw : ByteArray}
    (a : Argument raw (widths (cfg.registry entry).rows) tails) (draws : Draws)
    (y : W24Link.Coupling.Y) : Public :=
  let plan := cfg.schedule entry
  { layout := layout24 plan.zMax plan.rice
    plan := plan.plan
    session := sessionBytes (cfg.session entry (a.beforeOpening .compact) draws)
    descriptor := plan.descriptor
    groups := #[(a.expand draws).statement draws]
    slot := offloadSlot
    setupRows := verifierRows
    seed := Replay.Setup.sampleSeed
    root := plan.root
    sponge := W24Link.Timeline.sponge y
    digest := cfg.digest }

def publicInput (fs : Source Id) (a : ArgumentOf cfg.registry sub) (draws : Draws) : Public :=
  statementInput cfg (idOf sub) a draws (stream fs sub)

def Consistent (pub : Public) (proof : ByteArray) : Prop :=
  ∀ messages full z, Replay.decode pub.ops proof = .ok (messages, 0) →
    pub.setupFor pub.layout.terminal.setupCount = some full →
    Golomb.decode pub.layout.terminal.params
      (terminalMessagesIn (before pub proof messages) 6).payload = some z →
    Display s sub pub proof messages full z

def Accepts (fs : Source Id) : Prop :=
  ∃ (a : ArgumentOf cfg.registry sub) (draws : Draws),
    let pub := publicInput cfg sub fs a draws
    PrefixChecks cfg.registry (frame sub (initial fs)) a draws ∧
    verifyProof pub a.akita.payload = .verdict .accept ∧
    Consistent s sub pub.sealed a.akita.payload

theorem inputs {pub : Public} {fs : Source Id} {proof : ByteArray} {messages : Array Replay.Message}
    {zMax rice : ℕ} (source : pub.sponge = W24Link.Timeline.sponge (stream fs sub))
    (layout : pub.layout = layout24 zMax rice)
    (scripted : script pub.layout pub.plan = .ok pub.ops)
    (replayed : (replay pub pub.ops proof messages).1 = none) :
    Inputs sub fs pub proof messages := by
  apply W24Link.Timeline.squeezes
  intro i d good
  obtain ⟨kept, pos⟩ := W24Link.Timeline.stateOffset pub proof messages (by rw [source]; rfl)
    layout scripted replayed i d good
  exact ⟨kept.trans (by rw [source]; rfl), pos⟩

theorem to_sealed (pin : Sealed.Pinned s) (aux : Source Id) (table : Oracle Id)
    (accepted : Accepts cfg s sub (feed aux table)) :
    Sealed.Accepts cfg.registry s sub.raw (frame sub table) := by
  obtain ⟨a, draws, checked, ok, display⟩ := accepted
  let plan := cfg.schedule (idOf sub)
  let pub := publicInput cfg sub (feed aux table) a draws
  have layout : pub.layout = layout24 plan.zMax plan.rice := rfl
  have checked' := prefix_checks cfg.registry sub aux table a draws checked
  obtain ⟨ms, full, z, _, _, h⟩ := ofReplay K pub a.akita.payload layout ok
  have c := h.checkpoints
  have scriptOK := verifyProof_scripted ((verifyProof_accept_iff pub _).mp ok).2
  have source : pub.sealed.sponge = W24Link.Timeline.sponge (stream (feed aux table) sub) := rfl
  have linked := inputs sub source layout scriptOK c.replayed
  have shown := display ms full z c.decoded c.terminalSetup c.response
  have fields := Display.fields layout scriptOK aux table c linked shown
  exact ⟨a, draws, pub, plan.zMax, plan.rice, checked', layout, pin.1, pin.2, rfl, ok, fields⟩

#audit_axioms ProtogaLattice.Akita.Fresh24.Factored.Small.Ideal.inputs
#audit_axioms ProtogaLattice.Akita.Fresh24.Factored.Small.Ideal.to_sealed

end
end ProtogaLattice.Akita.Fresh24.Factored.Small.Ideal
