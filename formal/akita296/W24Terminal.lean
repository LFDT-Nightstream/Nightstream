import W24TerminalLog
import W24TerminalAnswer

set_option autoImplicit false
set_option maxRecDepth 8192
set_option maxHeartbeats 1600000
namespace ProtogaLattice.Akita.Fresh24.W24Terminal

open NightstreamFPrime.Spec.Compression.Lib NightstreamFPrime.Spec.Compression.Game
open NightstreamFPrime.Spec.Compression.Akita
open NightstreamFPrime.Spec.Compression.Akita.Replay
open Replayer
open W24Link

noncomputable section

variable {E : Type} [Field E] [Fintype E] [DecidableEq E] [Algebra Zq E] [Degree2 E]
  {pub : Public} {proof : ByteArray} {messages : Array Message} {full : Array Fq} {z : Array ℤ}

open NightstreamFPrime.Spec.Compression.Akita.Extract
open NightstreamFPrime.Spec.Checkpoint

variable {log : Log} {b : Last} {n : ℕ} {supply : Supply}

structure Materialized (E : Type) [Field E] [Fintype E] [DecidableEq E] [Algebra Zq E] [Degree2 E]
    (pub : Public) (proof : ByteArray) (messages : Array Message) (full : Array Fq)
    (z : Array ℤ) (b : Last) (n : ℕ) (log : Log) : Prop where
  checkpoints : Checkpoints E pub proof messages full z
  record : Record E pub (before pub proof messages) full z b
  grinding : Grinding pub proof messages n
  stages : Stages (atStage pub proof messages 399) (atStage pub proof messages 492)
    (before pub proof messages)
  queries : Listed log (before pub proof messages) b
  unambiguous : ¬ Collision log

theorem ofReplay (E : Type) [Field E] [Fintype E] [DecidableEq E] [Algebra Zq E] [Degree2 E]
    {zMax rice : ℕ} (pub : Public) (proof : ByteArray)
    (layout : pub.layout = layout24 zMax rice)
    (accepted : verifyProof pub proof = .verdict .accept) :
    ∃ messages full z b n, Materialized E pub.sealed proof messages full z b n
      (completion pub.sealed (before pub.sealed proof messages) full) := by
  obtain ⟨_, messages, full, z, cp⟩ := checkpointsOfAccept E pub proof layout accepted
  obtain ⟨_, ran⟩ := (verifyProof_accept_iff _ _).mp accepted
  have shape : pub.sealed.layout = layout24 zMax rice := layout
  obtain ⟨b, record⟩ := recordOfRun shape ran cp
  obtain ⟨n, grinding⟩ := grindingOfRun shape ran cp
  obtain ⟨seen, clean⟩ := completed record.reconstructed record.digests
  exact ⟨messages, full, z, b, n, cp, record, grinding, stagesOfRun shape ran messages, seen, clean⟩

theorem ofAccept (E : Type) [Field E] [Fintype E] [DecidableEq E] [Algebra Zq E] [Degree2 E]
    {L B C S D zMax rice : ℕ} (pub : Public) (proof : ByteArray)
    (fs : Sponge.Base L B C → Sponge.Y S C) (hash : Sponge.Str D → Bytes 32)
    (layout : pub.layout = layout24 zMax rice)
    (accepted : verifyProof (pub.withOracles fs hash) proof = .verdict .accept) (fits : 4128 ≤ D) :
    HashCollision hash ((verifierRun pub proof).trace fs hash) ∨
      ∃ messages full z b n, Materialized E (pub.withOracles fs hash).sealed proof messages
        full z b n (logOf pub proof fs hash) := by
  by_cases bad : Collision (logOf pub proof fs hash)
  · exact .inl (hashCollision hash bad)
  obtain ⟨_, messages, full, z, cp⟩ := checkpointsOfAccept E (pub.withOracles fs hash) proof
    layout accepted
  obtain ⟨_, ran⟩ := (verifyProof_accept_iff _ _).mp accepted
  have shape : (pub.withOracles fs hash).sealed.layout = layout24 zMax rice := layout
  obtain ⟨b, record⟩ := recordOfRun shape ran cp
  obtain ⟨n, grinding⟩ := grindingOfRun shape ran cp
  exact .inr ⟨messages, full, z, b, n, cp, record, grinding, stagesOfRun shape ran messages,
    listed pub proof fs hash layout accepted fits cp record, bad⟩

def at567 (pub : Public) (proof : ByteArray) (messages : Array Message) (log : Log)
    (v : Data E) : Data E :=
  let late := atStage pub proof messages 492
  fill late (lookup log late) v

namespace Materialized

variable (h : Materialized E pub proof messages full z b n log)

include h in
theorem reads (v : Data E) : Reads (before pub proof messages) b (at567 pub proof messages log v) :=
  h.stages.reads h.queries h.unambiguous v

include h in
theorem tensor (v : Data E) :
    let s := before pub proof messages
    let w := at567 pub proof messages log v
    w.rowL.tensor w.scaleL = ((rho s).map Ext.into, factor E s, target E s) := by
  dsimp only
  rw [(h.reads v).point, (h.reads v).scale]
  exact row_tensor E h.record.point

include h in
theorem repeated (v : Data E) :
    (at567 pub proof messages log v).state = stateFrom log (atStage pub proof messages 399) :=
  (h.stages.repeatedState log).symm

variable {Wire : Type} {read : Reader Wire} {d : Wire → Data E}

include h in
theorem matching_path (same : Matches supply full)
    (p : Path E Wire) (v : Data E)
    (early : (d (p.wire 474)).state = stateFrom log (atStage pub proof messages 399))
    (late : d (p.wire 567) = at567 pub proof messages log v)
    (sent : read.nonce (p.wire 567) = n)
    (payload : (d (p.wire 568)).response = zSource terminal z)
    {r : Reply (CodeSlot E)} (got : p.reply 567 = some r)
    (ok : Answers (before pub proof messages) r) :
    (d (p.wire 567)).state = (d (p.wire 474)).state ∧ W24Link.terminalChecks supply read d p := by
  refine ⟨by rw [late, early, h.repeated], checks h.record same ?_ payload ?_ got ok⟩
  · rw [late]
    exact h.reads v
  · rw [sent]
    exact h.grinding.valid

include h in
theorem extend (same : Matches supply full)
    (p : Path E Wire) (v : Data E) (y : Wire)
    (size : p.rest.length = 567)
    (early : (d (p.wire 474)).state = stateFrom log (atStage pub proof messages 399))
    (late : d (p.wire 567) = at567 pub proof messages log v)
    (sent : read.nonce (p.wire 567) = n)
    (payload : (d y).response = zSource terminal z) :
    ∃ q : Path E Wire, q.rest.length = 568 ∧ q.take 567 = p ∧
      (d (q.wire 567)).state = (d (q.wire 474)).state ∧ W24Link.terminalChecks supply read d q := by
  have reads' : Reads (before pub proof messages) b (d (p.wire 567)) := late.symm ▸ h.reads v
  have valid : read.nonce (p.wire 567) < responseTries := sent.symm ▸ h.grinding.valid
  obtain ⟨q, length, pre, checked⟩ := (pass h.record same reads' payload valid).extend p size rfl
  refine ⟨q, length, pre, ?_, checked⟩
  have prior474 := (Prefix.wire_take (level := 567) (by decide : 474 ≤ 567) q)
  have prior567 := (Prefix.wire_take (level := 567) (by decide : 567 ≤ 567) q)
  rw [pre] at prior474 prior567
  rw [← prior474, ← prior567, early, late, h.repeated]


abbrev WirePage (A E : Type) := Page (A × Data E) E 4 33 3029804899

variable {A : Type}

def data (x : WirePage A E) := x.data.2

def at474 (pub : Public) (proof : ByteArray) (messages : Array Message) (log : Log)
    (x : WirePage A E) : WirePage A E :=
  { x with data := (x.data.1, { x.data.2 with state := stateFrom log (atStage pub proof messages 399) }) }

def at568 (z : Array ℤ) (y : WirePage A E) : WirePage A E :=
  { y with data := (y.data.1, { y.data.2 with response := zSource terminal z }) }

def finalPage (x : WirePage A E) : WirePage A E :=
  { x with data := (x.data.1, at567 pub proof messages log x.data.2)
           nonce := ⟨n, h.grinding.valid.trans_le (by decide)⟩ }

/-- These are page representatives of one completed replay. The reply supplies
the sampled rings and an eligible work slot. No distribution on slots or
ability to compute the hidden rows before the response is asserted. -/
theorem pages (same : Matches supply full) (u x y : WirePage A E) :
    let a := at474 pub proof messages log u
    let v := h.finalPage x
    let w := at568 z y
    let lastState := before pub proof messages
    (data v).state = (data a).state ∧
      (v.nonce : ℕ) = n ∧
      finalStatement supply data v = statement E lastState full b ∧
      (data v).partials = partialsOf terminal (terminalMessagesIn lastState 6) b.e ∧
      (data w).response = zSource terminal z ∧
      ∃ r : Reply (CodeSlot E), Answers lastState r ∧
        Pass 567 568 v w (fun p => p.reply 567 = some r ∧
          W24Link.terminalChecks supply Page.read data p) := by
  intro a v w lastState
  have reads' : Reads lastState b (data v) := h.reads x.data.2
  obtain ⟨r, ok⟩ := answer h.record
  refine ⟨h.repeated x.data.2, rfl, statement_eq (d := data) (x := v) same h.record.point reads',
    reads'.partials, rfl, r, ok, (Pass.single 567 v w r).map ?_⟩
  intro p first last got
  refine ⟨got, checks h.record same ?_ ?_ ?_ got ok⟩
  · rw [first]
    exact reads'
  · rw [last]
    rfl
  · rw [first]
    exact h.grinding.valid

end Materialized

#audit_axioms ProtogaLattice.Akita.Fresh24.W24Terminal.Materialized.pages
#audit_axioms ProtogaLattice.Akita.Fresh24.W24Terminal.ofReplay
#audit_axioms ProtogaLattice.Akita.Fresh24.W24Terminal.ofAccept
#audit_axioms ProtogaLattice.Akita.Fresh24.W24Terminal.Materialized.reads
#audit_axioms ProtogaLattice.Akita.Fresh24.W24Terminal.Materialized.tensor
#audit_axioms ProtogaLattice.Akita.Fresh24.W24Terminal.Materialized.repeated
#audit_axioms ProtogaLattice.Akita.Fresh24.W24Terminal.Materialized.matching_path
#audit_axioms ProtogaLattice.Akita.Fresh24.W24Terminal.Materialized.extend

end
end ProtogaLattice.Akita.Fresh24.W24Terminal
