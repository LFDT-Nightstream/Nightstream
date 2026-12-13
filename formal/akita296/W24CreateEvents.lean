import W24ByteMonotone
import W24ByteShort
import W24ByteLinked
import W24ByteHistorySmall
import W24CreateApplication

set_option autoImplicit false
set_option maxRecDepth 16384
set_option synthInstance.maxSize 512
set_option maxHeartbeats 360000

namespace ProtogaLattice.Akita.Fresh24.Transaction

open Factored.Small.Ideal (Protocol)
open Factored.Small.Ideal.Short (encoding DigestValue byteHash)
open Starstream.Work.Bytes (probability probability_mono play)
open W24 (SetupVector)
attribute [local instance low] Classical.propDecidable
attribute [local instance] Exec.Circuit.fact_nonSquare_v1

noncomputable section

variable {Id Seed : Type} {n : ℕ}

private theorem selected {V : Type} {o : Option V} (accept : V → Prop) (entry : V → Id)
    (wrong : Id → Prop) (i : Id) (original : ∀ v, o = some v → entry v = i) :
    (∃ v, o = some v ∧ accept v ∧ wrong (entry v)) ↔
      (∃ v, o = some v ∧ accept v) ∧ wrong i := by
  constructor
  · rintro ⟨v, found, yes, bad⟩
    exact ⟨⟨v, found, yes⟩, (original v found) ▸ bad⟩
  · rintro ⟨⟨v, found, yes⟩, bad⟩
    exact ⟨v, found, yes, (original v found).symm ▸ bad⟩

variable (tx : Id → Create)

namespace Small

open Factored.Small.Ideal.Short
attribute [local irreducible] Factored.Small.compact NightstreamFPrime.Spec.Compression.Akita.Replay.Bytes.array

variable (cfg : Protocol Id) (a : ByteProducer Id Seed) (s : SetupVector)

def Wrong (i : Id) : Prop :=
  let r := (cfg.registry i).registered
  check (tx i) (smallEndpoints r) = true ∧
    ¬ ExecutesCreate (tx i) (smallEndpoints r) (SmallRuns r)

def BadCreate (o : Option (Result cfg)) : Prop :=
  ∃ v, o = some v ∧ v.Accepted ∧ Wrong tx cfg v.reading.packet.entry

theorem event_iff (seed : Seed) (fs : Oracle Id) (hash : ByteArray → DigestValue) :
    let p := (a.run s seed).eval fs hash
    BadCreate tx cfg ((play encoding a (verify cfg) s seed).eval fs hash) ↔
      ReadsBytes cfg p fs hash ∧ Wrong tx cfg p.entry := by
  intro p
  rw [← byte_accept_iff cfg a s seed fs hash, Starstream.Work.Bytes.returned]
  have entry (v : Result cfg) (h : (verify cfg p).eval fs (hash ∘ encoding.pack) = some v) :
      v.reading.packet.entry = p.entry :=
    (original cfg (.done p) fs (byteHash hash) h).1
  exact selected Result.Accepted (fun v => v.reading.packet.entry) (Wrong tx cfg) p.entry entry

variable [Finite Id] [Fintype Seed]

def falseAcceptance : ℝ := probability encoding a (verify cfg) (BadCreate tx cfg) s

theorem bound : falseAcceptance tx cfg a s ≤ byteFalseAcceptance cfg a s := by
  apply probability_mono
  rintro _ ⟨v, found, accepted, pass, wrong⟩
  exact ⟨v, found, accepted, fun runs => wrong ((small_iff _ _).mpr ⟨runs, pass⟩)⟩

end Small

namespace Linked

open Pieces.V2.Linked.Verifier

variable (cfg : Pieces.V2.Linked.Verifier.Protocol Id) (a : ByteProducer Id Seed) (s : SetupVector)

def Wrong (i : Id) : Prop :=
  let r := cfg.registry i
  check (tx i) (linkedEndpoints r) = true ∧
    ¬ ExecutesCreate (tx i) (linkedEndpoints r) (LinkedRuns r)

def BadCreate (o : Option (Result cfg)) : Prop :=
  ∃ v, o = some v ∧ v.Accepted ∧ Wrong tx cfg v.reading.packet.entry

theorem event_iff (seed : Seed) (fs : Oracle Id) (hash : ByteArray → DigestValue) :
    let p := (a.run s seed).eval fs hash
    BadCreate tx cfg ((play encoding a (verify cfg) s seed).eval fs hash) ↔
      ReadsBytes cfg p fs hash ∧ Wrong tx cfg p.entry := by
  intro p
  rw [← byte_accept_iff cfg a s seed fs hash]
  exact selected Result.Accepted (fun v => v.reading.packet.entry) (Wrong tx cfg) p.entry
    fun _ found => (byte_original cfg a s seed fs hash found).1

variable [Finite Id] [Fintype Seed]

def falseAcceptance : ℝ := probability encoding a (verify cfg) (BadCreate tx cfg) s

theorem bound : falseAcceptance tx cfg a s ≤ byteFalseAcceptance cfg a s := by
  apply probability_mono
  rintro _ ⟨v, found, accepted, pass, wrong⟩
  exact ⟨v, found, accepted, fun runs => wrong ((linked_iff _ _).mpr ⟨runs, pass⟩)⟩

end Linked

namespace Multi

open History
open Pieces.V2.Linked.Verifier (Oracle)

variable (cfg : Policy Id n) (a : ByteProducer Id Seed n) (s : SetupVector)

def Wrong (i : Id) : Prop :=
  let r := cfg.registry i
  check (tx i) (historyEndpoints r) = true ∧
    ¬ ExecutesCreate (tx i) (historyEndpoints r) (HistoryRuns r)

def BadCreate (o : Outcome cfg) : Prop := o.Accepted ∧ Wrong tx cfg o.bundle.entry

theorem event_iff (seed : Seed) (fs : Oracle (SlotId Id n)) (hash : ByteArray → DigestValue) :
    let b := (a.run s seed).eval fs hash
    BadCreate tx cfg ((play encoding a (verifyBundle cfg) s seed).eval fs hash) ↔
      (∀ i, ReadsBytes cfg.config (b.piece i) fs hash) ∧ Wrong tx cfg b.entry := by
  intro b
  unfold BadCreate
  rw [byte_accept_iff, byte_eval]

variable [Finite Id] [Fintype Seed]

def falseAcceptance : ℝ := probability encoding a (verifyBundle cfg) (BadCreate tx cfg) s

theorem bound : falseAcceptance tx cfg a s ≤ byteFalseAcceptance cfg a s := by
  apply probability_mono
  rintro o ⟨accepted, pass, wrong⟩
  exact ⟨accepted, fun runs => wrong ((history_iff _ cfg o.bundle.entry).mpr ⟨runs, pass⟩)⟩

end Multi
end
end ProtogaLattice.Akita.Fresh24.Transaction
#audit_axioms ProtogaLattice.Akita.Fresh24.Transaction.Small.event_iff
#audit_axioms ProtogaLattice.Akita.Fresh24.Transaction.Small.bound
#audit_axioms ProtogaLattice.Akita.Fresh24.Transaction.Linked.event_iff
#audit_axioms ProtogaLattice.Akita.Fresh24.Transaction.Linked.bound
#audit_axioms ProtogaLattice.Akita.Fresh24.Transaction.Multi.event_iff
#audit_axioms ProtogaLattice.Akita.Fresh24.Transaction.Multi.bound
