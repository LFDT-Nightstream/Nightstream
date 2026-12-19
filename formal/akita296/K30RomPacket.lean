import K30RomGate
import K30RomFilter

set_option autoImplicit false
set_option maxRecDepth 8192
set_option maxHeartbeats 230000
set_option synthInstance.maxSize 512

namespace ProtogaLattice.Akita.K30.Change.Rom

open Exec Exec.IVC Exec.IVC.Lane Protocols.IVC Live
open NightstreamFPrime.Spec.Compression.Akita
open scoped BigOperators
attribute [local instance low] Classical.propDecidable
attribute [local irreducible] Duplex.hash LaneIVC.pp deriveKey CompressedTranscript.key30Bytes
attribute [local instance] Circuit.fact_nonSquare_v1 fieldAlgebra K30.quadratic

noncomputable section

variable (b : Setup)

structure Registry (Root Proof Link : Type) where
  first : ∀ c, Witness (b.programs.app c)
  commitment : Seed → Fin 4 → Fresh.PCS.Commitment Root Proof Link

abbrev Extra (Root Proof Link : Type) (a : Seed) (c : Fin 4) :=
  Gate.Extra (b.programs.app c) (List.ofFn a) Root Proof Link

abbrev Packet (Root Proof Link : Type) (a : Seed) :=
  Serialized.Submission × (∀ c, Extra b Root Proof Link a c)

abbrev Seen (Root Proof Link : Type) (a : Seed) :=
  Packet b Root Proof Link a × List (Gate.Ticket Root Proof Link)

abbrev TapeWith (Root Proof Link Tape : Type) := Tape × Gate.Table Root Proof Link

variable {Root Proof Link : Type} (reg : Registry b Root Proof Link)
  (a : Seed) (h : Gate.Table Root Proof Link)

def accepts (extra : ∀ c, Extra b Root Proof Link a c) (v : Serialized.Parsed) : Prop :=
  ∀ c, Gate.check (b.programs.app c) (List.ofFn a) (reg.first c) (reg.commitment a c) (a,c) h
    ((Filter.state b a v).names c).running (extra c)

def submit (o : Seen b Root Proof Link a) : Serialized.Submission :=
  Filter.select b (accepts b reg a h o.1.2) o.1.1

theorem no_log (packet : Packet b Root Proof Link a) (l l' : List (Gate.Ticket Root Proof Link)) :
    submit b reg a h (packet, l) = submit b reg a h (packet, l') := rfl

def verifier (s : Supply) (packet : Packet b Root Proof Link a) (test : Serialized.Test)
    (fs : Serialized.Oracle b a) (hash : Compact.Hash) : Prop :=
  Serialized.observed b (fun i u v => test i u v ∧ accepts b reg a h packet.2 v.packet) a s
    ((Compact.verify (Serialized.config b a s) packet.1).eval fs hash)

theorem exact_check (s : Supply) (o : Seen b Root Proof Link a) (test : Serialized.Test)
    (fs : Serialized.Oracle b a) (hash : Compact.Hash) :
    Serialized.observed b test a s
      ((Compact.verify (Serialized.config b a s) (submit b reg a h o)).eval fs hash) ↔
    verifier b reg a h s o.1 test fs hash :=
  Filter.selected b a s _ _ _ _ _

def reader (c : Fin 4) (o : Seen b Root Proof Link a) :
    FoldClaim (Fold.LaneTypes b.programs c a) → Unmix.Vector :=
  Gate.read (b.programs.app c) (List.ofFn a) (reg.first c) (reg.commitment a c) (a,c) o.2 (o.1.2 c)

theorem same_view (c : Fin 4) (o o' : Seen b Root Proof Link a)
    (extra : o.1.2 c = o'.1.2 c) (queries : o.2 = o'.2) :
    reader b reg a c o = reader b reg a c o' := by
  unfold reader
  rw [extra, queries]

end
end ProtogaLattice.Akita.K30.Change.Rom

#audit_axioms ProtogaLattice.Akita.K30.Change.Rom.Registry
#audit_axioms ProtogaLattice.Akita.K30.Change.Rom.Extra
#audit_axioms ProtogaLattice.Akita.K30.Change.Rom.Packet
#audit_axioms ProtogaLattice.Akita.K30.Change.Rom.Seen
#audit_axioms ProtogaLattice.Akita.K30.Change.Rom.TapeWith
#audit_axioms ProtogaLattice.Akita.K30.Change.Rom.accepts
#audit_axioms ProtogaLattice.Akita.K30.Change.Rom.submit
#audit_axioms ProtogaLattice.Akita.K30.Change.Rom.no_log
#audit_axioms ProtogaLattice.Akita.K30.Change.Rom.verifier
#audit_axioms ProtogaLattice.Akita.K30.Change.Rom.exact_check
#audit_axioms ProtogaLattice.Akita.K30.Change.Rom.reader
#audit_axioms ProtogaLattice.Akita.K30.Change.Rom.same_view
