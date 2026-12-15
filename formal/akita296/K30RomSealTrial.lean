import K30RomSealPacket

set_option autoImplicit false
set_option maxRecDepth 16384
set_option maxHeartbeats 800000
set_option synthInstance.maxSize 2048

namespace ProtogaLattice.Akita.K30.Change.Rom.Seal

open Exec Exec.IVC Exec.IVC.Lane Protocols.IVC Live
open NightstreamFPrime.Spec.Compression.Akita
open scoped BigOperators
attribute [local instance low] Classical.propDecidable
attribute [local irreducible] Duplex.hash LaneIVC.pp deriveKey CompressedTranscript.key30Bytes
attribute [local instance] Circuit.fact_nonSquare_v1 fieldAlgebra K30.quadratic

noncomputable section

abbrev Source (b : Setup) (Tape : Type) :=
  ∀ a : Seed, Supply → Tape → Script (Compact.Point (b.programs.deploy a) (Serialized.Body b))
    Compact.TypedReply Compact.Input Compact.DigestValue (Ajtai.Key Ajtai.Body) Ajtai.Reply
      (Submission b a)

abbrev Aux (Tape : Type) := Tape × Random
abbrev Sample (b : Setup) (Tape : Type) := Aux Tape × Pads b

variable (b : Setup) (strict : Bool) {Tape : Type} (p : Source b Tape)

abbrev View (a : Seed) :=
  (Submission b a × List (Ajtai.Key Ajtai.Body)) ×
    List ((Compact.Point (b.programs.deploy a) (Serialized.Body b) × Compact.TypedReply) ⊕
      (Compact.Input × Compact.DigestValue))

noncomputable def frozen (a : Seed) (s : Supply) (y : Aux Tape) := (p a s y.1).freeze y.2.1

noncomputable def project (a : Seed) (s : Supply) (y : Aux Tape) (o : View b a) :=
  submit b a strict s y.2.1 o.1.1

noncomputable def projected : Serialized.Adversary b (Sample b Tape) := by
  exact fun a s z => (frozen b p a s z.1).logged.map (project b strict a s z.1)

def Budget : Prop := ∀ a s z, (p a s z).Bound (2^20) (2^20) (2^20)

theorem bounded (lim : Budget b p) : Serialized.Budget b (projected b strict p) :=
  fun a s z => Digest.Run.Bound.map _ ((lim a s z.1.1).freeze z.1.2.1).logged

variable (a : Seed) (s : Supply)

noncomputable def visible (z : Serialized.Randomness b (Sample b Tape) a)
    (log : Log b.programs (Serialized.Body b) a) : View b a := by
  exact Observe.restore (Serialized.config b a s) (frozen b p a s z.1.1).logged
    (project b strict a s z.1.1) z.2.2 z.2.1 log

variable (r : Serialized.Bank b (Sample b Tape)) (t : Coins (b.programs.deploy a) (Serialized.Body b))
local notation "prover" => Serialized.family b (projected b strict p)

noncomputable def seen : View b a := by
  exact visible b strict p a s (r a) (Change.observed b.programs prover a s r t)

theorem seen_eq :
    let z := r a
    seen b strict p a s r t =
      (frozen b p a s z.1.1).logged.eval
        (Serialized.simulate b a s (projected b strict p a s z.1) z.2.1 t.1 z.2.2) z.2.1 :=
  Observe.restore_logOf (Serialized.config b a s) (frozen b p a s (r a).1.1).logged
    (project b strict a s (r a).1.1) (r a).2.2 (r a).2.1 (Serialized.output b a s) t.1

end
end ProtogaLattice.Akita.K30.Change.Rom.Seal

#audit_axioms ProtogaLattice.Akita.K30.Change.Rom.Seal.Source
#audit_axioms ProtogaLattice.Akita.K30.Change.Rom.Seal.Aux
#audit_axioms ProtogaLattice.Akita.K30.Change.Rom.Seal.Sample
#audit_axioms ProtogaLattice.Akita.K30.Change.Rom.Seal.View
#audit_axioms ProtogaLattice.Akita.K30.Change.Rom.Seal.frozen
#audit_axioms ProtogaLattice.Akita.K30.Change.Rom.Seal.project
#audit_axioms ProtogaLattice.Akita.K30.Change.Rom.Seal.projected
#audit_axioms ProtogaLattice.Akita.K30.Change.Rom.Seal.Budget
#audit_axioms ProtogaLattice.Akita.K30.Change.Rom.Seal.bounded
#audit_axioms ProtogaLattice.Akita.K30.Change.Rom.Seal.visible
#audit_axioms ProtogaLattice.Akita.K30.Change.Rom.Seal.seen
#audit_axioms ProtogaLattice.Akita.K30.Change.Rom.Seal.seen_eq
