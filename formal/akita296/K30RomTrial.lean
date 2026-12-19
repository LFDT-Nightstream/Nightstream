import K30RomMass
import K30RomPacket
import K30RomPreserve

set_option autoImplicit false
set_option maxRecDepth 8192
set_option maxHeartbeats 1200000
set_option synthInstance.maxSize 512

namespace ProtogaLattice.Akita.K30.Change.Rom

open Exec Exec.IVC Exec.IVC.Lane Protocols.IVC Live
open NightstreamFPrime.Spec.Compression.Akita
open scoped BigOperators
attribute [local instance low] Classical.propDecidable
attribute [local irreducible] Duplex.hash LaneIVC.pp deriveKey CompressedTranscript.key30Bytes
attribute [local instance] Circuit.fact_nonSquare_v1 fieldAlgebra K30.quadratic

noncomputable section

abbrev Producer (b : Setup) (Root Proof Link Tape : Type) :=
  Source b (Gate.Ticket Root Proof Link) Tape (Packet b Root Proof Link)

variable (b : Setup) {Root Proof Link Tape : Type} (reg : Registry b Root Proof Link)
  (p : Producer b Root Proof Link Tape)
local notation "CoinsWith" => TapeWith Root Proof Link Tape
local notation "M" => Serialized.Body b

def projected : Serialized.Adversary b CoinsWith :=
  fun a s z => ((p a s z.1).freeze z.2).map (submit b reg a z.2)

def Budget (q : ℕ) : Prop :=
  q + 4 * 16 ≤ 2 ^ 40 ∧ ∀ a s z, (p a s z).Bound (2 ^ 20) (2 ^ 20) q

theorem bounded {q : ℕ} (lim : Budget b p q) :
    Serialized.Budget b (projected b reg p) :=
  fun a s z => Digest.Run.Bound.map _ ((lim.2 a s z.1).freeze z.2)

variable (a : Seed) (s : Supply)

def visible (z : Serialized.Randomness b CoinsWith a)
    (log : Log b.programs M a) : Seen b Root Proof Link a :=
  Observe.restore (Serialized.config b a s) ((p a s z.1.1).freeze z.1.2)
    (submit b reg a z.1.2) z.2.2 z.2.1 log

variable (r : Serialized.Bank b (TapeWith Root Proof Link Tape))
  (t : Coins (b.programs.deploy a) (Serialized.Body b))
local notation "prover" => Serialized.family b (projected b reg p)

noncomputable def seen : Seen b Root Proof Link a := by
  exact visible b reg p a s (r a) (Change.observed b.programs prover a s r t)

theorem seen_eq :
    let z := r a
    let q := (p a s z.1.1).freeze z.1.2
    seen b reg p a s r t =
      q.eval (Serialized.simulate b a s (projected b reg p a s z.1) z.2.1 t.1 z.2.2) z.2.1 :=
  Observe.restore_logOf (Serialized.config b a s) ((p a s (r a).1.1).freeze (r a).1.2)
    (submit b reg a (r a).1.2) (r a).2.2 (r a).2.1 (Serialized.output b a s) t.1

theorem gate_of_accepted
    (ok : Accepted (b.programs.deploy a) (Serialized.reader b) (b.registration.guard a) s (prover a s r) t) :
    let packet := (seen b reg p a s r t).1
    let actual := original (b.programs.deploy a) (prover a s r) t
    ∃ v, Serialized.parse b packet.1 = some v ∧
      actual.state = Filter.state b a v ∧ accepts b reg a (r a).1.2 packet.2 v := by
  let z := r a
  let script := projected b reg p a s z.1
  let fs := Serialized.simulate b a s script z.2.1 t.1 z.2.2
  have eq := Serialized.run_eq b a s script z.2.1 z.2.2 t
  change original (b.programs.deploy a) (prover a s r) t = _ at eq
  cases found : Serialized.result b a s script z.2.1 t.1 z.2.2 with
  | none =>
    rw [found] at eq
    have steps := ok.2.1
    rw [eq] at steps
    exact (Serialized.padding_rejected b a steps).elim
  | some v =>
    rw [found] at eq
    have parsed : Serialized.parse b (script.eval fs z.2.1) = some v.packet :=
      (Compact.original_read (Serialized.config b a s) script fs z.2.1 found).1
    have raw : script.eval fs z.2.1 = submit b reg a z.1.2 (seen b reg p a s r t) := by
      rw [seen_eq]
      exact Digest.Run.eval_map _ _ _ _
    rw [raw] at parsed
    obtain ⟨originalBytes, pass⟩ := (Filter.parse_select b _ _ _).mp parsed
    refine ⟨v.packet, originalBytes, ?_, pass⟩
    rw [eq]
    exact Filter.state_eq b a v.packet s v.answers

end
end ProtogaLattice.Akita.K30.Change.Rom

#audit_axioms ProtogaLattice.Akita.K30.Change.Rom.Producer
#audit_axioms ProtogaLattice.Akita.K30.Change.Rom.projected
#audit_axioms ProtogaLattice.Akita.K30.Change.Rom.Budget
#audit_axioms ProtogaLattice.Akita.K30.Change.Rom.bounded
#audit_axioms ProtogaLattice.Akita.K30.Change.Rom.visible
#audit_axioms ProtogaLattice.Akita.K30.Change.Rom.seen
#audit_axioms ProtogaLattice.Akita.K30.Change.Rom.seen_eq
#audit_axioms ProtogaLattice.Akita.K30.Change.Rom.gate_of_accepted
