import K30RomSealTrial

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

variable (b : Setup) (strict : Bool) {Tape : Type} (p : Source b Tape)
local notation "tape" => Sample b Tape
local notation "prover" => Serialized.family b (projected b strict p)
variable (a : Seed) (s : Supply) (r : Serialized.Bank b (Sample b Tape))
  (t : Coins (b.programs.deploy a) (Serialized.Body b))

theorem gate_of_accepted
    (ok : Accepted (b.programs.deploy a) (Serialized.reader b) (b.registration.guard a) s (prover a s r) t) :
    let packet := (seen b strict p a s r t).1.1
    let actual := original (b.programs.deploy a) (prover a s r) t
    ∃ v, Serialized.parse b packet.1 = some v ∧
      actual.state = Filter.state b a v ∧ accepts b a strict s (r a).1.1.2.1 packet v := by
  let z := r a
  let script := projected b strict p a s z.1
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
    have raw : script.eval fs z.2.1 = project b strict a s z.1.1 (seen b strict p a s r t) := by
      rw [seen_eq]
      exact Digest.Run.eval_map _ _ _ _
    rw [raw] at parsed
    unfold project submit at parsed
    obtain ⟨originalBytes, pass⟩ := (Filter.parse_select b _ _ _).mp parsed
    refine ⟨v.packet, originalBytes, ?_, pass⟩
    rw [eq]
    exact Filter.state_eq b a v.packet s v.answers

noncomputable def replay (z : Serialized.Randomness b tape a) (o : View b a) :=
  (p a s z.1.1.1).externalRun (fill o.2 (z.1.2 a)) z.2.1

theorem preserved :
    let z := r a
    let o := seen b strict p a s r t
    let q := replay b p a s z o
    o.1 = (q.run z.1.1.2.1, q.queries z.1.1.2.1) := by
  dsimp only
  rw [seen_eq, Digest.Run.eval_logged]
  let z := r a
  let fs := Serialized.simulate b a s (projected b strict p a s z.1) z.2.1 t.1 z.2.2
  have eq := Digest.Run.eval_congr
    (fill_preserves (frozen b p a s z.1.1) fs z.2.1 (z.1.2 a))
  exact eq.symm.trans (Script.eval_freeze ..)

def failure : Serialized.Trial b tape := fun a s r t =>
  let z := r a
  let o := seen b strict p a s r t
  Ajtai.failed (get b a) (replay b p a s z o) (Origin.key (matrix b a))
    Ajtai.reader s z.1.1.2.1 z.1.1.2.2

noncomputable def vector (z : Serialized.Randomness b tape a) (o : View b a) (c : Fin 4) :
    Unmix.Vector := by
  exact Ajtai.extract (get b a) (replay b p a s z o) (Origin.key (matrix b a))
    Ajtai.reader s z.1.1.2.1 z.1.1.2.2 c

theorem solved (ok : Accepted (b.programs.deploy a) (Serialized.reader b) (b.registration.guard a)
      s (prover a s r) t) (clean : ¬ failure b strict p a s r t) (c : Fin 4) :
    let o := seen b strict p a s r t
    Fresh.solves (Origin.key (matrix b a)) (targets b a o.1.1.2.1 c) (vector b p a s (r a) o c) := by
  obtain ⟨_, _, _, pass⟩ := gate_of_accepted b strict p a s r t ok
  let z := r a
  let o := seen b strict p a s r t
  let q := replay b p a s z o
  have eq : q.run z.1.1.2.1 = o.1.1 :=
    (congrArg Prod.fst (preserved b strict p a s r t)).symm
  have check := pass.1
  rw [← eq] at check
  have result := (Ajtai.recover (get b a) q (Origin.key (matrix b a))
    Ajtai.reader s z.1.1.2.1 z.1.1.2.2 check clean).1 c
  rw [eq] at result
  exact result

end
end ProtogaLattice.Akita.K30.Change.Rom.Seal

#audit_axioms ProtogaLattice.Akita.K30.Change.Rom.Seal.gate_of_accepted
#audit_axioms ProtogaLattice.Akita.K30.Change.Rom.Seal.replay
#audit_axioms ProtogaLattice.Akita.K30.Change.Rom.Seal.preserved
#audit_axioms ProtogaLattice.Akita.K30.Change.Rom.Seal.failure
#audit_axioms ProtogaLattice.Akita.K30.Change.Rom.Seal.vector
#audit_axioms ProtogaLattice.Akita.K30.Change.Rom.Seal.solved
