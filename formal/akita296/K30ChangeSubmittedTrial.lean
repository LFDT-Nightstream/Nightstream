import K30ChangeSubmittedTransfer

set_option autoImplicit false
set_option maxRecDepth 8192
set_option maxHeartbeats 1100000
set_option synthInstance.maxSize 512

namespace ProtogaLattice.Akita.K30.Change.Live.Serialized

open Exec Exec.IVC Exec.IVC.Lane Protocols.IVC
open NightstreamFPrime.Spec.Compression.Akita.Extract (Reader)
open scoped BigOperators
open NightstreamFPrime.Spec.Compression.Akita
open NightstreamFPrime.Spec.RandomOracle (OracleComp)
open Fresh24.Factored.Small.Ideal
open Wire
attribute [local instance low] Classical.propDecidable
attribute [local irreducible] Duplex.hash LaneIVC.pp deriveKey CompressedTranscript.key30Bytes
attribute [local instance] Circuit.fact_nonSquare_v1 fieldAlgebra K30.quadratic

noncomputable section

variable (b : Setup)

abbrev Adversary (Tape : Type) := ∀ a : Seed, Supply → Tape → Script b a
abbrev Randomness (Tape : Type) (a : Seed) := Tape × Compact.Hash × Oracle b a
abbrev Bank (Tape : Type) := ∀ a : Seed, Randomness b Tape a
abbrev Trial (Tape : Type) := Change.Trial b.programs (Body b) (Bank b Tape)
abbrev Test := Seed → Supply → Compact.Reading Parsed → Prop

variable {Tape : Type} (p : Adversary b Tape)

def Budget : Prop := ∀ a s z, (p a s z).Bound (2^20) (2^20)

noncomputable def family : Producer b.programs Lane.Change.Ends (Body b) (Bank b Tape) :=
  fun a s r => compile b a s (p a s (r a).1) (r a).2.1 (r a).2.2

theorem bounded (lim : Budget b p) : Bounded b.programs (family b p) :=
  fun a s r => limit b a s _ _ _ (lim a s (r a).1)

def all : Test := fun _ _ _ => True

def observed (test : Test) (a : Seed) (s : Supply) : Option (Compact.Reading Parsed) → Prop
  | none => False
  | some v => Verifies b a s v ∧ test a s v

theorem checked {test : Test} {a : Seed} {s : Supply} {v : Option (Compact.Reading Parsed)}
    (ok : observed b test a s v) : verify b a s v := by
  cases v with
  | none => contradiction
  | some _ => exact ok.1

variable (test : Test) (a : Seed) (s : Supply)
  (z : Randomness b Tape a) (table : Table b a)

def aligned : Prop :=
  let q := p a s z.1
  Compact.Clean (run b a s q) (simulate b a s q z.2.1 table z.2.2) z.2.1 ∧
  observed b test a s (result b a s q z.2.1 table z.2.2)

def matchedTrial : Trial b Tape :=
  fun i u r t => aligned b p test i u (r i) t.1

theorem typed (r : Bank b Tape) (t : Coins (b.programs.deploy a) (Body b))
    (hit : matchedTrial b p test a s r t) :
    Accepted (b.programs.deploy a) (reader b) (b.registration.guard a) s
      (family b p a s r) t :=
  accepted b a s _ _ _ t hit.1 (checked b hit.2)

theorem verified {r : Bank b Tape} {t : Coins (b.programs.deploy a) (Body b)}
    (hit : matchedTrial b p test a s r t) :
    let q := p a s (r a).1
    let fs := simulate b a s q (r a).2.1 t.1 (r a).2.2
    ∃ v : Compact.Reading Parsed,
      parse b (q.eval fs (r a).2.1) = some v.packet ∧
      v.answers = (Compact.inspect (config b a s) v.packet).run fs ∧
      Verifies b a s v ∧ test a s v ∧
      original (b.programs.deploy a) (family b p a s r) t = v.packet.submission b a s v.answers := by
  let q := p a s (r a).1
  have ok := hit.2
  change observed b test a s (result b a s q (r a).2.1 t.1 (r a).2.2) at ok
  cases found : result b a s q (r a).2.1 t.1 (r a).2.2 with
  | none => rw [found] at ok; contradiction
  | some v =>
    rw [found] at ok
    obtain ⟨parsed, replayed, _⟩ :=
      Compact.original_read (config b a s) q (simulate b a s q (r a).2.1 t.1 (r a).2.2) (r a).2.1 found
    refine ⟨v, parsed, replayed, ok.1, ok.2, ?_⟩
    have h := run_eq b a s q (r a).2.1 (r a).2.2 t
    rw [found] at h
    exact h

end
end ProtogaLattice.Akita.K30.Change.Live.Serialized

#audit_axioms ProtogaLattice.Akita.K30.Change.Live.Serialized.bounded
#audit_axioms ProtogaLattice.Akita.K30.Change.Live.Serialized.checked
#audit_axioms ProtogaLattice.Akita.K30.Change.Live.Serialized.typed
#audit_axioms ProtogaLattice.Akita.K30.Change.Live.Serialized.verified
