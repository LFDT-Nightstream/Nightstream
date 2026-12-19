import K30RomSealRepackPacket
import K30RomSealSecurity
import K30RomSealComplete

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

inductive Profile
  | kind15
  | maskedChangeV1
  | maskedChangeV2
  deriving DecidableEq

variable (b : Setup) (i : Seed)

abbrev Envelope := Serialized.Submission ⊕ Submission b i

variable (s : Supply) (h : Oracle) (test : Serialized.Test) (fs : Serialized.Oracle b i)
  (hash : Compact.Hash)

def revisedCheck (x : Submission b i) :=
  Ajtai.Repack.Packet.checked s (Origin.key (matrix b i)) h (get b i x)

def revisedFields (x : Submission b i) (v : Serialized.Parsed) : Prop :=
  ∀ c, let u := x.2.1 c
       let U := ((Filter.state b i v).names c).running
       Math.negaInfNorm u.edge ≤ 1 ∧ U.r 0 = value (b.programs.app c) (List.ofFn i) u

def registered : Profile → Envelope b i → Prop
  | .kind15, .inl raw => Serialized.observed b test i s
      ((Compact.verify (Serialized.config b i s) raw).eval fs hash)
  | .maskedChangeV1, .inr sealedPacket => verifier b i false s h sealedPacket test fs hash
  | .maskedChangeV2, .inr x =>
    Serialized.observed b (fun a u v => test a u v ∧ revisedFields b i x v.packet) i s
      ((Compact.verify (Serialized.config b i s) x.1).eval fs hash) ∧ revisedCheck b i s h x
  | _, _ => False

theorem legacy (raw : Serialized.Submission) :
    registered b i s h test fs hash .kind15 (.inl raw) ↔
      Serialized.observed b test i s ((Compact.verify (Serialized.config b i s) raw).eval fs hash) :=
  Iff.rfl

theorem separated (raw : Serialized.Submission) (x : Submission b i) :
    ¬ registered b i s h test fs hash .maskedChangeV1 (.inl raw) ∧
    ¬ registered b i s h test fs hash .kind15 (.inr x) :=
  ⟨id, id⟩

private theorem checked_reading (x : Submission b i) (r : Option (Compact.Reading Serialized.Parsed))
    (ok : Serialized.observed b (fun a u v => test a u v ∧ accepts b i false s h x v.packet) i s r) :
    Serialized.observed b test i s r ∧
      Ajtai.checked (Origin.key (matrix b i)) Ajtai.reader s h (get b i x) := by
  cases r with
  | none => exact False.elim ok
  | some v => exact ⟨⟨ok.1, ok.2.1⟩, ok.2.2.1⟩

attribute [local irreducible] Compact.verify Serialized.config Ajtai.checked

theorem certificate_required (x : Submission b i)
    (ok : registered b i s h test fs hash .maskedChangeV1 (.inr x)) :
    Serialized.observed b test i s ((Compact.verify (Serialized.config b i s) x.1).eval fs hash) ∧
      Ajtai.checked (Origin.key (matrix b i)) Ajtai.reader s h (get b i x) := by
  rw [registered, verifier] at ok
  exact checked_reading b i s h test x _ ok

theorem registered_honest (w : Inputs b i) (raw : Serialized.Submission)
    (cert : Ajtai.Certificate) (v : Compact.Reading Serialized.Parsed)
    (read : (Compact.verify (Serialized.config b i s) raw).eval fs hash = some v)
    (run : matchesRun b i w v.packet) :
    let x := (raw, headers b i w, cert)
    registered b i s h test fs hash .maskedChangeV1 (.inr x) ↔
      registered b i s h test fs hash .kind15 (.inl raw) ∧
        Ajtai.checked (Origin.key (matrix b i)) Ajtai.reader s h (get b i x) := by
  dsimp only
  rw [legacy, registered, read]
  exact honest_verifier_iff b i w s h raw cert test fs hash v read run

theorem revised_required (x : Submission b i)
    (ok : registered b i s h test fs hash .maskedChangeV2 (.inr x)) :
    registered b i s h test fs hash .kind15 (.inl x.1) ∧ revisedCheck b i s h x := by
  rw [registered] at ok
  refine ⟨?_,ok.2⟩
  rw [legacy]
  obtain ⟨observed,_⟩ := ok
  cases e : (Compact.verify (Serialized.config b i s) x.1).eval fs hash with
  | none => rw [e] at observed; exact False.elim observed
  | some v =>
    rw [e] at observed
    exact ⟨observed.1,observed.2.1⟩

theorem revised_honest (w : Inputs b i) (raw : Serialized.Submission)
    (cert : Ajtai.Certificate) (v : Compact.Reading Serialized.Parsed)
    (read : (Compact.verify (Serialized.config b i s) raw).eval fs hash = some v)
    (run : matchesRun b i w v.packet) :
    let x := (raw, headers b i w, cert)
    registered b i s h test fs hash .maskedChangeV2 (.inr x) ↔
      registered b i s h test fs hash .kind15 (.inl raw) ∧ revisedCheck b i s h x := by
  dsimp only
  refine ⟨revised_required b i s h test fs hash _,?_⟩
  rintro ⟨base,checked⟩
  rw [legacy, read] at base
  rw [registered]
  refine ⟨?_,checked⟩
  dsimp only
  rw [read]
  exact ⟨base.1,base.2,fields b i w v.packet run⟩

variable {Tape : Type} [Fintype Tape] [Nonempty Tape] (p : Source b Tape)

def registeredMass : ℝ :=
  𝔼 a : Seed, 𝔼 u : Supply, 𝔼 z : Tape, 𝔼 aux : Oracle,
    𝔼 digest : Compact.Hash, 𝔼 table : Serialized.Oracle b a,
      if registered b a u aux test table digest .maskedChangeV1
        (.inr (((p a u z).externalRun table digest).run aux)) then (1 : ℝ) else 0

omit [Nonempty Tape] in
theorem registered_eq : registeredMass b test p = probability b false p test := by
  unfold registeredMass probability
  simp only [registered]
  rfl

attribute [local irreducible] msis target clash mean jointFailure registeredMass probability

theorem registered_p01a (lim : Budget b p) (cap : Caps b false p)
    (zeros : ∀ c, mean b.programs (target b false p c) ≤ 1 / 2^23) :
    registeredMass b test p =
      mean b.programs (fun a u r t =>
        Serialized.matchedTrial b (projected b false p) test a u r t ∧ responds b false p a u r t) +
        jointFailure b false p test ∧
    jointFailure b false p test < 1 / 2^19 := by
  exact ⟨(registered_eq b test p).trans (joint_split b false p test),
    p01a_without_minor b p test lim cap zeros⟩

end
end ProtogaLattice.Akita.K30.Change.Rom.Seal

#audit_axioms ProtogaLattice.Akita.K30.Change.Rom.Seal.Profile
#audit_axioms ProtogaLattice.Akita.K30.Change.Rom.Seal.Envelope
#audit_axioms ProtogaLattice.Akita.K30.Change.Rom.Seal.registered
#audit_axioms ProtogaLattice.Akita.K30.Change.Rom.Seal.legacy
#audit_axioms ProtogaLattice.Akita.K30.Change.Rom.Seal.separated
#audit_axioms ProtogaLattice.Akita.K30.Change.Rom.Seal.certificate_required
#audit_axioms ProtogaLattice.Akita.K30.Change.Rom.Seal.registered_honest
#audit_axioms ProtogaLattice.Akita.K30.Change.Rom.Seal.registeredMass
#audit_axioms ProtogaLattice.Akita.K30.Change.Rom.Seal.registered_eq
#audit_axioms ProtogaLattice.Akita.K30.Change.Rom.Seal.registered_p01a
#audit_axioms ProtogaLattice.Akita.K30.Change.Rom.Seal.revisedCheck
#audit_axioms ProtogaLattice.Akita.K30.Change.Rom.Seal.revisedFields
#audit_axioms ProtogaLattice.Akita.K30.Change.Rom.Seal.revised_required
#audit_axioms ProtogaLattice.Akita.K30.Change.Rom.Seal.revised_honest
