import K30ChangeSubmittedTrial

set_option autoImplicit false
set_option maxRecDepth 8192
set_option maxHeartbeats 1100000
set_option synthInstance.maxSize 512

namespace ProtogaLattice.Akita.K30.Change.Rom.Filter

open Exec Exec.IVC Exec.IVC.Lane Protocols.IVC
open NightstreamFPrime.Spec.Compression.Akita
open Live.Serialized (Parsed parse config)
attribute [local instance low] Classical.propDecidable
attribute [local irreducible] Duplex.hash LaneIVC.pp deriveKey CompressedTranscript.key30Bytes
attribute [local instance] Circuit.fact_nonSquare_v1 fieldAlgebra K30.quadratic

noncomputable section

variable (b : Live.Setup) (a : Seed)

def state (p : Parsed) : PublicState (b.programs.deploy a) Lane.Change.Ends :=
  p.state b a (fun _ => Classical.arbitrary _)

theorem state_eq (p : Parsed) (s : Supply) (answers : Compact.Answers) :
    (p.submission b a s answers).state = state b a p := rfl

private def invalid : Live.Serialized.Submission :=
  ⟨⟨ByteArray.empty, [], ByteArray.empty, ByteArray.empty⟩, ByteArray.empty⟩

private theorem parse_invalid : parse b invalid = none := by
  cases h : parse b invalid with
  | none => rfl
  | some p =>
    have txs := (Register.read_sound (Live.Serialized.parsed h).1).2.1
    exact absurd txs (by decide : [] ≠ Register.transactions)

variable (s : Supply) (pass : Parsed → Prop) (raw : Live.Serialized.Submission)

def select : Live.Serialized.Submission :=
  match parse b raw with
  | none => invalid
  | some p => if pass p then raw else invalid

theorem parse_select (p : Parsed) :
    parse b (select b pass raw) = some p ↔ parse b raw = some p ∧ pass p := by
  unfold select
  cases h : parse b raw with
  | none => simp [parse_invalid]
  | some q =>
    by_cases ok : pass q <;> simp [ok, h, parse_invalid] <;> exact fun eq => eq ▸ ok

theorem selected (test : Live.Serialized.Test) (fs : Live.Serialized.Oracle b a)
    (hash : Compact.Hash) :
    Live.Serialized.observed b test a s
      ((Compact.verify (config b a s) (select b pass raw)).eval fs hash) ↔
      Live.Serialized.observed b (fun a' s' v => test a' s' v ∧ pass v.packet) a s
        ((Compact.verify (config b a s) raw).eval fs hash) := by
  unfold Compact.verify
  simp only [config]
  unfold select
  cases h : parse b raw with
  | none => simp only [parse_invalid, Digest.Run.eval, Live.Serialized.observed]
  | some p =>
    by_cases ok : pass p <;>
      simp [ok, h, parse_invalid, Digest.Run.eval_follow,
        Compact.ask, Digest.Run.eval, Live.Serialized.observed]

end
end ProtogaLattice.Akita.K30.Change.Rom.Filter

#audit_axioms ProtogaLattice.Akita.K30.Change.Rom.Filter.state
#audit_axioms ProtogaLattice.Akita.K30.Change.Rom.Filter.state_eq
#audit_axioms ProtogaLattice.Akita.K30.Change.Rom.Filter.select
#audit_axioms ProtogaLattice.Akita.K30.Change.Rom.Filter.parse_select
#audit_axioms ProtogaLattice.Akita.K30.Change.Rom.Filter.selected
