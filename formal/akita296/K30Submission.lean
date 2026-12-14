import K30Typed

set_option autoImplicit false
set_option maxRecDepth 16384
set_option maxHeartbeats 1000000
set_option synthInstance.maxSize 512

namespace ProtogaLattice.Akita.K30

open Exec
open NightstreamFPrime.Spec.Compression.Akita
open NightstreamFPrime.Spec.Compression.Akita.Extract
open NightstreamFPrime.Spec.Checkpoint
attribute [local instance] Circuit.fact_nonSquare_v1 fieldAlgebra quadratic

variable {Wire Reply : Type} {n : ℕ}

theorem transcript_prefix [Nonempty Reply] (accept : Prefix Wire Reply n → Prop)
    (left right : ℕ → Wire) (agree : ∀ i ≤ n, left i = right i)
    (oracle : Address Wire n → Reply) (k : ℕ) :
    (transcript n accept).path left oracle k = (transcript n accept).path right oracle k := by
  induction k with
  | zero => simp only [Protocol.path, transcript, agree 0 (Nat.zero_le n)]
  | succ k ih =>
    rw [Protocol.path, Protocol.path, ih]
    generalize (transcript n accept).path right oracle k = point
    by_cases room : point.rest.length < n
    · simp only [transcript, dite_eq_left room, agree _ room]
    · simp only [transcript, dite_eq_right room]

namespace Mixed

abbrev Submission (a : Program) (Wire : Type) :=
  ∀ c, a.Channels c → Fin (maxStages + 1) → Wire

abbrev Oracle (a : Program) (Wire : Type) :=
  ∀ c, a.Channels c → Address Wire maxStages → Packet.Word (Fq2 Memory.fieldModulus 2)

variable {a : Program}

def capture (out : Output a Wire) : Submission a Wire := fun c i k => out c i k

def stream (submitted : Submission a Wire) : Output a Wire := fun c i k =>
  if h : k ≤ maxStages then submitted c i ⟨k, Nat.lt_succ_of_le h⟩ else submitted c i 0

theorem roundtrip (submitted : Submission a Wire) : capture (stream submitted) = submitted := by
  funext c i k
  simp only [capture, stream, dite_eq_left (Nat.le_of_lt_succ k.isLt)]

noncomputable def publicOracle (t : Coins a Wire) : Oracle a Wire := fun c i => (t c i).1

noncomputable def checkSubmission (f : Mixed a Wire) (s : Supply) (submitted : Submission a Wire)
    (oracle : Oracle a Wire) : Prop :=
  f.Pre (stream submitted) ∧ ∀ c i,
    ((f.route c).packet i).Accepted s (stream submitted c i) (oracle c i)

theorem check_iff (f : Mixed a Wire) (s : Supply) (p : Prover a Wire) (t : Coins a Wire) :
    f.checkSubmission s (capture (original p t)) (publicOracle t) ↔ f.Verify s p t := by
  let out := original p t
  have pre : f.Pre (stream (capture out)) ↔ f.Pre out := Iff.rfl
  refine and_congr pre (forall_congr' fun c => forall_congr' fun i => ?_)
  let packet := (f.route c).packet i
  have same : ∀ k ≤ maxStages, stream (capture out) c i k = out c i k :=
    fun k hk => by simp only [stream, capture, dite_eq_left hk]
  have path := transcript_prefix (packet.Accept s) _ _ same (publicOracle t c i) maxStages
  exact iff_of_eq (congrArg (packet.Accept s) path)

end Mixed

namespace Typed

variable (d : Deployment) {Msg : Type} (parse : Parsing d Msg)

theorem finite [Finite Msg] : Finite (Mixed.Submission d.program (Word d Msg)) := inferInstance

theorem accepted_iff (s : Supply) (p : Mixed.Prover d.program (Word d Msg))
    (t : Mixed.Coins d.program (Word d Msg)) :
    let r := d.registration (readers d parse)
    r.Accepted s p t ↔ (r.protocol s).checkSubmission s
      (Mixed.capture (Mixed.original p t)) (Mixed.publicOracle t) :=
  (Mixed.check_iff _ _ _ _).symm

end Typed
end ProtogaLattice.Akita.K30

#audit_axioms ProtogaLattice.Akita.K30.transcript_prefix
#audit_axioms ProtogaLattice.Akita.K30.Mixed.roundtrip
#audit_axioms ProtogaLattice.Akita.K30.Mixed.check_iff
#audit_axioms ProtogaLattice.Akita.K30.Typed.finite
#audit_axioms ProtogaLattice.Akita.K30.Typed.accepted_iff
