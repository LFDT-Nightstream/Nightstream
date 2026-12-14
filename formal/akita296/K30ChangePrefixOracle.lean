import K30ChangePrefixRaw
import K30ChangePrefixRun

set_option autoImplicit false
set_option maxRecDepth 8192
set_option maxHeartbeats 400000
set_option synthInstance.maxSize 512

namespace ProtogaLattice.Akita.K30.Change.Wire.Prefix

open Exec Exec.IVC Exec.IVC.Lane
open CompressedArgument
open ProtogaLattice.Compression
open NightstreamFPrime.Spec.Compression.Akita.Extract
open Fresh24 K30Challenges
attribute [local instance] Circuit.fact_nonSquare_v1

noncomputable section

open Compression.Verifier
attribute [local irreducible] Duplex.hash LaneIVC.pp deriveKey

abbrev Replies := Fin 165 → Reply

def extend (r : Replies) (k : ℕ) : Reply := if h : k < 165 then r ⟨k,h⟩ else r 0

theorem extend_eq (r : Replies) (i : Fin 165) : extend r i.val = r i :=
  dite_eq_left i.isLt

variable (d : Deployment) (ends : Ends) (x : Raw) (r : Replies)
  (session : Fin 4 → CompressedTranscript.Word)

theorem fair :
    Fair (sample Reply (Fin 25 → E)) ∧
    Fair (sample Reply E) ∧
    Fair (sample Reply (Fin 4 → Base)) ∧
    Fair (sample Reply (Challenges (d.plan.setup.argParams d.steps))) ∧
    Fair (sample Reply (Fin 2 → E)) :=
  ⟨sample_fair ⟨_, fair_fields (by decide)⟩, sample_fair ⟨_, fair_scalar⟩,
    sample_fair (exists_fair_base (d.plan.setup.argParams d.steps) rfl),
    sample_fair (exists_fair_challenges (d.plan.setup.argParams d.steps) rfl
      d.plan.enough.claims d.plan.enough.span), sample_fair ⟨_, fair_fields (by decide)⟩⟩

def oracleFile : File ends :=
  let answer := extend r
  let ch := weights d answer
  let tau := sample Reply (Fin 4 → Base) (answer 108)
  let scalar := fun i => sample Reply E (answer i)
  ⟨x.parts, x.arg, (29,29), {
    fresh := fun c => ⟨sample Reply (Fin 25 → E) (answer (27*c.val)), scalar (27*c.val+1),
      fun i => scalar (27*c.val+2+i.val)⟩
    tau := fun i => ⟨(tau i).val, ZMod.val_lt _⟩
    omega := ch.omega
    delta := ch.delta
    mu := ch.mu
    psi := ch.psi
    xi := ch.xi
    lambda := ch.lam
    beta := ch.2.2.2
    rho := fun i => scalar (110+i.val)
    column := sample Reply (Fin 2 → E) (answer 139)
    zeta := fun i => scalar (140+i.val)
    session := session
  }⟩

theorem oracleAnswers : Answers d (oracleFile d ends x r session) (extend r) where
  alpha _ := rfl
  gamma _ := rfl
  fresh _ _ := rfl
  tau := by
    funext i
    exact (ZMod.natCast_zmod_val (sample Reply (Fin 4 → Base) (extend r 108) i)).symm
  weights := rfl
  rho _ := rfl
  column := rfl
  zeta _ := rfl

theorem oracleStateLink {X : Type} (output : X) {key : CompressedTranscript.Key} {bs : Bytes}
    (parsed : parseRaw key bs = some x) (c : Fin 4) :
    ((state d output (oracleFile d ends x r session)).names c).stateLink := by
  obtain ⟨_, _, read, _⟩ := rawParsed parsed
  exact (CompressedPrefix.pre d.room d.seed d.block d.spans c (statements ends c) (x.parts c)
    ((CompressedPrefix.parsed _ _ _ _ read).1 c)).2.2.1

theorem oracleCanonical {key : CompressedTranscript.Key} {bs : Bytes}
    (parsed : parseRaw key bs = some x) :
    bs = encode (oracleFile d ends x r session) ∧
      requests d key (oracleFile d ends x r session) =
        RegisteredReplay.requests key (oracleFile d ends x r session) :=
  ⟨rawCanonical parsed, request_eq d key _ rfl⟩

end
end ProtogaLattice.Akita.K30.Change.Wire.Prefix

#audit_axioms ProtogaLattice.Akita.K30.Change.Wire.Prefix.extend_eq
#audit_axioms ProtogaLattice.Akita.K30.Change.Wire.Prefix.fair
#audit_axioms ProtogaLattice.Akita.K30.Change.Wire.Prefix.oracleAnswers
#audit_axioms ProtogaLattice.Akita.K30.Change.Wire.Prefix.oracleStateLink
#audit_axioms ProtogaLattice.Akita.K30.Change.Wire.Prefix.oracleCanonical
