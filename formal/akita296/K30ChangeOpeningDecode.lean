import K30ChangeOpeningTail
import ProtogaLattice.Implementation.Compression.Akita.Registered.Main

set_option autoImplicit false
set_option maxRecDepth 16384
set_option maxHeartbeats 1500000
set_option synthInstance.maxSize 512

namespace ProtogaLattice.Akita.K30.Change.Wire.Opening

open Exec Exec.IVC Exec.IVC.Lane
open CompressedArgument
attribute [local instance] Circuit.fact_nonSquare_v1


noncomputable section

variable (d : Deployment) {ends pp : Ends} {key : CompressedTranscript.Key} {budget : ℕ}
  {bs : Bytes} {f : File ends}

def decode (key : CompressedTranscript.Key) (budget : ℕ) (f : File ends) : Option (Front × Tail) := do
  let t ← front key f.draws.sessionBytes (requests d key f) f.arg.opening.2.val
  let u ← tail t budget
  return (t,u)

attribute [local irreducible] AkitaRegisteredCubic.verify RegisteredReplay.requests
  RegisteredReplay.read RegisteredReplay.checks front tail

theorem decode_of_registered
    (ok : RegisteredReplay.read (statements ends) pp key budget bs = some f) :
    ∃ t u, decode d key budget f = some (t,u) ∧
      AkitaV29MiddleCubic.terminal row t.points₂ t.resolved.2.1 false plan 0 budget = some u.response ∧
      u.Checked := by
  obtain ⟨read,_,opening⟩ := registered_iff.mp ok
  have hrow := (canonical read).2.1
  unfold RegisteredReplay.opening at opening
  rw [hrow, ← request_eq d key f hrow] at opening
  obtain ⟨t,r,ht,hr,_⟩ := front_of_verify _ _ _ _ _ opening
  obtain ⟨u,hu,rfl,good⟩ := tail_of_terminal _ _ _ hr
  refine ⟨t,u,?_,hr,good⟩
  unfold decode
  rw [ht]
  change (tail t budget >>= _) = _
  rw [hu]
  rfl

theorem verify_iff {e : ℕ} {data : Fin 4 → RegisteredReplay.LaneData e} :
    RegisteredReplay.verify (statements ends) data key budget bs = some f ↔
      RegisteredReplay.read (statements ends) (fun c => (data c).pp) key budget bs = some f ∧
        RegisteredReplay.checks data f = true := by
  unfold RegisteredReplay.verify
  exact Option.filter_eq_some_iff

end

end ProtogaLattice.Akita.K30.Change.Wire.Opening

#audit_axioms ProtogaLattice.Akita.K30.Change.Wire.Opening.decode
#audit_axioms ProtogaLattice.Akita.K30.Change.Wire.Opening.decode_of_registered
#audit_axioms ProtogaLattice.Akita.K30.Change.Wire.Opening.verify_iff
