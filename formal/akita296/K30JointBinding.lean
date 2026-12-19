import K30JointPresentation

set_option autoImplicit false
set_option maxRecDepth 8192
set_option maxHeartbeats 900000

namespace ProtogaLattice.Akita.K30.Joint.Public

open Exec Exec.IVC Exec.IVC.Lane JointHistory
attribute [local instance] Circuit.fact_nonSquare_v1

def terminalOpening {e : ℕ} (r : RunSpec e) (o : r.Output) : r.Opening :=
  (o.final, fun i => (r.values o i).val)

theorem terminalOpening_injective {e : ℕ} (r : RunSpec e) :
    Function.Injective (terminalOpening r) := by
  intro x y eq
  obtain ⟨state, values⟩ := Prod.mk.inj eq
  apply congrArg₂ RunSpec.Output.mk state
  funext i
  apply Fin.ext
  have same := congrFun values (Fin.natAdd r.geometry.romSize i)
  simpa only [RunSpec.values, Fin.append_right] using same

variable (d : Deployment) (a b : PublicState d)

def boundaryReport (c : Fin 3) : (d.run c).Report :=
  ⟨terminalOpening (d.run c) (a.output c), terminalOpening (d.run c) (b.output c)⟩

theorem boundaryReport_valid (c : Fin 3) (left : a.Matches c) (right : b.Matches c)
    (changed : a.output c ≠ b.output c) (same : (a.header c).final = (b.header c).final) :
    (boundaryReport d a b c).Valid :=
  ⟨fun i => ((d.run c).values (a.output c) i).isLt,
    fun i => ((d.run c).values (b.output c) i).isLt,
    (terminalOpening_injective (d.run c)).ne changed,
    left.2.2.symm.trans (same.trans right.2.2)⟩

theorem output_collision (left : a.Pre) (right : b.Pre)
    (changed : a.output ≠ b.output) (same : a.header = b.header) :
    ∃ c, (boundaryReport d a b c).Valid := by
  obtain ⟨c, ne⟩ := Function.ne_iff.mp changed
  exact ⟨c, boundaryReport_valid d a b c (left.1 c) (right.1 c) ne
    (congrArg Header.final (congrFun same c))⟩

end ProtogaLattice.Akita.K30.Joint.Public

#audit_axioms ProtogaLattice.Akita.K30.Joint.Public.terminalOpening_injective
#audit_axioms ProtogaLattice.Akita.K30.Joint.Public.boundaryReport_valid
#audit_axioms ProtogaLattice.Akita.K30.Joint.Public.output_collision
