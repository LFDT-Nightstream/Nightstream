import ProtogaLattice.Implementation.Compression.Akita.Transcript.SumcheckWire

/-!
# Root setup-product sumcheck rounds

Akita d50f700 `stages/stage3.rs::verify_setup_sumcheck` uses degree two.
Jolt 25d87ba `CompressedPoly::eval_from_hint` receives the constant and quadratic
coefficients and recovers the linear coefficient from the previous claim.
-/

namespace ProtogaLattice.Exec.IVC.Lane.AkitaStageThree

open CompressedArgument
attribute [local instance] Circuit.fact_nonSquare_v1

abbrev wire : AkitaSumcheckWire.Format := ⟨2,512,2,false,by decide,by decide⟩
abbrev Body := AkitaSumcheckWire.Body wire
abbrev Step := Body × E

def advance (claim : E) (b : Body) (r : E) : E :=
  b 0 + r * (claim - b 0 - b 0 - b 1 + r*b 1)

theorem endpoints (claim : E) (b : Body) :
    advance claim b 0 + advance claim b 1 = claim := by
  simp [advance]

def finish : List Step → E → E
  | [], claim => claim
  | (b,r)::rest, claim => finish rest (advance claim b r)

end ProtogaLattice.Exec.IVC.Lane.AkitaStageThree
