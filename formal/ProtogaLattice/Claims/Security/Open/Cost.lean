import ProtogaLattice.Implementation.Folding.Lane.Verifier.SuccinctFoldCost
import ProtogaLattice.Proofs.Folding.Lane.Prover.Cost

/-!
# Cost propositions for the single-function v1 lane

HyperNova Definitions 7 and 8. Budgets and finite-control sizes are supplied before the machines.
Concrete deployment bounds require specifying and meeting these budgets.
-/

namespace ProtogaLattice.Claims.OpenCost

open ProtogaLattice.Exec ProtogaLattice.Exec.IVC.LaneCost

export ProtogaLattice.Exec.IVC.LaneCost (key_preparation bounded_key_preparation fold_prover succinct_fold)

end ProtogaLattice.Claims.OpenCost
