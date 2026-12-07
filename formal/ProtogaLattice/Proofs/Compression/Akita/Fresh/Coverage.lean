import ProtogaLattice.Implementation.Compression.Akita.Fresh.Instances

/-! # Coverage of direct-fresh commitment parameters -/

namespace ProtogaLattice.Exec.IVC.Lane.AkitaFreshInstances

open AkitaKey30Instances (Instance Covered)

set_option maxRecDepth 8192 in
set_option maxHeartbeats 2000000 in
/-- Every registered direct-fresh parameter tuple has a dominating tuple in the same
schedule family. This compares matrix dimensions and radii. -/
theorem coverage : allInstances.length = 138 ∧ frontier.length = 34 ∧
    (∀ i ∈ frontier, i ∈ allInstances) ∧
    List.Pairwise (fun i j : Instance => ¬ i.Below j ∧ ¬ j.Below i) frontier ∧
    Covered frontier allInstances := by decide

end ProtogaLattice.Exec.IVC.Lane.AkitaFreshInstances
