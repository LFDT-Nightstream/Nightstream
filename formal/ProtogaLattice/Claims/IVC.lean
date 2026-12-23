import ProtogaLattice.Claims.IVC.RecursiveUpdate
import ProtogaLattice.Claims.IVC.KnowledgeSoundness
import ProtogaLattice.Claims.IVC.Completeness
import ProtogaLattice.Claims.IVC.V1KnowledgeSoundness
import ProtogaLattice.Claims.IVC.V2Key28KnowledgeSoundness
import ProtogaLattice.Claims.IVC.AdaptiveChoice
import ProtogaLattice.Claims.IVC.V2Key28Completeness

/-!
# IVC for one step function

DR-018 specializes HyperNova Construction 2 to one function and folds once more before
the final check. Its reverse extraction follows Lemma 18. [HyperNova](https://eprint.iacr.org/2023/573)
[Nebula](https://eprint.iacr.org/2024/1605), Construction 2, separately
binds a carried witness commitment. The statements below concern PGL's state and accumulator.
For the computational guarantees after the prover sees setup, see
`Claims.Security.adaptive_history_from_decoded_chains` and `Claims.Security.adaptive_history_any_depth`.
The former charges the terminal evidence rate of the selected chains. Each extractor on those
chains uses the machine's private bit string (`Claims.Security.adaptive_physical_chain`).
The latter assumes bounds on the two primitive reporters.
`Claims.Security.recursive_closure_fails` gives explicit stage budgets at which
uncharged private-coin relabeling violates the earlier closure premise.
`Claims.Security.clear_history` uses inherited tapes and per-stage budgets.
`Claims.Security.canonical_recursive_closure` discharges its closure premise on the canonical wire at a fixed-setup finite-table budget.
`Claims.Security.normalized_chain_machines` gives the bounded result on reindexed tapes.
-/
