import ProtogaLattice.Proofs.Accumulation.Hash.Degree
import tests.Meta.AxiomAudit
import tests.V1.TwoSlotClosed

/-!
# The accumulation relation at v1

Decision record: `paper/decisions/DR-041-refresh-certificate.md`, sections 1 and 2. Paper: ePrint
2025/753, Remark 5.4 and Construction 10.4. Each `def … : Prop` states one claim, and the
`theorem` after it proves it from the library.

* `V1StepSystemDegree`: the system of polynomial equations of each step circuit of `v1Steps`
  (`tests.V1.TwoSlotClosed`) has degree at most `7`, the degree of the circuit's CCS.
-/

namespace ProtogaLattice.Tests.AccumulationJoin

open ProtogaLattice.Protocols ProtogaLattice.Protocols.IVC ProtogaLattice.Protocols.TwoSlot
  ProtogaLattice.Protocols.HashAccumulation ProtogaLattice.Exec ProtogaLattice.Exec.IVC
  ProtogaLattice.Exec.Circuit ProtogaLattice.Tests.TwoSlotIVC ProtogaLattice.Tests.TwoSlotClosed

attribute [local instance] fact_nonSquare_v1

local notation "Q" => Params.v1Modulus

/-- At v1 with `K` children, for the light and the refresh kind: the step CCS has degree `7`, and
its system of polynomial equations has degree at most `7` (Definition 5.1's `d`). -/
def V1StepSystemDegree (K : ℕ) (hK : K + 1 < 2 ^ 32) : Prop :=
  ∀ {ℓz : ℕ} (h8 : 4 + 4 < 2 ^ ℓz) (seed : List UInt8)
    (circuits : Slots (LaneStepCircuit Q 64 6 19 ℓz 4)) (B : Block Q 4)
    (lays : Slots (LaneLayoutC ℓz (2 ^ 19) 64)) (words : Slots (List ℕ)) (kind : CircuitKind),
    let cs := (v1Steps h8 K hK seed circuits B lays words).cs kind
    cs.degree = 7 ∧ cs.toSystem.degree ≤ 7

theorem v1StepSystemDegree (K : ℕ) (hK : K + 1 < 2 ^ 32) : V1StepSystemDegree K hK :=
  fun h8 seed circuits B lays words kind => by
    intro cs
    have hd : cs.degree = 7 := by cases kind <;> rfl
    exact ⟨hd, hd ▸ cs.toSystem_degree_le⟩

end ProtogaLattice.Tests.AccumulationJoin

#audit_axioms ProtogaLattice.Tests.AccumulationJoin.v1StepSystemDegree
