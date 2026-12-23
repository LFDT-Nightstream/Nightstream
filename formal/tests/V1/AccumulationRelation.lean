import ProtogaLattice.Proofs.Accumulation.Hash.CCS
import tests.Meta.AxiomAudit
import tests.V1.TwoSlotClosed

/-!
# The two-slot step circuits at v1 as systems of polynomial equations

Decision record: `paper/decisions/DR-041-refresh-certificate.md`, sections 1 and 2. Paper: ePrint
2025/753, Definition 5.2 and Remark 5.4. The CCS of each step circuit of `v1Steps`
(`tests.V1.TwoSlotClosed`) is read as a system of polynomial equations (`FqCCS.toSystem`), the
relation that a refresh certificate accumulates. Each `def … : Prop` states one claim, and the
`theorem` after it proves it from the library. The claims hold of the light and of the refresh
kind.

* `V1StepSystem`: an assignment with `1` in column `0` satisfies a kind's CCS exactly when its
  public state `(s_in, s_out)` as public input and the assignment as witness satisfy that CCS's
  system.
* `V1StepSystemReads`: a public input `x` and a witness `w` that satisfy a kind's system are a
  step of the two-slot augmented transition. The assignment `assign x w` reads through the kind's
  layout as an input and output of the transition, and `x` is the input's state hash followed by
  the output's state. This is `StepSound` on the equation system, for every block whose rows fit.
-/

namespace ProtogaLattice.Tests.AccumulationRelation

open ProtogaLattice.Protocols ProtogaLattice.Protocols.IVC ProtogaLattice.Protocols.TwoSlot
  ProtogaLattice.Protocols.HashAccumulation ProtogaLattice.Exec ProtogaLattice.Exec.IVC
  ProtogaLattice.Exec.Circuit ProtogaLattice.Tests.TwoSlotIVC ProtogaLattice.Tests.TwoSlotClosed

attribute [local instance] fact_nonSquare_v1

local notation "Q" => Params.v1Modulus

/-- At v1 with `K` children: an assignment `z` with `1` in column `0` satisfies a kind's step
CCS exactly when its public state `(s_in, s_out)`, as public input, and `z`, as witness, satisfy
the CCS's system of polynomial equations. -/
def V1StepSystem (K : ℕ) (hK : K + 1 < 2 ^ 32) : Prop :=
  ∀ {ℓz : ℕ} (h8 : 4 + 4 < 2 ^ ℓz) (seed : List UInt8)
    (circuits : Slots (LaneStepCircuit Q 64 6 19 ℓz 4)) (B : Block Q 4)
    (lays : Slots (LaneLayoutC ℓz (2 ^ 19) 64)) (words : Slots (List ℕ)) (kind : CircuitKind)
    (z : Fin (2 ^ ℓz) → Fin Q), (∀ j : Fin (2 ^ ℓz), j.val = 0 → z j = 1) →
    let cs := (v1Steps h8 K hK seed circuits B lays words).cs kind
    (cs.satC z = true ↔
      cs.toSystem.Sat (fun j => toZ (Fin.append (cs.inOf z) (cs.outOf z) j))
        (fun j => toZ (z j)))

theorem v1StepSystem (K : ℕ) (hK : K + 1 < 2 ^ 32) : V1StepSystem K hK :=
  fun _ _ _ _ _ _ kind z h0 => by
    intro cs
    rw [cs.append_inOf_outOf]
    exact cs.satC_iff_toSystem h0

/-- At v1 with `K` children, under any lane layouts, for every block whose rows from `firstRow`
end within `2^25`: a public input `x` and a witness `w` that satisfy a kind's system give the
assignment `assign x w`, which reads through the kind's layout as an input and output of the
two-slot augmented transition, with `x` the input's state hash followed by the output's state and
an iteration `i` such that `i + 1 < q`. -/
def V1StepSystemReads (K : ℕ) (hK : K + 1 < 2 ^ 32) (firstRow : ℕ) : Prop :=
  ∀ {ℓz : ℕ} (h8 : 4 + 4 < 2 ^ ℓz) (seed : List UInt8)
    (circuits : Slots (LaneStepCircuit Q 64 6 19 ℓz 4)) (B : Block Q 4)
    (lays : Slots (LaneLayoutC ℓz (2 ^ 19) 64)) (words : Slots (List ℕ)),
    firstRow + B.rows.length ≤ 2 ^ 25 → ∀ kind,
    let X := v1Steps h8 K hK seed circuits B lays words
    let lay := v1StepLayout h8 K hK seed circuits B lays words kind
    ∀ (x : Fin ((X.cs kind).w + (X.cs kind).w) → Fin Q) (w : Fin (2 ^ ℓz) → Fin Q),
      (X.cs kind).toSystem.Sat (fun j => toZ (x j)) (fun j => toZ (w j)) →
      X.scheme.Transition (lay.read ((X.cs kind).assign x w)).1
          (lay.read ((X.cs kind).assign x w)).2 ∧
        x = Fin.append (X.stateHash (lay.read ((X.cs kind).assign x w)).1.prior)
          (lay.read ((X.cs kind).assign x w)).2.x ∧
        (lay.read ((X.cs kind).assign x w)).1.iteration + 1 < Q

/-- `StepSound` of a kind on the equation system of its CCS. -/
theorem reads_of_stepSound {ℓz : ℕ} (X : LaneTwoSlotIVC Q 2 64 64 17 6 19 ℓz 4 3 1)
    (kind : CircuitKind) (lay : X.Layout kind) (hs : X.StepSound kind lay)
    (x : Fin ((X.cs kind).w + (X.cs kind).w) → Fin Q) (w : Fin (2 ^ ℓz) → Fin Q)
    (h : (X.cs kind).toSystem.Sat (fun j => toZ (x j)) (fun j => toZ (w j))) :
    X.scheme.Transition (lay.read ((X.cs kind).assign x w)).1
        (lay.read ((X.cs kind).assign x w)).2 ∧
      x = Fin.append (X.stateHash (lay.read ((X.cs kind).assign x w)).1.prior)
        (lay.read ((X.cs kind).assign x w)).2.x ∧
      (lay.read ((X.cs kind).assign x w)).1.iteration + 1 < Q := by
  obtain ⟨ht, hout, hin, hi⟩ := hs ((X.cs kind).assign x w)
    (fun _ hj => (X.cs kind).assign_zero x w hj) (((X.cs kind).toSystem_sat_iff x w).mp h)
  refine ⟨ht, ?_, hi⟩
  rw [← hin, ← hout, (X.cs kind).append_inOf_outOf, (X.cs kind).pubOf_assign X.two_w_lt]

theorem v1StepSystemReads :
    V1StepSystemReads 9 nine_children 286860 ∧ V1StepSystemReads 10 ten_children 305452 :=
  ⟨fun h8 seed circuits B lays words hR kind =>
      reads_of_stepSound _ kind _ (v1TwoSlotStepsSound.1 h8 seed circuits B lays words hR kind),
    fun h8 seed circuits B lays words hR kind =>
      reads_of_stepSound _ kind _ (v1TwoSlotStepsSound.2 h8 seed circuits B lays words hR kind)⟩

end ProtogaLattice.Tests.AccumulationRelation

#audit_axioms ProtogaLattice.Tests.AccumulationRelation.v1StepSystem
#audit_axioms ProtogaLattice.Tests.AccumulationRelation.reads_of_stepSound
#audit_axioms ProtogaLattice.Tests.AccumulationRelation.v1StepSystemReads
