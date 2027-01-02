import Mathlib.FieldTheory.Finite.GaloisField
import tests.V1.TwoSlotCertificateFirstFail
import tests.Meta.AxiomAudit

/-!
# Non-vacuity of the joint statement of variant L at v1

Decision record: `paper/decisions/DR-041-refresh-certificate.md`, "Parameters at v1".
`V1CertifiedRunFirstFail` (`tests.V1.TwoSlotCertificateFirstFail`) bounds the permutations on
which the final verifier accepts a claim and the extractor fails. The bound says nothing if no
challenge field has the coordinates it asks for, if no block meets its fit, or if the final
verifier accepts no claim. The conventions are those of `tests.Meta.NonVacuity`: a `…NonVacuous`
target states the hypotheses on a fixed instance, and an `example` after it feeds them to the
theorem, here with an adversary and its query bound.

* `V1ChallengeField`, `v1ChallengeField_card`, `v1ChallengeCoords`: the Galois field of `q^4`
  elements, a challenge field with coordinates of length 4 over `q = 2^64 − 59`.
* `V1CertifiedRunFirstFailNonVacuous`: with `children` children, the reference block
  `chainApp.block` fits on its `field` spans, and for every seed, circuits, words, five tags a
  kind and every permutation of the sponge's states, the final verifier of variant L accepts
  some claim of one step at the bound `bound`. The tags are any, so they may all be equal.
* `v1CertifiedRunFirstFailNonVacuousNine`, `v1CertifiedRunFirstFailNonVacuousTen`: it holds at
  the bound `2^30` with nine and with ten children. The accepted claim is the honest prover's
  for one valid step, from the completeness half of `V1CertifiedRunFirstFail`.
-/

namespace ProtogaLattice.Tests.TwoSlotCertificateNonVacuity

open Equiv ProtogaLattice.Protocols ProtogaLattice.Protocols.IVC ProtogaLattice.Protocols.TwoSlot
  ProtogaLattice.RoK ProtogaLattice.Exec ProtogaLattice.Exec.IVC
  ProtogaLattice.Exec.IVC.LaneTwoSlotIVC ProtogaLattice.Exec.Circuit
  ProtogaLattice.Exec.Circuit.TwoSlotStep ProtogaLattice.Tests.TwoSlotIVC
  ProtogaLattice.Tests.TwoSlotClosed ProtogaLattice.Tests.AccumulationCompiledV1
  ProtogaLattice.Tests.TwoSlotCertificateV1 ProtogaLattice.Tests.TwoSlotCertificateRun
  ProtogaLattice.Tests.TwoSlotCertificateFirstFail ProtogaLattice.Tests.TwoSlotStepCount

attribute [local instance] fact_nonSquare_v1

local notation "Q" => Params.v1Modulus

/-- A challenge field of `q^4` elements: the Galois field of that order. -/
abbrev V1ChallengeField : Type := GaloisField Q 4

noncomputable instance : Fintype V1ChallengeField := Fintype.ofFinite _

noncomputable instance : DecidableEq V1ChallengeField := Classical.decEq _

theorem v1ChallengeField_card : Fintype.card V1ChallengeField = Q ^ 4 := by
  rw [← Nat.card_eq_fintype_card]
  exact GaloisField.card Q 4 (by norm_num)

/-- Coordinates of length 4 of the challenge field over the v1 field. -/
noncomputable def v1ChallengeCoords : V1ChallengeField ≃ₗ[ZMod Q] (Fin 4 → ZMod Q) :=
  v1Coords V1ChallengeField v1ChallengeField_card

/-- **The hypotheses of `V1CertifiedRunFirstFail` hold together and its acceptance event is not
empty**, with `children` children at the chain bound `bound`. The reference block fits on its
`field` spans from row `firstRow` and column `firstCol`, and for the challenge field
`V1ChallengeField` with the coordinates `v1ChallengeCoords`, every seed, circuits, words and
tags, and every permutation of the sponge's states, the final verifier of variant L accepts a
claim of one step at the bound `bound`. -/
def V1CertifiedRunFirstFailNonVacuous (children : ℕ) (hK : children + 1 < 2 ^ 32)
    (firstRow firstCol bound : ℕ) : Prop :=
  V1StepFits firstRow firstCol 19 chainApp.block chainApp.block.fields ∧
    ∀ (seed : List UInt8) (circuits : Slots (LaneStepCircuit Q 64 6 19 19 4))
      (words : Slots (List ℕ)) (T : CircuitKind → V1Tags) (σ : Perm (Block (ZMod Q) 12 4)),
      let lays := stepSpanLays 19 firstCol chainApp.block.fields
      let X := v1Steps v1Columns children hK seed circuits chainApp.block lays words
      let Zs := v1Compilers V1ChallengeField v1Columns children hK seed circuits chainApp.block
        lays words v1ChallengeCoords T
      ∃ c : Claim X.types (Slots X.shape.AccWitness × X.CertLog Zs),
        X.CertAccepts Zs σ bound c ∧ c.steps = 1

/-- At `2^30` certificates a kind the runs of one step are covered. -/
theorem one_le_v1CertRun : 1 ≤ v1CertRun (2 ^ 30) := by
  rw [v1CertRun_values.2.1]
  norm_num

theorem v1CertifiedRunFirstFailNonVacuousNine :
    V1CertifiedRunFirstFailNonVacuous 9 nine_children 286860 302317 (2 ^ 30) := by
  have fits := (v1TwoSlotStepsFit 19 (le_refl 19)).1
  refine ⟨fits, fun seed circuits words T σ => ?_⟩
  obtain ⟨log, -, -, hacc⟩ := (v1CertifiedRunFirstFail seed circuits chainApp.block
    chainApp.block.fields words fits v1ChallengeCoords T).1 σ (fun _ => 0)
    [chainApp.witness fun _ => 0] ⟨(chainApp.block_complete fun _ => 0).1, trivial⟩
    one_le_v1CertRun
  exact ⟨_, hacc, rfl⟩

theorem v1CertifiedRunFirstFailNonVacuousTen :
    V1CertifiedRunFirstFailNonVacuous 10 ten_children 305452 322123 (2 ^ 30) := by
  have fits := (v1TwoSlotStepsFit 19 (le_refl 19)).2
  refine ⟨fits, fun seed circuits words T σ => ?_⟩
  obtain ⟨log, -, -, hacc⟩ := (v1CertifiedRunFirstFailTen seed circuits chainApp.block
    chainApp.block.fields words fits v1ChallengeCoords T).1 σ (fun _ => 0)
    [chainApp.witness fun _ => 0] ⟨(chainApp.block_complete fun _ => 0).1, trivial⟩
    one_le_v1CertRun
  exact ⟨_, hacc, rfl⟩

example (seed : List UInt8) (circuits : Slots (LaneStepCircuit Q 64 6 19 19 4))
    (words : Slots (List ℕ)) (T : CircuitKind → V1Tags)
    (A : OracleComp (PermQuery (Block (ZMod Q) 12 4)) (Block (ZMod Q) 12 4)
      (Claim (v1Steps v1Columns 9 nine_children seed circuits chainApp.block
          (stepSpanLays 19 302317 chainApp.block.fields) words).types
        (Slots (v1Steps v1Columns 9 nine_children seed circuits chainApp.block
            (stepSpanLays 19 302317 chainApp.block.fields) words).shape.AccWitness ×
          (v1Steps v1Columns 9 nine_children seed circuits chainApp.block
            (stepSpanLays 19 302317 chainApp.block.fields) words).CertLog
            (v1Compilers V1ChallengeField v1Columns 9 nine_children seed circuits chainApp.block
              (stepSpanLays 19 302317 chainApp.block.fields) words v1ChallengeCoords T))))
    (n : ℕ) (hA : A.QueryBound n) (hn : n ≤ 2 ^ 64) : True :=
  (fun _ => trivial) ((v1CertifiedRunFirstFail seed circuits chainApp.block
    chainApp.block.fields words v1CertifiedRunFirstFailNonVacuousNine.1 v1ChallengeCoords T).2 A
    n hA hn)

end ProtogaLattice.Tests.TwoSlotCertificateNonVacuity

#audit_axioms ProtogaLattice.Tests.TwoSlotCertificateNonVacuity.v1ChallengeField_card
#audit_axioms ProtogaLattice.Tests.TwoSlotCertificateNonVacuity.one_le_v1CertRun
#audit_axioms ProtogaLattice.Tests.TwoSlotCertificateNonVacuity.v1CertifiedRunFirstFailNonVacuousNine
#audit_axioms ProtogaLattice.Tests.TwoSlotCertificateNonVacuity.v1CertifiedRunFirstFailNonVacuousTen
