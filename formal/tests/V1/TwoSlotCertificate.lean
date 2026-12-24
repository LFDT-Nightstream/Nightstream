import ProtogaLattice.Proofs.IVC.Scheme.TwoSlotCertificate
import ProtogaLattice.Proofs.Accumulation.Hash.Degree
import tests.V1.AccumulationCompiledV1
import tests.V1.TwoSlotClosed
import tests.Meta.AxiomAudit

/-!
# The certificate log at v1

Decision record: `paper/decisions/DR-041-refresh-certificate.md`, "The Lean target", unit 8 and
"Parameters at v1". The two step circuits of `v1Steps` as equation systems, the compiled step of
`AccumulationCompiledV1` on each, and the long-run theorem of variant L at v1.

* `v1StepSystem_sat_iff`: for each kind and any number of columns, the kind's CCS as an equation
  system holds of a public input and a witness exactly when the CCS holds of their assignment.
  The system has `2^25` equations, the `2 · 4` public state elements and one witness variable a
  column.
* `v1StepSystem_degree_le`: the system's degree is at most the CCS's.
* `v1Compilers`, `v1Compilers_compiles`: with `2^21` columns the systems are of the size of
  `v1Compiled`, whose code has message length `2^21`, and each kind's compiled step is on that
  kind's system. With fewer columns a system has fewer than `2^21` witness variables and does
  not have the type that `v1Compiled` takes.
* `v1Roots`, `v1_certified_knowledgeSound`: `certified_knowledgeSound` at v1 with nine children,
  from `v1TwoSlotStepsSound` and the soundness of each kind's compiled step, which stays a
  hypothesis.
-/

namespace ProtogaLattice.Tests.TwoSlotCertificateV1

open Finset Equiv ProtogaLattice.Math ProtogaLattice.Protocols ProtogaLattice.Protocols.IVC
  ProtogaLattice.Protocols.TwoSlot ProtogaLattice.Protocols.HashAccumulation
  ProtogaLattice.Protocols.HashAccumulation.CompiledStep ProtogaLattice.RoK
  ProtogaLattice.RoK.PermQuery ProtogaLattice.Exec ProtogaLattice.Exec.IVC
  ProtogaLattice.Exec.IVC.LaneTwoSlotIVC ProtogaLattice.Exec.Circuit
  ProtogaLattice.Exec.Circuit.TwoSlotStep ProtogaLattice.Tests.TwoSlotIVC
  ProtogaLattice.Tests.TwoSlotClosed ProtogaLattice.Tests.AccumulationCompiledV1
  ProtogaLattice.Tests.AccumulationSound

attribute [local instance] fact_nonSquare_v1

local notation "Q" => Params.v1Modulus

/-- **Each step circuit of v1 as an equation system.** For each kind, at any number of columns
and any number of children, the system of the kind's CCS holds of a public input and a witness
exactly when the CCS holds of their assignment. -/
theorem v1StepSystem_sat_iff {ℓz : ℕ} (h8 : 4 + 4 < 2 ^ ℓz) (children : ℕ)
    (hK : children + 1 < 2 ^ 32) (seed : List UInt8)
    (circuits : Slots (LaneStepCircuit Q 64 6 19 ℓz 4)) (B : Block Q 4)
    (lays : Slots (LaneLayoutC ℓz (2 ^ 19) 64)) (words : Slots (List ℕ)) (kind : CircuitKind)
    (x : Fin (((v1Steps h8 children hK seed circuits B lays words).cs kind).w +
      ((v1Steps h8 children hK seed circuits B lays words).cs kind).w) → Fin Q)
    (w : Fin (2 ^ ℓz) → Fin Q) :
    ((v1Steps h8 children hK seed circuits B lays words).cs kind).toSystem.Sat
        (fun j => toZ (x j)) (fun j => toZ (w j)) ↔
      ((v1Steps h8 children hK seed circuits B lays words).cs kind).satC
        (((v1Steps h8 children hK seed circuits B lays words).cs kind).assign x w) = true :=
  FqCCS.toSystem_sat_iff _ x w

/-- The degree of a kind's system is at most the degree of the kind's CCS. -/
theorem v1StepSystem_degree_le {ℓz : ℕ} (h8 : 4 + 4 < 2 ^ ℓz) (children : ℕ)
    (hK : children + 1 < 2 ^ 32) (seed : List UInt8)
    (circuits : Slots (LaneStepCircuit Q 64 6 19 ℓz 4)) (B : Block Q 4)
    (lays : Slots (LaneLayoutC ℓz (2 ^ 19) 64)) (words : Slots (List ℕ)) (kind : CircuitKind) :
    ((v1Steps h8 children hK seed circuits B lays words).cs kind).toSystem.degree ≤
      ((v1Steps h8 children hK seed circuits B lays words).cs kind).degree :=
  FqCCS.toSystem_degree_le _

variable (K : Type) [Field K] [Algebra (ZMod Q) K] (h8 : 4 + 4 < 2 ^ 21) (children : ℕ)
  (hK : children + 1 < 2 ^ 32) (seed : List UInt8)
  (circuits : Slots (LaneStepCircuit Q 64 6 19 21 4)) (B : Block Q 4)
  (lays : Slots (LaneLayoutC 21 (2 ^ 19) 64)) (words : Slots (List ℕ))
  (coords : K ≃ₗ[ZMod Q] (Fin 4 → ZMod Q)) (T : CircuitKind → V1Tags)

/-- The compiled step of v1 on each kind's step circuit with `2^21` columns, with the tags
`T kind`. -/
noncomputable def v1Compilers :
    (v1Steps h8 children hK seed circuits B lays words).StepCompilers K 4 25 7 1 123 132 8 :=
  fun kind => v1Compiled K
    ((v1Steps h8 children hK seed circuits B lays words).cs kind).toSystem coords (T kind)

/-- Each kind's compiled step of `v1Compilers` is on that kind's system. -/
theorem v1Compilers_compiles :
    (v1Steps h8 children hK seed circuits B lays words).Compiles
      (v1Compilers K h8 children hK seed circuits B lays words coords T) :=
  fun _ => rfl

/-- The capacities of the trees of both kinds' compiled steps. -/
def v1Roots : Finset (Fin 4 → ZMod Q) :=
  {(T .light).freshLeaf, (T .light).freshNode, (T .light).accLeaf, (T .light).accNode,
    (T .refresh).freshLeaf, (T .refresh).freshNode, (T .refresh).accLeaf, (T .refresh).accNode}

open Classical in
/-- **Long-run knowledge soundness of the two-slot IVC at v1 under variant L**, with nine
children and `2^21` columns, for a block whose rows from `286860` end within `2^25`: from the
soundness of each kind's compiled step within `err kind`, the share of the permutations on which
the final verifier of variant L accepts a claim of an adversary of at most `n` queries whose
extraction is not valid is at most `certError` at `n + certCalls 12 bound` queries. -/
theorem v1_certified_knowledgeSound [DecidableEq K]
    (hrows : 286860 + B.rows.length ≤ 2 ^ 25)
    (R : Relations (v1Steps h8 9 nine_children seed circuits B lays words).types)
    {err : CircuitKind → ℕ → ℝ}
    (hstep : ∀ kind, (v1Compilers K h8 9 nine_children seed circuits B lays words coords T
      kind).SoundWithin v1StepCode (v1StepCorrector K) 12 (err kind))
    {A : OracleComp (PermQuery (Block (ZMod Q) 12 4)) (Block (ZMod Q) 12 4)
      (Claim (v1Steps h8 9 nine_children seed circuits B lays words).types
        (Slots (v1Steps h8 9 nine_children seed circuits B lays words).shape.AccWitness ×
          (v1Steps h8 9 nine_children seed circuits B lays words).CertLog
            (v1Compilers K h8 9 nine_children seed circuits B lays words coords T)))}
    {n : ℕ} (hA : A.QueryBound n) (bound : ℕ) :
    (#{σ : Perm (Block (ZMod Q) 12 4) |
        (v1Steps h8 9 nine_children seed circuits B lays words).CertAccepts
          (v1Compilers K h8 9 nine_children seed circuits B lays words coords T) σ bound
          (A.run (answer σ)) ∧
        ¬ ((v1Steps h8 9 nine_children seed circuits B lays words).certExtraction
          (v1StepLayout h8 9 nine_children seed circuits B lays words) v1StepCode
          (v1StepCorrector K) σ ((logGame A (claimCheckM bound)).trace (answer σ))
          (A.run (answer σ))).Valid
            (v1Steps h8 9 nine_children seed circuits B lays words).scheme R
            (A.run (answer σ))} : ℝ) ≤
      certError (v1Compilers K h8 9 nine_children seed circuits B lays words coords T) 12
          (v1Roots T) err bound
          (n + certCalls (v1Compilers K h8 9 nine_children seed circuits B lays words coords T)
            12 bound) *
        (Fintype.card (Block (ZMod Q) 12 4)).factorial :=
  certified_knowledgeSound
    (v1TwoSlotStepsSound.1 h8 seed circuits B lays words hrows)
    (v1Compilers_compiles K h8 9 nine_children seed circuits B lays words coords T) R
    (by norm_num) hstep
    (fun kind => by cases kind <;> simp [v1Roots, v1Compilers, v1Compiled])
    (fun kind => by cases kind <;> simp [v1Roots, v1Compilers, v1Compiled])
    (fun kind => by cases kind <;> simp [v1Roots, v1Compilers, v1Compiled])
    (fun kind => by cases kind <;> simp [v1Roots, v1Compilers, v1Compiled])
    (fun _ => by change 4 ≤ 12; norm_num) (fun _ => by change 0 < 4; norm_num)
    (fun _ => by change 4 ≤ 12; norm_num) (by norm_num)
    (fun _ => by change 0 < 4; norm_num) (fun _ => by change 0 < 164; norm_num) hA bound

end ProtogaLattice.Tests.TwoSlotCertificateV1

#audit_axioms ProtogaLattice.Tests.TwoSlotCertificateV1.v1StepSystem_sat_iff
#audit_axioms ProtogaLattice.Tests.TwoSlotCertificateV1.v1StepSystem_degree_le
#audit_axioms ProtogaLattice.Tests.TwoSlotCertificateV1.v1Compilers_compiles
#audit_axioms ProtogaLattice.Tests.TwoSlotCertificateV1.v1_certified_knowledgeSound
