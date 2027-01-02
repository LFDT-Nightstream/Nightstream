import ProtogaLattice.Proofs.IVC.Scheme.TwoSlotCertificate
import ProtogaLattice.Proofs.Accumulation.Hash.Degree
import tests.V1.AccumulationCompiledSound
import tests.V1.AccumulationJoin
import tests.V1.TwoSlotClosed
import tests.Meta.AxiomAudit

/-!
# The certificate log at v1

Decision record: `paper/decisions/DR-041-refresh-certificate.md`, "The Lean target", unit 8 and
"Parameters at v1". The two step circuits of `v1Steps` as equation systems, the compiled step of
`AccumulationCompiledV1` on each, the final verifier's calls, and the closed form of the error
that adds over the certificates. The long-run theorem at v1 is in
`tests.V1.TwoSlotCertificateFirstFail`, with one step error a chain.

* `v1StepSystem_sat_iff`: for each kind and any number of columns, the kind's CCS as an equation
  system holds of a public input and a witness exactly when the CCS holds of their assignment.
  The system has `2^25` equations, the `2 · 4` public state elements and one witness variable a
  column.
* `v1StepSystem_degree_le`: the system's degree is at most the CCS's.
* `v1Compilers`, `v1Compilers_compiles`: with `2^19` columns, the least power of two that holds
  the refresh circuit's 285,568, the systems are of the size of `v1Compiled`, whose code has
  message length `2^19` and length `2^23`, and each kind's compiled step is on that kind's
  system.
* `v1Compilers_sound`: each kind's compiled step is sound within `(N + 5634) · 2^-120`, from
  `v1_compiled_sound` and the degree `7` of each step circuit (`v1StepSystemDegree`).
* `v1Compilers_decideCalls`, `v1CertCalls`, `v1Compilers_certCalls`: the final verifier calls
  the permutation at most `2 (5634 bound + 21523360)` times: 5634 a certificate, and for the
  decider of each chain one call a node of the tree of arity 3 and height 15, `3^15` leaves and
  `(3^15 − 1) / 2` nodes above them.
* `v1Roots`, `card_v1Roots_le`: the eight capacities of the trees of both kinds.
* `v1TreeEscapeShare_le`: the escapes of one tree at `N` queries are at most
  `(N² + 8N)/(q^4 − 1) + N (N − 1)/q^4`.
* `v1CertError`, `v1Compilers_certError_le`: `LaneTwoSlotIVC.certError`, the error that adds the
  step's error over the certificates, is at most `2 bound (N + 5634) 2^-120` for the steps and
  the escapes of the four trees.
* `v1RunCertificates`, `v1CertError_run`: 16,132 certificates of 65 steps hold `2^20` steps, the
  final verifier calls the permutation 224,822,096 times at that bound, and the error that adds
  over the certificates is there between `2^-42` and `2^-41` at `2^64` queries. No theorem at v1
  states that bound of a verifier: `v1CertFirstError_le_certError` compares it with the one in
  use.
-/

namespace ProtogaLattice.Tests.TwoSlotCertificateV1

open Finset Equiv ProtogaLattice.Math ProtogaLattice.Protocols ProtogaLattice.Protocols.IVC
  ProtogaLattice.Protocols.TwoSlot ProtogaLattice.Protocols.HashAccumulation
  ProtogaLattice.Protocols.HashAccumulation.CompiledStep ProtogaLattice.RoK
  ProtogaLattice.RoK.PermQuery ProtogaLattice.Exec ProtogaLattice.Exec.IVC
  ProtogaLattice.Exec.IVC.LaneTwoSlotIVC ProtogaLattice.Exec.Circuit
  ProtogaLattice.Exec.Circuit.TwoSlotStep ProtogaLattice.Tests.TwoSlotIVC
  ProtogaLattice.Tests.TwoSlotClosed ProtogaLattice.Tests.AccumulationCompiledV1
  ProtogaLattice.Tests.AccumulationSound ProtogaLattice.Tests.AccumulationCompiledSound
  ProtogaLattice.Tests.AccumulationJoin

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

variable (K : Type) [Field K] [Algebra (ZMod Q) K] (h8 : 4 + 4 < 2 ^ 19) (children : ℕ)
  (hK : children + 1 < 2 ^ 32) (seed : List UInt8)
  (circuits : Slots (LaneStepCircuit Q 64 6 19 19 4)) (B : Block Q 4)
  (lays : Slots (LaneLayoutC 19 (2 ^ 19) 64)) (words : Slots (List ℕ))
  (coords : K ≃ₗ[ZMod Q] (Fin 4 → ZMod Q)) (T : CircuitKind → V1Tags)

/-- The compiled step of v1 on each kind's step circuit with `2^19` columns, with the tags
`T kind`. -/
noncomputable def v1Compilers :
    (v1Steps h8 children hK seed circuits B lays words).StepCompilers K 4 23 7 1 123 132 8 :=
  fun kind => v1Compiled K
    ((v1Steps h8 children hK seed circuits B lays words).cs kind).toSystem coords (T kind)

/-- Each kind's compiled step of `v1Compilers` is on that kind's system. -/
theorem v1Compilers_compiles :
    (v1Steps h8 children hK seed circuits B lays words).Compiles
      (v1Compilers K h8 children hK seed circuits B lays words coords T) :=
  fun _ => rfl

/-- A step circuit of v1 has `4 + 4` public elements, at which the compiled verifier calls the
permutation at most 5634 times. -/
theorem v1Steps_verifyCalls :
    (69 * ((v1Steps h8 children hK seed circuits B lays words).w +
      (v1Steps h8 children hK seed circuits B lays words).w) + 467) / 12 + 5550 = 5634 :=
  (congrArg (fun w => (69 * (w + w) + 467) / 12 + 5550)
    (show (v1Steps h8 children hK seed circuits B lays words).w = 4 from rfl)).trans
    (by norm_num)

/-- **Each kind's compiled step at v1 is knowledge sound** within `(N + 5634) · 2^-120` at `N`
queries, 5634 the verifier's calls at the `4 + 4` public elements of a step circuit. No
hypothesis is left: the degree of each step circuit's system is at most `7`. -/
theorem v1Compilers_sound [Fintype K] [DecidableEq K] (kind : CircuitKind) :
    (v1Compilers K h8 children hK seed circuits B lays words coords T kind).SoundWithin
      v1StepCode (v1StepCorrector K) 12 fun N => ((N + 5634 : ℕ) : ℝ) * (1 / 2 ^ 120) := by
  have h := v1_compiled_sound K
    ((v1Steps h8 children hK seed circuits B lays words).cs kind).toSystem coords (T kind)
    (v1StepSystemDegree children hK h8 seed circuits B lays words kind).2
  rwa [v1Steps_verifyCalls] at h

/-- The capacities of the trees of both kinds' compiled steps. -/
def v1Roots : Finset (Fin 4 → ZMod Q) :=
  {(T .light).freshLeaf, (T .light).freshNode, (T .light).accLeaf, (T .light).accNode,
    (T .refresh).freshLeaf, (T .refresh).freshNode, (T .refresh).accLeaf, (T .refresh).accNode}

theorem card_v1Roots_le : #(v1Roots T) ≤ 8 :=
  (card_insert_le _ _).trans (Nat.succ_le_succ ((card_insert_le _ _).trans
    (Nat.succ_le_succ card_le_six)))

/-! ## The final verifier's calls and the error in closed form -/

/-- **The decider's calls at v1**: 21,523,360 for each chain, one for each of the `3^15` leaves
and one for each of the `(3^15 − 1) / 2` nodes above them, between `2^24` and `2^25`. -/
theorem v1Compilers_decideCalls (kind : CircuitKind) :
    (v1Compilers K h8 children hK seed circuits B lays words coords T kind).decideCalls 12 =
        21523360 ∧
      3 ^ 15 + (3 ^ 15 - 1) / 2 = 21523360 ∧ 2 ^ 24 < 21523360 ∧ 21523360 < 2 ^ 25 := by
  have hpath : ∀ n d : ℕ, Duplex.hashCalls 12 n d = (n - 1) / 12 + (d + 12 - 1) / 12 :=
    fun n d => hashCalls_eq (by norm_num) n d
  refine ⟨?_, by norm_num, by norm_num, by norm_num⟩
  rw [decideCalls, HashTree.SpongeTree.rootCalls_eq _ (show 2 ≤ 3 by norm_num)]
  simp only [hpath]
  change 3 ^ 15 * ((4 - 1) / 12 + (4 + 12 - 1) / 12) +
    (3 ^ 15 - 1) / (3 - 1) * ((3 * 4 - 1) / 12 + (4 + 12 - 1) / 12) = 21523360
  norm_num

/-- The calls of the final verifier of variant L at v1 on chains of at most `bound` certificates:
for each of the two kinds, 5634 a certificate and the decider's 21,523,360, one a node of the
accumulator's tree. -/
def v1CertCalls (bound : ℕ) : ℕ :=
  2 * (bound * 5634 + 21523360)

theorem v1Compilers_certCalls (bound : ℕ) :
    certCalls (v1Compilers K h8 children hK seed circuits B lays words coords T) 12 bound =
      v1CertCalls bound := by
  have hverify : ∀ kind, (v1Compilers K h8 children hK seed circuits B lays words coords T
      kind).verifyCalls 12 = 5634 := fun kind =>
    (v1Compiled_verifyCalls K
      ((v1Steps h8 children hK seed circuits B lays words).cs kind).toSystem coords (T kind)).trans
      (v1Steps_verifyCalls h8 children hK seed circuits B lays words)
  have hdecide : ∀ kind, (v1Compilers K h8 children hK seed circuits B lays words coords T
      kind).decideCalls 12 = 21523360 := fun kind =>
    (v1Compilers_decideCalls K h8 children hK seed circuits B lays words coords T kind).1
  rw [certCalls, chainCalls, chainCalls, hverify, hverify, hdecide, hdecide, v1CertCalls]
  ring

/-- **The error of variant L at v1 that adds over the certificates, in closed form**, at `N`
queries in all and chains of at most `bound` certificates: `(N + 5634) · 2^-120` for each certificate of each kind, and for
each of the four trees the capacity collisions `(N² + 8N)/(q^4 − 1)` and the digest collisions
`N (N − 1)/q^4`. -/
def v1CertError (bound N : ℕ) : ℚ :=
  2 * bound * (((N + 5634 : ℕ) : ℚ) * (1 / 2 ^ 120)) +
    4 * (((N ^ 2 + 8 * N : ℕ) : ℚ) / (Q ^ 4 - 1 : ℕ) + ((N * (N - 1) : ℕ) : ℚ) / (Q ^ 4 : ℕ))

/-- The escapes of a tree with digests of 4 elements at v1, under at most eight capacities and at
`N ≤ 2^128` queries, in closed form. -/
theorem v1TreeEscapeShare_le {roots : Finset (Fin 4 → ZMod Q)} (hroots : #roots ≤ 8) {N : ℕ}
    (hN : N ≤ 2 ^ 128) :
    treeEscapeShare (ZMod Q) 12 4 roots 4 N ≤
      ((N ^ 2 + 8 * N : ℕ) : ℚ) / (Q ^ 4 - 1 : ℕ) + ((N * (N - 1) : ℕ) : ℚ) / (Q ^ 4 : ℕ) := by
  have h12 : 2 ^ 128 ≤ Q ^ 12 := by rw [Params.v1Modulus_eq]; norm_num
  have h4 : 2 ≤ Q ^ 4 := by rw [Params.v1Modulus_eq]; norm_num
  have hclosed := HashTree.permEscapeSum_digest_le (Rr := Q ^ 12) (Cc := Q ^ 4) (φ := Q ^ (12 - 4) * Q ^ 4)
    (D := Q ^ 4) 8 1 0 (by ring) (hN.trans h12) h4 (by positivity)
  rw [treeEscapeShare, card_v1Rate, card_v1Block, card_v1Field,
    show Q ^ 16 = Q ^ 12 * Q ^ 4 by ring]
  refine (permEscapeSum_mono (fun j => ?_) _ _ _).trans (hclosed.trans (le_of_eq ?_))
  · exact Nat.add_le_add
      (Nat.mul_le_mul_right (Q ^ 12) (Nat.add_le_add_left hroots (2 * j + 1)))
      (by rw [Nat.one_mul, Nat.add_zero])
  · simp

/-- **`certError` at v1 is at most its closed form**, up to `2^128` queries in all. -/
theorem v1Compilers_certError_le [Fintype K] (bound : ℕ) {N : ℕ} (hN : N ≤ 2 ^ 128) :
    certError (v1Compilers K h8 children hK seed circuits B lays words coords T) 12 (v1Roots T)
        (fun _ N => ((N + 5634 : ℕ) : ℝ) * (1 / 2 ^ 120)) bound N ≤
      ((v1CertError bound N : ℚ) : ℝ) := by
  have hesc := (Rat.cast_le (K := ℝ)).mpr (v1TreeEscapeShare_le (card_v1Roots_le T) hN)
  have hfresh : ∀ kind, (v1Compilers K h8 children hK seed circuits B lays words coords T
      kind).fresh.digest = 4 := fun _ => rfl
  have hacc : ∀ kind, (v1Compilers K h8 children hK seed circuits B lays words coords T
      kind).acc.digest = 4 := fun _ => rfl
  rw [certError, chainError, chainError, hfresh, hfresh, hacc, hacc, v1CertError]
  push_cast at hesc ⊢
  linarith

/-- 16,132 certificates of 65 steps hold `2^20` steps, and 16,131 do not. -/
theorem v1RunCertificates : 2 ^ 20 ≤ 16132 * 65 ∧ 16131 * 65 < 2 ^ 20 := by
  constructor <;> norm_num

/-- At 16,132 certificates a kind the final verifier calls the permutation 224,822,096 times,
between `2^27` and `2^28`, and the error that adds over the certificates is below `2^-41` and
above `2^-42` at `2^64` queries of the adversary. -/
theorem v1CertError_run :
    v1CertCalls 16132 = 224822096 ∧ 2 ^ 27 < v1CertCalls 16132 ∧ v1CertCalls 16132 < 2 ^ 28 ∧
      v1CertError 16132 (2 ^ 64 + v1CertCalls 16132) < 1 / 2 ^ 41 ∧
      1 / 2 ^ 42 < v1CertError 16132 (2 ^ 64 + v1CertCalls 16132) := by
  refine ⟨by norm_num [v1CertCalls], by norm_num [v1CertCalls], by norm_num [v1CertCalls], ?_,
    ?_⟩
  · rw [v1CertError, v1CertCalls, Params.v1Modulus_eq]
    norm_num
  · rw [v1CertError, v1CertCalls, Params.v1Modulus_eq]
    norm_num

end ProtogaLattice.Tests.TwoSlotCertificateV1

#audit_axioms ProtogaLattice.Tests.TwoSlotCertificateV1.v1StepSystem_sat_iff
#audit_axioms ProtogaLattice.Tests.TwoSlotCertificateV1.v1StepSystem_degree_le
#audit_axioms ProtogaLattice.Tests.TwoSlotCertificateV1.v1Compilers_compiles
#audit_axioms ProtogaLattice.Tests.TwoSlotCertificateV1.v1Steps_verifyCalls
#audit_axioms ProtogaLattice.Tests.TwoSlotCertificateV1.v1Compilers_sound
#audit_axioms ProtogaLattice.Tests.TwoSlotCertificateV1.card_v1Roots_le
#audit_axioms ProtogaLattice.Tests.TwoSlotCertificateV1.v1Compilers_decideCalls
#audit_axioms ProtogaLattice.Tests.TwoSlotCertificateV1.v1Compilers_certCalls
#audit_axioms ProtogaLattice.Tests.TwoSlotCertificateV1.v1TreeEscapeShare_le
#audit_axioms ProtogaLattice.Tests.TwoSlotCertificateV1.v1Compilers_certError_le
#audit_axioms ProtogaLattice.Tests.TwoSlotCertificateV1.v1RunCertificates
#audit_axioms ProtogaLattice.Tests.TwoSlotCertificateV1.v1CertError_run
