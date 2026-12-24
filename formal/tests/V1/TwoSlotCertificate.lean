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
`AccumulationCompiledV1` on each, and the long-run theorem of variant L at v1 with no hypothesis
on the step.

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
* `v1CertError`, `v1TreeEscapeShare_le`, `v1Compilers_certError_le`: the long-run error at `N`
  queries in closed form, `2 bound (N + 5634) 2^-120` for the steps and
  `4 ((N² + 8N)/(q^4 − 1) + N (N − 1)/q^4)` for the escapes of the four trees.
* `v1Roots`, `v1_certified_knowledgeSound`: `certified_knowledgeSound` at v1 with nine children.
  Its hypotheses are the block's row budget and the adversary's query bound.
* `v1RunCertificates`, `v1_certified_advantage`: 16,132 certificates of 65 steps hold `2^20`
  steps, and with chains of at most 16,132 certificates and at most `2^64` queries the failure
  share is below `2^-41`.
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

/-- **The long-run error of variant L at v1 in closed form**, at `N` queries in all and chains of
at most `bound` certificates: `(N + 5634) · 2^-120` for each certificate of each kind, and for
each of the four trees the capacity collisions `(N² + 8N)/(q^4 − 1)` and the digest collisions
`N (N − 1)/q^4`. -/
def v1CertError (bound N : ℕ) : ℚ :=
  2 * bound * (((N + 5634 : ℕ) : ℚ) * (1 / 2 ^ 120)) +
    4 * (((N ^ 2 + 8 * N : ℕ) : ℚ) / (Q ^ 4 - 1 : ℕ) + ((N * (N - 1) : ℕ) : ℚ) / (Q ^ 4 : ℕ))

theorem v1CertError_mono (bound : ℕ) {N N' : ℕ} (h : N ≤ N') :
    v1CertError bound N ≤ v1CertError bound N' := by
  unfold v1CertError
  gcongr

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

omit [Algebra (ZMod Q) K] [Field K] in
/-- Past `2^128` queries the closed form is at least `1`. -/
theorem v1CertError_ge_one (bound : ℕ) {N : ℕ} (hN : 2 ^ 128 ≤ N) : 1 ≤ v1CertError bound N := by
  have hq : (0 : ℚ) < (Q ^ 4 - 1 : ℕ) := by rw [Params.v1Modulus_eq]; norm_num
  have hq4 : ((Q ^ 4 - 1 : ℕ) : ℚ) ≤ ((2 ^ 128) ^ 2 : ℕ) := by
    rw [Params.v1Modulus_eq]
    norm_num
  have hsq : (((2 ^ 128) ^ 2 : ℕ) : ℚ) ≤ ((N ^ 2 + 8 * N : ℕ) : ℚ) := by
    exact_mod_cast (Nat.pow_le_pow_left hN 2).trans (Nat.le_add_right _ _)
  have hone : (1 : ℚ) ≤ ((N ^ 2 + 8 * N : ℕ) : ℚ) / (Q ^ 4 - 1 : ℕ) :=
    (one_le_div hq).mpr (hq4.trans hsq)
  have hdig : (0 : ℚ) ≤ ((N * (N - 1) : ℕ) : ℚ) / (Q ^ 4 : ℕ) := by positivity
  have hstep : (0 : ℚ) ≤ 2 * bound * (((N + 5634 : ℕ) : ℚ) * (1 / 2 ^ 120)) := by positivity
  unfold v1CertError
  linarith

/-- **The long-run error at v1 is at most its closed form**, up to `2^128` queries in all. -/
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

open Classical in
/-- **Long-run knowledge soundness of the two-slot IVC at v1 under variant L**, with nine
children, `2^19` columns, the code of length `2^23`, a challenge field `K` with coordinates
`coords` of length 4 over `q = 2^64 − 59`, the trees' capacities `T` and DR-008's sponge of rate
12 and capacity 4, for an application block whose rows from `286860` end within `2^25`.

What it claims. Take any adversary of at most `n` forward and backward queries to the
permutation that outputs a claim `z_0 → z_n` with a certificate log, and any chain bound
`bound`. The final verifier of variant L checks every certificate of both chains and
recomputes the commitment to the last accumulator of each from its whole word, so its work is
linear in the run: at most `v1CertCalls bound` calls. On all but a
`v1CertError bound (n + v1CertCalls bound)` share of the permutations, if it accepts then the straight-line extraction from the adversary's and the verifier's queries is
valid: it is the witnesses of a valid run of the computation from `z_0` to `z_n`, or two
different inputs with one state hash.

What it does not claim. It is not succinct verification: the verifier reads the whole log. It
uses nothing about the lattice fold: no fold's extractor, no opening of a lattice accumulator and
no Module-SIS solution. It does not rule out a collision of the fixed state hash: a collision is
a valid outcome of the extraction. No hypothesis on the step remains: its soundness is
`v1Compilers_sound`, and the step circuits' soundness is `v1TwoSlotStepsSound`. -/
theorem v1_certified_knowledgeSound [Fintype K] [DecidableEq K]
    (hrows : 286860 + B.rows.length ≤ 2 ^ 25)
    (R : Relations (v1Steps h8 9 nine_children seed circuits B lays words).types)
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
      ((v1CertError bound (n + v1CertCalls bound) : ℚ) : ℝ) *
        (Fintype.card (Block (ZMod Q) 12 4)).factorial := by
  by_cases hN : n + v1CertCalls bound ≤ 2 ^ 128
  · have h := certified_knowledgeSound
      (v1TwoSlotStepsSound.1 h8 seed circuits B lays words hrows)
      (v1Compilers_compiles K h8 9 nine_children seed circuits B lays words coords T) R
      (by norm_num) (v1Compilers_sound K h8 9 nine_children seed circuits B lays words coords T)
      (roots := v1Roots T)
      (fun kind => by cases kind <;> simp [v1Roots, v1Compilers, v1Compiled])
      (fun kind => by cases kind <;> simp [v1Roots, v1Compilers, v1Compiled])
      (fun kind => by cases kind <;> simp [v1Roots, v1Compilers, v1Compiled])
      (fun kind => by cases kind <;> simp [v1Roots, v1Compilers, v1Compiled])
      (fun _ => by change 4 ≤ 12; norm_num) (fun _ => by change 0 < 4; norm_num)
      (fun _ => by change 4 ≤ 12; norm_num) (by norm_num)
      (fun _ => by change 0 < 4; norm_num) (fun _ => by change 0 < 164; norm_num) hA bound
    rw [v1Compilers_certCalls] at h
    exact h.trans (mul_le_mul_of_nonneg_right
      (v1Compilers_certError_le K h8 9 nine_children seed circuits B lays words coords T bound hN)
      (Nat.cast_nonneg _))
  · refine le_trans ?_ (mul_le_mul_of_nonneg_right
      ((Rat.cast_le (K := ℝ)).mpr (v1CertError_ge_one bound (not_le.mp hN).le))
      (Nat.cast_nonneg _))
    rw [Rat.cast_one, one_mul]
    exact_mod_cast (card_le_univ _).trans_eq Fintype.card_perm

/-- 16,132 certificates of 65 steps hold `2^20` steps, and 16,131 do not. -/
theorem v1RunCertificates : 2 ^ 20 ≤ 16132 * 65 ∧ 16131 * 65 < 2 ^ 20 := by
  constructor <;> norm_num

/-- At 16,132 certificates a kind the final verifier calls the permutation 224,822,096 times,
between `2^27` and `2^28`, and the long-run error at `2^64` queries of the adversary is below
`2^-41` and above `2^-42`. -/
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

open Classical in
/-- **The long-run advantage at v1 for chains of at most 16,132 certificates.** The honest log
fits such chains exactly for runs of at most 1,064,964 steps (`v1_certCounts_le_iff`). An
adversary of at most `2^64` queries makes the final verifier of variant L accept a claim whose
extraction is not valid on less than a `2^-41` share of the permutations. The verifier's own
224,822,096 calls, the two deciders' 43,046,720 among them, are counted in the error. -/
theorem v1_certified_advantage [Fintype K] [DecidableEq K]
    (hrows : 286860 + B.rows.length ≤ 2 ^ 25)
    (R : Relations (v1Steps h8 9 nine_children seed circuits B lays words).types)
    {A : OracleComp (PermQuery (Block (ZMod Q) 12 4)) (Block (ZMod Q) 12 4)
      (Claim (v1Steps h8 9 nine_children seed circuits B lays words).types
        (Slots (v1Steps h8 9 nine_children seed circuits B lays words).shape.AccWitness ×
          (v1Steps h8 9 nine_children seed circuits B lays words).CertLog
            (v1Compilers K h8 9 nine_children seed circuits B lays words coords T)))}
    {n : ℕ} (hA : A.QueryBound n) (hn : n ≤ 2 ^ 64) :
    (#{σ : Perm (Block (ZMod Q) 12 4) |
        (v1Steps h8 9 nine_children seed circuits B lays words).CertAccepts
          (v1Compilers K h8 9 nine_children seed circuits B lays words coords T) σ 16132
          (A.run (answer σ)) ∧
        ¬ ((v1Steps h8 9 nine_children seed circuits B lays words).certExtraction
          (v1StepLayout h8 9 nine_children seed circuits B lays words) v1StepCode
          (v1StepCorrector K) σ ((logGame A (claimCheckM 16132)).trace (answer σ))
          (A.run (answer σ))).Valid
            (v1Steps h8 9 nine_children seed circuits B lays words).scheme R
            (A.run (answer σ))} : ℝ) /
        (Fintype.card (Block (ZMod Q) 12 4)).factorial < 1 / 2 ^ 41 := by
  have hfact : (0 : ℝ) < (Fintype.card (Block (ZMod Q) 12 4)).factorial := by
    exact_mod_cast Nat.factorial_pos _
  have h := v1_certified_knowledgeSound K h8 seed circuits B lays words coords T hrows R hA 16132
  have hmono := v1CertError_mono 16132 (Nat.add_le_add_right hn (v1CertCalls 16132))
  have hlt := (Rat.cast_lt (K := ℝ)).mpr (hmono.trans_lt v1CertError_run.2.2.2.1)
  rw [div_lt_iff₀ hfact]
  refine h.trans_lt (mul_lt_mul_of_pos_right ?_ hfact)
  simpa using hlt

end ProtogaLattice.Tests.TwoSlotCertificateV1

#audit_axioms ProtogaLattice.Tests.TwoSlotCertificateV1.v1StepSystem_sat_iff
#audit_axioms ProtogaLattice.Tests.TwoSlotCertificateV1.v1StepSystem_degree_le
#audit_axioms ProtogaLattice.Tests.TwoSlotCertificateV1.v1Compilers_compiles
#audit_axioms ProtogaLattice.Tests.TwoSlotCertificateV1.v1Steps_verifyCalls
#audit_axioms ProtogaLattice.Tests.TwoSlotCertificateV1.v1Compilers_sound
#audit_axioms ProtogaLattice.Tests.TwoSlotCertificateV1.card_v1Roots_le
#audit_axioms ProtogaLattice.Tests.TwoSlotCertificateV1.v1Compilers_decideCalls
#audit_axioms ProtogaLattice.Tests.TwoSlotCertificateV1.v1Compilers_certCalls
#audit_axioms ProtogaLattice.Tests.TwoSlotCertificateV1.v1CertError_mono
#audit_axioms ProtogaLattice.Tests.TwoSlotCertificateV1.v1TreeEscapeShare_le
#audit_axioms ProtogaLattice.Tests.TwoSlotCertificateV1.v1CertError_ge_one
#audit_axioms ProtogaLattice.Tests.TwoSlotCertificateV1.v1Compilers_certError_le
#audit_axioms ProtogaLattice.Tests.TwoSlotCertificateV1.v1_certified_knowledgeSound
#audit_axioms ProtogaLattice.Tests.TwoSlotCertificateV1.v1RunCertificates
#audit_axioms ProtogaLattice.Tests.TwoSlotCertificateV1.v1CertError_run
#audit_axioms ProtogaLattice.Tests.TwoSlotCertificateV1.v1_certified_advantage
