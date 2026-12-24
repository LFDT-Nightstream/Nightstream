import ProtogaLattice.Proofs.IVC.Scheme.TwoSlotCertificateRange
import ProtogaLattice.Proofs.FPrime.TwoSlot.Ranged
import tests.V1.TwoSlotCertificate
import tests.Meta.AxiomAudit

/-!
# The long-run theorem of variant L at v1 with collisions of a fixed hash and the trace's extractor

Decision record: `paper/decisions/DR-041-refresh-certificate.md`, "Security argument", the
statement for variant L, and "Parameters at v1". `v1_certified_knowledgeSound`
(`tests.V1.TwoSlotCertificate`) counts as a collision any two different inputs with one state
hash, and its extractor takes the permutation. Here the instances are of
`LaneTwoSlotIVC.certified_knowledgeSound_trace`.

* `v1_modulus_le`, `v1Steps_cap_lt`, `v1StepLayout_ranged`: `q ≤ 2^64`, the cap of `v1Steps` is
  below `q`, and each kind's layout reads depths below `q`.
* `v1_certified_knowledgeSound_trace`: the long-run theorem at v1 with nine children for the
  extractor of the trace alone, where a collision is a `LaneTwoSlotIVC.SpongeCollision`. Its
  hypotheses are the block's row budget and the adversary's query bound.
* `v1_certified_advantage_trace`: with 16,132 certificates a kind and at most `2^64` queries,
  the failure share is below `2^-41`.
-/

namespace ProtogaLattice.Tests.TwoSlotCertificateRangeV1

open Finset Equiv ProtogaLattice.Math ProtogaLattice.Protocols ProtogaLattice.Protocols.IVC
  ProtogaLattice.Protocols.TwoSlot ProtogaLattice.Protocols.HashAccumulation
  ProtogaLattice.Protocols.HashAccumulation.CompiledStep ProtogaLattice.RoK
  ProtogaLattice.RoK.PermQuery ProtogaLattice.Exec ProtogaLattice.Exec.IVC
  ProtogaLattice.Exec.IVC.LaneTwoSlotIVC ProtogaLattice.Exec.Circuit
  ProtogaLattice.Exec.Circuit.TwoSlotStep ProtogaLattice.Tests.TwoSlotIVC
  ProtogaLattice.Tests.TwoSlotClosed ProtogaLattice.Tests.AccumulationCompiledV1
  ProtogaLattice.Tests.AccumulationSound ProtogaLattice.Tests.AccumulationCompiledSound
  ProtogaLattice.Tests.AccumulationJoin ProtogaLattice.Tests.TwoSlotCertificateV1

attribute [local instance] fact_nonSquare_v1

local notation "Q" => Params.v1Modulus

/-- v1's modulus fits one 8-byte word. -/
theorem v1_modulus_le : Q ≤ 2 ^ 64 := by decide

variable (K : Type) [Field K] [Algebra (ZMod Q) K] (h8 : 4 + 4 < 2 ^ 19) (children : ℕ)
  (hK : children + 1 < 2 ^ 32) (seed : List UInt8)
  (circuits : Slots (LaneStepCircuit Q 64 6 19 19 4)) (B : Block Q 4)
  (lays : Slots (LaneLayoutC 19 (2 ^ 19) 64)) (words : Slots (List ℕ))
  (coords : K ≃ₗ[ZMod Q] (Fin 4 → ZMod Q)) (T : CircuitKind → V1Tags)

/-- The cap on a slot's depth of `v1Steps` is below `q`. -/
theorem v1Steps_cap_lt : (v1Steps h8 children hK seed circuits B lays words).cap < Q :=
  cap_lt

/-- Each kind's layout of `v1Steps` reads both depths of the input's running instance below
`q`. -/
theorem v1StepLayout_ranged (kind : CircuitKind) :
    (v1Steps h8 children hK seed circuits B lays words).StepRanged kind
      (v1StepLayout h8 children hK seed circuits B lays words kind) :=
  step_ranged (v1TwoSlot h8 children seed circuits B) h8
    (v1Folds h8 children hK seed circuits B) lays words kind

open Classical in
/-- **Long-run knowledge soundness of the two-slot IVC at v1 under variant L, with collisions of
a fixed hash and the extractor of the trace alone**, with nine children, `2^19` columns, the code
of length `2^23`, a challenge field `K` with coordinates `coords` of length 4 over
`q = 2^64 − 59`, the trees' capacities `T` and DR-008's sponge of rate 12 and capacity 4, for an
application block whose rows from `286860` end within `2^25`.

What it claims. Take any adversary of at most `n` forward and backward queries to the
permutation that outputs a claim `z_0 → z_n` with a certificate log, and any chain bound
`bound`. On all but a `v1CertError bound (n + v1CertCalls bound)` share of the permutations, if
the final verifier of variant L accepts then `certExtractionOf` on the trace of the adversary's
and the verifier's queries is valid in range: it is the witnesses of a valid run of the
computation from `z_0` to `z_n`, or a `SpongeCollision`.

Scope. The final verifier checks every certificate of both chains and recomputes the commitment
to the last accumulator of each from its whole word, so its work is linear in the run: at most
`v1CertCalls bound` calls. A collision outcome is a collision of a fixed hash on different inputs: two hash inputs whose iterations and
depths are below `q`, with one state hash, and either the state sponge at `stateTag` gives one
output on the different element lists `stateElems` of the two, or the digest sponge at
`digestTag` gives one 4-element output on the different element lists `digestInput` of the two
accumulators of one slot. The theorem does not rule such a collision out. The extractor reads
only the trace and the claim: it is not given the permutation, makes no query and runs no
prover. The hypotheses are the block's row budget and the adversary's query bound. -/
theorem v1_certified_knowledgeSound_trace [Fintype K] [DecidableEq K]
    (hrows : 286860 + B.rows.length ≤ 2 ^ 25)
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
        ¬ (v1Steps h8 9 nine_children seed circuits B lays words).InRangeValid
          (A.run (answer σ))
          ((v1Steps h8 9 nine_children seed circuits B lays words).certExtractionOf
            (v1StepLayout h8 9 nine_children seed circuits B lays words) v1StepCode
            (v1StepCorrector K) ((logGame A (claimCheckM bound)).trace (answer σ))
            (A.run (answer σ)))} : ℝ) ≤
      ((v1CertError bound (n + v1CertCalls bound) : ℚ) : ℝ) *
        (Fintype.card (Block (ZMod Q) 12 4)).factorial := by
  by_cases hN : n + v1CertCalls bound ≤ 2 ^ 128
  · have h := certified_knowledgeSound_trace
      (v1TwoSlotStepsSound.1 h8 seed circuits B lays words hrows)
      (v1StepLayout_ranged h8 9 nine_children seed circuits B lays words)
      (v1Compilers_compiles K h8 9 nine_children seed circuits B lays words coords T)
      (v1Steps_cap_lt h8 9 nine_children seed circuits B lays words) v1_modulus_le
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

open Classical in
/-- **The long-run advantage at v1 for runs of `2^20` steps of each kind, with collisions of a
fixed hash and the extractor of the trace alone.** With chains of at most 16,132 certificates,
which hold `2^20` steps of each kind (`v1RunCertificates`), an adversary of at most `2^64`
queries makes the final verifier of variant L accept a claim for which `certExtractionOf` on the
trace is not valid in range on less than a `2^-41` share of the permutations. The verifier's own
224,822,096 calls are counted in the error.

Scope. The final verifier checks every certificate of the run, so its work is linear in the run.
A collision outcome is a collision of a fixed hash on different inputs (`SpongeCollision`): the
state sponge or the digest sponge gives one output on two different element lists, between hash
inputs in range. The extractor reads only the trace and the claim. -/
theorem v1_certified_advantage_trace [Fintype K] [DecidableEq K]
    (hrows : 286860 + B.rows.length ≤ 2 ^ 25)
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
        ¬ (v1Steps h8 9 nine_children seed circuits B lays words).InRangeValid
          (A.run (answer σ))
          ((v1Steps h8 9 nine_children seed circuits B lays words).certExtractionOf
            (v1StepLayout h8 9 nine_children seed circuits B lays words) v1StepCode
            (v1StepCorrector K) ((logGame A (claimCheckM 16132)).trace (answer σ))
            (A.run (answer σ)))} : ℝ) /
        (Fintype.card (Block (ZMod Q) 12 4)).factorial < 1 / 2 ^ 41 := by
  have hfact : (0 : ℝ) < (Fintype.card (Block (ZMod Q) 12 4)).factorial := by
    exact_mod_cast Nat.factorial_pos _
  have h := v1_certified_knowledgeSound_trace K h8 seed circuits B lays words coords T hrows hA
    16132
  have hmono := v1CertError_mono 16132 (Nat.add_le_add_right hn (v1CertCalls 16132))
  have hlt := (Rat.cast_lt (K := ℝ)).mpr (hmono.trans_lt v1CertError_run.2.2.2.1)
  rw [div_lt_iff₀ hfact]
  refine h.trans_lt (mul_lt_mul_of_pos_right ?_ hfact)
  simpa using hlt

end ProtogaLattice.Tests.TwoSlotCertificateRangeV1

#audit_axioms ProtogaLattice.Tests.TwoSlotCertificateRangeV1.v1_modulus_le
#audit_axioms ProtogaLattice.Tests.TwoSlotCertificateRangeV1.v1Steps_cap_lt
#audit_axioms ProtogaLattice.Tests.TwoSlotCertificateRangeV1.v1StepLayout_ranged
#audit_axioms ProtogaLattice.Tests.TwoSlotCertificateRangeV1.v1_certified_knowledgeSound_trace
#audit_axioms ProtogaLattice.Tests.TwoSlotCertificateRangeV1.v1_certified_advantage_trace
