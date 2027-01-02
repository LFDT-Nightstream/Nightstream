import ProtogaLattice.Proofs.IVC.Scheme.TwoSlotCertificateRange
import ProtogaLattice.Proofs.FPrime.TwoSlot.Ranged
import tests.V1.TwoSlotCertificateRun
import tests.Meta.AxiomAudit

/-!
# The long-run theorem of variant L at v1, with one step error a chain

Decision record: `paper/decisions/DR-041-refresh-certificate.md`, "Security argument", the
statement for variant L, and "Parameters at v1". Paper: ePrint 2023/1646, Theorem 1. The
instances are of `LaneTwoSlotIVC.certified_knowledgeSound_trace_firstFail`, which pays each
kind's step error once and not once a certificate. The extractor reads the trace alone and a
collision outcome is a `LaneTwoSlotIVC.SpongeCollision`.

* `v1_modulus_le`, `v1Steps_cap_lt`, `v1StepLayout_ranged`: `q ≤ 2^64`, the cap of `v1Steps` is
  below `q`, and each kind's layout reads depths below `q`.
* `v1Compilers_verifyCalls`: the compiled verifier of each kind calls the permutation at most
  5634 times.
* `v1CertFirstError`, `v1CertFirstError_mono`, `v1CertFirstError_ge_one`,
  `v1Compilers_certFirstError_le`: the long-run error at `N` queries in closed form,
  `2 (N + 5634 bound + 5634) 2^-120` for the two step errors and
  `4 ((N² + 8N)/(q^4 − 1) + N (N − 1)/q^4)` for the escapes of the four trees, and that
  `certFirstError` at v1 is at most it.
* `v1CertFirstError_le_certError`: from two certificates a chain and 5634 queries on, it is at
  most `v1CertError`, the error that adds over the certificates.
* `v1CertError_lt_certFirstError`: at a bound of zero or one certificate `v1CertError` is the
  smaller.
* `v1CertFirstError_run`: at 16,132 certificates a kind and `2^64` queries of the adversary it
  is above `2^-55` and below `2^-55 + 2^-90`.
* `v1CertFirstError_long`: the number of certificates enters through the query count alone. At
  `2^64` queries it is above `2^-55` at every bound, below `2^-54` up to `2^49` certificates a
  kind, and above `2^-54` at `2^50`.
* `v1CertFirstError_headline`: at `2^30` certificates a kind the final verifier calls the
  permutation at most 12,098,965,919,552 times, between `2^43` and `2^44`, and the error at
  `2^64` queries of the adversary is below `2^-55 + 2^-74`. At `2^49` the calls are between
  `2^62` and `2^63`.
* `v1_certified_knowledgeSound_firstFail_of`, `v1_certified_advantage_firstFail_of`,
  `v1_certified_history_firstFail_of`: for any number of children whose step circuits are sound,
  the share of the permutations on which the final verifier accepts and the extractor of the
  trace alone fails is at most `v1CertFirstError`, below `2^-54` for chains of at most `2^49`
  certificates and `2^64` queries, and the share with no valid history is below `2^-54 + ε`
  under a bound `ε` on the collisions the extractor returns.
* `V1CertifiedKnowledgeSoundFirstFail`: the bound at any chain bound, with nine and with ten
  children.
* `V1CertifiedRunFirstFail`, `v1_certified_run_firstFail`: at one chain bound, completeness for
  the runs of at most `v1CertRun bound` steps and the two bounds below `2^-54`. It holds at
  every bound up to `2^49`, with nine and with ten children.
* `v1CertifiedRunFirstFail`, `v1CertifiedRunFirstFailTen`: it at `2^30` certificates a kind,
  which covers the runs of at most 70,883,737,599 steps.

None of these bounds the chance of accepting a false claim. The state hash and the digest use a
fixed sponge, which costs the adversary no query to the permutation.
-/

namespace ProtogaLattice.Tests.TwoSlotCertificateFirstFail

open Finset Equiv ProtogaLattice.Math ProtogaLattice.Protocols ProtogaLattice.Protocols.IVC
  ProtogaLattice.Protocols.TwoSlot ProtogaLattice.Protocols.HashAccumulation
  ProtogaLattice.Protocols.HashAccumulation.CompiledStep ProtogaLattice.RoK
  ProtogaLattice.RoK.PermQuery ProtogaLattice.Exec ProtogaLattice.Exec.IVC
  ProtogaLattice.Exec.IVC.LaneTwoSlotIVC ProtogaLattice.Exec.Circuit
  ProtogaLattice.Exec.Circuit.TwoSlotStep ProtogaLattice.Tests.TwoSlotIVC
  ProtogaLattice.Tests.TwoSlotClosed ProtogaLattice.Tests.AccumulationCompiledV1
  ProtogaLattice.Tests.AccumulationSound ProtogaLattice.Tests.AccumulationCompiledSound
  ProtogaLattice.Tests.AccumulationJoin ProtogaLattice.Tests.TwoSlotCertificateV1
  ProtogaLattice.Tests.TwoSlotCertificateRun
  ProtogaLattice.Tests.TwoSlotCertificateComplete ProtogaLattice.Tests.TwoSlotStepCount

attribute [local instance] fact_nonSquare_v1

local notation "Q" => Params.v1Modulus

/-! ## The error in closed form -/

/-- **The long-run error of variant L at v1 with one step error a chain, in closed form**, at
`N` queries in all and chains of at most `bound` certificates: for each of the two kinds the
step's error once, `(N + 5634 bound + 5634) · 2^-120`, the queries of the adversary that checks
`bound` certificates again, and for each of the four trees the capacity collisions
`(N² + 8N)/(q^4 − 1)` and the digest collisions `N (N − 1)/q^4`. -/
def v1CertFirstError (bound N : ℕ) : ℚ :=
  2 * (((N + bound * 5634 + 5634 : ℕ) : ℚ) * (1 / 2 ^ 120)) +
    4 * (((N ^ 2 + 8 * N : ℕ) : ℚ) / (Q ^ 4 - 1 : ℕ) + ((N * (N - 1) : ℕ) : ℚ) / (Q ^ 4 : ℕ))

theorem v1CertFirstError_mono {bound bound' N N' : ℕ} (hb : bound ≤ bound') (h : N ≤ N') :
    v1CertFirstError bound N ≤ v1CertFirstError bound' N' := by
  unfold v1CertFirstError
  gcongr

/-- Past `2^128` queries the closed form is at least `1`. -/
theorem v1CertFirstError_ge_one (bound : ℕ) {N : ℕ} (hN : 2 ^ 128 ≤ N) :
    1 ≤ v1CertFirstError bound N := by
  have hq : (0 : ℚ) < (Q ^ 4 - 1 : ℕ) := by rw [Params.v1Modulus_eq]; norm_num
  have hq4 : ((Q ^ 4 - 1 : ℕ) : ℚ) ≤ ((2 ^ 128) ^ 2 : ℕ) := by
    rw [Params.v1Modulus_eq]
    norm_num
  have hsq : (((2 ^ 128) ^ 2 : ℕ) : ℚ) ≤ ((N ^ 2 + 8 * N : ℕ) : ℚ) := by
    exact_mod_cast (Nat.pow_le_pow_left hN 2).trans (Nat.le_add_right _ _)
  have hone : (1 : ℚ) ≤ ((N ^ 2 + 8 * N : ℕ) : ℚ) / (Q ^ 4 - 1 : ℕ) :=
    (one_le_div hq).mpr (hq4.trans hsq)
  have hdig : (0 : ℚ) ≤ ((N * (N - 1) : ℕ) : ℚ) / (Q ^ 4 : ℕ) := by positivity
  have hstep : (0 : ℚ) ≤ 2 * (((N + bound * 5634 + 5634 : ℕ) : ℚ) * (1 / 2 ^ 120)) := by
    positivity
  unfold v1CertFirstError
  linarith

/-- **One step error a chain is at most the sum over the certificates** from two certificates a
chain and 5634 queries on. -/
theorem v1CertFirstError_le_certError {bound N : ℕ} (hb : 2 ≤ bound) (hN : 5634 ≤ N) :
    v1CertFirstError bound N ≤ v1CertError bound N := by
  have hnat : N + bound * 5634 + 5634 ≤ bound * (N + 5634) := by nlinarith
  have hcast : ((N + bound * 5634 + 5634 : ℕ) : ℚ) ≤ (bound : ℚ) * ((N + 5634 : ℕ) : ℚ) := by
    exact_mod_cast hnat
  unfold v1CertFirstError v1CertError
  nlinarith

/-- **At a bound of zero or one certificate the sum over the certificates is the smaller.** -/
theorem v1CertError_lt_certFirstError {bound : ℕ} (hb : bound ≤ 1) (N : ℕ) :
    v1CertError bound N < v1CertFirstError bound N := by
  have hN : (0 : ℚ) ≤ (N : ℚ) := Nat.cast_nonneg N
  unfold v1CertFirstError v1CertError
  interval_cases bound <;> push_cast <;> linarith

/-- **At 16,132 certificates a kind and `2^64` queries of the adversary the long-run error with
one step error a chain is above `2^-55` and below `2^-55 + 2^-90`**, so below `2^-54`, where the
error that adds over the certificates is between `2^-42` and `2^-41` (`v1CertError_run`). -/
theorem v1CertFirstError_run :
    1 / 2 ^ 55 < v1CertFirstError 16132 (2 ^ 64 + v1CertCalls 16132) ∧
      v1CertFirstError 16132 (2 ^ 64 + v1CertCalls 16132) < 1 / 2 ^ 55 + 1 / 2 ^ 90 ∧
      v1CertFirstError 16132 (2 ^ 64 + v1CertCalls 16132) < 1 / 2 ^ 54 := by
  refine ⟨?_, ?_, ?_⟩ <;>
  · rw [v1CertFirstError, v1CertCalls, Params.v1Modulus_eq]
    norm_num

/-- **The number of certificates enters the error through the query count alone.** At `2^64`
queries of the adversary the long-run error with one step error a chain is above `2^-55` at
every chain bound, below `2^-54` at `2^49` certificates a kind, and above `2^-54` at `2^50`,
where the final verifier and the adversary that checks the certificates again ask more than
`2^64` queries. -/
theorem v1CertFirstError_long :
    (∀ bound, 1 / 2 ^ 55 < v1CertFirstError bound (2 ^ 64 + v1CertCalls bound)) ∧
      v1CertFirstError (2 ^ 49) (2 ^ 64 + v1CertCalls (2 ^ 49)) < 1 / 2 ^ 54 ∧
      1 / 2 ^ 54 < v1CertFirstError (2 ^ 50) (2 ^ 64 + v1CertCalls (2 ^ 50)) := by
  refine ⟨fun bound => ?_, ?_, ?_⟩
  · have hesc : (0 : ℚ) ≤ 4 * ((((2 ^ 64 + v1CertCalls bound) ^ 2 +
        8 * (2 ^ 64 + v1CertCalls bound) : ℕ) : ℚ) / (Q ^ 4 - 1 : ℕ) +
        (((2 ^ 64 + v1CertCalls bound) * (2 ^ 64 + v1CertCalls bound - 1) : ℕ) : ℚ) /
          (Q ^ 4 : ℕ)) := by positivity
    have hnat : 2 ^ 64 < 2 ^ 64 + v1CertCalls bound + bound * 5634 + 5634 := by omega
    have hcast : ((2 ^ 64 : ℕ) : ℚ) <
        ((2 ^ 64 + v1CertCalls bound + bound * 5634 + 5634 : ℕ) : ℚ) := by exact_mod_cast hnat
    have hstep : (1 : ℚ) / 2 ^ 55 <
        2 * (((2 ^ 64 + v1CertCalls bound + bound * 5634 + 5634 : ℕ) : ℚ) * (1 / 2 ^ 120)) := by
      have h := mul_lt_mul_of_pos_right hcast (show (0 : ℚ) < 2 * (1 / 2 ^ 120) by norm_num)
      calc (1 : ℚ) / 2 ^ 55 = ((2 ^ 64 : ℕ) : ℚ) * (2 * (1 / 2 ^ 120)) := by norm_num
        _ < _ := h
        _ = _ := by ring
    unfold v1CertFirstError
    linarith
  · rw [v1CertFirstError, v1CertCalls, Params.v1Modulus_eq]
    norm_num
  · rw [v1CertFirstError, v1CertCalls, Params.v1Modulus_eq]
    norm_num

/-- **The long run at `2^30` certificates a kind, and the calls at `2^49`.** At `2^30` the final
verifier calls the permutation at most 12,098,965,919,552 times, between `2^43` and `2^44`, and
the long-run error at `2^64` queries of the adversary is below `2^-55 + 2^-74`. At `2^49`, the
largest power of two with the error below `2^-54`, the calls are 6,343,320,075,194,390,336,
between `2^62` and `2^63`. The calls are `5634` a certificate of each kind, so linear in the
bound. -/
theorem v1CertFirstError_headline :
    v1CertCalls (2 ^ 30) = 12098965919552 ∧ 2 ^ 43 < v1CertCalls (2 ^ 30) ∧
      v1CertCalls (2 ^ 30) < 2 ^ 44 ∧
      v1CertFirstError (2 ^ 30) (2 ^ 64 + v1CertCalls (2 ^ 30)) < 1 / 2 ^ 55 + 1 / 2 ^ 74 ∧
      v1CertCalls (2 ^ 49) = 6343320075194390336 ∧ 2 ^ 62 < v1CertCalls (2 ^ 49) ∧
      v1CertCalls (2 ^ 49) < 2 ^ 63 := by
  refine ⟨by norm_num [v1CertCalls], by norm_num [v1CertCalls], by norm_num [v1CertCalls], ?_,
    by norm_num [v1CertCalls], by norm_num [v1CertCalls], by norm_num [v1CertCalls]⟩
  rw [v1CertFirstError, v1CertCalls, Params.v1Modulus_eq]
  norm_num

theorem v1CertCalls_mono {bound bound' : ℕ} (h : bound ≤ bound') :
    v1CertCalls bound ≤ v1CertCalls bound' := by
  unfold v1CertCalls
  omega

/-- For chains of at most `2^49` certificates and at most `2^64` queries of the adversary the
closed form is below `2^-54`. -/
theorem v1CertFirstError_lt {bound n : ℕ} (hb : bound ≤ 2 ^ 49) (hn : n ≤ 2 ^ 64) :
    v1CertFirstError bound (n + v1CertCalls bound) < 1 / 2 ^ 54 :=
  (v1CertFirstError_mono hb (Nat.add_le_add hn (v1CertCalls_mono hb))).trans_lt
    v1CertFirstError_long.2.1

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

/-- The compiled verifier of each kind at v1 calls the permutation at most 5634 times. -/
theorem v1Compilers_verifyCalls (kind : CircuitKind) :
    (v1Compilers K h8 children hK seed circuits B lays words coords T kind).verifyCalls 12 =
      5634 :=
  (v1Compiled_verifyCalls K
    ((v1Steps h8 children hK seed circuits B lays words).cs kind).toSystem coords (T kind)).trans
    (v1Steps_verifyCalls h8 children hK seed circuits B lays words)

/-- **The long-run error with one step error a chain at v1 is at most its closed form**, up to
`2^128` queries in all. -/
theorem v1Compilers_certFirstError_le [Fintype K] (bound : ℕ) {N : ℕ} (hN : N ≤ 2 ^ 128) :
    certFirstError (v1Compilers K h8 children hK seed circuits B lays words coords T) 12
        (v1Roots T) (fun _ N => ((N + 5634 : ℕ) : ℝ) * (1 / 2 ^ 120)) bound N ≤
      ((v1CertFirstError bound N : ℚ) : ℝ) := by
  have hesc := (Rat.cast_le (K := ℝ)).mpr (v1TreeEscapeShare_le (card_v1Roots_le T) hN)
  have hfresh : ∀ kind, (v1Compilers K h8 children hK seed circuits B lays words coords T
      kind).fresh.digest = 4 := fun _ => rfl
  have hacc : ∀ kind, (v1Compilers K h8 children hK seed circuits B lays words coords T
      kind).acc.digest = 4 := fun _ => rfl
  rw [certFirstError, chainFirstError, chainFirstError, hfresh, hfresh, hacc, hacc,
    v1Compilers_verifyCalls, v1Compilers_verifyCalls, v1CertFirstError]
  push_cast at hesc ⊢
  linarith

/-! ## The share on which the extractor fails -/

open Classical in
/-- **The share of permutations on which the extractor of variant L fails at v1, with one step
error a chain, for any number of children whose step circuits are sound.** It bounds the share
of the permutations on which the final verifier accepts and the extractor `certExtractionOf`
fails. It is not a bound on the chance of accepting a false claim: the state hash and the digest
use a fixed sponge, which costs the adversary no query, and a `SpongeCollision` of it counts as
a valid extraction, so a bound on forgeries needs also an efficient extractor and collision
resistance of that sponge, and neither is proved.

What it claims. With `2^19` columns, the code of length `2^23`, a challenge field `K` with
coordinates `coords` of length 4 over `q = 2^64 − 59`, the trees' capacities `T` and DR-008's
sponge of rate 12 and capacity 4: take any adversary of at most `n` forward and backward queries
to the permutation that outputs a claim `z_0 → z_n` with a certificate log, and any chain bound
`bound`. On all but a `v1CertFirstError bound (n + v1CertCalls bound)` share of the
permutations, if the final verifier of variant L accepts then `certExtractionOf` on the trace of
the adversary's and the verifier's queries is valid in range: it is the witnesses of a valid run
of the computation from `z_0` to `z_n`, or a `SpongeCollision`. The step's error is paid once
for each kind and not once a certificate.

Scope. The final verifier checks every certificate of both chains and recomputes the commitment
to the last accumulator of each from its whole word, so its work is linear in the run: at most
`v1CertCalls bound` calls. A collision outcome is a collision of a fixed hash on different
inputs: two hash inputs whose iterations and depths are below `q`, with one state hash, and
either the state sponge at `stateTag` gives one output on the different element lists
`stateElems` of the two, or the digest sponge at `digestTag` gives one 4-element output on the
different element lists `digestInput` of the two accumulators of one slot. The theorem does not
rule such a collision out. The extractor reads only the trace and the claim: it is not given the
permutation, makes no query and reruns no prover. The hypotheses are the soundness of both step
circuits for their layouts and the adversary's query bound. -/
theorem v1_certified_knowledgeSound_firstFail_of [Fintype K] [DecidableEq K]
    (hsound : ∀ kind, (v1Steps h8 children hK seed circuits B lays words).StepSound kind
      ((v1StepLayout h8 children hK seed circuits B lays words) kind))
    {A : OracleComp (PermQuery (Block (ZMod Q) 12 4)) (Block (ZMod Q) 12 4)
      (Claim (v1Steps h8 children hK seed circuits B lays words).types
        (Slots (v1Steps h8 children hK seed circuits B lays words).shape.AccWitness ×
          (v1Steps h8 children hK seed circuits B lays words).CertLog
            (v1Compilers K h8 children hK seed circuits B lays words coords T)))}
    {n : ℕ} (hA : A.QueryBound n) (bound : ℕ) :
    (#{σ : Perm (Block (ZMod Q) 12 4) |
        (v1Steps h8 children hK seed circuits B lays words).CertAccepts
          (v1Compilers K h8 children hK seed circuits B lays words coords T) σ bound
          (A.run (answer σ)) ∧
        ¬ (v1Steps h8 children hK seed circuits B lays words).InRangeValid
          (A.run (answer σ))
          ((v1Steps h8 children hK seed circuits B lays words).certExtractionOf
            (v1StepLayout h8 children hK seed circuits B lays words) v1StepCode
            (v1StepCorrector K) ((logGame A (claimCheckM bound)).trace (answer σ))
            (A.run (answer σ)))} : ℝ) ≤
      ((v1CertFirstError bound (n + v1CertCalls bound) : ℚ) : ℝ) *
        (Fintype.card (Block (ZMod Q) 12 4)).factorial := by
  by_cases hN : n + v1CertCalls bound ≤ 2 ^ 128
  · have h := certified_knowledgeSound_trace_firstFail hsound
      (v1StepLayout_ranged h8 children hK seed circuits B lays words)
      (v1Compilers_compiles K h8 children hK seed circuits B lays words coords T)
      (v1Steps_cap_lt h8 children hK seed circuits B lays words) v1_modulus_le
      (by norm_num)
      (v1Compilers_sound K h8 children hK seed circuits B lays words coords T)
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
      (v1Compilers_certFirstError_le K h8 children hK seed circuits B lays words coords T bound
        hN) (Nat.cast_nonneg _))
  · refine le_trans ?_ (mul_le_mul_of_nonneg_right
      ((Rat.cast_le (K := ℝ)).mpr (v1CertFirstError_ge_one bound (not_le.mp hN).le))
      (Nat.cast_nonneg _))
    rw [Rat.cast_one, one_mul]
    exact_mod_cast (card_le_univ _).trans_eq Fintype.card_perm

open Classical in
/-- **The share of permutations on which the extractor of variant L fails at v1 is below `2^-54`
for chains of at most `2^49` certificates and `2^64` queries, for any number of children whose
step circuits are sound.** It is `v1_certified_knowledgeSound_firstFail_of`, with its scope, at
any chain bound up to `2^49` and at most `2^64` queries of the adversary. The error does not add
over the certificates, and their number enters through the queries of the final verifier and of
the adversary that checks them again (`v1CertFirstError_long`). It is not a bound on the chance
of accepting a false claim. -/
theorem v1_certified_advantage_firstFail_of [Fintype K] [DecidableEq K]
    (hsound : ∀ kind, (v1Steps h8 children hK seed circuits B lays words).StepSound kind
      ((v1StepLayout h8 children hK seed circuits B lays words) kind))
    {A : OracleComp (PermQuery (Block (ZMod Q) 12 4)) (Block (ZMod Q) 12 4)
      (Claim (v1Steps h8 children hK seed circuits B lays words).types
        (Slots (v1Steps h8 children hK seed circuits B lays words).shape.AccWitness ×
          (v1Steps h8 children hK seed circuits B lays words).CertLog
            (v1Compilers K h8 children hK seed circuits B lays words coords T)))}
    {n : ℕ} (hA : A.QueryBound n) (hn : n ≤ 2 ^ 64) {bound : ℕ} (hb : bound ≤ 2 ^ 49) :
    (#{σ : Perm (Block (ZMod Q) 12 4) |
        (v1Steps h8 children hK seed circuits B lays words).CertAccepts
          (v1Compilers K h8 children hK seed circuits B lays words coords T) σ bound
          (A.run (answer σ)) ∧
        ¬ (v1Steps h8 children hK seed circuits B lays words).InRangeValid
          (A.run (answer σ))
          ((v1Steps h8 children hK seed circuits B lays words).certExtractionOf
            (v1StepLayout h8 children hK seed circuits B lays words) v1StepCode
            (v1StepCorrector K) ((logGame A (claimCheckM bound)).trace (answer σ))
            (A.run (answer σ)))} : ℝ) /
        (Fintype.card (Block (ZMod Q) 12 4)).factorial < 1 / 2 ^ 54 := by
  have hfact : (0 : ℝ) < (Fintype.card (Block (ZMod Q) 12 4)).factorial := by
    exact_mod_cast Nat.factorial_pos _
  have h := v1_certified_knowledgeSound_firstFail_of K h8 children hK seed circuits B lays words
    coords T hsound hA bound
  have hlt := (Rat.cast_lt (K := ℝ)).mpr (v1CertFirstError_lt hb hn)
  rw [div_lt_iff₀ hfact]
  refine h.trans_lt (mul_lt_mul_of_pos_right ?_ hfact)
  simpa using hlt

open Classical in
/-- **Under a bound on the collisions that the extractor returns, an accepted claim at v1 has a
valid history but on a `2^-54 + ε` share of the permutations**, for chains of at most `2^49`
certificates, `2^64` queries and any number of children whose step circuits are sound. Take the
setting of `v1_certified_advantage_firstFail_of` and an adversary for which the final verifier
accepts and `certExtractionOf` returns a `SpongeCollision` on at most an `ε` share of the
permutations. Then the final verifier accepts a claim for which `certExtractionOf` does not
return the witnesses of a valid run from `z_0` to `z_n` on less than a `2^-54 + ε` share. The
hypothesis is on this adversary followed by this extractor, and no theorem derives it from a
bound on machines that find a `SpongeCollision`. -/
theorem v1_certified_history_firstFail_of [Fintype K] [DecidableEq K]
    (hsound : ∀ kind, (v1Steps h8 children hK seed circuits B lays words).StepSound kind
      ((v1StepLayout h8 children hK seed circuits B lays words) kind))
    {A : OracleComp (PermQuery (Block (ZMod Q) 12 4)) (Block (ZMod Q) 12 4)
      (Claim (v1Steps h8 children hK seed circuits B lays words).types
        (Slots (v1Steps h8 children hK seed circuits B lays words).shape.AccWitness ×
          (v1Steps h8 children hK seed circuits B lays words).CertLog
            (v1Compilers K h8 children hK seed circuits B lays words coords T)))}
    {n : ℕ} (hA : A.QueryBound n) (hn : n ≤ 2 ^ 64) {bound : ℕ} (hb : bound ≤ 2 ^ 49) {ε : ℝ}
    (hcol : (#{σ : Perm (Block (ZMod Q) 12 4) |
        (v1Steps h8 children hK seed circuits B lays words).CertAccepts
          (v1Compilers K h8 children hK seed circuits B lays words coords T) σ bound
          (A.run (answer σ)) ∧
        (v1Steps h8 children hK seed circuits B lays words).IsCollision
          ((v1Steps h8 children hK seed circuits B lays words).certExtractionOf
            (v1StepLayout h8 children hK seed circuits B lays words) v1StepCode
            (v1StepCorrector K) ((logGame A (claimCheckM bound)).trace (answer σ))
            (A.run (answer σ)))} : ℝ) /
        (Fintype.card (Block (ZMod Q) 12 4)).factorial ≤ ε) :
    (#{σ : Perm (Block (ZMod Q) 12 4) |
        (v1Steps h8 children hK seed circuits B lays words).CertAccepts
          (v1Compilers K h8 children hK seed circuits B lays words coords T) σ bound
          (A.run (answer σ)) ∧
        ¬ (v1Steps h8 children hK seed circuits B lays words).IsHistory
          (A.run (answer σ))
          ((v1Steps h8 children hK seed circuits B lays words).certExtractionOf
            (v1StepLayout h8 children hK seed circuits B lays words) v1StepCode
            (v1StepCorrector K) ((logGame A (claimCheckM bound)).trace (answer σ))
            (A.run (answer σ)))} : ℝ) /
        (Fintype.card (Block (ZMod Q) 12 4)).factorial < 1 / 2 ^ 54 + ε := by
  have hfact : (0 : ℝ) < (Fintype.card (Block (ZMod Q) 12 4)).factorial := by
    exact_mod_cast Nat.factorial_pos _
  have h := v1_certified_advantage_firstFail_of K h8 children hK seed circuits B lays words
    coords T hsound hA hn hb
  refine lt_of_le_of_lt ?_ (add_lt_add_of_lt_of_le h hcol)
  rw [← add_div]
  refine div_le_div_of_nonneg_right ?_ hfact.le
  exact_mod_cast card_not_history_le _ _ _

/-! ## The targets -/

open Classical in
/-- **A bound on the share of permutations on which the extractor of variant L fails at v1, at
any chain bound, with one step error a chain. It is not a bound on accepting a false claim.**
The state hash and the digest use a fixed sponge, which costs the adversary no query, and a
`SpongeCollision` of it counts as a valid extraction, so a bound on forgeries needs also an
efficient extractor and collision resistance of that sponge, and neither is proved.

With `children` children, `2^19` columns, the code of length `2^23`, DR-008's sponge of rate 12
and capacity 4, any challenge field `K` with coordinates `coords` of length 4 over
`q = 2^64 − 59`, any capacities `T` and any layouts: take an application block whose rows from
`firstRow` end within `2^25`, an adversary of at most `n` forward and backward queries to the
permutation that outputs a claim with a certificate log, and a chain bound `bound`. The final
verifier of variant L accepts a claim for which `certExtractionOf` on the trace of the adversary
followed by the final check is not valid in range on at most a
`v1CertFirstError bound (n + v1CertCalls bound)` share of the permutations. An extraction valid
in range is the witnesses of a valid run from `z_0` to `z_n`, or a `SpongeCollision`.

Scope. The error has each kind's step error once, at `5634 bound` more queries, and the tree
escapes. No term is multiplied by the number of certificates. The final verifier checks every
certificate of both chains. The share is of the permutations of the certificates' sponge, and
the collision is of the fixed state sponge or digest sponge. The hypotheses are the block's row
budget and the adversary's query bound. -/
def V1CertifiedKnowledgeSoundFirstFail (children : ℕ) (hK : children + 1 < 2 ^ 32)
    (firstRow : ℕ) : Prop :=
  ∀ (K : Type) [Field K] [Algebra (ZMod Q) K] [Fintype K] [DecidableEq K] (seed : List UInt8)
    (circuits : Slots (LaneStepCircuit Q 64 6 19 19 4)) (B : Block Q 4)
    (lays : Slots (LaneLayoutC 19 (2 ^ 19) 64)) (words : Slots (List ℕ))
    (coords : K ≃ₗ[ZMod Q] (Fin 4 → ZMod Q)) (T : CircuitKind → V1Tags),
    firstRow + B.rows.length ≤ 2 ^ 25 →
    let X := v1Steps v1Columns children hK seed circuits B lays words
    let Zs := v1Compilers K v1Columns children hK seed circuits B lays words coords T
    ∀ (A : OracleComp (PermQuery (Block (ZMod Q) 12 4)) (Block (ZMod Q) 12 4)
        (Claim X.types (Slots X.shape.AccWitness × X.CertLog Zs))) (n : ℕ),
      A.QueryBound n → ∀ bound : ℕ,
        (#{σ : Perm (Block (ZMod Q) 12 4) |
            X.CertAccepts Zs σ bound (A.run (answer σ)) ∧
            ¬ X.InRangeValid (A.run (answer σ))
              (X.certExtractionOf
                (v1StepLayout v1Columns children hK seed circuits B lays words) v1StepCode
                (v1StepCorrector K) ((logGame A (claimCheckM bound)).trace (answer σ))
                (A.run (answer σ)))} : ℝ) ≤
          ((v1CertFirstError bound (n + v1CertCalls bound) : ℚ) : ℝ) *
            (Fintype.card (Block (ZMod Q) 12 4)).factorial

theorem v1CertifiedKnowledgeSoundFirstFail :
    V1CertifiedKnowledgeSoundFirstFail 9 nine_children 286860 :=
  fun K _ _ _ _ seed circuits B lays words coords T hrows _ _ hA bound =>
    v1_certified_knowledgeSound_firstFail_of K v1Columns 9 nine_children seed circuits B lays
      words coords T (v1TwoSlotStepsSound.1 v1Columns seed circuits B lays words hrows) hA bound

theorem v1CertifiedKnowledgeSoundFirstFailTen :
    V1CertifiedKnowledgeSoundFirstFail 10 ten_children 305452 :=
  fun K _ _ _ _ seed circuits B lays words coords T hrows _ _ hA bound =>
    v1_certified_knowledgeSound_firstFail_of K v1Columns 10 ten_children seed circuits B lays
      words coords T (v1TwoSlotStepsSound.2 v1Columns seed circuits B lays words hrows) hA bound

open Classical in
/-- **Completeness of the two-slot IVC at v1 under variant L at chains of at most `bound`
certificates a kind, and a bound below `2^-54` on the share of permutations on which its
extractor fails, which is not a bound on accepting a false claim: that needs also an efficient
extractor and collision resistance of the fixed state and digest sponges, which are unproved.**
With `children` children, `2^19` columns, the code of length `2^23`, DR-008's sponge of rate 12
and capacity 4, a challenge field `K` with coordinates `coords` of length 4 over `q = 2^64 − 59`
and the trees' capacities `T`: take a block that fits with its spans from row `firstRow`, the
span layouts from column 124,701 for the light kind and `firstCol` for the refresh kind, the
compiled steps `v1Compilers` on them, and the final verifier at the bound `bound`.

Completeness. For every valid run of at most `v1CertRun bound = 66 bound + ⌊(bound − 1)/64⌋`
steps and every function `O` on the sponge's states there is a log that is the honest prover's
for the run on the base code `v1StepCode`, each kind's chain has `⌈n_kind / 65⌉` certificates,
and the final verifier accepts the honest prover's claim with it. No longer run's honest log is
accepted at that bound (`V1CertifiedCompleteRun`).

The extractor's failures. An adversary of at most `2^64` forward and backward queries to the
permutation that outputs a claim with a certificate log makes the final verifier accept a claim
for which `certExtractionOf` on the trace of its queries and the final check's is not valid in
range on less than a `2^-54` share of the permutations. An extraction valid in range is the
witnesses of a valid run of the computation from `z_0` to `z_n`, or a `SpongeCollision`: two hash
inputs with iterations and depths below `q` and one state hash, on which the fixed state sponge
or the fixed digest sponge gives one output for two different element lists. The adversary is
bounded in its queries to the permutation only. The fixed sponge costs it no query.

Valid histories, conditionally. If for that adversary the final verifier accepts and
`certExtractionOf` returns a `SpongeCollision` on at most an `ε` share of the permutations, then
the final verifier accepts a claim for which `certExtractionOf` does not return the witnesses of
a valid run on less than a `2^-54 + ε` share. No theorem bounds `ε`.

Scope. It holds at the bounds up to `2^49` (`v1_certified_run_firstFail`). The error does not
add over the certificates: each kind's step error is paid once, by one adversary that outputs
the first certificate that fails. The number of certificates enters through the query count
alone, the final verifier's calls and 5634 more a certificate, which is what the cap `2^49` is
for (`v1CertFirstError_long`). The final verifier of variant L checks every certificate of both
chains and runs the decider on the last accumulator of each, at most `v1CertCalls bound` calls
to the permutation, so its work is linear in the bound. It is not succinct verification: the
verifier reads the whole log. The share is of the permutations of the certificates' sponge,
which the adversary queries forward and backward. The extractor is a function of the trace and
the claim. Its definition makes no classical choice, and nothing here bounds its running time.
No hypothesis is on the lattice fold or on Module-SIS. The hypothesis is the block's fit, of
which the two bounds use the rows only. -/
def V1CertifiedRunFirstFail (children : ℕ) (hK : children + 1 < 2 ^ 32)
    (firstRow firstCol bound : ℕ) : Prop :=
  ∀ (seed : List UInt8) (circuits : Slots (LaneStepCircuit Q 64 6 19 19 4)) (B : Block Q 4)
    (spans : List Span) (words : Slots (List ℕ)), V1StepFits firstRow firstCol 19 B spans →
    let lays := stepSpanLays 19 firstCol spans
    let X := v1Steps v1Columns children hK seed circuits B lays words
    let lay := v1StepLayout v1Columns children hK seed circuits B lays words
    ∀ {K : Type} [Field K] [Algebra (ZMod Q) K] [DecidableEq K] [Fintype K]
      (coords : K ≃ₗ[ZMod Q] (Fin 4 → ZMod Q)) (T : CircuitKind → V1Tags),
      let Zs := v1Compilers K v1Columns children hK seed circuits B lays words coords T
      (∀ (O : Block (ZMod Q) 12 4 → Block (ZMod Q) 12 4) (z0 : Fin 4 → Fin Q)
        (ωs : List (Fin X.ww → Fin Q)), X.scheme.ValidRun z0 ωs →
        ωs.length ≤ v1CertRun bound →
        ∃ log : X.CertLog Zs, log.Honest O v1StepCode (X.honestRun lay z0 ωs) ∧
          (∀ kind, (log.chains kind).certs.length =
            certCount 65 (kindCount 64 kind ωs.length)) ∧
          X.CertAccepts Zs O bound ⟨ωs.length, z0, ωs.foldl X.scheme.step z0,
            ((X.prover lay).prove X.config z0 ωs).map fun p =>
              ⟨p.running, p.fresh, p.proof, p.decider, log⟩⟩) ∧
      ∀ (A : OracleComp (PermQuery (Block (ZMod Q) 12 4)) (Block (ZMod Q) 12 4)
          (Claim X.types (Slots X.shape.AccWitness × X.CertLog Zs))) (n : ℕ),
        A.QueryBound n → n ≤ 2 ^ 64 →
        (#{σ : Perm (Block (ZMod Q) 12 4) |
            X.CertAccepts Zs σ bound (A.run (answer σ)) ∧
            ¬ X.InRangeValid (A.run (answer σ))
              (X.certExtractionOf lay v1StepCode (v1StepCorrector K)
                ((logGame A (claimCheckM bound)).trace (answer σ)) (A.run (answer σ)))} : ℝ) /
          (Fintype.card (Block (ZMod Q) 12 4)).factorial < 1 / 2 ^ 54 ∧
        ∀ ε : ℝ,
          (#{σ : Perm (Block (ZMod Q) 12 4) |
              X.CertAccepts Zs σ bound (A.run (answer σ)) ∧
              X.IsCollision
                (X.certExtractionOf lay v1StepCode (v1StepCorrector K)
                  ((logGame A (claimCheckM bound)).trace (answer σ)) (A.run (answer σ)))} : ℝ) /
            (Fintype.card (Block (ZMod Q) 12 4)).factorial ≤ ε →
          (#{σ : Perm (Block (ZMod Q) 12 4) |
              X.CertAccepts Zs σ bound (A.run (answer σ)) ∧
              ¬ X.IsHistory (A.run (answer σ))
                (X.certExtractionOf lay v1StepCode (v1StepCorrector K)
                  ((logGame A (claimCheckM bound)).trace (answer σ)) (A.run (answer σ)))} : ℝ) /
            (Fintype.card (Block (ZMod Q) 12 4)).factorial < 1 / 2 ^ 54 + ε

/-- **`V1CertifiedRunFirstFail` holds at every chain bound up to `2^49`**, with nine and with
ten children: completeness for the runs of at most `v1CertRun bound` steps, and the two bounds
below `2^-54` at `2^64` queries. At `2^50` the closed form of the error is above `2^-54`
(`v1CertFirstError_long`). -/
theorem v1_certified_run_firstFail {bound : ℕ} (hb : bound ≤ 2 ^ 49) :
    V1CertifiedRunFirstFail 9 nine_children 286860 302317 bound ∧
      V1CertifiedRunFirstFail 10 ten_children 305452 322123 bound :=
  ⟨fun seed circuits B spans words fits K _ _ _ _ coords T =>
    ⟨fun O z0 ωs valid hrun =>
        (v1_certified_complete_run.1 seed circuits B spans words fits coords T O z0 ωs valid
          (v1CertRun_lt_modulus (hb.trans (by norm_num)) hrun)).imp fun _ h =>
            ⟨h.1, h.2.1, (h.2.2 bound).mpr hrun⟩,
      fun _ _ hA hn =>
        ⟨v1_certified_advantage_firstFail_of K v1Columns 9 nine_children seed circuits B
          (stepSpanLays 19 302317 spans) words coords T
          (v1TwoSlotStepsSound.1 v1Columns seed circuits B _ words fits.1) hA hn hb,
        fun _ hcol =>
          v1_certified_history_firstFail_of K v1Columns 9 nine_children seed circuits B
            (stepSpanLays 19 302317 spans) words coords T
            (v1TwoSlotStepsSound.1 v1Columns seed circuits B _ words fits.1) hA hn hb hcol⟩⟩,
  fun seed circuits B spans words fits K _ _ _ _ coords T =>
    ⟨fun O z0 ωs valid hrun =>
        (v1_certified_complete_run.2 seed circuits B spans words fits coords T O z0 ωs valid
          (v1CertRun_lt_modulus (hb.trans (by norm_num)) hrun)).imp fun _ h =>
            ⟨h.1, h.2.1, (h.2.2 bound).mpr hrun⟩,
      fun _ _ hA hn =>
        ⟨v1_certified_advantage_firstFail_of K v1Columns 10 ten_children seed circuits B
          (stepSpanLays 19 322123 spans) words coords T
          (v1TwoSlotStepsSound.2 v1Columns seed circuits B _ words fits.1) hA hn hb,
        fun _ hcol =>
          v1_certified_history_firstFail_of K v1Columns 10 ten_children seed circuits B
            (stepSpanLays 19 322123 spans) words coords T
            (v1TwoSlotStepsSound.2 v1Columns seed circuits B _ words fits.1) hA hn hb hcol⟩⟩⟩

/-- **The joint statement at `2^30` certificates a kind, with nine children**: completeness for
every valid run of at most 70,883,737,599 steps (`v1CertRun_values`), and the two bounds below
`2^-54`. At that bound the final verifier calls the permutation at most 12,098,965,919,552
times and the closed form of the error is below `2^-55 + 2^-74` (`v1CertFirstError_headline`). -/
theorem v1CertifiedRunFirstFail :
    V1CertifiedRunFirstFail 9 nine_children 286860 302317 (2 ^ 30) :=
  (v1_certified_run_firstFail (by norm_num)).1

/-- The joint statement at `2^30` certificates a kind, with ten children. -/
theorem v1CertifiedRunFirstFailTen :
    V1CertifiedRunFirstFail 10 ten_children 305452 322123 (2 ^ 30) :=
  (v1_certified_run_firstFail (by norm_num)).2

end ProtogaLattice.Tests.TwoSlotCertificateFirstFail

#audit_axioms ProtogaLattice.Tests.TwoSlotCertificateFirstFail.v1CertFirstError_mono
#audit_axioms ProtogaLattice.Tests.TwoSlotCertificateFirstFail.v1CertFirstError_ge_one
#audit_axioms ProtogaLattice.Tests.TwoSlotCertificateFirstFail.v1CertFirstError_le_certError
#audit_axioms ProtogaLattice.Tests.TwoSlotCertificateFirstFail.v1CertError_lt_certFirstError
#audit_axioms ProtogaLattice.Tests.TwoSlotCertificateFirstFail.v1CertFirstError_run
#audit_axioms ProtogaLattice.Tests.TwoSlotCertificateFirstFail.v1CertFirstError_long
#audit_axioms ProtogaLattice.Tests.TwoSlotCertificateFirstFail.v1CertFirstError_headline
#audit_axioms ProtogaLattice.Tests.TwoSlotCertificateFirstFail.v1CertCalls_mono
#audit_axioms ProtogaLattice.Tests.TwoSlotCertificateFirstFail.v1CertFirstError_lt
#audit_axioms ProtogaLattice.Tests.TwoSlotCertificateFirstFail.v1_modulus_le
#audit_axioms ProtogaLattice.Tests.TwoSlotCertificateFirstFail.v1Steps_cap_lt
#audit_axioms ProtogaLattice.Tests.TwoSlotCertificateFirstFail.v1StepLayout_ranged
#audit_axioms ProtogaLattice.Tests.TwoSlotCertificateFirstFail.v1Compilers_verifyCalls
#audit_axioms ProtogaLattice.Tests.TwoSlotCertificateFirstFail.v1Compilers_certFirstError_le
#audit_axioms ProtogaLattice.Tests.TwoSlotCertificateFirstFail.v1_certified_knowledgeSound_firstFail_of
#audit_axioms ProtogaLattice.Tests.TwoSlotCertificateFirstFail.v1_certified_advantage_firstFail_of
#audit_axioms ProtogaLattice.Tests.TwoSlotCertificateFirstFail.v1_certified_history_firstFail_of
#audit_axioms ProtogaLattice.Tests.TwoSlotCertificateFirstFail.v1CertifiedKnowledgeSoundFirstFail
#audit_axioms ProtogaLattice.Tests.TwoSlotCertificateFirstFail.v1CertifiedKnowledgeSoundFirstFailTen
#audit_axioms ProtogaLattice.Tests.TwoSlotCertificateFirstFail.v1_certified_run_firstFail
#audit_axioms ProtogaLattice.Tests.TwoSlotCertificateFirstFail.v1CertifiedRunFirstFail
#audit_axioms ProtogaLattice.Tests.TwoSlotCertificateFirstFail.v1CertifiedRunFirstFailTen
