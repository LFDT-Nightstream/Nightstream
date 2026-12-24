import tests.V1.TwoSlotCertificate
import tests.V1.TwoSlotCertificateRange
import tests.V1.TwoSlotCertificateComplete
import tests.V1.TwoSlotStepCount
import tests.Meta.AxiomAudit

/-!
# Completeness and soundness of the certificate log at v1, for one compiled step

Decision record: `paper/decisions/DR-041-refresh-certificate.md`, section 1 (the pending set),
"Variant L" and "Parameters at v1". `v1CertifiedComplete` takes any compiled steps that meet its
size hypotheses, and `v1_certified_advantage` is about `v1Compilers` at `2^19` columns. This
module proves completeness for `v1Compilers` with no size hypothesis and states both theorems of
the one object. Each `def … : Prop` states one claim, and the `theorem` after it proves it from
the library.

* `v1Compilers_code`, `v1Compilers_degree`, `v1Compilers_freshLeaves`, `v1Compilers_accLeaves`,
  `v1Compilers_width`: the hypotheses of `v1CertifiedComplete` hold of `v1Compilers`, with the
  base code `v1StepCode` and 65 fresh words a certificate.
* `V1CertifiedCompleteAt`: completeness of the final verifier of variant L for `v1Compilers` on
  the span layouts, from the block's fit, a valid run and its length below `q`.
* `v1Compilers_certBound`: `certBound` is the light chain's certificate count,
  `⌈(n − v1RefreshSteps n)/65⌉`, and it is at most 16,132 exactly up to 1,064,964 steps.
* `V1CertifiedCompleteRun`: the honest log is accepted at the bound 16,132 for every run of at
  most 1,064,964 steps, and so for every run with at most `2^20` steps of each kind, which are
  the runs of at most 1,064,959 steps.
* `V1CertifiedRun`: with nine children, completeness at the bound 16,132 and the soundness bound
  of `v1_certified_advantage`, for the same compiled steps, layouts and bound.
* `v1CertifiedCompleteAtNine`, `v1CertifiedCompleteAtTen`, `v1CertifiedCompleteRunNine`,
  `v1CertifiedCompleteRunTen`: each half of `v1_certified_complete_at` and of
  `v1_certified_complete_run`, stated of its one target.
* `V1CertifiedKnowledgeSoundTrace`: `v1_certified_knowledgeSound_trace` and its form with ten
  children as a target, for every challenge field, layouts and chain bound.
* `V1CertifiedRunTrace`: with nine and with ten children, completeness at the bound 16,132, the
  bound of `v1_certified_advantage_trace` on the share where the extractor fails, and the bound
  of `v1_certified_history_trace` under a bound on the collisions it returns. The extractor
  reads the trace alone and a collision outcome is a `SpongeCollision`. Neither bound is on the
  chance of accepting a false claim.
-/

namespace ProtogaLattice.Tests.TwoSlotCertificateRun

open Finset Equiv ProtogaLattice.Math ProtogaLattice.Protocols ProtogaLattice.Protocols.IVC
  ProtogaLattice.Protocols.TwoSlot ProtogaLattice.Protocols.HashAccumulation
  ProtogaLattice.Protocols.HashAccumulation.CompiledStep ProtogaLattice.RoK
  ProtogaLattice.RoK.PermQuery ProtogaLattice.Exec ProtogaLattice.Exec.IVC
  ProtogaLattice.Exec.IVC.LaneTwoSlotIVC ProtogaLattice.Exec.Circuit
  ProtogaLattice.Exec.Circuit.TwoSlotStep ProtogaLattice.Tests.TwoSlotIVC
  ProtogaLattice.Tests.TwoSlotClosed ProtogaLattice.Tests.AccumulationCompiledV1
  ProtogaLattice.Tests.AccumulationSound ProtogaLattice.Tests.AccumulationJoin
  ProtogaLattice.Tests.TwoSlotCertificateV1 ProtogaLattice.Tests.TwoSlotCertificateRangeV1
  ProtogaLattice.Tests.TwoSlotCertificateComplete ProtogaLattice.Tests.TwoSlotStepCount

attribute [local instance] fact_nonSquare_v1

local notation "Q" => Params.v1Modulus

/-- `2^19` columns hold the constant and the `2 · 4` public columns. -/
theorem v1Columns : 4 + 4 < 2 ^ 19 := by norm_num

section Hypotheses

variable (K : Type) [Field K] [Algebra (ZMod Q) K] (h8 : 4 + 4 < 2 ^ 19) (children : ℕ)
  (hK : children + 1 < 2 ^ 32) (seed : List UInt8)
  (circuits : Slots (LaneStepCircuit Q 64 6 19 19 4)) (B : Block Q 4)
  (lays : Slots (LaneLayoutC 19 (2 ^ 19) 64)) (words : Slots (List ℕ))
  (coords : K ≃ₗ[ZMod Q] (Fin 4 → ZMod Q)) (T : CircuitKind → V1Tags)

/-- The code of each kind's compiled step is the extension of `v1StepCode` on the cube. -/
theorem v1Compilers_code (kind : CircuitKind) :
    (v1Compilers K h8 children hK seed circuits B lays words coords T kind).step.code =
      (v1StepCode.extend K).onCube :=
  rfl

/-- The declared degree of each kind's compiled step is `7`. -/
theorem v1Compilers_degree (kind : CircuitKind) :
    (v1Compilers K h8 children hK seed circuits B lays words coords T kind).step.degree = 7 :=
  rfl

/-- The tree of fresh words of each kind's compiled step has at least `2^23` leaves. -/
theorem v1Compilers_freshLeaves (kind : CircuitKind) :
    2 ^ 23 ≤ (v1Compilers K h8 children hK seed circuits B lays words coords T kind).fresh.arity ^
      (v1Compilers K h8 children hK seed circuits B lays words coords T kind).freshHeight :=
  v1Compiled_freshLeaves K _ coords (T kind)

/-- The accumulator's tree of each kind's compiled step has at least `2^23` leaves. -/
theorem v1Compilers_accLeaves (kind : CircuitKind) :
    2 ^ 23 ≤ (v1Compilers K h8 children hK seed circuits B lays words coords T kind).acc.arity ^
      (v1Compilers K h8 children hK seed circuits B lays words coords T kind).accHeight :=
  v1Compiled_accLeaves K _ coords (T kind)

/-- Each kind's certificate holds 65 fresh words. -/
theorem v1Compilers_width (kind : CircuitKind) :
    (v1Compilers K h8 children hK seed circuits B lays words coords T kind).fresh.width = 65 :=
  rfl

/-- **`certBound` at v1 in closed form.** For `v1Compilers` after `n` steps it is the light
chain's certificate count, `⌈(n − v1RefreshSteps n)/65⌉`, and it is at most 16,132 exactly when
`n ≤ 1064964`. -/
theorem v1Compilers_certBound (n : ℕ) :
    (v1Steps h8 children hK seed circuits B lays words).certBound
        (v1Compilers K h8 children hK seed circuits B lays words coords T) n =
      certCount 65 (kindCount 64 .light n) ∧
    kindCount 64 .light n = n - v1RefreshSteps n ∧
    ((v1Steps h8 children hK seed circuits B lays words).certBound
        (v1Compilers K h8 children hK seed circuits B lays words coords T) n ≤ 16132 ↔
      n ≤ 1064964) :=
  ⟨max_eq_left (certCount_mono 65 (kindCount_refresh_le_light n)), kindCount_light_v1 n,
    v1_certCounts_le_iff n⟩

end Hypotheses

/-- **Completeness of the final verifier of variant L at v1 for `v1Compilers`** with `children`
children and `2^19` columns, on the span layouts from column 124,701 for the light kind and
`firstCol` for the refresh kind, with any coordinates `coords` of the challenge field and any
capacities `T`. Take a block that fits with its spans. For every valid run of fewer than `q`
steps and every function `O` on the sponge's states there is a log that is the honest prover's
for the run on the base code `v1StepCode`, each kind's chain has `⌈n_kind / 65⌉` certificates,
and the final verifier of variant L accepts the honest prover's claim with it at every bound that
is at least `certBound`. The hypotheses are the block's fit, the valid run and its length. -/
def V1CertifiedCompleteAt (children : ℕ) (hK : children + 1 < 2 ^ 32) (firstRow firstCol : ℕ) :
    Prop :=
  ∀ (seed : List UInt8) (circuits : Slots (LaneStepCircuit Q 64 6 19 19 4)) (B : Block Q 4)
    (spans : List Span) (words : Slots (List ℕ)), V1StepFits firstRow firstCol 19 B spans →
    let X := v1Steps v1Columns children hK seed circuits B (stepSpanLays 19 firstCol spans) words
    let lay :=
      v1StepLayout v1Columns children hK seed circuits B (stepSpanLays 19 firstCol spans) words
    ∀ {K : Type} [Field K] [Algebra (ZMod Q) K] [DecidableEq K] [Fintype K]
      (coords : K ≃ₗ[ZMod Q] (Fin 4 → ZMod Q)) (T : CircuitKind → V1Tags) {rt : ℕ}
      (O : Block (ZMod Q) rt 4 → Block (ZMod Q) rt 4),
      let Zs := v1Compilers K v1Columns children hK seed circuits B
        (stepSpanLays 19 firstCol spans) words coords T
      ∀ (z0 : Fin 4 → Fin Q) (ωs : List (Fin X.ww → Fin Q)), X.scheme.ValidRun z0 ωs →
        ωs.length < Q →
        ∃ log : X.CertLog Zs, log.Honest O v1StepCode (X.honestRun lay z0 ωs) ∧
          (∀ kind, (log.chains kind).certs.length =
            certCount 65 (kindCount 64 kind ωs.length)) ∧
          ∀ bound, X.certBound Zs ωs.length ≤ bound →
            X.CertAccepts Zs O bound ⟨ωs.length, z0, ωs.foldl X.scheme.step z0,
              ((X.prover lay).prove X.config z0 ωs).map fun p =>
                ⟨p.running, p.fresh, p.proof, p.decider, log⟩⟩

theorem v1_certified_complete_at :
    V1CertifiedCompleteAt 9 nine_children 286860 302317 ∧
      V1CertifiedCompleteAt 10 ten_children 305452 322123 :=
  ⟨fun seed circuits B spans words fits K _ _ _ _ coords T _ O z0 ωs valid short =>
      v1CertifiedComplete.1 (le_refl 19) seed circuits B spans words fits
        (v1Compilers K v1Columns 9 nine_children seed circuits B (stepSpanLays 19 302317 spans)
          words coords T) O v1StepCode
        (v1Compilers_compiles K v1Columns 9 nine_children seed circuits B _ words coords T)
        (fun _ => rfl) (fun _ => le_refl 7) (fun kind => v1Compiled_freshLeaves K _ coords (T kind))
        (fun kind => v1Compiled_accLeaves K _ coords (T kind)) (fun _ => Nat.succ_pos 64) z0 ωs
        valid short,
    fun seed circuits B spans words fits K _ _ _ _ coords T _ O z0 ωs valid short =>
      v1CertifiedComplete.2 (le_refl 19) seed circuits B spans words fits
        (v1Compilers K v1Columns 10 ten_children seed circuits B (stepSpanLays 19 322123 spans)
          words coords T) O v1StepCode
        (v1Compilers_compiles K v1Columns 10 ten_children seed circuits B _ words coords T)
        (fun _ => rfl) (fun _ => le_refl 7) (fun kind => v1Compiled_freshLeaves K _ coords (T kind))
        (fun kind => v1Compiled_accLeaves K _ coords (T kind)) (fun _ => Nat.succ_pos 64) z0 ωs
        valid short⟩

/-- **Completeness at the bound 16,132 of `v1_certified_advantage`**, for `v1Compilers` with
`children` children on the span layouts, for the runs whose length meets `Short`. Take a block
that fits with its spans. For every valid run whose length meets `Short` and every function `O`
on the sponge's states there is a log that is the honest prover's for the run on the base code
`v1StepCode`, each kind's chain has `⌈n_kind / 65⌉` certificates, and the final verifier of
variant L accepts the honest prover's claim with it at the bound 16,132. -/
def V1CertifiedCompleteRun (children : ℕ) (hK : children + 1 < 2 ^ 32) (firstRow firstCol : ℕ)
    (Short : ℕ → Prop) : Prop :=
  ∀ (seed : List UInt8) (circuits : Slots (LaneStepCircuit Q 64 6 19 19 4)) (B : Block Q 4)
    (spans : List Span) (words : Slots (List ℕ)), V1StepFits firstRow firstCol 19 B spans →
    let X := v1Steps v1Columns children hK seed circuits B (stepSpanLays 19 firstCol spans) words
    let lay :=
      v1StepLayout v1Columns children hK seed circuits B (stepSpanLays 19 firstCol spans) words
    ∀ {K : Type} [Field K] [Algebra (ZMod Q) K] [DecidableEq K] [Fintype K]
      (coords : K ≃ₗ[ZMod Q] (Fin 4 → ZMod Q)) (T : CircuitKind → V1Tags) {rt : ℕ}
      (O : Block (ZMod Q) rt 4 → Block (ZMod Q) rt 4),
      let Zs := v1Compilers K v1Columns children hK seed circuits B
        (stepSpanLays 19 firstCol spans) words coords T
      ∀ (z0 : Fin 4 → Fin Q) (ωs : List (Fin X.ww → Fin Q)), X.scheme.ValidRun z0 ωs →
        Short ωs.length →
        ∃ log : X.CertLog Zs, log.Honest O v1StepCode (X.honestRun lay z0 ωs) ∧
          (∀ kind, (log.chains kind).certs.length =
            certCount 65 (kindCount 64 kind ωs.length)) ∧
          X.CertAccepts Zs O 16132 ⟨ωs.length, z0, ωs.foldl X.scheme.step z0,
            ((X.prover lay).prove X.config z0 ωs).map fun p =>
              ⟨p.running, p.fresh, p.proof, p.decider, log⟩⟩

/-- A run of at most 1,064,964 steps has fewer than `q` steps. -/
theorem v1Run_short {n : ℕ} (h : n ≤ 1064964) : n < Q :=
  lt_of_le_of_lt h (by norm_num [Params.v1Modulus])

/-- **The honest log is accepted at 16,132 certificates a kind for every run of at most
1,064,964 steps**, with nine and with ten children. No longer run is covered: from 1,064,965
steps `certBound` is above 16,132 (`v1Compilers_certBound`). -/
theorem v1_certified_complete_run :
    V1CertifiedCompleteRun 9 nine_children 286860 302317 (· ≤ 1064964) ∧
      V1CertifiedCompleteRun 10 ten_children 305452 322123 (· ≤ 1064964) :=
  ⟨fun seed circuits B spans words fits _ _ _ _ _ coords T _ O z0 ωs valid short =>
      (v1_certified_complete_at.1 seed circuits B spans words fits coords T O z0 ωs valid
        (v1Run_short short)).imp fun _ h =>
          ⟨h.1, h.2.1, h.2.2 16132 ((v1_certCounts_le_iff ωs.length).mpr short)⟩,
    fun seed circuits B spans words fits _ _ _ _ _ coords T _ O z0 ωs valid short =>
      (v1_certified_complete_at.2 seed circuits B spans words fits coords T O z0 ωs valid
        (v1Run_short short)).imp fun _ h =>
          ⟨h.1, h.2.1, h.2.2 16132 ((v1_certCounts_le_iff ωs.length).mpr short)⟩⟩

theorem V1CertifiedCompleteRun.mono {children : ℕ} {hK : children + 1 < 2 ^ 32}
    {firstRow firstCol : ℕ} {Short Short' : ℕ → Prop} (h : ∀ n, Short' n → Short n)
    (complete : V1CertifiedCompleteRun children hK firstRow firstCol Short) :
    V1CertifiedCompleteRun children hK firstRow firstCol Short' :=
  fun seed circuits B spans words fits _ _ _ _ _ coords T _ O z0 ωs valid short =>
    complete seed circuits B spans words fits coords T O z0 ωs valid (h _ short)

/-- **The honest log is accepted at 16,132 certificates a kind for every run with at most `2^20`
steps of each kind**, the runs that `v1RunCertificates` sizes the bound for, with nine and with
ten children. At the cap of 64 these are the runs of at most 1,064,959 steps
(`v1_kindSteps_le_iff`): `2^20` light steps and 16,383 refresh ones. -/
theorem v1_certified_complete_kinds :
    V1CertifiedCompleteRun 9 nine_children 286860 302317
        (fun n => ∀ kind, kindCount 64 kind n ≤ 2 ^ 20) ∧
      V1CertifiedCompleteRun 10 ten_children 305452 322123
        (fun n => ∀ kind, kindCount 64 kind n ≤ 2 ^ 20) :=
  have h : ∀ n, (∀ kind, kindCount 64 kind n ≤ 2 ^ 20) → n ≤ 1064964 := fun n hn =>
    ((v1_kindSteps_le_iff n).mp hn).trans (by norm_num)
  ⟨v1_certified_complete_run.1.mono h, v1_certified_complete_run.2.mono h⟩

open Classical in
/-- **Completeness and long-run knowledge soundness of the two-slot IVC at v1 under variant L,
for one compiled step and one bound.** With nine children, `2^19` columns, the code of length
`2^23`, DR-008's sponge of rate 12 and capacity 4, a challenge field `K` with coordinates
`coords` of length 4 over `q = 2^64 − 59` and the trees' capacities `T`: take a block that fits
with its spans, the span layouts from column 124,701 for the light kind and 302,317 for the
refresh kind, the compiled steps `v1Compilers` on them, and chains of at most 16,132
certificates.

Completeness. For every valid run of at most 1,064,964 steps and every function `O` on the
sponge's states there is a log that is the honest prover's for the run on the base code
`v1StepCode`, each kind's chain has `⌈n_kind / 65⌉` certificates, and the final verifier accepts
the honest prover's claim with it.

Soundness. An adversary of at most `2^64` forward and backward queries to the permutation that
outputs a claim with a certificate log makes the final verifier accept a claim whose
straight-line extraction is not valid on less than a `2^-41` share of the permutations. A valid
extraction is the witnesses of a valid run of the computation, or two different inputs with one
state hash.

Scope. The final verifier of variant L checks every certificate of both chains and recomputes the
commitment of the last accumulator of each, so its work is linear in the run. It is not succinct
verification: the verifier reads the whole log. The hypothesis is the block's fit, of which
soundness uses the rows only. -/
def V1CertifiedRun : Prop :=
  ∀ (seed : List UInt8) (circuits : Slots (LaneStepCircuit Q 64 6 19 19 4)) (B : Block Q 4)
    (spans : List Span) (words : Slots (List ℕ)), V1StepFits 286860 302317 19 B spans →
    let lays := stepSpanLays 19 302317 spans
    let X := v1Steps v1Columns 9 nine_children seed circuits B lays words
    let lay := v1StepLayout v1Columns 9 nine_children seed circuits B lays words
    ∀ {K : Type} [Field K] [Algebra (ZMod Q) K] [DecidableEq K] [Fintype K]
      (coords : K ≃ₗ[ZMod Q] (Fin 4 → ZMod Q)) (T : CircuitKind → V1Tags),
      let Zs := v1Compilers K v1Columns 9 nine_children seed circuits B lays words coords T
      (∀ (O : Block (ZMod Q) 12 4 → Block (ZMod Q) 12 4) (z0 : Fin 4 → Fin Q)
        (ωs : List (Fin X.ww → Fin Q)), X.scheme.ValidRun z0 ωs → ωs.length ≤ 1064964 →
        ∃ log : X.CertLog Zs, log.Honest O v1StepCode (X.honestRun lay z0 ωs) ∧
          (∀ kind, (log.chains kind).certs.length =
            certCount 65 (kindCount 64 kind ωs.length)) ∧
          X.CertAccepts Zs O 16132 ⟨ωs.length, z0, ωs.foldl X.scheme.step z0,
            ((X.prover lay).prove X.config z0 ωs).map fun p =>
              ⟨p.running, p.fresh, p.proof, p.decider, log⟩⟩) ∧
      ∀ (R : Relations X.types)
        (A : OracleComp (PermQuery (Block (ZMod Q) 12 4)) (Block (ZMod Q) 12 4)
          (Claim X.types (Slots X.shape.AccWitness × X.CertLog Zs))) (n : ℕ),
        A.QueryBound n → n ≤ 2 ^ 64 →
        (#{σ : Perm (Block (ZMod Q) 12 4) |
            X.CertAccepts Zs σ 16132 (A.run (answer σ)) ∧
            ¬ (X.certExtraction lay v1StepCode (v1StepCorrector K) σ
              ((logGame A (claimCheckM 16132)).trace (answer σ)) (A.run (answer σ))).Valid
                X.scheme R (A.run (answer σ))} : ℝ) /
          (Fintype.card (Block (ZMod Q) 12 4)).factorial < 1 / 2 ^ 41

theorem v1CertifiedRun : V1CertifiedRun :=
  fun seed circuits B spans words fits K _ _ _ _ coords T =>
    ⟨fun O z0 ωs valid short =>
        v1_certified_complete_run.1 seed circuits B spans words fits coords T O z0 ωs valid short,
      fun R _ _ hA hn =>
        v1_certified_advantage K v1Columns seed circuits B (stepSpanLays 19 302317 spans) words
          coords T fits.1 R hA hn⟩

theorem v1CertifiedCompleteAtNine : V1CertifiedCompleteAt 9 nine_children 286860 302317 :=
  v1_certified_complete_at.1

theorem v1CertifiedCompleteAtTen : V1CertifiedCompleteAt 10 ten_children 305452 322123 :=
  v1_certified_complete_at.2

theorem v1CertifiedCompleteRunNine :
    V1CertifiedCompleteRun 9 nine_children 286860 302317 (· ≤ 1064964) :=
  v1_certified_complete_run.1

theorem v1CertifiedCompleteRunTen :
    V1CertifiedCompleteRun 10 ten_children 305452 322123 (· ≤ 1064964) :=
  v1_certified_complete_run.2

open Classical in
/-- **A bound on the share of permutations on which the extractor of variant L fails at v1, at
any chain bound, which is not a bound on accepting a false claim.** The state hash and the digest
use a fixed sponge, which costs the adversary no query, and a `SpongeCollision` of it counts as a
valid extraction, so a bound on forgeries needs also an efficient extractor and collision
resistance of that sponge, and neither is proved.

With `children` children, `2^19` columns, the code of length `2^23`, DR-008's sponge of rate 12
and capacity 4, any challenge field `K` with coordinates `coords` of length 4 over
`q = 2^64 − 59`, any capacities `T` and any layouts: take an application block whose rows from
`firstRow` end within `2^25`, an adversary of at most `n` forward and backward queries to the
permutation that outputs a claim with a certificate log, and a chain bound `bound`. The final
verifier of variant L accepts a claim for which `certExtractionOf` on the trace of the adversary
followed by the final check is not valid in range on at most a
`v1CertError bound (n + v1CertCalls bound)` share of the permutations. An extraction valid in
range is the witnesses of a valid run from `z_0` to `z_n`, or a `SpongeCollision`.

Scope. The error is a sum over the certificates: `v1CertError` has `2 · bound` times the step's
error, whatever the run's length. The final verifier checks every certificate of both chains.
The share is of the permutations of the certificates' sponge, and the collision is of the fixed
state sponge or digest sponge. The hypotheses are the block's row budget and the adversary's
query bound. -/
def V1CertifiedKnowledgeSoundTrace (children : ℕ) (hK : children + 1 < 2 ^ 32) (firstRow : ℕ) :
    Prop :=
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
          ((v1CertError bound (n + v1CertCalls bound) : ℚ) : ℝ) *
            (Fintype.card (Block (ZMod Q) 12 4)).factorial

theorem v1CertifiedKnowledgeSoundTrace : V1CertifiedKnowledgeSoundTrace 9 nine_children 286860 :=
  fun K _ _ _ _ seed circuits B lays words coords T hrows _ _ hA bound =>
    v1_certified_knowledgeSound_trace K v1Columns seed circuits B lays words coords T hrows hA
      bound

theorem v1CertifiedKnowledgeSoundTraceTen :
    V1CertifiedKnowledgeSoundTrace 10 ten_children 305452 :=
  fun K _ _ _ _ seed circuits B lays words coords T hrows _ _ hA bound =>
    v1_certified_knowledgeSound_trace_ten K v1Columns seed circuits B lays words coords T hrows
      hA bound

open Classical in
/-- **Completeness of the two-slot IVC at v1 under variant L, and a bound below `2^-41` on the
share of permutations on which its extractor fails, which is not a bound on accepting a false
claim: that needs also an efficient extractor and collision resistance of the fixed state and
digest sponges, which are unproved.** With `children` children, `2^19` columns, the code of
length `2^23`, DR-008's sponge of rate 12 and capacity 4, a challenge field `K` with coordinates
`coords` of length 4 over `q = 2^64 − 59` and the trees' capacities `T`: take a block that fits
with its spans from row `firstRow`, the span layouts from column 124,701 for the light kind and
`firstCol` for the refresh kind, the compiled steps `v1Compilers` on them, and chains of at most
16,132 certificates.

Completeness. For every valid run of at most 1,064,964 steps and every function `O` on the
sponge's states there is a log that is the honest prover's for the run on the base code
`v1StepCode`, each kind's chain has `⌈n_kind / 65⌉` certificates, and the final verifier accepts
the honest prover's claim with it.

The extractor's failures. An adversary of at most `2^64` forward and backward queries to the
permutation that outputs a claim with a certificate log makes the final verifier accept a claim
for which `certExtractionOf` on the trace of its queries and the final check's is not valid in
range on less than a `2^-41` share of the permutations. An extraction valid in range is the
witnesses of a valid run of the computation from `z_0` to `z_n`, or a `SpongeCollision`: two hash
inputs with iterations and depths below `q` and one state hash, on which the fixed state sponge
or the fixed digest sponge gives one output for two different element lists. The adversary is
bounded in its queries to the permutation only. The fixed sponge costs it no query.

Valid histories, conditionally. If for that adversary the final verifier accepts and
`certExtractionOf` returns a `SpongeCollision` on at most an `ε` share of the permutations, then
the final verifier accepts a claim for which `certExtractionOf` does not return the witnesses of
a valid run on less than a `2^-41 + ε` share. No theorem bounds `ε`.

Scope. The final verifier of variant L checks every certificate of both chains and runs the
decider on the last accumulator of each, so its work is linear in the run. It is not succinct
verification: the verifier reads the whole log. The share is of the permutations of the
certificates' sponge, which the adversary queries forward and backward. The bound `2^-41` is for
`2^64` queries and 16,132 certificates a kind: the error adds over the certificates, charges all
of them whatever the run's length, and grows with the queries. The extractor is a function of
the trace and the claim. Its definition makes no classical choice, and nothing here bounds its
running time. No hypothesis is on the lattice fold or on Module-SIS. The hypothesis is the
block's fit, of which the two bounds use the rows only. -/
def V1CertifiedRunTrace (children : ℕ) (hK : children + 1 < 2 ^ 32) (firstRow firstCol : ℕ) :
    Prop :=
  ∀ (seed : List UInt8) (circuits : Slots (LaneStepCircuit Q 64 6 19 19 4)) (B : Block Q 4)
    (spans : List Span) (words : Slots (List ℕ)), V1StepFits firstRow firstCol 19 B spans →
    let lays := stepSpanLays 19 firstCol spans
    let X := v1Steps v1Columns children hK seed circuits B lays words
    let lay := v1StepLayout v1Columns children hK seed circuits B lays words
    ∀ {K : Type} [Field K] [Algebra (ZMod Q) K] [DecidableEq K] [Fintype K]
      (coords : K ≃ₗ[ZMod Q] (Fin 4 → ZMod Q)) (T : CircuitKind → V1Tags),
      let Zs := v1Compilers K v1Columns children hK seed circuits B lays words coords T
      (∀ (O : Block (ZMod Q) 12 4 → Block (ZMod Q) 12 4) (z0 : Fin 4 → Fin Q)
        (ωs : List (Fin X.ww → Fin Q)), X.scheme.ValidRun z0 ωs → ωs.length ≤ 1064964 →
        ∃ log : X.CertLog Zs, log.Honest O v1StepCode (X.honestRun lay z0 ωs) ∧
          (∀ kind, (log.chains kind).certs.length =
            certCount 65 (kindCount 64 kind ωs.length)) ∧
          X.CertAccepts Zs O 16132 ⟨ωs.length, z0, ωs.foldl X.scheme.step z0,
            ((X.prover lay).prove X.config z0 ωs).map fun p =>
              ⟨p.running, p.fresh, p.proof, p.decider, log⟩⟩) ∧
      ∀ (A : OracleComp (PermQuery (Block (ZMod Q) 12 4)) (Block (ZMod Q) 12 4)
          (Claim X.types (Slots X.shape.AccWitness × X.CertLog Zs))) (n : ℕ),
        A.QueryBound n → n ≤ 2 ^ 64 →
        (#{σ : Perm (Block (ZMod Q) 12 4) |
            X.CertAccepts Zs σ 16132 (A.run (answer σ)) ∧
            ¬ X.InRangeValid (A.run (answer σ))
              (X.certExtractionOf lay v1StepCode (v1StepCorrector K)
                ((logGame A (claimCheckM 16132)).trace (answer σ)) (A.run (answer σ)))} : ℝ) /
          (Fintype.card (Block (ZMod Q) 12 4)).factorial < 1 / 2 ^ 41 ∧
        ∀ ε : ℝ,
          (#{σ : Perm (Block (ZMod Q) 12 4) |
              X.CertAccepts Zs σ 16132 (A.run (answer σ)) ∧
              X.IsCollision
                (X.certExtractionOf lay v1StepCode (v1StepCorrector K)
                  ((logGame A (claimCheckM 16132)).trace (answer σ)) (A.run (answer σ)))} : ℝ) /
            (Fintype.card (Block (ZMod Q) 12 4)).factorial ≤ ε →
          (#{σ : Perm (Block (ZMod Q) 12 4) |
              X.CertAccepts Zs σ 16132 (A.run (answer σ)) ∧
              ¬ X.IsHistory (A.run (answer σ))
                (X.certExtractionOf lay v1StepCode (v1StepCorrector K)
                  ((logGame A (claimCheckM 16132)).trace (answer σ)) (A.run (answer σ)))} : ℝ) /
            (Fintype.card (Block (ZMod Q) 12 4)).factorial < 1 / 2 ^ 41 + ε

theorem v1CertifiedRunTrace : V1CertifiedRunTrace 9 nine_children 286860 302317 :=
  fun seed circuits B spans words fits K _ _ _ _ coords T =>
    ⟨fun O z0 ωs valid short =>
        v1_certified_complete_run.1 seed circuits B spans words fits coords T O z0 ωs valid short,
      fun _ _ hA hn =>
        ⟨v1_certified_advantage_trace K v1Columns seed circuits B (stepSpanLays 19 302317 spans)
          words coords T fits.1 hA hn,
        fun _ hcol =>
          v1_certified_history_trace K v1Columns seed circuits B (stepSpanLays 19 302317 spans)
            words coords T fits.1 hA hn hcol⟩⟩

theorem v1CertifiedRunTraceTen : V1CertifiedRunTrace 10 ten_children 305452 322123 :=
  fun seed circuits B spans words fits K _ _ _ _ coords T =>
    ⟨fun O z0 ωs valid short =>
        v1_certified_complete_run.2 seed circuits B spans words fits coords T O z0 ωs valid short,
      fun _ _ hA hn =>
        ⟨v1_certified_advantage_trace_ten K v1Columns seed circuits B
          (stepSpanLays 19 322123 spans) words coords T fits.1 hA hn,
        fun _ hcol =>
          v1_certified_history_trace_ten K v1Columns seed circuits B
            (stepSpanLays 19 322123 spans) words coords T fits.1 hA hn hcol⟩⟩

end ProtogaLattice.Tests.TwoSlotCertificateRun

#audit_axioms ProtogaLattice.Tests.TwoSlotCertificateRun.v1Columns
#audit_axioms ProtogaLattice.Tests.TwoSlotCertificateRun.v1Compilers_code
#audit_axioms ProtogaLattice.Tests.TwoSlotCertificateRun.v1Compilers_degree
#audit_axioms ProtogaLattice.Tests.TwoSlotCertificateRun.v1Compilers_freshLeaves
#audit_axioms ProtogaLattice.Tests.TwoSlotCertificateRun.v1Compilers_accLeaves
#audit_axioms ProtogaLattice.Tests.TwoSlotCertificateRun.v1Compilers_width
#audit_axioms ProtogaLattice.Tests.TwoSlotCertificateRun.v1Compilers_certBound
#audit_axioms ProtogaLattice.Tests.TwoSlotCertificateRun.v1_certified_complete_at
#audit_axioms ProtogaLattice.Tests.TwoSlotCertificateRun.v1Run_short
#audit_axioms ProtogaLattice.Tests.TwoSlotCertificateRun.v1_certified_complete_run
#audit_axioms ProtogaLattice.Tests.TwoSlotCertificateRun.V1CertifiedCompleteRun.mono
#audit_axioms ProtogaLattice.Tests.TwoSlotCertificateRun.v1_certified_complete_kinds
#audit_axioms ProtogaLattice.Tests.TwoSlotCertificateRun.v1CertifiedRun
#audit_axioms ProtogaLattice.Tests.TwoSlotCertificateRun.v1CertifiedCompleteAtNine
#audit_axioms ProtogaLattice.Tests.TwoSlotCertificateRun.v1CertifiedCompleteAtTen
#audit_axioms ProtogaLattice.Tests.TwoSlotCertificateRun.v1CertifiedCompleteRunNine
#audit_axioms ProtogaLattice.Tests.TwoSlotCertificateRun.v1CertifiedCompleteRunTen
#audit_axioms ProtogaLattice.Tests.TwoSlotCertificateRun.v1CertifiedKnowledgeSoundTrace
#audit_axioms ProtogaLattice.Tests.TwoSlotCertificateRun.v1CertifiedRunTrace
#audit_axioms ProtogaLattice.Tests.TwoSlotCertificateRun.v1CertifiedKnowledgeSoundTraceTen
#audit_axioms ProtogaLattice.Tests.TwoSlotCertificateRun.v1CertifiedRunTraceTen
