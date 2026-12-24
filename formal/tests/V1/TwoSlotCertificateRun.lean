import tests.V1.TwoSlotCertificate
import tests.V1.TwoSlotCertificateComplete
import tests.V1.TwoSlotStepCount
import tests.Meta.AxiomAudit

/-!
# Completeness of the certificate log at v1, at every chain bound

Decision record: `paper/decisions/DR-041-refresh-certificate.md`, section 1 (the pending set),
"Variant L" and "Parameters at v1". `v1CertifiedComplete` takes any compiled steps that meet its
size hypotheses. This module proves completeness for `v1Compilers` with no size hypothesis and
says which runs the honest log is accepted for at each chain bound. Each `def … : Prop` states
one claim, and the `theorem` after it proves it from the library. The bound on the extractor's
failures for the same compiled steps is in `tests.V1.TwoSlotCertificateFirstFail`.

* `v1Compilers_code`, `v1Compilers_degree`, `v1Compilers_freshLeaves`, `v1Compilers_accLeaves`,
  `v1Compilers_width`: the hypotheses of `v1CertifiedComplete` hold of `v1Compilers`, with the
  base code `v1StepCode` and 65 fresh words a certificate.
* `V1CertifiedCompleteAt`: completeness of the final verifier of variant L for `v1Compilers` on
  the span layouts, from the block's fit, a valid run and its length below `q`.
* `v1Compilers_certBound`: `certBound` is the light chain's certificate count,
  `⌈(n − v1RefreshSteps n)/65⌉`, and it is at most `bound` exactly up to `v1CertRun bound` steps.
* `v1_certAccepts_steps_le`: the final verifier accepts at `bound` a claim whose light chain has
  the honest number of certificates only if the claim has at most `v1CertRun bound` steps.
* `v1CertRun_lt_modulus`: up to `2^57` certificates a kind, a run of at most `v1CertRun bound`
  steps has fewer than `q` steps.
* `V1CertifiedCompleteRun`: the honest log of a valid run of fewer than `q` steps is accepted at
  the bound `bound` exactly when the run has at most `v1CertRun bound` steps.
* `v1CertifiedCompleteAtNine`, `v1CertifiedCompleteAtTen`, `v1CertifiedCompleteRunNine`,
  `v1CertifiedCompleteRunTen`: each half of `v1_certified_complete_at` and of
  `v1_certified_complete_run`, stated of its one target.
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
  ProtogaLattice.Tests.TwoSlotCertificateV1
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
chain's certificate count, `⌈(n − v1RefreshSteps n)/65⌉`, and it is at most `bound` exactly when
`n ≤ v1CertRun bound`. -/
theorem v1Compilers_certBound (bound n : ℕ) :
    (v1Steps h8 children hK seed circuits B lays words).certBound
        (v1Compilers K h8 children hK seed circuits B lays words coords T) n =
      certCount 65 (kindCount 64 .light n) ∧
    kindCount 64 .light n = n - v1RefreshSteps n ∧
    ((v1Steps h8 children hK seed circuits B lays words).certBound
        (v1Compilers K h8 children hK seed circuits B lays words coords T) n ≤ bound ↔
      n ≤ v1CertRun bound) :=
  ⟨max_eq_left (certCount_mono 65 (kindCount_refresh_le_light n)), kindCount_light_v1 n,
    v1_certCounts_le_iff bound n⟩

/-- **A claim whose light chain has the honest number of certificates is accepted at `bound`
only if it has at most `v1CertRun bound` steps.** The check of a chain rejects more than `bound`
certificates. -/
theorem v1_certAccepts_steps_le {rt : ℕ} {O : Block (ZMod Q) rt 4 → Block (ZMod Q) rt 4}
    {bound : ℕ}
    {c : Claim (v1Steps h8 children hK seed circuits B lays words).types
      (Slots (v1Steps h8 children hK seed circuits B lays words).shape.AccWitness ×
        (v1Steps h8 children hK seed circuits B lays words).CertLog
          (v1Compilers K h8 children hK seed circuits B lays words coords T))}
    (hlen : ∀ p, c.proof = some p → (p.decider.2.chains .light).certs.length =
      certCount 65 (kindCount 64 .light c.steps))
    (hacc : (v1Steps h8 children hK seed circuits B lays words).CertAccepts
      (v1Compilers K h8 children hK seed circuits B lays words coords T) O bound c) :
    c.steps ≤ v1CertRun bound := by
  cases proof : c.proof with
  | none =>
    have h := hacc.1
    simp only [IVC.Scheme.Accepts, proof] at h
    rw [h.1]
    exact Nat.zero_le _
  | some p =>
    have hle := ((CertChain.run_checkM _ _ _).mp
      (run_checkM_of_claimCheckM proof hacc.2.1 .light)).1
    rw [hlen p proof, certCount_le_iff (by norm_num)] at hle
    exact (kindCount_light_le_iff _ _).mp hle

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

/-- **The runs whose honest log the final verifier of variant L accepts at v1, at every chain
bound**, for `v1Compilers` with `children` children on the span layouts. Take a block that fits
with its spans. For every valid run of fewer than `q` steps and every function `O` on the
sponge's states there is a log that is the honest prover's for the run on the base code
`v1StepCode`, each kind's chain has `⌈n_kind / 65⌉` certificates, and at every `bound` the final
verifier of variant L accepts the honest prover's claim with it at the bound `bound` exactly
when the run has at most `v1CertRun bound = 66 bound + ⌊(bound − 1)/64⌋` steps. -/
def V1CertifiedCompleteRun (children : ℕ) (hK : children + 1 < 2 ^ 32) (firstRow firstCol : ℕ) :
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
          ∀ bound, X.CertAccepts Zs O bound ⟨ωs.length, z0, ωs.foldl X.scheme.step z0,
              ((X.prover lay).prove X.config z0 ωs).map fun p =>
                ⟨p.running, p.fresh, p.proof, p.decider, log⟩⟩ ↔
            ωs.length ≤ v1CertRun bound

/-- Up to `2^57` certificates a kind, a run of at most `v1CertRun bound` steps has fewer than `q`
steps. -/
theorem v1CertRun_lt_modulus {bound n : ℕ} (hb : bound ≤ 2 ^ 57) (h : n ≤ v1CertRun bound) :
    n < Q := by
  have hrun := h.trans (v1CertRun_mono hb)
  rw [Params.v1Modulus_eq]
  unfold v1CertRun at hrun
  omega

/-- **At every chain bound the honest log is accepted exactly for the runs of at most
`v1CertRun bound` steps**, among the valid runs of fewer than `q` steps, with nine and with ten
children. -/
theorem v1_certified_complete_run :
    V1CertifiedCompleteRun 9 nine_children 286860 302317 ∧
      V1CertifiedCompleteRun 10 ten_children 305452 322123 :=
  ⟨fun seed circuits B spans words fits K _ _ _ _ coords T _ O z0 ωs valid short =>
      (v1_certified_complete_at.1 seed circuits B spans words fits coords T O z0 ωs valid
        short).imp fun _ h =>
          ⟨h.1, h.2.1, fun bound =>
            ⟨v1_certAccepts_steps_le K v1Columns 9 nine_children seed circuits B _ words coords T
              (fun _ hp => by
                obtain ⟨_, -, rfl⟩ := Option.map_eq_some_iff.mp hp
                exact h.2.1 .light),
            fun hrun => h.2.2 bound ((v1_certCounts_le_iff bound ωs.length).mpr hrun)⟩⟩,
    fun seed circuits B spans words fits K _ _ _ _ coords T _ O z0 ωs valid short =>
      (v1_certified_complete_at.2 seed circuits B spans words fits coords T O z0 ωs valid
        short).imp fun _ h =>
          ⟨h.1, h.2.1, fun bound =>
            ⟨v1_certAccepts_steps_le K v1Columns 10 ten_children seed circuits B _ words coords T
              (fun _ hp => by
                obtain ⟨_, -, rfl⟩ := Option.map_eq_some_iff.mp hp
                exact h.2.1 .light),
            fun hrun => h.2.2 bound ((v1_certCounts_le_iff bound ωs.length).mpr hrun)⟩⟩⟩

theorem v1CertifiedCompleteAtNine : V1CertifiedCompleteAt 9 nine_children 286860 302317 :=
  v1_certified_complete_at.1

theorem v1CertifiedCompleteAtTen : V1CertifiedCompleteAt 10 ten_children 305452 322123 :=
  v1_certified_complete_at.2

theorem v1CertifiedCompleteRunNine : V1CertifiedCompleteRun 9 nine_children 286860 302317 :=
  v1_certified_complete_run.1

theorem v1CertifiedCompleteRunTen : V1CertifiedCompleteRun 10 ten_children 305452 322123 :=
  v1_certified_complete_run.2

end ProtogaLattice.Tests.TwoSlotCertificateRun

#audit_axioms ProtogaLattice.Tests.TwoSlotCertificateRun.v1Columns
#audit_axioms ProtogaLattice.Tests.TwoSlotCertificateRun.v1Compilers_code
#audit_axioms ProtogaLattice.Tests.TwoSlotCertificateRun.v1Compilers_degree
#audit_axioms ProtogaLattice.Tests.TwoSlotCertificateRun.v1Compilers_freshLeaves
#audit_axioms ProtogaLattice.Tests.TwoSlotCertificateRun.v1Compilers_accLeaves
#audit_axioms ProtogaLattice.Tests.TwoSlotCertificateRun.v1Compilers_width
#audit_axioms ProtogaLattice.Tests.TwoSlotCertificateRun.v1Compilers_certBound
#audit_axioms ProtogaLattice.Tests.TwoSlotCertificateRun.v1_certAccepts_steps_le
#audit_axioms ProtogaLattice.Tests.TwoSlotCertificateRun.v1_certified_complete_at
#audit_axioms ProtogaLattice.Tests.TwoSlotCertificateRun.v1CertRun_lt_modulus
#audit_axioms ProtogaLattice.Tests.TwoSlotCertificateRun.v1_certified_complete_run
#audit_axioms ProtogaLattice.Tests.TwoSlotCertificateRun.v1CertifiedCompleteAtNine
#audit_axioms ProtogaLattice.Tests.TwoSlotCertificateRun.v1CertifiedCompleteAtTen
#audit_axioms ProtogaLattice.Tests.TwoSlotCertificateRun.v1CertifiedCompleteRunNine
#audit_axioms ProtogaLattice.Tests.TwoSlotCertificateRun.v1CertifiedCompleteRunTen
