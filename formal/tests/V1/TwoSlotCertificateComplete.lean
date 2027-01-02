import ProtogaLattice.Proofs.IVC.Scheme.TwoSlotCertificateComplete
import tests.V1.AccumulationJoin
import tests.V1.TwoSlotClosed
import tests.Meta.AxiomAudit

/-!
# Completeness of the certificate log at v1, for any number of columns from `2^19`

Decision record: `paper/decisions/DR-041-refresh-certificate.md`, section 1 (the pending set),
"Variant L" and "Parameters at v1". `certified_complete` on the two step circuits of `v1Steps`
with their span layouts, for a column exponent `ℓz ≥ 19` and any compiled steps on the kinds'
systems whose step degree is at least `7`. Each `def … : Prop` states one claim, and the
`theorem` after it proves it from the library.

* `eight_lt_of_nineteen_le`: `2^ℓz` columns hold the constant and the `2 · 4` public columns.
* `v1StepSystem_degree_le_step`: each kind's system has degree at most `7`
  (`v1StepSystemDegree`), so at most the degree of a compiled step of degree at least `7`.
* `v1_stepKinds`: at v1's cap of `64` the first `66` steps are `65` light ones and one refresh
  one, so the first light certificate of width `65` is full after `65` steps.
* `V1CertifiedComplete`: for every block that fits with its spans, every valid run of fewer than
  `q` steps and every permutation, the honest prover's claim with an honest log, `fresh.width`
  steps of a kind a certificate, is accepted by the final verifier of variant L.
-/

namespace ProtogaLattice.Tests.TwoSlotCertificateComplete

open ProtogaLattice.Math ProtogaLattice.Protocols ProtogaLattice.Protocols.IVC
  ProtogaLattice.Protocols.TwoSlot ProtogaLattice.Protocols.HashAccumulation
  ProtogaLattice.Protocols.HashAccumulation.CompiledStep ProtogaLattice.RoK
  ProtogaLattice.Exec ProtogaLattice.Exec.IVC ProtogaLattice.Exec.IVC.LaneTwoSlotIVC
  ProtogaLattice.Exec.Circuit ProtogaLattice.Exec.Circuit.TwoSlotStep
  ProtogaLattice.Tests.TwoSlotIVC ProtogaLattice.Tests.TwoSlotClosed
  ProtogaLattice.Tests.AccumulationJoin
open ProtogaLattice.Params.TwoSlot (limit digitRange)

attribute [local instance] fact_nonSquare_v1

local notation "Q" => Params.v1Modulus

theorem eight_lt_of_nineteen_le {ℓz : ℕ} (h19 : 19 ≤ ℓz) : 4 + 4 < 2 ^ ℓz :=
  lt_of_lt_of_le (by norm_num) (Nat.pow_le_pow_right (by norm_num) h19)

/-- **The degree hypothesis of `certified_complete` at v1.** For each kind, at any number of
columns and of children, the system of the kind's step circuit has degree at most that of any
compiled step of degree at least `7`. -/
theorem v1StepSystem_degree_le_step {ℓz : ℕ} (h8 : 4 + 4 < 2 ^ ℓz) (children : ℕ)
    (hK : children + 1 < 2 ^ 32) (seed : List UInt8)
    (circuits : Slots (LaneStepCircuit Q 64 6 19 ℓz 4)) (B : Block Q 4)
    (lays : Slots (LaneLayoutC ℓz (2 ^ 19) 64)) (words : Slots (List ℕ))
    {K : Type} [Field K] [Algebra (ZMod Q) K] {cp ν lam l₂ sp tq ρ : ℕ}
    (Zs : (v1Steps h8 children hK seed circuits B lays words).StepCompilers K cp ν lam l₂ sp tq ρ)
    (hd : ∀ kind, 7 ≤ (Zs kind).step.degree) (kind : CircuitKind) :
    ((v1Steps h8 children hK seed circuits B lays words).cs kind).toSystem.degree ≤
      (Zs kind).step.degree :=
  (v1StepSystemDegree children hK h8 seed circuits B lays words kind).2.trans (hd kind)

/-- At a cap of `64` the first `66` steps are `65` light ones and the first refresh one. -/
theorem v1_stepKinds : kindCount 64 .light 66 = 65 ∧ kindCount 64 .refresh 66 = 1 := by
  decide

/-- **Completeness of the final verifier of variant L at v1** with `children` children, for a
column exponent `ℓz ≥ 19`, on the span layouts from column 124,701 for the light kind and
`firstCol` for the refresh kind. Take a block that fits with its spans, compiled steps on the
kinds' systems of step degree at least `7` whose codes extend one base code, trees of at least
`2^ν` leaves and a positive width. For every valid run of fewer than `q` steps and every
function `O` on the sponge's states there is a log that is the honest prover's for the run, each
kind's chain has `⌈n_kind / fresh.width⌉` certificates, and the final verifier of variant L
accepts the honest prover's claim with it at every bound that is at least `certBound`. No
hypothesis is left on either step circuit, either fold or the degree of either system. -/
def V1CertifiedComplete (children : ℕ) (hK : children + 1 < 2 ^ 32) (firstRow firstCol : ℕ) :
    Prop :=
  ∀ {ℓz : ℕ} (h19 : 19 ≤ ℓz) (seed : List UInt8)
    (circuits : Slots (LaneStepCircuit Q 64 6 19 ℓz 4)) (B : Block Q 4) (spans : List Span)
    (words : Slots (List ℕ)), V1StepFits firstRow firstCol ℓz B spans →
    let h8 := eight_lt_of_nineteen_le h19
    let X := v1Steps h8 children hK seed circuits B (stepSpanLays ℓz firstCol spans) words
    let lay := v1StepLayout h8 children hK seed circuits B (stepSpanLays ℓz firstCol spans) words
    ∀ {K : Type} [Field K] [Algebra (ZMod Q) K] [DecidableEq K] [Fintype K]
      {rt cp ν lam l₂ sp tq ρ : ℕ} (Zs : X.StepCompilers K cp ν lam l₂ sp tq ρ)
      (O : Block (ZMod Q) rt cp → Block (ZMod Q) rt cp)
      (C₀ : Code.LinearCode (ZMod Q) (2 ^ ℓz) (2 ^ ν)),
      X.Compiles Zs → (∀ kind, (Zs kind).step.code = (C₀.extend K).onCube) →
      (∀ kind, 7 ≤ (Zs kind).step.degree) →
      (∀ kind, 2 ^ ν ≤ (Zs kind).fresh.arity ^ (Zs kind).freshHeight) →
      (∀ kind, 2 ^ ν ≤ (Zs kind).acc.arity ^ (Zs kind).accHeight) →
      (∀ kind, 0 < (Zs kind).fresh.width) →
      ∀ (z0 : Fin 4 → Fin Q) (ωs : List (Fin X.ww → Fin Q)), X.scheme.ValidRun z0 ωs →
        ωs.length < Q →
        ∃ log : X.CertLog Zs, log.Honest O C₀ (X.honestRun lay z0 ωs) ∧
          (∀ kind, (log.chains kind).certs.length =
            certCount (Zs kind).fresh.width (kindCount 64 kind ωs.length)) ∧
          ∀ bound, X.certBound Zs ωs.length ≤ bound →
            X.CertAccepts Zs O bound ⟨ωs.length, z0, ωs.foldl X.scheme.step z0,
              ((X.prover lay).prove X.config z0 ωs).map fun p =>
                ⟨p.running, p.fresh, p.proof, p.decider, log⟩⟩

set_option maxRecDepth 100000 in
/-- v1's field, challenge set and bounds meet `certified_complete`'s hypotheses at any number of
children whose honest bound fits its digits and whose step circuits are complete. -/
theorem v1_certified_complete {ℓz : ℕ} (h8 : 4 + 4 < 2 ^ ℓz) (children : ℕ)
    (hK : children + 1 < 2 ^ 32) (fits : limit children Params.TwoSlot.cap ≤ digitRange children)
    (seed : List UInt8) (circuits : Slots (LaneStepCircuit Q 64 6 19 ℓz 4)) (B : Block Q 4)
    (lays : Slots (LaneLayoutC ℓz (2 ^ 19) 64)) (words : Slots (List ℕ))
    (hlay : ∀ kind, (v1Steps h8 children hK seed circuits B lays words).StepComplete kind
      (v1StepLayout h8 children hK seed circuits B lays words kind))
    {K : Type} [Field K] [Algebra (ZMod Q) K] [DecidableEq K] [Fintype K]
    {rt cp ν lam l₂ sp tq ρ : ℕ}
    (Zs : (v1Steps h8 children hK seed circuits B lays words).StepCompilers K cp ν lam l₂ sp tq ρ)
    (O : Block (ZMod Q) rt cp → Block (ZMod Q) rt cp)
    (C₀ : Code.LinearCode (ZMod Q) (2 ^ ℓz) (2 ^ ν))
    (hsys : (v1Steps h8 children hK seed circuits B lays words).Compiles Zs)
    (hcode : ∀ kind, (Zs kind).step.code = (C₀.extend K).onCube)
    (hd : ∀ kind, 7 ≤ (Zs kind).step.degree)
    (hnF : ∀ kind, 2 ^ ν ≤ (Zs kind).fresh.arity ^ (Zs kind).freshHeight)
    (hnA : ∀ kind, 2 ^ ν ≤ (Zs kind).acc.arity ^ (Zs kind).accHeight)
    (hwidth : ∀ kind, 0 < (Zs kind).fresh.width) (z0 : Fin 4 → Fin Q)
    (ωs : List (Fin (v1Steps h8 children hK seed circuits B lays words).ww → Fin Q))
    (valid : (v1Steps h8 children hK seed circuits B lays words).scheme.ValidRun z0 ωs)
    (short : ωs.length < Q) :
    ∃ log : (v1Steps h8 children hK seed circuits B lays words).CertLog Zs,
      log.Honest O C₀ ((v1Steps h8 children hK seed circuits B lays words).honestRun
        (v1StepLayout h8 children hK seed circuits B lays words) z0 ωs) ∧
      (∀ kind, (log.chains kind).certs.length =
        certCount (Zs kind).fresh.width (kindCount 64 kind ωs.length)) ∧
      ∀ bound, (v1Steps h8 children hK seed circuits B lays words).certBound Zs ωs.length ≤
          bound →
        (v1Steps h8 children hK seed circuits B lays words).CertAccepts Zs O bound
          ⟨ωs.length, z0,
            ωs.foldl (v1Steps h8 children hK seed circuits B lays words).scheme.step z0,
            (((v1Steps h8 children hK seed circuits B lays words).prover
              (v1StepLayout h8 children hK seed circuits B lays words)).prove
                (v1Steps h8 children hK seed circuits B lays words).config z0 ωs).map fun p =>
              ⟨p.running, p.fresh, p.proof, p.decider, log⟩⟩ := by
  have hq : Q ≤ 2 ^ 64 := by norm_num [Params.v1Modulus]
  have h5 : 5 ≤ Q := by norm_num [Params.v1Modulus]
  have hC : ∀ x ∈ negaChallenges Q 64 2, x ∈ Params.nega64ChallengeSet.C := fun x hx => by
    rw [Params.nega64ChallengeSet_C]
    exact hx
  have hT : Params.nega64ChallengeSet.T *
      ((v1Steps h8 children hK seed circuits B lays words).b - 1) ≤
        Params.TwoSlot.expansion := by
    rw [Params.nega64ChallengeSet_T]
    exact le_refl 128
  exact (v1Steps h8 children hK seed circuits B lays words).certified_complete hq h5 le_rfl
    (le_refl 2) Params.nega64ChallengeSet hC hT le_rfl fits
    (v1StepLayout h8 children hK seed circuits B lays words) hlay hsys C₀ hcode
    (v1StepSystem_degree_le_step h8 children hK seed circuits B lays words Zs hd) hnF hnA hwidth
    z0 ωs valid short

theorem v1CertifiedComplete :
    V1CertifiedComplete 9 nine_children 286860 302317 ∧
      V1CertifiedComplete 10 ten_children 305452 322123 :=
  ⟨fun h19 seed circuits B spans words fits _ _ _ _ _ _ _ _ _ _ _ _ _ Zs O C₀ hsys hcode hd hnF
      hnA hwidth z0 ωs valid short =>
      v1_certified_complete _ 9 nine_children Params.TwoSlot.fits_nine seed circuits B _ words
        (v1TwoSlotStepsComplete.1 (eight_lt_of_nineteen_le h19) seed circuits B spans words fits)
        Zs O C₀ hsys hcode hd hnF hnA hwidth z0 ωs valid short,
    fun h19 seed circuits B spans words fits _ _ _ _ _ _ _ _ _ _ _ _ _ Zs O C₀ hsys hcode hd hnF
      hnA hwidth z0 ωs valid short =>
      v1_certified_complete _ 10 ten_children Params.TwoSlot.fits_ten seed circuits B _ words
        (v1TwoSlotStepsComplete.2 (eight_lt_of_nineteen_le h19) seed circuits B spans words fits)
        Zs O C₀ hsys hcode hd hnF hnA hwidth z0 ωs valid short⟩

end ProtogaLattice.Tests.TwoSlotCertificateComplete

#audit_axioms ProtogaLattice.Tests.TwoSlotCertificateComplete.eight_lt_of_nineteen_le
#audit_axioms ProtogaLattice.Tests.TwoSlotCertificateComplete.v1StepSystem_degree_le_step
#audit_axioms ProtogaLattice.Tests.TwoSlotCertificateComplete.v1_stepKinds
#audit_axioms ProtogaLattice.Tests.TwoSlotCertificateComplete.v1_certified_complete
#audit_axioms ProtogaLattice.Tests.TwoSlotCertificateComplete.v1CertifiedComplete
