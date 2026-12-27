import ProtogaLattice.Proofs.IVC.Scheme.TwoSlotRComplete
import ProtogaLattice.Proofs.IVC.Scheme.TwoSlotRBridge
import tests.V1R.TwoSlotRSteps

/-!
# Deployed variant R at its sizes: completeness, the final verifier's calls and the bridge

Decision record: `paper/decisions/DR-041-refresh-certificate.md`, section 7 (variant R). Roadmap
of variant R, unit U10. Each `def … : Prop` states one claim, and the `theorem` after it proves
it from the library.

Two permutations appear in variant R. The step circuits, the state hash and the pending,
accumulator and export digests use DR-008's fixed Poseidon2 sponge. The certificates'
transcript and trees call a permutation `O`. The deployed refresh circuit computes Poseidon2, so
every statement here about the deployed scheme has `O = Duplex.poseidonZ Q`: nothing here is
about the deployed scheme on a random permutation.

* `rFinalCalls_deployed`, `rClaimCalls`: the deployed final verifier's call bound is
  129,152,006, on every claim.
* `rScheme_run`: both final verifiers accept the honest prover on a function `O`, at any number
  of children whose honest bound fits its digits, for any updates of the side state whose step
  circuits are complete with `Certified O`.
* `rWordElements`: the two deciders' witnesses are 285,212,672 field elements.
* `V1RComplete`: **completeness of deployed variant R with 9 children on Poseidon2**, with the
  final verifier's calls.
* `V1RBridge`: **the certificate-checking final verifier on the deployed scheme at Poseidon2**:
  what it accepts, and that it accepts the honest prover's claim with the honest certificates.
-/

namespace ProtogaLattice.Tests.TwoSlotRRun

open ProtogaLattice.Math ProtogaLattice.Protocols ProtogaLattice.Protocols.IVC
  ProtogaLattice.Protocols.TwoSlot ProtogaLattice.Protocols.HashAccumulation
  ProtogaLattice.Protocols.HashAccumulation.CompiledStep ProtogaLattice.RoK
  ProtogaLattice.Exec ProtogaLattice.Exec.IVC
  ProtogaLattice.Exec.IVC.LaneTwoSlotIVC ProtogaLattice.Exec.Circuit
  ProtogaLattice.Exec.Circuit.TwoSlotStep ProtogaLattice.Tests.TwoSlotClosed
  ProtogaLattice.Tests.AccumulationCompiledV1 ProtogaLattice.Tests.CertTagsR
  ProtogaLattice.Tests.AccumulationCompiledR
  ProtogaLattice.Tests.AccumulationStepR ProtogaLattice.Tests.AccVerifierR
  ProtogaLattice.Tests.RStepCount ProtogaLattice.Tests.TwoSlotRInstance
  ProtogaLattice.Tests.TwoSlotRSteps
open ProtogaLattice.Params.TwoSlot (limit digitRange)

attribute [local instance] fact_nonSquare_v1 fact_towerNonSquare_v1 fact_five_lt_v1

attribute [local instance high] neZero_64

local notation "Q" => Params.v1Modulus

section Run

variable (children : ℕ) (hK : children + 1 < 2 ^ 32) (params : List ℕ) (seed : List UInt8)
  (circuits : Slots (LaneStepCircuit Q 64 6 20 21 4)) (B : Block Q 4) (T : V1Tags)
  (Ms : CircuitKind → SideGadget) (lays : Slots (LaneLayoutC 21 (2 ^ 20) 64))
  (words : Slots (List ℕ))

local notation "𝐒" => rSteps children hK params seed circuits B T Ms lays words
local notation "𝐑" => rScheme children hK params seed circuits B T Ms lays words

/-- **The deployed final verifier's call bound at variant R's sizes is 129,152,006**, for any
updates of the side state: one certificate and one decider a kind. -/
theorem rFinalCalls_deployed : (𝐑).finalCalls 12 = 129152006 := by
  show ((rCompiled (rSystems children hK params seed circuits B T Ms lays words .light)
      T).verifyCalls 12 + (rCompiled (rSystems children hK params seed circuits B T Ms lays
        words .light) T).decideCalls 12) +
    ((rCompiled (rSystems children hK params seed circuits B T Ms lays words .refresh)
      T).verifyCalls 12 + (rCompiled (rSystems children hK params seed circuits B T Ms lays
        words .refresh) T).decideCalls 12) = 129152006
  rw [(rFinalCalls _ T).1, (rFinalCalls _ T).1]

/-- On every claim, of any number of steps, the deployed final verifier calls the permutation at
most 129,152,006 times. -/
theorem rClaimCalls
    (claim : Claim (𝐑).types (Slots (𝐒).shape.AccWitness × (𝐑).Final)) :
    ((𝐑).claimCheckM (rt := 12) claim).QueryBound 129152006 :=
  rFinalCalls_deployed children hK params seed circuits B T Ms lays words ▸
    (𝐑).claimCheckM_queryBound (by norm_num) (fun _ => by show 0 < 4; norm_num)
      (fun _ => by show 0 < 164; norm_num) claim

set_option maxRecDepth 100000 in
/-- v1's field, challenge set and bounds meet `r_complete`'s hypotheses at variant R's sizes, on
every function `O`, for any number of children whose honest bound fits its digits and step
circuits that are complete with `Certified O`. -/
theorem rScheme_run (fits : limit children Params.TwoSlot.cap ≤ digitRange children)
    (O : Block (ZMod Q) 12 4 → Block (ZMod Q) 12 4) (lat : ∀ kind, (𝐒).Layout kind)
    (lay : ∀ kind, (𝐑).Layout kind)
    (hlay : ∀ kind, (𝐑).StepComplete kind (lay kind) ((𝐑).Certified O))
    (z0 : (𝐒).shape.State) (ωs : List (𝐒).shape.Witness)
    (valid : (𝐑).ScheduledRun base z0 ωs) (short : ωs.length < Q) :
    (𝐑).RAccepts O ⟨ωs.length, z0, ωs.foldl (𝐑).scheme.step z0,
        (𝐑).prove ((𝐒).prover lat) ((𝐑).certifier O rStepCode) lay O z0 ωs⟩ ∧
      ∀ bound : CircuitKind → ℕ,
        (∀ kind, refreshCount (𝐒).cap kind (ωs.length - 1) ≤ bound kind) →
        (𝐑).IdealAccepts O bound ⟨ωs.length, z0, ωs.foldl (𝐑).scheme.step z0,
          (𝐑).proveIdeal ((𝐒).prover lat) ((𝐑).certifier O rStepCode) lay O z0 ωs⟩ := by
  have hq : Q ≤ 2 ^ 64 := by norm_num [Params.v1Modulus]
  have h5 : 5 ≤ Q := by norm_num [Params.v1Modulus]
  have hC : ∀ x ∈ negaChallenges Q 64 2, x ∈ Params.nega64ChallengeSet.C := fun x hx => by
    rw [Params.nega64ChallengeSet_C]
    exact hx
  have hT : Params.nega64ChallengeSet.T * ((𝐒).b - 1) ≤ Params.TwoSlot.expansion := by
    rw [Params.nega64ChallengeSet_T]
    exact le_refl 128
  have hdeg : ∀ kind, ((𝐒).cs kind).toSystem.degree ≤ ((𝐑).steps kind).step.degree :=
    fun kind => (rSystems_degree children hK params seed circuits B T Ms lays words kind).2
  exact ⟨(𝐑).r_complete hq h5 le_rfl (le_refl 2) Params.nega64ChallengeSet hC hT le_rfl fits
      lat lay hlay (rSteps_compiles children hK params seed circuits B T Ms lays words)
      rStepCode (fun _ => rfl) hdeg (fun kind => rCompiled_freshLeaves _ (rKindTags T kind))
      (fun kind => rCompiled_accLeaves _ (rKindTags T kind)) (fun _ => rfl) z0 ωs valid short,
    fun bound hbound => (𝐑).ideal_complete hq h5 le_rfl (le_refl 2) Params.nega64ChallengeSet hC
      hT le_rfl fits lat lay hlay
      (rSteps_compiles children hK params seed circuits B T Ms lays words)
      rStepCode (fun _ => rfl) hdeg (fun kind => rCompiled_freshLeaves _ (rKindTags T kind))
      (fun kind => rCompiled_accLeaves _ (rKindTags T kind)) (fun _ => rfl) z0 ωs valid short bound hbound⟩

end Run

/-! ## The claims with 9 children -/

/-- **The deciders' witnesses in a deployed final proof are 285,212,672 field elements.** A
kind's decider reads an accumulator's witness (`VariantR.Word`): a word on `{0,1}^25` and a
message of `2^21` entries, each an element of `RField` of 4 coordinates, so 142,606,336 field
elements a kind. The count is of that type alone: the final proof also holds both lattice
witnesses, at most one tail certificate a kind and the pending public inputs. None of them
grows with the number of steps. -/
theorem rWordElements :
    (2 ^ 25 + 2 ^ 21) * 4 = 142606336 ∧ 2 * ((2 ^ 25 + 2 ^ 21) * 4) = 285212672 := by
  norm_num

/-- The statement of `V1RComplete` at a parameter list, a seed and any five tags. -/
def V1RCompleteAt (params : List ℕ) (seed : List UInt8) (T : V1Tags) : Prop :=
  ∀ (circuits : Slots (LaneStepCircuit Q 64 6 20 21 4))
    (B : Block Q 4) (spans : List Span) (words : Slots (List ℕ)),
    RStepFits 120278 126071 B spans →
    let X := rSteps 9 nine_children params seed circuits B T
      (rSideGadgets 9 params seed circuits B T) (rLays spans) words
    let R := rScheme 9 nine_children params seed circuits B T
      (rSideGadgets 9 params seed circuits B T) (rLays spans) words
    let lay := rDeployedLayout 9 nine_children params seed circuits B T (rLays spans) words
    (∀ (lat : ∀ kind, X.Layout kind) (z0 : X.shape.State) (ωs : List X.shape.Witness),
      R.ScheduledRun base z0 ωs → ωs.length < Q →
      R.RAccepts (Duplex.poseidonZ Q) ⟨ωs.length, z0, ωs.foldl R.scheme.step z0,
        R.prove (X.prover lat) (R.certifier (Duplex.poseidonZ Q) rStepCode) lay
          (Duplex.poseidonZ Q) z0 ωs⟩) ∧
      ∀ claim : Claim R.types (Slots X.shape.AccWitness × R.Final),
        (R.claimCheckM (rt := 12) claim).QueryBound 129152006

theorem v1RCompleteAt (params : List ℕ) (seed : List UInt8) (T : V1Tags) :
    V1RCompleteAt params seed T := fun circuits B spans words fits =>
  ⟨fun lat z0 ωs valid short =>
      (rScheme_run 9 nine_children params seed circuits B T _ (rLays spans) words
        Params.TwoSlot.fits_nine (Duplex.poseidonZ Q) lat _
        (rDeployedCompleteAt params seed T circuits B spans words fits) z0 ωs valid short).1,
    rClaimCalls 9 nine_children params seed circuits B T _ (rLays spans) words⟩

/-- **Completeness of deployed variant R with 9 children on Poseidon2.** The instance is rank 17, a
key of `2^20` ring elements, `2^26` rows, `2^21` columns, a cap of 64 and certificates of
`rCompiled` over `RField`; the step circuits are the deployed ones, whose refresh circuit verifies a
certificate on Poseidon2. Take any base list and seed, at the deployed words and tags (`rWords`,
`rCertTags`), and a block that fits with its spans from row 1,374,051 and column 1,445,848.

* For every run on the schedule of fewer than `q` steps, the deployed final verifier on Poseidon2
  accepts the honest prover's claim. The honest prover's certificates are those of the compiled
  step's completeness, chosen among the accepted ones that exist (`VariantR.certifier`), and the
  certificate that the refresh circuit holds at the base step is `rDefaultCert`. No hypothesis is
  left on a step circuit, a fold, a certificate or a system's degree.
* On every claim, of any number of steps, the final verifier's certificate checks call the
  certificates' permutation at most 129,152,006 times. This is not the whole verifier: its
  calls of the fixed sponge and the size of the whole final proof are `V1RVerifierCalls` and
  `V1RProofSize` (`tests.V1R.TwoSlotRVerifier`). The deciders' witnesses alone are 285,212,672
  field elements (`rWordElements`).

The permutation of the certificates is Poseidon2 here, the one of the step circuits: this is
not a statement on a random permutation.

The binder `circuits` is not read: the instance is the same at any two values of it
(`rSteps_circuits`). -/
def V1RComplete : Prop :=
  AtDeployed V1RCompleteAt

theorem v1RComplete : V1RComplete := fun _ _ =>
  v1RCompleteAt _ _ _

/-- The statement of `V1RBridge` at a parameter list, a seed and any five tags. -/
def V1RBridgeAt (params : List ℕ) (seed : List UInt8) (T : V1Tags) : Prop :=
  ∀ (circuits : Slots (LaneStepCircuit Q 64 6 20 21 4))
    (B : Block Q 4) (spans : List Span) (words : Slots (List ℕ)),
    let X := rSteps 9 nine_children params seed circuits B T
      (rSideGadgets 9 params seed circuits B T) (rLays spans) words
    let R := rScheme 9 nine_children params seed circuits B T
      (rSideGadgets 9 params seed circuits B T) (rLays spans) words
    let lay := rDeployedLayout 9 nine_children params seed circuits B T (rLays spans) words
    (∀ (bound : CircuitKind → ℕ) (E : ∀ kind, List (R.Cert kind))
      (claim : Claim R.types (Slots X.shape.AccWitness × R.Final)),
      R.IdealAccepts (Duplex.poseidonZ Q) bound (R.withExports E claim) ↔
        R.RAccepts (Duplex.poseidonZ Q) claim ∧ ∀ p, claim.proof = some p →
          (∀ kind, (E kind).length ≤ bound kind) ∧
            (∀ kind, ∀ C ∈ E kind, R.Verified (Duplex.poseidonZ Q) kind C) ∧
            ∀ kind, chainDigest (R.expHash kind) ((E kind).map R.stmt) =
              p.running.2.exp.get kind) ∧
      (RStepFits 120278 126071 B spans →
        ∀ (lat : ∀ kind, X.Layout kind) (z0 : X.shape.State) (ωs : List X.shape.Witness),
          R.ScheduledRun base z0 ωs → ωs.length < Q →
          ∀ bound : CircuitKind → ℕ,
            (∀ kind, refreshCount 64 kind (ωs.length - 1) ≤ bound kind) →
            R.IdealAccepts (Duplex.poseidonZ Q) bound ⟨ωs.length, z0,
              ωs.foldl R.scheme.step z0,
              R.proveIdeal (X.prover lat) (R.certifier (Duplex.poseidonZ Q) rStepCode) lay
                (Duplex.poseidonZ Q) z0 ωs⟩)

theorem v1RBridgeAt (params : List ℕ) (seed : List UInt8) (T : V1Tags) :
    V1RBridgeAt params seed T := fun circuits B spans words =>
  ⟨fun bound E claim => VariantR.idealAccepts_withExports_iff _ (Duplex.poseidonZ Q) bound E
      claim,
    fun fits lat z0 ωs valid short bound hbound =>
      (rScheme_run 9 nine_children params seed circuits B T _ (rLays spans) words
        Params.TwoSlot.fits_nine (Duplex.poseidonZ Q) lat _
        (rDeployedCompleteAt params seed T circuits B spans words fits) z0 ωs valid short).2
        bound hbound⟩

/-- **The certificate-checking final verifier on the deployed scheme with 9 children, at
Poseidon2.** The verifier `VariantR.IdealAccepts` reads, beside a deployed final proof, the
certificates of the refresh steps in full. On the deployed step circuits and with Poseidon2 as
the certificates' permutation:

* it accepts a deployed claim with certificates `E` exactly when the deployed final verifier
  accepts the claim and, for a claim with a proof, each kind has at most its bound of
  certificates, the compiled verifier of its kind accepts each on Poseidon2, and their
  statements open the kind's export digest in the last running instance. This unfolds the two
  verifiers' definitions: it holds with any function in the place of Poseidon2 and for any step
  circuits (`VariantR.idealAccepts_withExports_iff`);
* for a block that fits, it accepts the honest prover's claim of every run on the schedule of fewer
  than `q` steps with the honest certificates, at every bound that is at least each kind's number of
  refresh folds among the run's `n − 1` folds.

Scope. The certificates' permutation is Poseidon2, the one that the deployed refresh circuit
computes. A deployed refresh circuit shows a certificate that verifies on Poseidon2; with a
random permutation in its place that certificate is not shown to verify, so this is not the
event of the ideal scheme's soundness theorem and gives no bound for the deployed scheme.

The binder `circuits` is not read: the instance is the same at any two values of it
(`rSteps_circuits`). -/
def V1RBridge : Prop :=
  AtDeployed V1RBridgeAt

theorem v1RBridge : V1RBridge := fun _ _ =>
  v1RBridgeAt _ _ _

end ProtogaLattice.Tests.TwoSlotRRun

#audit_axioms ProtogaLattice.Tests.TwoSlotRRun.rFinalCalls_deployed
#audit_axioms ProtogaLattice.Tests.TwoSlotRRun.rClaimCalls
#audit_axioms ProtogaLattice.Tests.TwoSlotRRun.rScheme_run
#audit_axioms ProtogaLattice.Tests.TwoSlotRRun.rWordElements
#audit_axioms ProtogaLattice.Tests.TwoSlotRRun.v1RCompleteAt
#audit_axioms ProtogaLattice.Tests.TwoSlotRRun.v1RComplete
#audit_axioms ProtogaLattice.Tests.TwoSlotRRun.v1RBridgeAt
#audit_axioms ProtogaLattice.Tests.TwoSlotRRun.v1RBridge
