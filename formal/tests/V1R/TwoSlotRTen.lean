import tests.V1R.RStepCountTen
import tests.V1R.TwoSlotRNonVacuity

/-!
# Deployed variant R with 10 children: the step circuits, completeness and the bridge

Decision record: `paper/decisions/DR-041-refresh-certificate.md`, section 7 (variant R). The
claims of `tests.V1R.TwoSlotRSteps`, `tests.V1R.TwoSlotRRun` and `tests.V1R.TwoSlotRNonVacuity`
at 10 children a refresh, the other supported count (`Params.TwoSlot.fits_ten`). Each
`def … : Prop` states one claim, and the `theorem` after it proves it from the library. The
sizes are those of `tests.V1R.RStepCountTen`, closed arithmetic on the library's counts.

Two permutations appear in variant R. The step circuits, the state hash and the pending,
accumulator and export digests use DR-008's fixed Poseidon2 sponge. The certificates'
transcript and trees call a permutation `O`. The deployed refresh circuit computes Poseidon2, so
every statement here about the deployed scheme has `O = Duplex.poseidonZ Q`: nothing here is
about the deployed scheme on a random permutation.

What the tenth child changes is the refresh circuit alone: 19,806 more columns and 18,592 more
rows (`rTen_growth`). The light circuit, the compiled steps, the final verifier's 129,152,006
calls and the deciders' witnesses do not read the number of children.

* `rDeployed_refresh_ten`: the deployed refresh circuit with 10 children ends at column
  1,465,645 with 1,392,635 rows.
* `rTen_growth`: the first block row and column with 10 children, 1,392,643 and 1,465,654, and
  their distance from those with 9 children.
* `rLaysTen`, `rStepFits_chain_ten`: the span layouts, and the reference block fits, taking
  939,031 of the key's `2^20` ring elements.
* `RDeployedSoundTen`, `RDeployedCompleteTen`: **with 10 children, each kind's deployed step
  circuit is sound and complete for its layout**, for every block that fits.
* `V1RCompleteTen`: **completeness of deployed variant R with 10 children on Poseidon2**, with
  the final verifier's calls.
* `V1RBridgeTen`: **the certificate-checking final verifier on the deployed scheme with 10
  children at Poseidon2**.
* `V1RCompleteNonVacuousTen`: the reference block fits, and for every `n < q` there is a valid
  run of `n` steps whose honest claim the deployed final verifier accepts on Poseidon2.
-/

namespace ProtogaLattice.Tests.TwoSlotRTen

open ProtogaLattice.Math ProtogaLattice.Protocols ProtogaLattice.Protocols.IVC
  ProtogaLattice.Protocols.TwoSlot ProtogaLattice.Protocols.HashAccumulation
  ProtogaLattice.Protocols.HashAccumulation.CompiledStep ProtogaLattice.RoK
  ProtogaLattice.Exec ProtogaLattice.Exec.IVC
  ProtogaLattice.Exec.IVC.LaneTwoSlotIVC ProtogaLattice.Exec.Circuit
  ProtogaLattice.Exec.Circuit.TwoSlotStep ProtogaLattice.Tests.TwoSlotClosed
  ProtogaLattice.Tests.AccumulationCompiledV1 ProtogaLattice.Tests.CertTagsR
  ProtogaLattice.Tests.AccumulationCompiledR
  ProtogaLattice.Tests.AccumulationStepR ProtogaLattice.Tests.AccVerifierR
  ProtogaLattice.Tests.RStepCount ProtogaLattice.Tests.RStepCountTen
  ProtogaLattice.Tests.TwoSlotRInstance ProtogaLattice.Tests.TwoSlotRSteps
  ProtogaLattice.Tests.TwoSlotRRun ProtogaLattice.Tests.TwoSlotRNonVacuity

attribute [local instance] fact_nonSquare_v1 fact_towerNonSquare_v1 fact_five_lt_v1

attribute [local instance high] neZero_64

local notation "Q" => Params.v1Modulus

/-! ## The sizes with 10 children -/

/-- The deployed refresh circuit's columns with 10 children end at 1,465,645, and it has
1,392,635 rows. -/
theorem rDeployed_refresh_ten (params : List ℕ) (seed : List UInt8)
    (circuits : Slots (LaneStepCircuit Q 64 6 20 21 4)) (B : Block Q 4) (T : V1Tags) :
    rEnd (rFolds 10 ten_children params seed circuits B .refresh)
        (rTags 10 params seed circuits B T)
        (rSideGadgets 10 params seed circuits B T .refresh) = 1465645 ∧
      (rRows (rFolds 10 ten_children params seed circuits B .refresh)
        (rTags 10 params seed circuits B T)
        (rSideGadgets 10 params seed circuits B T .refresh)).length = 1392635 :=
  rRefresh_end_ten (rTwoSlot 10 params seed circuits B) rColumns rfl ten_children cap_lt rfl rfl
    rfl (rCompiled_rSizes rBaseSystem T) _ _ Nat.one_pos (by norm_num)

/-- **The first block row and column of the deployed circuits with 10 children are 1,392,643 and
1,465,654**: the 8 link rows and the refresh circuit's 1,392,635 rows, and the constant's
column, the 8 public ones and the refresh circuit's 1,465,645. They are 18,592 rows and 19,806
columns past those with 9 children, 1,374,051 and 1,445,848, and the light kind's first block
column is 126,071 at both counts. -/
theorem rTen_growth :
    4 + 4 + 1392635 = 1392643 ∧ 1 + 4 + 4 + 1465645 = 1465654 ∧
      1374051 + 18592 = 1392643 ∧ 1445848 + 19806 = 1465654 ∧ 1 + 4 + 4 + 126062 = 126071 := by
  norm_num

/-- The span layouts of the deployed circuits with 10 children: the light kind's from column
126,071 and the refresh kind's from column 1,465,654. -/
def rLaysTen (spans : List Span) : Slots (LaneLayoutC 21 (2 ^ 20) 64) :=
  rSpanLays 126071 1465654 spans

/-- **The reference block fits the deployed refresh circuit with 10 children**, and so the light
one: a Poseidon2 hash chain of 150 own columns and 154 rows on `field` spans, from row 1,392,643
and column 1,465,654. With it the refresh circuit takes 939,031 of the key's `2^20` ring
elements, 12,689 more than with 9 children. -/
theorem rStepFits_chain_ten :
    RStepFits 1392643 1465654 chainApp.block chainApp.block.fields ∧
      spanElements 64 41 1465654 chainApp.block.fields = 939031 ∧
      926342 + 12689 = 939031 := by
  have hcount : spanLanes 41 chainApp.block.fields = 41 * 150 := by
    rw [spanLanes, Block.fields, chainApp_block_sized.1, List.count_replicate,
      List.count_replicate]
    decide
  unfold RStepFits spanElements
  rw [chainApp_block_sized.1, chainApp_block_sized.2, Block.length_fields,
    chainApp_block_sized.1, hcount]
  exact ⟨⟨by norm_num, by norm_num, rfl, by norm_num, chainApp.block.fitsSpans_fields⟩,
    by norm_num, by norm_num⟩

/-! ## The step circuits with 10 children -/

/-- The statement of `RDeployedSoundTen` at a parameter list, a seed and any five tags. -/
def RDeployedSoundTenAt (params : List ℕ) (seed : List UInt8) (T : V1Tags) : Prop :=
  ∀ (circuits : Slots (LaneStepCircuit Q 64 6 20 21 4))
    (B : Block Q 4) (lays : Slots (LaneLayoutC 21 (2 ^ 20) 64))
    (words : Slots (List ℕ)), 1392643 + B.rows.length ≤ 2 ^ 26 →
    ∀ kind, (rScheme 10 ten_children params seed circuits B T
        (rSideGadgets 10 params seed circuits B T) lays words).StepSound kind
      (rDeployedLayout 10 ten_children params seed circuits B T lays words kind)
      ((rScheme 10 ten_children params seed circuits B T
        (rSideGadgets 10 params seed circuits B T) lays words).Certified (Duplex.poseidonZ Q))

theorem rDeployedSoundTenAt (params : List ℕ) (seed : List UInt8) (T : V1Tags) :
    RDeployedSoundTenAt params seed T :=
  fun circuits B lays words hR kind =>
    rDeployed_sound 10 ten_children params seed circuits B T lays words
      (rDeployed_refresh_ten params seed circuits B T).2 (by norm_num) (by omega) kind

/-- **Both deployed step circuits of variant R with 10 children are sound for their layouts**,
under any lane layouts, for every block whose rows from row 1,392,643 end within `2^26`
(`VariantR.StepSound`): every assignment with the constant `1` in column `0` that satisfies a
kind's CCS reads as an input and output that the circuit binds, with an iteration `i` such that
`i + 1 < q`. Past the base step, `0 < i`, the schedule selects the circuit's kind and a refresh
circuit's exported statement has a certificate that the compiled verifier accepts on Poseidon2.
At the base step nothing is said of the exported statement.

The certificate is in the refresh circuit's witness, and the circuit shows that the compiled
verifier accepts it. That constrains the step instances it certifies only through the decider
that the final verifier runs on the last accumulator.

The binder `circuits` is not read: the instance is the same at any two values of it
(`rSteps_circuits`). -/
def RDeployedSoundTen : Prop :=
  AtDeployed RDeployedSoundTenAt

theorem rDeployedSoundTen : RDeployedSoundTen := fun _ _ =>
  rDeployedSoundTenAt _ _ _

/-- The statement of `RDeployedCompleteTen` at a parameter list, a seed and any five tags. -/
def RDeployedCompleteTenAt (params : List ℕ) (seed : List UInt8) (T : V1Tags) : Prop :=
  ∀ (circuits : Slots (LaneStepCircuit Q 64 6 20 21 4))
    (B : Block Q 4) (spans : List Span) (words : Slots (List ℕ)),
    RStepFits 1392643 1465654 B spans →
    ∀ kind, (rScheme 10 ten_children params seed circuits B T
        (rSideGadgets 10 params seed circuits B T) (rLaysTen spans) words).StepComplete kind
      (rDeployedLayout 10 ten_children params seed circuits B T (rLaysTen spans) words kind)
      ((rScheme 10 ten_children params seed circuits B T
        (rSideGadgets 10 params seed circuits B T) (rLaysTen spans) words).Certified
          (Duplex.poseidonZ Q))

theorem rDeployedCompleteTenAt (params : List ℕ) (seed : List UInt8) (T : V1Tags) :
    RDeployedCompleteTenAt params seed T :=
  fun circuits B spans words fits kind =>
    rDeployed_complete 10 ten_children params seed circuits B T
      (rDeployed_refresh_ten params seed circuits B T).2
      (rDeployed_refresh_ten params seed circuits B T).1 (by norm_num) (by norm_num) spans words
      fits kind

/-- **Both deployed step circuits of variant R with 10 children are complete for their
layouts**, on the span layouts `rLaysTen`, for every block that fits with its spans from row
1,392,643 and column 1,465,654: every input and output that a kind's circuit binds, with an
iteration `i` such that `i + 1 < q`, at the base step or at a step whose fold the schedule
selects with the circuit's kind, and for a refresh circuit past the base step with an exported
statement that has a certificate that the compiled verifier accepts on Poseidon2
(`VariantR.StepComplete`), is written as an assignment with `1` in column `0` that satisfies the
CCS and that the lane layout encodes.

The binder `circuits` is not read: the instance is the same at any two values of it
(`rSteps_circuits`). -/
def RDeployedCompleteTen : Prop :=
  AtDeployed RDeployedCompleteTenAt

theorem rDeployedCompleteTen : RDeployedCompleteTen := fun _ _ =>
  rDeployedCompleteTenAt _ _ _

/-! ## The claims with 10 children -/

/-- The statement of `V1RCompleteTen` at a parameter list, a seed and any five tags. -/
def V1RCompleteTenAt (params : List ℕ) (seed : List UInt8) (T : V1Tags) : Prop :=
  ∀ (circuits : Slots (LaneStepCircuit Q 64 6 20 21 4))
    (B : Block Q 4) (spans : List Span) (words : Slots (List ℕ)),
    RStepFits 1392643 1465654 B spans →
    let X := rSteps 10 ten_children params seed circuits B T
      (rSideGadgets 10 params seed circuits B T) (rLaysTen spans) words
    let R := rScheme 10 ten_children params seed circuits B T
      (rSideGadgets 10 params seed circuits B T) (rLaysTen spans) words
    let lay := rDeployedLayout 10 ten_children params seed circuits B T (rLaysTen spans) words
    (∀ (lat : ∀ kind, X.Layout kind) (z0 : X.shape.State) (ωs : List X.shape.Witness),
      R.scheme.ValidRun z0 ωs → ωs.length < Q →
      R.RAccepts (Duplex.poseidonZ Q) ⟨ωs.length, z0, ωs.foldl R.scheme.step z0,
        R.prove (X.prover lat) (R.certifier (Duplex.poseidonZ Q) rStepCode) lay
          (Duplex.poseidonZ Q) z0 ωs⟩) ∧
      ∀ claim : Claim R.types (Slots X.shape.AccWitness × R.Final),
        (R.claimCheckM (rt := 12) claim).QueryBound 129152006

theorem v1RCompleteTenAt (params : List ℕ) (seed : List UInt8) (T : V1Tags) :
    V1RCompleteTenAt params seed T := fun circuits B spans words fits =>
  ⟨fun lat z0 ωs valid short =>
      (rScheme_run 10 ten_children params seed circuits B T _ (rLaysTen spans) words
        Params.TwoSlot.fits_ten (Duplex.poseidonZ Q) lat _
        (rDeployedCompleteTenAt params seed T circuits B spans words fits) z0 ωs valid short).1,
    rClaimCalls 10 ten_children params seed circuits B T _ (rLaysTen spans) words⟩

/-- **Completeness of deployed variant R with 10 children on Poseidon2.** The instance is rank 17, a
key of `2^20` ring elements, `2^26` rows, `2^21` columns, a cap of 64 and certificates of
`rCompiled` over `RField`; the step circuits are the deployed ones, whose refresh circuit verifies a
certificate on Poseidon2. Take any base list and seed, at the deployed words and tags (`rWords`,
`rCertTags`), and a block that fits with its spans from row 1,392,643 and column 1,465,654.

* For every valid run of fewer than `q` steps, the deployed final verifier on Poseidon2 accepts
  the honest prover's claim. The honest prover's certificates are those of the compiled step's
  completeness, chosen among the accepted ones that exist (`VariantR.certifier`), and the
  certificate that the refresh circuit holds at the base step is `rDefaultCert`. No hypothesis
  is left on a step circuit, a fold, a certificate or a system's degree.
* On every claim, of any number of steps, the final verifier's certificate checks call the
  certificates' permutation at most 129,152,006 times, the bound with 9 children: the compiled
  steps do not read the number of children. This is not the whole verifier: its calls of the
  fixed sponge and the size of the whole final proof are `V1RVerifierCallsTen` and
  `V1RProofSizeTen` (`tests.V1R.TwoSlotRVerifier`). The deciders' witnesses alone are
  285,212,672 field elements (`rWordElements`).

The permutation of the certificates is Poseidon2 here, the one of the step circuits: this is
not a statement on a random permutation.

The binder `circuits` is not read: the instance is the same at any two values of it
(`rSteps_circuits`). -/
def V1RCompleteTen : Prop :=
  AtDeployed V1RCompleteTenAt

theorem v1RCompleteTen : V1RCompleteTen := fun _ _ =>
  v1RCompleteTenAt _ _ _

/-- The statement of `V1RBridgeTen` at a parameter list, a seed and any five tags. -/
def V1RBridgeTenAt (params : List ℕ) (seed : List UInt8) (T : V1Tags) : Prop :=
  ∀ (circuits : Slots (LaneStepCircuit Q 64 6 20 21 4))
    (B : Block Q 4) (spans : List Span) (words : Slots (List ℕ)),
    let X := rSteps 10 ten_children params seed circuits B T
      (rSideGadgets 10 params seed circuits B T) (rLaysTen spans) words
    let R := rScheme 10 ten_children params seed circuits B T
      (rSideGadgets 10 params seed circuits B T) (rLaysTen spans) words
    let lay := rDeployedLayout 10 ten_children params seed circuits B T (rLaysTen spans) words
    (∀ (bound : CircuitKind → ℕ) (E : ∀ kind, List (R.Cert kind))
      (claim : Claim R.types (Slots X.shape.AccWitness × R.Final)),
      R.IdealAccepts (Duplex.poseidonZ Q) bound (R.withExports E claim) ↔
        R.RAccepts (Duplex.poseidonZ Q) claim ∧ ∀ p, claim.proof = some p →
          (∀ kind, (E kind).length ≤ bound kind) ∧
            (∀ kind, ∀ C ∈ E kind, R.Verified (Duplex.poseidonZ Q) kind C) ∧
            ∀ kind, chainDigest (R.expHash kind) ((E kind).map R.stmt) =
              p.running.2.exp.get kind) ∧
      (RStepFits 1392643 1465654 B spans →
        ∀ (lat : ∀ kind, X.Layout kind) (z0 : X.shape.State) (ωs : List X.shape.Witness),
          R.scheme.ValidRun z0 ωs → ωs.length < Q →
          ∀ bound : CircuitKind → ℕ,
            (∀ kind, refreshCount 64 kind (ωs.length - 1) ≤ bound kind) →
            R.IdealAccepts (Duplex.poseidonZ Q) bound ⟨ωs.length, z0,
              ωs.foldl R.scheme.step z0,
              R.proveIdeal (X.prover lat) (R.certifier (Duplex.poseidonZ Q) rStepCode) lay
                (Duplex.poseidonZ Q) z0 ωs⟩)

theorem v1RBridgeTenAt (params : List ℕ) (seed : List UInt8) (T : V1Tags) :
    V1RBridgeTenAt params seed T := fun circuits B spans words =>
  ⟨fun bound E claim => VariantR.idealAccepts_withExports_iff _ (Duplex.poseidonZ Q) bound E
      claim,
    fun fits lat z0 ωs valid short bound hbound =>
      (rScheme_run 10 ten_children params seed circuits B T _ (rLaysTen spans) words
        Params.TwoSlot.fits_ten (Duplex.poseidonZ Q) lat _
        (rDeployedCompleteTenAt params seed T circuits B spans words fits) z0 ωs valid short).2
        bound hbound⟩

/-- **The certificate-checking final verifier on the deployed scheme with 10 children, at
Poseidon2.** The verifier `VariantR.IdealAccepts` reads, beside a deployed final proof, the
certificates of the refresh steps in full. On the deployed step circuits and with Poseidon2 as
the certificates' permutation:

* it accepts a deployed claim with certificates `E` exactly when the deployed final verifier
  accepts the claim and, for a claim with a proof, each kind has at most its bound of
  certificates, the compiled verifier of its kind accepts each on Poseidon2, and their
  statements open the kind's export digest in the last running instance. This unfolds the two
  verifiers' definitions: it holds with any function in the place of Poseidon2 and for any step
  circuits (`VariantR.idealAccepts_withExports_iff`);
* for a block that fits from row 1,392,643 and column 1,465,654, it accepts the honest prover's
  claim of every valid run of fewer than `q` steps with the honest certificates, at every bound
  that is at least each kind's number of refresh folds among the run's `n − 1` folds.

Scope. The certificates' permutation is Poseidon2, the one that the deployed refresh circuit
computes. A deployed refresh circuit shows a certificate that verifies on Poseidon2; with a
random permutation in its place that certificate is not shown to verify, so this is not the
event of the ideal scheme's soundness theorem and gives no bound for the deployed scheme.

The binder `circuits` is not read: the instance is the same at any two values of it
(`rSteps_circuits`). -/
def V1RBridgeTen : Prop :=
  AtDeployed V1RBridgeTenAt

theorem v1RBridgeTen : V1RBridgeTen := fun _ _ =>
  v1RBridgeTenAt _ _ _

/-- The statement of `V1RCompleteNonVacuousTen` at a parameter list, a seed and any five tags. -/
def V1RCompleteNonVacuousTenAt (params : List ℕ) (seed : List UInt8) (T : V1Tags) : Prop :=
  RStepFits 1392643 1465654 chainApp.block chainApp.block.fields ∧
    ∀ (circuits : Slots (LaneStepCircuit Q 64 6 20 21 4))
      (words : Slots (List ℕ)) (n : ℕ), n < Q →
      let X := rSteps 10 ten_children params seed circuits chainApp.block T
        (rSideGadgets 10 params seed circuits chainApp.block T)
        (rLaysTen chainApp.block.fields) words
      let R := rScheme 10 ten_children params seed circuits chainApp.block T
        (rSideGadgets 10 params seed circuits chainApp.block T)
        (rLaysTen chainApp.block.fields) words
      let lay := rDeployedLayout 10 ten_children params seed circuits chainApp.block T
        (rLaysTen chainApp.block.fields) words
      ∃ (z0 : X.shape.State) (ωs : List X.shape.Witness),
        ωs.length = n ∧ R.scheme.ValidRun z0 ωs ∧ ∀ lat : ∀ kind, X.Layout kind,
          R.RAccepts (Duplex.poseidonZ Q) ⟨ωs.length, z0, ωs.foldl R.scheme.step z0,
            R.prove (X.prover lat) (R.certifier (Duplex.poseidonZ Q) rStepCode) lay
              (Duplex.poseidonZ Q) z0 ωs⟩

theorem v1RCompleteNonVacuousTenAt (params : List ℕ) (seed : List UInt8) (T : V1Tags) :
    V1RCompleteNonVacuousTenAt params seed T := by
  refine ⟨rStepFits_chain_ten.1, fun circuits words n hn => ?_⟩
  obtain ⟨ωs, hlen, hrun⟩ := exists_validRun
    (rScheme 10 ten_children params seed circuits chainApp.block T
      (rSideGadgets 10 params seed circuits chainApp.block T) (rLaysTen chainApp.block.fields)
      words).scheme chainApp.witness (fun z => (chainApp.block_complete z).1) n fun _ => 0
  have h := fun lat => (v1RCompleteTenAt params seed T circuits chainApp.block chainApp.block.fields words
    rStepFits_chain_ten.1).1
    lat (fun _ => 0) ωs hrun
    (hlen ▸ hn)
  exact ⟨_, ωs, hlen, hrun, h⟩

/-- **The hypotheses of `V1RCompleteTen` hold together and its conclusion is not empty.** The
reference block fits on its `field` spans from row 1,392,643 and column 1,465,654, and for every
base list, seed, circuits and lane words, at the deployed words and tags (`rWords`, `rCertTags`),
and every `n < q`, the deployed final verifier of variant R with 10 children accepts on Poseidon2
the claim of the honest prover of `V1RCompleteTen` for a valid run of `n` steps, which the statement
names with its initial state and witnesses, on every choice of lattice layouts. A run of 66 steps
has one refresh fold (`refreshCount_r`).

The binder `circuits` is not read: the instance is the same at any two values of it
(`rSteps_circuits`). -/
def V1RCompleteNonVacuousTen : Prop :=
  AtDeployed V1RCompleteNonVacuousTenAt

theorem v1RCompleteNonVacuousTen : V1RCompleteNonVacuousTen := fun _ _ =>
  v1RCompleteNonVacuousTenAt _ _ _

end ProtogaLattice.Tests.TwoSlotRTen

#audit_axioms ProtogaLattice.Tests.TwoSlotRTen.rDeployed_refresh_ten
#audit_axioms ProtogaLattice.Tests.TwoSlotRTen.rTen_growth
#audit_axioms ProtogaLattice.Tests.TwoSlotRTen.rStepFits_chain_ten
#audit_axioms ProtogaLattice.Tests.TwoSlotRTen.rDeployedSoundTenAt
#audit_axioms ProtogaLattice.Tests.TwoSlotRTen.rDeployedSoundTen
#audit_axioms ProtogaLattice.Tests.TwoSlotRTen.rDeployedCompleteTenAt
#audit_axioms ProtogaLattice.Tests.TwoSlotRTen.rDeployedCompleteTen
#audit_axioms ProtogaLattice.Tests.TwoSlotRTen.v1RCompleteTenAt
#audit_axioms ProtogaLattice.Tests.TwoSlotRTen.v1RCompleteTen
#audit_axioms ProtogaLattice.Tests.TwoSlotRTen.v1RBridgeTenAt
#audit_axioms ProtogaLattice.Tests.TwoSlotRTen.v1RBridgeTen
#audit_axioms ProtogaLattice.Tests.TwoSlotRTen.v1RCompleteNonVacuousTenAt
#audit_axioms ProtogaLattice.Tests.TwoSlotRTen.v1RCompleteNonVacuousTen
