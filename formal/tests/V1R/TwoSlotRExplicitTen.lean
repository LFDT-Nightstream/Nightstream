import tests.V1R.TwoSlotRHonest
import tests.V1R.TwoSlotRTen
import tests.V1R.TwoSlotRIdealTen

/-!
# Variant R with 10 children: the honest prover as a function and as an adversary

Decision record: `paper/decisions/DR-041-refresh-certificate.md`, section 7 (variant R) and
"Security argument". The claims of `tests.V1R.TwoSlotRProverExplicit` and
`tests.V1R.TwoSlotRHonest` at 10 children a refresh, the other supported count
(`Params.TwoSlot.fits_ten`). Each `def … : Prop` states one claim, and the `theorem` after it
proves it from the theorems of those files at any number of children.

What the tenth child changes is the refresh circuit, which holds the rest block from row
1,392,643 and column 1,465,654 in the deployed scheme and from row 332,901 and column 350,616
in the ideal one. The application's block is in the light circuit, from row 120,278 and column
126,071 at both counts. The certificates are those of
`rCompiled`, whose sizes do not read the number of children, so the honest adversary's
6,644,395,846,137 queries, its one exported certificate over 66 steps and the bound below
`2^-54` are those with 9 children.

* `V1RCompleteExplicitTen`: **completeness of deployed variant R with 10 children on Poseidon2
  for the prover `rProveAt`.**
* `V1RIdealCompleteExplicitTen`: **the ideal final verifier with 10 children accepts the prover
  `rProveIdealAt` on every function on the sponge's states.**
* `V1RIdealExplicitNonVacuousTen`, `V1RCompleteExplicitNonVacuousTen`: both hold on the
  reference block for a run of every length in range.
* `V1RIdealHonestTen`: **an adversary of `V1RIdealSoundTen` within its query bound whose claim
  is accepted on every permutation.**
* `V1RIdealHonestExtractsTen`: `V1RIdealSoundTen` at that adversary.
* `V1RIdealHonestRunTen`: the extractor's outcome there is the honest run itself or a collision
  of a fixed sponge.
-/

namespace ProtogaLattice.Tests.TwoSlotRExplicitTen

open Finset Equiv ProtogaLattice.Math ProtogaLattice.Protocols ProtogaLattice.Protocols.IVC
  ProtogaLattice.Protocols.TwoSlot ProtogaLattice.Protocols.HashAccumulation
  ProtogaLattice.Protocols.HashAccumulation.CompiledStep ProtogaLattice.RoK
  ProtogaLattice.RoK.OracleComp ProtogaLattice.RoK.HashTree ProtogaLattice.Exec
  ProtogaLattice.Exec.IVC ProtogaLattice.Exec.IVC.LaneTwoSlotIVC ProtogaLattice.Exec.Circuit
  ProtogaLattice.Exec.Circuit.TwoSlotStep ProtogaLattice.Tests.TwoSlotClosed
  ProtogaLattice.Tests.AccumulationCompiledV1 ProtogaLattice.Tests.CertTagsR
  ProtogaLattice.Tests.AccumulationCompiledR
  ProtogaLattice.Tests.AccumulationStepR ProtogaLattice.Tests.AccVerifierR
  ProtogaLattice.Tests.RStepCount ProtogaLattice.Tests.RStepIdealCount
  ProtogaLattice.Tests.RStepCountTen
  ProtogaLattice.Tests.TwoSlotRInstance ProtogaLattice.Tests.TwoSlotRSteps
  ProtogaLattice.Tests.TwoSlotRRun ProtogaLattice.Tests.TwoSlotRIdeal
  ProtogaLattice.Tests.TwoSlotRNonVacuity ProtogaLattice.Tests.TwoSlotRIdealRun
  ProtogaLattice.Tests.TwoSlotRTen ProtogaLattice.Tests.TwoSlotRIdealTen
  ProtogaLattice.Tests.TwoSlotRProverExplicit ProtogaLattice.Tests.TwoSlotRHonest
open ProtogaLattice.Params.TwoSlot (limit digitRange)
open ProtogaLattice.RoK.PermQuery

attribute [local instance] fact_nonSquare_v1 fact_towerNonSquare_v1 fact_five_lt_v1

attribute [local instance high] neZero_64

local notation "Q" => Params.v1Modulus

/-- The statement of `V1RCompleteExplicitTen` at a parameter list, a seed and any five tags. -/
def V1RCompleteExplicitTenAt (params : List ℕ) (seed : List UInt8) (T : V1Tags) : Prop :=
  ∀ (circuits : Slots (LaneStepCircuit Q 64 6 20 21 4))
    (B : Block Q 4) (spans : List Span) (words : Slots (List ℕ)),
    RStepFits 120278 126071 B spans →
    let X := rSteps 10 ten_children params seed circuits B T
      (rSideGadgets 10 params seed circuits B T) (rLaysTen spans) words
    let R := rScheme 10 ten_children params seed circuits B T
      (rSideGadgets 10 params seed circuits B T) (rLaysTen spans) words
    ∀ (lat : ∀ kind, X.Layout kind) (z0 : X.shape.State) (ωs : List X.shape.Witness),
      R.ScheduledRun base z0 ωs → ωs.length < Q →
      R.RAccepts (Duplex.poseidonZ Q) ⟨ωs.length, z0, ωs.foldl R.scheme.step z0,
        rProveAt 10 ten_children params seed circuits B T (rLaysTen spans) words lat z0 ωs⟩

theorem v1RCompleteExplicitTenAt (params : List ℕ) (seed : List UInt8) (T : V1Tags) :
    V1RCompleteExplicitTenAt params seed T :=
  fun circuits B spans words fits lat z0 ωs valid short =>
    rCompleteExplicit_at 10 ten_children params seed circuits B T words Params.TwoSlot.fits_ten
      (rDeployed_refresh_ten params seed circuits B T).2
      (rDeployed_refresh_ten params seed circuits B T).1 rRestFits_ten.1 spans fits
      lat z0 ωs valid short

/-- **Completeness of deployed variant R with 10 children on Poseidon2, for the honest prover as a
function.** The instance is that of `V1RCompleteTen`. Take any base list and seed, at the deployed
words and tags (`rWords`, `rCertTags`), and a block that fits with its spans from row 120,278 and
column 126,071. For every run on the schedule of fewer than `q` steps, the deployed final verifier
on Poseidon2 accepts the claim with the final proof `rProveAt` of the run.

`rProveAt` picks no certificate and no witness column among those that exist: each certificate
is the output of `CompiledStep.prove`, and the refresh circuit's certificate columns are those
of the certificate of its fold. The lattice prover's layouts `lat` are an argument. No
hypothesis is left on a step circuit, a fold, a certificate or a system's degree.

The permutation of the certificates is Poseidon2 here, the one of the step circuits: this is
not a statement on a random permutation.

The binder `circuits` is not read: the instance is the same at any two values of it
(`rSteps_circuits`). -/
def V1RCompleteExplicitTen : Prop :=
  AtDeployed V1RCompleteExplicitTenAt

theorem v1RCompleteExplicitTen : V1RCompleteExplicitTen := fun _ _ =>
  v1RCompleteExplicitTenAt _ _ _

/-- The statement of `V1RIdealCompleteExplicitTen` at a parameter list, a seed and any five tags. -/
def V1RIdealCompleteExplicitTenAt (params : List ℕ) (seed : List UInt8) (T : V1Tags) : Prop :=
  ∀ (circuits : Slots (LaneStepCircuit Q 64 6 20 21 4))
    (B : Block Q 4) (spans : List Span) (words : Slots (List ℕ)),
    RStepFits 120278 126071 B spans →
    let X := rSteps 10 ten_children params seed circuits B T
      (rIdealSides 10 params seed circuits B T) (rIdealLaysTen spans) words
    let R := rScheme 10 ten_children params seed circuits B T
      (rIdealSides 10 params seed circuits B T) (rIdealLaysTen spans) words
    ∀ (O : Block (ZMod Q) 12 4 → Block (ZMod Q) 12 4) (lat : ∀ kind, X.Layout kind)
      (z0 : X.shape.State) (ωs : List X.shape.Witness),
      R.ScheduledRun base z0 ωs → ωs.length < Q →
      ∀ bound : CircuitKind → ℕ,
        (∀ kind, refreshCount 64 kind (ωs.length - 1) ≤ bound kind) →
        R.IdealAccepts O bound ⟨ωs.length, z0, ωs.foldl R.scheme.step z0,
          rProveIdealAt 10 ten_children params seed circuits B T (rIdealLaysTen spans) words O
            lat z0 ωs⟩

theorem v1RIdealCompleteExplicitTenAt (params : List ℕ) (seed : List UInt8) (T : V1Tags) :
    V1RIdealCompleteExplicitTenAt params seed T :=
  fun circuits B spans words fits O lat z0 ωs valid short bound hbound =>
    rIdealCompleteExplicit_at 10 ten_children params seed circuits B T words
      Params.TwoSlot.fits_ten (rIdeal_refresh_ten params seed circuits B T).2
      (rIdeal_refresh_ten params seed circuits B T).1 rIdealRestFits_ten spans fits O
      lat z0 ωs valid short bound hbound

/-- **The ideal final verifier of variant R with 10 children accepts the honest prover as a
function, on every function on the sponge's states**, so on every permutation. The instance is that
of `V1RIdealCompleteTen`. Take any base list and seed, at the deployed words and tags (`rWords`,
`rCertTags`), and a block that fits the ideal circuits with its spans from row 120,278 and column
126,071. For every run on the schedule of fewer than `q` steps and every function `O`, the ideal
final verifier accepts on `O` the claim with the final proof `rProveIdealAt` of the run, at every
bound that is at least each kind's number of refresh folds among the run's `n − 1` folds.

`rProveIdealAt` picks no certificate and no opening among those that exist. The lattice
prover's layouts `lat` are an argument. No hypothesis is left on a step circuit, a fold, a
certificate or a system's degree.

The binder `circuits` is not read: the instance is the same at any two values of it
(`rSteps_circuits`). -/
def V1RIdealCompleteExplicitTen : Prop :=
  AtDeployed V1RIdealCompleteExplicitTenAt

theorem v1RIdealCompleteExplicitTen : V1RIdealCompleteExplicitTen := fun _ _ =>
  v1RIdealCompleteExplicitTenAt _ _ _

/-- The statement of `V1RIdealExplicitNonVacuousTen` at a parameter list, a seed and any five tags.
-/
def V1RIdealExplicitNonVacuousTenAt (params : List ℕ) (seed : List UInt8) (T : V1Tags) : Prop :=
  RStepFits 120278 126071 chainApp.block chainApp.block.fields ∧
    ∀ (circuits : Slots (LaneStepCircuit Q 64 6 20 21 4))
      (words : Slots (List ℕ)) (O : Block (ZMod Q) 12 4 → Block (ZMod Q) 12 4)
      (n : ℕ), n ≤ 65 * 2 ^ 49 →
      let X := rSteps 10 ten_children params seed circuits chainApp.block T
        (rIdealSides 10 params seed circuits chainApp.block T)
        (rIdealLaysTen chainApp.block.fields) words
      let R := rScheme 10 ten_children params seed circuits chainApp.block T
        (rIdealSides 10 params seed circuits chainApp.block T)
        (rIdealLaysTen chainApp.block.fields) words
      ∃ (z0 : X.shape.State) (ωs : List X.shape.Witness),
        ωs.length = n ∧ R.ScheduledRun base z0 ωs ∧ ∀ lat : ∀ kind, X.Layout kind,
          R.IdealAccepts O (fun _ => 2 ^ 49) ⟨ωs.length, z0, ωs.foldl R.scheme.step z0,
            rProveIdealAt 10 ten_children params seed circuits chainApp.block T
              (rIdealLaysTen chainApp.block.fields) words O lat z0 ωs⟩ ∧
          ∀ p, rProveIdealAt 10 ten_children params seed circuits chainApp.block T
              (rIdealLaysTen chainApp.block.fields) words O lat z0 ωs = some p →
            ∀ kind, (p.decider.2.exports kind).length = refreshCount 64 kind (n - 1)

theorem v1RIdealExplicitNonVacuousTenAt (params : List ℕ) (seed : List UInt8) (T : V1Tags) :
    V1RIdealExplicitNonVacuousTenAt params seed T :=
  ⟨rStepFits_chain.1, fun circuits words O _ hn =>
    rIdealExplicitNonVacuous_at 10 ten_children Params.TwoSlot.fits_ten params seed circuits
      words T rfl (rIdeal_refresh_ten params seed circuits chainApp.block T).2
      (rIdeal_refresh_ten params seed circuits chainApp.block T).1 rIdealRestFits_ten
      rStepFits_chain.1 O hn⟩

/-- **The hypotheses of `V1RIdealCompleteExplicitTen` hold together and its conclusion is not
empty.** The reference block fits the ideal circuits on its `field` spans from row 120,278 and
column 126,071. For every base list, seed, circuits and lane words, at the deployed words and tags
(`rWords`, `rCertTags`), every function `O` on the sponge's states, so every permutation, and every
`n ≤ 65 · 2^49`, there are an initial state and witnesses of a run on the schedule of `n` steps such
that, for every choice of lattice layouts,

* the ideal final verifier of variant R with 10 children accepts on `O`, at the bound of `2^49`
  exported certificates a kind, the claim with the final proof `rProveIdealAt` of the run;
* that proof holds, for each kind, as many exported certificates as the run's `n − 1` folds
  have refresh folds of the kind (`refreshCount`). A run of 66 steps has one.

The run is of the reference application `chainApp`, from the zero state.

The binder `circuits` is not read: the instance is the same at any two values of it
(`rSteps_circuits`). -/
def V1RIdealExplicitNonVacuousTen : Prop :=
  AtDeployed V1RIdealExplicitNonVacuousTenAt

theorem v1RIdealExplicitNonVacuousTen : V1RIdealExplicitNonVacuousTen := fun _ _ =>
  v1RIdealExplicitNonVacuousTenAt _ _ _

/-- The statement of `V1RCompleteExplicitNonVacuousTen` at a parameter list, a seed and any five
tags. -/
def V1RCompleteExplicitNonVacuousTenAt (params : List ℕ) (seed : List UInt8) (T : V1Tags) :
    Prop :=
  RStepFits 120278 126071 chainApp.block chainApp.block.fields ∧
    ∀ (circuits : Slots (LaneStepCircuit Q 64 6 20 21 4))
      (words : Slots (List ℕ)) (n : ℕ), n < Q →
      let X := rSteps 10 ten_children params seed circuits chainApp.block T
        (rSideGadgets 10 params seed circuits chainApp.block T)
        (rLaysTen chainApp.block.fields) words
      let R := rScheme 10 ten_children params seed circuits chainApp.block T
        (rSideGadgets 10 params seed circuits chainApp.block T)
        (rLaysTen chainApp.block.fields) words
      ∃ (z0 : X.shape.State) (ωs : List X.shape.Witness),
        ωs.length = n ∧ R.ScheduledRun base z0 ωs ∧ ∀ lat : ∀ kind, X.Layout kind,
          R.RAccepts (Duplex.poseidonZ Q) ⟨ωs.length, z0, ωs.foldl R.scheme.step z0,
            rProveAt 10 ten_children params seed circuits chainApp.block T
              (rLaysTen chainApp.block.fields) words lat z0 ωs⟩

theorem v1RCompleteExplicitNonVacuousTenAt (params : List ℕ) (seed : List UInt8) (T : V1Tags) :
    V1RCompleteExplicitNonVacuousTenAt params seed T :=
  ⟨rStepFits_chain.1, fun circuits words _ hn =>
    rCompleteExplicitNonVacuous_at 10 ten_children Params.TwoSlot.fits_ten params seed circuits
      words T rfl (rDeployed_refresh_ten params seed circuits chainApp.block T).2
      (rDeployed_refresh_ten params seed circuits chainApp.block T).1 rRestFits_ten.1 rStepFits_chain.1 hn⟩

/-- **The hypotheses of `V1RCompleteExplicitTen` hold together and its conclusion is not empty.**
The reference block fits on its `field` spans from row 120,278 and column 126,071, and for every
base list, seed, circuits and lane words, at the deployed words and tags (`rWords`, `rCertTags`),
and every `n < q`, there are an initial state and witnesses of a run on the schedule of `n` steps
whose claim with the final proof `rProveAt`, on every choice of lattice layouts, the deployed final
verifier of variant R with 10 children accepts on Poseidon2. The run is of the reference application
`chainApp`, from the zero state.

The binder `circuits` is not read: the instance is the same at any two values of it
(`rSteps_circuits`). -/
def V1RCompleteExplicitNonVacuousTen : Prop :=
  AtDeployed V1RCompleteExplicitNonVacuousTenAt

theorem v1RCompleteExplicitNonVacuousTen : V1RCompleteExplicitNonVacuousTen := fun _ _ =>
  v1RCompleteExplicitNonVacuousTenAt _ _ _

/-- The statement of `V1RIdealHonestTen` at a parameter list, a seed and any five tags. -/
def V1RIdealHonestTenAt (params : List ℕ) (seed : List UInt8) (T : V1Tags) : Prop :=
  ∀ (circuits : Slots (LaneStepCircuit Q 64 6 20 21 4))
    (words : Slots (List ℕ)),
    let X := rSteps 10 ten_children params seed circuits chainApp.block T
      (rIdealSides 10 params seed circuits chainApp.block T)
      (rIdealLaysTen chainApp.block.fields) words
    let R := rScheme 10 ten_children params seed circuits chainApp.block T
      (rIdealSides 10 params seed circuits chainApp.block T)
      (rIdealLaysTen chainApp.block.fields) words
    ∃ (z0 : X.shape.State) (ωs : List X.shape.Witness),
      ωs.length = 66 ∧ R.ScheduledRun base z0 ωs ∧ 6644395846137 < 2 ^ 43 ∧
      ∀ lat : ∀ kind, X.Layout kind,
      ∃ A : OracleComp (PermQuery (Block (ZMod Q) 12 4)) (Block (ZMod Q) 12 4)
        (Claim R.types (Slots X.shape.AccWitness × R.IdealFinal)),
        A.QueryBound 6644395846137 ∧
        ∀ σ : Perm (Block (ZMod Q) 12 4),
          A.run (answer σ) = ⟨ωs.length, z0, ωs.foldl R.scheme.step z0,
            rProveIdealAt 10 ten_children params seed circuits chainApp.block T
              (rIdealLaysTen chainApp.block.fields) words σ lat z0 ωs⟩ ∧
          R.IdealAccepts σ (fun _ => 2 ^ 49) (A.run (answer σ)) ∧
          ∀ p, (A.run (answer σ)).proof = some p →
            (p.decider.2.exports .light).length = 1 ∧
              (p.decider.2.exports .refresh).length = 0

theorem v1RIdealHonestTenAt (params : List ℕ) (seed : List UInt8) (T : V1Tags) :
    V1RIdealHonestTenAt params seed T :=
  fun circuits words =>
    rIdealHonest_at 10 ten_children Params.TwoSlot.fits_ten params seed circuits words T
      rfl (rIdeal_refresh_ten params seed circuits chainApp.block T).2
      (rIdeal_refresh_ten params seed circuits chainApp.block T).1 rIdealRestFits_ten
      rStepFits_chain.1

/-- **An adversary of `V1RIdealSoundTen` within its query bound whose claim the ideal final verifier
accepts on every permutation.** For every base list, seed, circuits and lane words, at the deployed
words and tags (`rWords`, `rCertTags`) there are an initial state and witnesses of a run on the
schedule of 66 steps of the reference application such that, for every choice of lattice layouts,
there is a computation `A` of the type that `V1RIdealSoundTen` quantifies over, with forward and
backward queries to the permutation, such that

* `A` makes at most 6,644,395,846,137 queries, which is below `2^43` and so within `2^64`;
* on every permutation `σ` of the sponge's states, `A` returns the claim of the honest prover as
  a function, `rProveIdealAt` on `σ`, for that run;
* on every `σ` the ideal final verifier of variant R with 10 children accepts that claim at the
  bound of `2^49` exported certificates a kind;
* on every `σ` the claim's proof holds one exported certificate of the light kind, over the 65
  step instances of the first 65 steps, and none of the refresh kind.

`A` is shown to exist: it recomputes a commitment for each challenge and each path that reads
it, and its bound is not the number of calls of an efficient prover. It makes no backward
query.

The binder `circuits` is not read: the instance is the same at any two values of it
(`rSteps_circuits`). -/
def V1RIdealHonestTen : Prop :=
  AtDeployed V1RIdealHonestTenAt

theorem v1RIdealHonestTen : V1RIdealHonestTen := fun _ _ =>
  v1RIdealHonestTenAt _ _ _

open Classical in
/-- The statement of `V1RIdealHonestExtractsTen` at a parameter list, a seed and any five tags. -/
def V1RIdealHonestExtractsTenAt (params : List ℕ) (seed : List UInt8) (T : V1Tags) : Prop :=
  ∀ (circuits : Slots (LaneStepCircuit Q 64 6 20 21 4))
    (words : Slots (List ℕ)),
    let X := rSteps 10 ten_children params seed circuits chainApp.block T
      (rIdealSides 10 params seed circuits chainApp.block T)
      (rIdealLaysTen chainApp.block.fields) words
    let R := rScheme 10 ten_children params seed circuits chainApp.block T
      (rIdealSides 10 params seed circuits chainApp.block T)
      (rIdealLaysTen chainApp.block.fields) words
    let L := rIdealLayout 10 ten_children params seed circuits chainApp.block T
      (rIdealLaysTen chainApp.block.fields) words
    ∃ (z0 : X.shape.State) (ωs : List X.shape.Witness),
      ωs.length = 66 ∧ R.ScheduledRun base z0 ωs ∧
      ∀ lat : ∀ kind, X.Layout kind,
      ∃ A : OracleComp (PermQuery (Block (ZMod Q) 12 4)) (Block (ZMod Q) 12 4)
        (Claim R.types (Slots X.shape.AccWitness × R.IdealFinal)),
        A.QueryBound 6644395846137 ∧
        (∀ σ : Perm (Block (ZMod Q) 12 4),
          A.run (answer σ) = ⟨ωs.length, z0, ωs.foldl R.scheme.step z0,
            rProveIdealAt 10 ten_children params seed circuits chainApp.block T
              (rIdealLaysTen chainApp.block.fields) words σ lat z0 ωs⟩ ∧
          R.IdealAccepts σ (fun _ => 2 ^ 49) (A.run (answer σ))) ∧
        (#{σ : Perm (Block (ZMod Q) 12 4) |
            ¬ R.IdealValid (A.run (answer σ)) (R.idealExtractionOf L rStepCode
              (rStepCorrector RField)
              ((logGame A (idealClaimCheckM (F := ZMod Q) (K := RField)
                fun _ => 2 ^ 49)).trace (answer σ))
              (A.run (answer σ)))} : ℝ) ≤
          ((rIdealError (2 ^ 49) (2 ^ 49)
            (6644395846137 + rIdealCalls (2 ^ 49) (2 ^ 49)) : ℚ) : ℝ) *
            (Fintype.card (Block (ZMod Q) 12 4)).factorial ∧
        rIdealError (2 ^ 49) (2 ^ 49) (6644395846137 + rIdealCalls (2 ^ 49) (2 ^ 49)) <
          1 / 2 ^ 54

open Classical in

theorem v1RIdealHonestExtractsTenAt (params : List ℕ) (seed : List UInt8) (T : V1Tags) :
    V1RIdealHonestExtractsTenAt params seed T :=
  fun circuits words =>
    rIdealHonestExtracts_at 10 ten_children Params.TwoSlot.fits_ten params seed circuits words T
      rfl (rIdeal_refresh_ten params seed circuits chainApp.block T).2
      (rIdeal_refresh_ten params seed circuits chainApp.block T).1 rIdealRestFits_ten
      rStepFits_chain.1

/-- **`V1RIdealSoundTen` at the honest adversary: on all but a `2^-54` share of the permutations the
extractor returns a run on the schedule or a collision of a fixed sponge, and the verifier accepts
on all of them.** For every base list, seed, circuits and lane words, at the deployed words and tags
(`rWords`, `rCertTags`) there are an initial state and witnesses of a run on the schedule of 66
steps of the reference application such that, for every choice of lattice layouts, there is one
computation `A` of at most 6,644,395,846,137 queries for which

* on every permutation `σ`, `A` returns the claim of the honest prover as a function,
  `rProveIdealAt` on `σ`, for that run, as the computation of `V1RIdealHonestTen` does;
* on every `σ` the ideal final verifier accepts that claim at the bound of `2^49` exported
  certificates a kind;
* the permutations on which the extractor of `V1RIdealSoundTen`, on the trace of `A` and the
  verifier, returns neither the witnesses of a run on the schedule nor a collision of a fixed sponge
  are at most an `rIdealError` share at `A`'s and the verifier's queries, which is below `2^-54`.

The three hold of the same `A`. The statement does not say that the extractor returns the run
on those permutations. `V1RIdealHonestRunTen` adds that a valid outcome is the honest run's own
witnesses or a collision of a fixed sponge, and that the outcome is one of the two on all but a
share below `2^-54` of the permutations. It does not exclude the collision:
for this honest claim too the outcome may be a collision of a fixed Poseidon2 sponge.
`V1RIdealHonestExactTen` excludes that for a computation that also recomputes the prover's fresh
commitments.

The binder `circuits` is not read: the instance is the same at any two values of it
(`rSteps_circuits`). -/
def V1RIdealHonestExtractsTen : Prop :=
  AtDeployed V1RIdealHonestExtractsTenAt

theorem v1RIdealHonestExtractsTen : V1RIdealHonestExtractsTen := fun _ _ =>
  v1RIdealHonestExtractsTenAt _ _ _

open Classical in
/-- The statement of `V1RIdealHonestRunTen` at a parameter list, a seed and any five tags. -/
def V1RIdealHonestRunTenAt (params : List ℕ) (seed : List UInt8) (T : V1Tags) : Prop :=
  ∀ (circuits : Slots (LaneStepCircuit Q 64 6 20 21 4))
    (words : Slots (List ℕ)),
    let X := rSteps 10 ten_children params seed circuits chainApp.block T
      (rIdealSides 10 params seed circuits chainApp.block T)
      (rIdealLaysTen chainApp.block.fields) words
    let R := rScheme 10 ten_children params seed circuits chainApp.block T
      (rIdealSides 10 params seed circuits chainApp.block T)
      (rIdealLaysTen chainApp.block.fields) words
    let L := rIdealLayout 10 ten_children params seed circuits chainApp.block T
      (rIdealLaysTen chainApp.block.fields) words
    ∃ (z0 : X.shape.State) (ωs : List X.shape.Witness),
      ωs.length = 66 ∧ R.ScheduledRun base z0 ωs ∧
      (∀ ws : List X.shape.Witness, ws.length = 66 → R.ScheduledRun base z0 ws → ws = ωs) ∧
      ∀ lat : ∀ kind, X.Layout kind,
      ∃ A : OracleComp (PermQuery (Block (ZMod Q) 12 4)) (Block (ZMod Q) 12 4)
        (Claim R.types (Slots X.shape.AccWitness × R.IdealFinal)),
        A.QueryBound 6644395846137 ∧
        (∀ σ : Perm (Block (ZMod Q) 12 4),
          A.run (answer σ) = ⟨ωs.length, z0, ωs.foldl R.scheme.step z0,
            rProveIdealAt 10 ten_children params seed circuits chainApp.block T
              (rIdealLaysTen chainApp.block.fields) words σ lat z0 ωs⟩ ∧
          R.IdealAccepts σ (fun _ => 2 ^ 49) (A.run (answer σ))) ∧
        let E := fun σ : Perm (Block (ZMod Q) 12 4) =>
          R.idealExtractionOf L rStepCode (rStepCorrector RField)
            ((logGame A (idealClaimCheckM (F := ZMod Q) (K := RField)
              fun _ => 2 ^ 49)).trace (answer σ))
            (A.run (answer σ))
        (∀ σ, R.IdealValid (A.run (answer σ)) (E σ) →
          E σ = .history ωs ∨ R.IsCollision (E σ)) ∧
        (#{σ | ¬ (E σ = .history ωs ∨ R.IsCollision (E σ))} : ℝ) ≤
          ((rIdealError (2 ^ 49) (2 ^ 49)
            (6644395846137 + rIdealCalls (2 ^ 49) (2 ^ 49)) : ℚ) : ℝ) *
            (Fintype.card (Block (ZMod Q) 12 4)).factorial ∧
        rIdealError (2 ^ 49) (2 ^ 49) (6644395846137 + rIdealCalls (2 ^ 49) (2 ^ 49)) <
          1 / 2 ^ 54

open Classical in

theorem v1RIdealHonestRunTenAt (params : List ℕ) (seed : List UInt8) (T : V1Tags) :
    V1RIdealHonestRunTenAt params seed T :=
  fun circuits words =>
    rIdealHonestRun_at 10 ten_children Params.TwoSlot.fits_ten params seed circuits words T
      rfl (rIdeal_refresh_ten params seed circuits chainApp.block T).2
      (rIdeal_refresh_ten params seed circuits chainApp.block T).1 rIdealRestFits_ten
      rStepFits_chain.1

/-- **`V1RIdealSoundTen` at the honest adversary: the extractor returns the honest run itself, or a
collision of a fixed sponge, on all but a `2^-54` share of the permutations.** For every base
list, seed, circuits and lane words, at the deployed words and tags (`rWords`, `rCertTags`)
there are an initial state `z0` and the witnesses `ωs` of a run on the schedule of 66 steps of the
reference application, with ten children, such that

* `ωs` is the only run on the schedule of 66 steps from `z0`: the reference block has one valid
  witness at each state (`chainApp_witness_unique`), so every list of 66 witnesses that is valid
  from `z0` is `ωs`, with the same witness, the same state before and the same state after at each
  step;
* for every choice of lattice layouts, one computation `A` of at most 6,644,395,846,137 queries
  returns the honest claim of that run on every permutation `σ` and the ideal final verifier
  accepts it on every `σ`, as in `V1RIdealHonestExtractsTen`;
* on every `σ` on which the outcome of the extractor of `V1RIdealSoundTen` is valid for the claim, the
  outcome is the list `ωs` itself or a collision of a fixed sponge;
* the permutations on which the outcome is neither `ωs` nor such a collision are at most an
  `rIdealError` share at the queries of `A` and the verifier, which is below `2^-54`.

What is equal. A run that the extractor returns is `ωs`: the application's witnesses, and with
them every state of the chain from `z0` to the claim's last state.

What is not stated. The extractor's outcome is the application's witnesses alone. The
assignments of the step circuits that it decodes from the certificates on its way are not part
of the outcome and are not compared with the honest prover's. The statement does not exclude
the collision outcome on the honest claim: it is two different inputs with one digest under a
fixed Poseidon2 sponge, which the extractor returns when a decoded assignment hashes to the
digest that the claim binds without being the input the extractor expects. For a computation
that also recomputes the prover's fresh commitments, `V1RIdealHonestExactTen`
(`tests.V1R.TwoSlotRHonestExact`) excludes it.

The binder `circuits` is not read: the instance is the same at any two values of it
(`rSteps_circuits`). -/
def V1RIdealHonestRunTen : Prop :=
  AtDeployed V1RIdealHonestRunTenAt

theorem v1RIdealHonestRunTen : V1RIdealHonestRunTen := fun _ _ =>
  v1RIdealHonestRunTenAt _ _ _

end ProtogaLattice.Tests.TwoSlotRExplicitTen

#audit_axioms ProtogaLattice.Tests.TwoSlotRExplicitTen.v1RCompleteExplicitTenAt
#audit_axioms ProtogaLattice.Tests.TwoSlotRExplicitTen.v1RCompleteExplicitTen
#audit_axioms ProtogaLattice.Tests.TwoSlotRExplicitTen.v1RIdealCompleteExplicitTenAt
#audit_axioms ProtogaLattice.Tests.TwoSlotRExplicitTen.v1RIdealCompleteExplicitTen
#audit_axioms ProtogaLattice.Tests.TwoSlotRExplicitTen.v1RIdealExplicitNonVacuousTenAt
#audit_axioms ProtogaLattice.Tests.TwoSlotRExplicitTen.v1RIdealExplicitNonVacuousTen
#audit_axioms ProtogaLattice.Tests.TwoSlotRExplicitTen.v1RCompleteExplicitNonVacuousTenAt
#audit_axioms ProtogaLattice.Tests.TwoSlotRExplicitTen.v1RCompleteExplicitNonVacuousTen
#audit_axioms ProtogaLattice.Tests.TwoSlotRExplicitTen.v1RIdealHonestTenAt
#audit_axioms ProtogaLattice.Tests.TwoSlotRExplicitTen.v1RIdealHonestTen
#audit_axioms ProtogaLattice.Tests.TwoSlotRExplicitTen.v1RIdealHonestExtractsTenAt
#audit_axioms ProtogaLattice.Tests.TwoSlotRExplicitTen.v1RIdealHonestExtractsTen
#audit_axioms ProtogaLattice.Tests.TwoSlotRExplicitTen.v1RIdealHonestRunTenAt
#audit_axioms ProtogaLattice.Tests.TwoSlotRExplicitTen.v1RIdealHonestRunTen
