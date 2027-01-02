import tests.V1R.TwoSlotRDirectCloseRun
import tests.V1R.TwoSlotRTen
import tests.V1R.TwoSlotRIdealTen

/-!
# The direct close of variant R with 10 children

Decision record: `paper/decisions/DR-044-direct-close.md`. The claims of
`tests.V1R.TwoSlotRDirectCloseRun` at 10 children a refresh, the other supported count
(`Params.TwoSlot.fits_ten`). Each `def … : Prop` states one claim, and the `theorem` after it
proves it from the theorems of that file at any number of children.

What the tenth child changes is the refresh circuit, which holds the rest block from row
1,392,643 and column 1,465,654 in the deployed scheme and from row 332,901 and column 350,616
in the ideal one. The application's block is in the light circuit, from row 120,278 and column
126,071 at both counts. The certificates and the
spot-check deciders are those of `rCompiled`, whose sizes do not read the number of children,
so the 134 positions, the calls and the bound below `2^-54` are those with 9 children.

* `V1RDirectCloseSoundTen`: **knowledge soundness of the ideal direct close with 10 children.**
* `V1RDirectCloseIdealCompleteTen`, `V1RDirectCloseCompleteTen`: **both final verifiers of the
  direct close accept the honest prover as a function.**
* `V1RDirectCloseIdealNonVacuousTen`, `V1RDirectCloseNonVacuousTen`: both hold on the reference
  block for a run of every length in range.
-/

namespace ProtogaLattice.Tests.TwoSlotRDirectCloseTen

open Finset Equiv ProtogaLattice.Math ProtogaLattice.Protocols ProtogaLattice.Protocols.IVC
  ProtogaLattice.Protocols.TwoSlot ProtogaLattice.Protocols.HashAccumulation
  ProtogaLattice.Protocols.HashAccumulation.CompiledStep ProtogaLattice.RoK
  ProtogaLattice.RoK.OracleComp ProtogaLattice.RoK.HashTree ProtogaLattice.Exec
  ProtogaLattice.Exec.IVC ProtogaLattice.Exec.IVC.LaneTwoSlotIVC ProtogaLattice.Exec.Circuit
  ProtogaLattice.Exec.Circuit.TwoSlotStep ProtogaLattice.Tests.TwoSlotClosed
  ProtogaLattice.Tests.AccumulationCompiledV1 ProtogaLattice.Tests.CertTagsR
  ProtogaLattice.Tests.AccumulationCompiledR
  ProtogaLattice.Tests.AccumulationStepR
  ProtogaLattice.Tests.TwoSlotRInstance ProtogaLattice.Tests.TwoSlotRSteps
  ProtogaLattice.Tests.TwoSlotRRun ProtogaLattice.Tests.TwoSlotRIdeal
  ProtogaLattice.Tests.TwoSlotRNonVacuity ProtogaLattice.Tests.TwoSlotRIdealRun
  ProtogaLattice.Tests.TwoSlotRTen ProtogaLattice.Tests.TwoSlotRIdealTen
  ProtogaLattice.Tests.TwoSlotRProverExplicit ProtogaLattice.Tests.DirectCloseNumbers
  ProtogaLattice.Tests.TwoSlotRDirectClose ProtogaLattice.Tests.TwoSlotRDirectCloseRun
open ProtogaLattice.Params.TwoSlot (limit digitRange)
open ProtogaLattice.RoK.PermQuery

attribute [local instance] fact_nonSquare_v1 fact_towerNonSquare_v1 fact_five_lt_v1

attribute [local instance high] neZero_64

local notation "Q" => Params.v1Modulus

/-! ## The claims with 10 children -/

open Classical in
/-- The statement of `V1RDirectCloseSoundTen` at a parameter list, a seed and any five tags. -/
def V1RDirectCloseSoundTenAt (params : List ℕ) (seed : List UInt8) (T : V1Tags) : Prop :=
  ∀ (circuits : Slots (LaneStepCircuit Q 64 6 20 21 4))
    (B : Block Q 4) (lays : Slots (LaneLayoutC 21 (2 ^ 20) 64))
    (words : Slots (List ℕ)), 120278 + B.rows.length ≤ 2 ^ 26 →
    let R := rScheme 10 ten_children params seed circuits B T
      (rIdealSides 10 params seed circuits B T) lays words
    let L := rIdealLayout 10 ten_children params seed circuits B T lays words
    ∀ (A : OracleComp (PermQuery (Block (ZMod Q) 12 4)) (Block (ZMod Q) 12 4)
        (R.DirectCloseIdealClaim (rSpot params))) (n : ℕ),
      A.QueryBound n → n ≤ 2 ^ 64 →
      ∀ bound : CircuitKind → ℕ, (∀ kind, bound kind ≤ 2 ^ 49) →
        (#{σ : Perm (Block (ZMod Q) 12 4) |
            R.DirectCloseIdealAccepts (rSpot params) σ bound (A.run (answer σ)) ∧
            ¬ R.IdealValid (A.run (answer σ)).1.statement
              (R.directExtractionOf (rSpot params) L rStepCode (rStepCorrector RField)
                ((logGame A (directCheckM (F := ZMod Q) (K := RField) bound)).trace (answer σ))
                (A.run (answer σ)))} : ℝ) ≤
          ((rDirectError 134 (bound .light) (bound .refresh)
            (n + rDirectCalls 134 (bound .light) (bound .refresh)) : ℚ) : ℝ) *
            (Fintype.card (Block (ZMod Q) 12 4)).factorial ∧
        rDirectError 134 (bound .light) (bound .refresh)
          (n + rDirectCalls 134 (bound .light) (bound .refresh)) < 1 / 2 ^ 54 ∧
        1 / 2 ^ 55 < rDirectError 134 (bound .light) (bound .refresh)
          (2 ^ 64 + rDirectCalls 134 (bound .light) (bound .refresh)) ∧
        ∀ ε : ℝ,
          (#{σ : Perm (Block (ZMod Q) 12 4) |
            R.DirectCloseIdealAccepts (rSpot params) σ bound (A.run (answer σ)) ∧
            R.IsCollision (R.directExtractionOf (rSpot params) L rStepCode
              (rStepCorrector RField)
              ((logGame A (directCheckM (F := ZMod Q) (K := RField) bound)).trace (answer σ))
              (A.run (answer σ)))} : ℝ) ≤
            ε * (Fintype.card (Block (ZMod Q) 12 4)).factorial →
          (#{σ : Perm (Block (ZMod Q) 12 4) |
            R.DirectCloseIdealAccepts (rSpot params) σ bound (A.run (answer σ)) ∧
            ¬ R.IsHistory (A.run (answer σ)).1.statement
              (R.directExtractionOf (rSpot params) L rStepCode (rStepCorrector RField)
                ((logGame A (directCheckM (F := ZMod Q) (K := RField) bound)).trace (answer σ))
                (A.run (answer σ)))} : ℝ) ≤
            (((rDirectError 134 (bound .light) (bound .refresh)
              (n + rDirectCalls 134 (bound .light) (bound .refresh)) : ℚ) : ℝ) + ε) *
              (Fintype.card (Block (ZMod Q) 12 4)).factorial

theorem v1RDirectCloseSoundTenAt (params : List ℕ) (seed : List UInt8) (T : V1Tags) :
    V1RDirectCloseSoundTenAt params seed T := by
  intro circuits B lays words hR R L A n hA hn bound hb
  have sound := fun kind => rIdealStep_sound 10 ten_children params seed circuits B T
    lays words (rIdeal_refresh_ten params seed circuits B T).2 (by norm_num) (by omega) kind
  have ranged := rIdealStep_ranged 10 ten_children params seed circuits B T lays words
  have h := rDirect_sound 10 ten_children params seed circuits B T _ lays words params L
    sound ranged A hA hn bound hb
  exact ⟨h.1, h.2, rDirectError_values.1 _ _, fun ε hcol =>
    rDirect_history 10 ten_children params seed circuits B T _ lays words params L sound
      ranged A hA hn bound hb hcol⟩

/-- **Knowledge soundness of the ideal direct close of variant R with 10 children**, in the
random permutation model of the certificates and of the spot-check deciders. The instance is
that of `V1RIdealSoundTen`: rank 17, a key of `2^20` ring elements, `2^26` rows, `2^21` columns,
a cap of 64, certificates of `rCompiled` over `RField` and the ideal step circuits, whose
refresh circuit exports the statement of a certificate and checks none.

The final proof holds no tail certificate, no accumulator codeword and no lattice witness. The
final verifier `DirectCloseIdealAccepts` is given the last running instance and side state, the
public input and the full assignment of every uncertified step (each kind's pending steps, at
most 64, and the last step), and for each kind its hash accumulator with the message of its
codeword and the Merkle paths of 134 positions. It checks that these open the state hash and
the pending and accumulator digests, that each uncertified step's circuit is satisfied by its
assignment at its public input, that the last public input's output half is the claimed
state's hash, the depth caps and `n < q`, and it decides each kind's hash accumulator at the
134 positions drawn by hashing the instance and the message from the capacity
`directCloseRoot` of the kind (`CompiledStep.spotDecideM`). It is also given each kind's
exported certificates, checks that their statements open the kind's export digest, and checks
each of at most `bound kind` of them on the permutation `σ`.

Take any base list, seed and lane layouts, at the deployed words and tags (`rWords`,
`rCertTags`), and a block whose rows from row 120,278 end within `2^26`. For every adversary of
at most `n ≤ 2^64` forward and backward queries to `σ` and every bound of at most `2^49`
exported certificates a kind:

* the permutations `σ` on which the verifier accepts the adversary's claim and the extractor,
  on the trace of the adversary and the verifier, returns neither the witnesses of a run on the
  schedule of the claim's length from the claim's first state to its last nor a collision of a fixed
  Poseidon2 sponge on two different lists of elements are at most an `rDirectError` share, at 134
  positions and the adversary's and the verifier's queries;
* that share is below `2^-54`, and at `2^64` queries of the adversary the bound is above
  `2^-55` at every export bound. At 133 positions the bound at `2^49` exported certificates a
  kind is above `2^-54` (`rDirectError_values`): 134 is the least number of positions for which
  this closed form of the bound is below `2^-54`. These are values of the bound, and no attack
  is shown;
* for every `ε` that bounds the share on which the verifier accepts and the extractor returns
  such a collision, the share on which the verifier accepts and the extractor does not return
  the witnesses of a run on the schedule is at most `rDirectError + ε`.

The bound has each kind's step error once, the four tree terms and each kind's spot-check term
`N · rSpotRate 134` once, and no factor in the number of steps or certificates; the verifier's
own calls enter it (`rDirectCalls`: 5,922 a certificate and 701,361 a decider).

Scope. `σ` is the permutation of the certificates and of the two spot-check deciders alone; the
step circuits and all digests use fixed Poseidon2, and its collisions are outcomes of the
extractor, never excluded. `ε` is a hypothesis. The verifier reads every exported certificate,
so its work grows with the run: this is the scheme of the security argument, not the deployed
one, whose refresh circuit checks certificates on Poseidon2. No hypothesis is left on a step
circuit, a compiled step or a system's degree.

The final verifier does not run the last lattice fold and does not decide the lattice
accumulators, and the statement has no hypothesis on them: the proof uses no property of the
lattice fold. Every step circuit runs the lattice fold's verifier, but an accumulator that is
never decided binds nothing: nothing that the final verifier accepts depends on the lattice
commitment. The uncertified steps' circuits are checked in the clear. The extractor is a
function of the trace, and no bound on its running time is stated. Nothing here is zero
knowledge: the final proof holds the assignments in the clear.

The binder `circuits` is not read: the instance is the same at any two values of it
(`rSteps_circuits`). -/
def V1RDirectCloseSoundTen : Prop :=
  AtDeployed V1RDirectCloseSoundTenAt

theorem v1RDirectCloseSoundTen : V1RDirectCloseSoundTen := fun _ _ =>
  v1RDirectCloseSoundTenAt _ _ _

/-- The statement of `V1RDirectCloseIdealCompleteTen` at a parameter list, a seed and any five
tags. -/
def V1RDirectCloseIdealCompleteTenAt (params : List ℕ) (seed : List UInt8) (T : V1Tags) :
    Prop :=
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
        R.DirectCloseIdealAccepts (rSpot params) O bound
          (⟨ωs.length, z0, ωs.foldl R.scheme.step z0,
              rProveDirectIdealAt 10 ten_children params seed circuits B T
                (rIdealLaysTen spans) words params O lat z0 ωs⟩,
            rDirectExportsAt 10 ten_children params seed circuits B T (rIdealLaysTen spans) words
              O lat z0 ωs) ∧
        ∀ kind, (rDirectExportsAt 10 ten_children params seed circuits B T (rIdealLaysTen spans)
          words O lat z0 ωs kind).length = refreshCount 64 kind (ωs.length - 1)

theorem v1RDirectCloseIdealCompleteTenAt (params : List ℕ) (seed : List UInt8) (T : V1Tags) :
    V1RDirectCloseIdealCompleteTenAt params seed T :=
  fun circuits B spans words fits O lat z0 ωs valid short bound hbound =>
    rDirectIdealComplete_at 10 ten_children params seed circuits B T words params
      Params.TwoSlot.fits_ten (rIdeal_refresh_ten params seed circuits B T).2
      (rIdeal_refresh_ten params seed circuits B T).1 rIdealRestFits_ten spans fits
      O lat z0 ωs valid short bound hbound

/-- **The ideal direct close of variant R with 10 children accepts the honest prover as a
function, on every function on the sponge's states**, so on every permutation. The instance is
that of `V1RDirectCloseSoundTen`. Take any base list and seed, at the deployed words and tags
(`rWords`, `rCertTags`), and a block that fits the ideal circuits with its spans from row
120,278 and column 126,071. For every run on the schedule of fewer than `q` steps and every function
`O`, the ideal direct close accepts on `O` the claim with the final proof `rProveDirectIdealAt` of
the run and the certificates `rDirectExportsAt`, at every bound that is at least each kind's number
of refresh folds among the run's `n − 1` folds, and the prover hands exactly that many certificates
a kind.

`rProveDirectIdealAt` picks nothing among what exists: each certificate is the output of
`CompiledStep.prove` on `O`, each assignment is the one the step circuit's layout writes, and
each spot opening is `CompiledStep.spotOpen` of the accumulator's witness. The lattice prover's
layouts `lat` are an argument. No hypothesis is left on a step circuit, a fold, a certificate
or a system's degree.

The binder `circuits` is not read: the instance is the same at any two values of it
(`rSteps_circuits`). -/
def V1RDirectCloseIdealCompleteTen : Prop :=
  AtDeployed V1RDirectCloseIdealCompleteTenAt

theorem v1RDirectCloseIdealCompleteTen : V1RDirectCloseIdealCompleteTen := fun _ _ =>
  v1RDirectCloseIdealCompleteTenAt _ _ _

/-- The statement of `V1RDirectCloseCompleteTen` at a parameter list, a seed and any five tags. -/
def V1RDirectCloseCompleteTenAt (params : List ℕ) (seed : List UInt8) (T : V1Tags) : Prop :=
  ∀ (circuits : Slots (LaneStepCircuit Q 64 6 20 21 4))
    (B : Block Q 4) (spans : List Span) (words : Slots (List ℕ)),
    RStepFits 120278 126071 B spans →
    let X := rSteps 10 ten_children params seed circuits B T
      (rSideGadgets 10 params seed circuits B T) (rLaysTen spans) words
    let R := rScheme 10 ten_children params seed circuits B T
      (rSideGadgets 10 params seed circuits B T) (rLaysTen spans) words
    ∀ (lat : ∀ kind, X.Layout kind) (z0 : X.shape.State) (ωs : List X.shape.Witness),
      R.ScheduledRun base z0 ωs → ωs.length < Q →
      R.DirectCloseAccepts (rSpot params) (Duplex.poseidonZ Q)
        ⟨ωs.length, z0, ωs.foldl R.scheme.step z0,
          rProveDirectAt 10 ten_children params seed circuits B T (rLaysTen spans) words
            params lat z0 ωs⟩

theorem v1RDirectCloseCompleteTenAt (params : List ℕ) (seed : List UInt8) (T : V1Tags) :
    V1RDirectCloseCompleteTenAt params seed T :=
  fun circuits B spans words fits lat z0 ωs valid short =>
    rDirectComplete_at 10 ten_children params seed circuits B T words params
      Params.TwoSlot.fits_ten (rDeployed_refresh_ten params seed circuits B T).2
      (rDeployed_refresh_ten params seed circuits B T).1 rRestFits_ten.1 spans fits
      lat z0 ωs valid short

/-- **Completeness of the clear direct close of deployed variant R with 10 children on
Poseidon2, for the honest prover as a function.** The step circuits are the deployed ones of
`V1RCompleteExplicitTen`, whose refresh circuit verifies its certificate. Take any base list and
seed, at the deployed words and tags (`rWords`, `rCertTags`), and a block that fits with its
spans from row 120,278 and column 126,071. For every run on the schedule of fewer than `q`
steps, the clear final verifier of the direct close `DirectCloseAccepts` accepts on Poseidon2 the
claim with the final proof `rProveDirectAt` of the run.

`rProveDirectAt` picks nothing among what exists: each certificate is the output of
`CompiledStep.prove`, the refresh circuit's certificate columns are those of the certificate of
its fold, each assignment is the one the step circuit's layout writes, and each spot opening is
`CompiledStep.spotOpen` of the accumulator's witness. The lattice prover's layouts `lat` are an
argument. No hypothesis is left on a step circuit, a fold, a certificate or a system's degree.

The permutation of the certificates and of the spot-check deciders is Poseidon2 here, the one
of the step circuits: this is not a statement on a random permutation.

The binder `circuits` is not read: the instance is the same at any two values of it
(`rSteps_circuits`). -/
def V1RDirectCloseCompleteTen : Prop :=
  AtDeployed V1RDirectCloseCompleteTenAt

theorem v1RDirectCloseCompleteTen : V1RDirectCloseCompleteTen := fun _ _ =>
  v1RDirectCloseCompleteTenAt _ _ _

/-- The statement of `V1RDirectCloseIdealNonVacuousTen` at a parameter list, a seed and any five
tags. -/
def V1RDirectCloseIdealNonVacuousTenAt (params : List ℕ) (seed : List UInt8) (T : V1Tags) :
    Prop :=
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
          R.DirectCloseIdealAccepts (rSpot params) O (fun _ => 2 ^ 49)
            (⟨ωs.length, z0, ωs.foldl R.scheme.step z0,
                rProveDirectIdealAt 10 ten_children params seed circuits chainApp.block T
                  (rIdealLaysTen chainApp.block.fields) words params O lat z0 ωs⟩,
              rDirectExportsAt 10 ten_children params seed circuits chainApp.block T
                (rIdealLaysTen chainApp.block.fields) words O lat z0 ωs) ∧
          ∀ kind, (rDirectExportsAt 10 ten_children params seed circuits chainApp.block T
            (rIdealLaysTen chainApp.block.fields) words O lat z0 ωs kind).length =
              refreshCount 64 kind (n - 1)

theorem v1RDirectCloseIdealNonVacuousTenAt (params : List ℕ) (seed : List UInt8) (T : V1Tags) :
    V1RDirectCloseIdealNonVacuousTenAt params seed T :=
  ⟨rStepFits_chain.1, fun circuits words O _ hn =>
    rDirectIdealNonVacuous_at 10 ten_children Params.TwoSlot.fits_ten params seed circuits
      words T params (rIdeal_refresh_ten params seed circuits chainApp.block T).2
      (rIdeal_refresh_ten params seed circuits chainApp.block T).1 rIdealRestFits_ten
      rStepFits_chain.1 O hn⟩

/-- **The hypotheses of `V1RDirectCloseIdealCompleteTen` hold together and its conclusion is not
empty.** The reference block fits the ideal circuits on its `field` spans from row 120,278 and
column 126,071. For every base list, seed, circuits and lane words, at the deployed words and
tags (`rWords`, `rCertTags`), every function `O` on the sponge's states, so every permutation,
and every `n ≤ 65 · 2^49`, there are an initial state and witnesses of a run on the schedule of `n`
steps such that, for every choice of lattice layouts,

* the ideal direct close of variant R with 10 children accepts on `O`, at the bound of `2^49`
  exported certificates a kind, the claim with the final proof `rProveDirectIdealAt` of the run
  and the certificates `rDirectExportsAt`;
* the prover hands, for each kind, as many certificates as the run's `n − 1` folds have refresh
  folds of the kind (`refreshCount`). A run of 66 steps has one (`refreshCount_r`).

The run is of the reference application `chainApp`, from the zero state. So the hypotheses of
`V1RDirectCloseSoundTen` are met at every permutation by a claim that the verifier accepts.

The binder `circuits` is not read: the instance is the same at any two values of it
(`rSteps_circuits`). -/
def V1RDirectCloseIdealNonVacuousTen : Prop :=
  AtDeployed V1RDirectCloseIdealNonVacuousTenAt

theorem v1RDirectCloseIdealNonVacuousTen : V1RDirectCloseIdealNonVacuousTen := fun _ _ =>
  v1RDirectCloseIdealNonVacuousTenAt _ _ _

/-- The statement of `V1RDirectCloseNonVacuousTen` at a parameter list, a seed and any five
tags. -/
def V1RDirectCloseNonVacuousTenAt (params : List ℕ) (seed : List UInt8) (T : V1Tags) : Prop :=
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
          R.DirectCloseAccepts (rSpot params) (Duplex.poseidonZ Q)
            ⟨ωs.length, z0, ωs.foldl R.scheme.step z0,
              rProveDirectAt 10 ten_children params seed circuits chainApp.block T
                (rLaysTen chainApp.block.fields) words params lat z0 ωs⟩

theorem v1RDirectCloseNonVacuousTenAt (params : List ℕ) (seed : List UInt8) (T : V1Tags) :
    V1RDirectCloseNonVacuousTenAt params seed T :=
  ⟨rStepFits_chain.1, fun circuits words _ hn =>
    rDirectNonVacuous_at 10 ten_children Params.TwoSlot.fits_ten params seed circuits words T
      params (rDeployed_refresh_ten params seed circuits chainApp.block T).2
      (rDeployed_refresh_ten params seed circuits chainApp.block T).1 rRestFits_ten.1
      rStepFits_chain.1 hn⟩

/-- **The hypotheses of `V1RDirectCloseCompleteTen` hold together and its conclusion is not
empty.** The reference block fits on its `field` spans from row 120,278 and column 126,071,
and for every base list, seed, circuits and lane words, at the deployed words and tags
(`rWords`, `rCertTags`), and every `n < q`, there are an initial state and witnesses of a run on
the schedule of `n` steps whose claim with the final proof `rProveDirectAt`, on every choice of
lattice layouts, the clear direct close of deployed variant R with 10 children accepts on Poseidon2.
The run is of the reference application `chainApp`, from the zero state. A run of 66 steps has one
refresh fold (`refreshCount_r`).

The binder `circuits` is not read: the instance is the same at any two values of it
(`rSteps_circuits`). -/
def V1RDirectCloseNonVacuousTen : Prop :=
  AtDeployed V1RDirectCloseNonVacuousTenAt

theorem v1RDirectCloseNonVacuousTen : V1RDirectCloseNonVacuousTen := fun _ _ =>
  v1RDirectCloseNonVacuousTenAt _ _ _

end ProtogaLattice.Tests.TwoSlotRDirectCloseTen

#audit_axioms ProtogaLattice.Tests.TwoSlotRDirectCloseTen.v1RDirectCloseSoundTenAt
#audit_axioms ProtogaLattice.Tests.TwoSlotRDirectCloseTen.v1RDirectCloseSoundTen
#audit_axioms ProtogaLattice.Tests.TwoSlotRDirectCloseTen.v1RDirectCloseIdealCompleteTenAt
#audit_axioms ProtogaLattice.Tests.TwoSlotRDirectCloseTen.v1RDirectCloseIdealCompleteTen
#audit_axioms ProtogaLattice.Tests.TwoSlotRDirectCloseTen.v1RDirectCloseCompleteTenAt
#audit_axioms ProtogaLattice.Tests.TwoSlotRDirectCloseTen.v1RDirectCloseCompleteTen
#audit_axioms ProtogaLattice.Tests.TwoSlotRDirectCloseTen.v1RDirectCloseIdealNonVacuousTenAt
#audit_axioms ProtogaLattice.Tests.TwoSlotRDirectCloseTen.v1RDirectCloseIdealNonVacuousTen
#audit_axioms ProtogaLattice.Tests.TwoSlotRDirectCloseTen.v1RDirectCloseNonVacuousTenAt
#audit_axioms ProtogaLattice.Tests.TwoSlotRDirectCloseTen.v1RDirectCloseNonVacuousTen
