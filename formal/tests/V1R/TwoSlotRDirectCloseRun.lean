import tests.V1R.TwoSlotRDirectClose
import tests.V1R.TwoSlotRHonest

/-!
# The direct close of variant R at its sizes: the honest prover, and the claims with 9 children

Decision record: `paper/decisions/DR-044-direct-close.md`. The direct close is the final proof
of variant R with no tail certificate and no lattice witness: the final verifier is given the
assignments of the uncertified steps and decides each kind's hash accumulator at 134 opened
positions (`rSpot`). Each `def … : Prop` states one claim, and the `theorem` after it proves it
from the library.

* `rScheme_directRunWith`, `rScheme_directIdealRunWith`, `rScheme_directExports`: both final
  verifiers of the direct close accept the prover as a function, at any number of children
  whose honest bound fits its digits, and the prover hands the ideal one a certificate for each
  refresh fold.
* `rProveDirectAt`, `rProveDirectIdealAt`, `rDirectExportsAt`: the honest prover of the direct
  close, as a function of the run.
* `rDirectComplete_at`, `rDirectIdealComplete_at`, `rDirectNonVacuous_at`,
  `rDirectIdealNonVacuous_at`: completeness and its non-vacuity at any number of children with
  the sizes of its refresh circuit.
* `V1RDirectCloseSound`: **knowledge soundness of the ideal direct close of variant R with 9
  children, at most a `2^-54` share of the permutations at `2^64` queries.**
* `V1RDirectCloseIdealComplete`: **the ideal direct close accepts the honest prover on every
  function on the sponge's states.**
* `V1RDirectCloseComplete`: **the clear direct close of deployed variant R accepts the honest
  prover on Poseidon2.**
* `V1RDirectCloseIdealNonVacuous`, `V1RDirectCloseNonVacuous`: both hold on the reference
  block for a run of every length in range; a run of 66 steps has one refresh fold
  (`refreshCount_r`).
-/

namespace ProtogaLattice.Tests.TwoSlotRDirectCloseRun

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
  ProtogaLattice.Tests.TwoSlotRProverExplicit ProtogaLattice.Tests.DirectCloseNumbers
  ProtogaLattice.Tests.TwoSlotRDirectClose
open ProtogaLattice.Params.TwoSlot (limit digitRange)
open ProtogaLattice.RoK.PermQuery

attribute [local instance] fact_nonSquare_v1 fact_towerNonSquare_v1 fact_five_lt_v1

attribute [local instance high] neZero_64

local notation "Q" => Params.v1Modulus

/-! ## The run -/

section Instance

variable (children : ℕ) (hK : children + 1 < 2 ^ 32) (params : List ℕ) (seed : List UInt8)
  (circuits : Slots (LaneStepCircuit Q 64 6 20 21 4)) (B : Block Q 4) (T : V1Tags)
  (Ms : CircuitKind → SideGadget) (lays : Slots (LaneLayoutC 21 (2 ^ 20) 64))
  (words : Slots (List ℕ)) (tags : List ℕ)

local notation "𝐒" => rSteps children hK params seed circuits B T Ms lays words
local notation "𝐑" => rScheme children hK params seed circuits B T Ms lays words

set_option maxRecDepth 100000 in
/-- The clear direct close accepts on `O` the prover as a function, at variant R's sizes: for
any number of children whose honest bound fits its digits, layouts that are complete when given
certificates that the compiled verifier accepts on `O`, and default certificates that it
accepts. -/
theorem rScheme_directRunWith (fits : limit children Params.TwoSlot.cap ≤ digitRange children)
    (O : Block (ZMod Q) 12 4 → Block (ZMod Q) 12 4) (lat : ∀ kind, (𝐒).Layout kind)
    (lay : (∀ k, (𝐑).Cert k) → ∀ kind, (𝐑).Layout kind) (D : ∀ k, (𝐑).Cert k)
    (hlay : ∀ kind, (𝐑).StepCompleteWith kind (fun C => lay C kind) ((𝐑).Verified O))
    (hD : ∀ k, (𝐑).Verified O k (D k))
    (z0 : (𝐒).shape.State) (ωs : List (𝐒).shape.Witness)
    (valid : (𝐑).scheme.ValidRun z0 ωs) (short : ωs.length < Q) :
    (𝐑).DirectCloseAccepts (rSpot tags) O ⟨ωs.length, z0, ωs.foldl (𝐑).scheme.step z0,
      (𝐑).proveDirectWith (rSpot tags) ((𝐒).prover lat) ((𝐑).honestCertifier O rStepCode) lay D
        O z0 ωs⟩ := by
  have hq : Q ≤ 2 ^ 64 := by norm_num [Params.v1Modulus]
  have h5 : 5 ≤ Q := by norm_num [Params.v1Modulus]
  have hC : ∀ x ∈ negaChallenges Q 64 2, x ∈ Params.nega64ChallengeSet.C := fun x hx => by
    rw [Params.nega64ChallengeSet_C]
    exact hx
  have hT : Params.nega64ChallengeSet.T * ((𝐒).b - 1) ≤ Params.TwoSlot.expansion := by
    rw [Params.nega64ChallengeSet_T]
    exact le_refl 128
  exact (𝐑).directClose_complete_explicit (Ds := rSpot tags) hq h5 le_rfl (le_refl 2)
    Params.nega64ChallengeSet hC hT le_rfl fits lat lay D hlay hD
    (rSteps_compiles children hK params seed circuits B T Ms lays words) rStepCode
    (fun _ => rfl)
    (fun kind => (rSystems_degree children hK params seed circuits B T Ms lays words kind).2)
    (fun kind => rNodes_injective _ (rKindTags T kind))
    (fun kind => rCompiled_freshLeaves _ (rKindTags T kind))
    (fun kind => rCompiled_accLeaves _ (rKindTags T kind)) (fun _ => rfl) z0 ωs valid short

set_option maxRecDepth 100000 in
/-- The ideal direct close accepts on `O` the prover as a function with its certificates, at
variant R's sizes: for any number of children whose honest bound fits its digits, layouts that
are complete when given any certificates, and any default certificates. -/
theorem rScheme_directIdealRunWith
    (fits : limit children Params.TwoSlot.cap ≤ digitRange children)
    (O : Block (ZMod Q) 12 4 → Block (ZMod Q) 12 4) (lat : ∀ kind, (𝐒).Layout kind)
    (lay : (∀ k, (𝐑).Cert k) → ∀ kind, (𝐑).Layout kind) (D : ∀ k, (𝐑).Cert k)
    (hlay : ∀ kind, (𝐑).StepCompleteWith kind (fun C => lay C kind) fun _ _ => True)
    (z0 : (𝐒).shape.State) (ωs : List (𝐒).shape.Witness)
    (valid : (𝐑).scheme.ValidRun z0 ωs) (short : ωs.length < Q) (bound : CircuitKind → ℕ)
    (hbound : ∀ kind, refreshCount (𝐒).cap kind (ωs.length - 1) ≤ bound kind) :
    (𝐑).DirectCloseIdealAccepts (rSpot tags) O bound
      (⟨ωs.length, z0, ωs.foldl (𝐑).scheme.step z0,
          (𝐑).proveDirectWith (rSpot tags) ((𝐒).prover lat) ((𝐑).honestCertifier O rStepCode)
            lay D O z0 ωs⟩,
        (𝐑).directExportsWith ((𝐒).prover lat) ((𝐑).honestCertifier O rStepCode) lay D O z0
          ωs) := by
  have hq : Q ≤ 2 ^ 64 := by norm_num [Params.v1Modulus]
  have h5 : 5 ≤ Q := by norm_num [Params.v1Modulus]
  have hC : ∀ x ∈ negaChallenges Q 64 2, x ∈ Params.nega64ChallengeSet.C := fun x hx => by
    rw [Params.nega64ChallengeSet_C]
    exact hx
  have hT : Params.nega64ChallengeSet.T * ((𝐒).b - 1) ≤ Params.TwoSlot.expansion := by
    rw [Params.nega64ChallengeSet_T]
    exact le_refl 128
  exact (𝐑).directClose_ideal_complete_explicit (Ds := rSpot tags) hq h5 le_rfl (le_refl 2)
    Params.nega64ChallengeSet hC hT le_rfl fits lat lay D (fun _ _ => True) hlay
    (fun _ _ _ => trivial) (fun _ => trivial)
    (rSteps_compiles children hK params seed circuits B T Ms lays words) rStepCode
    (fun _ => rfl)
    (fun kind => (rSystems_degree children hK params seed circuits B T Ms lays words kind).2)
    (fun kind => rNodes_injective _ (rKindTags T kind))
    (fun kind => rCompiled_freshLeaves _ (rKindTags T kind))
    (fun kind => rCompiled_accLeaves _ (rKindTags T kind)) (fun _ => rfl) z0 ωs valid short bound
    hbound

set_option maxRecDepth 100000 in
/-- The prover as a function hands the ideal direct close, for each kind, as many certificates
as the run's `n − 1` folds have refresh folds of the kind. -/
theorem rScheme_directExports (fits : limit children Params.TwoSlot.cap ≤ digitRange children)
    (O : Block (ZMod Q) 12 4 → Block (ZMod Q) 12 4) (lat : ∀ kind, (𝐒).Layout kind)
    (lay : (∀ k, (𝐑).Cert k) → ∀ kind, (𝐑).Layout kind) (D : ∀ k, (𝐑).Cert k)
    (hlay : ∀ kind, (𝐑).StepCompleteWith kind (fun C => lay C kind) fun _ _ => True)
    (z0 : (𝐒).shape.State) (ωs : List (𝐒).shape.Witness)
    (valid : (𝐑).scheme.ValidRun z0 ωs) (short : ωs.length < Q) (kind : CircuitKind) :
    ((𝐑).directExportsWith ((𝐒).prover lat) ((𝐑).honestCertifier O rStepCode) lay D O z0 ωs
      kind).length = refreshCount (𝐒).cap kind (ωs.length - 1) := by
  have hq : Q ≤ 2 ^ 64 := by norm_num [Params.v1Modulus]
  have h5 : 5 ≤ Q := by norm_num [Params.v1Modulus]
  have hC : ∀ x ∈ negaChallenges Q 64 2, x ∈ Params.nega64ChallengeSet.C := fun x hx => by
    rw [Params.nega64ChallengeSet_C]
    exact hx
  have hT : Params.nega64ChallengeSet.T * ((𝐒).b - 1) ≤ Params.TwoSlot.expansion := by
    rw [Params.nega64ChallengeSet_T]
    exact le_refl 128
  cases ωs with
  | nil => cases kind <;> rfl
  | cons ω ωs =>
    exact (𝐑).directClose_exports_explicit hq h5 le_rfl (le_refl 2)
      Params.nega64ChallengeSet hC hT le_rfl fits lat lay D (fun _ _ => True) hlay
      (fun _ _ _ => trivial) (fun _ => trivial)
      (rSteps_compiles children hK params seed circuits B T Ms lays words) rStepCode
      (fun _ => rfl)
      (fun kind => (rSystems_degree children hK params seed circuits B T Ms lays words kind).2)
      (fun kind => rNodes_injective _ (rKindTags T kind))
      (fun kind => rCompiled_freshLeaves _ (rKindTags T kind))
      (fun kind => rCompiled_accLeaves _ (rKindTags T kind)) (fun _ => rfl) z0 ω ωs valid short
      kind

end Instance

/-! ## The prover as a function, at any number of children -/

section Provers

variable (children : ℕ) (hK : children + 1 < 2 ^ 32) (params : List ℕ) (seed : List UInt8)
  (circuits : Slots (LaneStepCircuit Q 64 6 20 21 4)) (B : Block Q 4) (T : V1Tags)
  (lays : Slots (LaneLayoutC 21 (2 ^ 20) 64)) (words : Slots (List ℕ)) (tags : List ℕ)

/-- **The honest prover of the clear direct close of deployed variant R on Poseidon2, as a
function of the run**, at `children` children, the lane layouts `lays` and the deciders
`rSpot tags`: the final proof `VariantR.proveDirectWith` of the lattice prover `X.prover lat`,
with the certifier, the layouts and the default certificates of `rProveAt`. It is `none` for the
run of no step. -/
noncomputable def rProveDirectAt
    (lat : ∀ kind, (rSteps children hK params seed circuits B T
      (rSideGadgets children params seed circuits B T) lays words).Layout kind)
    (z0 : (rSteps children hK params seed circuits B T
      (rSideGadgets children params seed circuits B T) lays words).shape.State)
    (ωs : List (rSteps children hK params seed circuits B T
      (rSideGadgets children params seed circuits B T) lays words).shape.Witness) :=
  (rScheme children hK params seed circuits B T (rSideGadgets children params seed circuits B T)
      lays words).proveDirectWith (rSpot tags)
    ((rSteps children hK params seed circuits B T (rSideGadgets children params seed circuits B T)
      lays words).prover lat)
    ((rScheme children hK params seed circuits B T
      (rSideGadgets children params seed circuits B T) lays words).honestCertifier
        (Duplex.poseidonZ Q) rStepCode)
    (rDeployedLayoutWith children hK params seed circuits B T lays words)
    (rBaseCert children hK params seed circuits B T _ lays words (Duplex.poseidonZ Q))
    (Duplex.poseidonZ Q) z0 ωs

/-- **The honest prover of the ideal direct close of variant R on `O`, as a function of the
run**: the final proof `VariantR.proveDirectWith` of the lattice prover `X.prover lat`, with
the certifier, the layouts and the default certificates of `rProveIdealAt`. It is `none` for
the run of no step. -/
noncomputable def rProveDirectIdealAt (O : Block (ZMod Q) 12 4 → Block (ZMod Q) 12 4)
    (lat : ∀ kind, (rSteps children hK params seed circuits B T
      (rIdealSides children params seed circuits B T) lays words).Layout kind)
    (z0 : (rSteps children hK params seed circuits B T
      (rIdealSides children params seed circuits B T) lays words).shape.State)
    (ωs : List (rSteps children hK params seed circuits B T
      (rIdealSides children params seed circuits B T) lays words).shape.Witness) :=
  (rScheme children hK params seed circuits B T (rIdealSides children params seed circuits B T)
      lays words).proveDirectWith (rSpot tags)
    ((rSteps children hK params seed circuits B T (rIdealSides children params seed circuits B T)
      lays words).prover lat)
    ((rScheme children hK params seed circuits B T
      (rIdealSides children params seed circuits B T) lays words).honestCertifier O rStepCode)
    (rIdealLayoutWith children hK params seed circuits B T lays words)
    (rBaseCert children hK params seed circuits B T _ lays words O)
    O z0 ωs

/-- **The certificates that the honest prover hands the ideal direct close on `O`**: those of
the refresh folds of the run of `rProveDirectIdealAt`, in the order of the run. -/
noncomputable def rDirectExportsAt (O : Block (ZMod Q) 12 4 → Block (ZMod Q) 12 4)
    (lat : ∀ kind, (rSteps children hK params seed circuits B T
      (rIdealSides children params seed circuits B T) lays words).Layout kind)
    (z0 : (rSteps children hK params seed circuits B T
      (rIdealSides children params seed circuits B T) lays words).shape.State)
    (ωs : List (rSteps children hK params seed circuits B T
      (rIdealSides children params seed circuits B T) lays words).shape.Witness) :=
  (rScheme children hK params seed circuits B T (rIdealSides children params seed circuits B T)
      lays words).directExportsWith
    ((rSteps children hK params seed circuits B T (rIdealSides children params seed circuits B T)
      lays words).prover lat)
    ((rScheme children hK params seed circuits B T
      (rIdealSides children params seed circuits B T) lays words).honestCertifier O rStepCode)
    (rIdealLayoutWith children hK params seed circuits B T lays words)
    (rBaseCert children hK params seed circuits B T _ lays words O)
    O z0 ωs

/-- **The clear direct close on Poseidon2 accepts `rProveDirectAt`**, at any number of children
whose honest bound fits its digits, on the span layouts after the refresh circuit's `rows` rows
and `fin` columns, for every block that fits there with its spans and every valid run of fewer
than `q` steps. -/
theorem rDirectComplete_at (fitsK : limit children Params.TwoSlot.cap ≤ digitRange children)
    {rows fin : ℕ}
    (hrows : (rRows (rFolds children hK params seed circuits B .refresh)
      (rTags children params seed circuits B T)
      (rSideGadgets children params seed circuits B T .refresh)).length = rows)
    (hend : rEnd (rFolds children hK params seed circuits B .refresh)
      (rTags children params seed circuits B T)
      (rSideGadgets children params seed circuits B T .refresh) = fin)
    (hle : 120270 ≤ rows) (hfin : 126062 ≤ fin) (spans : List Span)
    (fits : RStepFits (4 + 4 + rows) (1 + 4 + 4 + fin) B spans)
    (lat : ∀ kind, (rSteps children hK params seed circuits B T
      (rSideGadgets children params seed circuits B T)
      (rSpanLays 126071 (1 + 4 + 4 + fin) spans) words).Layout kind)
    (z0 : (rSteps children hK params seed circuits B T
      (rSideGadgets children params seed circuits B T)
      (rSpanLays 126071 (1 + 4 + 4 + fin) spans) words).shape.State)
    (ωs : List (rSteps children hK params seed circuits B T
      (rSideGadgets children params seed circuits B T)
      (rSpanLays 126071 (1 + 4 + 4 + fin) spans) words).shape.Witness)
    (valid : (rScheme children hK params seed circuits B T
      (rSideGadgets children params seed circuits B T)
      (rSpanLays 126071 (1 + 4 + 4 + fin) spans) words).scheme.ValidRun z0 ωs)
    (short : ωs.length < Q) :
    (rScheme children hK params seed circuits B T
      (rSideGadgets children params seed circuits B T)
      (rSpanLays 126071 (1 + 4 + 4 + fin) spans) words).DirectCloseAccepts (rSpot tags)
        (Duplex.poseidonZ Q)
      ⟨ωs.length, z0, ωs.foldl (rScheme children hK params seed circuits B T
      (rSideGadgets children params seed circuits B T)
      (rSpanLays 126071 (1 + 4 + 4 + fin) spans) words).scheme.step z0,
        rProveDirectAt children hK params seed circuits B T
          (rSpanLays 126071 (1 + 4 + 4 + fin) spans) words tags lat z0 ωs⟩ :=
  rScheme_directRunWith children hK params seed circuits B T _
    (rSpanLays 126071 (1 + 4 + 4 + fin) spans) words tags fitsK (Duplex.poseidonZ Q) lat _ _
    (rDeployed_complete_with children hK params seed circuits B T hrows hend hle hfin spans words
      fits)
    (rBaseCert_verified children hK params seed circuits B T _
      (rSpanLays 126071 (1 + 4 + 4 + fin) spans) words (Duplex.poseidonZ Q))
    z0 ωs valid short

/-- **The ideal direct close accepts `rProveDirectIdealAt` with `rDirectExportsAt` on every
function `O`**, at any number of children whose honest bound fits its digits, on the span
layouts after the ideal refresh circuit's `rows` rows and `fin` columns, for every block that
fits there with its spans, every valid run of fewer than `q` steps and every bound that is at
least each kind's number of refresh folds. The prover hands a certificate for each refresh
fold. -/
theorem rDirectIdealComplete_at
    (fitsK : limit children Params.TwoSlot.cap ≤ digitRange children) {rows fin : ℕ}
    (hrows : (rRows (rFolds children hK params seed circuits B .refresh)
      (rTags children params seed circuits B T)
      (rIdealSides children params seed circuits B T .refresh)).length = rows)
    (hend : rEnd (rFolds children hK params seed circuits B .refresh)
      (rTags children params seed circuits B T)
      (rIdealSides children params seed circuits B T .refresh) = fin)
    (hle : 120270 ≤ rows) (hfin : 126062 ≤ fin) (spans : List Span)
    (fits : RStepFits (4 + 4 + rows) (1 + 4 + 4 + fin) B spans)
    (O : Block (ZMod Q) 12 4 → Block (ZMod Q) 12 4)
    (lat : ∀ kind, (rSteps children hK params seed circuits B T
      (rIdealSides children params seed circuits B T)
      (rSpanLays 126071 (1 + 4 + 4 + fin) spans) words).Layout kind)
    (z0 : (rSteps children hK params seed circuits B T
      (rIdealSides children params seed circuits B T)
      (rSpanLays 126071 (1 + 4 + 4 + fin) spans) words).shape.State)
    (ωs : List (rSteps children hK params seed circuits B T
      (rIdealSides children params seed circuits B T)
      (rSpanLays 126071 (1 + 4 + 4 + fin) spans) words).shape.Witness)
    (valid : (rScheme children hK params seed circuits B T
      (rIdealSides children params seed circuits B T)
      (rSpanLays 126071 (1 + 4 + 4 + fin) spans) words).scheme.ValidRun z0 ωs)
    (short : ωs.length < Q) (bound : CircuitKind → ℕ)
    (hbound : ∀ kind, refreshCount 64 kind (ωs.length - 1) ≤ bound kind) :
    (rScheme children hK params seed circuits B T
      (rIdealSides children params seed circuits B T)
      (rSpanLays 126071 (1 + 4 + 4 + fin) spans) words).DirectCloseIdealAccepts (rSpot tags) O bound
      (⟨ωs.length, z0, ωs.foldl (rScheme children hK params seed circuits B T
      (rIdealSides children params seed circuits B T)
      (rSpanLays 126071 (1 + 4 + 4 + fin) spans) words).scheme.step z0,
          rProveDirectIdealAt children hK params seed circuits B T
            (rSpanLays 126071 (1 + 4 + 4 + fin) spans) words tags O lat z0 ωs⟩,
        rDirectExportsAt children hK params seed circuits B T
          (rSpanLays 126071 (1 + 4 + 4 + fin) spans) words O lat z0 ωs) ∧
      ∀ kind, (rDirectExportsAt children hK params seed circuits B T
        (rSpanLays 126071 (1 + 4 + 4 + fin) spans) words O lat z0 ωs kind).length =
          refreshCount 64 kind (ωs.length - 1) :=
  ⟨rScheme_directIdealRunWith children hK params seed circuits B T _
      (rSpanLays 126071 (1 + 4 + 4 + fin) spans) words tags fitsK O lat _ _
      (rIdealStep_complete_with children hK params seed circuits B T hrows hend hle hfin spans
        words fits)
      z0 ωs valid short bound hbound,
    rScheme_directExports children hK params seed circuits B T _
      (rSpanLays 126071 (1 + 4 + 4 + fin) spans) words fitsK O lat _ _
      (rIdealStep_complete_with children hK params seed circuits B T hrows hend hle hfin spans
        words fits)
      z0 ωs valid short⟩

end Provers

/-! ## The honest prover on the reference block, at any number of children -/

section Reference

variable (children : ℕ) (hK : children + 1 < 2 ^ 32)
  (fitsK : limit children Params.TwoSlot.cap ≤ digitRange children) {rows fin : ℕ}
  (params : List ℕ) (seed : List UInt8) (circuits : Slots (LaneStepCircuit Q 64 6 20 21 4))
  (words : Slots (List ℕ)) (T : V1Tags) (tags : List ℕ)

include fitsK in
/-- For every `n < q` there is a valid run of `n` steps of the reference application whose
claim with `rProveDirectAt`, on any lattice layouts, the clear direct close accepts on
Poseidon2: at any number of children whose honest bound fits its digits, when the reference
block fits after the deployed refresh circuit's `rows` rows and `fin` columns. -/
theorem rDirectNonVacuous_at
    (hrows : (rRows (rFolds children hK params seed circuits chainApp.block .refresh)
      (rTags children params seed circuits chainApp.block T)
      (rSideGadgets children params seed circuits chainApp.block T .refresh)).length = rows)
    (hend : rEnd (rFolds children hK params seed circuits chainApp.block .refresh)
      (rTags children params seed circuits chainApp.block T)
      (rSideGadgets children params seed circuits chainApp.block T .refresh) = fin)
    (hle : 120270 ≤ rows) (hfin : 126062 ≤ fin)
    (fits : RStepFits (4 + 4 + rows) (1 + 4 + 4 + fin) chainApp.block chainApp.block.fields)
    {n : ℕ} (hn : n < Q) :
    let X := (rSteps children hK params seed circuits chainApp.block T
      (rSideGadgets children params seed circuits chainApp.block T)
      (rSpanLays 126071 (1 + 4 + 4 + fin) chainApp.block.fields) words)
    let R := (rScheme children hK params seed circuits chainApp.block T
      (rSideGadgets children params seed circuits chainApp.block T)
      (rSpanLays 126071 (1 + 4 + 4 + fin) chainApp.block.fields) words)
    ∃ (z0 : X.shape.State) (ωs : List X.shape.Witness),
      ωs.length = n ∧ R.scheme.ValidRun z0 ωs ∧ ∀ lat : ∀ kind, X.Layout kind,
        R.DirectCloseAccepts (rSpot tags) (Duplex.poseidonZ Q)
          ⟨ωs.length, z0, ωs.foldl R.scheme.step z0,
            rProveDirectAt children hK params seed circuits chainApp.block T
              (rSpanLays 126071 (1 + 4 + 4 + fin) chainApp.block.fields) words tags lat z0
              ωs⟩ := by
  intro X R
  obtain ⟨ωs, hlen, hrun⟩ := exists_validRun R.scheme chainApp.witness
    (fun z => (chainApp.block_complete z).1) n fun _ => 0
  exact ⟨fun _ => 0, ωs, hlen, hrun, fun lat =>
    rDirectComplete_at children hK params seed circuits chainApp.block T words tags fitsK hrows
      hend hle hfin chainApp.block.fields fits lat _ ωs hrun (hlen ▸ hn)⟩

include fitsK in
/-- For every function `O` and every `n ≤ 65 · 2^49` there is a valid run of `n` steps of the
reference application whose claim with `rProveDirectIdealAt` and `rDirectExportsAt`, on any
lattice layouts, the ideal direct close accepts on `O` at the bound `2^49`, with as many
certificates a kind as refresh folds: at any number of children whose honest bound fits its
digits, when the reference block fits after the ideal refresh circuit's `rows` rows and `fin`
columns. -/
theorem rDirectIdealNonVacuous_at
    (hrows : (rRows (rFolds children hK params seed circuits chainApp.block .refresh)
      (rTags children params seed circuits chainApp.block T)
      (rIdealSides children params seed circuits chainApp.block T .refresh)).length = rows)
    (hend : rEnd (rFolds children hK params seed circuits chainApp.block .refresh)
      (rTags children params seed circuits chainApp.block T)
      (rIdealSides children params seed circuits chainApp.block T .refresh) = fin)
    (hle : 120270 ≤ rows) (hfin : 126062 ≤ fin)
    (fits : RStepFits (4 + 4 + rows) (1 + 4 + 4 + fin) chainApp.block chainApp.block.fields)
    (O : Block (ZMod Q) 12 4 → Block (ZMod Q) 12 4) {n : ℕ} (hn : n ≤ 65 * 2 ^ 49) :
    let X := (rSteps children hK params seed circuits chainApp.block T
      (rIdealSides children params seed circuits chainApp.block T)
      (rSpanLays 126071 (1 + 4 + 4 + fin) chainApp.block.fields) words)
    let R := (rScheme children hK params seed circuits chainApp.block T
      (rIdealSides children params seed circuits chainApp.block T)
      (rSpanLays 126071 (1 + 4 + 4 + fin) chainApp.block.fields) words)
    ∃ (z0 : X.shape.State) (ωs : List X.shape.Witness),
      ωs.length = n ∧ R.scheme.ValidRun z0 ωs ∧ ∀ lat : ∀ kind, X.Layout kind,
        R.DirectCloseIdealAccepts (rSpot tags) O (fun _ => 2 ^ 49)
          (⟨ωs.length, z0, ωs.foldl R.scheme.step z0,
              rProveDirectIdealAt children hK params seed circuits chainApp.block T
                (rSpanLays 126071 (1 + 4 + 4 + fin) chainApp.block.fields) words tags O lat z0
                ωs⟩,
            rDirectExportsAt children hK params seed circuits chainApp.block T
              (rSpanLays 126071 (1 + 4 + 4 + fin) chainApp.block.fields) words O lat z0 ωs) ∧
        ∀ kind, (rDirectExportsAt children hK params seed circuits chainApp.block T
          (rSpanLays 126071 (1 + 4 + 4 + fin) chainApp.block.fields) words O lat z0
            ωs kind).length = refreshCount 64 kind (n - 1) := by
  intro X R
  obtain ⟨ωs, hlen, hrun⟩ := exists_validRun R.scheme chainApp.witness
    (fun z => (chainApp.block_complete z).1) n fun _ => 0
  have hq : ωs.length < Q :=
    hlen ▸ lt_of_le_of_lt hn (by rw [Params.v1Modulus_eq]; norm_num)
  refine ⟨fun _ => 0, ωs, hlen, hrun, fun lat => ?_⟩
  have h := rDirectIdealComplete_at children hK params seed circuits chainApp.block T words tags
    fitsK hrows hend hle hfin chainApp.block.fields fits O lat _ ωs hrun hq (fun _ => 2 ^ 49)
    fun kind => refreshCount_run kind (hlen ▸ hn)
  exact ⟨h.1, fun kind => hlen ▸ h.2 kind⟩

end Reference

/-! ## The claims with 9 children -/

open Classical in
/-- The statement of `V1RDirectCloseSound` at a parameter list, a seed and any five tags. -/
def V1RDirectCloseSoundAt (params : List ℕ) (seed : List UInt8) (T : V1Tags) : Prop :=
  ∀ (circuits : Slots (LaneStepCircuit Q 64 6 20 21 4))
    (B : Block Q 4) (lays : Slots (LaneLayoutC 21 (2 ^ 20) 64))
    (words : Slots (List ℕ)), 314309 + B.rows.length ≤ 2 ^ 26 →
    let R := rScheme 9 nine_children params seed circuits B T
      (rIdealSides 9 params seed circuits B T) lays words
    let L := rIdealLayout 9 nine_children params seed circuits B T lays words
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

theorem v1RDirectCloseSoundAt (params : List ℕ) (seed : List UInt8) (T : V1Tags) :
    V1RDirectCloseSoundAt params seed T := by
  intro circuits B lays words hR R L A n hA hn bound hb
  have sound := fun kind => rIdealStep_sound 9 nine_children params seed circuits B T
    lays words (rIdeal_refresh params seed circuits B T).2 (by norm_num) (by omega) kind
  have ranged := rIdealStep_ranged 9 nine_children params seed circuits B T lays words
  have h := rDirect_sound 9 nine_children params seed circuits B T _ lays words params L
    sound ranged A hA hn bound hb
  exact ⟨h.1, h.2, rDirectError_values.1 _ _, fun ε hcol =>
    rDirect_history 9 nine_children params seed circuits B T _ lays words params L sound
      ranged A hA hn bound hb hcol⟩

/-- **Knowledge soundness of the ideal direct close of variant R with 9 children**, in the
random permutation model of the certificates and of the spot-check deciders. The instance is
that of `V1RIdealSound`: rank 17, a key of `2^20` ring elements, `2^26` rows, `2^21` columns,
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
`rCertTags`), and a block whose rows from row 314,309 end within `2^26`. For every adversary of
at most `n ≤ 2^64` forward and backward queries to `σ` and every bound of at most `2^49`
exported certificates a kind:

* the permutations `σ` on which the verifier accepts the adversary's claim and the extractor,
  on the trace of the adversary and the verifier, returns neither the witnesses of a valid run
  of the claim's length from the claim's first state to its last nor a collision of a fixed
  Poseidon2 sponge on two different lists of elements are at most an `rDirectError` share, at
  134 positions and the adversary's and the verifier's queries;
* that share is below `2^-54`, and at `2^64` queries of the adversary the bound is above
  `2^-55` at every export bound. At 133 positions the bound at `2^49` exported certificates a
  kind is above `2^-54` (`rDirectError_values`): 134 is the least number of positions for which
  this closed form of the bound is below `2^-54`. These are values of the bound, and no attack
  is shown;
* for every `ε` that bounds the share on which the verifier accepts and the extractor returns
  such a collision, the share on which the verifier accepts and the extractor does not return
  the witnesses of a valid run is at most `rDirectError + ε`.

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
def V1RDirectCloseSound : Prop :=
  AtDeployed V1RDirectCloseSoundAt

theorem v1RDirectCloseSound : V1RDirectCloseSound := fun _ _ =>
  v1RDirectCloseSoundAt _ _ _

/-- The statement of `V1RDirectCloseIdealComplete` at a parameter list, a seed and any five
tags. -/
def V1RDirectCloseIdealCompleteAt (params : List ℕ) (seed : List UInt8) (T : V1Tags) :
    Prop :=
  ∀ (circuits : Slots (LaneStepCircuit Q 64 6 20 21 4))
    (B : Block Q 4) (spans : List Span) (words : Slots (List ℕ)),
    RStepFits 314309 330810 B spans →
    let X := rSteps 9 nine_children params seed circuits B T
      (rIdealSides 9 params seed circuits B T) (rIdealLays spans) words
    let R := rScheme 9 nine_children params seed circuits B T
      (rIdealSides 9 params seed circuits B T) (rIdealLays spans) words
    ∀ (O : Block (ZMod Q) 12 4 → Block (ZMod Q) 12 4) (lat : ∀ kind, X.Layout kind)
      (z0 : X.shape.State) (ωs : List X.shape.Witness),
      R.scheme.ValidRun z0 ωs → ωs.length < Q →
      ∀ bound : CircuitKind → ℕ,
        (∀ kind, refreshCount 64 kind (ωs.length - 1) ≤ bound kind) →
        R.DirectCloseIdealAccepts (rSpot params) O bound
          (⟨ωs.length, z0, ωs.foldl R.scheme.step z0,
              rProveDirectIdealAt 9 nine_children params seed circuits B T
                (rIdealLays spans) words params O lat z0 ωs⟩,
            rDirectExportsAt 9 nine_children params seed circuits B T (rIdealLays spans) words
              O lat z0 ωs) ∧
        ∀ kind, (rDirectExportsAt 9 nine_children params seed circuits B T (rIdealLays spans)
          words O lat z0 ωs kind).length = refreshCount 64 kind (ωs.length - 1)

theorem v1RDirectCloseIdealCompleteAt (params : List ℕ) (seed : List UInt8) (T : V1Tags) :
    V1RDirectCloseIdealCompleteAt params seed T :=
  fun circuits B spans words fits O lat z0 ωs valid short bound hbound =>
    rDirectIdealComplete_at 9 nine_children params seed circuits B T words params
      Params.TwoSlot.fits_nine (rIdeal_refresh params seed circuits B T).2
      (rIdeal_refresh params seed circuits B T).1 (by norm_num) (by norm_num) spans fits
      O lat z0 ωs valid short bound hbound

/-- **The ideal direct close of variant R with 9 children accepts the honest prover as a
function, on every function on the sponge's states**, so on every permutation. The instance is
that of `V1RDirectCloseSound`. Take any base list and seed, at the deployed words and tags
(`rWords`, `rCertTags`), and a block that fits the ideal circuits with its spans from row
314,309 and column 330,810. For every valid run of fewer than `q` steps and every function `O`,
the ideal direct close accepts on `O` the claim with the final proof `rProveDirectIdealAt` of
the run and the certificates `rDirectExportsAt`, at every bound that is at least each kind's
number of refresh folds among the run's `n − 1` folds, and the prover hands exactly that many
certificates a kind.

`rProveDirectIdealAt` picks nothing among what exists: each certificate is the output of
`CompiledStep.prove` on `O`, each assignment is the one the step circuit's layout writes, and
each spot opening is `CompiledStep.spotOpen` of the accumulator's witness. The lattice prover's
layouts `lat` are an argument. No hypothesis is left on a step circuit, a fold, a certificate
or a system's degree.

The binder `circuits` is not read: the instance is the same at any two values of it
(`rSteps_circuits`). -/
def V1RDirectCloseIdealComplete : Prop :=
  AtDeployed V1RDirectCloseIdealCompleteAt

theorem v1RDirectCloseIdealComplete : V1RDirectCloseIdealComplete := fun _ _ =>
  v1RDirectCloseIdealCompleteAt _ _ _

/-- The statement of `V1RDirectCloseComplete` at a parameter list, a seed and any five tags. -/
def V1RDirectCloseCompleteAt (params : List ℕ) (seed : List UInt8) (T : V1Tags) : Prop :=
  ∀ (circuits : Slots (LaneStepCircuit Q 64 6 20 21 4))
    (B : Block Q 4) (spans : List Span) (words : Slots (List ℕ)),
    RStepFits 1374051 1445848 B spans →
    let X := rSteps 9 nine_children params seed circuits B T
      (rSideGadgets 9 params seed circuits B T) (rLays spans) words
    let R := rScheme 9 nine_children params seed circuits B T
      (rSideGadgets 9 params seed circuits B T) (rLays spans) words
    ∀ (lat : ∀ kind, X.Layout kind) (z0 : X.shape.State) (ωs : List X.shape.Witness),
      R.scheme.ValidRun z0 ωs → ωs.length < Q →
      R.DirectCloseAccepts (rSpot params) (Duplex.poseidonZ Q)
        ⟨ωs.length, z0, ωs.foldl R.scheme.step z0,
          rProveDirectAt 9 nine_children params seed circuits B T (rLays spans) words
            params lat z0 ωs⟩

theorem v1RDirectCloseCompleteAt (params : List ℕ) (seed : List UInt8) (T : V1Tags) :
    V1RDirectCloseCompleteAt params seed T :=
  fun circuits B spans words fits lat z0 ωs valid short =>
    rDirectComplete_at 9 nine_children params seed circuits B T words params
      Params.TwoSlot.fits_nine (rDeployed_refresh params seed circuits B T).2
      (rDeployed_refresh params seed circuits B T).1 (by norm_num) (by norm_num) spans fits
      lat z0 ωs valid short

/-- **Completeness of the clear direct close of deployed variant R with 9 children on
Poseidon2, for the honest prover as a function.** The step circuits are the deployed ones of
`V1RCompleteExplicit`, whose refresh circuit verifies its certificate. Take any base list and
seed, at the deployed words and tags (`rWords`, `rCertTags`), and a block that fits with its
spans from row 1,374,051 and column 1,445,848. For every valid run of fewer than `q` steps, the
clear final verifier of the direct close `DirectCloseAccepts` accepts on Poseidon2 the claim
with the final proof `rProveDirectAt` of the run.

`rProveDirectAt` picks nothing among what exists: each certificate is the output of
`CompiledStep.prove`, the refresh circuit's certificate columns are those of the certificate of
its fold, each assignment is the one the step circuit's layout writes, and each spot opening is
`CompiledStep.spotOpen` of the accumulator's witness. The lattice prover's layouts `lat` are an
argument. No hypothesis is left on a step circuit, a fold, a certificate or a system's degree.

The permutation of the certificates and of the spot-check deciders is Poseidon2 here, the one
of the step circuits: this is not a statement on a random permutation.

The binder `circuits` is not read: the instance is the same at any two values of it
(`rSteps_circuits`). -/
def V1RDirectCloseComplete : Prop :=
  AtDeployed V1RDirectCloseCompleteAt

theorem v1RDirectCloseComplete : V1RDirectCloseComplete := fun _ _ =>
  v1RDirectCloseCompleteAt _ _ _

/-- The statement of `V1RDirectCloseIdealNonVacuous` at a parameter list, a seed and any five
tags. -/
def V1RDirectCloseIdealNonVacuousAt (params : List ℕ) (seed : List UInt8) (T : V1Tags) :
    Prop :=
  RStepFits 314309 330810 chainApp.block chainApp.block.fields ∧
    ∀ (circuits : Slots (LaneStepCircuit Q 64 6 20 21 4))
      (words : Slots (List ℕ)) (O : Block (ZMod Q) 12 4 → Block (ZMod Q) 12 4)
      (n : ℕ), n ≤ 65 * 2 ^ 49 →
      let X := rSteps 9 nine_children params seed circuits chainApp.block T
        (rIdealSides 9 params seed circuits chainApp.block T)
        (rIdealLays chainApp.block.fields) words
      let R := rScheme 9 nine_children params seed circuits chainApp.block T
        (rIdealSides 9 params seed circuits chainApp.block T)
        (rIdealLays chainApp.block.fields) words
      ∃ (z0 : X.shape.State) (ωs : List X.shape.Witness),
        ωs.length = n ∧ R.scheme.ValidRun z0 ωs ∧ ∀ lat : ∀ kind, X.Layout kind,
          R.DirectCloseIdealAccepts (rSpot params) O (fun _ => 2 ^ 49)
            (⟨ωs.length, z0, ωs.foldl R.scheme.step z0,
                rProveDirectIdealAt 9 nine_children params seed circuits chainApp.block T
                  (rIdealLays chainApp.block.fields) words params O lat z0 ωs⟩,
              rDirectExportsAt 9 nine_children params seed circuits chainApp.block T
                (rIdealLays chainApp.block.fields) words O lat z0 ωs) ∧
          ∀ kind, (rDirectExportsAt 9 nine_children params seed circuits chainApp.block T
            (rIdealLays chainApp.block.fields) words O lat z0 ωs kind).length =
              refreshCount 64 kind (n - 1)

theorem v1RDirectCloseIdealNonVacuousAt (params : List ℕ) (seed : List UInt8) (T : V1Tags) :
    V1RDirectCloseIdealNonVacuousAt params seed T :=
  ⟨rIdealFits_chain, fun circuits words O _ hn =>
    rDirectIdealNonVacuous_at 9 nine_children Params.TwoSlot.fits_nine params seed circuits
      words T params (rIdeal_refresh params seed circuits chainApp.block T).2
      (rIdeal_refresh params seed circuits chainApp.block T).1 (by norm_num) (by norm_num)
      rIdealFits_chain O hn⟩

/-- **The hypotheses of `V1RDirectCloseIdealComplete` hold together and its conclusion is not
empty.** The reference block fits the ideal circuits on its `field` spans from row 314,309 and
column 330,810. For every base list, seed, circuits and lane words, at the deployed words and
tags (`rWords`, `rCertTags`), every function `O` on the sponge's states, so every permutation,
and every `n ≤ 65 · 2^49`, there are an initial state and witnesses of a valid run of `n` steps
such that, for every choice of lattice layouts,

* the ideal direct close of variant R with 9 children accepts on `O`, at the bound of `2^49`
  exported certificates a kind, the claim with the final proof `rProveDirectIdealAt` of the run
  and the certificates `rDirectExportsAt`;
* the prover hands, for each kind, as many certificates as the run's `n − 1` folds have refresh
  folds of the kind (`refreshCount`). A run of 66 steps has one (`refreshCount_r`).

The run is of the reference application `chainApp`, from the zero state. So the hypotheses of
`V1RDirectCloseSound` are met at every permutation by a claim that the verifier accepts.

The binder `circuits` is not read: the instance is the same at any two values of it
(`rSteps_circuits`). -/
def V1RDirectCloseIdealNonVacuous : Prop :=
  AtDeployed V1RDirectCloseIdealNonVacuousAt

theorem v1RDirectCloseIdealNonVacuous : V1RDirectCloseIdealNonVacuous := fun _ _ =>
  v1RDirectCloseIdealNonVacuousAt _ _ _

/-- The statement of `V1RDirectCloseNonVacuous` at a parameter list, a seed and any five
tags. -/
def V1RDirectCloseNonVacuousAt (params : List ℕ) (seed : List UInt8) (T : V1Tags) : Prop :=
  RStepFits 1374051 1445848 chainApp.block chainApp.block.fields ∧
    ∀ (circuits : Slots (LaneStepCircuit Q 64 6 20 21 4))
      (words : Slots (List ℕ)) (n : ℕ), n < Q →
      let X := rSteps 9 nine_children params seed circuits chainApp.block T
        (rSideGadgets 9 params seed circuits chainApp.block T)
        (rLays chainApp.block.fields) words
      let R := rScheme 9 nine_children params seed circuits chainApp.block T
        (rSideGadgets 9 params seed circuits chainApp.block T)
        (rLays chainApp.block.fields) words
      ∃ (z0 : X.shape.State) (ωs : List X.shape.Witness),
        ωs.length = n ∧ R.scheme.ValidRun z0 ωs ∧ ∀ lat : ∀ kind, X.Layout kind,
          R.DirectCloseAccepts (rSpot params) (Duplex.poseidonZ Q)
            ⟨ωs.length, z0, ωs.foldl R.scheme.step z0,
              rProveDirectAt 9 nine_children params seed circuits chainApp.block T
                (rLays chainApp.block.fields) words params lat z0 ωs⟩

theorem v1RDirectCloseNonVacuousAt (params : List ℕ) (seed : List UInt8) (T : V1Tags) :
    V1RDirectCloseNonVacuousAt params seed T :=
  ⟨rStepFits_chain.1, fun circuits words _ hn =>
    rDirectNonVacuous_at 9 nine_children Params.TwoSlot.fits_nine params seed circuits words T
      params (rDeployed_refresh params seed circuits chainApp.block T).2
      (rDeployed_refresh params seed circuits chainApp.block T).1 (by norm_num) (by norm_num)
      rStepFits_chain.1 hn⟩

/-- **The hypotheses of `V1RDirectCloseComplete` hold together and its conclusion is not
empty.** The reference block fits on its `field` spans from row 1,374,051 and column 1,445,848,
and for every base list, seed, circuits and lane words, at the deployed words and tags
(`rWords`, `rCertTags`), and every `n < q`, there are an initial state and witnesses of a valid
run of `n` steps whose claim with the final proof `rProveDirectAt`, on every choice of lattice
layouts, the clear direct close of deployed variant R with 9 children accepts on Poseidon2.
The run is of the reference application `chainApp`, from the zero state. A run of 66 steps has
one refresh fold (`refreshCount_r`).

The binder `circuits` is not read: the instance is the same at any two values of it
(`rSteps_circuits`). -/
def V1RDirectCloseNonVacuous : Prop :=
  AtDeployed V1RDirectCloseNonVacuousAt

theorem v1RDirectCloseNonVacuous : V1RDirectCloseNonVacuous := fun _ _ =>
  v1RDirectCloseNonVacuousAt _ _ _

end ProtogaLattice.Tests.TwoSlotRDirectCloseRun

#audit_axioms ProtogaLattice.Tests.TwoSlotRDirectCloseRun.rScheme_directRunWith
#audit_axioms ProtogaLattice.Tests.TwoSlotRDirectCloseRun.rScheme_directIdealRunWith
#audit_axioms ProtogaLattice.Tests.TwoSlotRDirectCloseRun.rScheme_directExports
#audit_axioms ProtogaLattice.Tests.TwoSlotRDirectCloseRun.rDirectComplete_at
#audit_axioms ProtogaLattice.Tests.TwoSlotRDirectCloseRun.rDirectIdealComplete_at
#audit_axioms ProtogaLattice.Tests.TwoSlotRDirectCloseRun.rDirectNonVacuous_at
#audit_axioms ProtogaLattice.Tests.TwoSlotRDirectCloseRun.rDirectIdealNonVacuous_at
#audit_axioms ProtogaLattice.Tests.TwoSlotRDirectCloseRun.v1RDirectCloseSoundAt
#audit_axioms ProtogaLattice.Tests.TwoSlotRDirectCloseRun.v1RDirectCloseSound
#audit_axioms ProtogaLattice.Tests.TwoSlotRDirectCloseRun.v1RDirectCloseIdealCompleteAt
#audit_axioms ProtogaLattice.Tests.TwoSlotRDirectCloseRun.v1RDirectCloseIdealComplete
#audit_axioms ProtogaLattice.Tests.TwoSlotRDirectCloseRun.v1RDirectCloseCompleteAt
#audit_axioms ProtogaLattice.Tests.TwoSlotRDirectCloseRun.v1RDirectCloseComplete
#audit_axioms ProtogaLattice.Tests.TwoSlotRDirectCloseRun.v1RDirectCloseIdealNonVacuousAt
#audit_axioms ProtogaLattice.Tests.TwoSlotRDirectCloseRun.v1RDirectCloseIdealNonVacuous
#audit_axioms ProtogaLattice.Tests.TwoSlotRDirectCloseRun.v1RDirectCloseNonVacuousAt
#audit_axioms ProtogaLattice.Tests.TwoSlotRDirectCloseRun.v1RDirectCloseNonVacuous

#audit_explicit ProtogaLattice.Tests.TwoSlotRDirectCloseRun.rProveDirectAt
#audit_explicit ProtogaLattice.Tests.TwoSlotRDirectCloseRun.rProveDirectIdealAt
#audit_explicit ProtogaLattice.Tests.TwoSlotRDirectCloseRun.rDirectExportsAt
