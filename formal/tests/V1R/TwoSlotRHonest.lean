import ProtogaLattice.Proofs.IVC.Scheme.TwoSlotRProverQueries
import ProtogaLattice.Proofs.Circuits.Assembly.ChainAppUnique
import tests.V1R.TwoSlotRProverExplicit

/-!
# Variant R at its sizes: the honest prover as an adversary of the ideal scheme

Decision record: `paper/decisions/DR-041-refresh-certificate.md`, section 7 (variant R) and
"Security argument". `V1RIdealSound` (`tests.V1R.TwoSlotRIdealRun`) is a statement about every
computation of at most `2^64` queries. This file shows that its hypotheses are met by a
computation whose claim the ideal final verifier accepts on every permutation: one that returns
the claim of the honest prover as a function, `rProveIdeal`, for a run of 66 steps, which has
one refresh fold. Each `def … : Prop` states one claim, and the `theorem` after it proves it
from the library.

* `rProveCalls`, `rCommitCalls`: at variant R's sizes the output of `CompiledStep.prove` is
  computed within 96,231,021,892 calls, and the two commitments of one certificate are
  279,803,686 and 64,570,081 calls when recomputed leaf by leaf.
* `rComputes_startAcc`, `rComputes_certifier`, `rComputes_baseCert`, `rComputes_proveIdeal`:
  the honest ideal claim of a run of `n` steps is computed within `(n + 3) · 96,295,591,973`
  calls.
* `rScheme_idealExports`: the honest ideal final proof holds one certificate a refresh fold.
* `rIdealExplicitNonVacuous_at`, `rCompleteExplicitNonVacuous_at`, `rIdealHonest_at`,
  `rIdealHonestExtracts_at`: the four claims below at any number of children, given the sizes of
  its refresh circuit and that the reference block fits after it. The claims with 10 children
  are in `tests.V1R.TwoSlotRExplicitTen`.
* `V1RIdealExplicitNonVacuous`: for every `n ≤ 65 · 2^49` and every function `O` there is a
  run on the schedule of `n` steps whose claim with `rProveIdeal` the ideal final verifier accepts
  on `O`, with as many exported certificates as refresh folds.
* `V1RCompleteExplicitNonVacuous`: for every `n < q` there is a run on the schedule of `n` steps
  whose claim with `rProve` the deployed final verifier accepts on Poseidon2.
* `V1RIdealHonest`: **an adversary of `V1RIdealSound` within its query bound whose claim is
  accepted on every permutation**: the honest claim of a run of 66 steps with one exported
  certificate.
* `V1RIdealHonestExtracts`: `V1RIdealSound` at that adversary: acceptance on every permutation
  and a valid outcome of the extractor on all but a `2^-54` share.
* `scheduledRun_unique`, `rIdealHonestRun_at`, `V1RIdealHonestRun`: **the run is the only run on the
  schedule of 66 steps from its first state, so the extractor's outcome is the honest run itself or
  a collision of a fixed sponge** on all but a `2^-54` share.

What the call counts are. `rProveCalls` and the bound of `V1RIdealHonest` are those of a
computation that recomputes a commitment for each challenge and each authentication path. They
are upper bounds for one way to compute the honest prover's output. The computation is shown to
exist and is not written out. `rCommitCalls` counts the hashes of `SpongeTree.commitM`, one a
leaf and one a node. Not every computation of a commitment makes as many: the commitment to the
zero word takes 22 calls (`V1RCommitZero`), and a word whose rows differ in their first 12
elements takes at least one call a row (`V1RCommitLower`). When the rows also differ there from
the zero row, a word takes every call of every row's hash and one call a node above a row
(`V1RCommitLowerAll`), which at `3^16` rows is the count of `commitM` (`V1RCommitTight`). All
four are in `tests.V1R.TwoSlotRCommitLower`.
-/

namespace ProtogaLattice.Tests.TwoSlotRHonest

open Finset Equiv ProtogaLattice.Math ProtogaLattice.Protocols ProtogaLattice.Protocols.IVC
  ProtogaLattice.Protocols.TwoSlot ProtogaLattice.Protocols.HashAccumulation
  ProtogaLattice.Protocols.HashAccumulation.CompiledStep ProtogaLattice.RoK
  ProtogaLattice.RoK.OracleComp ProtogaLattice.RoK.HashTree ProtogaLattice.Exec
  ProtogaLattice.Exec.IVC ProtogaLattice.Exec.IVC.LaneTwoSlotIVC ProtogaLattice.Exec.Circuit
  ProtogaLattice.Exec.Circuit.TwoSlotStep ProtogaLattice.Tests.TwoSlotClosed
  ProtogaLattice.Tests.AccumulationCompiledV1 ProtogaLattice.Tests.CertTagsR
  ProtogaLattice.Tests.AccumulationCompiledR
  ProtogaLattice.Tests.AccumulationStepR ProtogaLattice.Tests.AccVerifierR
  ProtogaLattice.Tests.AccVerifierCount
  ProtogaLattice.Tests.RStepCount ProtogaLattice.Tests.RStepIdealCount
  ProtogaLattice.Tests.TwoSlotRInstance ProtogaLattice.Tests.TwoSlotRSteps
  ProtogaLattice.Tests.TwoSlotRRun ProtogaLattice.Tests.TwoSlotRIdeal
  ProtogaLattice.Tests.TwoSlotRNonVacuity ProtogaLattice.Tests.TwoSlotRIdealRun
  ProtogaLattice.Tests.TwoSlotRProverExplicit
open ProtogaLattice.Params.TwoSlot (limit digitRange)
open ProtogaLattice.RoK.PermQuery

attribute [local instance] fact_nonSquare_v1 fact_towerNonSquare_v1 fact_five_lt_v1

attribute [local instance high] neZero_64

local notation "Q" => Params.v1Modulus

/-! ## The calls -/

/-- **The two commitments of one certificate at variant R's sizes, recomputed leaf by leaf.**
`SpongeTree.commitM` hashes each of the `3^16` leaves and each node above them: 279,803,686
calls for the fresh tree, whose leaves hold 65 elements, and 64,570,081 for an accumulator's
tree. At 344,373,767 calls a certificate, `2^64` calls hold `2^35` certificates and not `2^36`.
Two commitments of 64,570,081 calls each, which is less than one certificate takes, would hold
`2^37` and not `2^38`. These are counts of `SpongeTree.commitM` and bound no other computation
from below (`V1RCommitZero` in `tests.V1R.TwoSlotRCommitLower`). -/
theorem rCommitCalls (S : EquationSystem (ZMod Q) 26 (4 + 4) (2 ^ 21)) (T : V1Tags) :
    (rCompiled S T).fresh.rootCalls 12 (rCompiled S T).freshHeight = 279803686 ∧
      (rCompiled S T).acc.rootCalls 12 (rCompiled S T).accHeight = 64570081 ∧
      2 ^ 35 * (279803686 + 64570081) ≤ 2 ^ 64 ∧ 2 ^ 64 < 2 ^ 36 * (279803686 + 64570081) ∧
      2 ^ 37 * (2 * 64570081) ≤ 2 ^ 64 ∧ 2 ^ 64 < 2 ^ 38 * (2 * 64570081) := by
  refine ⟨?_, (rCompiled_decideCalls S T).1, by norm_num, by norm_num, by norm_num,
    by norm_num⟩
  rw [SpongeTree.rootCalls_eq (rCompiled S T).fresh (show 2 ≤ 3 by norm_num)]
  simp only [hashCalls_twelve]
  change 3 ^ 16 * ((65 - 1) / 12 + (4 + 11) / 12) +
    (3 ^ 16 - 1) / (3 - 1) * ((3 * 4 - 1) / 12 + (4 + 11) / 12) = 279803686
  norm_num

/-- **The output of `CompiledStep.prove` at variant R's sizes is computed within 96,231,021,892
calls**: 279,803,686 for the fresh commitment, 3,293,125,215 for the messages, 1,678,848,422 for
the challenges, 64,570,081 for the commitment to the new word and 90,914,674,488 for the paths
of the 132 shift queries. -/
theorem rProveCalls (S : EquationSystem (ZMod Q) 26 (4 + 4) (2 ^ 21)) (T : V1Tags) :
    (rCompiled S T).proveCalls 12 = 96231021892 := by
  have hT := rTranscriptCalls (rCompiled_rSizes S T)
  have hF := (rCommitCalls S T).1
  have hA := (rCommitCalls S T).2.1
  rw [CompiledStep.proveCalls, CompiledStep.messageCalls, CompiledStep.challengeCalls, hT, hF,
    hA]

section Instance

variable (children : ℕ) (hK : children + 1 < 2 ^ 32) (params : List ℕ) (seed : List UInt8)
  (circuits : Slots (LaneStepCircuit Q 64 6 20 21 4)) (B : Block Q 4) (T : V1Tags)
  (Ms : CircuitKind → SideGadget) (lays : Slots (LaneLayoutC 21 (2 ^ 20) 64))
  (words : Slots (List ℕ))

local notation "𝐒" => rSteps children hK params seed circuits B T Ms lays words
local notation "𝐑" => rScheme children hK params seed circuits B T Ms lays words

theorem rComputes_startAcc (kind : CircuitKind) :
    Computes 64570081 fun O : Block (ZMod Q) 12 4 → Block (ZMod Q) 12 4 =>
      (𝐑).startAcc O kind :=
  ((𝐑).computes_startAcc kind).mono (le_of_eq (rCompiled_decideCalls _ (rKindTags T kind)).1)

theorem rComputes_certifier (kind : CircuitKind)
    (xs : Fin ((𝐑).steps kind).fresh.width → (𝐒).Pub)
    (ws : Fin ((𝐑).steps kind).fresh.width → Fin (2 ^ 21) → ZMod Q) (a : (𝐑).Acc kind)
    (W : (𝐑).Word) :
    Computes 96231021892 fun O : Block (ZMod Q) 12 4 → Block (ZMod Q) 12 4 =>
      ((𝐑).honestCertifier O rStepCode).certify kind xs ws a W :=
  ((𝐑).computes_honestCertifier (by norm_num) (fun _ => by show 0 < 4; norm_num)
    (fun _ => by show 0 < 164; norm_num) (fun _ => by show 2 ≤ 3; norm_num)
    (fun _ => by show 2 ≤ 3; norm_num) rStepCode kind xs ws a W).mono
    (le_of_eq (rProveCalls _ (rKindTags T kind)))

/-- A kind's certificate of the base step is computed within 96,295,591,973 calls. -/
theorem rComputes_baseCertAt (kind : CircuitKind) :
    Computes (64570081 + 96231021892) fun O : Block (ZMod Q) 12 4 → Block (ZMod Q) 12 4 =>
      rBaseCert children hK params seed circuits B T Ms lays words O kind :=
  (((computes_treeCommit (rVerifierStep (rKindTags T kind)).acc
      (rVerifierStep (rKindTags T kind)).accHeight (rVerifierStep (rKindTags T kind)).coords
      (0 : (Fin 25 → Bool) → RField)).bind fun root =>
    ((rVerifierStep (rKindTags T kind)).computes_prove (by norm_num) (by show 0 < 4; norm_num)
      (by show 0 < 164; norm_num) (by show 2 ≤ 3; norm_num) (by show 2 ≤ 3; norm_num) rStepCode
      0 0 (fun _ => ⟨root, dummyClaim rBaseSystem⟩) fun _ => dummyWitness).map fun p =>
        ((⟨p.1.onSystem _, p.2.1, p.2.2.1.onSystem _⟩ : (𝐑).Cert kind))).mono
    (Nat.add_le_add (le_of_eq (rCompiled_decideCalls rBaseSystem (rKindTags T kind)).1)
      (le_of_eq (rProveCalls rBaseSystem (rKindTags T kind))))).congr fun _ => rfl

/-- The base step's certificates `rBaseCert` are computed within `2 · 96,295,591,973` calls:
each kind's certificate is a proof at that kind's tags. -/
theorem rComputes_baseCert :
    Computes (2 * (64570081 + 96231021892))
      fun O : Block (ZMod Q) 12 4 → Block (ZMod Q) 12 4 =>
        rBaseCert children hK params seed circuits B T Ms lays words O :=
  ((((rComputes_baseCertAt children hK params seed circuits B T Ms lays words .light).pair
      (rComputes_baseCertAt children hK params seed circuits B T Ms lays words .refresh)).map
      fun p (kind : CircuitKind) =>
        (match kind with
          | .light => p.1
          | .refresh => p.2 : (𝐑).Cert kind)).mono (le_of_eq (two_mul _).symm)).congr
    fun _ => funext fun kind => by cases kind <;> rfl

/-- **The honest ideal claim of a run of `n` steps is computed within `(n + 3) · 96,295,591,973`
calls**, for any layouts that are given certificates: the claim with the final proof
`proveIdealWith` of the certifier `honestCertifier` and the default certificates `rBaseCert`. -/
theorem rComputes_proveIdeal (lat : ∀ kind, (𝐒).Layout kind)
    (lay : (∀ k, (𝐑).Cert k) → ∀ kind, (𝐑).Layout kind) (z0 : (𝐒).shape.State)
    (ωs : List (𝐒).shape.Witness) :
    Computes (2 * (64570081 + 96231021892) + (ωs.length + 1) * (64570081 + 96231021892))
      fun O : Block (ZMod Q) 12 4 → Block (ZMod Q) 12 4 =>
        (⟨ωs.length, z0, ωs.foldl (𝐑).scheme.step z0,
          (𝐑).proveIdealWith ((𝐒).prover lat) ((𝐑).honestCertifier O rStepCode) lay
            (rBaseCert children hK params seed circuits B T Ms lays words O) O z0 ωs⟩ :
          Claim (𝐑).types (Slots (𝐒).shape.AccWitness × (𝐑).IdealFinal)) :=
  (rComputes_baseCert children hK params seed circuits B T Ms lays words).bind fun D =>
    ((𝐑).computes_proveIdealWith (fun O => (𝐑).honestCertifier O rStepCode)
      (rComputes_startAcc children hK params seed circuits B T Ms lays words)
      (rComputes_certifier children hK params seed circuits B T Ms lays words)
      ((𝐒).prover lat) lay D z0 ωs).map fun π =>
        (⟨ωs.length, z0, ωs.foldl (𝐑).scheme.step z0, π⟩ :
          Claim (𝐑).types (Slots (𝐒).shape.AccWitness × (𝐑).IdealFinal))

set_option maxRecDepth 100000 in
/-- The ideal final proof of the prover as a function holds one certificate for each refresh
fold, at variant R's sizes: each kind's exported certificates are as many as the refresh folds
of that kind among the run's `n − 1` folds. -/
theorem rScheme_idealExports (fits : limit children Params.TwoSlot.cap ≤ digitRange children)
    (O : Block (ZMod Q) 12 4 → Block (ZMod Q) 12 4) (lat : ∀ kind, (𝐒).Layout kind)
    (lay : (∀ k, (𝐑).Cert k) → ∀ kind, (𝐑).Layout kind) (D : ∀ k, (𝐑).Cert k)
    (hlay : ∀ kind, (𝐑).StepCompleteWith kind (fun C => lay C kind) fun _ _ => True)
    (z0 : (𝐒).shape.State) (ωs : List (𝐒).shape.Witness)
    (valid : (𝐑).ScheduledRun base z0 ωs) (short : ωs.length < Q)
    {p : FinalProof (𝐑).types (Slots (𝐒).shape.AccWitness × (𝐑).IdealFinal)}
    (hp : (𝐑).proveIdealWith ((𝐒).prover lat) ((𝐑).honestCertifier O rStepCode) lay D O z0 ωs =
      some p) (kind : CircuitKind) :
    (p.decider.2.exports kind).length = refreshCount (𝐒).cap kind (ωs.length - 1) := by
  have hq : Q ≤ 2 ^ 64 := by norm_num [Params.v1Modulus]
  have h5 : 5 ≤ Q := by norm_num [Params.v1Modulus]
  have hC : ∀ x ∈ negaChallenges Q 64 2, x ∈ Params.nega64ChallengeSet.C := fun x hx => by
    rw [Params.nega64ChallengeSet_C]
    exact hx
  have hT : Params.nega64ChallengeSet.T * ((𝐒).b - 1) ≤ Params.TwoSlot.expansion := by
    rw [Params.nega64ChallengeSet_T]
    exact le_refl 128
  exact (𝐑).ideal_exports_explicit hq h5 le_rfl (le_refl 2) Params.nega64ChallengeSet hC hT
    le_rfl fits lat lay D (fun _ _ => True) hlay (fun _ _ _ => trivial) (fun _ => trivial)
    (rSteps_compiles children hK params seed circuits B T Ms lays words) rStepCode
    (fun _ => rfl)
    (fun kind => (rSystems_degree children hK params seed circuits B T Ms lays words kind).2)
    (fun kind => rNodes_injective _ (rKindTags T kind))
    (fun kind => rCompiled_freshLeaves _ (rKindTags T kind))
    (fun kind => rCompiled_accLeaves _ (rKindTags T kind)) (fun _ => rfl) z0 ωs valid short hp kind

end Instance

/-! ## The honest prover on the reference block, at any number of children -/

section Reference

variable (children : ℕ) (hK : children + 1 < 2 ^ 32)
  (fitsK : limit children Params.TwoSlot.cap ≤ digitRange children) {rows fin : ℕ}
  (params : List ℕ) (seed : List UInt8) (circuits : Slots (LaneStepCircuit Q 64 6 20 21 4))
  (words : Slots (List ℕ)) (T : V1Tags) {col : ℕ} (hcol : 1 + 4 + 4 + fin = col)

local notation "𝐋" => rSpanLays 126071 col chainApp.block.fields
local notation "𝐅" => rSpanLays 126071 (1 + 4 + 4 + fin) chainApp.block.fields
local notation "𝐈" => rIdealSides children params seed circuits chainApp.block T
local notation "𝐌" => rSideGadgets children params seed circuits chainApp.block T

include fitsK hcol in
/-- For every function `O` and every `n ≤ 65 · 2^49` there is a run on the schedule of `n` steps of
the reference application whose claim with `rProveIdealAt`, on any lattice layouts, the ideal final
verifier accepts on `O` at the bound `2^49`, with as many exported certificates a kind as refresh
folds: at any number of children whose honest bound fits its digits, when the reference block fits
after the ideal refresh circuit's `rows` rows and `fin` columns. -/
theorem rIdealExplicitNonVacuous_at
    (hrows : (rRows (rFolds children hK params seed circuits chainApp.block .refresh)
      (rTags children params seed circuits chainApp.block T) (𝐈 .refresh)).length = rows)
    (hend : rEnd (rFolds children hK params seed circuits chainApp.block .refresh)
      (rTags children params seed circuits chainApp.block T) (𝐈 .refresh) = fin)
    (rest : RRestFits rows fin)
    (fits : RStepFits (4 + 4 + 120270) 126071 chainApp.block chainApp.block.fields)
    (O : Block (ZMod Q) 12 4 → Block (ZMod Q) 12 4) {n : ℕ} (hn : n ≤ 65 * 2 ^ 49) :
    let X := rSteps children hK params seed circuits chainApp.block T 𝐈 𝐋 words
    let R := rScheme children hK params seed circuits chainApp.block T 𝐈 𝐋 words
    ∃ (z0 : X.shape.State) (ωs : List X.shape.Witness),
      ωs.length = n ∧ R.ScheduledRun base z0 ωs ∧ ∀ lat : ∀ kind, X.Layout kind,
        R.IdealAccepts O (fun _ => 2 ^ 49) ⟨ωs.length, z0, ωs.foldl R.scheme.step z0,
          rProveIdealAt children hK params seed circuits chainApp.block T 𝐋 words O lat z0 ωs⟩ ∧
        ∀ p, rProveIdealAt children hK params seed circuits chainApp.block T 𝐋 words O lat z0
            ωs = some p →
          ∀ kind, (p.decider.2.exports kind).length = refreshCount 64 kind (n - 1) := by
  subst hcol
  intro X R
  obtain ⟨ωs, hlen, hrun⟩ := exists_runOnSchedule R chainApp.witness
    (fun z => (chainApp.block_complete z).1) n fun _ => 0
  have hq : ωs.length < Q :=
    hlen ▸ lt_of_le_of_lt hn (by rw [Params.v1Modulus_eq]; norm_num)
  refine ⟨fun _ => 0, ωs, hlen, hrun, fun lat =>
    ⟨rIdealCompleteExplicit_at children hK params seed circuits chainApp.block T words fitsK
      hrows hend rest chainApp.block.fields fits O lat _ ωs hrun hq (fun _ => 2 ^ 49)
      fun kind => refreshCount_run kind (hlen ▸ hn),
    fun p hp kind => ?_⟩⟩
  rw [← hlen]
  exact rScheme_idealExports children hK params seed circuits chainApp.block T _ 𝐅 words fitsK O
    _ _ _
    (rIdealStep_complete_with children hK params seed circuits chainApp.block T hrows hend rest chainApp.block.fields words fits) _ ωs hrun hq hp kind

include fitsK hcol in
/-- For every `n < q` there is a run on the schedule of `n` steps of the reference application whose
claim with `rProveAt`, on any lattice layouts, the deployed final verifier accepts on Poseidon2: at
any number of children whose honest bound fits its digits, when the reference block fits after the
deployed refresh circuit's `rows` rows and `fin` columns. -/
theorem rCompleteExplicitNonVacuous_at
    (hrows : (rRows (rFolds children hK params seed circuits chainApp.block .refresh)
      (rTags children params seed circuits chainApp.block T) (𝐌 .refresh)).length = rows)
    (hend : rEnd (rFolds children hK params seed circuits chainApp.block .refresh)
      (rTags children params seed circuits chainApp.block T) (𝐌 .refresh) = fin)
    (rest : RRestFits rows fin)
    (fits : RStepFits (4 + 4 + 120270) 126071 chainApp.block chainApp.block.fields)
    {n : ℕ} (hn : n < Q) :
    let X := rSteps children hK params seed circuits chainApp.block T 𝐌 𝐋 words
    let R := rScheme children hK params seed circuits chainApp.block T 𝐌 𝐋 words
    ∃ (z0 : X.shape.State) (ωs : List X.shape.Witness),
      ωs.length = n ∧ R.ScheduledRun base z0 ωs ∧ ∀ lat : ∀ kind, X.Layout kind,
        R.RAccepts (Duplex.poseidonZ Q) ⟨ωs.length, z0, ωs.foldl R.scheme.step z0,
          rProveAt children hK params seed circuits chainApp.block T 𝐋 words lat z0 ωs⟩ := by
  subst hcol
  intro X R
  obtain ⟨ωs, hlen, hrun⟩ := exists_runOnSchedule R chainApp.witness
    (fun z => (chainApp.block_complete z).1) n fun _ => 0
  exact ⟨fun _ => 0, ωs, hlen, hrun, fun lat =>
    rCompleteExplicit_at children hK params seed circuits chainApp.block T words fitsK hrows hend
      rest chainApp.block.fields fits lat _ ωs hrun (hlen ▸ hn)⟩

include fitsK hcol in
/-- **The honest claim of a run of 66 steps as an adversary of the ideal scheme**: for every
choice of lattice layouts, a
computation of at most 6,644,395,846,137 forward queries that returns, on every permutation `σ`,
the claim with `rProveIdealAt` on `σ`, which the ideal final verifier accepts at the bound
`2^49` and which holds one exported certificate of the light kind and none of the refresh kind.
At any number of children whose honest bound fits its digits, when the reference block fits
after the ideal refresh circuit's `rows` rows and `fin` columns. -/
theorem rIdealHonest_at
    (hrows : (rRows (rFolds children hK params seed circuits chainApp.block .refresh)
      (rTags children params seed circuits chainApp.block T) (𝐈 .refresh)).length = rows)
    (hend : rEnd (rFolds children hK params seed circuits chainApp.block .refresh)
      (rTags children params seed circuits chainApp.block T) (𝐈 .refresh) = fin)
    (rest : RRestFits rows fin)
    (fits : RStepFits (4 + 4 + 120270) 126071 chainApp.block chainApp.block.fields) :
    let X := rSteps children hK params seed circuits chainApp.block T 𝐈 𝐋 words
    let R := rScheme children hK params seed circuits chainApp.block T 𝐈 𝐋 words
    ∃ (z0 : X.shape.State) (ωs : List X.shape.Witness),
      ωs.length = 66 ∧ R.ScheduledRun base z0 ωs ∧ 6644395846137 < 2 ^ 43 ∧
      ∀ lat : ∀ kind, X.Layout kind,
      ∃ A : OracleComp (PermQuery (Block (ZMod Q) 12 4)) (Block (ZMod Q) 12 4)
        (Claim R.types (Slots X.shape.AccWitness × R.IdealFinal)),
        A.QueryBound 6644395846137 ∧
        ∀ σ : Perm (Block (ZMod Q) 12 4),
          A.run (answer σ) = ⟨ωs.length, z0, ωs.foldl R.scheme.step z0,
            rProveIdealAt children hK params seed circuits chainApp.block T 𝐋 words σ lat z0
              ωs⟩ ∧
          R.IdealAccepts σ (fun _ => 2 ^ 49) (A.run (answer σ)) ∧
          ∀ p, (A.run (answer σ)).proof = some p →
            (p.decider.2.exports .light).length = 1 ∧
              (p.decider.2.exports .refresh).length = 0 := by
  subst hcol
  intro X R
  obtain ⟨z0, ωs, hlen, hrun, -⟩ := rIdealExplicitNonVacuous_at children hK fitsK params
    seed circuits words T rfl hrows hend rest fits id (n := 66) (by norm_num)
  have hq : ωs.length < Q := by rw [hlen, Params.v1Modulus_eq]; norm_num
  refine ⟨z0, ωs, hlen, hrun, by norm_num, fun lat => ?_⟩
  obtain ⟨A, hA, hrunA⟩ := (rComputes_proveIdeal children hK params seed circuits
    chainApp.block T _ 𝐅 words lat
    (rIdealLayoutWith children hK params seed circuits chainApp.block T 𝐅 words) z0 ωs).forward
  refine ⟨A, hA.mono (by rw [hlen]), fun σ => ?_⟩
  rw [hrunA σ]
  refine ⟨rfl,
    rIdealCompleteExplicit_at children hK params seed circuits chainApp.block T words fitsK hrows
      hend rest chainApp.block.fields fits σ lat z0 ωs hrun hq (fun _ => 2 ^ 49)
      fun kind => refreshCount_run kind (by rw [hlen]; norm_num),
    fun p hp => ?_⟩
  have hcount := fun kind => rScheme_idealExports children hK params seed circuits
    chainApp.block T _ 𝐅 words fitsK σ lat _ _
    (rIdealStep_complete_with children hK params seed circuits chainApp.block T hrows hend rest chainApp.block.fields words fits) z0 ωs hrun hq hp kind
  rw [hlen] at hcount
  exact ⟨(hcount .light).trans refreshCount_r.1, (hcount .refresh).trans refreshCount_r.2.1⟩

include fitsK hcol in
open Classical in
/-- **The ideal scheme's soundness at the honest adversary**: for the run of `rIdealHonest_at`
and every choice of lattice layouts, one computation of at most 6,644,395,846,137 queries
returns the honest claim of 66 steps on every permutation, the ideal final verifier accepts it
on every permutation, and on its trace the extractor returns a run on the schedule or a collision of
a fixed sponge on all but an `rIdealError` share of the permutations, below `2^-54`. At any number
of children whose honest bound fits its digits, when the reference block fits after the ideal
refresh circuit's `rows` rows and `fin` columns. -/
theorem rIdealHonestExtracts_at
    (hrows : (rRows (rFolds children hK params seed circuits chainApp.block .refresh)
      (rTags children params seed circuits chainApp.block T) (𝐈 .refresh)).length = rows)
    (hend : rEnd (rFolds children hK params seed circuits chainApp.block .refresh)
      (rTags children params seed circuits chainApp.block T) (𝐈 .refresh) = fin)
    (rest : RRestFits rows fin)
    (fits : RStepFits (4 + 4 + 120270) 126071 chainApp.block chainApp.block.fields) :
    let X := rSteps children hK params seed circuits chainApp.block T 𝐈 𝐋 words
    let R := rScheme children hK params seed circuits chainApp.block T 𝐈 𝐋 words
    let L := rIdealLayout children hK params seed circuits chainApp.block T 𝐋 words
    ∃ (z0 : X.shape.State) (ωs : List X.shape.Witness),
      ωs.length = 66 ∧ R.ScheduledRun base z0 ωs ∧
      ∀ lat : ∀ kind, X.Layout kind,
      ∃ A : OracleComp (PermQuery (Block (ZMod Q) 12 4)) (Block (ZMod Q) 12 4)
        (Claim R.types (Slots X.shape.AccWitness × R.IdealFinal)),
        A.QueryBound 6644395846137 ∧
        (∀ σ : Perm (Block (ZMod Q) 12 4),
          A.run (answer σ) = ⟨ωs.length, z0, ωs.foldl R.scheme.step z0,
            rProveIdealAt children hK params seed circuits chainApp.block T 𝐋 words σ lat z0
              ωs⟩ ∧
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
          1 / 2 ^ 54 := by
  subst hcol
  intro X R L
  obtain ⟨z0, ωs, hlen, hrun, -, hlat⟩ := rIdealHonest_at children hK fitsK params seed
    circuits words T rfl hrows hend rest fits
  refine ⟨z0, ωs, hlen, hrun, fun lat => ?_⟩
  obtain ⟨A, hA, hσ⟩ := hlat lat
  have sound := fun kind => rIdealStep_sound children hK params seed circuits chainApp.block T 𝐅
    words hrows rest.1 fits.1 kind
  have ranged := rIdealStep_ranged children hK params seed circuits chainApp.block T 𝐅 words
  have h := rIdeal_sound children hK params seed circuits chainApp.block T _ 𝐅 words L sound
    ranged A hA (by norm_num) (fun _ => 2 ^ 49) fun _ => le_rfl
  refine ⟨A, hA, fun σ => ⟨(hσ σ).1, (hσ σ).2.1⟩, ?_, h.2⟩
  refine le_of_eq_of_le (congrArg (fun s : Finset (Perm (Block (ZMod Q) 12 4)) => (s.card : ℝ))
    (Finset.filter_congr fun σ _ => (and_iff_right (hσ σ).2.1).symm)) h.1

/-- When each kind has at most one valid witness at every state, two runs on the schedule of
one length from one state and schedule are equal. -/
theorem scheduledRun_unique {σ ω : Type} (cap : ℕ) (valid : CircuitKind → σ → ω → Prop)
    (step : σ → ω → σ) (hw : ∀ kind z a b, valid kind z a → valid kind z b → a = b) :
    ∀ (ws ws' : List ω) (s : Schedule) (z : σ), ws.length = ws'.length →
      ScheduledRun cap valid step s z ws → ScheduledRun cap valid step s z ws' → ws = ws'
  | [], [], _, _, _, _, _ => rfl
  | [], _ :: _, _, _, h, _, _ => by simp at h
  | _ :: _, [], _, _, h, _, _ => by simp at h
  | a :: ws, b :: ws', s, z, h, hv, hv' => by
    obtain rfl : a = b := hw _ z a b hv.1 hv'.1
    rw [scheduledRun_unique cap valid step hw ws ws' _ _ (by simpa using h) hv.2 hv'.2]

include fitsK hcol in
open Classical in
/-- **The extractor returns the honest run itself, or a collision**: for the run and the
computation of `rIdealHonestExtracts_at`, the run is the only run on the schedule of 66 steps from
its first state, so a valid outcome of the extractor is the list of the run's own witnesses or a
collision of a fixed sponge, and the permutations on which it is neither are at most an
`rIdealError` share, below `2^-54`. At any number of children whose honest bound fits its digits,
when the reference block fits after the ideal refresh circuit's `rows` rows and `fin` columns. -/
theorem rIdealHonestRun_at
    (hrows : (rRows (rFolds children hK params seed circuits chainApp.block .refresh)
      (rTags children params seed circuits chainApp.block T) (𝐈 .refresh)).length = rows)
    (hend : rEnd (rFolds children hK params seed circuits chainApp.block .refresh)
      (rTags children params seed circuits chainApp.block T) (𝐈 .refresh) = fin)
    (rest : RRestFits rows fin)
    (fits : RStepFits (4 + 4 + 120270) 126071 chainApp.block chainApp.block.fields) :
    let X := rSteps children hK params seed circuits chainApp.block T 𝐈 𝐋 words
    let R := rScheme children hK params seed circuits chainApp.block T 𝐈 𝐋 words
    let L := rIdealLayout children hK params seed circuits chainApp.block T 𝐋 words
    ∃ (z0 : X.shape.State) (ωs : List X.shape.Witness),
      ωs.length = 66 ∧ R.ScheduledRun base z0 ωs ∧
      (∀ ws : List X.shape.Witness, ws.length = 66 → R.ScheduledRun base z0 ws → ws = ωs) ∧
      ∀ lat : ∀ kind, X.Layout kind,
      ∃ A : OracleComp (PermQuery (Block (ZMod Q) 12 4)) (Block (ZMod Q) 12 4)
        (Claim R.types (Slots X.shape.AccWitness × R.IdealFinal)),
        A.QueryBound 6644395846137 ∧
        (∀ σ : Perm (Block (ZMod Q) 12 4),
          A.run (answer σ) = ⟨ωs.length, z0, ωs.foldl R.scheme.step z0,
            rProveIdealAt children hK params seed circuits chainApp.block T 𝐋 words σ lat z0
              ωs⟩ ∧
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
          1 / 2 ^ 54 := by
  intro X R L
  obtain ⟨z0, ωs, hlen, hrun, hlat⟩ := rIdealHonestExtracts_at children hK fitsK params seed
    circuits words T hcol hrows hend rest fits
  have huniq : ∀ ws : List X.shape.Witness, ws.length = 66 → R.ScheduledRun base z0 ws →
      ws = ωs := fun ws hl hv =>
    scheduledRun_unique X.cap X.kindValid X.F
      (fun kind z a b ha hb => by
        cases kind
        · exact (chainApp_witness_unique z a ha).trans (chainApp_witness_unique z b hb).symm
        · exact (show a = X.restWitness z from ha).trans (show b = X.restWitness z from hb).symm)
      ws ωs base z0 (hl.trans hlen.symm) hv hrun
  refine ⟨z0, ωs, hlen, hrun, huniq, fun lat => ?_⟩
  obtain ⟨A, hA, hσ, hcard, herr⟩ := hlat lat
  refine ⟨A, hA, hσ, ?_⟩
  intro E
  have key : ∀ σ, R.IdealValid (A.run (answer σ)) (E σ) →
      E σ = .history ωs ∨ R.IsCollision (E σ) := fun σ =>
    Or.imp_left (fun ⟨ws, he, hl, hr, _⟩ => by
      rw [(hσ σ).1] at hl hr
      exact he.trans (congrArg _ (huniq ws (hl.trans hlen) hr))) ∘ (R.idealValid_iff _ _).mp
  refine ⟨key, le_trans (Nat.cast_le.mpr (Finset.card_le_card fun σ => ?_)) hcard, herr⟩
  simp only [Finset.mem_filter, Finset.mem_univ, true_and]
  exact mt (key σ)

end Reference

/-! ## The claims with 9 children -/

/-- The statement of `V1RIdealExplicitNonVacuous` at a parameter list, a seed and any five tags. -/
def V1RIdealExplicitNonVacuousAt (params : List ℕ) (seed : List UInt8) (T : V1Tags) : Prop :=
  RStepFits 120278 126071 chainApp.block chainApp.block.fields ∧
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
        ωs.length = n ∧ R.ScheduledRun base z0 ωs ∧ ∀ lat : ∀ kind, X.Layout kind,
          R.IdealAccepts O (fun _ => 2 ^ 49) ⟨ωs.length, z0, ωs.foldl R.scheme.step z0,
            rProveIdeal params seed circuits chainApp.block T chainApp.block.fields words O lat
              z0 ωs⟩ ∧
          ∀ p, rProveIdeal params seed circuits chainApp.block T chainApp.block.fields words O
              lat z0 ωs = some p →
            ∀ kind, (p.decider.2.exports kind).length = refreshCount 64 kind (n - 1)

theorem v1RIdealExplicitNonVacuousAt (params : List ℕ) (seed : List UInt8) (T : V1Tags) :
    V1RIdealExplicitNonVacuousAt params seed T :=
  ⟨rStepFits_chain.1, fun circuits words O _ hn =>
    rIdealExplicitNonVacuous_at 9 nine_children Params.TwoSlot.fits_nine params seed circuits
      words T rfl (rIdeal_refresh params seed circuits chainApp.block T).2
      (rIdeal_refresh params seed circuits chainApp.block T).1 rIdealRestFits
      rStepFits_chain.1 O hn⟩

/-- **The hypotheses of `V1RIdealCompleteExplicit` hold together and its conclusion is not empty.**
The reference block fits the ideal circuits on its `field` spans from row 314,309 and column
330,810. For every base list, seed, circuits and lane words, at the deployed words and tags
(`rWords`, `rCertTags`), every function `O` on the sponge's states, so every permutation, and every
`n ≤ 65 · 2^49`, there are an initial state and witnesses of a run on the schedule of `n` steps such
that, for every choice of lattice layouts,

* the ideal final verifier of variant R with 9 children accepts on `O`, at the bound of `2^49`
  exported certificates a kind, the claim with the final proof `rProveIdeal` of the run;
* that proof holds, for each kind, as many exported certificates as the run's `n − 1` folds
  have refresh folds of the kind (`refreshCount`), each accepted on `O` by the compiled
  verifier, which the ideal final verifier runs on it. A run of 66 steps has one.

The run is of the reference application `chainApp`, from the zero state.

The binder `circuits` is not read: the instance is the same at any two values of it
(`rSteps_circuits`). -/
def V1RIdealExplicitNonVacuous : Prop :=
  AtDeployed V1RIdealExplicitNonVacuousAt

theorem v1RIdealExplicitNonVacuous : V1RIdealExplicitNonVacuous := fun _ _ =>
  v1RIdealExplicitNonVacuousAt _ _ _

/-- The statement of `V1RCompleteExplicitNonVacuous` at a parameter list, a seed and any five tags.
-/
def V1RCompleteExplicitNonVacuousAt (params : List ℕ) (seed : List UInt8) (T : V1Tags) : Prop :=
  RStepFits 120278 126071 chainApp.block chainApp.block.fields ∧
    ∀ (circuits : Slots (LaneStepCircuit Q 64 6 20 21 4))
      (words : Slots (List ℕ)) (n : ℕ), n < Q →
      let X := rSteps 9 nine_children params seed circuits chainApp.block T
        (rSideGadgets 9 params seed circuits chainApp.block T) (rLays chainApp.block.fields)
        words
      let R := rScheme 9 nine_children params seed circuits chainApp.block T
        (rSideGadgets 9 params seed circuits chainApp.block T) (rLays chainApp.block.fields)
        words
      ∃ (z0 : X.shape.State) (ωs : List X.shape.Witness),
        ωs.length = n ∧ R.ScheduledRun base z0 ωs ∧ ∀ lat : ∀ kind, X.Layout kind,
          R.RAccepts (Duplex.poseidonZ Q) ⟨ωs.length, z0, ωs.foldl R.scheme.step z0,
            rProve params seed circuits chainApp.block T chainApp.block.fields words lat z0 ωs⟩

theorem v1RCompleteExplicitNonVacuousAt (params : List ℕ) (seed : List UInt8) (T : V1Tags) :
    V1RCompleteExplicitNonVacuousAt params seed T :=
  ⟨rStepFits_chain.1, fun circuits words _ hn =>
    rCompleteExplicitNonVacuous_at 9 nine_children Params.TwoSlot.fits_nine params seed circuits
      words T rfl (rDeployed_refresh params seed circuits chainApp.block T).2
      (rDeployed_refresh params seed circuits chainApp.block T).1 rRestFits_nine.1
      rStepFits_chain.1 hn⟩

/-- **The hypotheses of `V1RCompleteExplicit` hold together and its conclusion is not empty.** The
reference block fits on its `field` spans from row 1,374,051 and column 1,445,848, and for every
base list, seed, circuits and lane words, at the deployed words and tags (`rWords`, `rCertTags`),
and every `n < q`, there are an initial state and witnesses of a run on the schedule of `n` steps
whose claim with the final proof `rProve`, on every choice of lattice layouts, the deployed final
verifier of variant R with 9 children accepts on Poseidon2. The run is of the reference application
`chainApp`, from the zero state.

The binder `circuits` is not read: the instance is the same at any two values of it
(`rSteps_circuits`). -/
def V1RCompleteExplicitNonVacuous : Prop :=
  AtDeployed V1RCompleteExplicitNonVacuousAt

theorem v1RCompleteExplicitNonVacuous : V1RCompleteExplicitNonVacuous := fun _ _ =>
  v1RCompleteExplicitNonVacuousAt _ _ _

/-- The statement of `V1RIdealHonest` at a parameter list, a seed and any five tags. -/
def V1RIdealHonestAt (params : List ℕ) (seed : List UInt8) (T : V1Tags) : Prop :=
  ∀ (circuits : Slots (LaneStepCircuit Q 64 6 20 21 4))
    (words : Slots (List ℕ)),
    let X := rSteps 9 nine_children params seed circuits chainApp.block T
      (rIdealSides 9 params seed circuits chainApp.block T)
      (rIdealLays chainApp.block.fields) words
    let R := rScheme 9 nine_children params seed circuits chainApp.block T
      (rIdealSides 9 params seed circuits chainApp.block T)
      (rIdealLays chainApp.block.fields) words
    ∃ (z0 : X.shape.State) (ωs : List X.shape.Witness),
      ωs.length = 66 ∧ R.ScheduledRun base z0 ωs ∧ 6644395846137 < 2 ^ 43 ∧
      ∀ lat : ∀ kind, X.Layout kind,
      ∃ A : OracleComp (PermQuery (Block (ZMod Q) 12 4)) (Block (ZMod Q) 12 4)
        (Claim R.types (Slots X.shape.AccWitness × R.IdealFinal)),
        A.QueryBound 6644395846137 ∧
        ∀ σ : Perm (Block (ZMod Q) 12 4),
          A.run (answer σ) = ⟨ωs.length, z0, ωs.foldl R.scheme.step z0,
            rProveIdeal params seed circuits chainApp.block T chainApp.block.fields words σ lat
              z0 ωs⟩ ∧
          R.IdealAccepts σ (fun _ => 2 ^ 49) (A.run (answer σ)) ∧
          ∀ p, (A.run (answer σ)).proof = some p →
            (p.decider.2.exports .light).length = 1 ∧
              (p.decider.2.exports .refresh).length = 0

theorem v1RIdealHonestAt (params : List ℕ) (seed : List UInt8) (T : V1Tags) :
    V1RIdealHonestAt params seed T :=
  fun circuits words =>
    rIdealHonest_at 9 nine_children Params.TwoSlot.fits_nine params seed circuits words T
      rfl (rIdeal_refresh params seed circuits chainApp.block T).2
      (rIdeal_refresh params seed circuits chainApp.block T).1 rIdealRestFits
      rStepFits_chain.1

/-- **An adversary of `V1RIdealSound` within its query bound whose claim the ideal final verifier
accepts on every permutation.** For every base list, seed, circuits and lane words, at the deployed
words and tags (`rWords`, `rCertTags`) there are an initial state and witnesses of a run on the
schedule of 66 steps of the reference application such that, for every choice of lattice layouts,
there is a computation `A` of the type that `V1RIdealSound` quantifies over, with forward and
backward queries to the permutation, such that

* `A` makes at most 6,644,395,846,137 queries, which is below `2^43` and so within `2^64`;
* on every permutation `σ` of the sponge's states, `A` returns the claim of the honest prover as
  a function, `rProveIdeal` on `σ`, for that run;
* on every `σ` the ideal final verifier of variant R with 9 children accepts that claim at the
  bound of `2^49` exported certificates a kind, so the acceptance event of `V1RIdealSound` for
  `A` is every permutation;
* on every `σ` the claim's proof holds one exported certificate of the light kind, over the 65
  step instances of the first 65 steps, and none of the refresh kind.

`A` is shown to exist: it recomputes a commitment for each challenge and each path that reads
it, and its bound is not the number of calls of an efficient prover. It makes no backward
query.

The binder `circuits` is not read: the instance is the same at any two values of it
(`rSteps_circuits`). -/
def V1RIdealHonest : Prop :=
  AtDeployed V1RIdealHonestAt

theorem v1RIdealHonest : V1RIdealHonest := fun _ _ =>
  v1RIdealHonestAt _ _ _

open Classical in
/-- The statement of `V1RIdealHonestExtracts` at a parameter list, a seed and any five tags. -/
def V1RIdealHonestExtractsAt (params : List ℕ) (seed : List UInt8) (T : V1Tags) : Prop :=
  ∀ (circuits : Slots (LaneStepCircuit Q 64 6 20 21 4))
    (words : Slots (List ℕ)),
    let X := rSteps 9 nine_children params seed circuits chainApp.block T
      (rIdealSides 9 params seed circuits chainApp.block T)
      (rIdealLays chainApp.block.fields) words
    let R := rScheme 9 nine_children params seed circuits chainApp.block T
      (rIdealSides 9 params seed circuits chainApp.block T)
      (rIdealLays chainApp.block.fields) words
    let L := rIdealLayout 9 nine_children params seed circuits chainApp.block T
      (rIdealLays chainApp.block.fields) words
    ∃ (z0 : X.shape.State) (ωs : List X.shape.Witness),
      ωs.length = 66 ∧ R.ScheduledRun base z0 ωs ∧
      ∀ lat : ∀ kind, X.Layout kind,
      ∃ A : OracleComp (PermQuery (Block (ZMod Q) 12 4)) (Block (ZMod Q) 12 4)
        (Claim R.types (Slots X.shape.AccWitness × R.IdealFinal)),
        A.QueryBound 6644395846137 ∧
        (∀ σ : Perm (Block (ZMod Q) 12 4),
          A.run (answer σ) = ⟨ωs.length, z0, ωs.foldl R.scheme.step z0,
            rProveIdeal params seed circuits chainApp.block T chainApp.block.fields words σ lat
              z0 ωs⟩ ∧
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

theorem v1RIdealHonestExtractsAt (params : List ℕ) (seed : List UInt8) (T : V1Tags) :
    V1RIdealHonestExtractsAt params seed T :=
  fun circuits words =>
    rIdealHonestExtracts_at 9 nine_children Params.TwoSlot.fits_nine params seed circuits words T
      rfl (rIdeal_refresh params seed circuits chainApp.block T).2
      (rIdeal_refresh params seed circuits chainApp.block T).1 rIdealRestFits
      rStepFits_chain.1

/-- **`V1RIdealSound` at the honest adversary: on all but a `2^-54` share of the permutations the
extractor returns a run on the schedule or a collision of a fixed sponge, and the verifier accepts
on all of them.** For every base list, seed, circuits and lane words, at the deployed words and tags
(`rWords`, `rCertTags`) there are an initial state and witnesses of a run on the schedule of 66
steps of the reference application such that, for every choice of lattice layouts, there is one
computation `A` of at most 6,644,395,846,137 queries for which

* on every permutation `σ`, `A` returns the claim of the honest prover as a function,
  `rProveIdeal` on `σ`, for that run, as the computation of `V1RIdealHonest` does;
* on every `σ` the ideal final verifier accepts that claim at the bound of `2^49` exported
  certificates a kind;
* the permutations on which the extractor of `V1RIdealSound`, on the trace of `A` and the
  verifier, returns neither the witnesses of a run on the schedule nor a collision of a fixed sponge
  are at most an `rIdealError` share at `A`'s and the verifier's queries, which is below `2^-54`.

The three hold of the same `A`. The statement does not say that the extractor returns the run
on those permutations. `V1RIdealHonestRun` adds that a valid outcome is the honest run's own
witnesses or a collision of a fixed sponge, and that the outcome is one of the two on all but a
share below `2^-54` of the permutations. It does not exclude the collision:
for this honest claim too the outcome may be a collision of a fixed Poseidon2 sponge.
`V1RIdealHonestExact` excludes that for a computation that also recomputes the prover's fresh
commitments.

The binder `circuits` is not read: the instance is the same at any two values of it
(`rSteps_circuits`). -/
def V1RIdealHonestExtracts : Prop :=
  AtDeployed V1RIdealHonestExtractsAt

theorem v1RIdealHonestExtracts : V1RIdealHonestExtracts := fun _ _ =>
  v1RIdealHonestExtractsAt _ _ _

open Classical in
/-- The statement of `V1RIdealHonestRun` at a parameter list, a seed and any five tags. -/
def V1RIdealHonestRunAt (params : List ℕ) (seed : List UInt8) (T : V1Tags) : Prop :=
  ∀ (circuits : Slots (LaneStepCircuit Q 64 6 20 21 4))
    (words : Slots (List ℕ)),
    let X := rSteps 9 nine_children params seed circuits chainApp.block T
      (rIdealSides 9 params seed circuits chainApp.block T)
      (rIdealLays chainApp.block.fields) words
    let R := rScheme 9 nine_children params seed circuits chainApp.block T
      (rIdealSides 9 params seed circuits chainApp.block T)
      (rIdealLays chainApp.block.fields) words
    let L := rIdealLayout 9 nine_children params seed circuits chainApp.block T
      (rIdealLays chainApp.block.fields) words
    ∃ (z0 : X.shape.State) (ωs : List X.shape.Witness),
      ωs.length = 66 ∧ R.ScheduledRun base z0 ωs ∧
      (∀ ws : List X.shape.Witness, ws.length = 66 → R.ScheduledRun base z0 ws → ws = ωs) ∧
      ∀ lat : ∀ kind, X.Layout kind,
      ∃ A : OracleComp (PermQuery (Block (ZMod Q) 12 4)) (Block (ZMod Q) 12 4)
        (Claim R.types (Slots X.shape.AccWitness × R.IdealFinal)),
        A.QueryBound 6644395846137 ∧
        (∀ σ : Perm (Block (ZMod Q) 12 4),
          A.run (answer σ) = ⟨ωs.length, z0, ωs.foldl R.scheme.step z0,
            rProveIdeal params seed circuits chainApp.block T chainApp.block.fields words σ lat
              z0 ωs⟩ ∧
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

theorem v1RIdealHonestRunAt (params : List ℕ) (seed : List UInt8) (T : V1Tags) :
    V1RIdealHonestRunAt params seed T :=
  fun circuits words =>
    rIdealHonestRun_at 9 nine_children Params.TwoSlot.fits_nine params seed circuits words T
      rfl (rIdeal_refresh params seed circuits chainApp.block T).2
      (rIdeal_refresh params seed circuits chainApp.block T).1 rIdealRestFits
      rStepFits_chain.1

/-- **`V1RIdealSound` at the honest adversary: the extractor returns the honest run itself, or a
collision of a fixed sponge, on all but a `2^-54` share of the permutations.** For every base
list, seed, circuits and lane words, at the deployed words and tags (`rWords`, `rCertTags`)
there are an initial state `z0` and the witnesses `ωs` of a run on the schedule of 66 steps of the
reference application, with nine children, such that

* `ωs` is the only run on the schedule of 66 steps from `z0`: the reference block has one valid
  witness at each state (`chainApp_witness_unique`), so every list of 66 witnesses that is valid
  from `z0` is `ωs`, with the same witness, the same state before and the same state after at each
  step;
* for every choice of lattice layouts, one computation `A` of at most 6,644,395,846,137 queries
  returns the honest claim of that run on every permutation `σ` and the ideal final verifier
  accepts it on every `σ`, as in `V1RIdealHonestExtracts`;
* on every `σ` on which the outcome of the extractor of `V1RIdealSound` is valid for the claim, the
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
that also recomputes the prover's fresh commitments, `V1RIdealHonestExact`
(`tests.V1R.TwoSlotRHonestExact`) excludes it.

The binder `circuits` is not read: the instance is the same at any two values of it
(`rSteps_circuits`). -/
def V1RIdealHonestRun : Prop :=
  AtDeployed V1RIdealHonestRunAt

theorem v1RIdealHonestRun : V1RIdealHonestRun := fun _ _ =>
  v1RIdealHonestRunAt _ _ _

end ProtogaLattice.Tests.TwoSlotRHonest

#audit_axioms ProtogaLattice.Tests.TwoSlotRHonest.rProveCalls
#audit_axioms ProtogaLattice.Tests.TwoSlotRHonest.rCommitCalls
#audit_axioms ProtogaLattice.Tests.TwoSlotRHonest.rComputes_startAcc
#audit_axioms ProtogaLattice.Tests.TwoSlotRHonest.rComputes_certifier
#audit_axioms ProtogaLattice.Tests.TwoSlotRHonest.rComputes_baseCertAt
#audit_axioms ProtogaLattice.Tests.TwoSlotRHonest.rComputes_baseCert
#audit_axioms ProtogaLattice.Tests.TwoSlotRHonest.rComputes_proveIdeal
#audit_axioms ProtogaLattice.Tests.TwoSlotRHonest.rScheme_idealExports
#audit_axioms ProtogaLattice.Tests.TwoSlotRHonest.rIdealExplicitNonVacuous_at
#audit_axioms ProtogaLattice.Tests.TwoSlotRHonest.rCompleteExplicitNonVacuous_at
#audit_axioms ProtogaLattice.Tests.TwoSlotRHonest.rIdealHonest_at
#audit_axioms ProtogaLattice.Tests.TwoSlotRHonest.rIdealHonestExtracts_at
#audit_axioms ProtogaLattice.Tests.TwoSlotRHonest.scheduledRun_unique
#audit_axioms ProtogaLattice.Tests.TwoSlotRHonest.rIdealHonestRun_at
#audit_axioms ProtogaLattice.Tests.TwoSlotRHonest.v1RIdealExplicitNonVacuousAt
#audit_axioms ProtogaLattice.Tests.TwoSlotRHonest.v1RIdealExplicitNonVacuous
#audit_axioms ProtogaLattice.Tests.TwoSlotRHonest.v1RCompleteExplicitNonVacuousAt
#audit_axioms ProtogaLattice.Tests.TwoSlotRHonest.v1RCompleteExplicitNonVacuous
#audit_axioms ProtogaLattice.Tests.TwoSlotRHonest.v1RIdealHonestAt
#audit_axioms ProtogaLattice.Tests.TwoSlotRHonest.v1RIdealHonest
#audit_axioms ProtogaLattice.Tests.TwoSlotRHonest.v1RIdealHonestExtractsAt
#audit_axioms ProtogaLattice.Tests.TwoSlotRHonest.v1RIdealHonestExtracts
#audit_axioms ProtogaLattice.Tests.TwoSlotRHonest.v1RIdealHonestRunAt
#audit_axioms ProtogaLattice.Tests.TwoSlotRHonest.v1RIdealHonestRun
