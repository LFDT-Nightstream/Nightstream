import ProtogaLattice.Proofs.IVC.Scheme.DirectCloseRegister.HonestClaim
import ProtogaLattice.Proofs.IVC.Scheme.DirectCloseRegister.HonestRun
import tests.V1R.TwoSlotRDirectCloseSetup
import tests.V1R.TwoSlotRDirectCloseTen
import tests.Meta.AxiomAudit

/-!
# Variant R at its sizes: the constructed setup accepts what the clear final verifier accepts

Decision record: `paper/decisions/DR-045-direct-close-compression.md`, section 11.

`tests/V1R/TwoSlotRDirectCloseSetup.lean` constructs the setup `rRegisterSetup` and proves that
its game accepts a table that clears the register. Here the table is built from a clear claim:
the game accepts every claim with no hash accumulator that the clear final verifier accepts
and that fits the shape, and the honest prover's final proof of a run before its first refresh
is such a claim.

* `rRoutedClaim`: a claim with each step's witness as its slot reads it.
* `rRegisterSetup_clears`, `rRegisterSetup_complete`: **completeness at a shape.**
* `RDirectCloseSetupComplete`, `V1RDirectCloseSetupComplete`,
  `V1RDirectCloseSetupCompleteTen`: **every claim with no hash accumulator that the clear
  final verifier accepts and that fits the shape, the game accepts with probability 1**, with
  9 and 10 children, at every shape.
* `rDirectCloseSetupComplete_both`: at `bothKindsShape` the claim is asked no hash accumulator
  alone.
* `rScheme_directEarlyWith`: the honest final proof of a run of at most 65
  steps has no hash accumulator, light steps alone, and witnesses as their slots read them.
* `rRegisterSetup_honest`: **the game accepts the honest prover of a run of at most `cap + 1`
  steps on Poseidon2**, on a transcript whose clear claim is the honest claim.
* `V1RDirectCloseSetupHonest`, `V1RDirectCloseSetupHonestTen`: the same at the deployed
  instance, with 9 and 10 children.
* `V1RDirectCloseSetupNonVacuous`, `V1RDirectCloseSetupNonVacuousTen`: **the register is
  cleared**: for every `1 ≤ n ≤ 65` a valid run of `n` steps of the reference block has a
  claim that the clear final verifier accepts, a main message that clears the batch at each
  draw, and probability 1 of acceptance, at every shape with at least `n − 1` places.
-/

namespace ProtogaLattice.Tests.TwoSlotRDirectCloseHonest

open Finset Equiv ProtogaLattice ProtogaLattice.Math ProtogaLattice.Protocols
  ProtogaLattice.Protocols.IVC
  ProtogaLattice.Protocols.TwoSlot ProtogaLattice.Protocols.HashAccumulation
  ProtogaLattice.Protocols.HashAccumulation.CompiledStep ProtogaLattice.RoK
  ProtogaLattice.RoK.HashTree ProtogaLattice.Compression ProtogaLattice.Compression.Game
  ProtogaLattice.Exec
  ProtogaLattice.Exec.IVC ProtogaLattice.Exec.IVC.LaneTwoSlotIVC
  ProtogaLattice.Exec.IVC.LaneTwoSlotIVC.VariantR ProtogaLattice.Exec.Circuit
  ProtogaLattice.Exec.Circuit.TwoSlotStep ProtogaLattice.Tests.TwoSlotClosed
  ProtogaLattice.Tests.AccumulationCompiledV1 ProtogaLattice.Tests.CertTagsR
  ProtogaLattice.Tests.AccumulationCompiledR
  ProtogaLattice.Tests.AccumulationStepR
  ProtogaLattice.Tests.TwoSlotRInstance ProtogaLattice.Tests.TwoSlotRSteps
  ProtogaLattice.Tests.TwoSlotRRun ProtogaLattice.Tests.TwoSlotRIdeal
  ProtogaLattice.Tests.TwoSlotRNonVacuity
  ProtogaLattice.Tests.TwoSlotRTen ProtogaLattice.Tests.TwoSlotRIdealRun
  ProtogaLattice.Tests.TwoSlotRProverExplicit
  ProtogaLattice.Tests.TwoSlotRDirectClose ProtogaLattice.Tests.TwoSlotRDirectCloseRun
  ProtogaLattice.Tests.TwoSlotRDirectCloseCompression
  ProtogaLattice.Tests.TwoSlotRDirectCloseCompact
  ProtogaLattice.Tests.TwoSlotRDirectCloseCoin
  ProtogaLattice.Tests.TwoSlotRDirectCloseSetup
  ProtogaLattice.Tests.TwoSlotRSharedLane ProtogaLattice.Tests.AccVerifierR
open ProtogaLattice.Params.TwoSlot (limit digitRange)

attribute [local instance] fact_nonSquare_v1 fact_towerNonSquare_v1 fact_five_lt_v1
attribute [local instance high] neZero_64
local notation "Q" => Params.v1Modulus

section Scheme

variable (children : ℕ) (hK : children + 1 < 2 ^ 32) (params : List ℕ) (seed : List UInt8)
  (circuits : Slots (LaneStepCircuit Q 64 6 20 21 4)) (B : Block Q 4) (T : V1Tags)
  (Ms : CircuitKind → SideGadget) (lays : Slots (LaneLayoutC 21 (2 ^ 20) 64))
  (words : Slots (List ℕ)) (tags : List ℕ)

local notation "𝐒" => rSteps children hK params seed circuits B T Ms lays words
local notation "𝐑" => rScheme children hK params seed circuits B T Ms lays words

/-- **A clear claim with each step's witness as its slot reads it**, at variant R's sizes:
`routedClaim`. The step count, both states, the last running instance, every step's public
input and the accumulators are the claim's. A witness has `1` in its constant column and the
step's public input in its public columns, which a step circuit's system does not read of a
witness (`sat_routedWit`). -/
noncomputable def rRoutedClaim (claim : (𝐑).DirectCloseClaim (rSpot tags)) :
    (𝐑).DirectCloseClaim (rSpot tags) :=
  routedClaim (rFolds children hK params seed circuits B) Ms lays words (rVerifierStep T)
    (rSystems children hK params seed circuits B T Ms lays words) Nat.one_pos claim

/-- **The honest main message clears the register at variant R's sizes.** At a shape and on any
`O`, take a claim with a final proof that the clear final verifier accepts on `O` and that fits
the shape (`ClaimFits`). At each draw of the positions and the consistency point the prover has
a main message that clears the batch at every batching challenge, on a transcript whose clear
claim is `rRoutedClaim` of the claim. -/
theorem rRegisterSetup_clears (s : RegisterShape)
    (O : Block (ZMod Q) 12 4 → Block (ZMod Q) 12 4) (claim : (𝐑).DirectCloseClaim (rSpot tags))
    {p : DirectCloseProof (𝐑).types (𝐑).shape (SpotOpenings (𝐑).steps (rSpot tags))}
    (proof : claim.proof = some p) (accepts : (𝐑).DirectCloseAccepts (rSpot tags) O claim)
    (fits : ClaimFits (rFolds children hK params seed circuits B) Ms lays words
      (rVerifierStep T) (rSystems children hK params seed circuits B T Ms lays words)
      Nat.one_pos s.cap s.both claim) :
    let S := rRegisterSetup children hK params seed circuits B T Ms lays words tags s O
    ∀ (x : SpotCoins (rSpot tags)) (point : Fin 21 → Fq2 Q 2), ∃ m, ∀ batch,
      S.Clears ((𝐑).placesAt (rSpot tags) x.lists) (claim.steps, claim.z0, claim.zn) point m
          batch ∧
        Bundled (S.transcript (claim.steps, claim.z0, claim.zn) point m batch) ∧
        (S.transcript (claim.steps, claim.z0, claim.zn) point m batch).claim =
          rRoutedClaim children hK params seed circuits B T Ms lays words tags claim :=
  registerSetup_honest_clears _ _ _ _ _ _ _
    (rRegisterSizes children hK params seed circuits B T Ms lays words s) rfl
    (rCompiled_towerCoords _ _) (by norm_num) (rAcc_leaves_lt T) (rCompiled_accLeaves _ _)
    (fun _ => rfl)
    (fun kind => (rSharedLongest children hK params seed T circuits B Ms lays words kind).le)
    (algebraMap (ZMod Q) RField 2)
    (rCompactField children hK params seed T circuits B Ms lays words).1 2
    (fun i => (Fq4.towerBasis (q := Q) (r := 2)).coord i)
    (rCompactField children hK params seed T circuits B Ms lays words).2.1
    (rCompactField children hK params seed T circuits B Ms lays words).2.2 O
    (rRegisterLane_inside children hK params seed circuits B T Ms lays words s)
    (rSharedTerms children hK params seed T circuits B Ms lays words) claim proof accepts fits

/-- **The game accepts, with probability 1, a claim that the clear final verifier accepts and
that fits the shape**, on a transcript whose clear claim is `rRoutedClaim` of the claim. -/
theorem rRegisterSetup_complete (s : RegisterShape)
    (O : Block (ZMod Q) 12 4 → Block (ZMod Q) 12 4) (claim : (𝐑).DirectCloseClaim (rSpot tags))
    {p : DirectCloseProof (𝐑).types (𝐑).shape (SpotOpenings (𝐑).steps (rSpot tags))}
    (proof : claim.proof = some p) (accepts : (𝐑).DirectCloseAccepts (rSpot tags) O claim)
    (fits : ClaimFits (rFolds children hK params seed circuits B) Ms lays words
      (rVerifierStep T) (rSystems children hK params seed circuits B T Ms lays words)
      Nat.one_pos s.cap s.both claim) :
    let S := rRegisterSetup children hK params seed circuits B T Ms lays words tags s O
    prob (ensuring fun res => ∃ t, res = some t ∧ t.close.claim =
          rRoutedClaim children hK params seed circuits B T Ms lays words tags claim) S.game
        (fun res => ∃ t, res = some t ∧ t.close.claim =
          rRoutedClaim children hK params seed circuits B T Ms lays words tags claim) = 1 :=
  DirectCloseCoin.game_complete_prob _
    (registerSetup_lossless _ _ _ _ _ _ _ _ _ _ _ _ _ _ _ _ _ _ _ _ _ _)
    (claim.steps, claim.z0, claim.zn) (fun t => t.claim = _)
    (rRegisterSetup_clears children hK params seed circuits B T Ms lays words tags s O claim
      proof accepts fits)

/-- **The game on the constructed setup accepts what the clear final verifier accepts**, for a
claim with no hash accumulator, at `children` children. At a parameter list, a seed and five
tags, take any circuits, block, side gadgets, lane layouts and lane words, a shape of the
register and any permutation `O`. Take a clear claim with a final proof `p` such that

* the clear final verifier `DirectCloseAccepts` accepts the claim on `O`;
* the final proof holds no hash accumulator;
* each kind has at most the shape's `cap` pending steps;
* in a shape of the light kind alone, the last step is of the light kind and no step of the
  refresh kind is pending.

With `routed` the claim with each step's witness as its slot reads it (`rRoutedClaim`):

* the clear final verifier accepts `routed` on `O`;
* at each draw of the positions and the consistency point the prover has a main message, both
  depths and a table of cells of `ℤ_q`, that clears the batch at every batching challenge, on
  a transcript whose clear claim is `routed`;
* the game of `rRegisterSetup` accepts with probability 1, under the strategy `ensuring`, a
  transcript whose clear claim is `routed`;
* `routed` is the claim when each pending step and the last step is as its slot reads it.

`routed` has the claim's step count, states, last running instance, public inputs and
accumulators. It differs from the claim in the constant column and the public columns of a
step's witness alone, which no step circuit reads of a witness. A claim with no final proof is
a claim of no step, which the game rejects: its clear check asks `0 < n`. -/
def RDirectCloseSetupComplete (children : ℕ) (hK : children + 1 < 2 ^ 32) (params : List ℕ)
    (seed : List UInt8) (T : V1Tags) : Prop :=
  ∀ (circuits : Slots (LaneStepCircuit Q 64 6 20 21 4)) (B : Block Q 4)
    (Ms : CircuitKind → SideGadget) (lays : Slots (LaneLayoutC 21 (2 ^ 20) 64))
    (words : Slots (List ℕ)) (s : RegisterShape)
    (O : Block (ZMod Q) 12 4 → Block (ZMod Q) 12 4),
    let R := rScheme children hK params seed circuits B T Ms lays words
    let S := rRegisterSetup children hK params seed circuits B T Ms lays words params s O
    ∀ (claim : R.DirectCloseClaim (rSpot params))
      (p : DirectCloseProof R.types R.shape (SpotOpenings R.steps (rSpot params))),
      claim.proof = some p → R.DirectCloseAccepts (rSpot params) O claim →
      (∀ kind, p.close.acc kind = none) → (∀ kind, (p.close.pending kind).length ≤ s.cap) →
      (s.both = false →
        p.running.1.schedule.previous = .light ∧ p.close.pending .refresh = []) →
      let routed := rRoutedClaim children hK params seed circuits B T Ms lays words params claim
      R.DirectCloseAccepts (rSpot params) O routed ∧
        (∀ (x : SpotCoins (rSpot params)) (point : Fin 21 → Fq2 Q 2), ∃ m, ∀ batch,
          S.Clears (R.placesAt (rSpot params) x.lists) (claim.steps, claim.z0, claim.zn) point
              m batch ∧
            (S.transcript (claim.steps, claim.z0, claim.zn) point m batch).claim = routed) ∧
        prob (ensuring fun res => ∃ t, res = some t ∧ t.close.claim = routed) S.game
          (fun res => ∃ t, res = some t ∧ t.close.claim = routed) = 1 ∧
        ((∀ kind, (p.close.pending kind).map routedStep = p.close.pending kind) →
          routedStep p.close.last = p.close.last → routed = claim)

theorem rDirectCloseSetupComplete_of (T : V1Tags) :
    RDirectCloseSetupComplete children hK params seed T := by
  intro circuits B Ms lays words s O R S claim p proof accepts absent short light routed
  have fits : ClaimFits (rFolds children hK params seed circuits B) Ms lays words
      (rVerifierStep T) (rSystems children hK params seed circuits B T Ms lays words)
      Nat.one_pos s.cap s.both claim := fun p' held => by
    obtain rfl : p' = p := Option.some.inj (held.symm.trans proof)
    exact ⟨absent, short, light⟩
  refine ⟨routedClaim_accepts _ _ _ _ _ _ _ (fun _ => rfl) O claim accepts, fun x point => ?_,
    rRegisterSetup_complete children hK params seed circuits B T Ms lays words params s O claim
      proof accepts fits, fun pending last => routedClaim_eq _ _ _ _ _ _ _ claim
        fun p' held => ?_⟩
  · obtain ⟨m, each⟩ := rRegisterSetup_clears children hK params seed circuits B T Ms lays
      words params s O claim proof accepts fits x point
    exact ⟨m, fun batch => ⟨(each batch).1, (each batch).2.2⟩⟩
  · obtain rfl : p' = p := Option.some.inj (held.symm.trans proof)
    exact ⟨pending, last⟩

/-- **At both kinds with no hash accumulator a claim is asked no hash accumulator alone**: a
claim with a final proof that the clear final verifier accepts and that holds no hash
accumulator fits `bothKindsShape`, whose 64 places a kind are the scheme's cap. -/
theorem rDirectCloseSetupComplete_both (O : Block (ZMod Q) 12 4 → Block (ZMod Q) 12 4)
    (claim : (𝐑).DirectCloseClaim (rSpot tags))
    (accepts : (𝐑).DirectCloseAccepts (rSpot tags) O claim)
    (absent : ∀ p, claim.proof = some p → ∀ kind, p.close.acc kind = none) :
    ClaimFits (rFolds children hK params seed circuits B) Ms lays words (rVerifierStep T)
      (rSystems children hK params seed circuits B T Ms lays words) Nat.one_pos
      bothKindsShape.cap bothKindsShape.both claim := fun p held =>
  ⟨absent p held, (((𝐑).directCloseAccepts_iff O claim).mp accepts).2 p held |>.2, nofun⟩

/-! ## The honest prover of a run before its first refresh -/

set_option maxRecDepth 100000 in
/-- **The honest final proof of a run of at most 65 steps, at variant R's sizes**: it has a
last step of the light kind, no hash accumulator, as many pending light steps as the run has
folds, no pending refresh step, and every step as its slot reads it. The hypotheses are those
of `rScheme_directRunWith`. -/
theorem rScheme_directEarlyWith (fits : limit children Params.TwoSlot.cap ≤ digitRange children)
    (O : Block (ZMod Q) 12 4 → Block (ZMod Q) 12 4) (lat : ∀ kind, (𝐒).Layout kind)
    (lay : (∀ k, (𝐑).Cert k) → ∀ kind, (𝐑).Layout kind) (D : ∀ k, (𝐑).Cert k)
    (hlay : ∀ kind, (𝐑).StepCompleteWith kind (fun C => lay C kind) ((𝐑).Verified O))
    (hD : ∀ k, (𝐑).Verified O k (D k))
    (z0 : (𝐒).shape.State) (ω : (𝐒).shape.Witness) (ωs : List (𝐒).shape.Witness)
    (valid : (𝐑).scheme.ValidRun z0 (ω :: ωs)) (early : ωs.length ≤ 64) :
    ∃ p, (𝐑).proveDirectWith (rSpot tags) ((𝐒).prover lat) ((𝐑).honestCertifier O rStepCode)
        lay D O z0 (ω :: ωs) = some p ∧
      p.running.1.schedule.previous = .light ∧ (∀ kind, p.close.acc kind = none) ∧
      (p.close.pending .light).length = ωs.length ∧ p.close.pending .refresh = [] ∧
      (∀ kind, (p.close.pending kind).map routedStep = p.close.pending kind) ∧
      routedStep p.close.last = p.close.last := by
  have hq : Q ≤ 2 ^ 64 := by norm_num [Params.v1Modulus]
  have h5 : 5 ≤ Q := by norm_num [Params.v1Modulus]
  have hC : ∀ x ∈ negaChallenges Q 64 2, x ∈ Params.nega64ChallengeSet.C := fun x hx => by
    rw [Params.nega64ChallengeSet_C]
    exact hx
  have hT : Params.nega64ChallengeSet.T * ((𝐒).b - 1) ≤ Params.TwoSlot.expansion := by
    rw [Params.nega64ChallengeSet_T]
    exact le_refl 128
  have short : (ω :: ωs).length < Q := by
    have big : 66 < Q := by norm_num [Params.v1Modulus]
    simp only [List.length_cons]
    omega
  exact (𝐑).directEarly_explicit (Ds := rSpot tags) O hq h5 le_rfl (le_refl 2)
    Params.nega64ChallengeSet hC hT le_rfl fits lat lay D hlay hD
    (rSteps_compiles children hK params seed circuits B T Ms lays words) rStepCode
    (fun _ => rfl)
    (fun kind => (rSystems_degree children hK params seed circuits B T Ms lays words kind).2)
    (fun kind => rNodes_injective _ (rKindTags T kind))
    (fun kind => rCompiled_freshLeaves _ (rKindTags T kind))
    (fun kind => rCompiled_accLeaves _ (rKindTags T kind)) (fun _ => rfl) z0 ω ωs valid short
    early

/-- **The game on the constructed setup accepts the honest prover of a run**: with the
deployed side gadgets, at a shape, on Poseidon2, for the claim of the run `ωs` from `z0` with
the final proof `rProveDirectAt`,

* the clear final verifier `DirectCloseAccepts` accepts the claim;
* at each draw of the positions and the consistency point the prover has a main message that
  clears the batch at every batching challenge, on a transcript whose clear claim is the claim;
* the game of `rRegisterSetup` accepts with probability 1, under the strategy `ensuring`, a
  transcript whose clear claim is the claim. -/
def RegisterAcceptsRun
    (lat : ∀ kind, (rSteps children hK params seed circuits B T
      (rSideGadgets children params seed circuits B T) lays words).Layout kind)
    (z0 : (rSteps children hK params seed circuits B T
      (rSideGadgets children params seed circuits B T) lays words).shape.State)
    (ωs : List (rSteps children hK params seed circuits B T
      (rSideGadgets children params seed circuits B T) lays words).shape.Witness)
    (s : RegisterShape) : Prop :=
  let R := rScheme children hK params seed circuits B T
    (rSideGadgets children params seed circuits B T) lays words
  let S := rRegisterSetup children hK params seed circuits B T
    (rSideGadgets children params seed circuits B T) lays words tags s (Duplex.poseidonZ Q)
  let claim : R.DirectCloseClaim (rSpot tags) := ⟨ωs.length, z0, ωs.foldl R.scheme.step z0,
    rProveDirectAt children hK params seed circuits B T lays words tags lat z0 ωs⟩
  R.DirectCloseAccepts (rSpot tags) (Duplex.poseidonZ Q) claim ∧
    (∀ (x : SpotCoins (rSpot tags)) (point : Fin 21 → Fq2 Q 2), ∃ m, ∀ batch,
      S.Clears (R.placesAt (rSpot tags) x.lists) (claim.steps, claim.z0, claim.zn) point m
          batch ∧
        (S.transcript (claim.steps, claim.z0, claim.zn) point m batch).claim = claim) ∧
    prob (ensuring fun res => ∃ t, res = some t ∧ t.close.claim = claim) S.game
      (fun res => ∃ t, res = some t ∧ t.close.claim = claim) = 1

/-- **The game accepts the honest prover of a run before its first refresh, on Poseidon2**: at
any number of children whose honest bound fits its digits, on the span layouts after the
refresh circuit's `rows` rows and `fin` columns, for every block that fits there with its
spans, every valid run of `1 ≤ n` steps and every shape with at least `n − 1` places. -/
theorem rRegisterSetup_honest (fitsK : limit children Params.TwoSlot.cap ≤ digitRange children)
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
    (ω : (rSteps children hK params seed circuits B T
      (rSideGadgets children params seed circuits B T)
      (rSpanLays 126071 (1 + 4 + 4 + fin) spans) words).shape.Witness)
    (ωs : List (rSteps children hK params seed circuits B T
      (rSideGadgets children params seed circuits B T)
      (rSpanLays 126071 (1 + 4 + 4 + fin) spans) words).shape.Witness)
    (valid : (rScheme children hK params seed circuits B T
      (rSideGadgets children params seed circuits B T)
      (rSpanLays 126071 (1 + 4 + 4 + fin) spans) words).scheme.ValidRun z0 (ω :: ωs))
    (s : RegisterShape) (early : ωs.length ≤ s.cap) :
    RegisterAcceptsRun children hK params seed circuits B T
      (rSpanLays 126071 (1 + 4 + 4 + fin) spans) words tags lat z0 (ω :: ωs) s := by
  have places := s.places
  have short : (ω :: ωs).length < Q := by
    have big : 66 < Q := by norm_num [Params.v1Modulus]
    simp only [List.length_cons]
    omega
  have accepts := rDirectComplete_at children hK params seed circuits B T words tags fitsK
    hrows hend hle hfin spans fits lat z0 (ω :: ωs) valid short
  obtain ⟨p, proof, light, absent, pending, none, same, last⟩ :=
    rScheme_directEarlyWith children hK params seed circuits B T _
      (rSpanLays 126071 (1 + 4 + 4 + fin) spans) words tags fitsK (Duplex.poseidonZ Q) lat _ _
      (rDeployed_complete_with children hK params seed circuits B T hrows hend hle hfin spans
        words fits)
      (rBaseCert_verified children hK params seed circuits B T _
        (rSpanLays 126071 (1 + 4 + 4 + fin) spans) words (Duplex.poseidonZ Q))
      z0 ω ωs valid (early.trans places)
  have held : ∀ p', some p = some p' → p' = p := fun _ eq => (Option.some.inj eq).symm
  rw [← rProveDirectAt] at proof
  unfold RegisterAcceptsRun
  intro R S claim
  have fitsClaim : ClaimFits (rFolds children hK params seed circuits B)
      (rSideGadgets children params seed circuits B T)
      (rSpanLays 126071 (1 + 4 + 4 + fin) spans) words (rVerifierStep T)
      (rSystems children hK params seed circuits B T
        (rSideGadgets children params seed circuits B T)
        (rSpanLays 126071 (1 + 4 + 4 + fin) spans) words)
      Nat.one_pos s.cap s.both claim := fun p' eq => by
    obtain rfl := held p' (proof.symm.trans eq)
    refine ⟨absent, fun kind => ?_, fun _ => ⟨light, none⟩⟩
    cases kind
    · exact pending.le.trans early
    · exact (congrArg List.length none).le.trans (Nat.zero_le _)
  have routed : rRoutedClaim children hK params seed circuits B T
      (rSideGadgets children params seed circuits B T)
      (rSpanLays 126071 (1 + 4 + 4 + fin) spans) words tags claim = claim :=
    routedClaim_eq _ _ _ _ _ _ _ claim fun p' eq => by
      obtain rfl := held p' (proof.symm.trans eq)
      exact ⟨same, last⟩
  have cleared := rRegisterSetup_clears children hK params seed circuits B T
    (rSideGadgets children params seed circuits B T)
    (rSpanLays 126071 (1 + 4 + 4 + fin) spans) words tags s (Duplex.poseidonZ Q) claim proof
    accepts fitsClaim
  have complete := rRegisterSetup_complete children hK params seed circuits B T
    (rSideGadgets children params seed circuits B T)
    (rSpanLays 126071 (1 + 4 + 4 + fin) spans) words tags s (Duplex.poseidonZ Q) claim proof
    accepts fitsClaim
  rw [routed] at cleared complete
  refine ⟨accepts, fun x point => ?_, complete⟩
  obtain ⟨m, each⟩ := cleared x point
  exact ⟨m, fun batch => ⟨(each batch).1, (each batch).2.2⟩⟩

end Scheme

/-- **The game on the constructed setup accepts what the clear final verifier accepts, with 9
children**, for a claim with no hash accumulator: `RDirectCloseSetupComplete` at the deployed
words and tags, at every shape and on every `O`, Poseidon2 among them. -/
def V1RDirectCloseSetupComplete : Prop :=
  AtDeployed (RDirectCloseSetupComplete 9 nine_children)

theorem v1RDirectCloseSetupComplete : V1RDirectCloseSetupComplete := fun _ _ =>
  rDirectCloseSetupComplete_of 9 nine_children _ _ _

/-- **The same with 10 children.** -/
def V1RDirectCloseSetupCompleteTen : Prop :=
  AtDeployed (RDirectCloseSetupComplete 10 ten_children)

theorem v1RDirectCloseSetupCompleteTen : V1RDirectCloseSetupCompleteTen := fun _ _ =>
  rDirectCloseSetupComplete_of 10 ten_children _ _ _

/-- The statement of `V1RDirectCloseSetupHonest` at a parameter list, a seed and any
five tags. -/
def V1RDirectCloseSetupHonestAt (params : List ℕ) (seed : List UInt8) (T : V1Tags) :
    Prop :=
  ∀ (circuits : Slots (LaneStepCircuit Q 64 6 20 21 4))
    (B : Block Q 4) (spans : List Span) (words : Slots (List ℕ)),
    RStepFits 1374051 1445848 B spans →
    let X := rSteps 9 nine_children params seed circuits B T
      (rSideGadgets 9 params seed circuits B T) (rLays spans) words
    let R := rScheme 9 nine_children params seed circuits B T
      (rSideGadgets 9 params seed circuits B T) (rLays spans) words
    ∀ (lat : ∀ kind, X.Layout kind) (z0 : X.shape.State) (ω : X.shape.Witness)
      (ωs : List X.shape.Witness), R.scheme.ValidRun z0 (ω :: ωs) →
      ∀ s : RegisterShape, ωs.length ≤ s.cap →
        RegisterAcceptsRun 9 nine_children params seed circuits B T (rLays spans) words params
          lat z0 (ω :: ωs) s

theorem v1RDirectCloseSetupHonestAt (params : List ℕ) (seed : List UInt8) (T : V1Tags) :
    V1RDirectCloseSetupHonestAt params seed T :=
  fun circuits B spans words fits lat z0 ω ωs valid s early =>
    rRegisterSetup_honest 9 nine_children params seed circuits B T words params
      Params.TwoSlot.fits_nine (rDeployed_refresh params seed circuits B T).2
      (rDeployed_refresh params seed circuits B T).1 (by norm_num) (by norm_num) spans fits
      lat z0 ω ωs valid s early

/-- **The game on the constructed setup accepts the honest prover of a run before its first
refresh, with 9 children, on Poseidon2.** The step circuits are the deployed ones of
`V1RDirectCloseComplete`. Take any base list and seed, at the deployed words and tags, a block
that fits with its spans from row 1,374,051 and column 1,445,848, a valid run of `n ≥ 1` steps
and a shape of the register with at least `n − 1` places a kind: `oneStepShape` for one step,
`sevenStepShape` up to 7 steps, `beforeRefreshShape` and `bothKindsShape` up to 65 steps. For
the claim with the final proof `rProveDirectAt` of the run (`RegisterAcceptsRun`):

* the clear final verifier `DirectCloseAccepts` accepts it on Poseidon2;
* at each draw the prover has a main message that clears the batch at every batching
  challenge, on a transcript whose clear claim is the claim;
* the game of `rRegisterSetup` accepts with probability 1 a transcript whose clear claim is
  the claim.

Nothing is asked of the run but that it is valid: a run of at most 65 steps has no hash
accumulator, a last step of the light kind and no pending step of the refresh kind
(`honest_early`), and the honest witnesses are as their slots read them. The accepted claim is
the honest claim itself, not a routed one. The lattice prover's layouts `lat` are an
argument. -/
def V1RDirectCloseSetupHonest : Prop :=
  AtDeployed V1RDirectCloseSetupHonestAt

theorem v1RDirectCloseSetupHonest : V1RDirectCloseSetupHonest := fun _ _ =>
  v1RDirectCloseSetupHonestAt _ _ _

/-- The statement of `V1RDirectCloseSetupHonestTen` at a parameter list, a seed and any
five tags. -/
def V1RDirectCloseSetupHonestTenAt (params : List ℕ) (seed : List UInt8) (T : V1Tags) :
    Prop :=
  ∀ (circuits : Slots (LaneStepCircuit Q 64 6 20 21 4))
    (B : Block Q 4) (spans : List Span) (words : Slots (List ℕ)),
    RStepFits 1392643 1465654 B spans →
    let X := rSteps 10 ten_children params seed circuits B T
      (rSideGadgets 10 params seed circuits B T) (rLaysTen spans) words
    let R := rScheme 10 ten_children params seed circuits B T
      (rSideGadgets 10 params seed circuits B T) (rLaysTen spans) words
    ∀ (lat : ∀ kind, X.Layout kind) (z0 : X.shape.State) (ω : X.shape.Witness)
      (ωs : List X.shape.Witness), R.scheme.ValidRun z0 (ω :: ωs) →
      ∀ s : RegisterShape, ωs.length ≤ s.cap →
        RegisterAcceptsRun 10 ten_children params seed circuits B T (rLaysTen spans) words params
          lat z0 (ω :: ωs) s

theorem v1RDirectCloseSetupHonestTenAt (params : List ℕ) (seed : List UInt8) (T : V1Tags) :
    V1RDirectCloseSetupHonestTenAt params seed T :=
  fun circuits B spans words fits lat z0 ω ωs valid s early =>
    rRegisterSetup_honest 10 ten_children params seed circuits B T words params
      Params.TwoSlot.fits_ten (rDeployed_refresh_ten params seed circuits B T).2
      (rDeployed_refresh_ten params seed circuits B T).1 (by norm_num) (by norm_num) spans fits
      lat z0 ω ωs valid s early

/-- **The same with 10 children**, for a block that fits from row 1,392,643 and column
1,465,654. -/
def V1RDirectCloseSetupHonestTen : Prop :=
  AtDeployed V1RDirectCloseSetupHonestTenAt

theorem v1RDirectCloseSetupHonestTen : V1RDirectCloseSetupHonestTen := fun _ _ =>
  v1RDirectCloseSetupHonestTenAt _ _ _

/-- The statement of `V1RDirectCloseSetupNonVacuous` at a parameter list, a seed and
any five tags. -/
def V1RDirectCloseSetupNonVacuousAt (params : List ℕ) (seed : List UInt8) (T : V1Tags) :
    Prop :=
  RStepFits 1374051 1445848 chainApp.block chainApp.block.fields ∧
    ∀ (circuits : Slots (LaneStepCircuit Q 64 6 20 21 4))
      (words : Slots (List ℕ)) (n : ℕ), 0 < n → n ≤ 65 →
      let X := rSteps 9 nine_children params seed circuits chainApp.block T
        (rSideGadgets 9 params seed circuits chainApp.block T)
        (rLays chainApp.block.fields) words
      let R := rScheme 9 nine_children params seed circuits chainApp.block T
        (rSideGadgets 9 params seed circuits chainApp.block T)
        (rLays chainApp.block.fields) words
      ∃ (z0 : X.shape.State) (ωs : List X.shape.Witness),
        ωs.length = n ∧ R.scheme.ValidRun z0 ωs ∧
          ∀ (lat : ∀ kind, X.Layout kind) (s : RegisterShape), n ≤ s.cap + 1 →
            RegisterAcceptsRun 9 nine_children params seed circuits chainApp.block T
              (rLays chainApp.block.fields) words params lat z0 ωs s

theorem v1RDirectCloseSetupNonVacuousAt (params : List ℕ) (seed : List UInt8)
    (T : V1Tags) : V1RDirectCloseSetupNonVacuousAt params seed T := by
  refine ⟨rStepFits_chain.1, fun circuits words n positive early => ?_⟩
  intro X R
  obtain ⟨ωs, length, run⟩ := exists_validRun R.scheme chainApp.witness
    (fun z => (chainApp.block_complete z).1) n fun _ => 0
  refine ⟨fun _ => 0, ωs, length, run, fun lat s places => ?_⟩
  rcases ωs with _ | ⟨ω, ωs⟩
  · exact absurd length (by simp only [List.length_nil]; omega)
  · exact v1RDirectCloseSetupHonestAt params seed T circuits chainApp.block
      chainApp.block.fields words rStepFits_chain.1 lat _ ω ωs run s
      (by simp only [List.length_cons] at length; omega)

/-- **The register of the constructed setup is cleared, and the game's verifier accepts**:
`V1RDirectCloseSetupHonest` is not empty. The reference block fits on its `field` spans, and
for every base list, seed, circuits and lane words, at the deployed words and tags, and every
`1 ≤ n ≤ 65`, there are an initial state and witnesses of a valid run of `n` steps of the
reference application `chainApp` such that, on every choice of lattice layouts and at every
shape with at least `n − 1` places a kind, the clear final verifier accepts the honest claim on
Poseidon2, the honest main message clears the batch at each draw, and the game accepts with
probability 1. At `n = 1` the shape `oneStepShape` is among them. So the bound of
`V1RDirectCloseSetup` is on a verifier that accepts. -/
def V1RDirectCloseSetupNonVacuous : Prop :=
  AtDeployed V1RDirectCloseSetupNonVacuousAt

theorem v1RDirectCloseSetupNonVacuous : V1RDirectCloseSetupNonVacuous := fun _ _ =>
  v1RDirectCloseSetupNonVacuousAt _ _ _

/-- The statement of `V1RDirectCloseSetupNonVacuousTen` at a parameter list, a seed and
any five tags. -/
def V1RDirectCloseSetupNonVacuousTenAt (params : List ℕ) (seed : List UInt8) (T : V1Tags) :
    Prop :=
  RStepFits 1392643 1465654 chainApp.block chainApp.block.fields ∧
    ∀ (circuits : Slots (LaneStepCircuit Q 64 6 20 21 4))
      (words : Slots (List ℕ)) (n : ℕ), 0 < n → n ≤ 65 →
      let X := rSteps 10 ten_children params seed circuits chainApp.block T
        (rSideGadgets 10 params seed circuits chainApp.block T)
        (rLaysTen chainApp.block.fields) words
      let R := rScheme 10 ten_children params seed circuits chainApp.block T
        (rSideGadgets 10 params seed circuits chainApp.block T)
        (rLaysTen chainApp.block.fields) words
      ∃ (z0 : X.shape.State) (ωs : List X.shape.Witness),
        ωs.length = n ∧ R.scheme.ValidRun z0 ωs ∧
          ∀ (lat : ∀ kind, X.Layout kind) (s : RegisterShape), n ≤ s.cap + 1 →
            RegisterAcceptsRun 10 ten_children params seed circuits chainApp.block T
              (rLaysTen chainApp.block.fields) words params lat z0 ωs s

theorem v1RDirectCloseSetupNonVacuousTenAt (params : List ℕ) (seed : List UInt8)
    (T : V1Tags) : V1RDirectCloseSetupNonVacuousTenAt params seed T := by
  refine ⟨rStepFits_chain_ten.1, fun circuits words n positive early => ?_⟩
  intro X R
  obtain ⟨ωs, length, run⟩ := exists_validRun R.scheme chainApp.witness
    (fun z => (chainApp.block_complete z).1) n fun _ => 0
  refine ⟨fun _ => 0, ωs, length, run, fun lat s places => ?_⟩
  rcases ωs with _ | ⟨ω, ωs⟩
  · exact absurd length (by simp only [List.length_nil]; omega)
  · exact v1RDirectCloseSetupHonestTenAt params seed T circuits chainApp.block
      chainApp.block.fields words rStepFits_chain_ten.1 lat _ ω ωs run s
      (by simp only [List.length_cons] at length; omega)

/-- **The same with 10 children.** -/
def V1RDirectCloseSetupNonVacuousTen : Prop :=
  AtDeployed V1RDirectCloseSetupNonVacuousTenAt

theorem v1RDirectCloseSetupNonVacuousTen : V1RDirectCloseSetupNonVacuousTen := fun _ _ =>
  v1RDirectCloseSetupNonVacuousTenAt _ _ _

end ProtogaLattice.Tests.TwoSlotRDirectCloseHonest

#audit_axioms ProtogaLattice.Tests.TwoSlotRDirectCloseHonest.rRegisterSetup_clears
#audit_axioms ProtogaLattice.Tests.TwoSlotRDirectCloseHonest.rRegisterSetup_complete
#audit_axioms ProtogaLattice.Tests.TwoSlotRDirectCloseHonest.rDirectCloseSetupComplete_of
#audit_axioms ProtogaLattice.Tests.TwoSlotRDirectCloseHonest.rDirectCloseSetupComplete_both
#audit_axioms ProtogaLattice.Tests.TwoSlotRDirectCloseHonest.rScheme_directEarlyWith
#audit_axioms ProtogaLattice.Tests.TwoSlotRDirectCloseHonest.rRegisterSetup_honest
#audit_axioms ProtogaLattice.Tests.TwoSlotRDirectCloseHonest.v1RDirectCloseSetupComplete
#audit_axioms ProtogaLattice.Tests.TwoSlotRDirectCloseHonest.v1RDirectCloseSetupCompleteTen
#audit_axioms ProtogaLattice.Tests.TwoSlotRDirectCloseHonest.v1RDirectCloseSetupHonestAt
#audit_axioms ProtogaLattice.Tests.TwoSlotRDirectCloseHonest.v1RDirectCloseSetupHonest
#audit_axioms ProtogaLattice.Tests.TwoSlotRDirectCloseHonest.v1RDirectCloseSetupHonestTenAt
#audit_axioms ProtogaLattice.Tests.TwoSlotRDirectCloseHonest.v1RDirectCloseSetupHonestTen
#audit_axioms ProtogaLattice.Tests.TwoSlotRDirectCloseHonest.v1RDirectCloseSetupNonVacuousAt
#audit_axioms ProtogaLattice.Tests.TwoSlotRDirectCloseHonest.v1RDirectCloseSetupNonVacuous
#audit_axioms ProtogaLattice.Tests.TwoSlotRDirectCloseHonest.v1RDirectCloseSetupNonVacuousTenAt
#audit_axioms ProtogaLattice.Tests.TwoSlotRDirectCloseHonest.v1RDirectCloseSetupNonVacuousTen
