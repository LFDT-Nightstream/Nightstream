import tests.V1R.TwoSlotRDirectCloseIdealLaneWitness
import tests.V1R.TwoSlotRDirectCloseAlignedSolvedIdeal
import tests.Meta.AxiomAudit

/-!
# Variant R at its sizes: one honest prover of the reduced register with the ideal lane over
the uniform permutation

Decision record: `paper/decisions/DR-051-final-proof-size-reduction.md`, section 19.

`V1RDirectCloseAlignedSolvedIdealLane` bounds every prover of the game of
`rAlignedSolvedIdeal` in one experiment over a uniform permutation, and
`AlignedIdealLaneHonestCertified` has an accepted prover for each permutation. This file has
one prover for the experiment, as `tests/V1R/TwoSlotRDirectCloseIdealLaneWitness.lean` has
for the first register: it computes what the honest prover reads of the permutation
(`rHonestData`) by forward queries, and then plays the honest prover of a permutation with
those values.

* `RAlignedSolvedIdealLaneExtractsFor`, `rAlignedSolvedIdealLaneExtracts_of`: **a prover
  accepted with probability 1 over the permutation has a lift on which the extractor succeeds
  with probability above `1 − 2^−53`.**
* `rAlignedSolvedIdeal_honest_family`: a family of provers indexed by the data, each accepted
  on every permutation with its data.
* `rAlignedSolvedIdeal_honest_one`: **one prover, accepted with probability 1 over the
  uniform permutation.**
* `RAlignedSolvedIdealLaneWitnessFor`, `rAlignedSolvedIdealLaneWitness_of`: that prover is
  within the hypotheses of the knowledge bound, and the extractor succeeds on its lift with
  probability above `1 − 2^−53`.
* `V1RDirectCloseAlignedSolvedIdealLaneWitness`,
  `V1RDirectCloseAlignedSolvedIdealLaneWitnessTen`: at the ideal step circuits with 9 and 10
  children on each of the three maps, for runs of at most `2^27` steps.

The count of queries is that of one way to compute the data and not that of an efficient
prover. The extractor's success is a run on the schedule or a collision of a fixed sponge, and
no theorem here bounds the second.
-/

namespace ProtogaLattice.Tests.TwoSlotRDirectCloseAlignedSolvedWitness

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
  ProtogaLattice.Tests.TwoSlotRTen ProtogaLattice.Tests.TwoSlotRIdealRun
  ProtogaLattice.Tests.TwoSlotRTransferPremises
  ProtogaLattice.Tests.TwoSlotRDirectClose ProtogaLattice.Tests.TwoSlotRDirectCloseTransfer
  ProtogaLattice.Tests.TwoSlotRDirectCloseCompression
  ProtogaLattice.Tests.TwoSlotRDirectCloseCompact
  ProtogaLattice.Tests.TwoSlotRDirectCloseCoin
  ProtogaLattice.Tests.TwoSlotRSharedLane ProtogaLattice.Tests.AccVerifierR
  ProtogaLattice.Tests.TwoSlotRDirectCloseSetup
  ProtogaLattice.Tests.TwoSlotRDirectCloseAccSetup
  ProtogaLattice.Tests.TwoSlotRDirectCloseAccHonest
  ProtogaLattice.Tests.TwoSlotRDirectCloseAccEvery
  ProtogaLattice.Tests.TwoSlotRDirectCloseIdealLane
  ProtogaLattice.Tests.TwoSlotRDirectCloseAlignedSolvedEvery
  ProtogaLattice.Tests.TwoSlotRDirectCloseRun ProtogaLattice.Tests.TwoSlotRProverExplicit
  ProtogaLattice.Tests.TwoSlotRIdealTen
  ProtogaLattice.Tests.TwoSlotRDirectCloseCubed
  ProtogaLattice.Tests.TwoSlotRDirectCloseHidden
  ProtogaLattice.Tests.TwoSlotRDirectCloseHiddenCells
  ProtogaLattice.Tests.TwoSlotRCubeCount ProtogaLattice.Tests.TwoSlotRBlockFit
  ProtogaLattice.Tests.TwoSlotRDirectCloseHiddenShared
  ProtogaLattice.Tests.TwoSlotRDirectCloseAligned
  ProtogaLattice.Tests.TwoSlotRDirectCloseAlignedShared
  ProtogaLattice.Tests.TwoSlotRDirectCloseAlignedHonest
  ProtogaLattice.Tests.TwoSlotRDirectCloseAlignedSolved
  ProtogaLattice.Tests.TwoSlotRDirectCloseAlignedSolvedHonest
  ProtogaLattice.Tests.TwoSlotRDirectCloseHiddenSplit
  ProtogaLattice.Tests.TwoSlotRDirectCloseHiddenSolved
  ProtogaLattice.Exec.IVC.DirectFresh ProtogaLattice.Exec.IVC.DirectFresh.SharedLane
  ProtogaLattice.Compression.Game.Interaction ProtogaLattice.Exec.Poseidon2.Pinned
open ProtogaLattice.Params.TwoSlot (limit digitRange)

attribute [local instance] fact_nonSquare_v1 fact_towerNonSquare_v1 fact_five_lt_v1
attribute [local instance high] neZero_64
local notation "Q" => Params.v1Modulus

open ProtogaLattice.Tests.TwoSlotRDirectCloseIdealLaneJoint
  ProtogaLattice.Tests.TwoSlotRDirectCloseIdealLaneWitness
  ProtogaLattice.Tests.TwoSlotRDirectCloseAlignedSolvedIdeal ProtogaLattice.Tests.TwoSlotRHonest
  ProtogaLattice.RoK.OracleComp

/-- **A prover that the ideal final verifier accepts with probability 1 has a lift on which
the extractor succeeds almost always.** For variant R at its sizes, the layouts `L`, a shape,
the bases of an aligned map, any weights and the register `rAlignedSolvedIdeal`: take any
state-restoration prover of the register's game with at most `m` queries and `n`
restorations, `m + 2 · (n + 1) ≤ 2^64`, a bound of at most `2^49` exported certificates a
kind, and a property `P` of its output, such that over a uniform permutation and the coins
the ideal final verifier accepts the prover with valid certificates on an output with `P`
with probability 1. Then on the lift of the prover padded to `n` restorations the extractor
returns a run on the schedule or a collision of a fixed sponge, on an output with `P`, with
probability at least `1 − (n / 2^119 + rCoinError)`, which is above `1 − 2^−53`. -/
def RAlignedSolvedIdealLaneExtractsFor {children : ℕ} {hK : children + 1 < 2 ^ 32}
    {params : List ℕ} {seed : List UInt8} {circuits : Slots (LaneStepCircuit Q 64 6 20 21 4)}
    {B : Block Q 4} {T : V1Tags} {Ms : CircuitKind → SideGadget}
    {lays : Slots (LaneLayoutC 21 (2 ^ 20) 64)} {words : Slots (List ℕ)}
    (L : ∀ kind, (rScheme children hK params seed circuits B T Ms lays words).Layout kind)
    (s : AccShape) {fbase tbase : ℕ} (bases : AlignedBases s.hosted fbase tbase)
    (cube : Fin 3 → ℕ → ℕ → Fq2 Q 2) (ycube : CircuitKind → Fin 2 → ℕ → ℕ → Fq2 Q 2) : Prop :=
  let R := rScheme children hK params seed circuits B T Ms lays words
  let D := rAlignedSolvedIdeal children hK params seed circuits B T Ms lays words params s
    bases cube ycube
  ∀ (α : Type) (claimOf : α → R.DirectCloseIdealClaim (rSpot params))
    (prover : Restorer (PermQuery (RoK.Block (ZMod Q) 12 4)) (RoK.Block (ZMod Q) 12 4)
      D.game α) (m n : ℕ),
    prover.Asks m → prover.AtMost n → m + 2 * (n + 1) ≤ 2 ^ 64 →
    ∀ bound : CircuitKind → ℕ, (∀ kind, bound kind ≤ 2 ^ 49) → ∀ P : α → Prop,
      share (fun σ : Perm (RoK.Block (ZMod Q) 12 4) => PermQuery.answer σ) (prover.erase [])
          (fun σ _ y => R.IdealLaneCertified (rSpot params) bound Prod.snd
            (claimOf ∘ Prod.fst) σ y ∧ P y.1) = 1 →
      1 - ((n : ℝ) * (1 / 2 ^ 119) +
          ((rCoinError (bound .light) (bound .refresh)
            (m + 2 * (n + 1) + rCoinCalls 134 (bound .light) (bound .refresh)) : ℚ) : ℝ)) ≤
        share (fun σ : Perm (RoK.Block (ZMod Q) 12 4) => PermQuery.answer σ)
          ((D.lift (prover.padTo n)).erase [])
          (fun σ tr y => R.CoinExtracted (rSpot params) L rStepCode (rStepCorrector RField)
            bound Prod.snd (claimOf ∘ Prod.fst) σ tr y ∧ P y.1) ∧
      (1 : ℝ) - 1 / 2 ^ 53 <
        1 - ((n : ℝ) * (1 / 2 ^ 119) +
          ((rCoinError (bound .light) (bound .refresh)
            (m + 2 * (n + 1) + rCoinCalls 134 (bound .light) (bound .refresh)) : ℚ) : ℝ))

set_option maxRecDepth 100000 in
theorem rAlignedSolvedIdealLaneExtracts_of {children : ℕ} {hK : children + 1 < 2 ^ 32}
    {params : List ℕ} {seed : List UInt8} {circuits : Slots (LaneStepCircuit Q 64 6 20 21 4)}
    {B : Block Q 4} {T : V1Tags} {Ms : CircuitKind → SideGadget}
    {lays : Slots (LaneLayoutC 21 (2 ^ 20) 64)} {words : Slots (List ℕ)}
    {L : ∀ kind, (rScheme children hK params seed circuits B T Ms lays words).Layout kind}
    {s : AccShape} {fbase tbase : ℕ} {bases : AlignedBases s.hosted fbase tbase}
    {cube : Fin 3 → ℕ → ℕ → Fq2 Q 2} {ycube : CircuitKind → Fin 2 → ℕ → ℕ → Fq2 Q 2}
    (knowledge : RAlignedSolvedIdealLaneKnowledgeFor L s bases cube ycube) :
    RAlignedSolvedIdealLaneExtractsFor L s bases cube ycube := by
  intro α claimOf prover m n asks atMost hn bound hb P accepted
  have both := knowledge α claimOf prover m n asks atMost hn bound hb
  have compared := both.2.1 P
  rw [accepted] at compared
  exact ⟨by linarith, by linarith [both.2.2]⟩

section Honest

variable (children : ℕ) (hK : children + 1 < 2 ^ 32) (params : List ℕ) (seed : List UInt8)
  (circuits : Slots (LaneStepCircuit Q 64 6 20 21 4)) (B : Block Q 4) (T : V1Tags)
  (words : Slots (List ℕ)) {rows fin : ℕ} (spans : List Span)

local notation "𝐈" => rIdealSides children params seed circuits B T
local notation "𝐋" => rSpanLays 126071 (1 + 4 + 4 + fin) spans
local notation "𝐒" => rSteps children hK params seed circuits B T 𝐈 𝐋 words
local notation "𝐑" => rScheme children hK params seed circuits B T 𝐈 𝐋 words

set_option maxRecDepth 100000 in
/-- **The honest provers of the game of `rAlignedSolvedIdeal` as a family indexed by what
they read of the permutation, at the ideal side gadgets.** Under the hypotheses of
`rAlignedSolvedIdeal_honest_ideal`: a family of provers of the register's game indexed by the
values of `rHonestData`, each with no query and at most 72 restorations, such that on every
permutation `σ`, queried forwards and backwards, with probability 1 the game accepts the
prover of `rHonestData σ` on a transcript whose paths hash on `σ`, with valid certificates on
`σ` (`IdealLaneCertified`), for an ideal claim of the run (`RunClaimed`) whose certificates
are the honest prover's `rDirectExportsAt` on `σ`.

The prover of a value is the honest prover of some permutation with that value. It is
accepted on `σ` because the honest paths on that permutation are in the value, so they open on
`σ` (`AccOpensOn`), and the last state of the run is in the value, so its certificates are
those that verify on `σ`. -/
theorem rAlignedSolvedIdeal_honest_family
    (fitsK : limit children Params.TwoSlot.cap ≤ digitRange children)
    (hrows : (rRows (rFolds children hK params seed circuits B .refresh)
      (rTags children params seed circuits B T) (𝐈 .refresh)).length = rows)
    (hend : rEnd (rFolds children hK params seed circuits B .refresh)
      (rTags children params seed circuits B T) (𝐈 .refresh) = fin)
    (rest : RRestFits rows fin) (fits : RStepFits (4 + 4 + 120270) 126071 B spans)
    (lat : ∀ kind, (𝐒).Layout kind) (z0 : (𝐒).shape.State) (ω : (𝐒).shape.Witness)
    (ωs : List (𝐒).shape.Witness) (valid : (𝐑).ScheduledRun base z0 (ω :: ωs))
    (short : (ω :: ωs).length < Q) (s : AccShape) {fbase tbase : ℕ}
    (bases : AlignedBases s.hosted fbase tbase) (hosted : 1 ≤ s.hosted)
    (early : s.hosted = 1 → (ω :: ωs).length ≤ 4290)
    (room : AlignedRoom children hK params seed circuits B T 𝐈 𝐋 words tbase)
    (bound : CircuitKind → ℕ)
    (hbound : ∀ kind, refreshCount 64 kind ((ω :: ωs).length - 1) ≤ bound kind) :
    ∃ P : _ → Restorer (PermQuery (RoK.Block (ZMod Q) 12 4)) (RoK.Block (ZMod Q) 12 4)
        (rAlignedSolvedIdeal children hK params seed circuits B T 𝐈 𝐋 words params s bases
          (rAlignedCube children hK params seed circuits B T 𝐈 𝐋 words tbase)
          (rAlignedTowerCube children hK params seed circuits B T 𝐈 𝐋 words tbase)).game
        (((𝐑).DirectCloseClaim (rSpot params) × (∀ kind, List ((𝐑).Cert kind))) ×
          Option ((𝐑).CoinTranscript (rSpot params) (Fq2 Q 2))),
      (∀ x, (P x).Asks 0 ∧ (P x).AtMost 72) ∧ ∀ σ : Perm (RoK.Block (ZMod Q) 12 4),
        prob (PermQuery.answer σ)
          ((P (rHonestData children hK params seed circuits B T 𝐋 words σ lat z0 ω ωs)).erase [])
          (fun _ y => ((𝐑).IdealLaneCertified (rSpot params) bound Prod.snd
              (rWitnessClaimOf children hK params seed circuits B T 𝐋 words ∘ Prod.fst) σ y ∧
            RunClaimed children hK params seed circuits B T 𝐋 words z0 (ω :: ωs)
              (rWitnessClaimOf children hK params seed circuits B T 𝐋 words y.1)) ∧
            (rWitnessClaimOf children hK params seed circuits B T 𝐋 words y.1).2 =
              rDirectExportsAt children hK params seed circuits B T 𝐋 words σ lat z0
                (ω :: ωs)) = 1 := by
  refine Restorer.exists_family_of_each
    (fun O => rHonestData children hK params seed circuits B T 𝐋 words O lat z0 ω ωs)
    (fun σ y => ((𝐑).IdealLaneCertified (rSpot params) bound Prod.snd
        (rWitnessClaimOf children hK params seed circuits B T 𝐋 words ∘ Prod.fst) σ y ∧
      RunClaimed children hK params seed circuits B T 𝐋 words z0 (ω :: ωs)
        (rWitnessClaimOf children hK params seed circuits B T 𝐋 words y.1)) ∧
      (rWitnessClaimOf children hK params seed circuits B T 𝐋 words y.1).2 =
        rDirectExportsAt children hK params seed circuits B T 𝐋 words σ lat z0 (ω :: ωs))
    fun τ => ?_
  obtain ⟨p, held, accepts, fitsClaim, within, -, opens, light, refresh⟩ :=
    rDirectIdeal_honest_claim children hK params seed circuits B T words fitsK hrows hend rest
      spans fits lat z0 ω ωs valid short s hosted early bound hbound τ
  obtain ⟨prover, rounds, asks, sure⟩ := rAlignedSolvedIdeal_honest_prover_on children hK
    params seed circuits B T 𝐈 𝐋 words s bases τ _ held accepts fitsClaim room bound _ within
    opens
  refine ⟨prover.mapOut fun a =>
      (((⟨(ω :: ωs).length, z0, (ω :: ωs).foldl (𝐑).scheme.step z0,
          rProveDirectIdealAt children hK params seed circuits B T 𝐋 words params τ lat z0
            (ω :: ωs)⟩ : (𝐑).DirectCloseClaim (rSpot params)),
        rDirectExportsAt children hK params seed circuits B T 𝐋 words τ lat z0 (ω :: ωs)), a),
    Restorer.asks_mapOut _ asks,
    Restorer.atMost_mapOut _ rounds.atMost, fun σ same => ?_⟩
  rw [Restorer.prob_erase_mapOut]
  obtain ⟨pσ, heldσ, -, fitsσ, -, verifiedσ, -, -, -⟩ :=
    rDirectIdeal_honest_claim children hK params seed circuits B T words fitsK hrows hend rest
      spans fits lat z0 ω ωs valid short s hosted early bound hbound σ
  have same' := same
  simp only [rHonestData, Prod.mk.injEq] at same'
  obtain ⟨runEq, lightEq, refreshEq⟩ := same'
  have exportsEq : rDirectExportsAt children hK params seed circuits B T 𝐋 words σ lat z0
      (ω :: ωs) = rDirectExportsAt children hK params seed circuits B T 𝐋 words τ lat z0
      (ω :: ωs) := by
    rw [rDirectExportsAt_cons, rDirectExportsAt_cons, runEq]
  have accEq : ∀ kind,
      ((rRunAt children hK params seed circuits B T 𝐋 words σ lat z0 ω ωs).book kind).acc =
      ((rRunAt children hK params seed circuits B T 𝐋 words τ lat z0 ω ωs).book kind).acc :=
    fun kind => by rw [runEq]
  have tableEq : ∀ kind,
      rOpenTable children hK params seed circuits B T 𝐋 words σ
        (rRunAt children hK params seed circuits B T 𝐋 words σ lat z0 ω ωs) kind =
      rOpenTable children hK params seed circuits B T 𝐋 words τ
        (rRunAt children hK params seed circuits B T 𝐋 words τ lat z0 ω ωs) kind :=
    fun kind => by
      cases kind
      · exact lightEq
      · exact refreshEq
  have opened : AccOpensOn (rFolds children hK params seed circuits B) 𝐈 𝐋 words
      (rVerifierStep T) (rSystems children hK params seed circuits B T 𝐈 𝐋 words) Nat.one_pos
      τ σ p.close := by
    obtain rfl : _ = p := Option.some.inj
      ((rProveDirectIdealAt_cons children hK params seed circuits B T 𝐋 words params τ lat z0 ω
        ωs).symm.trans held)
    obtain rfl : _ = pσ := Option.some.inj
      ((rProveDirectIdealAt_cons children hK params seed circuits B T 𝐋 words params σ lat z0 ω
        ωs).symm.trans heldσ)
    intro kind inst opening present i
    have mapped : (((rRunAt children hK params seed circuits B T 𝐋 words τ lat z0 ω ωs).book
        kind).acc).map (fun aW => (aW.1, ((𝐑).steps kind).spotOpen (rSpot params kind) τ aW.1
          aW.2)) = some (inst, opening) := present
    rcases book : ((rRunAt children hK params seed circuits B T 𝐋 words τ lat z0 ω ωs).book
      kind).acc with _ | aW
    · rw [book] at mapped
      cases mapped
    · rw [book] at mapped
      obtain ⟨rfl, rfl⟩ := Prod.mk.inj (Option.some.inj mapped)
      have presentσ : ((𝐑).directClose (rSpot params) σ
          (rRunAt children hK params seed circuits B T 𝐋 words σ lat z0 ω ωs)).acc kind =
          some (aW.1, ((𝐑).steps kind).spotOpen (rSpot params kind) σ aW.1 aW.2) := by
        change (((rRunAt children hK params seed circuits B T 𝐋 words σ lat z0 ω ωs).book
          kind).acc).map _ = _
        rw [accEq kind, book]
        rfl
      have self := accOpensOn_self (rFolds children hK params seed circuits B) 𝐈 𝐋 words
        (rVerifierStep T) (rSystems children hK params seed circuits B T 𝐈 𝐋 words) Nat.one_pos
        (rCompiled_accLeaves _ _) σ _ (fitsσ _ heldσ).2.2 kind _ _ presentσ i
      have paths := tableEq kind
      unfold rOpenTable at paths
      rw [accEq kind, book] at paths
      have path := congrFun (Option.some.inj paths) i
      exact (congrArg (fun q => (rVerifierStep T).acc.VerifiesOn σ aW.1.root
        ((rVerifierStep T).coords
          ((Code.cubeWord 25).symm (((𝐑).steps kind).step.code.encode aW.2.msg) i)) q)
        path).mp self
  have verified : ∀ kind, ∀ C ∈ rDirectExportsAt children hK params seed circuits B T 𝐋 words τ
      lat z0 (ω :: ωs) kind, (𝐑).Verified σ kind C := exportsEq ▸ verifiedσ
  refine le_antisymm (Interaction.prob_le_one _ _ _) ?_
  rw [← sure σ opened verified]
  refine Interaction.prob_mono _ _ ?_
  rintro _ ⟨a, result⟩ ⟨certified, t, rfl, routed⟩
  obtain ⟨p', samep, -, present⟩ := routedCoinClaim_proof_on children hK params seed circuits B T
    𝐈 𝐋 words τ t.coins.lists _ held
  have named : (rHonestClaimOf children hK params seed circuits B T 𝐈 𝐋 words
      (⟨(ω :: ωs).length, z0, (ω :: ωs).foldl (𝐑).scheme.step z0,
        rProveDirectIdealAt children hK params seed circuits B T 𝐋 words params τ lat z0
          (ω :: ωs)⟩ : (𝐑).DirectCloseClaim (rSpot params))
      (rDirectExportsAt children hK params seed circuits B T 𝐋 words τ lat z0 (ω :: ωs))
      (some t)).1 = _ := routed
  exact ⟨⟨certified, congrArg (·.steps) named, congrArg (·.z0) named, congrArg (·.zn) named, p',
    (congrArg (·.proof) named).trans samep, fun long => present _ (light long),
    fun long => present _ (refresh long)⟩, exportsEq.symm⟩


set_option maxRecDepth 100000 in
/-- **One honest prover of the game of `rAlignedSolvedIdeal`, over a uniform permutation, at
the ideal side gadgets.** Under the hypotheses of `rAlignedSolvedIdeal_honest_family`, for a
run of `n + 1` steps: one prover of the register's game asks at most
`(n + 2) · 96,295,591,973 + 2^27 · 64,570,081` queries, has at most 72 restorations, and over
a uniform permutation `σ` and the coins, with probability 1, the game accepts it on a
transcript whose paths hash on `σ`, with valid certificates on `σ` (`IdealLaneCertified`),
for an ideal claim of the run (`RunClaimed`) whose certificates are the honest prover's
`rDirectExportsAt` on `σ`.

The prover is the same tree for every permutation. It computes `rHonestData` by forward
queries (`rComputes_honestData`) and then plays the family's prover of that value. -/
theorem rAlignedSolvedIdeal_honest_one
    (fitsK : limit children Params.TwoSlot.cap ≤ digitRange children)
    (hrows : (rRows (rFolds children hK params seed circuits B .refresh)
      (rTags children params seed circuits B T) (𝐈 .refresh)).length = rows)
    (hend : rEnd (rFolds children hK params seed circuits B .refresh)
      (rTags children params seed circuits B T) (𝐈 .refresh) = fin)
    (rest : RRestFits rows fin) (fits : RStepFits (4 + 4 + 120270) 126071 B spans)
    (lat : ∀ kind, (𝐒).Layout kind) (z0 : (𝐒).shape.State) (ω : (𝐒).shape.Witness)
    (ωs : List (𝐒).shape.Witness) (valid : (𝐑).ScheduledRun base z0 (ω :: ωs))
    (short : (ω :: ωs).length < Q) (s : AccShape) {fbase tbase : ℕ}
    (bases : AlignedBases s.hosted fbase tbase) (hosted : 1 ≤ s.hosted)
    (early : s.hosted = 1 → (ω :: ωs).length ≤ 4290)
    (room : AlignedRoom children hK params seed circuits B T 𝐈 𝐋 words tbase)
    (bound : CircuitKind → ℕ)
    (hbound : ∀ kind, refreshCount 64 kind ((ω :: ωs).length - 1) ≤ bound kind) :
    ∃ X : Restorer (PermQuery (RoK.Block (ZMod Q) 12 4)) (RoK.Block (ZMod Q) 12 4)
        (rAlignedSolvedIdeal children hK params seed circuits B T 𝐈 𝐋 words params s bases
          (rAlignedCube children hK params seed circuits B T 𝐈 𝐋 words tbase)
          (rAlignedTowerCube children hK params seed circuits B T 𝐈 𝐋 words tbase)).game
        (((𝐑).DirectCloseClaim (rSpot params) × (∀ kind, List ((𝐑).Cert kind))) ×
          Option ((𝐑).CoinTranscript (rSpot params) (Fq2 Q 2))),
      X.Asks ((ωs.length + 2) * 96295591973 + 2 ^ 27 * 64570081) ∧ X.AtMost 72 ∧
        share (fun σ : Perm (RoK.Block (ZMod Q) 12 4) => PermQuery.answer σ) (X.erase [])
          (fun σ _ y => ((𝐑).IdealLaneCertified (rSpot params) bound Prod.snd
              (rWitnessClaimOf children hK params seed circuits B T 𝐋 words ∘ Prod.fst) σ y ∧
            RunClaimed children hK params seed circuits B T 𝐋 words z0 (ω :: ωs)
              (rWitnessClaimOf children hK params seed circuits B T 𝐋 words y.1)) ∧
            (rWitnessClaimOf children hK params seed circuits B T 𝐋 words y.1).2 =
              rDirectExportsAt children hK params seed circuits B T 𝐋 words σ lat z0
                (ω :: ωs)) = 1 := by
  obtain ⟨P, bounds, wins⟩ := rAlignedSolvedIdeal_honest_family children hK params seed circuits
    B T words spans fitsK hrows hend rest fits lat z0 ω ωs valid short s bases hosted early room
    bound hbound
  obtain ⟨X, asks, atMost, sure⟩ := Restorer.exists_prover_of_computes
    (rComputes_honestData children hK params seed circuits B T 𝐋 words lat z0 ω ωs) P
    (fun x => (bounds x).1) (fun x => (bounds x).2) _ wins
  exact ⟨X, asks.mono (le_of_eq (Nat.add_zero _)), atMost, sure⟩

end Honest

/-- **One honest prover in the experiment of the knowledge bound of the reduced register with
the ideal lane, and the extractor's success on it.** For variant R at its sizes with the ideal
side gadgets, the layouts `L`, a shape, an aligned map, the register `rAlignedSolvedIdeal`
with the weights `rAlignedCube` and `rAlignedTowerCube`, a run `ω :: ωs` of `n + 1` steps from
`z0` and a bound on the exported certificates: one state-restoration prover of the game

* asks at most `m = (n + 2) · 96,295,591,973 + 2^27 · 64,570,081` queries and has at most 72
  restorations, and `m + 2 · 73 ≤ 2^64`, so it is within the hypotheses of
  `RAlignedSolvedIdealLaneKnowledgeFor`;
* over a uniform permutation `σ` and the coins, with probability 1, is accepted by the ideal
  final verifier with valid certificates on `σ` (`IdealLaneCertified`) for an ideal claim of
  the run (`RunClaimed`) whose certificates are the honest prover's `rDirectExportsAt` on `σ`;
* has a lift, padded to 72 restorations, on which over a uniform permutation the extractor
  returns a run on the schedule or a collision of a fixed sponge (`CoinExtracted`), for an
  ideal claim of the run, with probability at least `1 − (72 / 2^119 + rCoinError)`, which is
  above `1 − 2^−53`.

The prover is one tree for every permutation. The number of queries is that of one way to
compute the honest data and not that of an efficient prover. The extractor's success is a run
or a collision of a fixed sponge, and nothing here bounds the probability of the second. -/
def RAlignedSolvedIdealLaneWitnessFor {children : ℕ} {hK : children + 1 < 2 ^ 32}
    {params : List ℕ} {seed : List UInt8} {circuits : Slots (LaneStepCircuit Q 64 6 20 21 4)}
    {B : Block Q 4} {T : V1Tags} {lays : Slots (LaneLayoutC 21 (2 ^ 20) 64)}
    {words : Slots (List ℕ)}
    (L : ∀ kind, (rScheme children hK params seed circuits B T
      (rIdealSides children params seed circuits B T) lays words).Layout kind)
    (s : AccShape) {fbase tbase : ℕ} (bases : AlignedBases s.hosted fbase tbase)
    (lat : ∀ kind, (rSteps children hK params seed circuits B T
      (rIdealSides children params seed circuits B T) lays words).Layout kind)
    (z0 : (rSteps children hK params seed circuits B T
      (rIdealSides children params seed circuits B T) lays words).shape.State)
    (ω : (rSteps children hK params seed circuits B T
      (rIdealSides children params seed circuits B T) lays words).shape.Witness)
    (ωs : List (rSteps children hK params seed circuits B T
      (rIdealSides children params seed circuits B T) lays words).shape.Witness)
    (bound : CircuitKind → ℕ) : Prop :=
  let R := rScheme children hK params seed circuits B T
    (rIdealSides children params seed circuits B T) lays words
  let D := rAlignedSolvedIdeal children hK params seed circuits B T
    (rIdealSides children params seed circuits B T) lays words params s bases
    (rAlignedCube children hK params seed circuits B T
      (rIdealSides children params seed circuits B T) lays words tbase)
    (rAlignedTowerCube children hK params seed circuits B T
      (rIdealSides children params seed circuits B T) lays words tbase)
  let m := (ωs.length + 2) * 96295591973 + 2 ^ 27 * 64570081
  ∃ prover : Restorer (PermQuery (RoK.Block (ZMod Q) 12 4)) (RoK.Block (ZMod Q) 12 4) D.game
      ((R.DirectCloseClaim (rSpot params) × (∀ kind, List (R.Cert kind))) ×
        Option (R.CoinTranscript (rSpot params) (Fq2 Q 2))),
    prover.Asks m ∧ prover.AtMost 72 ∧ m + 2 * (72 + 1) ≤ 2 ^ 64 ∧
      share (fun σ : Perm (RoK.Block (ZMod Q) 12 4) => PermQuery.answer σ) (prover.erase [])
        (fun σ _ y => (R.IdealLaneCertified (rSpot params) bound Prod.snd
            (rWitnessClaimOf children hK params seed circuits B T lays words ∘ Prod.fst) σ y ∧
          RunClaimed children hK params seed circuits B T lays words z0 (ω :: ωs)
            (rWitnessClaimOf children hK params seed circuits B T lays words y.1)) ∧
          (rWitnessClaimOf children hK params seed circuits B T lays words y.1).2 =
            rDirectExportsAt children hK params seed circuits B T lays words σ lat z0
              (ω :: ωs)) = 1 ∧
      1 - (((72 : ℕ) : ℝ) * (1 / 2 ^ 119) +
          ((rCoinError (bound .light) (bound .refresh)
            (m + 2 * (72 + 1) + rCoinCalls 134 (bound .light) (bound .refresh)) : ℚ) : ℝ)) ≤
        share (fun σ : Perm (RoK.Block (ZMod Q) 12 4) => PermQuery.answer σ)
          ((D.lift (prover.padTo 72)).erase [])
          (fun σ tr y => R.CoinExtracted (rSpot params) L rStepCode (rStepCorrector RField)
              bound Prod.snd
              (rWitnessClaimOf children hK params seed circuits B T lays words ∘ Prod.fst)
              σ tr y ∧
            RunClaimed children hK params seed circuits B T lays words z0 (ω :: ωs)
              (rWitnessClaimOf children hK params seed circuits B T lays words y.1)) ∧
      (1 : ℝ) - 1 / 2 ^ 53 <
        1 - (((72 : ℕ) : ℝ) * (1 / 2 ^ 119) +
          ((rCoinError (bound .light) (bound .refresh)
            (m + 2 * (72 + 1) + rCoinCalls 134 (bound .light) (bound .refresh)) : ℚ) : ℝ))

section Witness

variable (children : ℕ) (hK : children + 1 < 2 ^ 32) (params : List ℕ) (seed : List UInt8)
  (circuits : Slots (LaneStepCircuit Q 64 6 20 21 4)) (B : Block Q 4) (T : V1Tags)
  (words : Slots (List ℕ)) {rows fin : ℕ} (spans : List Span)

local notation "𝐈" => rIdealSides children params seed circuits B T
local notation "𝐋" => rSpanLays 126071 (1 + 4 + 4 + fin) spans
local notation "𝐒" => rSteps children hK params seed circuits B T 𝐈 𝐋 words
local notation "𝐑" => rScheme children hK params seed circuits B T 𝐈 𝐋 words

set_option maxRecDepth 100000 in
/-- **The witness from the knowledge bound**, at any number of children whose honest bound
fits its digits, on the span layouts after the ideal refresh circuit's `rows` rows and `fin`
columns: for a run on the schedule of at most `2^27` steps, a shape that hosts the run's
accumulators, an aligned map whose cubes end inside the table and a bound between each kind's
number of refresh folds and `2^49`. -/
theorem rAlignedSolvedIdealLaneWitness_of
    (fitsK : limit children Params.TwoSlot.cap ≤ digitRange children)
    (hrows : (rRows (rFolds children hK params seed circuits B .refresh)
      (rTags children params seed circuits B T) (𝐈 .refresh)).length = rows)
    (hend : rEnd (rFolds children hK params seed circuits B .refresh)
      (rTags children params seed circuits B T) (𝐈 .refresh) = fin)
    (rest : RRestFits rows fin) (fits : RStepFits (4 + 4 + 120270) 126071 B spans)
    (L : ∀ kind, (𝐑).Layout kind) (s : AccShape) {fbase tbase : ℕ}
    (bases : AlignedBases s.hosted fbase tbase)
    (knowledge : RAlignedSolvedIdealLaneKnowledgeFor L s bases
      (rAlignedCube children hK params seed circuits B T 𝐈 𝐋 words tbase)
          (rAlignedTowerCube children hK params seed circuits B T 𝐈 𝐋 words tbase))
    (lat : ∀ kind, (𝐒).Layout kind) (z0 : (𝐒).shape.State) (ω : (𝐒).shape.Witness)
    (ωs : List (𝐒).shape.Witness) (valid : (𝐑).ScheduledRun base z0 (ω :: ωs))
    (short : (ω :: ωs).length ≤ 2 ^ 27) (hosted : 1 ≤ s.hosted)
    (early : s.hosted = 1 → (ω :: ωs).length ≤ 4290)
    (room : AlignedRoom children hK params seed circuits B T 𝐈 𝐋 words tbase)
    (bound : CircuitKind → ℕ)
    (hbound : ∀ kind, refreshCount 64 kind ((ω :: ωs).length - 1) ≤ bound kind)
    (hb : ∀ kind, bound kind ≤ 2 ^ 49) :
    RAlignedSolvedIdealLaneWitnessFor L s bases lat z0 ω ωs bound := by
  have below : (ω :: ωs).length < Q := by
    have : (2 : ℕ) ^ 27 < Q := by norm_num [Params.v1Modulus]
    omega
  obtain ⟨X, asks, atMost, wins⟩ := rAlignedSolvedIdeal_honest_one children hK params seed
    circuits B T words spans fitsK hrows hend rest fits lat z0 ω ωs valid below s bases hosted
    early room bound hbound
  have hn : (ωs.length + 2) * 96295591973 + 2 ^ 27 * 64570081 + 2 * (72 + 1) ≤ 2 ^ 64 := by
    rw [List.length_cons] at short
    omega
  have accepted : share (fun σ : Perm (RoK.Block (ZMod Q) 12 4) => PermQuery.answer σ)
      (X.erase [])
      (fun σ _ y => (𝐑).IdealLaneCertified (rSpot params) bound Prod.snd
          (rWitnessClaimOf children hK params seed circuits B T 𝐋 words ∘ Prod.fst) σ y ∧
        RunClaimed children hK params seed circuits B T 𝐋 words z0 (ω :: ωs)
          (rWitnessClaimOf children hK params seed circuits B T 𝐋 words y.1)) = 1 :=
    le_antisymm (Interaction.share_le_one _ _ _)
      (wins ▸ share_mono_event _ _ fun _ _ _ both => both.1)
  have extracted := rAlignedSolvedIdealLaneExtracts_of knowledge _
    (rWitnessClaimOf children hK params seed circuits B T 𝐋 words) X _ 72 asks atMost hn bound
    hb (fun a => RunClaimed children hK params seed circuits B T 𝐋 words z0 (ω :: ωs)
      (rWitnessClaimOf children hK params seed circuits B T 𝐋 words a)) accepted
  exact ⟨X, asks, atMost, hn, wins, extracted.1, extracted.2⟩

end Witness

/-- The statement of `V1RDirectCloseAlignedSolvedIdealLaneWitness` on one map, at a
parameter list, a seed and any five tags: the map's bases `fbase` and `tbase` for the shapes
that `hosts` allows, and the bound `rowBound` on the block's rows whose seventh form is
written. -/
def V1RAlignedSolvedIdealLaneWitnessAt (fbase tbase rowBound : ℕ)
    (hosts : AccShape → Prop) (bases : ∀ s, hosts s → AlignedBases s.hosted fbase tbase)
    (params : List ℕ) (seed : List UInt8) (T : V1Tags) : Prop :=
  ∀ (circuits : Slots (LaneStepCircuit Q 64 6 20 21 4))
    (B : Block Q 4) (spans : List Span) (words : Slots (List ℕ)),
    RStepFits 120278 126071 B spans → seventhRows B.rows ≤ rowBound →
    let X := rSteps 9 nine_children params seed circuits B T
      (rIdealSides 9 params seed circuits B T) (rIdealLays spans) words
    let R := rScheme 9 nine_children params seed circuits B T
      (rIdealSides 9 params seed circuits B T) (rIdealLays spans) words
    ∀ (lat : ∀ kind, X.Layout kind) (z0 : X.shape.State) (ω : X.shape.Witness)
      (ωs : List X.shape.Witness), R.ScheduledRun base z0 (ω :: ωs) →
      (ω :: ωs).length ≤ 2 ^ 27 →
      ∀ (s : AccShape) (host : hosts s), 1 ≤ s.hosted →
        (s.hosted = 1 → (ω :: ωs).length ≤ 4290) →
      ∀ bound : CircuitKind → ℕ,
        (∀ kind, refreshCount 64 kind ((ω :: ωs).length - 1) ≤ bound kind) →
        (∀ kind, bound kind ≤ 2 ^ 49) →
        RAlignedSolvedIdealLaneWitnessFor
          (rIdealLayout 9 nine_children params seed circuits B T (rIdealLays spans) words) s
          (bases s host) lat z0 ω ωs bound

theorem v1RAlignedSolvedIdealLaneWitnessAt (fbase tbase rowBound : ℕ)
    (hosts : AccShape → Prop) (bases : ∀ s, hosts s → AlignedBases s.hosted fbase tbase)
    (fitsMap : tbase + 2 ^ 19 + (103974891 + 69 * rowBound) ≤ 2 ^ 29) (params : List ℕ)
    (seed : List UInt8) (T : V1Tags) :
    V1RAlignedSolvedIdealLaneWitnessAt fbase tbase rowBound hosts bases params seed T :=
  fun circuits B spans words fits block lat z0 ω ωs valid short s host hosted early bound
      hbound hb =>
    rAlignedSolvedIdealLaneWitness_of 9 nine_children params seed circuits B T words spans
      Params.TwoSlot.fits_nine (rIdeal_refresh params seed circuits B T).2
      (rIdeal_refresh params seed circuits B T).1 rIdealRestFits fits _ s (bases s host)
      (rAlignedSolvedIdealLaneAt_nine fbase tbase hosts bases params seed T circuits B _ words
        s host _ _ fits.1)
      lat z0 ω ωs valid short hosted early
      (rAlignedRoom_ideal 9 nine_children params seed circuits B T _ words tbase rowBound
        314301 block (rIdeal_refresh params seed circuits B T).2 (by omega))
      bound hbound hb

/-- **The knowledge bound of the reduced register with the ideal lane has a prover of which
it says something, with 9 children, on each aligned map: one honest prover accepted with
probability 1 over the uniform permutation, on which the extractor succeeds with probability
above `1 − 2^−53`.** At the deployed words and tags, the ideal step circuits of
`V1RDirectCloseSound`, the register `rAlignedSolvedIdeal` at those circuits' side gadgets with
the weights `rAlignedCube` and `rAlignedTowerCube`, a block that fits the light circuit with
its spans from row 120,278 and column 126,071, a run on the schedule of `1 ≤ n ≤ 2^27` steps,
a shape of the register that the map allows and that hosts the run's accumulators, and a
bound between each kind's number of refresh folds and `2^49`:
`RAlignedSolvedIdealLaneWitnessFor` at the ideal layouts, on the map with one aligned block of
`2^26` cells from `160 · 2^21` at every shape, for a block with at most 430,703 rows whose
seventh form is written; on the map with two aligned blocks of `2^25` cells from `144 · 2^21`
at every shape, for at most 916,999 such rows; and on the map with one aligned block of `2^25`
cells from `144 · 2^21` at a shape with one accumulator, for at most 1,403,295 such rows.

One state-restoration prover, the same tree for every permutation, asks at most
`(n + 1) · 96,295,591,973 + 2^27 · 64,570,081` queries, which is below `2^64 − 146`, and has
at most 72 restorations. Over a uniform permutation the ideal final verifier accepts it with
valid certificates with probability 1, for a claim of the run. On its lift the extractor
returns a run on the schedule from `z_0` to `z_n` or a collision of a fixed sponge, for a
claim of the run, with probability at least `1 − (72 / 2^119 + rCoinError)`, above
`1 − 2^−53`.

So the bound of `V1RDirectCloseAlignedSolvedIdealLane` is not vacuous. This does not bound the
probability that the extractor's outcome is a collision of a fixed sponge and not a run. The
step circuits are the ideal ones and the closing lane is the ideal one. -/
def V1RDirectCloseAlignedSolvedIdealLaneWitness : Prop :=
  AtDeployed (V1RAlignedSolvedIdealLaneWitnessAt (160 * 2 ^ 21) (192 * 2 ^ 21) 430703
      (fun _ => True) fun s _ => bothBlockBases s) ∧
    AtDeployed (V1RAlignedSolvedIdealLaneWitnessAt (144 * 2 ^ 21) (176 * 2 ^ 21) 916999
      (fun _ => True) fun s _ => bothTablesBases s) ∧
    AtDeployed (V1RAlignedSolvedIdealLaneWitnessAt (144 * 2 ^ 21) (160 * 2 ^ 21) 1403295
      (fun s => s.hosted ≤ 1) oneBlockBases)

theorem v1RDirectCloseAlignedSolvedIdealLaneWitness :
    V1RDirectCloseAlignedSolvedIdealLaneWitness :=
  ⟨fun _ _ => v1RAlignedSolvedIdealLaneWitnessAt _ _ _ _ _ aligned_bounds.1 _ _ _,
    fun _ _ => v1RAlignedSolvedIdealLaneWitnessAt _ _ _ _ _ aligned_bounds.2.2.2.2.1 _ _ _,
    fun _ _ => v1RAlignedSolvedIdealLaneWitnessAt _ _ _ _ _ aligned_bounds.2.2.2.2.2.2.2.2.1 _
      _ _⟩

/-- The statement of `V1RDirectCloseAlignedSolvedIdealLaneWitnessTen` on one map, at a
parameter list, a seed and any five tags: the map's bases `fbase` and `tbase` for the shapes
that `hosts` allows, and the bound `rowBound` on the block's rows whose seventh form is
written. -/
def V1RAlignedSolvedIdealLaneWitnessTenAt (fbase tbase rowBound : ℕ)
    (hosts : AccShape → Prop) (bases : ∀ s, hosts s → AlignedBases s.hosted fbase tbase)
    (params : List ℕ) (seed : List UInt8) (T : V1Tags) : Prop :=
  ∀ (circuits : Slots (LaneStepCircuit Q 64 6 20 21 4))
    (B : Block Q 4) (spans : List Span) (words : Slots (List ℕ)),
    RStepFits 120278 126071 B spans → seventhRows B.rows ≤ rowBound →
    let X := rSteps 10 ten_children params seed circuits B T
      (rIdealSides 10 params seed circuits B T) (rIdealLaysTen spans) words
    let R := rScheme 10 ten_children params seed circuits B T
      (rIdealSides 10 params seed circuits B T) (rIdealLaysTen spans) words
    ∀ (lat : ∀ kind, X.Layout kind) (z0 : X.shape.State) (ω : X.shape.Witness)
      (ωs : List X.shape.Witness), R.ScheduledRun base z0 (ω :: ωs) →
      (ω :: ωs).length ≤ 2 ^ 27 →
      ∀ (s : AccShape) (host : hosts s), 1 ≤ s.hosted →
        (s.hosted = 1 → (ω :: ωs).length ≤ 4290) →
      ∀ bound : CircuitKind → ℕ,
        (∀ kind, refreshCount 64 kind ((ω :: ωs).length - 1) ≤ bound kind) →
        (∀ kind, bound kind ≤ 2 ^ 49) →
        RAlignedSolvedIdealLaneWitnessFor
          (rIdealLayout 10 ten_children params seed circuits B T (rIdealLaysTen spans) words) s
          (bases s host) lat z0 ω ωs bound

theorem v1RAlignedSolvedIdealLaneWitnessTenAt (fbase tbase rowBound : ℕ)
    (hosts : AccShape → Prop) (bases : ∀ s, hosts s → AlignedBases s.hosted fbase tbase)
    (fitsMap : tbase + 2 ^ 19 + (105257739 + 69 * rowBound) ≤ 2 ^ 29) (params : List ℕ)
    (seed : List UInt8) (T : V1Tags) :
    V1RAlignedSolvedIdealLaneWitnessTenAt fbase tbase rowBound hosts bases params seed T :=
  fun circuits B spans words fits block lat z0 ω ωs valid short s host hosted early bound
      hbound hb =>
    rAlignedSolvedIdealLaneWitness_of 10 ten_children params seed circuits B T words spans
      Params.TwoSlot.fits_ten (rIdeal_refresh_ten params seed circuits B T).2
      (rIdeal_refresh_ten params seed circuits B T).1 rIdealRestFits_ten fits _ s (bases s host)
      (rAlignedSolvedIdealLaneAt_ten fbase tbase hosts bases params seed T circuits B _ words
        s host _ _ fits.1)
      lat z0 ω ωs valid short hosted early
      (rAlignedRoom_ideal 10 ten_children params seed circuits B T _ words tbase rowBound
        332893 block (rIdeal_refresh_ten params seed circuits B T).2 (by omega))
      bound hbound hb

/-- **The same with 10 children**, for a block with at most 412,111, 898,407 and 1,384,703
rows whose seventh form is written. -/
def V1RDirectCloseAlignedSolvedIdealLaneWitnessTen : Prop :=
  AtDeployed (V1RAlignedSolvedIdealLaneWitnessTenAt (160 * 2 ^ 21) (192 * 2 ^ 21) 412111
      (fun _ => True) fun s _ => bothBlockBases s) ∧
    AtDeployed (V1RAlignedSolvedIdealLaneWitnessTenAt (144 * 2 ^ 21) (176 * 2 ^ 21) 898407
      (fun _ => True) fun s _ => bothTablesBases s) ∧
    AtDeployed (V1RAlignedSolvedIdealLaneWitnessTenAt (144 * 2 ^ 21) (160 * 2 ^ 21) 1384703
      (fun s => s.hosted ≤ 1) oneBlockBases)

theorem v1RDirectCloseAlignedSolvedIdealLaneWitnessTen :
    V1RDirectCloseAlignedSolvedIdealLaneWitnessTen :=
  ⟨fun _ _ => v1RAlignedSolvedIdealLaneWitnessTenAt _ _ _ _ _ aligned_bounds.2.2.1 _ _ _,
    fun _ _ => v1RAlignedSolvedIdealLaneWitnessTenAt _ _ _ _ _ aligned_bounds.2.2.2.2.2.2.1 _
      _ _,
    fun _ _ => v1RAlignedSolvedIdealLaneWitnessTenAt _ _ _ _ _
      aligned_bounds.2.2.2.2.2.2.2.2.2.2.1 _ _ _⟩

end ProtogaLattice.Tests.TwoSlotRDirectCloseAlignedSolvedWitness

#audit_axioms ProtogaLattice.Tests.TwoSlotRDirectCloseAlignedSolvedWitness.rAlignedSolvedIdealLaneExtracts_of
#audit_axioms ProtogaLattice.Tests.TwoSlotRDirectCloseAlignedSolvedWitness.rAlignedSolvedIdeal_honest_family
#audit_axioms ProtogaLattice.Tests.TwoSlotRDirectCloseAlignedSolvedWitness.rAlignedSolvedIdeal_honest_one
#audit_axioms ProtogaLattice.Tests.TwoSlotRDirectCloseAlignedSolvedWitness.rAlignedSolvedIdealLaneWitness_of
#audit_axioms ProtogaLattice.Tests.TwoSlotRDirectCloseAlignedSolvedWitness.v1RAlignedSolvedIdealLaneWitnessAt
#audit_axioms ProtogaLattice.Tests.TwoSlotRDirectCloseAlignedSolvedWitness.v1RDirectCloseAlignedSolvedIdealLaneWitness
#audit_axioms ProtogaLattice.Tests.TwoSlotRDirectCloseAlignedSolvedWitness.v1RAlignedSolvedIdealLaneWitnessTenAt
#audit_axioms ProtogaLattice.Tests.TwoSlotRDirectCloseAlignedSolvedWitness.v1RDirectCloseAlignedSolvedIdealLaneWitnessTen
