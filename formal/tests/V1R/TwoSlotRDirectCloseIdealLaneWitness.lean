import ProtogaLattice.Proofs.Compression.Game.RestorerAfter
import ProtogaLattice.Proofs.Compression.Game.RestorerMachine
import tests.V1R.TwoSlotRDirectCloseIdealLaneJoint
import tests.V1R.TwoSlotRHonest
import tests.Meta.AxiomAudit

/-!
# Variant R at its sizes: one honest prover of the ideal lane over the uniform permutation

Decision record: `paper/decisions/DR-048-ideal-closing-lane.md`.

`V1RDirectCloseIdealLaneKnowledge` bounds every prover of the ideal lane's game in one
experiment over a uniform permutation, and `IdealLaneHonestCertified` has an accepted prover
for each permutation, built with that permutation's hashes. This file has one prover for the
experiment: it computes what the honest prover reads of the permutation by forward queries,
and then plays the honest prover of a permutation with those values.

* `rRunAt`, `rProveDirectIdealAt_cons`, `rDirectExportsAt_cons`: the last state of the honest
  run on `O`, of which the honest final proof and certificates are functions.
* `rOpenTable`, `rHonestData`: every honest path of each accumulator on `O`, and what the
  honest prover reads of `O`: the certificates, the accumulators and those paths.
* `rComputes_runAt`, `rComputes_openTable`, `rComputes_honestData`: **the data of a run of
  `n + 1` steps is computed within `(n + 2) · 96,295,591,973 + 2^27 · 64,570,081` calls.**
* `rWitnessClaimOf`, `RunClaimed`: the ideal claim of the prover's output, and that a claim is
  of the run.
* `rAccSetupIdeal_honest_family`: **a family of provers indexed by the data, each accepted
  on every permutation with its data.** The honest prover of `τ` is accepted on every `σ` with
  the data of `τ` (`rAccSetupIdeal_honest_prover_on`, `Restorer.exists_family_of_each`).
* `rAccSetupIdeal_honest_computed`: the family with the data's count of calls, for a run of at
  most `2^27` steps.
* `rAccSetupIdeal_honest_one`: **one prover, accepted with probability 1 over the uniform
  permutation** (`Restorer.exists_prover_of_computes`).
* `RDirectCloseIdealLaneWitnessFor`, `rDirectCloseIdealLaneWitness_of`: that prover is within
  the hypotheses of the knowledge bound, and the extractor succeeds on its lift with
  probability above `1 − 2^−53`.
* `V1RDirectCloseIdealLaneWitness`, `V1RDirectCloseIdealLaneWitnessTen`: at the ideal step
  circuits with 9 and 10 children, for runs of at most `2^27` steps.

The count of queries is that of one way to compute the data, which recomputes a tree for each
path, and not that of an efficient prover. It is why the run has at most `2^27` steps: the
knowledge bound takes `m + 2 · (n + 1) ≤ 2^64`. The extractor's success is a run on the
schedule or a collision of a fixed sponge, and no theorem here bounds the second.
-/

namespace ProtogaLattice.Tests.TwoSlotRDirectCloseIdealLaneWitness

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
  ProtogaLattice.Tests.TwoSlotRDirectCloseRun ProtogaLattice.Tests.TwoSlotRProverExplicit
  ProtogaLattice.Tests.TwoSlotRIdealTen
  ProtogaLattice.Compression.Game.Interaction ProtogaLattice.Exec.Poseidon2.Pinned
open ProtogaLattice.Params.TwoSlot (limit digitRange)

attribute [local instance] fact_nonSquare_v1 fact_towerNonSquare_v1 fact_five_lt_v1
attribute [local instance high] neZero_64
local notation "Q" => Params.v1Modulus

open ProtogaLattice.Tests.TwoSlotRDirectCloseIdealLane
  ProtogaLattice.Tests.TwoSlotRDirectCloseIdealLaneJoint ProtogaLattice.Tests.TwoSlotRHonest
  ProtogaLattice.RoK.OracleComp


section Run

variable (children : ℕ) (hK : children + 1 < 2 ^ 32) (params : List ℕ) (seed : List UInt8)
  (circuits : Slots (LaneStepCircuit Q 64 6 20 21 4)) (B : Block Q 4) (T : V1Tags)
  (lays : Slots (LaneLayoutC 21 (2 ^ 20) 64)) (words : Slots (List ℕ))

local notation "𝐈" => rIdealSides children params seed circuits B T
local notation "𝐒" => rSteps children hK params seed circuits B T 𝐈 lays words
local notation "𝐑" => rScheme children hK params seed circuits B T 𝐈 lays words

/-- **The last state of the honest run on `O`**: the state of `rProveDirectIdealAt` after the
steps `ω :: ωs`. -/
noncomputable def rRunAt (O : RoK.Block (ZMod Q) 12 4 → RoK.Block (ZMod Q) 12 4)
    (lat : ∀ kind, (𝐒).Layout kind) (z0 : (𝐒).shape.State) (ω : (𝐒).shape.Witness)
    (ωs : List (𝐒).shape.Witness) : (𝐑).ProverState :=
  (𝐑).runWith ((𝐒).prover lat) ((𝐑).honestCertifier O rStepCode)
    (rIdealLayoutWith children hK params seed circuits B T lays words)
    (rBaseCert children hK params seed circuits B T _ lays words O) O z0 1
    ((𝐑).firstWith ((𝐒).prover lat)
      (rIdealLayoutWith children hK params seed circuits B T lays words)
      (rBaseCert children hK params seed circuits B T _ lays words O) z0 ω) ωs

theorem rProveDirectIdealAt_cons (tags : List ℕ)
    (O : RoK.Block (ZMod Q) 12 4 → RoK.Block (ZMod Q) 12 4)
    (lat : ∀ kind, (𝐒).Layout kind) (z0 : (𝐒).shape.State) (ω : (𝐒).shape.Witness)
    (ωs : List (𝐒).shape.Witness) :
    rProveDirectIdealAt children hK params seed circuits B T lays words tags O lat z0 (ω :: ωs) =
      some ⟨(rRunAt children hK params seed circuits B T lays words O lat z0 ω ωs).running,
        (𝐑).directClose (rSpot tags) O
          (rRunAt children hK params seed circuits B T lays words O lat z0 ω ωs)⟩ :=
  rfl

theorem rDirectExportsAt_cons (O : RoK.Block (ZMod Q) 12 4 → RoK.Block (ZMod Q) 12 4)
    (lat : ∀ kind, (𝐒).Layout kind) (z0 : (𝐒).shape.State) (ω : (𝐒).shape.Witness)
    (ωs : List (𝐒).shape.Witness) :
    rDirectExportsAt children hK params seed circuits B T lays words O lat z0 (ω :: ωs) =
      fun kind =>
        ((rRunAt children hK params seed circuits B T lays words O lat z0 ω ωs).book
          kind).exports :=
  rfl

/-- **The last state of the honest run of `n + 1` steps is computed within
`(n + 2) · 96,295,591,973` calls.** -/
theorem rComputes_runAt (lat : ∀ kind, (𝐒).Layout kind) (z0 : (𝐒).shape.State)
    (ω : (𝐒).shape.Witness) (ωs : List (𝐒).shape.Witness) :
    Computes (2 * (64570081 + 96231021892) + ωs.length * (64570081 + 96231021892))
      fun O : RoK.Block (ZMod Q) 12 4 → RoK.Block (ZMod Q) 12 4 =>
        rRunAt children hK params seed circuits B T lays words O lat z0 ω ωs :=
  (rComputes_baseCert children hK params seed circuits B T 𝐈 lays words).bind fun D =>
    (𝐑).computes_runWith (fun O => (𝐑).honestCertifier O rStepCode)
      (rComputes_startAcc children hK params seed circuits B T 𝐈 lays words)
      (rComputes_certifier children hK params seed circuits B T 𝐈 lays words)
      ((𝐒).prover lat) (rIdealLayoutWith children hK params seed circuits B T lays words) D z0
      ωs 1 ((𝐑).firstWith ((𝐒).prover lat)
        (rIdealLayoutWith children hK params seed circuits B T lays words) D z0 ω)

/-- **Every honest path of a kind's accumulator at a state, on `O`**: for the accumulator of
the kind's book, the honest path on `O` to each of the `2^25` positions in the tree of the
codeword of its message. -/
noncomputable def rOpenTable (O : RoK.Block (ZMod Q) 12 4 → RoK.Block (ZMod Q) 12 4)
    (ps : (𝐑).ProverState) (kind : CircuitKind) :=
  ((ps.book kind).acc).map fun aW => fun i : Fin (2 ^ 25) =>
    ((𝐑).steps kind).acc.openAt O ((𝐑).steps kind).accHeight
      (fun i => ((𝐑).steps kind).coords
        ((Code.cubeWord 25).symm (((𝐑).steps kind).step.code.encode aW.2.msg) i)) i

/-- A kind's honest paths are computed within `2^25 · 2 · 64,570,081` calls: twice the calls
of the tree's root for each position. -/
theorem rComputes_openTable (ps : (𝐑).ProverState) (kind : CircuitKind) :
    Computes (2 ^ 25 * (2 * 64570081))
      fun O : RoK.Block (ZMod Q) 12 4 → RoK.Block (ZMod Q) 12 4 =>
        rOpenTable children hK params seed circuits B T lays words O ps kind := by
  rcases held : (ps.book kind).acc with _ | aW
  · exact ((Computes.const none).mono (Nat.zero_le _)).congr fun O => by
      unfold rOpenTable
      rw [held]
      rfl
  · exact ((Computes.pi fun i : Fin (2 ^ 25) =>
      ((((𝐑).steps kind).acc.computes_openAt (r := 12) (by show 2 ≤ 3; norm_num)
        ((𝐑).steps kind).accHeight
        (fun i => ((𝐑).steps kind).coords
          ((Code.cubeWord 25).symm (((𝐑).steps kind).step.code.encode aW.2.msg) i)) i).mono
        (Nat.mul_le_mul_left 2
          (le_of_eq (rCompiled_decideCalls _ (rKindTags T kind)).1)))).map some).congr fun O => by
      unfold rOpenTable
      rw [held]
      rfl

/-- **What the honest prover of the ideal lane reads of `O`**: each kind's exported
certificates and accumulator at the last state of the run on `O`, and every honest path of
each accumulator on `O`. -/
noncomputable def rHonestData (O : RoK.Block (ZMod Q) 12 4 → RoK.Block (ZMod Q) 12 4)
    (lat : ∀ kind, (𝐒).Layout kind) (z0 : (𝐒).shape.State) (ω : (𝐒).shape.Witness)
    (ωs : List (𝐒).shape.Witness) :=
  ((fun kind => ((rRunAt children hK params seed circuits B T lays words O lat z0 ω ωs).book
      kind).exports),
    (fun kind => ((rRunAt children hK params seed circuits B T lays words O lat z0 ω ωs).book
      kind).acc),
    rOpenTable children hK params seed circuits B T lays words O
      (rRunAt children hK params seed circuits B T lays words O lat z0 ω ωs) .light,
    rOpenTable children hK params seed circuits B T lays words O
      (rRunAt children hK params seed circuits B T lays words O lat z0 ω ωs) .refresh)

/-- **The honest prover's data of a run of `n + 1` steps is computed within
`(n + 2) · 96,295,591,973 + 2^27 · 64,570,081` calls.** -/
theorem rComputes_honestData (lat : ∀ kind, (𝐒).Layout kind) (z0 : (𝐒).shape.State)
    (ω : (𝐒).shape.Witness) (ωs : List (𝐒).shape.Witness) :
    Computes ((ωs.length + 2) * 96295591973 + 2 ^ 27 * 64570081)
      fun O : RoK.Block (ZMod Q) 12 4 → RoK.Block (ZMod Q) 12 4 =>
        rHonestData children hK params seed circuits B T lays words O lat z0 ω ωs :=
  ((rComputes_runAt children hK params seed circuits B T lays words lat z0 ω ωs).bind
    fun ps =>
      ((rComputes_openTable children hK params seed circuits B T lays words ps .light).pair
        (rComputes_openTable children hK params seed circuits B T lays words ps .refresh)).map
        fun t => ((fun kind => (ps.book kind).exports), (fun kind => (ps.book kind).acc),
          t.1, t.2)).mono (by omega)

/-- **The ideal claim that the one honest prover's output names**: the output holds a clear
claim, certificates and the transcript, and names `rHonestClaimOf` of them. -/
noncomputable def rWitnessClaimOf :
    ((𝐑).DirectCloseClaim (rSpot params) × (∀ kind, List ((𝐑).Cert kind))) ×
        Option ((𝐑).CoinTranscript (rSpot params) (Fq2 Q 2)) →
      (𝐑).DirectCloseIdealClaim (rSpot params) :=
  fun a => rHonestClaimOf children hK params seed circuits B T 𝐈 lays words a.1.1 a.1.2 a.2

/-- **An ideal claim is of the run `ωs` from `z0`**: its step count is the run's length, it is
from `z0` to the run's last state, and it has a final proof, which holds an accumulator of the
light kind when the run has at least 66 steps and one of the refresh kind when it has more
than 4,290. -/
def RunClaimed (z0 : (𝐒).shape.State) (ωs : List (𝐒).shape.Witness)
    (claim : (𝐑).DirectCloseIdealClaim (rSpot params)) : Prop :=
  claim.1.steps = ωs.length ∧ claim.1.z0 = z0 ∧ claim.1.zn = ωs.foldl (𝐑).scheme.step z0 ∧
    ∃ p, claim.1.proof = some p ∧ (66 ≤ ωs.length → p.close.acc .light ≠ none) ∧
      (4290 < ωs.length → p.close.acc .refresh ≠ none)

end Run

section Honest

variable (children : ℕ) (hK : children + 1 < 2 ^ 32) (params : List ℕ) (seed : List UInt8)
  (circuits : Slots (LaneStepCircuit Q 64 6 20 21 4)) (B : Block Q 4) (T : V1Tags)
  (words : Slots (List ℕ)) {rows fin : ℕ} (spans : List Span)

local notation "𝐈" => rIdealSides children params seed circuits B T
local notation "𝐋" => rSpanLays 126071 (1 + 4 + 4 + fin) spans
local notation "𝐒" => rSteps children hK params seed circuits B T 𝐈 𝐋 words
local notation "𝐑" => rScheme children hK params seed circuits B T 𝐈 𝐋 words

set_option maxRecDepth 100000 in
set_option maxHeartbeats 1600000 in
/-- **The honest provers of the ideal lane's game past the first refresh as a family indexed
by what they read of the permutation, at the ideal side gadgets.** At any number of children
whose honest bound fits its digits, on the span layouts after the ideal refresh circuit's
`rows` rows and `fin` columns, when that circuit holds the rest block, for every block that
fits the light circuit with its spans, every run on the schedule of `n + 1 < q` steps, every
shape that hosts the run's accumulators and every bound that is at least each kind's number of
refresh folds: a family of provers of `(rAccSetupIdeal …).game` indexed by the values of
`rHonestData`, each with no query and at most 72 restorations, such that on every permutation
`σ`, queried forwards and backwards, with probability 1 the game accepts the prover of
`rHonestData σ` on a transcript whose paths hash on `σ`, with valid certificates on `σ`
(`IdealLaneCertified`), for an ideal claim of the run (`RunClaimed`) whose certificates are
the honest prover's `rDirectExportsAt` on `σ`.

The prover of a value is the honest prover of some permutation with that value. It is
accepted on `σ` because the honest paths on that permutation are in the value, so they open on
`σ` (`AccOpensOn`), and the certificates are in the value, so they are those that verify on
`σ`. -/
theorem rAccSetupIdeal_honest_family
    (fitsK : limit children Params.TwoSlot.cap ≤ digitRange children)
    (hrows : (rRows (rFolds children hK params seed circuits B .refresh)
      (rTags children params seed circuits B T) (𝐈 .refresh)).length = rows)
    (hend : rEnd (rFolds children hK params seed circuits B .refresh)
      (rTags children params seed circuits B T) (𝐈 .refresh) = fin)
    (rest : RRestFits rows fin) (fits : RStepFits (4 + 4 + 120270) 126071 B spans)
    (lat : ∀ kind, (𝐒).Layout kind) (z0 : (𝐒).shape.State) (ω : (𝐒).shape.Witness)
    (ωs : List (𝐒).shape.Witness) (valid : (𝐑).ScheduledRun base z0 (ω :: ωs))
    (short : (ω :: ωs).length < Q) (s : AccShape) (hosted : 1 ≤ s.hosted)
    (early : s.hosted = 1 → (ω :: ωs).length ≤ 4290) (bound : CircuitKind → ℕ)
    (hbound : ∀ kind, refreshCount 64 kind ((ω :: ωs).length - 1) ≤ bound kind) :
    ∃ P : _ → Restorer (PermQuery (RoK.Block (ZMod Q) 12 4)) (RoK.Block (ZMod Q) 12 4)
        (rAccSetupIdeal children hK params seed circuits B T 𝐈 𝐋 words params s).game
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
  obtain ⟨prover, rounds, asks, sure⟩ := rAccSetupIdeal_honest_prover_on children hK params seed
    circuits B T 𝐈 𝐋 words s τ _ held accepts fitsClaim bound _ within opens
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
  have exportsEq : rDirectExportsAt children hK params seed circuits B T 𝐋 words σ lat z0
      (ω :: ωs) = rDirectExportsAt children hK params seed circuits B T 𝐋 words τ lat z0
      (ω :: ωs) := congrArg Prod.fst same
  have accEq : ∀ kind,
      ((rRunAt children hK params seed circuits B T 𝐋 words σ lat z0 ω ωs).book kind).acc =
      ((rRunAt children hK params seed circuits B T 𝐋 words τ lat z0 ω ωs).book kind).acc :=
    fun kind => congrFun (congrArg (fun d => d.2.1) same) kind
  have tableEq : ∀ kind,
      rOpenTable children hK params seed circuits B T 𝐋 words σ
        (rRunAt children hK params seed circuits B T 𝐋 words σ lat z0 ω ωs) kind =
      rOpenTable children hK params seed circuits B T 𝐋 words τ
        (rRunAt children hK params seed circuits B T 𝐋 words τ lat z0 ω ωs) kind :=
    fun kind => by
      cases kind
      · exact congrArg (fun d => d.2.2.1) same
      · exact congrArg (fun d => d.2.2.2) same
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
/-- **One honest prover of the ideal lane's game past the first refresh, over a uniform
permutation, at the ideal side gadgets.** Under the hypotheses of
`rAccSetupIdeal_honest_family`, for a run of `n + 1` steps: one prover of
`(rAccSetupIdeal …).game` asks at most `(n + 2) · 96,295,591,973 + 2^27 · 64,570,081` queries,
has at most 72 restorations, and over a uniform permutation `σ` and the coins, with
probability 1, the game accepts it on a transcript whose paths hash on `σ`, with valid
certificates on `σ` (`IdealLaneCertified`), for an ideal claim of the run (`RunClaimed`) whose
certificates are the honest prover's `rDirectExportsAt` on `σ`.

The prover is the same tree for every permutation. It computes `rHonestData` by forward
queries (`rComputes_honestData`) and then plays the family's prover of that value. -/
theorem rAccSetupIdeal_honest_one
    (fitsK : limit children Params.TwoSlot.cap ≤ digitRange children)
    (hrows : (rRows (rFolds children hK params seed circuits B .refresh)
      (rTags children params seed circuits B T) (𝐈 .refresh)).length = rows)
    (hend : rEnd (rFolds children hK params seed circuits B .refresh)
      (rTags children params seed circuits B T) (𝐈 .refresh) = fin)
    (rest : RRestFits rows fin) (fits : RStepFits (4 + 4 + 120270) 126071 B spans)
    (lat : ∀ kind, (𝐒).Layout kind) (z0 : (𝐒).shape.State) (ω : (𝐒).shape.Witness)
    (ωs : List (𝐒).shape.Witness) (valid : (𝐑).ScheduledRun base z0 (ω :: ωs))
    (short : (ω :: ωs).length < Q) (s : AccShape) (hosted : 1 ≤ s.hosted)
    (early : s.hosted = 1 → (ω :: ωs).length ≤ 4290) (bound : CircuitKind → ℕ)
    (hbound : ∀ kind, refreshCount 64 kind ((ω :: ωs).length - 1) ≤ bound kind) :
    ∃ X : Restorer (PermQuery (RoK.Block (ZMod Q) 12 4)) (RoK.Block (ZMod Q) 12 4)
        (rAccSetupIdeal children hK params seed circuits B T 𝐈 𝐋 words params s).game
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
  obtain ⟨P, bounds, wins⟩ := rAccSetupIdeal_honest_family children hK params seed circuits B T
    words spans fitsK hrows hend rest fits lat z0 ω ωs valid short s hosted early bound hbound
  obtain ⟨X, asks, atMost, sure⟩ := Restorer.exists_prover_of_computes
    (rComputes_honestData children hK params seed circuits B T 𝐋 words lat z0 ω ωs) P
    (fun x => (bounds x).1) (fun x => (bounds x).2) _ wins
  exact ⟨X, asks.mono (le_of_eq (Nat.add_zero _)), atMost, sure⟩

set_option maxRecDepth 100000 in
/-- **A value that counted calls compute and a family of accepted provers indexed by it, for
the ideal lane's game past the first refresh**, under the hypotheses of
`rAccSetupIdeal_honest_family` for a run of at most `2^27` steps. There are a value `d` of the
permutation that is computed within `m` calls, `m + 2 · 73 ≤ 2^64`, and a family of provers
indexed by the value, each with no query and at most 72 restorations, such that on every
permutation `σ` the ideal final verifier accepts the prover of `d σ` with valid certificates
with probability 1. The value is `rHonestData` and
`m = (n + 2) · 96,295,591,973 + 2^27 · 64,570,081` for a run of `n + 1` steps. -/
theorem rAccSetupIdeal_honest_computed
    (fitsK : limit children Params.TwoSlot.cap ≤ digitRange children)
    (hrows : (rRows (rFolds children hK params seed circuits B .refresh)
      (rTags children params seed circuits B T) (𝐈 .refresh)).length = rows)
    (hend : rEnd (rFolds children hK params seed circuits B .refresh)
      (rTags children params seed circuits B T) (𝐈 .refresh) = fin)
    (rest : RRestFits rows fin) (fits : RStepFits (4 + 4 + 120270) 126071 B spans)
    (lat : ∀ kind, (𝐒).Layout kind) (z0 : (𝐒).shape.State) (ω : (𝐒).shape.Witness)
    (ωs : List (𝐒).shape.Witness) (valid : (𝐑).ScheduledRun base z0 (ω :: ωs))
    (short : (ω :: ωs).length ≤ 2 ^ 27) (s : AccShape) (hosted : 1 ≤ s.hosted)
    (early : s.hosted = 1 → (ω :: ωs).length ≤ 4290) (bound : CircuitKind → ℕ)
    (hbound : ∀ kind, refreshCount 64 kind ((ω :: ωs).length - 1) ≤ bound kind) :
    ∃ (δ : Type) (d : (RoK.Block (ZMod Q) 12 4 → RoK.Block (ZMod Q) 12 4) → δ) (m : ℕ)
      (α : Type) (claimOf : α → (𝐑).DirectCloseIdealClaim (rSpot params))
      (P : δ → Restorer (PermQuery (RoK.Block (ZMod Q) 12 4)) (RoK.Block (ZMod Q) 12 4)
        (rAccSetupIdeal children hK params seed circuits B T 𝐈 𝐋 words params s).game α),
      Computes m d ∧ m + 2 * 73 ≤ 2 ^ 64 ∧ (∀ x, (P x).Asks 0 ∧ (P x).AtMost 72) ∧
        ∀ σ : Perm (RoK.Block (ZMod Q) 12 4),
          prob (PermQuery.answer σ) ((P (d σ)).erase [])
            (fun _ y => (𝐑).IdealLaneCertified (rSpot params) bound Prod.snd
              (claimOf ∘ Prod.fst) σ y) = 1 := by
  have below : (ω :: ωs).length < Q := by
    have : (2 : ℕ) ^ 27 < Q := by norm_num [Params.v1Modulus]
    omega
  obtain ⟨P, bounds, wins⟩ := rAccSetupIdeal_honest_family children hK params seed circuits B T
    words spans fitsK hrows hend rest fits lat z0 ω ωs valid below s hosted early bound hbound
  refine ⟨_, _, _, _, rWitnessClaimOf children hK params seed circuits B T 𝐋 words, P,
    rComputes_honestData children hK params seed circuits B T 𝐋 words lat z0 ω ωs, ?_, bounds,
    fun σ => le_antisymm (Interaction.prob_le_one _ _ _) ?_⟩
  · rw [List.length_cons] at short
    omega
  · rw [← wins σ]
    exact Interaction.prob_mono _ _ fun _ _ both => both.1.1

end Honest

/-- **One honest prover in the experiment of the ideal lane's knowledge bound, and the
extractor's success on it.** For variant R at its sizes with the ideal side gadgets, the
layouts `L`, a shape, the setup `rAccSetupIdeal`, a run `ω :: ωs` of `n + 1` steps from `z0`
and a bound on the exported certificates: one state-restoration prover of the game

* asks at most `m = (n + 2) · 96,295,591,973 + 2^27 · 64,570,081` queries and has at most 72
  restorations, and `m + 2 · 73 ≤ 2^64`, so it is within the hypotheses of
  `RDirectCloseIdealLaneKnowledgeFor`;
* over a uniform permutation `σ` and the coins, with probability 1, is accepted by the ideal
  final verifier with valid certificates on `σ` (`IdealLaneCertified`) for an ideal claim of
  the run (`RunClaimed`) whose certificates are the honest prover's `rDirectExportsAt` on `σ`;
* has a lift, padded to 72 restorations, on which over a uniform permutation the extractor
  returns a run on the schedule or a collision of a fixed sponge (`CoinExtracted`), for an
  ideal claim of the run, with probability at least `1 − (72 / 2^119 + rCoinError)`, which is
  above `1 − 2^−53`.

The prover is one tree for every permutation: it computes the last state of the honest run,
its certificates and every honest path of each accumulator by forward queries, and then plays
the honest prover of a permutation with those values. The number of queries is that of one way
to compute them and not that of an efficient prover.

The extractor's success is a run or a collision of a fixed sponge, and nothing here bounds the
probability of the second. -/
def RDirectCloseIdealLaneWitnessFor {children : ℕ} {hK : children + 1 < 2 ^ 32}
    {params : List ℕ} {seed : List UInt8} {circuits : Slots (LaneStepCircuit Q 64 6 20 21 4)}
    {B : Block Q 4} {T : V1Tags} {lays : Slots (LaneLayoutC 21 (2 ^ 20) 64)}
    {words : Slots (List ℕ)}
    (L : ∀ kind, (rScheme children hK params seed circuits B T
      (rIdealSides children params seed circuits B T) lays words).Layout kind)
    (s : AccShape)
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
  let S := rAccSetupIdeal children hK params seed circuits B T
    (rIdealSides children params seed circuits B T) lays words params s
  let m := (ωs.length + 2) * 96295591973 + 2 ^ 27 * 64570081
  ∃ prover : Restorer (PermQuery (RoK.Block (ZMod Q) 12 4)) (RoK.Block (ZMod Q) 12 4) S.game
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
          ((S.lift (prover.padTo 72)).erase [])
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
accumulators and a bound between each kind's number of refresh folds and `2^49`. -/
theorem rDirectCloseIdealLaneWitness_of
    (fitsK : limit children Params.TwoSlot.cap ≤ digitRange children)
    (hrows : (rRows (rFolds children hK params seed circuits B .refresh)
      (rTags children params seed circuits B T) (𝐈 .refresh)).length = rows)
    (hend : rEnd (rFolds children hK params seed circuits B .refresh)
      (rTags children params seed circuits B T) (𝐈 .refresh) = fin)
    (rest : RRestFits rows fin) (fits : RStepFits (4 + 4 + 120270) 126071 B spans)
    (L : ∀ kind, (𝐑).Layout kind) (s : AccShape)
    (knowledge : RDirectCloseIdealLaneKnowledgeFor L s)
    (lat : ∀ kind, (𝐒).Layout kind) (z0 : (𝐒).shape.State) (ω : (𝐒).shape.Witness)
    (ωs : List (𝐒).shape.Witness) (valid : (𝐑).ScheduledRun base z0 (ω :: ωs))
    (short : (ω :: ωs).length ≤ 2 ^ 27) (hosted : 1 ≤ s.hosted)
    (early : s.hosted = 1 → (ω :: ωs).length ≤ 4290) (bound : CircuitKind → ℕ)
    (hbound : ∀ kind, refreshCount 64 kind ((ω :: ωs).length - 1) ≤ bound kind)
    (hb : ∀ kind, bound kind ≤ 2 ^ 49) :
    RDirectCloseIdealLaneWitnessFor L s lat z0 ω ωs bound := by
  have below : (ω :: ωs).length < Q := by
    have : (2 : ℕ) ^ 27 < Q := by norm_num [Params.v1Modulus]
    omega
  obtain ⟨X, asks, atMost, wins⟩ := rAccSetupIdeal_honest_one children hK params seed circuits B
    T words spans fitsK hrows hend rest fits lat z0 ω ωs valid below s hosted early bound hbound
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
  have extracted := rDirectCloseIdealLaneExtracts_of knowledge _
    (rWitnessClaimOf children hK params seed circuits B T 𝐋 words) X _ 72 asks atMost hn bound
    hb (fun a => RunClaimed children hK params seed circuits B T 𝐋 words z0 (ω :: ωs)
      (rWitnessClaimOf children hK params seed circuits B T 𝐋 words a)) accepted
  exact ⟨X, asks, atMost, hn, wins, extracted.1, extracted.2⟩

end Witness

/-- The statement of `V1RDirectCloseIdealLaneWitness` at a parameter list, a seed and any five
tags. -/
def V1RDirectCloseIdealLaneWitnessAt (params : List ℕ) (seed : List UInt8) (T : V1Tags) :
    Prop :=
  ∀ (circuits : Slots (LaneStepCircuit Q 64 6 20 21 4))
    (B : Block Q 4) (spans : List Span) (words : Slots (List ℕ)),
    RStepFits 120278 126071 B spans →
    let X := rSteps 9 nine_children params seed circuits B T
      (rIdealSides 9 params seed circuits B T) (rIdealLays spans) words
    let R := rScheme 9 nine_children params seed circuits B T
      (rIdealSides 9 params seed circuits B T) (rIdealLays spans) words
    ∀ (lat : ∀ kind, X.Layout kind) (z0 : X.shape.State) (ω : X.shape.Witness)
      (ωs : List X.shape.Witness), R.ScheduledRun base z0 (ω :: ωs) →
      (ω :: ωs).length ≤ 2 ^ 27 →
      ∀ s : AccShape, 1 ≤ s.hosted → (s.hosted = 1 → (ω :: ωs).length ≤ 4290) →
      ∀ bound : CircuitKind → ℕ,
        (∀ kind, refreshCount 64 kind ((ω :: ωs).length - 1) ≤ bound kind) →
        (∀ kind, bound kind ≤ 2 ^ 49) →
        RDirectCloseIdealLaneWitnessFor
          (rIdealLayout 9 nine_children params seed circuits B T (rIdealLays spans) words) s
          lat z0 ω ωs bound

theorem v1RDirectCloseIdealLaneWitnessAt (params : List ℕ) (seed : List UInt8) (T : V1Tags) :
    V1RDirectCloseIdealLaneWitnessAt params seed T :=
  fun circuits B spans words fits lat z0 ω ωs valid short s hosted early bound hbound hb =>
    rDirectCloseIdealLaneWitness_of 9 nine_children params seed circuits B T words spans
      Params.TwoSlot.fits_nine (rIdeal_refresh params seed circuits B T).2
      (rIdeal_refresh params seed circuits B T).1 rIdealRestFits fits _ s
      (v1RDirectCloseIdealLaneKnowledgeAt params seed T circuits B _ words s fits.1) lat z0 ω ωs
      valid short hosted early bound hbound hb

/-- **The knowledge bound of the ideal lane has a prover of which it says something, with 9
children: one honest prover accepted with probability 1 over the uniform permutation, on which
the extractor succeeds with probability above `1 − 2^−53`.** At the deployed words and tags,
the ideal step circuits of `V1RDirectCloseSound`, the setup `rAccSetupIdeal` at those
circuits' side gadgets, a block that fits the light circuit with its spans from row 120,278
and column 126,071, a run on the schedule of `1 ≤ n ≤ 2^27` steps, a shape of the register
that hosts the run's accumulators (the light kind's alone for a run of at most 4,290 steps, or
both) and a bound between each kind's number of refresh folds and `2^49`:
`RDirectCloseIdealLaneWitnessFor` at the ideal layouts.

One state-restoration prover, the same tree for every permutation, asks at most
`(n + 1) · 96,295,591,973 + 2^27 · 64,570,081` queries, which is below `2^64 − 146`, and has at
most 72 restorations. Over a uniform permutation the ideal final verifier accepts it with
valid certificates with probability 1, for a claim of the run. On its lift the extractor
returns a run on the schedule from `z_0` to `z_n` or a collision of a fixed sponge, for a claim
of the run, with probability at least `1 − (72 / 2^119 + rCoinError)`, above `1 − 2^−53`.

So the hypothesis of `V1RDirectCloseIdealLaneExtracts` is met and the bound of
`V1RDirectCloseIdealLaneKnowledge` is not vacuous. This does not bound the probability that
the extractor's outcome is a collision of a fixed sponge and not a run. The step circuits are
the ideal ones and the closing lane is the ideal one. -/
def V1RDirectCloseIdealLaneWitness : Prop :=
  AtDeployed V1RDirectCloseIdealLaneWitnessAt

theorem v1RDirectCloseIdealLaneWitness : V1RDirectCloseIdealLaneWitness := fun _ _ =>
  v1RDirectCloseIdealLaneWitnessAt _ _ _

/-- The statement of `V1RDirectCloseIdealLaneWitnessTen` at a parameter list, a seed and any
five tags. -/
def V1RDirectCloseIdealLaneWitnessTenAt (params : List ℕ) (seed : List UInt8) (T : V1Tags) :
    Prop :=
  ∀ (circuits : Slots (LaneStepCircuit Q 64 6 20 21 4))
    (B : Block Q 4) (spans : List Span) (words : Slots (List ℕ)),
    RStepFits 120278 126071 B spans →
    let X := rSteps 10 ten_children params seed circuits B T
      (rIdealSides 10 params seed circuits B T) (rIdealLaysTen spans) words
    let R := rScheme 10 ten_children params seed circuits B T
      (rIdealSides 10 params seed circuits B T) (rIdealLaysTen spans) words
    ∀ (lat : ∀ kind, X.Layout kind) (z0 : X.shape.State) (ω : X.shape.Witness)
      (ωs : List X.shape.Witness), R.ScheduledRun base z0 (ω :: ωs) →
      (ω :: ωs).length ≤ 2 ^ 27 →
      ∀ s : AccShape, 1 ≤ s.hosted → (s.hosted = 1 → (ω :: ωs).length ≤ 4290) →
      ∀ bound : CircuitKind → ℕ,
        (∀ kind, refreshCount 64 kind ((ω :: ωs).length - 1) ≤ bound kind) →
        (∀ kind, bound kind ≤ 2 ^ 49) →
        RDirectCloseIdealLaneWitnessFor
          (rIdealLayout 10 ten_children params seed circuits B T (rIdealLaysTen spans) words) s
          lat z0 ω ωs bound

theorem v1RDirectCloseIdealLaneWitnessTenAt (params : List ℕ) (seed : List UInt8)
    (T : V1Tags) : V1RDirectCloseIdealLaneWitnessTenAt params seed T :=
  fun circuits B spans words fits lat z0 ω ωs valid short s hosted early bound hbound hb =>
    rDirectCloseIdealLaneWitness_of 10 ten_children params seed circuits B T words spans
      Params.TwoSlot.fits_ten (rIdeal_refresh_ten params seed circuits B T).2
      (rIdeal_refresh_ten params seed circuits B T).1 rIdealRestFits_ten fits _ s
      (v1RDirectCloseIdealLaneKnowledgeTenAt params seed T circuits B _ words s fits.1) lat z0 ω
      ωs valid short hosted early bound hbound hb

/-- **The same with 10 children**, for a block that fits the light circuit from row 120,278 and
column 126,071. -/
def V1RDirectCloseIdealLaneWitnessTen : Prop :=
  AtDeployed V1RDirectCloseIdealLaneWitnessTenAt

theorem v1RDirectCloseIdealLaneWitnessTen : V1RDirectCloseIdealLaneWitnessTen := fun _ _ =>
  v1RDirectCloseIdealLaneWitnessTenAt _ _ _

end ProtogaLattice.Tests.TwoSlotRDirectCloseIdealLaneWitness

#audit_axioms ProtogaLattice.Tests.TwoSlotRDirectCloseIdealLaneWitness.rProveDirectIdealAt_cons
#audit_axioms ProtogaLattice.Tests.TwoSlotRDirectCloseIdealLaneWitness.rDirectExportsAt_cons
#audit_axioms ProtogaLattice.Tests.TwoSlotRDirectCloseIdealLaneWitness.rComputes_runAt
#audit_axioms ProtogaLattice.Tests.TwoSlotRDirectCloseIdealLaneWitness.rComputes_openTable
#audit_axioms ProtogaLattice.Tests.TwoSlotRDirectCloseIdealLaneWitness.rComputes_honestData
#audit_axioms ProtogaLattice.Tests.TwoSlotRDirectCloseIdealLaneWitness.rAccSetupIdeal_honest_family
#audit_axioms ProtogaLattice.Tests.TwoSlotRDirectCloseIdealLaneWitness.rAccSetupIdeal_honest_one
#audit_axioms ProtogaLattice.Tests.TwoSlotRDirectCloseIdealLaneWitness.rAccSetupIdeal_honest_computed
#audit_axioms ProtogaLattice.Tests.TwoSlotRDirectCloseIdealLaneWitness.rDirectCloseIdealLaneWitness_of
#audit_axioms ProtogaLattice.Tests.TwoSlotRDirectCloseIdealLaneWitness.v1RDirectCloseIdealLaneWitnessAt
#audit_axioms ProtogaLattice.Tests.TwoSlotRDirectCloseIdealLaneWitness.v1RDirectCloseIdealLaneWitness
#audit_axioms ProtogaLattice.Tests.TwoSlotRDirectCloseIdealLaneWitness.v1RDirectCloseIdealLaneWitnessTenAt
#audit_axioms ProtogaLattice.Tests.TwoSlotRDirectCloseIdealLaneWitness.v1RDirectCloseIdealLaneWitnessTen
