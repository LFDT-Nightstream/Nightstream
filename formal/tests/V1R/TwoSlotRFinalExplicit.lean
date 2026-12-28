import ProtogaLattice.Proofs.IVC.Scheme.DirectCloseRegister.AccPlan
import ProtogaLattice.Proofs.IVC.Scheme.TwoSlotRFinalPlan
import tests.V1R.TwoSlotRFinalHonest
import tests.Meta.AxiomAudit

/-!
# Variant R at its sizes: the honest prover of a run as a definition, and the milestone at it

Decision record: `paper/decisions/DR-050-final-composition.md`, section 9.

`v1_truncated_honest` takes its family of honest provers from an existence statement. Here
the family is a definition, a function of a valid run.

The input is a valid run of the reference application at each seed (`V1Run`). The
messages are the following.

* The first table: the statement of the run with `accEntries` and `accWords` of the final
  proof `rProveDirectAt` of the run.
* The main table: `accMain` at the drawn positions and the consistency point. It is
  `Classical.choose` of `accSetup_honest_clears_on`.
* Each round message of the one sum-check and of the scalar main sum-check: the true round
  polynomial without its linear coefficient (`RoundCodec.derivedSend`).
* The named values: `accNamedOf` of the table's true named values.
* In the committed game, each table goes with its clear part and its truncated table, and
  each other message with the empty commitment (`CommitProtocol.realPlan`).

The prover that plays these messages is `Restorer.ofPlan`, a recursion on the game.

* `rAccPlan`, `rAccHonestPlan`: the plan of the table game for a claim, and for the honest
  prover of a run.
* `V1Run`, `v1Run_exists`: **a valid run at a seed**, and a run of 66 steps exists.
* `v1HonestPlan`: the plan at the reference block with nine children.
* `v1Honest`, `v1Honest_honest`: **the honest family of the committed games as a function
  of the runs, and its honesty**: no query, at most 72 restorations, no position twice,
  kept names, accepted with probability 1 on every oracle.
* `v1_milestone_of_honest`: **the milestone at the family `v1Honest`.**

What is not shown. No machine is built that prints the image of `v1Honest`: `prints` stays
a premise, now about a named family. The run is an argument, and `v1Run_exists` takes its
run from `exists_runOnSchedule`.

The family is a named object and no computable one. `accMain` is no formula. The final
proof `rProveDirectAt` holds certificates that are chosen from existence statements
(`rCert`, `rDefaultCert`). The setup `accSetup` defines the bundled claims' true values and
round polynomials by `Exists.choose` of `accBundle_exists`. Clear parts and truncated
tables are cut by classical decidability (`sizedPart`, `v1Cut₂`).
-/

namespace ProtogaLattice.Tests.TwoSlotRFinalExplicit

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
  ProtogaLattice.Tests.TwoSlotRDirectCloseAccSetup
  ProtogaLattice.Tests.TwoSlotRSharedLane ProtogaLattice.Tests.AccVerifierR
open ProtogaLattice.Params.TwoSlot (limit digitRange)
open ProtogaLattice.Tests.TwoSlotRDirectCloseAccHonest

attribute [local instance] fact_nonSquare_v1 fact_towerNonSquare_v1 fact_five_lt_v1
attribute [local instance high] neZero_64
local notation "Q" => Params.v1Modulus

section Scheme

variable (children : ℕ) (hK : children + 1 < 2 ^ 32) (params : List ℕ) (seed : List UInt8)
  (circuits : Slots (LaneStepCircuit Q 64 6 20 21 4)) (B : Block Q 4) (T : V1Tags)
  (Ms : CircuitKind → SideGadget) (lays : Slots (LaneLayoutC 21 (2 ^ 20) 64))
  (words : Slots (List ℕ)) (tags : List ℕ)

local notation "𝐗" => rSteps children hK params seed circuits B T Ms lays words
local notation "𝐑" => rScheme children hK params seed circuits B T Ms lays words
local notation "𝐆" => rFolds children hK params seed circuits B
local notation "𝐒" => rSystems children hK params seed circuits B T Ms lays words
local notation "𝐙" => rVerifierStep T

/-- **The plan of the game past the first refresh at a shape**, for a claim as in
`rAccSetup_complete`: `accPlan` at variant R's sizes, on Poseidon2. -/
noncomputable def rAccPlan (s : AccShape) (claim : (𝐑).DirectCloseClaim (rSpot tags))
    {p : DirectCloseProof (𝐑).types (𝐑).shape (SpotOpenings (𝐑).steps (rSpot tags))}
    (proof : claim.proof = some p)
    (accepts : (𝐑).DirectCloseAccepts (rSpot tags) (Duplex.poseidonZ Q) claim)
    (fits : AccClaimFits 𝐆 Ms lays words 𝐙 𝐒 Nat.one_pos 64 s.hosted claim) :
    Plan (rAccSetup children hK params seed circuits B T Ms lays words tags s).game
      fun res => ∃ t, res = some t ∧
        RAccAccepted children hK params seed circuits B T Ms lays words tags
          (fun l => rRoutedCoinClaim children hK params seed circuits B T Ms lays words tags l
            claim)
          (accWords 𝐆 Ms lays words 𝐙 𝐒 Nat.one_pos p.close) t :=
  (accPlan 𝐆 Ms lays words 𝐙 𝐒 Nat.one_pos
    (rAccSizes children hK params seed circuits B T Ms lays words s)
    rfl (rCompiled_towerCoords _ _) (by norm_num) (rAcc_leaves_lt T) (rCompiled_accLeaves _ _)
    (fun _ => rfl)
    (fun kind => (rSharedLongest children hK params seed T circuits B Ms lays words kind).le)
    (algebraMap (ZMod Q) RField 2)
    (rCompactField children hK params seed T circuits B Ms lays words).1
    (rCompactField children hK params seed T circuits B Ms lays words).2.2
    rAccNodes_injective
    (fun P => rAccLane_inside children hK params seed circuits B T Ms lays words P)
    (by norm_num) (by norm_num)
    (rSharedTerms children hK params seed T circuits B Ms lays words) (Duplex.poseidonZ Q)
    (.of rfl) claim proof accepts fits).mono
      fun _ ⟨t, e, claimed, word, relaxed, spot, _⟩ => ⟨t, e, claimed, word, relaxed, spot⟩

end Scheme

section Honest

variable (children : ℕ) (hK : children + 1 < 2 ^ 32) (params : List ℕ) (seed : List UInt8)
  (circuits : Slots (LaneStepCircuit Q 64 6 20 21 4)) (B : Block Q 4) (T : V1Tags)
  (words : Slots (List ℕ)) (tags : List ℕ)

/-- **The plan of the game past the first refresh for the honest prover of a run**, under
the conditions of `rAccSetup_honest`: `rAccPlan` at the claim with the final proof
`rProveDirectAt` of the run. Every end of the plan is an accepted transcript with the
event of `AccAcceptsRun`. -/
noncomputable def rAccHonestPlan
    (fitsK : limit children Params.TwoSlot.cap ≤ digitRange children) {rows fin : ℕ}
    (hrows : (rRows (rFolds children hK params seed circuits B .refresh)
      (rTags children params seed circuits B T)
      (rSideGadgets children params seed circuits B T .refresh)).length = rows)
    (hend : rEnd (rFolds children hK params seed circuits B .refresh)
      (rTags children params seed circuits B T)
      (rSideGadgets children params seed circuits B T .refresh) = fin)
    (rest : RRestFits rows fin) (spans : List Span)
    (fits : RStepFits (4 + 4 + 120270) 126071 B spans)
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
      (rSpanLays 126071 (1 + 4 + 4 + fin) spans) words).ScheduledRun TwoSlot.base z0 (ω :: ωs))
    (short : (ω :: ωs).length < Q) (s : AccShape) (hosted : 1 ≤ s.hosted)
    (early : s.hosted = 1 → (ω :: ωs).length ≤ 4290) :
    Plan (rAccSetup children hK params seed circuits B T
        (rSideGadgets children params seed circuits B T)
        (rSpanLays 126071 (1 + 4 + 4 + fin) spans) words tags s).game
      fun res => ∃ t, res = some t ∧ ∃ p,
        rProveDirectAt children hK params seed circuits B T
          (rSpanLays 126071 (1 + 4 + 4 + fin) spans) words tags lat z0 (ω :: ωs) = some p ∧
        RAccAccepted children hK params seed circuits B T
          (rSideGadgets children params seed circuits B T)
          (rSpanLays 126071 (1 + 4 + 4 + fin) spans) words tags
          (fun l => rCoinClaim children hK params seed circuits B T
            (rSideGadgets children params seed circuits B T)
            (rSpanLays 126071 (1 + 4 + 4 + fin) spans) words tags l
            ⟨(ω :: ωs).length, z0, (ω :: ωs).foldl (rScheme children hK params seed circuits B T
      (rSideGadgets children params seed circuits B T)
      (rSpanLays 126071 (1 + 4 + 4 + fin) spans) words).scheme.step z0,
        rProveDirectAt children hK params seed circuits B T
          (rSpanLays 126071 (1 + 4 + 4 + fin) spans) words tags lat z0 (ω :: ωs)⟩)
          (accWords (rFolds children hK params seed circuits B)
            (rSideGadgets children params seed circuits B T)
            (rSpanLays 126071 (1 + 4 + 4 + fin) spans) words (rVerifierStep T)
            (rSystems children hK params seed circuits B T
              (rSideGadgets children params seed circuits B T)
              (rSpanLays 126071 (1 + 4 + 4 + fin) spans) words)
            Nat.one_pos p.close) t := by
  have accepts := rDirectComplete_at children hK params seed circuits B T words tags fitsK
    hrows hend rest spans fits lat z0 (ω :: ωs) valid short
  have found :=
    rScheme_directAccWith children hK params seed circuits B T _
      (rSpanLays 126071 (1 + 4 + 4 + fin) spans) words tags fitsK (Duplex.poseidonZ Q) lat _ _
      (rDeployed_complete_with children hK params seed circuits B T hrows hend rest spans
        words fits)
      (rBaseCert_verified children hK params seed circuits B T _
        (rSpanLays 126071 (1 + 4 + 4 + fin) spans) words (Duplex.poseidonZ Q))
      z0 ω ωs valid short
  rw [← rProveDirectAt] at found
  suffices each : ∀ o, rProveDirectAt children hK params seed circuits B T
      (rSpanLays 126071 (1 + 4 + 4 + fin) spans) words tags lat z0 (ω :: ωs) = o → _ from each _ rfl
  intro o proof
  rcases o with _ | p
  · exact False.elim (by
      obtain ⟨p, eq, -⟩ := found
      rw [proof] at eq
      cases eq)
  have facts := found
  rw [proof] at facts
  simp only [Option.some.injEq, exists_eq_left'] at facts
  obtain ⟨pending, rooted, absent, same, last, -, -⟩ := facts
  have held : ∀ p', some p = some p' → p' = p := fun _ eq => (Option.some.inj eq).symm
  have only : ∀ kind, ¬kindIndex kind < s.hosted → p.close.acc kind = none := fun kind far => by
    cases kind
    · exact absurd hosted far
    · exact absent (early (le_antisymm (Nat.not_lt.mp far) hosted))
  have fitsClaim : AccClaimFits (rFolds children hK params seed circuits B)
      (rSideGadgets children params seed circuits B T)
      (rSpanLays 126071 (1 + 4 + 4 + fin) spans) words (rVerifierStep T)
      (rSystems children hK params seed circuits B T
        (rSideGadgets children params seed circuits B T)
        (rSpanLays 126071 (1 + 4 + 4 + fin) spans) words)
      Nat.one_pos 64 s.hosted
      ⟨(ω :: ωs).length, z0, (ω :: ωs).foldl (rScheme children hK params seed circuits B T
      (rSideGadgets children params seed circuits B T)
      (rSpanLays 126071 (1 + 4 + 4 + fin) spans) words).scheme.step z0,
        rProveDirectAt children hK params seed circuits B T
          (rSpanLays 126071 (1 + 4 + 4 + fin) spans) words tags lat z0 (ω :: ωs)⟩ := fun p' eq => by
    obtain rfl := held p' (proof.symm.trans eq)
    exact ⟨pending, only, rooted⟩
  have routed : (fun l => rRoutedCoinClaim children hK params seed circuits B T
      (rSideGadgets children params seed circuits B T)
      (rSpanLays 126071 (1 + 4 + 4 + fin) spans) words tags l
      ⟨(ω :: ωs).length, z0, (ω :: ωs).foldl (rScheme children hK params seed circuits B T
      (rSideGadgets children params seed circuits B T)
      (rSpanLays 126071 (1 + 4 + 4 + fin) spans) words).scheme.step z0,
        rProveDirectAt children hK params seed circuits B T
          (rSpanLays 126071 (1 + 4 + 4 + fin) spans) words tags lat z0 (ω :: ωs)⟩) =
      fun l => rCoinClaim children hK params seed circuits B T
        (rSideGadgets children params seed circuits B T)
        (rSpanLays 126071 (1 + 4 + 4 + fin) spans) words tags l
        ⟨(ω :: ωs).length, z0, (ω :: ωs).foldl (rScheme children hK params seed circuits B T
      (rSideGadgets children params seed circuits B T)
      (rSpanLays 126071 (1 + 4 + 4 + fin) spans) words).scheme.step z0,
        rProveDirectAt children hK params seed circuits B T
          (rSpanLays 126071 (1 + 4 + 4 + fin) spans) words tags lat z0 (ω :: ωs)⟩ :=
    funext fun l => routedClaim_coinClaim _ _ _ _ _ _ _ _ l _ fun p' eq => by
      obtain rfl := held p' (proof.symm.trans eq)
      exact ⟨same, last⟩
  refine (rAccPlan children hK params seed circuits B T
    (rSideGadgets children params seed circuits B T)
    (rSpanLays 126071 (1 + 4 + 4 + fin) spans) words tags s
    ⟨(ω :: ωs).length, z0, (ω :: ωs).foldl (rScheme children hK params seed circuits B T
      (rSideGadgets children params seed circuits B T)
      (rSpanLays 126071 (1 + 4 + 4 + fin) spans) words).scheme.step z0,
        rProveDirectAt children hK params seed circuits B T
          (rSpanLays 126071 (1 + 4 + 4 + fin) spans) words tags lat z0 (ω :: ωs)⟩ proof accepts fitsClaim).mono ?_
  rintro res ⟨t, e, accepted⟩
  rw [routed] at accepted
  exact ⟨t, e, p, proof, accepted⟩

end Honest

open ProtogaLattice ProtogaLattice.Math ProtogaLattice.Protocols ProtogaLattice.Protocols.IVC
  ProtogaLattice.Protocols.TwoSlot ProtogaLattice.Protocols.HashAccumulation
  ProtogaLattice.Protocols.HashAccumulation.CompiledStep ProtogaLattice.RoK
  ProtogaLattice.Compression ProtogaLattice.Compression.Game
  ProtogaLattice.Exec ProtogaLattice.Exec.IVC
  ProtogaLattice.Exec.IVC.LaneTwoSlotIVC ProtogaLattice.Exec.IVC.LaneTwoSlotIVC.VariantR
  ProtogaLattice.Exec.Circuit
  ProtogaLattice.Exec.Circuit.TwoSlotStep ProtogaLattice.Tests.TwoSlotClosed
  ProtogaLattice.Tests.AccumulationCompiledV1 ProtogaLattice.Tests.CertTagsR
  ProtogaLattice.Tests.AccumulationCompiledR
  ProtogaLattice.Tests.AccumulationStepR
  ProtogaLattice.Tests.TwoSlotRInstance
  ProtogaLattice.Tests.TwoSlotRSteps ProtogaLattice.Tests.TwoSlotRRun
  ProtogaLattice.Tests.TwoSlotRIdeal ProtogaLattice.Tests.TwoSlotRTransferPremises
  ProtogaLattice.Tests.TwoSlotRDirectClose ProtogaLattice.Tests.TwoSlotRDirectCloseTransfer
  ProtogaLattice.Tests.TwoSlotRDirectCloseCoin
  ProtogaLattice.Tests.TwoSlotRDirectCloseAccSetup
  ProtogaLattice.Tests.TwoSlotRDirectCloseAccOpen
  ProtogaLattice.Exec.Poseidon2.Pinned ProtogaLattice.Exec.IVC.AdaptiveFoldGame
  ProtogaLattice.Exec.IVC.DirectFresh
open ProtogaLattice.Claims ProtogaLattice.Tests.TwoSlotRDirectCloseCanonicalCodes
  ProtogaLattice.Tests.TwoSlotRDirectCloseCompressedTransfer
  ProtogaLattice.Compression.Game.Interaction ProtogaLattice.RoK.PermQuery
  ProtogaLattice.Tests.TwoSlotRFinalComposition
  ProtogaLattice.Tests.TwoSlotRFinalNonVacuity
  ProtogaLattice.Tests.TwoSlotRDirectCloseTableCut
  ProtogaLattice.Tests.TwoSlotRDirectCloseCompressedHonest
  ProtogaLattice.Tests.TwoSlotRDirectCloseAccHonest ProtogaLattice.Tests.TwoSlotRNonVacuity
  ProtogaLattice.Tests.TwoSlotRFinalWitness
open ProtogaLattice.Tests.TwoSlotRFinalHonest

section V1

variable (base : List ℕ) (circuits : Slots (LaneStepCircuit Q 64 6 20 21 4))
  (words : Slots (List ℕ)) (s : AccShape)

local notation "S₀" =>
  v1Setup base circuits chainApp.block (rLays chainApp.block.fields) words s
local notation "U₀" =>
  v1Truncation base circuits chainApp.block (rLays chainApp.block.fields) words s
local notation "C₀" =>
  v1Codes base circuits chainApp.block (rLays chainApp.block.fields) words s
local notation "P₀" => truncatedProtocol (σ := fieldPermutation) (S := S₀) U₀
local notation "X₀" => v1Instance base circuits chainApp.block (rLays chainApp.block.fields) words
local notation "R₀" => v1Scheme base circuits chainApp.block (rLays chainApp.block.fields) words

/-- **A valid run of the reference application for the honest prover**, at a seed: an
initial state and the witnesses of at least one step and fewer than `q` steps, on the
schedule. -/
structure V1Run (seed : List UInt8) where
  z0 : (X₀ seed).shape.State
  first : (X₀ seed).shape.Witness
  rest : List (X₀ seed).shape.Witness
  valid : (R₀ seed).ScheduledRun TwoSlot.base z0 (first :: rest)
  short : (first :: rest).length < Q

/-- **A run of 66 steps exists at every seed**, so the honest prover below has an input. -/
theorem v1Run_exists (seed : List UInt8) :
    ∃ run : V1Run base circuits words seed, (run.first :: run.rest).length = 66 := by
  obtain ⟨z0, ωs, length, run, -⟩ :=
    (v1RDirectCloseAccSetupNonVacuous base seed).2 circuits words 66 (by norm_num) (by decide)
  rcases ωs with _ | ⟨ω, ωs⟩
  · exact absurd length (by simp)
  · exact ⟨⟨z0, ω, ωs, run, length ▸ by decide⟩, length⟩

variable {base circuits words} in
/-- **The plan of the table game for the honest prover of a run**, at the reference block:
`rAccHonestPlan` at the deployed words and tags with nine children. Every end of the plan
is a transcript of a valid run within the bounds of the final verifier (`V1Good`). -/
noncomputable def v1HonestPlan {seed : List UInt8} (run : V1Run base circuits words seed)
    (hosted : 1 ≤ s.hosted) (early : s.hosted = 1 → (run.first :: run.rest).length ≤ 4290) :
    Plan (S₀ seed).game fun res => ∃ T, res = some T ∧ V1Good base circuits words s seed T :=
  (rAccHonestPlan 9 nine_children (rWords base seed) seed circuits chainApp.block
    (rCertTags (rWords base seed)) words (rWords base seed) Params.TwoSlot.fits_nine
    (rDeployed_refresh (rWords base seed) seed circuits chainApp.block
      (rCertTags (rWords base seed))).2
    (rDeployed_refresh (rWords base seed) seed circuits chainApp.block
      (rCertTags (rWords base seed))).1 rRestFits_nine.1 chainApp.block.fields rStepFits_chain.1
    (fun kind => baseLayout _ (rDeployedLayout 9 nine_children (rWords base seed) seed circuits
      chainApp.block (rCertTags (rWords base seed)) (rLays chainApp.block.fields) words kind))
    run.z0 run.first run.rest run.valid run.short s hosted early).mono fun res held => by
      obtain ⟨T, same, p, proof, claimed, -, relaxed, -⟩ := held
      refine ⟨T, same, ?_, fun f x point m batch shape => ?_⟩
      · have valid : ∀ c : Claim (R₀ seed).types Unit,
            c = ⟨(run.first :: run.rest).length, run.z0,
              (run.first :: run.rest).foldl (R₀ seed).scheme.step run.z0, none⟩ →
            ¬ (R₀ seed).NoValidRun c := by
          rintro _ rfl
          rw [VariantR.noValidRun_iff, not_not]
          exact ⟨run.first :: run.rest, rfl, run.valid, rfl⟩
        exact valid _ (congrArg DirectCloseClaim.statement
          (claimed.trans (coinClaim_acc _ _ _ _ _ _ _ _ _ _ proof)))
      · subst shape
        obtain ⟨small, -, -, within, -⟩ := relaxed.1
        exact ⟨small, within⟩

variable {Key : Type} (key : List UInt8 → Key) (tag : List UInt8 → Fin 4 → ZMod Q)

variable {base circuits words} in
/-- **The honest family of the committed games of the truncated tables at the v1 sizes, as
a function of a run at each seed.** At each seed it plays `v1HonestPlan` of the run in the
committed game (`truncatedHonest`), on no tape. -/
noncomputable def v1Honest (run : ∀ seed, V1Run base circuits words seed)
    (hosted : 1 ≤ s.hosted)
    (early : ∀ seed, s.hosted = 1 → ((run seed).first :: (run seed).rest).length ≤ 4290) :
    CommittedProvers (PermQuery (RoK.Block (ZMod Q) 12 4)) (RoK.Block (ZMod Q) 12 4)
      P₀ key Unit 0 :=
  truncatedHonest (σ := fieldPermutation) (S := S₀) U₀ key () (V1Good base circuits words s)
    (fun _ f x point m batch good => good.2 f x point m batch rfl)
    fun seed => v1HonestPlan s (run seed) hosted (early seed)

/-- **The honest family is honest.** For every valid run at each seed, the family
`v1Honest` asks no query, restores at most 72 times and no position twice, restores and
names positions that the map of the trees keeps, and on every oracle names with
probability 1 an answered path that the committed verifier accepts with a view whose
statement has a valid run. -/
theorem v1Honest_honest (run : ∀ seed, V1Run base circuits words seed)
    (hosted : 1 ≤ s.hosted)
    (early : ∀ seed, s.hosted = 1 → ((run seed).first :: (run seed).rest).length ≤ 4290) :
    (∀ seed b, (v1Honest s key run hosted early seed b).AtMost 72 ∧
        (v1Honest s key run hosted early seed b).Asks 0 ∧
        (v1Honest s key run hosted early seed b).Fresh [] ∧
        (v1Honest s key run hosted early seed b).Names
          (TruncatedKept (σ := fieldPermutation) (S := S₀) U₀ key seed)) ∧
      ∀ seed b (O : PermQuery (RoK.Block (ZMod Q) 12 4) → RoK.Block (ZMod Q) 12 4),
        Interaction.prob O ((v1Honest s key run hosted early seed b).replay [] [])
          (fun _ y => ∃ v, follow ((P₀ seed).real (key seed)) y.1 y.2.1 = some (v, true) ∧
            FinalGood (σ := fieldPermutation) S₀ seed v) = 1 :=
  truncatedHonest_honest (σ := fieldPermutation) (S := S₀) (n := 72) U₀ key ()
    (V1Good base circuits words s) (fun _ _ good => good.1)
    (fun _ f x point m batch good => good.2 f x point m batch rfl)
    (fun seed => v1HonestPlan s (run seed) hosted (early seed))
    (fun seed => DirectCloseCoin.game_drawsLe (S := S₀ seed) (rounds := 33) fun _ => le_of_eq rfl)

set_option maxRecDepth 8192 in
/-- **The milestone at the v1 sizes for the honest prover of a run.** At the reference
block, for every shape of the register that hosts an accumulator and every valid run at
each seed, the milestone holds at 72 restorations, at every profiles `attack` and `attackC`
and every target error `target < 1`, from the five statements of `v1_milestone_of_prints`
at the family `v1Honest`: `table`, `fs`, `below`, `printer`, and one machine within
`attackC` that prints the image of `v1Honest` under the map of the trees at the canonical
codes. The family is a definition, so `prints` is about a named object. No machine is
built for it. -/
theorem v1_milestone_of_honest (run : ∀ seed, V1Run base circuits words seed)
    (hosted : 1 ≤ s.hosted)
    (early : ∀ seed, s.hosted = 1 → ((run seed).first :: (run seed).rest).length ≤ 4290)
    (cod : ∀ seed, Codec (ZMod Q) ((P₀ seed).real (key seed)))
    {slack fserr target : ℝ} {ε : ℕ → ℝ} {attack attackC : MachineProfile}
    (table : DirectCloseCompressedSound (σ := fieldPermutation) S₀ C₀ attackC ε)
    (fs : fiat_shamir_fixed P₀ key tag cod (answer fieldPermutation)
      (FinalBad (σ := fieldPermutation) S₀)
      (truncatedCodes (σ := fieldPermutation) (S := S₀) U₀ key C₀) attack attackC 72 slack
      fserr)
    (below : finalBound slack fserr 0 0 0 (ε 72) 0 (List.replicate 72 (1 / 2 ^ 119)) 72 ≤ target)
    (small : target < 1)
    (printer : ∃ (bits : ℕ → ℕ) (Adv : Run bits), attack.Admits bits Adv ∧
      evidenceChance 32 Adv (FinalHonest (σ := fieldPermutation) S₀ v1Sized
        (fun seed => (U₀ seed).commit₁) (fun seed => (U₀ seed).commit₂)
        (fun seed => (U₀ seed).argue) key tag cod) = 1)
    (prints : Restorer.Prints attackC 0 C₀
      (v1Image base circuits words s key (v1Honest s key run hosted early))) :
    V1FinalMilestone base circuits words s key tag chainApp.block
      (rLays chainApp.block.fields) (fun seed => (U₀ seed).commit₁) (fun seed => (U₀ seed).commit₂)
      (fun seed => (U₀ seed).argue) cod
      (truncatedCodes (σ := fieldPermutation) (S := S₀) U₀ key C₀)
      (fun _ => CommitProtocol.Relaxation.exact _) (fun (_ : Key) (_ : Empty) => False)
      (PathExtractor.reader P₀ key Unit Empty
        (truncatedTables (σ := fieldPermutation) (S := S₀) U₀ Key))
      (fun _ _ => 0) attack attackC attackC 72 72 0 slack fserr 0 0 0 ε target :=
  v1_milestone_of_prints base circuits words s key tag hosted cod
    (v1Honest s key run hosted early)
    (fun _ b => ((v1Honest_honest base circuits words s key run hosted early).1 _ b).1)
    (fun _ b => ((v1Honest_honest base circuits words s key run hosted early).1 _ b).2.2.1)
    (fun _ b => ((v1Honest_honest base circuits words s key run hosted early).1 _ b).2.2.2)
    (fun _ b => (v1Honest_honest base circuits words s key run hosted early).2 _ b
      (answer fieldPermutation))
    table fs below small printer prints

end V1

end ProtogaLattice.Tests.TwoSlotRFinalExplicit

#audit_axioms ProtogaLattice.Tests.TwoSlotRFinalExplicit.rAccPlan
#audit_axioms ProtogaLattice.Tests.TwoSlotRFinalExplicit.rAccHonestPlan
#audit_axioms ProtogaLattice.Tests.TwoSlotRFinalExplicit.V1Run
#audit_axioms ProtogaLattice.Tests.TwoSlotRFinalExplicit.v1Run_exists
#audit_axioms ProtogaLattice.Tests.TwoSlotRFinalExplicit.v1HonestPlan
#audit_axioms ProtogaLattice.Tests.TwoSlotRFinalExplicit.v1Honest
#audit_axioms ProtogaLattice.Tests.TwoSlotRFinalExplicit.v1Honest_honest
#audit_axioms ProtogaLattice.Tests.TwoSlotRFinalExplicit.v1_milestone_of_honest
