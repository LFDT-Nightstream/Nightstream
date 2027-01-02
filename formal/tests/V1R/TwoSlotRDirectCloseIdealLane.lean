import ProtogaLattice.Proofs.IVC.Scheme.DirectCloseRegister.AccSetupIdeal
import ProtogaLattice.Proofs.IVC.Scheme.DirectCloseRegister.CloseLaneFit
import tests.V1R.TwoSlotRDirectCloseAccEvery
import tests.Meta.AxiomAudit

/-!
# Variant R at its sizes: the ideal closing lane past the first refresh

Decision record: `paper/decisions/DR-048-ideal-closing-lane.md`.

`tests/V1R/TwoSlotRDirectCloseAccEvery.lean` has the bound for every prover of the deployed
setup `rAccSetup` in two experiments, because the deployed closing lane hashes each opened path
on Poseidon2 by rows and so binds on that permutation alone. Here the setup is
`accSetupIdeal`: the closing lane has no hash of an accumulator's tree, and the final verifier
checks each opened path's hashes on the permutation in the clear (`PathsHashOn`). Its register
names no permutation, so one setup, one game and one prover are in one experiment over a
uniform permutation.

* `rAccSizesIdeal`, `rAccLaneIdeal_inside`: the layout's sizes at the ideal lane, in the
  deployed layout's cells.
* `rAccSetupIdeal`: **the setup.** `rAccSetupIdeal_sizes`, `rAccSetupIdeal_fits`,
  `rAccSetupIdeal_shape`, `rAccSetupIdeal_lossless`: its sizes, its draws at `2^−119` each, its
  binding with no permutation, and its encodings.
* `RDirectCloseIdealLaneFor`, `rDirectCloseIdealLane_of`: **the bound for every prover, over a
  uniform permutation.**
* `V1RDirectCloseIdealLane`, `V1RDirectCloseIdealLaneTen`: the bound at the ideal step
  circuits with 9 and 10 children.
* `rAccSetupIdeal_honest_prover_on`: the honest prover of one permutation is accepted on every
  permutation on which its paths open and its certificates verify.
* `rAccSetupIdeal_honest_prover`, `IdealLaneHonestCertified`, `rAccSetupIdeal_honest_ideal`:
  **an honest prover on every permutation.**
* `V1RDirectCloseIdealLaneHonest`, `V1RDirectCloseIdealLaneHonestTen`: the bound and the honest
  provers at one instance.

The step circuits are the ideal ones. The honest prover here is one prover for each
permutation, with that permutation's hashes as data, and it asks no query. One prover that
computes those hashes by queries, and so is accepted over the uniform permutation, is
`V1RDirectCloseIdealLaneWitness` in `tests/V1R/TwoSlotRDirectCloseIdealLaneWitness.lean`.
-/

namespace ProtogaLattice.Tests.TwoSlotRDirectCloseIdealLane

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

section Scheme

variable (children : ℕ) (hK : children + 1 < 2 ^ 32) (params : List ℕ) (seed : List UInt8)
  (circuits : Slots (LaneStepCircuit Q 64 6 20 21 4)) (B : Block Q 4) (T : V1Tags)
  (Ms : CircuitKind → SideGadget) (lays : Slots (LaneLayoutC 21 (2 ^ 20) 64))
  (words : Slots (List ℕ)) (tags : List ℕ)

local notation "𝐑" => rScheme children hK params seed circuits B T Ms lays words
local notation "𝐆" => rFolds children hK params seed circuits B
local notation "𝐒" => rSystems children hK params seed circuits B T Ms lays words
local notation "𝐙" => rVerifierStep T

/-- **The deployed layout's sizes hold at the ideal lane** for every shape: the lane's input
columns are the deployed 57,768, and its 131,007 rows with the 348 added rows are below
`2^33`. -/
theorem rAccSizesIdeal (s : AccShape) :
    AccSizes (mode := .ideal) (rFolds children hK params seed circuits B) Ms lays words
      (rVerifierStep T) (rSystems children hK params seed circuits B T Ms lays words)
      Nat.one_pos 64 134 (rAcc_arity_pos T) (rAcc_arity_two T) s.hosted 29 (131 * 2 ^ 21)
      (2 ^ 20) (2 ^ 21) 7 := by
  have hosted := s.le
  refine AccSizes.mk (mode := .ideal) ?_ (by norm_num) ?_ (by norm_num) (by norm_num)
    (fun P => ?_) (by norm_num) le_rfl cap_lt (by change 4 ≤ 64; norm_num)
  · change closeInputWidth 2 17 6 20 3 1 (rVerifierStep T).acc 4 64 16 134 ≤ _
    rw [closeInputWidth_r 2 _ rfl rfl rfl]
    norm_num
  · unfold firstWidth
    omega
  · rw [closeRows_length]
    change closeLaneHeight (mode := .ideal) (rVerifierStep T).acc 64 17 6 20 4 3 1 4 4 64 8 26 8
      25 16 134 + 11 + (2 * 134 + 2 * (4 + 36)) ≤ _
    rw [(closeLane_ideal_r_134 _ rfl rfl).2.1]
    norm_num

/-- **The ideal lane's own columns are inside the deployed `2^20` cells**: its input columns
and its own are 183,792. -/
theorem rAccLaneIdeal_inside
    (P : ClosePublic RField (stepShape (rTwoSlot children params seed circuits B) rColumns).zw
      (6 + 20) 25 134) :
    closeInputWidth 2 17 6 20 3 1 (rVerifierStep T).acc 4 64 16 134 +
        closeWidth (mode := .ideal) (cap := 64) (h := 16)
          (stepShape (rTwoSlot children params seed circuits B) rColumns)
          (rTags children params seed circuits B T) (rVerifierStep T).acc (rAcc_arity_pos T)
          (rAcc_arity_two T) (𝐑).scheme.key P ≤ 2 ^ 20 := by
  rw [closeWidth_eq, closeInputWidth_r 2 _ rfl rfl rfl]
  change _ + closeLaneWidth (mode := .ideal) (rVerifierStep T).acc 64 17 6 20 4 3 1 4 4 64 8 26
    8 25 16 134 ≤ _
  rw [(closeLane_ideal_r_134 _ rfl rfl).1]
  norm_num

/-- **The setup of the ideal lane's game at variant R's sizes, for a run past its first
refresh**, at a shape: `accSetupIdeal` in the layout of `rAccSetup`. The permutation in its
type is read by no field. -/
noncomputable def rAccSetupIdeal (s : AccShape) :
    (𝐑).DirectCloseCoin (rSpot tags) (Slots ℕ) (Duplex.poseidonZ Q) (Fq2 Q 2)
      fun pl T => PathsShapedAt pl T :=
  accSetupIdeal (rFolds children hK params seed circuits B) Ms lays words (rVerifierStep T)
    (rSystems children hK params seed circuits B T Ms lays words) Nat.one_pos
    (Ds := rSpot tags) (hq := rSpot_queries tags)
    (rAccSizesIdeal children hK params seed circuits B T Ms lays words s)
    rfl (rCompiled_towerCoords _ _) (by norm_num) (rAcc_leaves_lt T) (rCompiled_accLeaves _ _)
    (fun _ => rfl)
    (fun kind => (rSharedLongest children hK params seed T circuits B Ms lays words kind).le)
    (algebraMap (ZMod Q) RField 2)
    (rCompactField children hK params seed T circuits B Ms lays words).1
    (rCompactField children hK params seed T circuits B Ms lays words).2.2

/-- **The setup's sizes** are those of `rAccSetup`: two coordinates, degree 8, eight lanes of
four named values, a main table of `2^29` cells, and at every view a batch of four members
with 33 rounds. -/
theorem rAccSetupIdeal_sizes (s : AccShape) :
    let S := rAccSetupIdeal children hK params seed circuits B T Ms lays words tags s
    S.coords = 2 ∧ S.degree = 8 ∧ S.lanes = 8 ∧ S.values = 4 ∧ S.wVars = 29 ∧
      ∀ V, (S.batch V).n = 33 ∧ (S.batch V).members = 4 :=
  ⟨rfl, rfl, rfl, rfl, rfl, fun _ => ⟨rfl, rfl⟩⟩

/-- **The setup's draws fit** with error at most `2^−119`. -/
theorem rAccSetupIdeal_fits (s : AccShape) :
    (rAccSetupIdeal children hK params seed circuits B T Ms lays words params s).Fits
      (1 / 2 ^ 119) :=
  DirectCloseCoin.Fits.of_sizes _ three_hundred_le
    (rScheme_spotDraw_le children hK params seed circuits B T Ms lays words params)
    (by norm_num) (by change 134 + 134 + 2 ≤ 300; norm_num) (by change 2 + 2 ≤ 300; norm_num)
    (fun _ => by change 6 + 20 + 7 + 8 + 4 ≤ 300; norm_num)
    (by change 8 + 4 + 2 ≤ 300; norm_num)

/-- **The setup's register binds with no permutation.** -/
theorem rAccSetupIdeal_shape (s : AccShape) :
    (rAccSetupIdeal children hK params seed circuits B T Ms lays words tags s).BindsShape :=
  DirectCloseCoin.bindsShape_of_shaped _

/-- **The setup's encodings lose nothing.** -/
theorem rAccSetupIdeal_lossless (s : AccShape) :
    (rAccSetupIdeal children hK params seed circuits B T Ms lays words tags s).Lossless :=
  accSetupIdeal_lossless 𝐆 Ms lays words 𝐙 𝐒 Nat.one_pos
    (rAccSizesIdeal children hK params seed circuits B T Ms lays words s)
    rfl (rCompiled_towerCoords _ _) (by norm_num) (rAcc_leaves_lt T) (rCompiled_accLeaves _ _)
    (fun _ => rfl)
    (fun kind => (rSharedLongest children hK params seed T circuits B Ms lays words kind).le)
    (algebraMap (ZMod Q) RField 2)
    (rCompactField children hK params seed T circuits B Ms lays words).1
    (rCompactField children hK params seed T circuits B Ms lays words).2.2

end Scheme

section Bound

variable (children : ℕ) (hK : children + 1 < 2 ^ 32) (params : List ℕ) (seed : List UInt8)
  (circuits : Slots (LaneStepCircuit Q 64 6 20 21 4)) (B : Block Q 4) (T : V1Tags)
  (Ms : CircuitKind → SideGadget) (lays : Slots (LaneLayoutC 21 (2 ^ 20) 64))
  (words : Slots (List ℕ))

local notation "𝐑" => rScheme children hK params seed circuits B T Ms lays words
local notation "𝐆" => rFolds children hK params seed circuits B
local notation "𝐒" => rSystems children hK params seed circuits B T Ms lays words
local notation "𝐙" => rVerifierStep T

/-- **The bound past the first refresh for every prover of the ideal lane's game, over a
uniform permutation.** For variant R at its sizes with 134 positions a kind, the layouts `L`,
a shape, and the setup `rAccSetupIdeal`: take any state-restoration prover of the game, with
any output type and any map from outputs to ideal claims, with at most `m` queries of the
permutation, forwards and backwards, and at most `n` restorations (`Restorer.AtMost`),
`m + 2 · (n + 1) ≤ 2^64`, and a bound of at most `2^49` exported certificates a kind. Let `I`
be the lift of the prover padded to `n` restorations. It asks at most `m + 2 · (n + 1)`
queries.

Over a uniform permutation `σ` and the game's coins, the probability that

* the game accepts the prover,
* each opened path of the accepted transcript hashes on `σ` (`PathsHashOn`, the clear check of
  the ideal lane's final verifier),
* the certificates of the claim are within the bound, verify on `σ` and open the export
  digests (the three are `IdealLaneCertified`), and
* the claim's statement of `k` steps has no valid run of the application of
  `k − restCount 64 base k` steps from `z_0` to `z_n` (`NoValidRun`)

is at most `n / 2^119`, plus `rCoinError` at `m + 2 · (n + 1)` queries and the ideal
verifier's, which is below `2^−54`, plus the probability over the same uniform permutation that
the extractor returns a collision of a fixed sponge on the queries of `I`
(`CoinCollisionExtracted`).

The setup, the game and the prover are the same at every `σ`. The last term is not bounded
here: the instance's own sponge is the fixed Poseidon2 sponge, and a collision of it is found
with no query of `σ`. -/
def RDirectCloseIdealLaneFor {children : ℕ} {hK : children + 1 < 2 ^ 32}
    {params : List ℕ} {seed : List UInt8} {circuits : Slots (LaneStepCircuit Q 64 6 20 21 4)}
    {B : Block Q 4} {T : V1Tags} {Ms : CircuitKind → SideGadget}
    {lays : Slots (LaneLayoutC 21 (2 ^ 20) 64)} {words : Slots (List ℕ)}
    (L : ∀ kind, (rScheme children hK params seed circuits B T Ms lays words).Layout kind)
    (s : AccShape) : Prop :=
  let R := rScheme children hK params seed circuits B T Ms lays words
  let S := rAccSetupIdeal children hK params seed circuits B T Ms lays words params s
  ∀ (α : Type) (claimOf : α → R.DirectCloseIdealClaim (rSpot params))
    (prover : Restorer (PermQuery (RoK.Block (ZMod Q) 12 4)) (RoK.Block (ZMod Q) 12 4)
      S.game α) (m n : ℕ),
    prover.Asks m → prover.AtMost n → m + 2 * (n + 1) ≤ 2 ^ 64 →
    ∀ bound : CircuitKind → ℕ, (∀ kind, bound kind ≤ 2 ^ 49) →
      ((S.lift (prover.padTo n)).erase []).QueryBound (m + 2 * (n + 1)) ∧
      share (fun σ : Perm (RoK.Block (ZMod Q) 12 4) => PermQuery.answer σ) (prover.erase [])
          (fun σ _ y => R.IdealLaneCertified (rSpot params) bound Prod.snd (claimOf ∘ Prod.fst)
            σ y ∧ R.NoValidRun (claimOf y.1).1.statement) ≤
        n * (1 / 2 ^ 119) +
          ((rCoinError (bound .light) (bound .refresh)
            (m + 2 * (n + 1) + rCoinCalls 134 (bound .light) (bound .refresh)) : ℚ) : ℝ) +
          share (fun σ : Perm (RoK.Block (ZMod Q) 12 4) => PermQuery.answer σ)
            ((S.lift (prover.padTo n)).erase [])
            (R.CoinCollisionExtracted (rSpot params) L rStepCode (rStepCorrector RField) bound
              Prod.snd (claimOf ∘ Prod.fst)) ∧
      rCoinError (bound .light) (bound .refresh)
        (m + 2 * (n + 1) + rCoinCalls 134 (bound .light) (bound .refresh)) < 1 / 2 ^ 54

theorem rDirectCloseIdealLane_of (L : ∀ kind, (𝐑).Layout kind)
    (sound : ∀ kind, (𝐑).StepSound kind (L kind) fun _ _ => True)
    (ranged : ∀ kind, (𝐑).StepRanged kind (L kind)) (s : AccShape) :
    RDirectCloseIdealLaneFor L s := by
  intro α claimOf prover m n asks atMost hn bound hb
  let S := rAccSetupIdeal children hK params seed circuits B T Ms lays words params s
  have hval : ∀ kind, Function.Injective ((𝐑).steps kind).val := fun _ => ZMod.val_injective Q
  have hlt : ∀ kind x, ((𝐑).steps kind).val x < Fintype.card (ZMod Q) := fun _ x => by
    rw [card_v1Field]
    exact ZMod.val_lt x
  have har : ∀ kind, ((𝐑).steps kind).acc.digest ≤ 12 := fun _ => by
    change 4 ≤ 12
    norm_num
  have hary : ∀ kind, 0 < ((𝐑).steps kind).acc.arity := fun _ => by
    change 0 < 3
    norm_num
  have rounds := Restorer.rounds_padTo atMost
  have preserved := S.lift_preserves har hary (Restorer.asks_padTo asks n) rounds
  have hcalls : rCoinCalls 134 (bound .light) (bound .refresh) ≤
      rCoinCalls 134 (2 ^ 49) (2 ^ 49) := rCoinCalls_mono (hb .light) (hb .refresh)
  have composed := DirectCloseCoin.composed_certified_ideal (lay := L) (C₀ := rStepCode)
    (ec := rStepCorrector RField) bound
    (fun A hA => (rCoin_sound children hK params seed circuits B T Ms lays words params L
      sound ranged A hA hn bound hb).1) S
    (rAccSetupIdeal_shape children hK params seed circuits B T Ms lays words params s)
    (rAccSetupIdeal_fits children hK params seed circuits B T Ms lays words s) hval hlt har
    hary claimOf (fun a => (𝐑).NoValidRun (claimOf a).1.statement)
    (Restorer.asks_padTo asks n) rounds
  rw [Restorer.erase_padTo] at composed
  exact ⟨preserved.2.2.1,
    composed.trans (add_le_add_right
      (share_mono_event _ _ fun _ _ _ both => both.1.collision both.2) _),
    lt_of_le_of_lt (rCoinError_mono (hb .light) (hb .refresh) (Nat.add_le_add hn hcalls))
      rCoinError_values.1⟩

/-- **Knowledge soundness, or a collision of the fixed sponges, past the first refresh for
every prover of the ideal lane's game, over a uniform permutation, with no term left.** For
variant R at its sizes with 134 positions
a kind, the layouts `L`, a shape, and the setup `rAccSetupIdeal`: take any state-restoration
prover of the game, with any output type and any map from outputs to ideal claims, with at
most `m` queries of the permutation, forwards and backwards, and at most `n` restorations,
`m + 2 · (n + 1) ≤ 2^64`, and a bound of at most `2^49` exported certificates a kind. Let `I`
be the lift of the prover padded to `n` restorations.

* Over a uniform permutation `σ` and the game's coins, the probability that the game accepts
  `I`, each opened path of the accepted transcript hashes on `σ`, the certificates are within
  the bound, verify on `σ` and open the export digests, and the extractor, on the queries of
  `I` and the ideal verifier's calls, returns neither the witnesses of a run on the schedule
  from `z_0` to `z_n` nor a collision of one of the instance's sponges
  (`IdealLaneExtractionFails`), is at most `n / 2^119` plus `rCoinError`.
* For every property `P` of the prover's output, the probability that the ideal final
  verifier accepts the prover itself with valid certificates (`IdealLaneCertified`) on an
  output with `P` is at most that number plus the probability that the extractor succeeds on
  the queries of `I` (`CoinExtracted`) on an output with `P`. The lift keeps the prover's
  output, so `P` ties the extraction to the output that was accepted.
* The number is below `2^−53`.

The extractor succeeds when it returns a run on the schedule or a collision of a fixed sponge,
so what is below `2^−53` is the failure of knowledge soundness or a collision of the fixed
sponges, and not the failure of knowledge soundness alone.

The extractor's two outcomes are not alike. A run on the schedule is a witness. A collision is
of the instance's own sponge, which is the fixed Poseidon2 sponge and not the sampled
permutation: the step circuits compute the state hash and the three digests by rows
(`idealStep_sound` takes `X.sponge = Duplex.v1`), so no instance whose state hash runs on the
sampled permutation has these step circuits. The probability of that outcome has no bound
over the permutation, and collision resistance of the fixed sponges is a separate assumption
(`OpenSecurity.two_slot_ideal_sponge_collision`). -/
def RDirectCloseIdealLaneKnowledgeFor {children : ℕ} {hK : children + 1 < 2 ^ 32}
    {params : List ℕ} {seed : List UInt8} {circuits : Slots (LaneStepCircuit Q 64 6 20 21 4)}
    {B : Block Q 4} {T : V1Tags} {Ms : CircuitKind → SideGadget}
    {lays : Slots (LaneLayoutC 21 (2 ^ 20) 64)} {words : Slots (List ℕ)}
    (L : ∀ kind, (rScheme children hK params seed circuits B T Ms lays words).Layout kind)
    (s : AccShape) : Prop :=
  let R := rScheme children hK params seed circuits B T Ms lays words
  let S := rAccSetupIdeal children hK params seed circuits B T Ms lays words params s
  ∀ (α : Type) (claimOf : α → R.DirectCloseIdealClaim (rSpot params))
    (prover : Restorer (PermQuery (RoK.Block (ZMod Q) 12 4)) (RoK.Block (ZMod Q) 12 4)
      S.game α) (m n : ℕ),
    prover.Asks m → prover.AtMost n → m + 2 * (n + 1) ≤ 2 ^ 64 →
    ∀ bound : CircuitKind → ℕ, (∀ kind, bound kind ≤ 2 ^ 49) →
      share (fun σ : Perm (RoK.Block (ZMod Q) 12 4) => PermQuery.answer σ)
          ((S.lift (prover.padTo n)).erase [])
          (R.IdealLaneExtractionFails (rSpot params) L rStepCode (rStepCorrector RField) bound
            Prod.snd (claimOf ∘ Prod.fst)) ≤
        n * (1 / 2 ^ 119) +
          ((rCoinError (bound .light) (bound .refresh)
            (m + 2 * (n + 1) + rCoinCalls 134 (bound .light) (bound .refresh)) : ℚ) : ℝ) ∧
      (∀ P : α → Prop,
        share (fun σ : Perm (RoK.Block (ZMod Q) 12 4) => PermQuery.answer σ) (prover.erase [])
            (fun σ _ y => R.IdealLaneCertified (rSpot params) bound Prod.snd
              (claimOf ∘ Prod.fst) σ y ∧ P y.1) ≤
          n * (1 / 2 ^ 119) +
            ((rCoinError (bound .light) (bound .refresh)
              (m + 2 * (n + 1) + rCoinCalls 134 (bound .light) (bound .refresh)) : ℚ) : ℝ) +
            share (fun σ : Perm (RoK.Block (ZMod Q) 12 4) => PermQuery.answer σ)
              ((S.lift (prover.padTo n)).erase [])
              (fun σ tr y => R.CoinExtracted (rSpot params) L rStepCode (rStepCorrector RField)
                bound Prod.snd (claimOf ∘ Prod.fst) σ tr y ∧ P y.1)) ∧
      (n : ℝ) * (1 / 2 ^ 119) +
          ((rCoinError (bound .light) (bound .refresh)
            (m + 2 * (n + 1) + rCoinCalls 134 (bound .light) (bound .refresh)) : ℚ) : ℝ) <
        1 / 2 ^ 53

set_option maxRecDepth 100000 in
theorem rDirectCloseIdealLaneKnowledge_of (L : ∀ kind, (𝐑).Layout kind)
    (sound : ∀ kind, (𝐑).StepSound kind (L kind) fun _ _ => True)
    (ranged : ∀ kind, (𝐑).StepRanged kind (L kind)) (s : AccShape) :
    RDirectCloseIdealLaneKnowledgeFor L s := by
  intro α claimOf prover m n asks atMost hn bound hb
  let S := rAccSetupIdeal children hK params seed circuits B T Ms lays words params s
  have hval : ∀ kind, Function.Injective ((𝐑).steps kind).val := fun _ => ZMod.val_injective Q
  have hlt : ∀ kind x, ((𝐑).steps kind).val x < Fintype.card (ZMod Q) := fun _ x => by
    rw [card_v1Field]
    exact ZMod.val_lt x
  have har : ∀ kind, ((𝐑).steps kind).acc.digest ≤ 12 := fun _ => by
    change 4 ≤ 12
    norm_num
  have hary : ∀ kind, 0 < ((𝐑).steps kind).acc.arity := fun _ => by
    change 0 < 3
    norm_num
  have rounds := Restorer.rounds_padTo atMost
  have hcalls : rCoinCalls 134 (bound .light) (bound .refresh) ≤
      rCoinCalls 134 (2 ^ 49) (2 ^ 49) := rCoinCalls_mono (hb .light) (hb .refresh)
  have ideal := fun (A : OracleComp (PermQuery (RoK.Block (ZMod Q) 12 4))
      (RoK.Block (ZMod Q) 12 4) ((𝐑).DirectCloseCoinIdealClaim (rSpot params)))
      (hA : A.QueryBound (m + 2 * (n + 1))) =>
    (rCoin_sound children hK params seed circuits B T Ms lays words params L sound ranged A hA
      hn bound hb).1
  have extraction := DirectCloseCoin.composed_extraction_ideal (lay := L) (C₀ := rStepCode)
    (ec := rStepCorrector RField) bound ideal S
    (rAccSetupIdeal_shape children hK params seed circuits B T Ms lays words params s)
    (rAccSetupIdeal_fits children hK params seed circuits B T Ms lays words s) hval hlt har
    hary claimOf (Restorer.asks_padTo asks n) rounds
  have certified (P : α → Prop) := DirectCloseCoin.composed_certified_ideal (lay := L)
    (C₀ := rStepCode) (ec := rStepCorrector RField) bound ideal S
    (rAccSetupIdeal_shape children hK params seed circuits B T Ms lays words params s)
    (rAccSetupIdeal_fits children hK params seed circuits B T Ms lays words s) hval hlt har
    hary claimOf P (Restorer.asks_padTo asks n) rounds
  simp only [Restorer.erase_padTo] at certified
  have small : rCoinError (bound .light) (bound .refresh)
      (m + 2 * (n + 1) + rCoinCalls 134 (bound .light) (bound .refresh)) < 1 / 2 ^ 54 :=
    lt_of_le_of_lt (rCoinError_mono (hb .light) (hb .refresh) (Nat.add_le_add hn hcalls))
      rCoinError_values.1
  have smallR : ((rCoinError (bound .light) (bound .refresh)
      (m + 2 * (n + 1) + rCoinCalls 134 (bound .light) (bound .refresh)) : ℚ) : ℝ) <
      1 / 2 ^ 54 := by
    have cast := (Rat.cast_lt (K := ℝ)).mpr small
    push_cast at cast
    exact cast
  have restorations : (n : ℝ) ≤ 2 ^ 63 := by
    have : n ≤ 2 ^ 63 := by omega
    exact_mod_cast this
  refine ⟨extraction, certified, ?_⟩
  have scaled : (n : ℝ) * (1 / 2 ^ 119) ≤ 2 ^ 63 * (1 / 2 ^ 119) :=
    mul_le_mul_of_nonneg_right restorations (by positivity)
  have value : (2 : ℝ) ^ 63 * (1 / 2 ^ 119) + 1 / 2 ^ 54 < 1 / 2 ^ 53 := by norm_num
  linarith

/-- The claim with the honest openings on any function at any elements keeps the last running
instance and each accumulator that the claim holds. -/
theorem routedCoinClaim_proof_on (O : RoK.Block (ZMod Q) 12 4 → RoK.Block (ZMod Q) 12 4)
    (l : CircuitKind → List (ZMod Q)) (claim : (𝐑).DirectCloseClaim (rSpot params))
    {p : DirectCloseProof (𝐑).types (𝐑).shape (SpotOpenings (𝐑).steps (rSpot params))}
    (proof : claim.proof = some p) :
    ∃ p', (routedClaim 𝐆 Ms lays words 𝐙 𝐒 Nat.one_pos
        (coinClaim 𝐆 Ms lays words 𝐙 𝐒 Nat.one_pos O l claim)).proof = some p' ∧
      p'.running = p.running ∧ ∀ kind, p.close.acc kind ≠ none → p'.close.acc kind ≠ none := by
  obtain ⟨n, z0, zn, held⟩ := claim
  obtain rfl : held = some p := proof
  exact ⟨_, rfl, rfl, fun kind present absent => present (Option.map_eq_none_iff.mp absent)⟩

/-- **The honest prover of one permutation is accepted on every permutation on which its
paths open.** Take a permutation `τ`, a claim that the clear final verifier accepts on `τ` and
that fits the shape on `τ` (`AccClaimFitsOn`), and certificates within the bound whose
statements open the export digests of the claim's last running instance. Some prover of
`(rAccSetupIdeal …).game` with its positions as data asks no query and has 72 restorations on
every path. On every permutation `σ` such that the honest paths on `τ` of the claim's
accumulators open on `σ` (`AccOpensOn`) and the compiled verifier accepts the certificates on
`σ`, queried forwards and backwards, with probability 1 the game accepts the prover on a
transcript whose paths hash on `σ`, with valid certificates on `σ` (`IdealLaneCertified`) for
the ideal claim `rHonestClaimOf` of its output, whose clear claim is the claim with the honest
openings on `τ` at the drawn elements. The prover is built with `τ` and does not depend on
`σ`. -/
theorem rAccSetupIdeal_honest_prover_on (s : AccShape) (τ : Perm (RoK.Block (ZMod Q) 12 4))
    (claim : (𝐑).DirectCloseClaim (rSpot params))
    {p : DirectCloseProof (𝐑).types (𝐑).shape (SpotOpenings (𝐑).steps (rSpot params))}
    (proof : claim.proof = some p)
    (accepts : (𝐑).DirectCloseAccepts (rSpot params) τ claim)
    (fits : AccClaimFitsOn 𝐆 Ms lays words 𝐙 𝐒 Nat.one_pos 64 s.hosted τ claim)
    (bound : CircuitKind → ℕ) (E : ∀ kind, List ((𝐑).Cert kind))
    (short : ∀ kind, (E kind).length ≤ bound kind)
    (opens : ∀ kind, chainDigest ((𝐑).expHash kind) ((E kind).map (𝐑).stmt) =
      p.running.2.exp.get kind) :
    ∃ prover : Restorer (PermQuery (RoK.Block (ZMod Q) 12 4)) (RoK.Block (ZMod Q) 12 4)
        (rAccSetupIdeal children hK params seed circuits B T Ms lays words params s).game
        (Option ((𝐑).CoinTranscript (rSpot params) (Fq2 Q 2))),
      prover.Rounds 72 ∧ prover.Asks 0 ∧ ∀ σ : Perm (RoK.Block (ZMod Q) 12 4),
        AccOpensOn 𝐆 Ms lays words 𝐙 𝐒 Nat.one_pos τ σ p.close →
        (∀ kind, ∀ C ∈ E kind, (𝐑).Verified σ kind C) →
        prob (PermQuery.answer σ) (prover.erase [])
          (fun _ y => (𝐑).IdealLaneCertified (rSpot params) bound Prod.snd
              (rHonestClaimOf children hK params seed circuits B T Ms lays words claim E ∘
                Prod.fst) σ y ∧
            ∃ t, y.1 = some t ∧ t.close.claim = routedClaim 𝐆 Ms lays words 𝐙 𝐒 Nat.one_pos
              (coinClaim 𝐆 Ms lays words 𝐙 𝐒 Nat.one_pos τ t.coins.lists claim)) = 1 := by
  have ensure := accSetupIdeal_complete 𝐆 Ms lays words 𝐙 𝐒 Nat.one_pos
    (rAccSizesIdeal children hK params seed circuits B T Ms lays words s)
    rfl (rCompiled_towerCoords _ _) (by norm_num) (rAcc_leaves_lt T) (rCompiled_accLeaves _ _)
    (fun _ => rfl)
    (fun kind => (rSharedLongest children hK params seed T circuits B Ms lays words kind).le)
    (algebraMap (ZMod Q) RField 2)
    (rCompactField children hK params seed T circuits B Ms lays words).1
    (rCompactField children hK params seed T circuits B Ms lays words).2.2
    rAccNodes_injective
    (fun P => rAccLaneIdeal_inside children hK params seed circuits B T Ms lays words P)
    (by norm_num) (by norm_num)
    (rSharedTerms children hK params seed T circuits B Ms lays words) (Ds := rSpot params)
    (hq := rSpot_queries params) τ claim proof accepts fits
  obtain ⟨prover, rounds, asks, sure⟩ :=
    (rAccSetupIdeal children hK params seed circuits B T Ms lays words params
      s).honest_prover_within (rounds := 33) (fun _ => le_rfl) _ ensure
  refine ⟨prover, rounds, asks, fun σ opened verified =>
    le_antisymm (Interaction.prob_le_one _ _ _) ?_⟩
  rw [← sure (PermQuery.answer σ)]
  refine Interaction.prob_mono _ _ ?_
  rintro _ ⟨a, result⟩ ⟨named, t, rfl, routed, -, -, -, -, hashed⟩
  refine ⟨⟨⟨t, named, rfl, fun p' held => ?_⟩, fun t' same => ?_⟩, t, rfl, routed⟩
  · obtain ⟨p'', same, running, -⟩ := routedCoinClaim_proof_on children hK params seed circuits
      B T Ms lays words τ t.coins.lists claim proof
    obtain rfl : p'' = p' := Option.some.inj (same.symm.trans (routed ▸ held))
    exact ⟨short, verified, fun kind => (opens kind).trans (by rw [running])⟩
  · obtain rfl : t = t' := Option.some.inj (Option.some.inj (named.symm.trans same))
    exact hashed σ opened

/-- **An honest state-restoration prover of the ideal lane's game past the first refresh, on
every permutation.** Take a permutation `σ`, a claim that the clear final verifier accepts on
`σ` and that fits the shape on `σ` (`AccClaimFitsOn`), and certificates within the bound that
the compiled verifier accepts on `σ` and whose statements open the export digests of the
claim's last running instance. Some prover of `(rAccSetupIdeal …).game` with its positions as
data asks no query and has 72 restorations on every path, and on `σ` queried forwards and
backwards, with probability 1, the game accepts it on a transcript whose paths hash on `σ`,
with valid certificates on `σ` (`IdealLaneCertified`) for the ideal claim `rHonestClaimOf` of
its output, whose clear claim is the claim with the honest openings on `σ` at the drawn
elements. The game is the same at every `σ`. The prover is built with `σ`. -/
theorem rAccSetupIdeal_honest_prover (s : AccShape) (σ : Perm (RoK.Block (ZMod Q) 12 4))
    (claim : (𝐑).DirectCloseClaim (rSpot params))
    {p : DirectCloseProof (𝐑).types (𝐑).shape (SpotOpenings (𝐑).steps (rSpot params))}
    (proof : claim.proof = some p)
    (accepts : (𝐑).DirectCloseAccepts (rSpot params) σ claim)
    (fits : AccClaimFitsOn 𝐆 Ms lays words 𝐙 𝐒 Nat.one_pos 64 s.hosted σ claim)
    (bound : CircuitKind → ℕ) (E : ∀ kind, List ((𝐑).Cert kind))
    (short : ∀ kind, (E kind).length ≤ bound kind)
    (verified : ∀ kind, ∀ C ∈ E kind, (𝐑).Verified σ kind C)
    (opens : ∀ kind, chainDigest ((𝐑).expHash kind) ((E kind).map (𝐑).stmt) =
      p.running.2.exp.get kind) :
    ∃ prover : Restorer (PermQuery (RoK.Block (ZMod Q) 12 4)) (RoK.Block (ZMod Q) 12 4)
        (rAccSetupIdeal children hK params seed circuits B T Ms lays words params s).game
        (Option ((𝐑).CoinTranscript (rSpot params) (Fq2 Q 2))),
      prover.Rounds 72 ∧ prover.Asks 0 ∧
        prob (PermQuery.answer σ) (prover.erase [])
          (fun _ y => (𝐑).IdealLaneCertified (rSpot params) bound Prod.snd
              (rHonestClaimOf children hK params seed circuits B T Ms lays words claim E ∘
                Prod.fst) σ y ∧
            ∃ t, y.1 = some t ∧ t.close.claim = routedClaim 𝐆 Ms lays words 𝐙 𝐒 Nat.one_pos
              (coinClaim 𝐆 Ms lays words 𝐙 𝐒 Nat.one_pos σ t.coins.lists claim)) = 1 := by
  obtain ⟨prover, rounds, asks, sure⟩ := rAccSetupIdeal_honest_prover_on children hK params seed
    circuits B T Ms lays words s σ claim proof accepts fits bound E short opens
  exact ⟨prover, rounds, asks, sure σ
    (accOpensOn_self 𝐆 Ms lays words 𝐙 𝐒 Nat.one_pos (rCompiled_accLeaves _ _) σ p.close
      (fits p proof).2.2) verified⟩

end Bound

/-- The statement of `V1RDirectCloseIdealLane` at a parameter list, a seed and any five
tags. -/
def V1RDirectCloseIdealLaneAt (params : List ℕ) (seed : List UInt8) (T : V1Tags) : Prop :=
  ∀ (circuits : Slots (LaneStepCircuit Q 64 6 20 21 4))
    (B : Block Q 4) (lays : Slots (LaneLayoutC 21 (2 ^ 20) 64))
    (words : Slots (List ℕ)) (s : AccShape), 120278 + B.rows.length ≤ 2 ^ 26 →
    RDirectCloseIdealLaneFor
      (rIdealLayout 9 nine_children params seed circuits B T lays words) s

theorem v1RDirectCloseIdealLaneAt (params : List ℕ) (seed : List UInt8) (T : V1Tags) :
    V1RDirectCloseIdealLaneAt params seed T := fun circuits B lays words s _ =>
  rDirectCloseIdealLane_of 9 nine_children params seed circuits B T _ lays words _
    (fun kind => rIdealStep_sound 9 nine_children params seed circuits B T lays words
      (rIdeal_refresh params seed circuits B T).2 (by norm_num) (by omega) kind)
    (rIdealStep_ranged 9 nine_children params seed circuits B T lays words) s

/-- **Every prover of the ideal lane's game past the first refresh, over a uniform
permutation, with 9 children.** At the deployed words and tags, the ideal step circuits of
`V1RDirectCloseSound`, the setup `rAccSetupIdeal` at those circuits' side gadgets, and a block
whose rows from row 120,278 end within `2^26`: `RDirectCloseIdealLaneFor` at the ideal
layouts.

For any state-restoration prover of the game with at most `m` queries and `n` restorations,
`m + 2 · (n + 1) ≤ 2^64`: over a uniform permutation, the game accepts the prover on a
transcript whose paths hash on the permutation, with valid certificates on it, for a claim with
no valid run of the application (`NoValidRun`), with probability at most `n / 2^119`, plus
`rCoinError`, which is below `2^−54`, plus the probability that the extractor returns a
collision of a fixed sponge on the lift's queries.

One setup, one game and one prover are in the one experiment. The collision term is not
bounded: the instance's sponge is the fixed Poseidon2 sponge. The step circuits are the ideal
ones, and the closing lane is the ideal one, whose final verifier checks the opened paths'
hashes in the clear and so is not the deployed verifier. -/
def V1RDirectCloseIdealLane : Prop :=
  AtDeployed V1RDirectCloseIdealLaneAt

theorem v1RDirectCloseIdealLane : V1RDirectCloseIdealLane := fun _ _ =>
  v1RDirectCloseIdealLaneAt _ _ _

/-- The statement of `V1RDirectCloseIdealLaneTen` at a parameter list, a seed and any five
tags. -/
def V1RDirectCloseIdealLaneTenAt (params : List ℕ) (seed : List UInt8) (T : V1Tags) : Prop :=
  ∀ (circuits : Slots (LaneStepCircuit Q 64 6 20 21 4))
    (B : Block Q 4) (lays : Slots (LaneLayoutC 21 (2 ^ 20) 64))
    (words : Slots (List ℕ)) (s : AccShape), 120278 + B.rows.length ≤ 2 ^ 26 →
    RDirectCloseIdealLaneFor
      (rIdealLayout 10 ten_children params seed circuits B T lays words) s

theorem v1RDirectCloseIdealLaneTenAt (params : List ℕ) (seed : List UInt8) (T : V1Tags) :
    V1RDirectCloseIdealLaneTenAt params seed T := fun circuits B lays words s _ =>
  rDirectCloseIdealLane_of 10 ten_children params seed circuits B T _ lays words _
    (fun kind => rIdealStep_sound 10 ten_children params seed circuits B T lays words
      (TwoSlotRIdealTen.rIdeal_refresh_ten params seed circuits B T).2 (by norm_num)
      (by omega) kind)
    (rIdealStep_ranged 10 ten_children params seed circuits B T lays words) s

/-- **The same with 10 children**, for a block whose rows from row 120,278 end within
`2^26`. -/
def V1RDirectCloseIdealLaneTen : Prop :=
  AtDeployed V1RDirectCloseIdealLaneTenAt

theorem v1RDirectCloseIdealLaneTen : V1RDirectCloseIdealLaneTen := fun _ _ =>
  v1RDirectCloseIdealLaneTenAt _ _ _

/-- The statement of `V1RDirectCloseIdealLaneKnowledge` at a parameter list, a seed and any
five tags. -/
def V1RDirectCloseIdealLaneKnowledgeAt (params : List ℕ) (seed : List UInt8) (T : V1Tags) :
    Prop :=
  ∀ (circuits : Slots (LaneStepCircuit Q 64 6 20 21 4))
    (B : Block Q 4) (lays : Slots (LaneLayoutC 21 (2 ^ 20) 64))
    (words : Slots (List ℕ)) (s : AccShape), 120278 + B.rows.length ≤ 2 ^ 26 →
    RDirectCloseIdealLaneKnowledgeFor
      (rIdealLayout 9 nine_children params seed circuits B T lays words) s

theorem v1RDirectCloseIdealLaneKnowledgeAt (params : List ℕ) (seed : List UInt8) (T : V1Tags) :
    V1RDirectCloseIdealLaneKnowledgeAt params seed T := fun circuits B lays words s _ =>
  rDirectCloseIdealLaneKnowledge_of 9 nine_children params seed circuits B T _ lays words _
    (fun kind => rIdealStep_sound 9 nine_children params seed circuits B T lays words
      (rIdeal_refresh params seed circuits B T).2 (by norm_num) (by omega) kind)
    (rIdealStep_ranged 9 nine_children params seed circuits B T lays words) s

/-- **Knowledge soundness, or a collision of the fixed sponges, of the ideal lane's game past
the first refresh, for every prover, over a uniform permutation, with 9 children: the
extractor returns neither with probability at most `n / 2^119 + rCoinError`, below `2^−53`.**
At the deployed words and tags, the ideal step circuits of `V1RDirectCloseSound`,
the setup `rAccSetupIdeal` at those circuits' side gadgets, and a block whose rows from row
120,278 end within `2^26`: `RDirectCloseIdealLaneKnowledgeFor` at the ideal layouts.

For any state-restoration prover of the game with at most `m` queries and `n` restorations,
`m + 2 · (n + 1) ≤ 2^64`: over a uniform permutation, the probability that the ideal final
verifier accepts the lift of the prover with valid certificates and the extractor returns
neither a run on the schedule from `z_0` to `z_n` nor a collision of one of the instance's
sponges is at most `n / 2^119 + rCoinError`, which is below `2^−53`. No term is left. So the
bound is on the failure of knowledge soundness or a collision of the fixed sponges: an
extractor that returns a collision counts as a success. For every property of the prover's
output, the prover is accepted on an output with it at most that number more often than the
extractor succeeds on the lift on an output with it.

A collision is of the fixed Poseidon2 sponge of the instance, which the step circuits compute
by rows, and is an outcome of the extractor that this bound does not exclude. The step
circuits are the ideal ones, and the closing lane is the ideal one, whose final verifier
checks the opened paths' hashes in the clear and so is not the deployed verifier. -/
def V1RDirectCloseIdealLaneKnowledge : Prop :=
  AtDeployed V1RDirectCloseIdealLaneKnowledgeAt

theorem v1RDirectCloseIdealLaneKnowledge : V1RDirectCloseIdealLaneKnowledge := fun _ _ =>
  v1RDirectCloseIdealLaneKnowledgeAt _ _ _

/-- The statement of `V1RDirectCloseIdealLaneKnowledgeTen` at a parameter list, a seed and any
five tags. -/
def V1RDirectCloseIdealLaneKnowledgeTenAt (params : List ℕ) (seed : List UInt8) (T : V1Tags) :
    Prop :=
  ∀ (circuits : Slots (LaneStepCircuit Q 64 6 20 21 4))
    (B : Block Q 4) (lays : Slots (LaneLayoutC 21 (2 ^ 20) 64))
    (words : Slots (List ℕ)) (s : AccShape), 120278 + B.rows.length ≤ 2 ^ 26 →
    RDirectCloseIdealLaneKnowledgeFor
      (rIdealLayout 10 ten_children params seed circuits B T lays words) s

theorem v1RDirectCloseIdealLaneKnowledgeTenAt (params : List ℕ) (seed : List UInt8)
    (T : V1Tags) : V1RDirectCloseIdealLaneKnowledgeTenAt params seed T :=
  fun circuits B lays words s _ =>
    rDirectCloseIdealLaneKnowledge_of 10 ten_children params seed circuits B T _ lays words _
      (fun kind => rIdealStep_sound 10 ten_children params seed circuits B T lays words
        (TwoSlotRIdealTen.rIdeal_refresh_ten params seed circuits B T).2 (by norm_num)
        (by omega) kind)
      (rIdealStep_ranged 10 ten_children params seed circuits B T lays words) s

/-- **The same with 10 children**, for a block whose rows from row 120,278 end within
`2^26`. -/
def V1RDirectCloseIdealLaneKnowledgeTen : Prop :=
  AtDeployed V1RDirectCloseIdealLaneKnowledgeTenAt

theorem v1RDirectCloseIdealLaneKnowledgeTen : V1RDirectCloseIdealLaneKnowledgeTen := fun _ _ =>
  v1RDirectCloseIdealLaneKnowledgeTenAt _ _ _

/-! ## The honest prover at the bound's own game and instance, on every permutation -/

section Honest

variable (children : ℕ) (hK : children + 1 < 2 ^ 32) (params : List ℕ) (seed : List UInt8)
  (circuits : Slots (LaneStepCircuit Q 64 6 20 21 4)) (B : Block Q 4) (T : V1Tags)
  (lays : Slots (LaneLayoutC 21 (2 ^ 20) 64)) (words : Slots (List ℕ))

/-- **The ideal lane's game past the first refresh accepts an honest state-restoration prover
with valid certificates, on every permutation**, at the ideal step circuits' side gadgets, for
the run `ωs` on the schedule from `z0`, a shape and a bound on the exported certificates. For
every permutation `σ` there are an output type, a map from outputs to ideal claims, a prover of
`(rAccSetupIdeal …).game` with its positions as data, and a number `m` of queries such that the
prover has 72 restorations on every path, asks at most `m` queries, `m + 2 · 73 ≤ 2^64`, and
with probability 1 over the coins, on `σ` queried forwards and backwards,

* the game accepts the prover on a transcript whose paths hash on `σ`, with valid certificates
  on `σ` (`IdealLaneCertified`) at the bound;
* the ideal claim of its output is of the run: its step count is the run's length, from `z0`
  to the run's last state, and its certificates are the honest prover's `rDirectExportsAt` on
  `σ` and the lattice layouts `lat`;
* that claim has a final proof, which holds an accumulator of the light kind when the run
  has at least 66 steps and one of the refresh kind when it has more than 4,290.

The game does not depend on `σ`. The prover does: it is built with the hashes on `σ`. -/
def IdealLaneHonestCertified
    (lat : ∀ kind, (rSteps children hK params seed circuits B T
      (rIdealSides children params seed circuits B T) lays words).Layout kind)
    (z0 : (rSteps children hK params seed circuits B T
      (rIdealSides children params seed circuits B T) lays words).shape.State)
    (ωs : List (rSteps children hK params seed circuits B T
      (rIdealSides children params seed circuits B T) lays words).shape.Witness)
    (s : AccShape) (bound : CircuitKind → ℕ) : Prop :=
  let R := rScheme children hK params seed circuits B T
    (rIdealSides children params seed circuits B T) lays words
  let S := rAccSetupIdeal children hK params seed circuits B T
    (rIdealSides children params seed circuits B T) lays words params s
  ∀ σ : Perm (RoK.Block (ZMod Q) 12 4),
    ∃ (α : Type) (claimOf : α → R.DirectCloseIdealClaim (rSpot params))
      (prover : Restorer (PermQuery (RoK.Block (ZMod Q) 12 4)) (RoK.Block (ZMod Q) 12 4)
        S.game α) (m : ℕ),
      prover.Rounds 72 ∧ prover.Asks m ∧ m + 2 * 73 ≤ 2 ^ 64 ∧
        prob (PermQuery.answer σ) (prover.erase [])
          (fun _ y => R.IdealLaneCertified (rSpot params) bound Prod.snd (claimOf ∘ Prod.fst)
              σ y ∧
            (claimOf y.1).1.steps = ωs.length ∧ (claimOf y.1).1.z0 = z0 ∧
            (claimOf y.1).1.zn = ωs.foldl R.scheme.step z0 ∧
            (claimOf y.1).2 = rDirectExportsAt children hK params seed circuits B T lays words
              σ lat z0 ωs ∧
            ∃ p, (claimOf y.1).1.proof = some p ∧
              (66 ≤ ωs.length → p.close.acc .light ≠ none) ∧
              (4290 < ωs.length → p.close.acc .refresh ≠ none)) = 1

/-- **What the honest claim of a run has on a permutation `σ`, at the ideal side gadgets**: a
final proof, acceptance by the clear final verifier on `σ`, the fit to the shape on `σ`
(`AccClaimFitsOn`), certificates `rDirectExportsAt` within the bound that the compiled verifier
accepts on `σ` and whose statements open the export digests, an accumulator of the light kind
when the run has at least 66 steps and one of the refresh kind when it has more than 4,290. -/
theorem rDirectIdeal_honest_claim
    (fitsK : limit children Params.TwoSlot.cap ≤ digitRange children) {rows fin : ℕ}
    (hrows : (rRows (rFolds children hK params seed circuits B .refresh)
      (rTags children params seed circuits B T)
      (rIdealSides children params seed circuits B T .refresh)).length = rows)
    (hend : rEnd (rFolds children hK params seed circuits B .refresh)
      (rTags children params seed circuits B T)
      (rIdealSides children params seed circuits B T .refresh) = fin)
    (rest : RRestFits rows fin) (spans : List Span)
    (fits : RStepFits (4 + 4 + 120270) 126071 B spans)
    (lat : ∀ kind, (rSteps children hK params seed circuits B T
      (rIdealSides children params seed circuits B T)
      (rSpanLays 126071 (1 + 4 + 4 + fin) spans) words).Layout kind)
    (z0 : (rSteps children hK params seed circuits B T
      (rIdealSides children params seed circuits B T)
      (rSpanLays 126071 (1 + 4 + 4 + fin) spans) words).shape.State)
    (ω : (rSteps children hK params seed circuits B T
      (rIdealSides children params seed circuits B T)
      (rSpanLays 126071 (1 + 4 + 4 + fin) spans) words).shape.Witness)
    (ωs : List (rSteps children hK params seed circuits B T
      (rIdealSides children params seed circuits B T)
      (rSpanLays 126071 (1 + 4 + 4 + fin) spans) words).shape.Witness)
    (valid : (rScheme children hK params seed circuits B T
      (rIdealSides children params seed circuits B T)
      (rSpanLays 126071 (1 + 4 + 4 + fin) spans) words).ScheduledRun base z0 (ω :: ωs))
    (short : (ω :: ωs).length < Q) (s : AccShape) (hosted : 1 ≤ s.hosted)
    (early : s.hosted = 1 → (ω :: ωs).length ≤ 4290) (bound : CircuitKind → ℕ)
    (hbound : ∀ kind, refreshCount 64 kind ((ω :: ωs).length - 1) ≤ bound kind)
    (σ : Perm (RoK.Block (ZMod Q) 12 4)) :
    let R := rScheme children hK params seed circuits B T
      (rIdealSides children params seed circuits B T)
      (rSpanLays 126071 (1 + 4 + 4 + fin) spans) words
    let claim : R.DirectCloseClaim (rSpot params) := ⟨(ω :: ωs).length, z0,
      (ω :: ωs).foldl R.scheme.step z0, rProveDirectIdealAt children hK params seed circuits B T
        (rSpanLays 126071 (1 + 4 + 4 + fin) spans) words params σ lat z0 (ω :: ωs)⟩
    let E := rDirectExportsAt children hK params seed circuits B T
      (rSpanLays 126071 (1 + 4 + 4 + fin) spans) words σ lat z0 (ω :: ωs)
    ∃ p, claim.proof = some p ∧ R.DirectCloseAccepts (rSpot params) σ claim ∧
      AccClaimFitsOn (rFolds children hK params seed circuits B)
        (rIdealSides children params seed circuits B T)
        (rSpanLays 126071 (1 + 4 + 4 + fin) spans) words (rVerifierStep T)
        (rSystems children hK params seed circuits B T
          (rIdealSides children params seed circuits B T)
          (rSpanLays 126071 (1 + 4 + 4 + fin) spans) words)
        Nat.one_pos 64 s.hosted σ claim ∧
      (∀ kind, (E kind).length ≤ bound kind) ∧ (∀ kind, ∀ C ∈ E kind, R.Verified σ kind C) ∧
      (∀ kind, chainDigest (R.expHash kind) ((E kind).map R.stmt) =
        p.running.2.exp.get kind) ∧
      (66 ≤ (ω :: ωs).length → p.close.acc .light ≠ none) ∧
      (4290 < (ω :: ωs).length → p.close.acc .refresh ≠ none) := by
  intro R claim E
  have ideal := (rDirectIdealComplete_at children hK params seed circuits B T words params
    fitsK hrows hend rest spans fits σ lat z0 (ω :: ωs) valid short bound hbound).1
  obtain ⟨p, proof, pending, rooted, absent, -, -, light, refresh⟩ :=
    rScheme_directAccWith children hK params seed circuits B T _
      (rSpanLays 126071 (1 + 4 + 4 + fin) spans) words params fitsK σ lat _ _
      (fun kind C inp out binds within kindOf _ exported =>
        rIdealStep_complete_with children hK params seed circuits B T hrows hend rest spans
          words fits kind C inp out binds within kindOf (fun _ => trivial) exported)
      (rBaseCert_verified children hK params seed circuits B T _
        (rSpanLays 126071 (1 + 4 + 4 + fin) spans) words σ)
      z0 ω ωs valid short
  rw [← rProveDirectIdealAt] at proof
  have held : claim.proof = some p := proof
  obtain ⟨accepts, certs⟩ := (R.directCloseIdealAccepts_iff σ bound _ claim).mp ideal
  obtain ⟨within, verified, opens⟩ := certs p held
  have only : ∀ kind, ¬kindIndex kind < s.hosted → p.close.acc kind = none := fun kind far => by
    cases kind
    · exact absurd hosted far
    · exact absent (early (le_antisymm (Nat.not_lt.mp far) hosted))
  exact ⟨p, held, accepts, fun p' eq => by
    obtain rfl : p = p' := Option.some.inj (held.symm.trans eq)
    exact ⟨pending, only, rooted⟩, within, verified, opens, light, refresh⟩

/-- **The honest prover of a run past its first refresh is accepted by the ideal lane's game
on every permutation, at the ideal side gadgets**: at any number of children whose honest
bound fits its digits, on the span layouts after the ideal refresh circuit's `rows` rows and
`fin` columns, when that circuit holds the rest block, for every block that fits the light
circuit with its spans, every run on the schedule of `1 ≤ n < q` steps, every shape that hosts
the run's accumulators and every bound that is at least each kind's number of refresh folds. -/
theorem rAccSetupIdeal_honest_ideal
    (fitsK : limit children Params.TwoSlot.cap ≤ digitRange children) {rows fin : ℕ}
    (hrows : (rRows (rFolds children hK params seed circuits B .refresh)
      (rTags children params seed circuits B T)
      (rIdealSides children params seed circuits B T .refresh)).length = rows)
    (hend : rEnd (rFolds children hK params seed circuits B .refresh)
      (rTags children params seed circuits B T)
      (rIdealSides children params seed circuits B T .refresh) = fin)
    (rest : RRestFits rows fin) (spans : List Span)
    (fits : RStepFits (4 + 4 + 120270) 126071 B spans)
    (lat : ∀ kind, (rSteps children hK params seed circuits B T
      (rIdealSides children params seed circuits B T)
      (rSpanLays 126071 (1 + 4 + 4 + fin) spans) words).Layout kind)
    (z0 : (rSteps children hK params seed circuits B T
      (rIdealSides children params seed circuits B T)
      (rSpanLays 126071 (1 + 4 + 4 + fin) spans) words).shape.State)
    (ω : (rSteps children hK params seed circuits B T
      (rIdealSides children params seed circuits B T)
      (rSpanLays 126071 (1 + 4 + 4 + fin) spans) words).shape.Witness)
    (ωs : List (rSteps children hK params seed circuits B T
      (rIdealSides children params seed circuits B T)
      (rSpanLays 126071 (1 + 4 + 4 + fin) spans) words).shape.Witness)
    (valid : (rScheme children hK params seed circuits B T
      (rIdealSides children params seed circuits B T)
      (rSpanLays 126071 (1 + 4 + 4 + fin) spans) words).ScheduledRun base z0 (ω :: ωs))
    (short : (ω :: ωs).length < Q) (s : AccShape) (hosted : 1 ≤ s.hosted)
    (early : s.hosted = 1 → (ω :: ωs).length ≤ 4290) (bound : CircuitKind → ℕ)
    (hbound : ∀ kind, refreshCount 64 kind ((ω :: ωs).length - 1) ≤ bound kind) :
    IdealLaneHonestCertified children hK params seed circuits B T
      (rSpanLays 126071 (1 + 4 + 4 + fin) spans) words lat z0 (ω :: ωs) s bound := by
  unfold IdealLaneHonestCertified
  intro R S σ
  obtain ⟨p, held, accepts, fitsClaim, within, verified, opens, light, refresh⟩ :=
    rDirectIdeal_honest_claim children hK params seed circuits B T words fitsK hrows hend rest
      spans fits lat z0 ω ωs valid short s hosted early bound hbound σ
  let claim : R.DirectCloseClaim (rSpot params) := ⟨(ω :: ωs).length, z0,
    (ω :: ωs).foldl R.scheme.step z0, rProveDirectIdealAt children hK params seed circuits B T
      (rSpanLays 126071 (1 + 4 + 4 + fin) spans) words params σ lat z0 (ω :: ωs)⟩
  obtain ⟨prover, rounds, asks, sure⟩ := rAccSetupIdeal_honest_prover children hK params seed
    circuits B T (rIdealSides children params seed circuits B T)
    (rSpanLays 126071 (1 + 4 + 4 + fin) spans) words s σ claim held accepts fitsClaim bound
    (rDirectExportsAt children hK params seed circuits B T
      (rSpanLays 126071 (1 + 4 + 4 + fin) spans) words σ lat z0 (ω :: ωs))
    within verified opens
  refine ⟨_, rHonestClaimOf children hK params seed circuits B T
      (rIdealSides children params seed circuits B T)
      (rSpanLays 126071 (1 + 4 + 4 + fin) spans) words claim
      (rDirectExportsAt children hK params seed circuits B T
        (rSpanLays 126071 (1 + 4 + 4 + fin) spans) words σ lat z0 (ω :: ωs)),
    prover, 0, rounds, asks, by norm_num, le_antisymm (Interaction.prob_le_one _ _ _) ?_⟩
  rw [← sure]
  refine Interaction.prob_mono _ _ ?_
  rintro _ ⟨a, result⟩ ⟨certified, t, rfl, routed⟩
  obtain ⟨p', same, -, present⟩ := routedCoinClaim_proof_on children hK params seed circuits B T
    (rIdealSides children params seed circuits B T)
    (rSpanLays 126071 (1 + 4 + 4 + fin) spans) words σ t.coins.lists claim held
  have named : (rHonestClaimOf children hK params seed circuits B T
      (rIdealSides children params seed circuits B T)
      (rSpanLays 126071 (1 + 4 + 4 + fin) spans) words claim
      (rDirectExportsAt children hK params seed circuits B T
        (rSpanLays 126071 (1 + 4 + 4 + fin) spans) words σ lat z0 (ω :: ωs))
      (some t)).1 = _ := routed
  refine ⟨certified, ?_, ?_, ?_, rfl, p', ?_, fun long => present _ (light long),
    fun long => present _ (refresh long)⟩
  · exact congrArg (·.steps) named
  · exact congrArg (·.z0) named
  · exact congrArg (·.zn) named
  · exact (congrArg (·.proof) named).trans same

end Honest

/-- The statement of `V1RDirectCloseIdealLaneHonest` at a parameter list, a seed and any five
tags. -/
def V1RDirectCloseIdealLaneHonestAt (params : List ℕ) (seed : List UInt8) (T : V1Tags) :
    Prop :=
  ∀ (circuits : Slots (LaneStepCircuit Q 64 6 20 21 4))
    (B : Block Q 4) (spans : List Span) (words : Slots (List ℕ)),
    RStepFits 120278 126071 B spans →
    let X := rSteps 9 nine_children params seed circuits B T
      (rIdealSides 9 params seed circuits B T) (rIdealLays spans) words
    let R := rScheme 9 nine_children params seed circuits B T
      (rIdealSides 9 params seed circuits B T) (rIdealLays spans) words
    ∀ (lat : ∀ kind, X.Layout kind) (z0 : X.shape.State) (ω : X.shape.Witness)
      (ωs : List X.shape.Witness), R.ScheduledRun base z0 (ω :: ωs) → (ω :: ωs).length < Q →
      ∀ s : AccShape, 1 ≤ s.hosted → (s.hosted = 1 → (ω :: ωs).length ≤ 4290) →
      ∀ bound : CircuitKind → ℕ,
        (∀ kind, refreshCount 64 kind ((ω :: ωs).length - 1) ≤ bound kind) →
        RDirectCloseIdealLaneFor
            (rIdealLayout 9 nine_children params seed circuits B T (rIdealLays spans) words) s ∧
          IdealLaneHonestCertified 9 nine_children params seed circuits B T (rIdealLays spans)
            words lat z0 (ω :: ωs) s bound

theorem v1RDirectCloseIdealLaneHonestAt (params : List ℕ) (seed : List UInt8) (T : V1Tags) :
    V1RDirectCloseIdealLaneHonestAt params seed T :=
  fun circuits B spans words fits lat z0 ω ωs valid short s hosted early bound hbound =>
    ⟨v1RDirectCloseIdealLaneAt params seed T circuits B _ words s fits.1,
      rAccSetupIdeal_honest_ideal 9 nine_children params seed circuits B T words
        Params.TwoSlot.fits_nine (rIdeal_refresh params seed circuits B T).2
        (rIdeal_refresh params seed circuits B T).1 rIdealRestFits spans fits lat z0 ω ωs valid
        short s hosted early bound hbound⟩

/-- **The bound for every prover over a uniform permutation, and an honest prover that the
same game accepts on every permutation, at one instance, with 9 children.** At the deployed
words and tags, the ideal step circuits of `V1RDirectCloseSound`, the setup `rAccSetupIdeal` at
those circuits' side gadgets, a block that fits the light circuit with its spans from row
120,278 and column 126,071, a run on the schedule of `1 ≤ n < q` steps, whose refresh steps
rest, a shape of the register that hosts the run's accumulators (the light kind's alone for a
run of at most 4,290 steps, or both) and a bound that is at least each kind's number of refresh
folds:

* `RDirectCloseIdealLaneFor` holds at the ideal layouts on those span layouts: the bound over
  a uniform permutation for every state-restoration prover of the game;
* `IdealLaneHonestCertified`: on every permutation `σ`, some prover of that same game, with 72
  restorations and no query, is accepted with probability 1 on a transcript whose paths hash
  on `σ`, with valid certificates on `σ`, for the claim of the run, whose final proof holds the
  accumulators of a run past its first refresh.

So the game is not degenerate at any permutation, and the event of the bound without
`NoValidRun` has probability 1 at each `σ` for a prover within the bound's hypotheses. The
honest prover is one for each `σ` and holds that permutation's hashes as data. It is not one
prover for the uniform experiment: that prover computes the hashes by queries, and it is
`V1RDirectCloseIdealLaneWitness` in `tests/V1R/TwoSlotRDirectCloseIdealLaneWitness.lean`. -/
def V1RDirectCloseIdealLaneHonest : Prop :=
  AtDeployed V1RDirectCloseIdealLaneHonestAt

theorem v1RDirectCloseIdealLaneHonest : V1RDirectCloseIdealLaneHonest := fun _ _ =>
  v1RDirectCloseIdealLaneHonestAt _ _ _

/-- The statement of `V1RDirectCloseIdealLaneHonestTen` at a parameter list, a seed and any
five tags. -/
def V1RDirectCloseIdealLaneHonestTenAt (params : List ℕ) (seed : List UInt8) (T : V1Tags) :
    Prop :=
  ∀ (circuits : Slots (LaneStepCircuit Q 64 6 20 21 4))
    (B : Block Q 4) (spans : List Span) (words : Slots (List ℕ)),
    RStepFits 120278 126071 B spans →
    let X := rSteps 10 ten_children params seed circuits B T
      (rIdealSides 10 params seed circuits B T) (rIdealLaysTen spans) words
    let R := rScheme 10 ten_children params seed circuits B T
      (rIdealSides 10 params seed circuits B T) (rIdealLaysTen spans) words
    ∀ (lat : ∀ kind, X.Layout kind) (z0 : X.shape.State) (ω : X.shape.Witness)
      (ωs : List X.shape.Witness), R.ScheduledRun base z0 (ω :: ωs) → (ω :: ωs).length < Q →
      ∀ s : AccShape, 1 ≤ s.hosted → (s.hosted = 1 → (ω :: ωs).length ≤ 4290) →
      ∀ bound : CircuitKind → ℕ,
        (∀ kind, refreshCount 64 kind ((ω :: ωs).length - 1) ≤ bound kind) →
        RDirectCloseIdealLaneFor
            (rIdealLayout 10 ten_children params seed circuits B T (rIdealLaysTen spans)
              words) s ∧
          IdealLaneHonestCertified 10 ten_children params seed circuits B T
            (rIdealLaysTen spans) words lat z0 (ω :: ωs) s bound

theorem v1RDirectCloseIdealLaneHonestTenAt (params : List ℕ) (seed : List UInt8)
    (T : V1Tags) : V1RDirectCloseIdealLaneHonestTenAt params seed T :=
  fun circuits B spans words fits lat z0 ω ωs valid short s hosted early bound hbound =>
    ⟨v1RDirectCloseIdealLaneTenAt params seed T circuits B _ words s fits.1,
      rAccSetupIdeal_honest_ideal 10 ten_children params seed circuits B T words
        Params.TwoSlot.fits_ten (rIdeal_refresh_ten params seed circuits B T).2
        (rIdeal_refresh_ten params seed circuits B T).1 rIdealRestFits_ten spans fits lat z0 ω
        ωs valid short s hosted early bound hbound⟩

/-- **The same with 10 children**, for a block that fits the light circuit from row 120,278 and
column 126,071. -/
def V1RDirectCloseIdealLaneHonestTen : Prop :=
  AtDeployed V1RDirectCloseIdealLaneHonestTenAt

theorem v1RDirectCloseIdealLaneHonestTen : V1RDirectCloseIdealLaneHonestTen := fun _ _ =>
  v1RDirectCloseIdealLaneHonestTenAt _ _ _

end ProtogaLattice.Tests.TwoSlotRDirectCloseIdealLane

#audit_axioms ProtogaLattice.Tests.TwoSlotRDirectCloseIdealLane.rAccSizesIdeal
#audit_axioms ProtogaLattice.Tests.TwoSlotRDirectCloseIdealLane.rAccLaneIdeal_inside
#audit_axioms ProtogaLattice.Tests.TwoSlotRDirectCloseIdealLane.rAccSetupIdeal_sizes
#audit_axioms ProtogaLattice.Tests.TwoSlotRDirectCloseIdealLane.rAccSetupIdeal_fits
#audit_axioms ProtogaLattice.Tests.TwoSlotRDirectCloseIdealLane.rAccSetupIdeal_shape
#audit_axioms ProtogaLattice.Tests.TwoSlotRDirectCloseIdealLane.rAccSetupIdeal_lossless
#audit_axioms ProtogaLattice.Tests.TwoSlotRDirectCloseIdealLane.rDirectCloseIdealLane_of
#audit_axioms ProtogaLattice.Tests.TwoSlotRDirectCloseIdealLane.routedCoinClaim_proof_on
#audit_axioms ProtogaLattice.Tests.TwoSlotRDirectCloseIdealLane.rAccSetupIdeal_honest_prover_on
#audit_axioms ProtogaLattice.Tests.TwoSlotRDirectCloseIdealLane.rAccSetupIdeal_honest_prover
#audit_axioms ProtogaLattice.Tests.TwoSlotRDirectCloseIdealLane.v1RDirectCloseIdealLaneAt
#audit_axioms ProtogaLattice.Tests.TwoSlotRDirectCloseIdealLane.v1RDirectCloseIdealLane
#audit_axioms ProtogaLattice.Tests.TwoSlotRDirectCloseIdealLane.v1RDirectCloseIdealLaneTenAt
#audit_axioms ProtogaLattice.Tests.TwoSlotRDirectCloseIdealLane.v1RDirectCloseIdealLaneTen
#audit_axioms ProtogaLattice.Tests.TwoSlotRDirectCloseIdealLane.rDirectIdeal_honest_claim
#audit_axioms ProtogaLattice.Tests.TwoSlotRDirectCloseIdealLane.rAccSetupIdeal_honest_ideal
#audit_axioms ProtogaLattice.Tests.TwoSlotRDirectCloseIdealLane.v1RDirectCloseIdealLaneHonestAt
#audit_axioms ProtogaLattice.Tests.TwoSlotRDirectCloseIdealLane.v1RDirectCloseIdealLaneHonest
#audit_axioms ProtogaLattice.Tests.TwoSlotRDirectCloseIdealLane.v1RDirectCloseIdealLaneHonestTenAt
#audit_axioms ProtogaLattice.Tests.TwoSlotRDirectCloseIdealLane.v1RDirectCloseIdealLaneHonestTen
#audit_axioms ProtogaLattice.Tests.TwoSlotRDirectCloseIdealLane.rDirectCloseIdealLaneKnowledge_of
#audit_axioms ProtogaLattice.Tests.TwoSlotRDirectCloseIdealLane.v1RDirectCloseIdealLaneKnowledgeAt
#audit_axioms ProtogaLattice.Tests.TwoSlotRDirectCloseIdealLane.v1RDirectCloseIdealLaneKnowledge
#audit_axioms ProtogaLattice.Tests.TwoSlotRDirectCloseIdealLane.v1RDirectCloseIdealLaneKnowledgeTenAt
#audit_axioms ProtogaLattice.Tests.TwoSlotRDirectCloseIdealLane.v1RDirectCloseIdealLaneKnowledgeTen
