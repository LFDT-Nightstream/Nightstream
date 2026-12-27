import ProtogaLattice.Proofs.IVC.Scheme.DirectCloseRegister.AccHonestClaim
import ProtogaLattice.Proofs.IVC.Scheme.DirectCloseRegister.AccHonestRun
import tests.V1R.TwoSlotRDirectCloseAccSetup
import tests.V1R.TwoSlotRDirectCloseHonest
import tests.Meta.AxiomAudit

/-!
# Variant R at its sizes: the setup past the first refresh accepts an accepted claim

Decision record: `paper/decisions/DR-045-direct-close-compression.md`, section 12.

`tests/V1R/TwoSlotRDirectCloseAccSetup.lean` constructs the setup `rAccSetup` for a run past
its first refresh and proves that its game accepts a table with six properties. Here the table
is built from a clear claim: the game accepts every claim that the clear final verifier
accepts on Poseidon2, whose accumulators are of the hosted kinds and have as roots the
commitments to the codewords of their messages. The honest prover's final proof of any run is
such a claim. No table is among the hypotheses.

* `rAccNodes_injective`: the first `2^21` powers of the generator are distinct.
* `rCoinClaim`, `rRoutedCoinClaim`: the claim with the honest openings at drawn elements, and
  the same with each step's witness as its slot reads it.
* `RAccAccepted`: **what the accepted transcript holds**: its clear claim, the declared words,
  the relaxed final predicate at the drawn elements, and the spot check.
* `rAccSetup_complete`: **completeness at a shape.**
* `RDirectCloseAccSetupComplete`, `V1RDirectCloseAccSetupComplete`,
  `V1RDirectCloseAccSetupCompleteTen`: **every claim that the clear final verifier accepts on
  Poseidon2, with rooted accumulators of the hosted kinds, the game accepts with probability
  1**, with 9 and 10 children, at every shape.
* `rScheme_directAccWith`: the honest final proof of any run has at most 64 pending steps a
  kind, rooted accumulators, steps as their slots read them, no accumulator of the refresh
  kind up to 4,290 steps, one of the light kind from 66 steps and one of the refresh kind from
  4,291 steps.
* `AccAcceptsRun`, `rAccSetup_honest`: **the game accepts the honest prover of a run on
  Poseidon2.**
* `V1RDirectCloseAccSetupHonest`, `V1RDirectCloseAccSetupHonestTen`: the same at the deployed
  instance, with 9 and 10 children.
* `V1RDirectCloseAccSetupNonVacuous`, `V1RDirectCloseAccSetupNonVacuousTen`: **the register
  past the first refresh is cleared**: valid runs of every length below `q` exist that the
  game accepts, with the accumulators present.
-/

namespace ProtogaLattice.Tests.TwoSlotRDirectCloseAccHonest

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

attribute [local instance] fact_nonSquare_v1 fact_towerNonSquare_v1 fact_five_lt_v1
attribute [local instance high] neZero_64
local notation "Q" => Params.v1Modulus

/-- **The first `2^21` powers of the generator `2` are distinct** in the step's field. -/
theorem rAccNodes_injective :
    Function.Injective fun j : Fin (2 ^ 21) => (algebraMap (ZMod Q) RField 2) ^ j.val := by
  intro i j same
  have mapped : algebraMap (ZMod Q) RField ((2 : ZMod Q) ^ i.val) =
      algebraMap (ZMod Q) RField ((2 : ZMod Q) ^ j.val) := by
    rw [map_pow, map_pow]
    exact same
  have wide : (2 : ℕ) ^ 21 ≤ 2 ^ 25 := Nat.pow_le_pow_right (by norm_num) (by norm_num)
  have lifted := rStepPoints_injective (a₁ := ⟨i.val, i.isLt.trans_le wide⟩)
    (a₂ := ⟨j.val, j.isLt.trans_le wide⟩) ((algebraMap (ZMod Q) RField).injective mapped)
  exact Fin.ext (Fin.mk.inj lifted)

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

/-- **A clear claim with each accumulator's honest opening on Poseidon2 at the positions that
the elements `l` name**, at variant R's sizes: `coinClaim`. The step count, both states, the
last running instance, the steps and each accumulator's instance and message are the
claim's. -/
noncomputable def rCoinClaim (l : CircuitKind → List (ZMod Q))
    (claim : (𝐑).DirectCloseClaim (rSpot tags)) : (𝐑).DirectCloseClaim (rSpot tags) :=
  coinClaim 𝐆 Ms lays words 𝐙 𝐒 Nat.one_pos (Duplex.poseidonZ Q) l claim

/-- **The same with each step's witness as its slot reads it**: `routedClaim` of
`rCoinClaim`. -/
noncomputable def rRoutedCoinClaim (l : CircuitKind → List (ZMod Q))
    (claim : (𝐑).DirectCloseClaim (rSpot tags)) : (𝐑).DirectCloseClaim (rSpot tags) :=
  routedClaim 𝐆 Ms lays words 𝐙 𝐒 Nat.one_pos
    (rCoinClaim children hK params seed circuits B T Ms lays words tags l claim)

/-- **What an accepted transcript of the game past the first refresh holds**: its clear claim
is `target` at the drawn elements, the first message declared the words `word`, the clear
claim has the relaxed final predicate at the drawn elements on Poseidon2, and the transcript
is spot-checked. -/
def RAccAccepted
    (target : (CircuitKind → List (ZMod Q)) → (𝐑).DirectCloseClaim (rSpot tags))
    (word : CircuitKind → (Fin 25 → Bool) → RField)
    (t : (𝐑).CoinTranscript (rSpot tags) (Fq2 Q 2)) : Prop :=
  t.close.claim = target t.coins.lists ∧ t.word = word ∧
    (𝐑).DirectCloseRelaxed (rSpot tags) (Duplex.poseidonZ Q) t.coins.lists t.close.claim ∧
    SpotChecked t

/-- **The game past the first refresh accepts, with probability 1, a claim that the clear
final verifier accepts on Poseidon2 and that fits the shape** (`AccClaimFits`), on a transcript
whose clear claim is `rRoutedCoinClaim` of the claim at the drawn elements and whose declared
words are the codewords of the accumulators' messages. No table is assumed. -/
theorem rAccSetup_complete (s : AccShape) (claim : (𝐑).DirectCloseClaim (rSpot tags))
    {p : DirectCloseProof (𝐑).types (𝐑).shape (SpotOpenings (𝐑).steps (rSpot tags))}
    (proof : claim.proof = some p)
    (accepts : (𝐑).DirectCloseAccepts (rSpot tags) (Duplex.poseidonZ Q) claim)
    (fits : AccClaimFits 𝐆 Ms lays words 𝐙 𝐒 Nat.one_pos 64 s.hosted claim) :
    prob (ensuring fun res => ∃ t, res = some t ∧
          RAccAccepted children hK params seed circuits B T Ms lays words tags
            (fun l => rRoutedCoinClaim children hK params seed circuits B T Ms lays words tags l
              claim)
            (accWords 𝐆 Ms lays words 𝐙 𝐒 Nat.one_pos p.close) t)
        (rAccSetup children hK params seed circuits B T Ms lays words tags s).game
        (fun res => ∃ t, res = some t ∧
          RAccAccepted children hK params seed circuits B T Ms lays words tags
            (fun l => rRoutedCoinClaim children hK params seed circuits B T Ms lays words tags l
              claim)
            (accWords 𝐆 Ms lays words 𝐙 𝐒 Nat.one_pos p.close) t) = 1 :=
  accSetup_complete 𝐆 Ms lays words 𝐙 𝐒 Nat.one_pos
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
    (rSharedTerms children hK params seed T circuits B Ms lays words) claim proof accepts fits

/-- **The game on the constructed setup past the first refresh accepts what the clear final
verifier accepts**, at `children` children. At a parameter list, a seed and five tags, take
any circuits, block, side gadgets, lane layouts and lane words, and a shape of the register.
Take a clear claim with a final proof `p` such that

* the clear final verifier `DirectCloseAccepts` accepts the claim on Poseidon2;
* the final proof holds an accumulator of a hosted kind alone: of the light kind at
  `oneAccumulatorShape`, of either kind at `bothAccumulatorsShape`;
* each accumulator's root is the commitment on Poseidon2 to the codeword of its opening's
  message.

Then the game of `rAccSetup` accepts with probability 1, under the strategy `ensuring`, a
transcript such that (`RAccAccepted`)

* its clear claim is `rRoutedCoinClaim` of the claim at the drawn elements: the claim's step
  count, states, last running instance, public inputs, accumulator instances and messages,
  with each accumulator's honest paths at the drawn positions and each step's witness as its
  slot reads it;
* the first message declared the codewords of the accumulators' messages;
* the clear claim has the relaxed final predicate at the drawn elements;
* the transcript is spot-checked.

And `rRoutedCoinClaim` is `rCoinClaim` when each pending step and the last step is as its slot
reads it.

The prover's first message is the statement with each accumulator's instance, message and the
coefficients of the message's interpolant, and the codeword. Its main message is the claim's
depths and the table `accHonestMain` at the drawn positions. No table is among the hypotheses.
The claim's own paths, at the positions of the clear decider's sponge, are not read: the game
draws the positions, and the prover opens the true codeword there. -/
def RDirectCloseAccSetupComplete (children : ℕ) (hK : children + 1 < 2 ^ 32) (params : List ℕ)
    (seed : List UInt8) (T : V1Tags) : Prop :=
  ∀ (circuits : Slots (LaneStepCircuit Q 64 6 20 21 4)) (B : Block Q 4)
    (Ms : CircuitKind → SideGadget) (lays : Slots (LaneLayoutC 21 (2 ^ 20) 64))
    (words : Slots (List ℕ)) (s : AccShape),
    let R := rScheme children hK params seed circuits B T Ms lays words
    let S := rAccSetup children hK params seed circuits B T Ms lays words params s
    ∀ (claim : R.DirectCloseClaim (rSpot params))
      (p : DirectCloseProof R.types R.shape (SpotOpenings R.steps (rSpot params))),
      claim.proof = some p → R.DirectCloseAccepts (rSpot params) (Duplex.poseidonZ Q) claim →
      (∀ kind, ¬kindIndex kind < s.hosted → p.close.acc kind = none) →
      (∀ kind inst opening, p.close.acc kind = some (inst, opening) →
        inst.root = treeCommit (R.steps kind).acc (Duplex.poseidonZ Q) (R.steps kind).accHeight
          (R.steps kind).coords ((R.steps kind).step.code.encode opening.msg)) →
      prob (ensuring fun res => ∃ t, res = some t ∧
            RAccAccepted children hK params seed circuits B T Ms lays words params
              (fun l => rRoutedCoinClaim children hK params seed circuits B T Ms lays words params l claim)
              (accWords (rFolds children hK params seed circuits B) Ms lays words
                (rVerifierStep T) (rSystems children hK params seed circuits B T Ms lays words)
                Nat.one_pos p.close) t) S.game
          (fun res => ∃ t, res = some t ∧
            RAccAccepted children hK params seed circuits B T Ms lays words params
              (fun l => rRoutedCoinClaim children hK params seed circuits B T Ms lays words params l claim)
              (accWords (rFolds children hK params seed circuits B) Ms lays words
                (rVerifierStep T) (rSystems children hK params seed circuits B T Ms lays words)
                Nat.one_pos p.close) t) = 1 ∧
        ((∀ kind, (p.close.pending kind).map routedStep = p.close.pending kind) →
          routedStep p.close.last = p.close.last →
          ∀ l, rRoutedCoinClaim children hK params seed circuits B T Ms lays words params l claim =
            rCoinClaim children hK params seed circuits B T Ms lays words params l claim)

theorem rDirectCloseAccSetupComplete_of (T : V1Tags) :
    RDirectCloseAccSetupComplete children hK params seed T := by
  intro circuits B Ms lays words s R S claim p proof accepts hosted rooted
  have held : ∀ p', claim.proof = some p' → p' = p := fun _ eq =>
    Option.some.inj (eq.symm.trans proof)
  have fits : AccClaimFits (rFolds children hK params seed circuits B) Ms lays words
      (rVerifierStep T) (rSystems children hK params seed circuits B T Ms lays words) Nat.one_pos 64 s.hosted claim := fun p' eq => by
    obtain rfl := held p' eq
    exact ⟨((R.directCloseAccepts_iff (Duplex.poseidonZ Q) claim).mp accepts).2 _ eq |>.2,
      hosted, rooted⟩
  refine ⟨rAccSetup_complete children hK params seed circuits B T Ms lays words params s claim proof accepts fits,
    fun pending last l => routedClaim_coinClaim _ _ _ _ _ _ _ _ l claim fun p' eq => ?_⟩
  obtain rfl := held p' eq
  exact ⟨pending, last⟩

/-! ## The honest prover of a run past its first refresh -/

set_option maxRecDepth 100000 in
/-- **The honest final proof of any run, at variant R's sizes**: it has at most 64 pending
steps a kind, each accumulator's root the commitment on `O` to the codeword of its opening's
message, no accumulator of the refresh kind in a run of at most 4,290 steps, every step as its
slot reads it, an accumulator of the light kind in a run of at least 66 steps and one of the
refresh kind in a run of more than 4,290 steps. The hypotheses are those of
`rScheme_directRunWith`. -/
theorem rScheme_directAccWith (fits : limit children Params.TwoSlot.cap ≤ digitRange children)
    (O : Block (ZMod Q) 12 4 → Block (ZMod Q) 12 4) (lat : ∀ kind, (𝐗).Layout kind)
    (lay : (∀ k, (𝐑).Cert k) → ∀ kind, (𝐑).Layout kind) (D : ∀ k, (𝐑).Cert k)
    (hlay : ∀ kind, (𝐑).StepCompleteWith kind (fun C => lay C kind) ((𝐑).Verified O))
    (hD : ∀ k, (𝐑).Verified O k (D k))
    (z0 : (𝐗).shape.State) (ω : (𝐗).shape.Witness) (ωs : List (𝐗).shape.Witness)
    (valid : (𝐑).scheme.ValidRun z0 (ω :: ωs)) (short : (ω :: ωs).length < Q) :
    ∃ p, (𝐑).proveDirectWith (rSpot tags) ((𝐗).prover lat) ((𝐑).honestCertifier O rStepCode)
        lay D O z0 (ω :: ωs) = some p ∧
      (∀ kind, (p.close.pending kind).length ≤ 64) ∧
      (∀ kind inst opening, p.close.acc kind = some (inst, opening) →
        inst.root = treeCommit ((𝐑).steps kind).acc O ((𝐑).steps kind).accHeight
          ((𝐑).steps kind).coords (((𝐑).steps kind).step.code.encode opening.msg)) ∧
      ((ω :: ωs).length ≤ 4290 → p.close.acc .refresh = none) ∧
      (∀ kind, (p.close.pending kind).map routedStep = p.close.pending kind) ∧
      routedStep p.close.last = p.close.last ∧
      (66 ≤ (ω :: ωs).length → p.close.acc .light ≠ none) ∧
      (4290 < (ω :: ωs).length → p.close.acc .refresh ≠ none) := by
  have hq : Q ≤ 2 ^ 64 := by norm_num [Params.v1Modulus]
  have h5 : 5 ≤ Q := by norm_num [Params.v1Modulus]
  have hC : ∀ x ∈ negaChallenges Q 64 2, x ∈ Params.nega64ChallengeSet.C := fun x hx => by
    rw [Params.nega64ChallengeSet_C]
    exact hx
  have hT : Params.nega64ChallengeSet.T * ((𝐗).b - 1) ≤ Params.TwoSlot.expansion := by
    rw [Params.nega64ChallengeSet_T]
    exact le_refl 128
  exact (𝐑).directAcc_explicit (Ds := rSpot tags) O hq h5 le_rfl (le_refl 2)
    Params.nega64ChallengeSet hC hT le_rfl fits lat lay D hlay hD
    (rSteps_compiles children hK params seed circuits B T Ms lays words) rStepCode
    (fun _ => rfl)
    (fun kind => (rSystems_degree children hK params seed circuits B T Ms lays words kind).2)
    (fun kind => rNodes_injective _ (rKindTags T kind))
    (fun kind => rCompiled_freshLeaves _ (rKindTags T kind))
    (fun kind => rCompiled_accLeaves _ (rKindTags T kind)) (fun _ => rfl) z0 ω ωs valid short

/-- **The game on the constructed setup past the first refresh accepts the honest prover of a
run**: with the deployed side gadgets, at a shape, on Poseidon2, for the claim of the run `ωs`
from `z0` with the final proof `rProveDirectAt`,

* the clear final verifier `DirectCloseAccepts` accepts the claim;
* the final proof holds an accumulator of a hosted kind alone, one of the light kind when the
  run has at least 66 steps and one of the refresh kind when it has more than 4,290;
* the game of `rAccSetup` accepts with probability 1, under the strategy `ensuring`, a
  transcript whose clear claim is the claim with the honest openings at the drawn elements
  (`rCoinClaim`), whose declared words are the codewords of the accumulators' messages, whose
  clear claim has the relaxed final predicate at the drawn elements, and that is spot-checked
  (`RAccAccepted`). -/
def AccAcceptsRun
    (lat : ∀ kind, (rSteps children hK params seed circuits B T
      (rSideGadgets children params seed circuits B T) lays words).Layout kind)
    (z0 : (rSteps children hK params seed circuits B T
      (rSideGadgets children params seed circuits B T) lays words).shape.State)
    (ωs : List (rSteps children hK params seed circuits B T
      (rSideGadgets children params seed circuits B T) lays words).shape.Witness)
    (s : AccShape) : Prop :=
  let R := rScheme children hK params seed circuits B T
    (rSideGadgets children params seed circuits B T) lays words
  let S := rAccSetup children hK params seed circuits B T
    (rSideGadgets children params seed circuits B T) lays words tags s
  let claim : R.DirectCloseClaim (rSpot tags) := ⟨ωs.length, z0, ωs.foldl R.scheme.step z0,
    rProveDirectAt children hK params seed circuits B T lays words tags lat z0 ωs⟩
  R.DirectCloseAccepts (rSpot tags) (Duplex.poseidonZ Q) claim ∧
    ∃ p, claim.proof = some p ∧
      (∀ kind, ¬kindIndex kind < s.hosted → p.close.acc kind = none) ∧
      (66 ≤ ωs.length → p.close.acc .light ≠ none) ∧
      (4290 < ωs.length → p.close.acc .refresh ≠ none) ∧
      prob (ensuring fun res => ∃ t, res = some t ∧
            RAccAccepted children hK params seed circuits B T
              (rSideGadgets children params seed circuits B T) lays words tags
              (fun l => rCoinClaim children hK params seed circuits B T
                (rSideGadgets children params seed circuits B T) lays words tags l claim)
              (accWords (rFolds children hK params seed circuits B)
                (rSideGadgets children params seed circuits B T) lays words (rVerifierStep T)
                (rSystems children hK params seed circuits B T
                  (rSideGadgets children params seed circuits B T) lays words)
                Nat.one_pos p.close) t) S.game
          (fun res => ∃ t, res = some t ∧
            RAccAccepted children hK params seed circuits B T
              (rSideGadgets children params seed circuits B T) lays words tags
              (fun l => rCoinClaim children hK params seed circuits B T
                (rSideGadgets children params seed circuits B T) lays words tags l claim)
              (accWords (rFolds children hK params seed circuits B)
                (rSideGadgets children params seed circuits B T) lays words (rVerifierStep T)
                (rSystems children hK params seed circuits B T
                  (rSideGadgets children params seed circuits B T) lays words)
                Nat.one_pos p.close) t) = 1

/-- **The game past the first refresh accepts the honest prover of a run, on Poseidon2**: at
any number of children whose honest bound fits its digits, on the span layouts after the
refresh circuit's `rows` rows and `fin` columns, for every block that fits there with its
spans, every valid run of `1 ≤ n < q` steps and every shape that hosts an accumulator: the
shape of the light kind's accumulator alone for `n ≤ 4290`, and the shape of both for every
`n`. -/
theorem rAccSetup_honest (fitsK : limit children Params.TwoSlot.cap ≤ digitRange children)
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
    (short : (ω :: ωs).length < Q) (s : AccShape) (hosted : 1 ≤ s.hosted)
    (early : s.hosted = 1 → (ω :: ωs).length ≤ 4290) :
    AccAcceptsRun children hK params seed circuits B T
      (rSpanLays 126071 (1 + 4 + 4 + fin) spans) words tags lat z0 (ω :: ωs) s := by
  have accepts := rDirectComplete_at children hK params seed circuits B T words tags fitsK
    hrows hend hle hfin spans fits lat z0 (ω :: ωs) valid short
  obtain ⟨p, proof, pending, rooted, absent, same, last, light, refresh⟩ :=
    rScheme_directAccWith children hK params seed circuits B T _
      (rSpanLays 126071 (1 + 4 + 4 + fin) spans) words tags fitsK (Duplex.poseidonZ Q) lat _ _
      (rDeployed_complete_with children hK params seed circuits B T hrows hend hle hfin spans
        words fits)
      (rBaseCert_verified children hK params seed circuits B T _
        (rSpanLays 126071 (1 + 4 + 4 + fin) spans) words (Duplex.poseidonZ Q))
      z0 ω ωs valid short
  have held : ∀ p', some p = some p' → p' = p := fun _ eq => (Option.some.inj eq).symm
  rw [← rProveDirectAt] at proof
  unfold AccAcceptsRun
  intro R S claim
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
      Nat.one_pos 64 s.hosted claim := fun p' eq => by
    obtain rfl := held p' (proof.symm.trans eq)
    exact ⟨pending, only, rooted⟩
  have routed : (fun l => rRoutedCoinClaim children hK params seed circuits B T
      (rSideGadgets children params seed circuits B T)
      (rSpanLays 126071 (1 + 4 + 4 + fin) spans) words tags l claim) =
      fun l => rCoinClaim children hK params seed circuits B T
        (rSideGadgets children params seed circuits B T)
        (rSpanLays 126071 (1 + 4 + 4 + fin) spans) words tags l claim :=
    funext fun l => routedClaim_coinClaim _ _ _ _ _ _ _ _ l claim fun p' eq => by
      obtain rfl := held p' (proof.symm.trans eq)
      exact ⟨same, last⟩
  have complete := rAccSetup_complete children hK params seed circuits B T
    (rSideGadgets children params seed circuits B T)
    (rSpanLays 126071 (1 + 4 + 4 + fin) spans) words tags s claim proof accepts fitsClaim
  rw [routed] at complete
  exact ⟨accepts, p, proof, only, light, refresh, complete⟩

end Scheme

/-- **The game on the constructed setup past the first refresh accepts what the clear final
verifier accepts, with 9 children**: `RDirectCloseAccSetupComplete` at the deployed words and
tags, at every shape, on Poseidon2. -/
def V1RDirectCloseAccSetupComplete : Prop :=
  AtDeployed (RDirectCloseAccSetupComplete 9 nine_children)

theorem v1RDirectCloseAccSetupComplete : V1RDirectCloseAccSetupComplete := fun _ _ =>
  rDirectCloseAccSetupComplete_of 9 nine_children _ _ _

/-- **The same with 10 children.** -/
def V1RDirectCloseAccSetupCompleteTen : Prop :=
  AtDeployed (RDirectCloseAccSetupComplete 10 ten_children)

theorem v1RDirectCloseAccSetupCompleteTen : V1RDirectCloseAccSetupCompleteTen := fun _ _ =>
  rDirectCloseAccSetupComplete_of 10 ten_children _ _ _

/-- The statement of `V1RDirectCloseAccSetupHonest` at a parameter list, a seed and any
five tags. -/
def V1RDirectCloseAccSetupHonestAt (params : List ℕ) (seed : List UInt8) (T : V1Tags) :
    Prop :=
  ∀ (circuits : Slots (LaneStepCircuit Q 64 6 20 21 4))
    (B : Block Q 4) (spans : List Span) (words : Slots (List ℕ)),
    RStepFits 1374051 1445848 B spans →
    let X := rSteps 9 nine_children params seed circuits B T
      (rSideGadgets 9 params seed circuits B T) (rLays spans) words
    let R := rScheme 9 nine_children params seed circuits B T
      (rSideGadgets 9 params seed circuits B T) (rLays spans) words
    ∀ (lat : ∀ kind, X.Layout kind) (z0 : X.shape.State) (ω : X.shape.Witness)
      (ωs : List X.shape.Witness), R.scheme.ValidRun z0 (ω :: ωs) → (ω :: ωs).length < Q →
      ∀ s : AccShape, 1 ≤ s.hosted → (s.hosted = 1 → (ω :: ωs).length ≤ 4290) →
        AccAcceptsRun 9 nine_children params seed circuits B T (rLays spans) words params
          lat z0 (ω :: ωs) s

theorem v1RDirectCloseAccSetupHonestAt (params : List ℕ) (seed : List UInt8)
    (T : V1Tags) : V1RDirectCloseAccSetupHonestAt params seed T :=
  fun circuits B spans words fits lat z0 ω ωs valid short s hosted early =>
    rAccSetup_honest 9 nine_children params seed circuits B T words params
      Params.TwoSlot.fits_nine (rDeployed_refresh params seed circuits B T).2
      (rDeployed_refresh params seed circuits B T).1 (by norm_num) (by norm_num) spans fits
      lat z0 ω ωs valid short s hosted early

/-- The statement of `V1RDirectCloseAccSetupNonVacuous` at a parameter list, a seed and
any five tags. -/
def V1RDirectCloseAccSetupNonVacuousAt (params : List ℕ) (seed : List UInt8)
    (T : V1Tags) : Prop :=
  RStepFits 1374051 1445848 chainApp.block chainApp.block.fields ∧
    ∀ (circuits : Slots (LaneStepCircuit Q 64 6 20 21 4))
      (words : Slots (List ℕ)) (n : ℕ), 0 < n → n < Q →
      let X := rSteps 9 nine_children params seed circuits chainApp.block T
        (rSideGadgets 9 params seed circuits chainApp.block T)
        (rLays chainApp.block.fields) words
      let R := rScheme 9 nine_children params seed circuits chainApp.block T
        (rSideGadgets 9 params seed circuits chainApp.block T)
        (rLays chainApp.block.fields) words
      ∃ (z0 : X.shape.State) (ωs : List X.shape.Witness),
        ωs.length = n ∧ R.scheme.ValidRun z0 ωs ∧
          ∀ (lat : ∀ kind, X.Layout kind) (s : AccShape), 1 ≤ s.hosted →
            (s.hosted = 1 → n ≤ 4290) →
            AccAcceptsRun 9 nine_children params seed circuits chainApp.block T
              (rLays chainApp.block.fields) words params lat z0 ωs s

theorem v1RDirectCloseAccSetupNonVacuousAt (params : List ℕ) (seed : List UInt8)
    (T : V1Tags) : V1RDirectCloseAccSetupNonVacuousAt params seed T := by
  refine ⟨rStepFits_chain.1, fun circuits words n positive short => ?_⟩
  intro X R
  obtain ⟨ωs, length, run⟩ := exists_validRun R.scheme chainApp.witness
    (fun z => (chainApp.block_complete z).1) n fun _ => 0
  refine ⟨fun _ => 0, ωs, length, run, fun lat s hosted early => ?_⟩
  rcases ωs with _ | ⟨ω, ωs⟩
  · exact absurd length (by simp only [List.length_nil]; omega)
  · exact v1RDirectCloseAccSetupHonestAt params seed T circuits chainApp.block
      chainApp.block.fields words rStepFits_chain.1 lat _ ω ωs run (length ▸ short) s hosted
      (fun one => length ▸ early one)

/-- **The game on the constructed setup past the first refresh accepts the honest prover of a
run, with 9 children, on Poseidon2.** The step circuits are the deployed ones of
`V1RDirectCloseComplete`. Take any base list and seed, at the deployed words and tags, a block
that fits with its spans from row 1,374,051 and column 1,445,848, a valid run of `1 ≤ n < q`
steps and a shape of the register that hosts an accumulator: `oneAccumulatorShape` for
`n ≤ 4290`, `bothAccumulatorsShape` for every `n`. For the claim with the final proof
`rProveDirectAt` of the run (`AccAcceptsRun`):

* the clear final verifier `DirectCloseAccepts` accepts it on Poseidon2;
* the game of `rAccSetup` accepts with probability 1 a transcript whose clear claim is the
  claim with the honest openings at the drawn elements, whose declared words are the codewords
  of the accumulators' messages, that has the relaxed final predicate there and is
  spot-checked.

Nothing is asked of the run but that it is valid and shorter than `q`. A run of at most 4,290
steps has no accumulator of the refresh kind (`honest_one_hosted`), the honest accumulators'
roots are the commitments to the codewords of their messages (`honest_rooted`), and the honest
witnesses are as their slots read them. No table is among the hypotheses. A run of at most 65
steps has no accumulator, and `V1RDirectCloseSetupHonest` reads it on a smaller register. The
lattice prover's layouts `lat` are an argument. -/
def V1RDirectCloseAccSetupHonest : Prop :=
  AtDeployed V1RDirectCloseAccSetupHonestAt

theorem v1RDirectCloseAccSetupHonest : V1RDirectCloseAccSetupHonest := fun _ _ =>
  v1RDirectCloseAccSetupHonestAt _ _ _

/-- **The register past the first refresh is cleared, and the game's verifier accepts**:
`V1RDirectCloseAccSetupHonest` is not empty. The reference block fits on its `field` spans,
and for every base list, seed, circuits and lane words, at the deployed words and tags, and
every `1 ≤ n < q`, there are an initial state and witnesses of a valid run of `n` steps of the
reference application `chainApp` such that, on every choice of lattice layouts and at every
shape that hosts the run's accumulators, the clear final verifier accepts the honest claim on
Poseidon2 and the game accepts with probability 1. From 66 steps the final proof holds an
accumulator of the light kind and from 4,291 steps one of the refresh kind, so the closing
lane's openings and the linear claims on the accumulators' tables are exercised. So the bound
of `V1RDirectCloseAccSetup` is on a verifier that accepts. -/
def V1RDirectCloseAccSetupNonVacuous : Prop :=
  AtDeployed V1RDirectCloseAccSetupNonVacuousAt

theorem v1RDirectCloseAccSetupNonVacuous : V1RDirectCloseAccSetupNonVacuous := fun _ _ =>
  v1RDirectCloseAccSetupNonVacuousAt _ _ _

/-- The statement of `V1RDirectCloseAccSetupHonestTen` at a parameter list, a seed and any
five tags. -/
def V1RDirectCloseAccSetupHonestTenAt (params : List ℕ) (seed : List UInt8) (T : V1Tags) :
    Prop :=
  ∀ (circuits : Slots (LaneStepCircuit Q 64 6 20 21 4))
    (B : Block Q 4) (spans : List Span) (words : Slots (List ℕ)),
    RStepFits 1392643 1465654 B spans →
    let X := rSteps 10 ten_children params seed circuits B T
      (rSideGadgets 10 params seed circuits B T) (rLaysTen spans) words
    let R := rScheme 10 ten_children params seed circuits B T
      (rSideGadgets 10 params seed circuits B T) (rLaysTen spans) words
    ∀ (lat : ∀ kind, X.Layout kind) (z0 : X.shape.State) (ω : X.shape.Witness)
      (ωs : List X.shape.Witness), R.scheme.ValidRun z0 (ω :: ωs) → (ω :: ωs).length < Q →
      ∀ s : AccShape, 1 ≤ s.hosted → (s.hosted = 1 → (ω :: ωs).length ≤ 4290) →
        AccAcceptsRun 10 ten_children params seed circuits B T (rLaysTen spans) words params
          lat z0 (ω :: ωs) s

theorem v1RDirectCloseAccSetupHonestTenAt (params : List ℕ) (seed : List UInt8)
    (T : V1Tags) : V1RDirectCloseAccSetupHonestTenAt params seed T :=
  fun circuits B spans words fits lat z0 ω ωs valid short s hosted early =>
    rAccSetup_honest 10 ten_children params seed circuits B T words params
      Params.TwoSlot.fits_ten (rDeployed_refresh_ten params seed circuits B T).2
      (rDeployed_refresh_ten params seed circuits B T).1 (by norm_num) (by norm_num) spans fits
      lat z0 ω ωs valid short s hosted early

/-- The statement of `V1RDirectCloseAccSetupNonVacuousTen` at a parameter list, a seed and
any five tags. -/
def V1RDirectCloseAccSetupNonVacuousTenAt (params : List ℕ) (seed : List UInt8)
    (T : V1Tags) : Prop :=
  RStepFits 1392643 1465654 chainApp.block chainApp.block.fields ∧
    ∀ (circuits : Slots (LaneStepCircuit Q 64 6 20 21 4))
      (words : Slots (List ℕ)) (n : ℕ), 0 < n → n < Q →
      let X := rSteps 10 ten_children params seed circuits chainApp.block T
        (rSideGadgets 10 params seed circuits chainApp.block T)
        (rLaysTen chainApp.block.fields) words
      let R := rScheme 10 ten_children params seed circuits chainApp.block T
        (rSideGadgets 10 params seed circuits chainApp.block T)
        (rLaysTen chainApp.block.fields) words
      ∃ (z0 : X.shape.State) (ωs : List X.shape.Witness),
        ωs.length = n ∧ R.scheme.ValidRun z0 ωs ∧
          ∀ (lat : ∀ kind, X.Layout kind) (s : AccShape), 1 ≤ s.hosted →
            (s.hosted = 1 → n ≤ 4290) →
            AccAcceptsRun 10 ten_children params seed circuits chainApp.block T
              (rLaysTen chainApp.block.fields) words params lat z0 ωs s

theorem v1RDirectCloseAccSetupNonVacuousTenAt (params : List ℕ) (seed : List UInt8)
    (T : V1Tags) : V1RDirectCloseAccSetupNonVacuousTenAt params seed T := by
  refine ⟨rStepFits_chain_ten.1, fun circuits words n positive short => ?_⟩
  intro X R
  obtain ⟨ωs, length, run⟩ := exists_validRun R.scheme chainApp.witness
    (fun z => (chainApp.block_complete z).1) n fun _ => 0
  refine ⟨fun _ => 0, ωs, length, run, fun lat s hosted early => ?_⟩
  rcases ωs with _ | ⟨ω, ωs⟩
  · exact absurd length (by simp only [List.length_nil]; omega)
  · exact v1RDirectCloseAccSetupHonestTenAt params seed T circuits chainApp.block
      chainApp.block.fields words rStepFits_chain_ten.1 lat _ ω ωs run (length ▸ short) s hosted
      (fun one => length ▸ early one)

/-- **The same with 10 children**, for a block that fits from row 1,392,643 and column
1,465,654. -/
def V1RDirectCloseAccSetupHonestTen : Prop :=
  AtDeployed V1RDirectCloseAccSetupHonestTenAt

theorem v1RDirectCloseAccSetupHonestTen : V1RDirectCloseAccSetupHonestTen := fun _ _ =>
  v1RDirectCloseAccSetupHonestTenAt _ _ _

/-- **The same with 10 children.** -/
def V1RDirectCloseAccSetupNonVacuousTen : Prop :=
  AtDeployed V1RDirectCloseAccSetupNonVacuousTenAt

theorem v1RDirectCloseAccSetupNonVacuousTen : V1RDirectCloseAccSetupNonVacuousTen := fun _ _ =>
  v1RDirectCloseAccSetupNonVacuousTenAt _ _ _

end ProtogaLattice.Tests.TwoSlotRDirectCloseAccHonest

#audit_axioms ProtogaLattice.Tests.TwoSlotRDirectCloseAccHonest.rAccNodes_injective
#audit_axioms ProtogaLattice.Tests.TwoSlotRDirectCloseAccHonest.rAccSetup_complete
#audit_axioms ProtogaLattice.Tests.TwoSlotRDirectCloseAccHonest.rDirectCloseAccSetupComplete_of
#audit_axioms ProtogaLattice.Tests.TwoSlotRDirectCloseAccHonest.rScheme_directAccWith
#audit_axioms ProtogaLattice.Tests.TwoSlotRDirectCloseAccHonest.rAccSetup_honest
#audit_axioms ProtogaLattice.Tests.TwoSlotRDirectCloseAccHonest.v1RDirectCloseAccSetupComplete
#audit_axioms ProtogaLattice.Tests.TwoSlotRDirectCloseAccHonest.v1RDirectCloseAccSetupCompleteTen
#audit_axioms ProtogaLattice.Tests.TwoSlotRDirectCloseAccHonest.v1RDirectCloseAccSetupHonestAt
#audit_axioms ProtogaLattice.Tests.TwoSlotRDirectCloseAccHonest.v1RDirectCloseAccSetupNonVacuousAt
#audit_axioms ProtogaLattice.Tests.TwoSlotRDirectCloseAccHonest.v1RDirectCloseAccSetupHonest
#audit_axioms ProtogaLattice.Tests.TwoSlotRDirectCloseAccHonest.v1RDirectCloseAccSetupNonVacuous
#audit_axioms ProtogaLattice.Tests.TwoSlotRDirectCloseAccHonest.v1RDirectCloseAccSetupHonestTenAt
#audit_axioms ProtogaLattice.Tests.TwoSlotRDirectCloseAccHonest.v1RDirectCloseAccSetupNonVacuousTenAt
#audit_axioms ProtogaLattice.Tests.TwoSlotRDirectCloseAccHonest.v1RDirectCloseAccSetupHonestTen
#audit_axioms ProtogaLattice.Tests.TwoSlotRDirectCloseAccHonest.v1RDirectCloseAccSetupNonVacuousTen
