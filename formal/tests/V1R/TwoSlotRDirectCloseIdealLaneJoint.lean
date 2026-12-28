import ProtogaLattice.Proofs.IVC.Scheme.TwoSlotRDirectCloseCoinIdealJoint
import tests.V1R.TwoSlotRDirectCloseIdealLane
import tests.Meta.AxiomAudit

/-!
# Variant R at its sizes: the ideal lane's bound on the lift alone

Decision record: `paper/decisions/DR-048-ideal-closing-lane.md`.

`RDirectCloseIdealLaneKnowledgeFor` has a bound on `IdealLaneExtractionFails` for the lift of a
prover and a comparison of the prover with its lift. This file states what the first and the
number give on the lift alone, in one experiment.

* `RDirectCloseIdealLaneJointFor`, `rDirectCloseIdealLaneJoint_of`: **on the lift of every
  prover, the ideal final verifier accepts with valid certificates and the extractor returns
  neither a run nor a collision of a fixed sponge with probability below `2^−53`.**
* `V1RDirectCloseIdealLaneJoint`, `V1RDirectCloseIdealLaneJointTen`: at the ideal step
  circuits with 9 and 10 children.
* `RDirectCloseIdealLaneExtractsFor`, `rDirectCloseIdealLaneExtracts_of`,
  `V1RDirectCloseIdealLaneExtracts`: **a prover that is accepted with probability 1 over the
  permutation has a lift on which the extractor succeeds with probability above `1 − 2^−53`.**
  It is conditional: no prover accepted with probability 1 over the permutation is exhibited.
  `Restorer.exists_prover_of_computes` builds one from a value that counted queries compute
  and a family of provers indexed by it, and the family is not built.

It is knowledge soundness or a collision of the fixed sponges: the extractor succeeds when it
returns either, and no theorem bounds the second.
-/

namespace ProtogaLattice.Tests.TwoSlotRDirectCloseIdealLaneJoint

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

/-- **On the lift of every prover of the ideal lane's game, accepted with valid certificates
and neither a run nor a collision of a fixed sponge extracted: below `2^−53`.** For variant R
at its sizes with 134 positions a kind, the layouts `L`, a shape, and the setup
`rAccSetupIdeal`: take any state-restoration prover of the game, with any output type and any
map from outputs to ideal claims, with at most `m` queries and `n` restorations,
`m + 2 · (n + 1) ≤ 2^64`, and a bound of at most `2^49` exported certificates a kind. Over a
uniform permutation and the coins of the one experiment of the lift of the prover padded to
`n` restorations, the probability that the ideal final verifier accepts with valid
certificates (`IdealLaneCertified`) and the extractor, on that experiment's queries, does not
succeed (`CoinExtracted`) is at most `n / 2^119 + rCoinError`, and that number is below
`2^−53`.

The extractor succeeds when it returns a run on the schedule from `z_0` to `z_n` or a
collision of one of the instance's fixed sponges. So this is knowledge soundness or a
collision of the fixed sponges, and the probability of the collision has no bound here. -/
def RDirectCloseIdealLaneJointFor {children : ℕ} {hK : children + 1 < 2 ^ 32}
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
          (fun σ tr y => R.IdealLaneCertified (rSpot params) bound Prod.snd
              (claimOf ∘ Prod.fst) σ y ∧
            ¬ R.CoinExtracted (rSpot params) L rStepCode (rStepCorrector RField) bound
              Prod.snd (claimOf ∘ Prod.fst) σ tr y) ≤
        n * (1 / 2 ^ 119) +
          ((rCoinError (bound .light) (bound .refresh)
            (m + 2 * (n + 1) + rCoinCalls 134 (bound .light) (bound .refresh)) : ℚ) : ℝ) ∧
      (n : ℝ) * (1 / 2 ^ 119) +
          ((rCoinError (bound .light) (bound .refresh)
            (m + 2 * (n + 1) + rCoinCalls 134 (bound .light) (bound .refresh)) : ℚ) : ℝ) <
        1 / 2 ^ 53

set_option maxRecDepth 100000 in
theorem rDirectCloseIdealLaneJoint_of {children : ℕ} {hK : children + 1 < 2 ^ 32}
    {params : List ℕ} {seed : List UInt8} {circuits : Slots (LaneStepCircuit Q 64 6 20 21 4)}
    {B : Block Q 4} {T : V1Tags} {Ms : CircuitKind → SideGadget}
    {lays : Slots (LaneLayoutC 21 (2 ^ 20) 64)} {words : Slots (List ℕ)}
    {L : ∀ kind, (rScheme children hK params seed circuits B T Ms lays words).Layout kind}
    {s : AccShape} (knowledge : RDirectCloseIdealLaneKnowledgeFor L s) :
    RDirectCloseIdealLaneJointFor L s := by
  intro α claimOf prover m n asks atMost hn bound hb
  have both := knowledge α claimOf prover m n asks atMost hn bound hb
  exact ⟨(share_certified_not_extracted_le _).trans both.1, both.2.2⟩

/-- **A prover that the ideal final verifier accepts with probability 1 has a lift on which
the extractor succeeds almost always.** For variant R at its sizes, the layouts `L`, a shape
and the setup `rAccSetupIdeal`: take any state-restoration prover of the game with at most `m`
queries and `n` restorations, `m + 2 · (n + 1) ≤ 2^64`, a bound of at most `2^49` exported
certificates a kind, and a property `P` of its output, such that over a uniform permutation
and the coins the ideal final verifier accepts the prover with valid certificates on an output
with `P` with probability 1. Then on the lift of the prover padded to `n` restorations the
extractor returns a run on the schedule or a collision of a fixed sponge, on an output with
`P`, with probability at least `1 − (n / 2^119 + rCoinError)`, which is above `1 − 2^−53`.

The hypothesis is on one prover in the experiment over the permutation. No theorem here
exhibits such a prover: `IdealLaneHonestCertified` has one prover for each permutation. -/
def RDirectCloseIdealLaneExtractsFor {children : ℕ} {hK : children + 1 < 2 ^ 32}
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
    ∀ bound : CircuitKind → ℕ, (∀ kind, bound kind ≤ 2 ^ 49) → ∀ P : α → Prop,
      share (fun σ : Perm (RoK.Block (ZMod Q) 12 4) => PermQuery.answer σ) (prover.erase [])
          (fun σ _ y => R.IdealLaneCertified (rSpot params) bound Prod.snd
            (claimOf ∘ Prod.fst) σ y ∧ P y.1) = 1 →
      1 - ((n : ℝ) * (1 / 2 ^ 119) +
          ((rCoinError (bound .light) (bound .refresh)
            (m + 2 * (n + 1) + rCoinCalls 134 (bound .light) (bound .refresh)) : ℚ) : ℝ)) ≤
        share (fun σ : Perm (RoK.Block (ZMod Q) 12 4) => PermQuery.answer σ)
          ((S.lift (prover.padTo n)).erase [])
          (fun σ tr y => R.CoinExtracted (rSpot params) L rStepCode (rStepCorrector RField)
            bound Prod.snd (claimOf ∘ Prod.fst) σ tr y ∧ P y.1) ∧
      (1 : ℝ) - 1 / 2 ^ 53 <
        1 - ((n : ℝ) * (1 / 2 ^ 119) +
          ((rCoinError (bound .light) (bound .refresh)
            (m + 2 * (n + 1) + rCoinCalls 134 (bound .light) (bound .refresh)) : ℚ) : ℝ))

set_option maxRecDepth 100000 in
theorem rDirectCloseIdealLaneExtracts_of {children : ℕ} {hK : children + 1 < 2 ^ 32}
    {params : List ℕ} {seed : List UInt8} {circuits : Slots (LaneStepCircuit Q 64 6 20 21 4)}
    {B : Block Q 4} {T : V1Tags} {Ms : CircuitKind → SideGadget}
    {lays : Slots (LaneLayoutC 21 (2 ^ 20) 64)} {words : Slots (List ℕ)}
    {L : ∀ kind, (rScheme children hK params seed circuits B T Ms lays words).Layout kind}
    {s : AccShape} (knowledge : RDirectCloseIdealLaneKnowledgeFor L s) :
    RDirectCloseIdealLaneExtractsFor L s := by
  intro α claimOf prover m n asks atMost hn bound hb P accepted
  have both := knowledge α claimOf prover m n asks atMost hn bound hb
  have compared := both.2.1 P
  rw [accepted] at compared
  exact ⟨by linarith, by linarith [both.2.2]⟩

/-- The statement of `V1RDirectCloseIdealLaneExtracts` at a parameter list, a seed and any
five tags. -/
def V1RDirectCloseIdealLaneExtractsAt (params : List ℕ) (seed : List UInt8) (T : V1Tags) :
    Prop :=
  ∀ (circuits : Slots (LaneStepCircuit Q 64 6 20 21 4))
    (B : Block Q 4) (lays : Slots (LaneLayoutC 21 (2 ^ 20) 64))
    (words : Slots (List ℕ)) (s : AccShape), 120278 + B.rows.length ≤ 2 ^ 26 →
    RDirectCloseIdealLaneExtractsFor
      (rIdealLayout 9 nine_children params seed circuits B T lays words) s

theorem v1RDirectCloseIdealLaneExtractsAt (params : List ℕ) (seed : List UInt8) (T : V1Tags) :
    V1RDirectCloseIdealLaneExtractsAt params seed T := fun circuits B lays words s fits =>
  rDirectCloseIdealLaneExtracts_of
    (v1RDirectCloseIdealLaneKnowledgeAt params seed T circuits B lays words s fits)

/-- **A prover accepted with probability 1 over the permutation has a lift on which the
extractor succeeds with probability above `1 − 2^−53`, with 9 children**, at the deployed
words and tags and the ideal step circuits: `RDirectCloseIdealLaneExtractsFor` at the ideal
layouts. The extractor's success is a run on the schedule or a collision of a fixed sponge.
The statement is conditional on a prover that is accepted with probability 1 over the
permutation, and none is exhibited. -/
def V1RDirectCloseIdealLaneExtracts : Prop :=
  AtDeployed V1RDirectCloseIdealLaneExtractsAt

theorem v1RDirectCloseIdealLaneExtracts : V1RDirectCloseIdealLaneExtracts := fun _ _ =>
  v1RDirectCloseIdealLaneExtractsAt _ _ _

/-- The statement of `V1RDirectCloseIdealLaneJoint` at a parameter list, a seed and any five
tags. -/
def V1RDirectCloseIdealLaneJointAt (params : List ℕ) (seed : List UInt8) (T : V1Tags) : Prop :=
  ∀ (circuits : Slots (LaneStepCircuit Q 64 6 20 21 4))
    (B : Block Q 4) (lays : Slots (LaneLayoutC 21 (2 ^ 20) 64))
    (words : Slots (List ℕ)) (s : AccShape), 120278 + B.rows.length ≤ 2 ^ 26 →
    RDirectCloseIdealLaneJointFor
      (rIdealLayout 9 nine_children params seed circuits B T lays words) s

theorem v1RDirectCloseIdealLaneJointAt (params : List ℕ) (seed : List UInt8) (T : V1Tags) :
    V1RDirectCloseIdealLaneJointAt params seed T := fun circuits B lays words s fits =>
  rDirectCloseIdealLaneJoint_of
    (v1RDirectCloseIdealLaneKnowledgeAt params seed T circuits B lays words s fits)

/-- **Knowledge soundness or a collision of the fixed sponges, on the lift alone, with 9
children.** At the deployed words and tags, the ideal step circuits of `V1RDirectCloseSound`,
the setup `rAccSetupIdeal` at those circuits' side gadgets, and a block whose rows from row
120,278 end within `2^26`: `RDirectCloseIdealLaneJointFor` at the ideal layouts. On the lift
of every prover with `m + 2 · (n + 1) ≤ 2^64`, over a uniform permutation, the ideal final
verifier accepts with valid certificates while the extractor returns neither a run on the
schedule nor a collision of a fixed sponge with probability below `2^−53`. -/
def V1RDirectCloseIdealLaneJoint : Prop :=
  AtDeployed V1RDirectCloseIdealLaneJointAt

theorem v1RDirectCloseIdealLaneJoint : V1RDirectCloseIdealLaneJoint := fun _ _ =>
  v1RDirectCloseIdealLaneJointAt _ _ _

/-- The statement of `V1RDirectCloseIdealLaneJointTen` at a parameter list, a seed and any
five tags. -/
def V1RDirectCloseIdealLaneJointTenAt (params : List ℕ) (seed : List UInt8) (T : V1Tags) :
    Prop :=
  ∀ (circuits : Slots (LaneStepCircuit Q 64 6 20 21 4))
    (B : Block Q 4) (lays : Slots (LaneLayoutC 21 (2 ^ 20) 64))
    (words : Slots (List ℕ)) (s : AccShape), 120278 + B.rows.length ≤ 2 ^ 26 →
    RDirectCloseIdealLaneJointFor
      (rIdealLayout 10 ten_children params seed circuits B T lays words) s

theorem v1RDirectCloseIdealLaneJointTenAt (params : List ℕ) (seed : List UInt8) (T : V1Tags) :
    V1RDirectCloseIdealLaneJointTenAt params seed T := fun circuits B lays words s fits =>
  rDirectCloseIdealLaneJoint_of
    (v1RDirectCloseIdealLaneKnowledgeTenAt params seed T circuits B lays words s fits)

/-- **The same with 10 children.** -/
def V1RDirectCloseIdealLaneJointTen : Prop :=
  AtDeployed V1RDirectCloseIdealLaneJointTenAt

theorem v1RDirectCloseIdealLaneJointTen : V1RDirectCloseIdealLaneJointTen := fun _ _ =>
  v1RDirectCloseIdealLaneJointTenAt _ _ _

end ProtogaLattice.Tests.TwoSlotRDirectCloseIdealLaneJoint

#audit_axioms ProtogaLattice.Tests.TwoSlotRDirectCloseIdealLaneJoint.rDirectCloseIdealLaneJoint_of
#audit_axioms ProtogaLattice.Tests.TwoSlotRDirectCloseIdealLaneJoint.rDirectCloseIdealLaneExtracts_of
#audit_axioms ProtogaLattice.Tests.TwoSlotRDirectCloseIdealLaneJoint.v1RDirectCloseIdealLaneExtractsAt
#audit_axioms ProtogaLattice.Tests.TwoSlotRDirectCloseIdealLaneJoint.v1RDirectCloseIdealLaneExtracts
#audit_axioms ProtogaLattice.Tests.TwoSlotRDirectCloseIdealLaneJoint.v1RDirectCloseIdealLaneJointAt
#audit_axioms ProtogaLattice.Tests.TwoSlotRDirectCloseIdealLaneJoint.v1RDirectCloseIdealLaneJoint
#audit_axioms ProtogaLattice.Tests.TwoSlotRDirectCloseIdealLaneJoint.v1RDirectCloseIdealLaneJointTenAt
#audit_axioms ProtogaLattice.Tests.TwoSlotRDirectCloseIdealLaneJoint.v1RDirectCloseIdealLaneJointTen
