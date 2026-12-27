import ProtogaLattice.Claims.Security.Open.Security
import tests.V1R.TwoSlotRDirectCloseAccEvery
import tests.Meta.AxiomAudit

/-!
# Variant R at its sizes: every prover past the first refresh, under one open proposition

Decision record: `paper/decisions/DR-045-direct-close-compression.md`, section 12.

`V1RDirectCloseAccEvery` (`tests.V1R.TwoSlotRDirectCloseAccEvery`) leaves two probabilities of
the lift of a prover unbounded on Poseidon2: that of `AnchoredExtractionFails` and that of
`CoinCollisionExtracted`. `OpenSecurity.two_slot_direct_close_poseidon_terms` assumes that
their sum is at most `ε n m` for every prover with at most `n` restorations and `m` queries.
Here the prover's own event is bounded under that one proposition, at the instance and the
setup of `V1RDirectCloseAccEvery`.

* `RDirectCloseAccOpenFor`, `rDirectCloseAccOpen_of`: **under the proposition, every prover is
  accepted with valid certificates for a claim with no valid run of the application with
  probability at most `n / 2^119 + ε n m`**; and the proposition holds at `ε = 2`.
* `V1RDirectCloseAccOpen`, `V1RDirectCloseAccOpenTen`: at the deployed words and tags and the
  ideal step circuits, with 9 and 10 children.
* `V1RDirectCloseAccOpenNonVacuous`: **a prover within the hypotheses that the game accepts
  with probability 1**, for a claim past its first refresh.

The proposition is an assumption on Poseidon2 as a fixed permutation, of the same kind as
`OpenSecurity.two_slot_direct_close_transfer`. Nothing here proves it for an `ε` below 2.
-/

namespace ProtogaLattice.Tests.TwoSlotRDirectCloseAccOpen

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
  ProtogaLattice.Tests.TwoSlotRDirectClose
  ProtogaLattice.Tests.TwoSlotRDirectCloseCoin
  ProtogaLattice.Tests.TwoSlotRDirectCloseSetup
  ProtogaLattice.Tests.TwoSlotRDirectCloseAccSetup
  ProtogaLattice.Tests.TwoSlotRDirectCloseAccHonest
  ProtogaLattice.Tests.TwoSlotRDirectCloseAccEvery
  ProtogaLattice.Tests.TwoSlotRDirectCloseRun ProtogaLattice.Tests.TwoSlotRProverExplicit
  ProtogaLattice.Tests.TwoSlotRIdealTen
  ProtogaLattice.Compression.Game.Interaction ProtogaLattice.Exec.Poseidon2.Pinned
open ProtogaLattice.Claims

attribute [local instance] fact_nonSquare_v1 fact_towerNonSquare_v1 fact_five_lt_v1
attribute [local instance high] neZero_64
local notation "Q" => Params.v1Modulus

section Scheme

variable (children : ℕ) (hK : children + 1 < 2 ^ 32) (params : List ℕ) (seed : List UInt8)
  (circuits : Slots (LaneStepCircuit Q 64 6 20 21 4)) (B : Block Q 4) (T : V1Tags)
  (Ms : CircuitKind → SideGadget) (lays : Slots (LaneLayoutC 21 (2 ^ 20) 64))
  (words : Slots (List ℕ))

local notation "𝐑" => rScheme children hK params seed circuits B T Ms lays words

/-- **Every prover past the first refresh, under the open proposition on Poseidon2.** For
variant R at its sizes with 134 positions a kind, the layouts `L`, a shape, the setup
`rAccSetup` and every bound on the exported certificates a kind:

* **The proposition is not empty.** `OpenSecurity.two_slot_direct_close_poseidon_terms` holds
  at this setup, these layouts and this bound at `ε = 2`.
* **The prover, at a statement with no valid run of the application.** For every `ε` at which
  the proposition holds, every state-restoration prover of the game without the list with at
  most `m` queries and at most `n` restorations (`Restorer.AtMost`) is accepted on Poseidon2
  with valid certificates for a claim of `k` steps with no valid run of the application of
  `k − restCount 64 base k` steps from `z_0` to `z_n` (`CoinCertified` and `NoValidRun`) with
  probability at most `n / 2^119 + ε n m`.

The event is the prover's own and reads no query. Poseidon2 is
`Poseidon2.Pinned.fieldPermutation`, queried forwards and backwards. The proposition is a
hypothesis: no theorem proves it for an `ε` below 2, and at `ε = 2` the bound says nothing. -/
def RDirectCloseAccOpenFor {children : ℕ} {hK : children + 1 < 2 ^ 32}
    {params : List ℕ} {seed : List UInt8} {circuits : Slots (LaneStepCircuit Q 64 6 20 21 4)}
    {B : Block Q 4} {T : V1Tags} {Ms : CircuitKind → SideGadget}
    {lays : Slots (LaneLayoutC 21 (2 ^ 20) 64)} {words : Slots (List ℕ)}
    (L : ∀ kind, (rScheme children hK params seed circuits B T Ms lays words).Layout kind)
    (s : AccShape) : Prop :=
  let R := rScheme children hK params seed circuits B T Ms lays words
  let S := rAccSetup children hK params seed circuits B T Ms lays words params s
  ∀ bound : CircuitKind → ℕ,
    OpenSecurity.two_slot_direct_close_poseidon_terms (σ := fieldPermutation) S L rStepCode
        (rStepCorrector RField) bound (fun _ _ => 2) ∧
      ∀ ε : ℕ → ℕ → ℝ,
        OpenSecurity.two_slot_direct_close_poseidon_terms (σ := fieldPermutation) S L rStepCode
          (rStepCorrector RField) bound ε →
        ∀ (α : Type) (claimOf : α → R.DirectCloseIdealClaim (rSpot params))
          (prover : Restorer (PermQuery (RoK.Block (ZMod Q) 12 4)) (RoK.Block (ZMod Q) 12 4)
            S.game α) (m n : ℕ),
          prover.Asks m → prover.AtMost n →
            prob (PermQuery.answer fieldPermutation) (prover.erase [])
                (fun _ y => R.CoinCertified (rSpot params) bound Prod.snd (claimOf ∘ Prod.fst)
                  fieldPermutation y ∧ R.NoValidRun (claimOf y.1).1.statement) ≤
              n * (1 / 2 ^ 119) + ε n m

theorem rDirectCloseAccOpen_of (L : ∀ kind, (𝐑).Layout kind) (s : AccShape) :
    RDirectCloseAccOpenFor L s := by
  intro bound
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
  have fits := rAccSetup_fits children hK params seed circuits B T Ms lays words s
  exact ⟨poseidon_terms_two (σ := fieldPermutation) _ L rStepCode (rStepCorrector RField) bound,
    fun ε terms α claimOf prover m n asks atMost =>
      DirectCloseCoin.every_prover_no_run_of_terms (σ := fieldPermutation) fits hval hlt har
        hary terms claimOf asks atMost⟩

end Scheme

/-- The statement of `V1RDirectCloseAccOpen` at a parameter list, a seed and any five tags. -/
def V1RDirectCloseAccOpenAt (params : List ℕ) (seed : List UInt8) (T : V1Tags) : Prop :=
  ∀ (circuits : Slots (LaneStepCircuit Q 64 6 20 21 4))
    (B : Block Q 4) (lays : Slots (LaneLayoutC 21 (2 ^ 20) 64))
    (words : Slots (List ℕ)) (s : AccShape),
    RDirectCloseAccOpenFor
      (rIdealLayout 9 nine_children params seed circuits B T lays words) s

theorem v1RDirectCloseAccOpenAt (params : List ℕ) (seed : List UInt8) (T : V1Tags) :
    V1RDirectCloseAccOpenAt params seed T := fun circuits B lays words s =>
  rDirectCloseAccOpen_of 9 nine_children params seed circuits B T _ lays words _ s

/-- **Every prover past the first refresh, under one open proposition on Poseidon2, with 9
children.** At the deployed words and tags, the ideal step circuits of `V1RDirectCloseSound`
and the setup `rAccSetup` at those circuits' side gadgets: `RDirectCloseAccOpenFor` at the
ideal layouts, for every block, shape and bound on the exported certificates.

Assume `OpenSecurity.two_slot_direct_close_poseidon_terms` at `ε`: for every prover with at
most `n` restorations and `m` queries, the lift's probabilities of `AnchoredExtractionFails`
and of `CoinCollisionExtracted` on Poseidon2 sum to at most `ε n m`. Then every such prover
is accepted on Poseidon2 with valid certificates for a claim with no valid run of the
application of the claim's steps less the schedule's refresh steps with probability at most
`n / 2^119 + ε n m`.

The proposition is an assumption of the same kind as
`OpenSecurity.two_slot_direct_close_transfer`, and not a provable step: the closing lane
arithmetises Poseidon2, so no setup binds on every permutation, and on the one permutation
the path nodes are not answers to verifier queries. It holds at `ε = 2`, stated here, and no
theorem proves it below. A prover is a tree and no seed is sampled, so an `ε` below the
probability of a tree that holds a collision of a fixed sponge makes it false. The uniform
half of `V1RDirectCloseAccEvery`, below `2^−54` for a block whose rows from row 120,278 end
within `2^26`, is evidence for the first term and not a premise. A prover within the
hypotheses that the game accepts is `V1RDirectCloseAccOpenNonVacuous`. -/
def V1RDirectCloseAccOpen : Prop :=
  AtDeployed V1RDirectCloseAccOpenAt

theorem v1RDirectCloseAccOpen : V1RDirectCloseAccOpen := fun _ _ =>
  v1RDirectCloseAccOpenAt _ _ _

/-- The statement of `V1RDirectCloseAccOpenTen` at a parameter list, a seed and any five
tags. -/
def V1RDirectCloseAccOpenTenAt (params : List ℕ) (seed : List UInt8) (T : V1Tags) : Prop :=
  ∀ (circuits : Slots (LaneStepCircuit Q 64 6 20 21 4))
    (B : Block Q 4) (lays : Slots (LaneLayoutC 21 (2 ^ 20) 64))
    (words : Slots (List ℕ)) (s : AccShape),
    RDirectCloseAccOpenFor
      (rIdealLayout 10 ten_children params seed circuits B T lays words) s

theorem v1RDirectCloseAccOpenTenAt (params : List ℕ) (seed : List UInt8) (T : V1Tags) :
    V1RDirectCloseAccOpenTenAt params seed T := fun circuits B lays words s =>
  rDirectCloseAccOpen_of 10 ten_children params seed circuits B T _ lays words _ s

/-- **The same with 10 children.** -/
def V1RDirectCloseAccOpenTen : Prop :=
  AtDeployed V1RDirectCloseAccOpenTenAt

theorem v1RDirectCloseAccOpenTen : V1RDirectCloseAccOpenTen := fun _ _ =>
  v1RDirectCloseAccOpenTenAt _ _ _

/-- The statement of `V1RDirectCloseAccOpenNonVacuous` at a parameter list, a seed and any
five tags. -/
def V1RDirectCloseAccOpenNonVacuousAt (params : List ℕ) (seed : List UInt8) (T : V1Tags) :
    Prop :=
  ∀ (circuits : Slots (LaneStepCircuit Q 64 6 20 21 4)) (words : Slots (List ℕ)),
    let R := rScheme 9 nine_children params seed circuits chainApp.block T
      (rIdealSides 9 params seed circuits chainApp.block T)
      (rIdealLays chainApp.block.fields) words
    let S := rAccSetup 9 nine_children params seed circuits chainApp.block T
      (rIdealSides 9 params seed circuits chainApp.block T)
      (rIdealLays chainApp.block.fields) words params oneAccumulatorShape
    ∃ (α : Type) (claimOf : α → R.DirectCloseIdealClaim (rSpot params))
      (prover : Restorer (PermQuery (RoK.Block (ZMod Q) 12 4)) (RoK.Block (ZMod Q) 12 4)
        S.game α) (m : ℕ),
      prover.AtMost 72 ∧ prover.Asks m ∧
        prob (PermQuery.answer fieldPermutation) (prover.erase [])
          (fun _ y => R.CoinCertified (rSpot params) (fun _ => 2 ^ 49) Prod.snd
              (claimOf ∘ Prod.fst) fieldPermutation y ∧
            (claimOf y.1).1.steps = 66 ∧
            ∃ p, (claimOf y.1).1.proof = some p ∧ p.close.acc .light ≠ none) = 1

theorem v1RDirectCloseAccOpenNonVacuousAt (params : List ℕ) (seed : List UInt8) (T : V1Tags) :
    V1RDirectCloseAccOpenNonVacuousAt params seed T := by
  intro circuits words R S
  obtain ⟨ωs, length, run⟩ := exists_runOnSchedule R chainApp.witness
    (fun z => (chainApp.block_complete z).1) 66 fun _ => 0
  rcases ωs with _ | ⟨ω, ωs⟩
  · exact absurd length (by simp)
  obtain ⟨α, claimOf, prover, m, rounds, asks, -, sure⟩ :=
    (v1RDirectCloseAccEveryHonestAt params seed T circuits chainApp.block chainApp.block.fields
      words rStepFits_chain.1
      (fun kind => baseLayout R (rIdealLayout 9 nine_children params seed circuits
        chainApp.block T (rIdealLays chainApp.block.fields) words kind))
      (fun _ => 0) ω ωs run
      (length ▸ (by rw [Params.v1Modulus_eq]; norm_num)) oneAccumulatorShape le_rfl
      (fun _ => length ▸ (by norm_num)) (fun _ => 2 ^ 49)
      fun kind => refreshCount_run kind (length ▸ (by norm_num))).2
  refine ⟨α, claimOf, prover, m, rounds.atMost, asks,
    le_antisymm (Interaction.prob_le_one _ _ _) ?_⟩
  rw [← sure]
  refine Interaction.prob_mono _ _ ?_
  rintro _ _ ⟨certified, steps, -, -, -, p, proof, light, -⟩
  exact ⟨certified, steps.trans length, p, proof, light (length ▸ le_rfl)⟩

/-- **The class of provers of `V1RDirectCloseAccOpen` holds one that the game accepts.** For
every base list, seed, circuits and lane words, at the deployed words and tags, the ideal
step circuits with 9 children, the reference block and the shape of the light kind's
accumulator: some state-restoration prover of the game without the list has at most 72
restorations and at most `m` queries, and on Poseidon2, with probability 1, the game accepts
it with valid certificates at the bound of `2^49` exported certificates a kind, for a claim
of 66 steps whose final proof holds an accumulator of the light kind. So the quantifier of
`OpenSecurity.two_slot_direct_close_poseidon_terms` ranges over a prover that reaches the
closing lane's openings, and the bound `72 / 2^119 + ε 72 m` of `V1RDirectCloseAccOpen` is
about an experiment that the game accepts. That claim has a run on the schedule, so its own
event with `NoValidRun` has probability 0. -/
def V1RDirectCloseAccOpenNonVacuous : Prop :=
  AtDeployed V1RDirectCloseAccOpenNonVacuousAt

theorem v1RDirectCloseAccOpenNonVacuous : V1RDirectCloseAccOpenNonVacuous := fun _ _ =>
  v1RDirectCloseAccOpenNonVacuousAt _ _ _

end ProtogaLattice.Tests.TwoSlotRDirectCloseAccOpen

#audit_axioms ProtogaLattice.Exec.IVC.LaneTwoSlotIVC.two_slot_direct_close_poseidon_terms.mono
#audit_axioms ProtogaLattice.Exec.IVC.LaneTwoSlotIVC.poseidon_terms_two
#audit_axioms ProtogaLattice.Exec.IVC.LaneTwoSlotIVC.VariantR.DirectCloseCoin.every_prover_no_run_of_terms
#audit_axioms ProtogaLattice.Exec.IVC.LaneTwoSlotIVC.VariantR.not_isApplicationRun_of_noValidRun
#audit_axioms ProtogaLattice.Tests.TwoSlotRDirectCloseAccOpen.rDirectCloseAccOpen_of
#audit_axioms ProtogaLattice.Tests.TwoSlotRDirectCloseAccOpen.v1RDirectCloseAccOpenAt
#audit_axioms ProtogaLattice.Tests.TwoSlotRDirectCloseAccOpen.v1RDirectCloseAccOpen
#audit_axioms ProtogaLattice.Tests.TwoSlotRDirectCloseAccOpen.v1RDirectCloseAccOpenTenAt
#audit_axioms ProtogaLattice.Tests.TwoSlotRDirectCloseAccOpen.v1RDirectCloseAccOpenTen
#audit_axioms ProtogaLattice.Tests.TwoSlotRDirectCloseAccOpen.v1RDirectCloseAccOpenNonVacuousAt
#audit_axioms ProtogaLattice.Tests.TwoSlotRDirectCloseAccOpen.v1RDirectCloseAccOpenNonVacuous
