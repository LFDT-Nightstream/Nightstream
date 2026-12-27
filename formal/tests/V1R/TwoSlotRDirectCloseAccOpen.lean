import ProtogaLattice.Claims.Security.Open.Security
import tests.V1R.TwoSlotRDirectCloseAccEvery
import tests.Meta.AxiomAudit

/-!
# Variant R at its sizes: a machine-bounded prover past the first refresh, under one open proposition

Decision record: `paper/decisions/DR-045-direct-close-compression.md`, section 12.

`V1RDirectCloseAccEvery` (`tests.V1R.TwoSlotRDirectCloseAccEvery`) leaves two probabilities of
the lift of a prover unbounded on Poseidon2: that of `AnchoredExtractionFails` and that of
`CoinCollisionExtracted`. `OpenSecurity.two_slot_direct_close_poseidon_terms_seeded` assumes
that their mean over a uniform 32-byte seed and a tape is at most `ε n m` for every family of
provers that one machine within a profile computes, with at most `n` restorations and `m`
queries. Here the prover's own event is bounded under that one proposition, at the family of
instances of `V1RDirectCloseAccEvery` that the seed keys.

* `V1RDirectCloseAccSeededPremises`: **the seed is in every tag of the family.** The
  proposition's three hypotheses hold at v1 by the definitions and are not assumed.
* `RDirectCloseAccSeededFor`, `rDirectCloseAccSeeded_of`: **under the proposition, a prover
  that a machine within the profile computes is accepted with valid certificates for a claim
  with no valid run of the application with mean probability at most `n / 2^119 + ε n m`**;
  and the proposition holds at `ε = 2`.
* `V1RDirectCloseAccSeeded`, `V1RDirectCloseAccSeededTen`: at the deployed words and tags and
  the ideal step circuits, with 9 and 10 children.
* `V1RDirectCloseAccSeededNonVacuous`: **a family within the hypotheses that the game accepts
  with probability 1 at every seed**, for a claim past its first refresh.

The proposition is an assumption on Poseidon2 as a fixed permutation under seeded tags, of the
same kind as `OpenSecurity.two_slot_direct_close_transfer`. Nothing here proves it for an `ε`
below 2.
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

section Family

variable (children : ℕ) (hK : children + 1 < 2 ^ 32) (base : List ℕ)
  (circuits : Slots (LaneStepCircuit Q 64 6 20 21 4)) (B : Block Q 4)
  (Ms : List UInt8 → CircuitKind → SideGadget) (lays : Slots (LaneLayoutC 21 (2 ^ 20) 64))
  (words : Slots (List ℕ))

/-- **The instance of a seed**: `rSteps` at the parameter words `rWords base seed`, the seed
and the certificate tags of those words. -/
noncomputable abbrev seededSteps (seed : List UInt8) : LaneTwoSlotIVC Q 2 64 64 17 6 20 21 4 3 1 :=
  rSteps children hK (rWords base seed) seed circuits B (rCertTags (rWords base seed)) (Ms seed)
    lays words

/-- **Variant R of a seed**: `rScheme` at the same words, seed and tags. -/
noncomputable abbrev seededScheme (seed : List UInt8) :
    (seededSteps children hK base circuits B Ms lays words seed).VariantR RField 4 25 7 1 123
      132 8 :=
  rScheme children hK (rWords base seed) seed circuits B (rCertTags (rWords base seed)) (Ms seed)
    lays words

/-- **The setup of a seed**: `rAccSetup` at a shape, with the deciders of the seed's words. -/
noncomputable abbrev seededSetup (s : AccShape) (seed : List UInt8) :
    (seededScheme children hK base circuits B Ms lays words seed).DirectCloseCoin
      (rSpot (rWords base seed)) (Slots ℕ) (Duplex.poseidonZ Q) (Fq2 Q 2) :=
  rAccSetup children hK (rWords base seed) seed circuits B (rCertTags (rWords base seed))
    (Ms seed) lays words (rWords base seed) s

/-- **The four tree tags of the certificates at v1**, as a function of the parameter words:
the fresh tree's leaf and node tags and the accumulator tree's, each `certRoot` of its role.
Both kinds share them. -/
def rTreeTags (params : List ℕ) (_ : CircuitKind) : Fin 4 → Fin 4 → ZMod Q :=
  ![certRoot Q params .freshLeaf, certRoot Q params .freshNode, certRoot Q params .accLeaf,
    certRoot Q params .accNode]

local notation "𝐗" => seededSteps children hK base circuits B Ms lays words
local notation "𝐑" => seededScheme children hK base circuits B Ms lays words
local notation "𝐒" => seededSetup children hK base circuits B Ms lays words

/-- **The seed is in every tag of the family.** At every seed and kind: the instance's
parameter words are `base` and then the seed's bytes; the four tree tags of the kind's
certificates are `rTreeTags` of those words, each DR-008's tag of a role over them; and the
kind's spot-check decider starts from `directCloseRoot` of those words. These are the three
hypotheses of `OpenSecurity.two_slot_direct_close_poseidon_terms_seeded`. -/
theorem seeded_premises :
    (∀ seed, (𝐗 seed).params = base ++ seed.map UInt8.toNat) ∧
      (∀ seed kind,
        ((𝐑 seed).steps kind).fresh.leafRoot = rTreeTags (𝐗 seed).params kind 0 ∧
        ((𝐑 seed).steps kind).fresh.nodeRoot = rTreeTags (𝐗 seed).params kind 1 ∧
        ((𝐑 seed).steps kind).acc.leafRoot = rTreeTags (𝐗 seed).params kind 2 ∧
        ((𝐑 seed).steps kind).acc.nodeRoot = rTreeTags (𝐗 seed).params kind 3) ∧
      ∀ seed kind, (rSpot (rWords base seed) kind).tag = directCloseRoot Q (𝐗 seed).params kind :=
  ⟨fun _ => rfl, fun _ _ => ⟨rfl, rfl, rfl, rfl⟩, fun _ _ => rfl⟩

/-- **A machine-bounded prover past the first refresh, under the seeded open proposition on
Poseidon2.** For the family of variant R at its sizes that a seed keys, with 134 positions a
kind, the layouts `L`, a shape, the setups `rAccSetup`, every bound on the exported
certificates a kind, every output type, codes, map to claims and profile:

* **The proposition is not empty.**
  `OpenSecurity.two_slot_direct_close_poseidon_terms_seeded` holds at these at `ε = 2`.
* **The prover, at a statement with no valid run of the application.** For every `ε` at which
  the proposition holds, and every family of state-restoration provers of the game without
  the list that one machine within the profile computes from the seed and a tape
  (`Restorer.Computes`), with at most `m` queries and at most `n` restorations at every seed
  and tape: the mean over a uniform 32-byte seed and a uniform tape of the probability that
  the seed's game accepts the prover on Poseidon2 with valid certificates for a claim of `k`
  steps with no valid run of the application of `k − restCount 64 base k` steps from `z_0` to
  `z_n` (`CoinCertified` and `NoValidRun`) is at most `n / 2^119 + ε n m`.

The event is the prover's own and reads no query. Poseidon2 is
`Poseidon2.Pinned.fieldPermutation`, queried forwards and backwards, and is not sampled. The
bound is a mean over seeds and says nothing of one seed. The proposition is a hypothesis: no
theorem proves it for an `ε` below 2, and at `ε = 2` the bound says nothing. -/
def RDirectCloseAccSeededFor
    (L : ∀ seed kind, (seededScheme children hK base circuits B Ms lays words seed).Layout kind)
    (s : AccShape) : Prop :=
  ∀ (bound : CircuitKind → ℕ) (α : Type)
    (wire : ∀ seed, Restorer.Wire (PermQuery (RoK.Block (ZMod Q) 12 4))
      (RoK.Block (ZMod Q) 12 4) (𝐒 s seed).game α)
    (claimOf : ∀ seed, α → (𝐑 seed).DirectCloseIdealClaim (rSpot (rWords base seed)))
    (attackCost : MachineProfile),
    OpenSecurity.two_slot_direct_close_poseidon_terms_seeded (σ := fieldPermutation) 𝐗 𝐑
        (fun seed => rSpot (rWords base seed)) (𝐒 s) L base rTreeTags (directCloseRoot Q)
        rStepCode (rStepCorrector RField) bound wire claimOf attackCost (fun _ _ => 2) ∧
      ∀ ε : ℕ → ℕ → ℝ,
        OpenSecurity.two_slot_direct_close_poseidon_terms_seeded (σ := fieldPermutation) 𝐗 𝐑
          (fun seed => rSpot (rWords base seed)) (𝐒 s) L base rTreeTags (directCloseRoot Q)
          rStepCode (rStepCorrector RField) bound wire claimOf attackCost ε →
        ∀ (tape : ℕ)
          (prover : ∀ seed, (Fin tape → Bool) →
            Restorer (PermQuery (RoK.Block (ZMod Q) 12 4)) (RoK.Block (ZMod Q) 12 4)
              (𝐒 s seed).game α) (m n : ℕ),
          Restorer.Computes attackCost tape wire prover →
          (∀ (z : Fin 32 → UInt8) (r : Fin tape → Bool), (prover (List.ofFn z) r).Asks m) →
          (∀ (z : Fin 32 → UInt8) (r : Fin tape → Bool), (prover (List.ofFn z) r).AtMost n) →
            seedMean tape (fun z r =>
                prob (PermQuery.answer fieldPermutation) ((prover (List.ofFn z) r).erase [])
                  (fun _ y => (𝐑 (List.ofFn z)).CoinCertified (rSpot (rWords base (List.ofFn z)))
                      bound Prod.snd (claimOf (List.ofFn z) ∘ Prod.fst) fieldPermutation y ∧
                    (𝐑 (List.ofFn z)).NoValidRun (claimOf (List.ofFn z) y.1).1.statement)) ≤
              n * (1 / 2 ^ 119) + ε n m

theorem rDirectCloseAccSeeded_of (L : ∀ seed kind, (𝐑 seed).Layout kind) (s : AccShape) :
    RDirectCloseAccSeededFor children hK base circuits B Ms lays words L s := by
  intro bound α wire claimOf attackCost
  have hval : ∀ seed kind, Function.Injective ((𝐑 seed).steps kind).val := fun _ _ =>
    ZMod.val_injective Q
  have hlt : ∀ seed kind x, ((𝐑 seed).steps kind).val x < Fintype.card (ZMod Q) :=
    fun _ _ x => by
      rw [card_v1Field]
      exact ZMod.val_lt x
  have har : ∀ seed kind, ((𝐑 seed).steps kind).acc.digest ≤ 12 := fun _ _ => by
    change 4 ≤ 12
    norm_num
  have hary : ∀ seed kind, 0 < ((𝐑 seed).steps kind).acc.arity := fun _ _ => by
    change 0 < 3
    norm_num
  have fits : ∀ seed, (𝐒 s seed).Fits (1 / 2 ^ 119) := fun seed =>
    rAccSetup_fits children hK (rWords base seed) seed circuits B (rCertTags (rWords base seed))
      (Ms seed) lays words s
  obtain ⟨params, tags, spot⟩ := seeded_premises children hK base circuits B Ms lays words
  exact ⟨poseidon_terms_seeded_two (σ := fieldPermutation) _ L base rTreeTags
      (directCloseRoot Q) rStepCode (rStepCorrector RField) bound wire claimOf attackCost,
    fun ε terms tape prover m n computes asks atMost =>
      DirectCloseCoin.seeded_no_run_of_terms (σ := fieldPermutation) fits hval hlt har hary
        params tags spot terms computes asks atMost⟩

end Family

/-- **The seed is in every tag of the family of variant R at v1.** For every base list,
number of children, circuits, block, side gadgets, layouts and lane words, at every seed and
kind: the instance's parameter words are the base list and then the seed's bytes; the four
tree tags of the kind's certificates are `rTreeTags` of those words, each `certRoot` of its
role; and the kind's spot-check decider starts from `directCloseRoot` of those words. So the
three hypotheses of `OpenSecurity.two_slot_direct_close_poseidon_terms_seeded` hold at the
family of `V1RDirectCloseAccSeeded` and no target assumes them. -/
def V1RDirectCloseAccSeededPremises : Prop :=
  ∀ (children : ℕ) (hK : children + 1 < 2 ^ 32) (base : List ℕ)
    (circuits : Slots (LaneStepCircuit Q 64 6 20 21 4)) (B : Block Q 4)
    (Ms : List UInt8 → CircuitKind → SideGadget) (lays : Slots (LaneLayoutC 21 (2 ^ 20) 64))
    (words : Slots (List ℕ)),
    (∀ seed, (seededSteps children hK base circuits B Ms lays words seed).params =
        base ++ seed.map UInt8.toNat) ∧
      (∀ seed kind,
        ((seededScheme children hK base circuits B Ms lays words seed).steps kind).fresh.leafRoot =
          certRoot Q (rWords base seed) .freshLeaf ∧
        ((seededScheme children hK base circuits B Ms lays words seed).steps kind).fresh.nodeRoot =
          certRoot Q (rWords base seed) .freshNode ∧
        ((seededScheme children hK base circuits B Ms lays words seed).steps kind).acc.leafRoot =
          certRoot Q (rWords base seed) .accLeaf ∧
        ((seededScheme children hK base circuits B Ms lays words seed).steps kind).acc.nodeRoot =
          certRoot Q (rWords base seed) .accNode) ∧
      ∀ seed kind, (rSpot (rWords base seed) kind).tag = directCloseRoot Q (rWords base seed) kind

theorem v1RDirectCloseAccSeededPremises : V1RDirectCloseAccSeededPremises :=
  fun _ _ _ _ _ _ _ _ => ⟨fun _ => rfl, fun _ _ => ⟨rfl, rfl, rfl, rfl⟩, fun _ _ => rfl⟩

/-- **The ideal side gadgets of a seed.** -/
noncomputable abbrev idealSidesOf (children : ℕ) (base : List ℕ)
    (circuits : Slots (LaneStepCircuit Q 64 6 20 21 4)) (B : Block Q 4) (seed : List UInt8) :
    CircuitKind → SideGadget :=
  rIdealSides children (rWords base seed) seed circuits B (rCertTags (rWords base seed))

/-- **A machine-bounded prover past the first refresh, under one open proposition on Poseidon2
with seeded tags, with 9 children.** For every base list, at the family of instances that a
32-byte seed keys, with the deployed words and tags of each seed, the ideal step circuits of
`V1RDirectCloseSound` and the setup `rAccSetup` at those circuits' side gadgets:
`RDirectCloseAccSeededFor` at the ideal layouts, for every block, shape and bound on the
exported certificates.

Assume `OpenSecurity.two_slot_direct_close_poseidon_terms_seeded` at a profile and at `ε`: for
every family of provers that one machine within the profile computes from the seed and a tape,
with at most `n` restorations and `m` queries, the mean over a uniform seed and tape of the
lift's probabilities of `AnchoredExtractionFails` and of `CoinCollisionExtracted` on Poseidon2
is at most `ε n m`. Then for every such family the mean probability that the seed's game
accepts the prover on Poseidon2 with valid certificates for a claim with no valid run of the
application of the claim's steps less the schedule's refresh steps is at most
`n / 2^119 + ε n m`.

The proposition is an assumption of the kind of collision resistance of the seeded Poseidon2
sponge with the heuristic step of recursive composition, as
`OpenSecurity.two_slot_direct_close_transfer`, and not a provable step: the closing lane
arithmetises Poseidon2, so no setup binds on every permutation, and on the one permutation
the path nodes are not answers to verifier queries. Its three hypotheses on the seed's tags
hold here (`V1RDirectCloseAccSeededPremises`). It holds at `ε = 2`, stated here, and no theorem
proves it below. The bound is a mean over seeds: a deployment with one fixed seed is one point
of it. The uniform half of `V1RDirectCloseAccEvery`, below `2^−54` for a block whose rows from
row 120,278 end within `2^26`, is evidence for the first term and not a premise. A family
within the hypotheses that the game accepts is `V1RDirectCloseAccSeededNonVacuous`. -/
def V1RDirectCloseAccSeeded : Prop :=
  ∀ (base : List ℕ) (circuits : Slots (LaneStepCircuit Q 64 6 20 21 4)) (B : Block Q 4)
    (lays : Slots (LaneLayoutC 21 (2 ^ 20) 64)) (words : Slots (List ℕ)) (s : AccShape),
    RDirectCloseAccSeededFor 9 nine_children base circuits B (idealSidesOf 9 base circuits B)
      lays words
      (fun seed => rIdealLayout 9 nine_children (rWords base seed) seed circuits B
        (rCertTags (rWords base seed)) lays words) s

theorem v1RDirectCloseAccSeeded : V1RDirectCloseAccSeeded := fun base circuits B lays words s =>
  rDirectCloseAccSeeded_of 9 nine_children base circuits B _ lays words _ s

/-- **The same with 10 children.** -/
def V1RDirectCloseAccSeededTen : Prop :=
  ∀ (base : List ℕ) (circuits : Slots (LaneStepCircuit Q 64 6 20 21 4)) (B : Block Q 4)
    (lays : Slots (LaneLayoutC 21 (2 ^ 20) 64)) (words : Slots (List ℕ)) (s : AccShape),
    RDirectCloseAccSeededFor 10 ten_children base circuits B (idealSidesOf 10 base circuits B)
      lays words
      (fun seed => rIdealLayout 10 ten_children (rWords base seed) seed circuits B
        (rCertTags (rWords base seed)) lays words) s

theorem v1RDirectCloseAccSeededTen : V1RDirectCloseAccSeededTen :=
  fun base circuits B lays words s =>
    rDirectCloseAccSeeded_of 10 ten_children base circuits B _ lays words _ s

/-- An honest prover that the game accepts with probability 1, at one parameter list, seed and
any five tags. -/
def HonestAcceptedAt (params : List ℕ) (seed : List UInt8) (T : V1Tags) :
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

theorem honestAcceptedAt (params : List ℕ) (seed : List UInt8) (T : V1Tags) :
    HonestAcceptedAt params seed T := by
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

/-- **The class of provers of `V1RDirectCloseAccSeeded` holds a family that the game accepts
at every seed.** For every base list, circuits and lane words, at the family with 9 children,
the reference block and the shape of the light kind's accumulator: there are an output type
and a map to claims such that for every codes `wire`, some profile, some family of
state-restoration provers with no tape and some `m` have: one machine within the profile
computes the family (`Restorer.Computes`), every prover of it has at most 72 restorations and
at most `m` queries, and the mean over a uniform 32-byte seed of the probability that the
seed's game accepts the prover on Poseidon2 with valid certificates at the bound of `2^49`
exported certificates a kind, for a claim of 66 steps whose final proof holds an accumulator
of the light kind, is 1. So the quantifier of
`OpenSecurity.two_slot_direct_close_poseidon_terms_seeded` at that profile ranges over a family
that reaches the closing lane's openings at every seed. Each of those claims has a run on the
schedule, so the family's own event with `NoValidRun` has probability 0.

The profile is the one of `Restorer.exists_computes`, whose control holds a table over the
seeds. No theorem here computes the honest prover within a profile below a table, which would
take a machine that runs the prover, and the proposition is expected false at a table. So this
target shows that the class is inhabited by an accepted family at some profile, and not that it
is at a profile at which the proposition is plausible.

It is stated for every wire, and no wire exists at this game: a position holds a table, which
has no injective code (`seededSetup_no_wire` in
`tests/V1R/TwoSlotRDirectCloseIdealLaneRegression.lean`). So the statement is over no wire and
shows no family. -/
def V1RDirectCloseAccSeededNonVacuous : Prop :=
  ∀ (base : List ℕ) (circuits : Slots (LaneStepCircuit Q 64 6 20 21 4)) (words : Slots (List ℕ)),
    ∃ (α : Type)
      (claimOf : ∀ seed, α →
        (seededScheme 9 nine_children base circuits chainApp.block
          (idealSidesOf 9 base circuits chainApp.block) (rIdealLays chainApp.block.fields) words
          seed).DirectCloseIdealClaim (rSpot (rWords base seed))),
      ∀ wire : ∀ seed, Restorer.Wire (PermQuery (RoK.Block (ZMod Q) 12 4))
          (RoK.Block (ZMod Q) 12 4)
          (seededSetup 9 nine_children base circuits chainApp.block
            (idealSidesOf 9 base circuits chainApp.block) (rIdealLays chainApp.block.fields) words
            oneAccumulatorShape seed).game α,
        ∃ (attackCost : MachineProfile)
          (prover : ∀ seed, (Fin 0 → Bool) →
            Restorer (PermQuery (RoK.Block (ZMod Q) 12 4)) (RoK.Block (ZMod Q) 12 4)
              (seededSetup 9 nine_children base circuits chainApp.block
                (idealSidesOf 9 base circuits chainApp.block) (rIdealLays chainApp.block.fields)
                words oneAccumulatorShape seed).game α) (m : ℕ),
          Restorer.Computes attackCost 0 wire prover ∧
            (∀ (z : Fin 32 → UInt8) (r : Fin 0 → Bool), (prover (List.ofFn z) r).AtMost 72) ∧
            (∀ (z : Fin 32 → UInt8) (r : Fin 0 → Bool), (prover (List.ofFn z) r).Asks m) ∧
            seedMean 0 (fun z r =>
              prob (PermQuery.answer fieldPermutation) ((prover (List.ofFn z) r).erase [])
                (fun _ y =>
                  (seededScheme 9 nine_children base circuits chainApp.block
                      (idealSidesOf 9 base circuits chainApp.block)
                      (rIdealLays chainApp.block.fields) words (List.ofFn z)).CoinCertified
                    (rSpot (rWords base (List.ofFn z))) (fun _ => 2 ^ 49) Prod.snd
                    (claimOf (List.ofFn z) ∘ Prod.fst) fieldPermutation y ∧
                  (claimOf (List.ofFn z) y.1).1.steps = 66 ∧
                  ∃ p, (claimOf (List.ofFn z) y.1).1.proof = some p ∧
                    p.close.acc .light ≠ none)) = 1

theorem v1RDirectCloseAccSeededNonVacuous : V1RDirectCloseAccSeededNonVacuous := by
  classical
  intro base circuits words
  choose A claim₀ prover₀ m₀ atMost₀ asks₀ sure₀ using fun seed : List UInt8 =>
    honestAcceptedAt (rWords base seed) seed (rCertTags (rWords base seed)) circuits words
  have inhabited : ∀ seed, Nonempty (A seed) := fun seed =>
    Restorer.nonempty_output (prover₀ seed)
  obtain ⟨claimOf, key⟩ : ∃ claimOf : ∀ seed, (Σ seed, A seed) →
      (seededScheme 9 nine_children base circuits chainApp.block
        (idealSidesOf 9 base circuits chainApp.block) (rIdealLays chainApp.block.fields) words
        seed).DirectCloseIdealClaim (rSpot (rWords base seed)),
      ∀ seed a, claimOf seed ⟨seed, a⟩ = claim₀ seed a :=
    ⟨fun seed x => if h : x.1 = seed then claim₀ seed (h ▸ x.2)
      else claim₀ seed (Classical.choice (inhabited seed)), fun seed a => by simp⟩
  refine ⟨Σ seed, A seed, claimOf, fun wire => ?_⟩
  obtain ⟨m, hm⟩ := exists_le_of_fintype fun (z : Fin 32 → UInt8) (_ : Fin 0 → Bool) =>
    m₀ (List.ofFn z)
  obtain ⟨attackCost, computes⟩ := Restorer.exists_computes 0 wire fun seed _ =>
    (prover₀ seed).mapOut (Sigma.mk seed)
  refine ⟨attackCost, _, m, computes, fun z _ => Restorer.atMost_mapOut _ (atMost₀ _),
    fun z r => Restorer.asks_mapOut _ ((asks₀ _).mono (hm z r)),
    (congrArg (seedMean 0) (funext fun z => funext fun _ => ?_)).trans (seedMean_const 0 1)⟩
  rw [Restorer.prob_erase_mapOut, ← sure₀ (List.ofFn z)]
  refine congrArg _ (funext fun _ => funext fun y => ?_)
  simp only [VariantR.CoinCertified, Function.comp, key]

end ProtogaLattice.Tests.TwoSlotRDirectCloseAccOpen

#audit_axioms ProtogaLattice.Exec.IVC.LaneTwoSlotIVC.seededTerms_le_two
#audit_axioms ProtogaLattice.Exec.IVC.LaneTwoSlotIVC.two_slot_direct_close_poseidon_terms_seeded.mono
#audit_axioms ProtogaLattice.Exec.IVC.LaneTwoSlotIVC.poseidon_terms_seeded_two
#audit_axioms ProtogaLattice.Exec.IVC.LaneTwoSlotIVC.poseidon_terms_seeded_of_all_but
#audit_axioms ProtogaLattice.Exec.IVC.LaneTwoSlotIVC.VariantR.DirectCloseCoin.seeded_no_run_of_terms
#audit_axioms ProtogaLattice.Exec.IVC.LaneTwoSlotIVC.VariantR.DirectCloseCoin.poseidon_terms_seeded_false_of_family
#audit_axioms ProtogaLattice.Exec.IVC.LaneTwoSlotIVC.VariantR.DirectCloseCoin.every_prover_no_run_of_terms
#audit_axioms ProtogaLattice.Exec.IVC.LaneTwoSlotIVC.VariantR.DirectCloseCoin.terms_false_of_one_tree
#audit_axioms ProtogaLattice.Exec.IVC.LaneTwoSlotIVC.VariantR.not_isApplicationRun_of_noValidRun
#audit_axioms ProtogaLattice.Compression.Game.Drawn.nonempty
#audit_axioms ProtogaLattice.Compression.Game.Drawn.prob_into_eq
#audit_axioms ProtogaLattice.Compression.Game.exists_le_of_fintype
#audit_axioms ProtogaLattice.Compression.Game.expect_le_of_all_but
#audit_axioms ProtogaLattice.Compression.Game.Restorer.Plays.unique
#audit_axioms ProtogaLattice.Compression.Game.Restorer.Plays.exists_bound
#audit_axioms ProtogaLattice.Exec.IVC.AdaptiveFoldGame.Encoding.encode_injective
#audit_axioms ProtogaLattice.Compression.Game.Restorer.seedBits_ofFn_injective
#audit_axioms ProtogaLattice.Compression.Game.Restorer.exists_computes
#audit_axioms ProtogaLattice.Compression.Game.Restorer.atMost_mapOut
#audit_axioms ProtogaLattice.Compression.Game.Restorer.asks_mapOut
#audit_axioms ProtogaLattice.Compression.Game.Restorer.prob_erase_mapOut
#audit_axioms ProtogaLattice.Compression.Game.Restorer.nonempty_output
#audit_axioms ProtogaLattice.Compression.Game.seedMean_mono
#audit_axioms ProtogaLattice.Compression.Game.seedMean_const
#audit_axioms ProtogaLattice.Compression.Game.seedMean_add
#audit_axioms ProtogaLattice.Compression.Game.seedMean_le_of_all_but
#audit_axioms ProtogaLattice.Tests.TwoSlotRDirectCloseAccOpen.seeded_premises
#audit_axioms ProtogaLattice.Tests.TwoSlotRDirectCloseAccOpen.rDirectCloseAccSeeded_of
#audit_axioms ProtogaLattice.Tests.TwoSlotRDirectCloseAccOpen.v1RDirectCloseAccSeededPremises
#audit_axioms ProtogaLattice.Tests.TwoSlotRDirectCloseAccOpen.v1RDirectCloseAccSeeded
#audit_axioms ProtogaLattice.Tests.TwoSlotRDirectCloseAccOpen.v1RDirectCloseAccSeededTen
#audit_axioms ProtogaLattice.Tests.TwoSlotRDirectCloseAccOpen.honestAcceptedAt
#audit_axioms ProtogaLattice.Tests.TwoSlotRDirectCloseAccOpen.v1RDirectCloseAccSeededNonVacuous
