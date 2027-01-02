import tests.V1R.TwoSlotRVerifier
import tests.V1R.TwoSlotRIdeal
import ProtogaLattice.Claims.Security.Open.Security

/-!
# Variant R at v1: the deployed instance meets the hypotheses of the open proposition on it

Decision record: `paper/decisions/DR-041-refresh-certificate.md`, section 8 (variant R).

`OpenSecurity.two_slot_recursion_transfer` states knowledge soundness of the deployed scheme of
variant R under six hypotheses on a family of instances that a seed keys, and with it that the
compiled steps are sound within a named error, that its own error is not negative and that the
adversary's class holds an honest machine. This module proves
that the six hypotheses and the soundness of the compiled steps hold together for the deployed
v1 instance with nine children: the instance of
every other v1 target of variant R (`AtDeployed`), whose parameter words are a base list and
then the seed's bytes (`rWords`), whose commitment key is derived from that seed, and whose
certificate tags are those of the words (`rCertTags`). The compiled steps of all seeds have one
error, `(N + 5,922) · 2^-120` at `N` queries.

This is non-vacuity of the hypotheses, and it says what the proposition is at the deployed
instance, for every block that fits: an error that is not negative, an honest machine in the
adversary's class (`V1RDeployedHonest`) and the knowledge soundness
`V1RDeployedKnowledgeSound`, with none of the six hypotheses left. It does not prove the open
proposition. `v1RTransferGives`
has it on one side of an equivalence, and no theorem derives a statement of another kind from it.

* `v1Instance`, `v1Scheme`: **the deployed instance of variant R at v1 and its scheme**, for a
  seed.
* `v1Instance_params`: the instance's parameter words are the base list and then the seed's
  bytes.
* `V1RTransferPremises`, `v1RTransferPremises`: **the six hypotheses hold at the deployed
  instance, and its compiled steps are sound** within the error `rStepError` of
  `tests.V1R.TwoSlotRIdeal` for all seeds.
* `V1RDeployedHonest`: the adversary's class holds an honest machine at the deployed instance.
* `V1RDeployedKnowledgeSound`: **the bound of the open proposition at the deployed
  instance**, written out.
* `transfer_reads`: the open proposition at the deployed instance is the six hypotheses and
  then the soundness of the compiled steps, `0 ≤ ε`, `V1RDeployedHonest` and
  `V1RDeployedKnowledgeSound`.
* `V1RTransferGives`, `v1RTransferGives`: **at the deployed instance the open proposition holds
  exactly when `0 ≤ ε`, `V1RDeployedHonest` and `V1RDeployedKnowledgeSound` do**, for every
  block that fits.
-/

namespace ProtogaLattice.Tests.TwoSlotRTransferPremises

open ProtogaLattice ProtogaLattice.Math ProtogaLattice.Protocols ProtogaLattice.Protocols.IVC
  ProtogaLattice.Protocols.TwoSlot ProtogaLattice.Protocols.HashAccumulation
  ProtogaLattice.Protocols.HashAccumulation.CompiledStep ProtogaLattice.RoK
  ProtogaLattice.Exec ProtogaLattice.Exec.IVC
  ProtogaLattice.Exec.IVC.LaneTwoSlotIVC ProtogaLattice.Exec.Circuit
  ProtogaLattice.Exec.Circuit.TwoSlotStep ProtogaLattice.Tests.TwoSlotClosed
  ProtogaLattice.Tests.AccumulationCompiledV1 ProtogaLattice.Tests.CertTagsR
  ProtogaLattice.Tests.AccumulationCompiledR
  ProtogaLattice.Tests.AccumulationStepR ProtogaLattice.Tests.AccVerifierR
  ProtogaLattice.Tests.AccVerifierCount
  ProtogaLattice.Tests.RStepCount ProtogaLattice.Tests.RStepCountTen
  ProtogaLattice.Tests.TwoSlotRInstance
  ProtogaLattice.Tests.TwoSlotRSteps ProtogaLattice.Tests.TwoSlotRRun
  ProtogaLattice.Tests.TwoSlotRIdeal

attribute [local instance] fact_nonSquare_v1 fact_towerNonSquare_v1 fact_five_lt_v1
attribute [local instance high] neZero_64
local notation "Q" => Params.v1Modulus

variable (base : List ℕ) (circuits : Slots (LaneStepCircuit Q 64 6 20 21 4))
  (B : Block Q 4) (lays : Slots (LaneLayoutC 21 (2 ^ 20) 64)) (words : Slots (List ℕ))

/-- **The deployed two-slot instance of variant R at v1** for a seed, with nine children: the
parameter words are `base` and then the seed's bytes, the commitment key is derived from the
seed, and the certificate tags are those of the words. -/
noncomputable abbrev v1Instance (seed : List UInt8) :=
  rSteps 9 nine_children (rWords base seed) seed circuits B (rCertTags (rWords base seed))
    (rSideGadgets 9 (rWords base seed) seed circuits B (rCertTags (rWords base seed))) lays words

/-- **The deployed scheme of variant R at v1** on `v1Instance`. -/
noncomputable abbrev v1Scheme (seed : List UInt8) :=
  rScheme 9 nine_children (rWords base seed) seed circuits B (rCertTags (rWords base seed))
    (rSideGadgets 9 (rWords base seed) seed circuits B (rCertTags (rWords base seed))) lays words

/-- **The deployed instance's parameter words are the base list and then the seed's bytes**,
the form that the open propositions of variant R ask of a family that a seed keys. -/
theorem v1Instance_params (seed : List UInt8) :
    (v1Instance base circuits B lays words seed).params = base ++ seed.map UInt8.toNat :=
  rfl

local notation "𝐗" => v1Instance base circuits B lays words
local notation "𝐑" => v1Scheme base circuits B lays words
local notation "𝐋" => fun (seed : List UInt8) (kind : CircuitKind) =>
  rDeployedLayout 9 nine_children (rWords base seed) seed circuits B (rCertTags (rWords base seed))
    lays words kind

open ProtogaLattice.Claims ProtogaLattice.Exec.IVC.AdaptiveFoldGame

/-- **The adversary's class holds an honest machine at the deployed v1 instance of variant R**:
one machine that `attackCost` admits writes, at every 32-byte seed and every tape, an output
that decodes by `claim seed` to a claim of at most `depth` steps that the deployed final
verifier of the seed's instance accepts on Poseidon2 and that has a run on the schedule
(`VariantR.HonestOutput`). The open proposition states it, so that it is false at a profile
that admits no machine. -/
def V1RDeployedHonest
    (claim : ∀ seed, Encoding (Claim (𝐑 seed).types
      (Slots (𝐗 seed).shape.AccWitness × (𝐑 seed).Final)))
    (depth : ℕ) (attackCost : MachineProfile) : Prop :=
  HonestWithin attackCost fun seed output => (𝐑 seed).HonestOutput (claim seed) depth output

/-- **The bound that the open proposition states at the deployed v1 instance of variant R**:
knowledge soundness of the deployed scheme with nine children up to collisions of its fixed sponges, at
the error `ε`, written out. Every machine `A` that `attackCost` admits has a machine `E` that
`extractCost` admits such that, over a uniform 32-byte seed and the two machines' tapes, the
chance of this event is at most `ε`: the output of `A` decodes by `claim seed` to a claim of at
most `depth` steps that the deployed final verifier of the seed's instance accepts on
Poseidon2, and the output of `E` is neither

* the 8-byte code of the witnesses of a run on the schedule of the claim's length from its first
  state to its last, nor
* the 8-byte code of two lists of equal length that collide under the seed's sponge and that
  the scheme absorbs: two inputs of the state hash, of the lattice digest, of the pending
  digest, of a kind's accumulator digest, or of the export digest.

The proposition has none of the six hypotheses of
`OpenSecurity.two_slot_recursion_transfer`. `v1RTransferPremises` proves the six at this
instance for every block that fits, `120278 + B.rows.length ≤ 2^26`, and no theorem proves them
for a block that does not. Alone it holds at every `ε` at a profile `attackCost` that admits no
machine, which is why the open proposition states `0 ≤ ε` and `V1RDeployedHonest` with it. No
theorem proves the three together for an `ε` below one. -/
def V1RDeployedKnowledgeSound
    (claim : ∀ seed, Encoding (Claim (𝐑 seed).types
      (Slots (𝐗 seed).shape.AccWitness × (𝐑 seed).Final)))
    (depth : ℕ) (attackCost extractCost : MachineProfile) (ε : ℚ) : Prop :=
  ∀ (aBits : ℕ → ℕ) (A : Run aBits), attackCost.Admits aBits A →
    ∃ (eBits : ℕ → ℕ) (E : Run eBits), extractCost.Admits eBits E ∧
      advantage 32 (fun seed attackOutput extracted =>
        ∃ c, (claim seed).decode attackOutput = some c ∧ c.steps ≤ depth ∧
          (𝐑 seed).RAccepts (Duplex.poseidonZ Q) c ∧
          ¬ ((∃ ws : List (Fin (𝐗 seed).ww → Fin Q),
              extracted = seedBits (Duplex.bytesOfElems (ws.flatMap List.ofFn)) ∧
                ws.length = c.steps ∧ (𝐑 seed).ScheduledRun Protocols.TwoSlot.base c.z0 ws ∧
                ws.foldl (𝐑 seed).scheme.step c.z0 = c.zn) ∨
            ∃ a b : List (Fin Q), extracted = seedBits (Duplex.bytesOfElems (a ++ b)) ∧
              a.length = b.length ∧
              ((Duplex.HashCollision (𝐗 seed).sponge (𝐑 seed).stateTag (𝐗 seed).w a b ∧
                  ∃ x y, a = (𝐑 seed).stateElems x ∧ b = (𝐑 seed).stateElems y) ∨
                (Duplex.HashCollision (𝐗 seed).sponge (𝐗 seed).digestTag 4 a b ∧
                  ∃ x y, a = (𝐗 seed).digestInput x ∧ b = (𝐗 seed).digestInput y) ∨
                (Duplex.HashCollision (𝐗 seed).sponge (𝐑 seed).pendTag 4 a b ∧
                  ∃ x y, a = (𝐑 seed).pendInput x ∧ b = (𝐑 seed).pendInput y) ∨
                (∃ kind,
                  Duplex.HashCollision (𝐗 seed).sponge ((𝐑 seed).accTag kind) 4 a b ∧
                    ∃ x y, a = (𝐑 seed).accInput kind x ∧ b = (𝐑 seed).accInput kind y) ∨
                (Duplex.HashCollision (𝐗 seed).sponge (𝐑 seed).expTag 4 a b ∧
                  ∃ kind x y,
                    a = (𝐑 seed).expInput kind x ∧ b = (𝐑 seed).expInput kind y)))) A E ≤ ε

/-- **The open proposition at the deployed instance is its six hypotheses and then four
conclusions.** Both sides are written out: the left is
`OpenSecurity.two_slot_recursion_transfer` at `v1Instance`, `v1Scheme`, the deployed layouts,
the code, the corrector and the error of the compiled steps, and the right is the implication
from the first six statements that `V1RTransferPremises` lists, in order, to its seventh, the
soundness of the compiled steps, with `0 ≤ ε`, `V1RDeployedHonest` and
`V1RDeployedKnowledgeSound`. The equation holds by unfolding and proves neither side. -/
theorem transfer_reads (claim : ∀ seed, Encoding (Claim (𝐑 seed).types
      (Slots (𝐗 seed).shape.AccWitness × (𝐑 seed).Final)))
    (depth : ℕ) (attackCost extractCost : MachineProfile) (ε : ℚ) :
    OpenSecurity.two_slot_recursion_transfer (fun seed => 𝐗 seed) (fun seed => 𝐑 seed) 𝐋 base
        rStepCode (rStepCorrector RField) rStepError claim depth attackCost extractCost ε =
      ((∀ seed, (𝐗 seed).params = base ++ seed.map UInt8.toNat) →
        (∀ seed, 0 < (𝐗 seed).w) →
        Q ≤ 2 ^ 64 →
        (∀ seed kind, (𝐑 seed).StepSound kind (𝐋 seed kind)
          ((𝐑 seed).Certified (Duplex.poseidonZ Q))) →
        (∀ seed kind, (𝐑 seed).StepRanged kind (𝐋 seed kind)) →
        (∀ seed, (𝐗 seed).Compiles (𝐑 seed).steps) →
        (∀ seed kind, ((𝐑 seed).steps kind).SoundWithin rStepCode (rStepCorrector RField) 12
          (rStepError kind)) ∧ 0 ≤ ε ∧
        V1RDeployedHonest base circuits B lays words claim depth attackCost ∧
        V1RDeployedKnowledgeSound base circuits B lays words claim depth attackCost
          extractCost ε) :=
  rfl

/-- **The six hypotheses of `OpenSecurity.two_slot_recursion_transfer` and the soundness of the
compiled steps that it states hold together at the
deployed v1 instance of variant R** with nine children, for every base list and every block
that fits from row 120,278, with the one error `rStepError` for the compiled steps of all
seeds. The family is `v1Instance`: the instance of the other v1 targets, keyed by its seed. This
says that the hypotheses of the open proposition are met by the deployed instance and that its
first conclusion holds there. It does not
prove the proposition, and no theorem assumes the proposition. -/
def V1RTransferPremises : Prop :=
  ∀ (base : List ℕ) (circuits : Slots (LaneStepCircuit Q 64 6 20 21 4))
    (B : Block Q 4) (lays : Slots (LaneLayoutC 21 (2 ^ 20) 64))
    (words : Slots (List ℕ)), 120278 + B.rows.length ≤ 2 ^ 26 →
    (∀ seed, (v1Instance base circuits B lays words seed).params =
      base ++ seed.map UInt8.toNat) ∧
    (∀ seed, 0 < (v1Instance base circuits B lays words seed).w) ∧
    Q ≤ 2 ^ 64 ∧
    (∀ seed kind, (v1Scheme base circuits B lays words seed).StepSound kind
      (rDeployedLayout 9 nine_children (rWords base seed) seed circuits B
        (rCertTags (rWords base seed)) lays words kind)
      ((v1Scheme base circuits B lays words seed).Certified (Duplex.poseidonZ Q))) ∧
    (∀ seed kind, (v1Scheme base circuits B lays words seed).StepRanged kind
      (rDeployedLayout 9 nine_children (rWords base seed) seed circuits B
        (rCertTags (rWords base seed)) lays words kind)) ∧
    (∀ seed, (v1Instance base circuits B lays words seed).Compiles
      (v1Scheme base circuits B lays words seed).steps) ∧
    ∀ seed kind, ((v1Scheme base circuits B lays words seed).steps kind).SoundWithin
      rStepCode (rStepCorrector RField) 12 (rStepError kind)

theorem v1RTransferPremises : V1RTransferPremises := by
  intro base circuits B lays words hR
  refine ⟨fun _ => rfl, fun _ => ?_, ?_,
    fun seed kind => rDeployedSound base seed circuits B lays words hR kind,
    fun _ kind => rDeployed_ranged 9 nine_children _ _ _ _ _ _ _ kind,
    fun _ kind => rSteps_compiles 9 nine_children _ _ _ _ _ _ _ _ kind,
    fun _ kind => rScheme_stepSound 9 nine_children _ _ _ _ _ _ _ _ kind⟩
  · show 0 < 4
    norm_num
  · rw [Params.v1Modulus_eq]
    norm_num


/-- **What the open proposition buys at the deployed instance: exactly `0 ≤ ε`,
`V1RDeployedHonest` and `V1RDeployedKnowledgeSound`.** For every base list, every block that
fits from row 120,278,
every encoding of claims, bound on the steps, pair of machine profiles and error,
`OpenSecurity.two_slot_recursion_transfer` at the deployed v1 instance of variant R with nine
children holds if and only if the error is not negative, the adversary's class holds an honest
machine and `V1RDeployedKnowledgeSound` holds. From left to right the six
hypotheses are discharged by `v1RTransferPremises`. From right to left they are not read, and
the soundness of the compiled steps is the seventh statement of `v1RTransferPremises`. So at
this instance the open proposition is the knowledge soundness of the deployed scheme up to
collisions of its fixed sponges at a class with an honest machine, with none of the six
hypotheses left, and no theorem proves it at an `ε` below one:
this is an equivalence of two unproved statements, it proves neither, and no theorem assumes
either. -/
def V1RTransferGives : Prop :=
  ∀ (base : List ℕ) (circuits : Slots (LaneStepCircuit Q 64 6 20 21 4))
    (B : Block Q 4) (lays : Slots (LaneLayoutC 21 (2 ^ 20) 64))
    (words : Slots (List ℕ)), 120278 + B.rows.length ≤ 2 ^ 26 →
    ∀ (claim : ∀ seed, Encoding (Claim (v1Scheme base circuits B lays words seed).types
        (Slots (v1Instance base circuits B lays words seed).shape.AccWitness ×
          (v1Scheme base circuits B lays words seed).Final)))
      (depth : ℕ) (attackCost extractCost : MachineProfile) (ε : ℚ),
      OpenSecurity.two_slot_recursion_transfer
          (fun seed => v1Instance base circuits B lays words seed)
          (fun seed => v1Scheme base circuits B lays words seed)
          (fun seed kind => rDeployedLayout 9 nine_children (rWords base seed) seed circuits B
            (rCertTags (rWords base seed)) lays words kind)
          base rStepCode (rStepCorrector RField) rStepError claim depth attackCost extractCost
          ε ↔
        0 ≤ ε ∧ V1RDeployedHonest base circuits B lays words claim depth attackCost ∧
          V1RDeployedKnowledgeSound base circuits B lays words claim depth attackCost
            extractCost ε

theorem v1RTransferGives : V1RTransferGives := by
  intro base circuits B lays words hR claim depth attackCost extractCost ε
  rw [transfer_reads]
  obtain ⟨h1, h2, h3, h4, h5, h6, h7⟩ := v1RTransferPremises base circuits B lays words hR
  exact ⟨fun h => (h h1 h2 h3 h4 h5 h6).2, fun h _ _ _ _ _ _ => ⟨h7, h⟩⟩

end ProtogaLattice.Tests.TwoSlotRTransferPremises

#audit_axioms ProtogaLattice.Tests.TwoSlotRTransferPremises.v1Instance_params
#audit_axioms ProtogaLattice.Tests.TwoSlotRTransferPremises.transfer_reads
#audit_axioms ProtogaLattice.Tests.TwoSlotRTransferPremises.v1RTransferPremises
#audit_axioms ProtogaLattice.Tests.TwoSlotRTransferPremises.v1RTransferGives
