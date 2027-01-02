import tests.V1R.TwoSlotRDirectCloseTransfer
import tests.V1R.TwoSlotRTen

/-!
# The direct close at v1 with ten children: the hypotheses of its open proposition hold

Decision record: `paper/decisions/DR-044-direct-close.md`.

`tests/V1R/TwoSlotRDirectCloseTransfer.lean` proves that the seven hypotheses of
`OpenSecurity.two_slot_direct_close_transfer` and the soundness of the compiled steps that it
states hold together for the deployed v1 instance with
nine children. This module proves the same for ten children, the other supported count, for
every block that fits from row 120,278.

It does not prove the open proposition, and no theorem derives a statement of another kind from
it.

* `v1InstanceTen`, `v1SchemeTen`: the deployed instance with ten children and its scheme, for a
  seed.
* `V1RDirectCloseTransferPremisesTen`: **the seven hypotheses hold at the deployed instance,
  and its compiled steps are sound.**
* `V1RDirectCloseDeployedHonestTen`: the adversary's class holds an honest machine at the
  deployed instance.
* `V1RDirectCloseDeployedKnowledgeSoundStatementTen`: **the bound of the open proposition at
  the deployed instance**, written out. It is a statement and no theorem proves it.
* `directTransfer_reads_ten`: the open proposition at the deployed instance is the seven
  hypotheses and then the soundness of the compiled steps, `0 ≤ ε`,
  `V1RDirectCloseDeployedHonestTen` and `V1RDirectCloseDeployedKnowledgeSoundStatementTen`.
* `V1RDirectCloseTransferGivesTen`: **at the deployed instance the open proposition holds
  exactly when `0 ≤ ε`, `V1RDirectCloseDeployedHonestTen` and
  `V1RDirectCloseDeployedKnowledgeSoundStatementTen` do**, for every block that fits.
-/

namespace ProtogaLattice.Tests.TwoSlotRDirectCloseTransferTen

open ProtogaLattice ProtogaLattice.Math ProtogaLattice.Protocols ProtogaLattice.Protocols.IVC
  ProtogaLattice.Protocols.TwoSlot ProtogaLattice.Protocols.HashAccumulation
  ProtogaLattice.Protocols.HashAccumulation.CompiledStep ProtogaLattice.RoK
  ProtogaLattice.Exec ProtogaLattice.Exec.IVC
  ProtogaLattice.Exec.IVC.LaneTwoSlotIVC ProtogaLattice.Exec.Circuit
  ProtogaLattice.Exec.Circuit.TwoSlotStep ProtogaLattice.Tests.TwoSlotClosed
  ProtogaLattice.Tests.AccumulationCompiledV1 ProtogaLattice.Tests.CertTagsR
  ProtogaLattice.Tests.AccumulationCompiledR
  ProtogaLattice.Tests.AccumulationStepR
  ProtogaLattice.Tests.TwoSlotRInstance
  ProtogaLattice.Tests.TwoSlotRSteps ProtogaLattice.Tests.TwoSlotRRun
  ProtogaLattice.Tests.TwoSlotRIdeal ProtogaLattice.Tests.TwoSlotRTen
  ProtogaLattice.Tests.TwoSlotRDirectClose ProtogaLattice.Tests.TwoSlotRDirectCloseTransfer

attribute [local instance] fact_nonSquare_v1 fact_towerNonSquare_v1 fact_five_lt_v1
attribute [local instance high] neZero_64
local notation "Q" => Params.v1Modulus

variable (base : List ℕ) (circuits : Slots (LaneStepCircuit Q 64 6 20 21 4))
  (B : Block Q 4) (lays : Slots (LaneLayoutC 21 (2 ^ 20) 64)) (words : Slots (List ℕ))

/-- **The deployed two-slot instance of variant R at v1 with ten children** for a seed: the
parameter words are `base` and then the seed's bytes, the commitment key is derived from the
seed, and the certificate tags are those of the words. -/
noncomputable abbrev v1InstanceTen (seed : List UInt8) :=
  rSteps 10 ten_children (rWords base seed) seed circuits B (rCertTags (rWords base seed))
    (rSideGadgets 10 (rWords base seed) seed circuits B (rCertTags (rWords base seed))) lays
    words

/-- **The deployed scheme of variant R at v1 with ten children** on `v1InstanceTen`. -/
noncomputable abbrev v1SchemeTen (seed : List UInt8) :=
  rScheme 10 ten_children (rWords base seed) seed circuits B (rCertTags (rWords base seed))
    (rSideGadgets 10 (rWords base seed) seed circuits B (rCertTags (rWords base seed))) lays
    words

local notation "𝐗" => v1InstanceTen base circuits B lays words
local notation "𝐑" => v1SchemeTen base circuits B lays words
local notation "𝐃" => v1Deciders base
local notation "𝐋" => fun (seed : List UInt8) (kind : CircuitKind) =>
  rDeployedLayout 10 ten_children (rWords base seed) seed circuits B (rCertTags (rWords base seed))
    lays words kind

open ProtogaLattice.Claims ProtogaLattice.Exec.IVC.AdaptiveFoldGame

/-- **The adversary's class holds an honest machine at the deployed v1 instance of variant R
with ten children and the direct close**: one machine that `attackCost` admits writes, at
every 32-byte seed and every tape, an output that decodes by `claim seed` to a claim of at most
`depth` steps that the clear direct close of the seed's instance accepts on Poseidon2 and that
has a run on the schedule (`VariantR.DirectCloseHonestOutput`). The open proposition states it,
so that it is false at a profile that admits no machine. -/
def V1RDirectCloseDeployedHonestTen
    (claim : ∀ seed, Encoding ((𝐑 seed).DirectCloseClaim (𝐃 seed)))
    (depth : ℕ) (attackCost : MachineProfile) : Prop :=
  HonestWithin attackCost fun seed output =>
    (𝐑 seed).DirectCloseHonestOutput (𝐃 seed) (claim seed) depth output

/-- **The bound that the open proposition of the direct close states at the deployed v1
instance of variant R**: knowledge soundness of the deployed step circuits with ten children and the clear
direct close as final verifier, up to collisions of the fixed sponges, at the error `ε`,
written out. Every machine `A` that `attackCost` admits has a machine `E` that `extractCost`
admits such that, over a uniform 32-byte seed and the two machines' tapes, the chance of this
event is at most `ε`: the output of `A` decodes by `claim seed` to a claim of at most `depth`
steps that the clear direct close of the seed's instance accepts on Poseidon2, and the output
of `E` is neither

* the 8-byte code of the witnesses of a run on the schedule of the claim's length from its first
  state to its last, nor
* the 8-byte code of two lists of equal length that collide under the seed's sponge and that
  the scheme absorbs: two inputs of the state hash, of the lattice digest, of the pending
  digest, of a kind's accumulator digest, or of the export digest.

The proposition has none of the seven hypotheses of
`OpenSecurity.two_slot_direct_close_transfer`. `v1RDirectCloseTransferPremisesTen` proves the
seven at this instance for every block that fits, `120278 + B.rows.length ≤ 2^26`, and no
theorem proves them for a block that does not. Alone it holds at every `ε` at a profile
`attackCost` that admits no machine, which is why the open proposition states `0 ≤ ε` and
`V1RDirectCloseDeployedHonestTen` with it. No theorem proves the three together for an `ε` below
one. -/
def V1RDirectCloseDeployedKnowledgeSoundStatementTen
    (claim : ∀ seed, Encoding ((𝐑 seed).DirectCloseClaim (𝐃 seed)))
    (depth : ℕ) (attackCost extractCost : MachineProfile) (ε : ℚ) : Prop :=
  ∀ (aBits : ℕ → ℕ) (A : Run aBits), attackCost.Admits aBits A →
    ∃ (eBits : ℕ → ℕ) (E : Run eBits), extractCost.Admits eBits E ∧
      advantage 32 (fun seed attackOutput extracted =>
        ∃ c, (claim seed).decode attackOutput = some c ∧ c.steps ≤ depth ∧
          (𝐑 seed).DirectCloseAccepts (𝐃 seed) (Duplex.poseidonZ Q) c ∧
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

/-- **The open proposition of the direct close at the deployed instance is its seven hypotheses
and then four conclusions: the soundness of the compiled steps, `0 ≤ ε`, the honest machine
and then `V1RDirectCloseDeployedKnowledgeSoundStatementTen`.** Both sides are written out: the
left is `OpenSecurity.two_slot_direct_close_transfer` at `v1InstanceTen`, `v1SchemeTen`,
`v1Deciders`, the deployed layouts, the code, the corrector and the error of the compiled
steps, and the right is the implication from the seven hypotheses that `V1RDirectCloseTransferPremisesTen` lists, the
soundness of the compiled steps left out, to the four conclusions. The equation
holds by unfolding and proves neither side. -/
theorem directTransfer_reads_ten
    (claim : ∀ seed, Encoding ((𝐑 seed).DirectCloseClaim (𝐃 seed)))
    (depth : ℕ) (attackCost extractCost : MachineProfile) (ε : ℚ) :
    OpenSecurity.two_slot_direct_close_transfer (fun seed => 𝐗 seed) (fun seed => 𝐑 seed)
        (fun seed => 𝐃 seed) 𝐋 base rStepCode (rStepCorrector RField) rStepError claim depth
        attackCost extractCost ε =
      ((∀ seed, (𝐗 seed).params = base ++ seed.map UInt8.toNat) →
        (∀ seed, 0 < (𝐗 seed).w) →
        Q ≤ 2 ^ 64 →
        (∀ seed kind, (𝐑 seed).StepSound kind (𝐋 seed kind)
          ((𝐑 seed).Certified (Duplex.poseidonZ Q))) →
        (∀ seed kind, (𝐑 seed).StepRanged kind (𝐋 seed kind)) →
        (∀ seed, (𝐗 seed).Compiles (𝐑 seed).steps) →
                (∀ seed kind, directClosePositions ≤ (𝐃 seed kind).queries) →
        (∀ seed kind, ((𝐑 seed).steps kind).SoundWithin rStepCode (rStepCorrector RField) 12
          (rStepError kind)) ∧ 0 ≤ ε ∧
        V1RDirectCloseDeployedHonestTen base circuits B lays words claim depth attackCost ∧
        V1RDirectCloseDeployedKnowledgeSoundStatementTen base circuits B lays words claim depth
          attackCost extractCost ε) :=
  rfl

/-- **The seven hypotheses of `OpenSecurity.two_slot_direct_close_transfer` and the soundness
of the compiled steps that it states hold together at
the deployed v1 instance of variant R** with ten children, for every base list and every block
that fits from row 120,278, with the one error `rStepError` for the compiled steps of all
seeds. The first seven statements are the six hypotheses of
`OpenSecurity.two_slot_recursion_transfer` and the soundness of the compiled steps on the same
family `v1InstanceTen`, and the eighth, the seventh hypothesis, is that each decider of `v1Deciders` opens at least 134
positions. It says that the hypotheses of the open proposition
are met by the deployed instance. It does not prove the proposition, and no theorem assumes the
proposition. -/
def V1RDirectCloseTransferPremisesTen : Prop :=
  ∀ (base : List ℕ) (circuits : Slots (LaneStepCircuit Q 64 6 20 21 4))
    (B : Block Q 4) (lays : Slots (LaneLayoutC 21 (2 ^ 20) 64))
    (words : Slots (List ℕ)), 120278 + B.rows.length ≤ 2 ^ 26 →
    (∀ seed, (v1InstanceTen base circuits B lays words seed).params =
      base ++ seed.map UInt8.toNat) ∧
    (∀ seed, 0 < (v1InstanceTen base circuits B lays words seed).w) ∧
    Q ≤ 2 ^ 64 ∧
    (∀ seed kind, (v1SchemeTen base circuits B lays words seed).StepSound kind
      (rDeployedLayout 10 ten_children (rWords base seed) seed circuits B
        (rCertTags (rWords base seed)) lays words kind)
      ((v1SchemeTen base circuits B lays words seed).Certified (Duplex.poseidonZ Q))) ∧
    (∀ seed kind, (v1SchemeTen base circuits B lays words seed).StepRanged kind
      (rDeployedLayout 10 ten_children (rWords base seed) seed circuits B
        (rCertTags (rWords base seed)) lays words kind)) ∧
    (∀ seed, (v1InstanceTen base circuits B lays words seed).Compiles
      (v1SchemeTen base circuits B lays words seed).steps) ∧
    (∀ seed kind, ((v1SchemeTen base circuits B lays words seed).steps kind).SoundWithin
      rStepCode (rStepCorrector RField) 12 (rStepError kind)) ∧
    ∀ seed kind, directClosePositions ≤ (v1Deciders base seed kind).queries

theorem v1RDirectCloseTransferPremisesTen : V1RDirectCloseTransferPremisesTen := by
  intro base circuits B lays words hR
  refine ⟨fun _ => rfl, fun _ => ?_, ?_,
    fun seed kind => rDeployedSoundTen base seed circuits B lays words hR kind,
    fun _ kind => rDeployed_ranged 10 ten_children _ _ _ _ _ _ _ kind,
    fun _ kind => rSteps_compiles 10 ten_children _ _ _ _ _ _ _ _ kind,
    fun _ kind => rScheme_stepSound 10 ten_children _ _ _ _ _ _ _ _ kind, fun _ _ => le_rfl⟩
  · show 0 < 4
    norm_num
  · rw [Params.v1Modulus_eq]
    norm_num

/-- **What the open proposition of the direct close buys at the deployed instance: exactly
`0 ≤ ε`, `V1RDirectCloseDeployedHonestTen` and
`V1RDirectCloseDeployedKnowledgeSoundStatementTen`.** For every base list, every block that fits
from row 120,278, every encoding of claims, bound on the steps, pair of machine profiles and
error,
`OpenSecurity.two_slot_direct_close_transfer` at the deployed v1 instance of variant R with
ten children and the deciders `v1Deciders` holds if and only if
the error is not negative, the adversary's class holds an honest machine and
`V1RDirectCloseDeployedKnowledgeSoundStatementTen` holds. From left to right the seven hypotheses
are discharged by `v1RDirectCloseTransferPremisesTen`. From right to left they are not read, and
the soundness of the compiled steps is a statement of `v1RDirectCloseTransferPremisesTen`. This is
an equivalence of two unproved statements, it proves neither, and no theorem assumes either. -/
def V1RDirectCloseTransferGivesTen : Prop :=
  ∀ (base : List ℕ) (circuits : Slots (LaneStepCircuit Q 64 6 20 21 4))
    (B : Block Q 4) (lays : Slots (LaneLayoutC 21 (2 ^ 20) 64))
    (words : Slots (List ℕ)), 120278 + B.rows.length ≤ 2 ^ 26 →
    ∀ (claim : ∀ seed, Encoding
        ((v1SchemeTen base circuits B lays words seed).DirectCloseClaim (v1Deciders base seed)))
      (depth : ℕ) (attackCost extractCost : MachineProfile) (ε : ℚ),
      OpenSecurity.two_slot_direct_close_transfer
          (fun seed => v1InstanceTen base circuits B lays words seed)
          (fun seed => v1SchemeTen base circuits B lays words seed)
          (fun seed => v1Deciders base seed)
          (fun seed kind => rDeployedLayout 10 ten_children (rWords base seed) seed circuits B
            (rCertTags (rWords base seed)) lays words kind)
          base rStepCode (rStepCorrector RField) rStepError claim depth attackCost extractCost
                    ε ↔
        0 ≤ ε ∧ V1RDirectCloseDeployedHonestTen base circuits B lays words claim depth attackCost ∧
          V1RDirectCloseDeployedKnowledgeSoundStatementTen base circuits B lays words claim depth
            attackCost extractCost ε

theorem v1RDirectCloseTransferGivesTen : V1RDirectCloseTransferGivesTen := by
  intro base circuits B lays words hR claim depth attackCost extractCost ε
  rw [directTransfer_reads_ten]
  obtain ⟨h1, h2, h3, h4, h5, h6, h7, h8⟩ :=
    v1RDirectCloseTransferPremisesTen base circuits B lays words hR
  exact ⟨fun h => (h h1 h2 h3 h4 h5 h6 h8).2, fun h _ _ _ _ _ _ _ => ⟨h7, h⟩⟩

end ProtogaLattice.Tests.TwoSlotRDirectCloseTransferTen

#audit_axioms ProtogaLattice.Tests.TwoSlotRDirectCloseTransferTen.directTransfer_reads_ten
#audit_axioms ProtogaLattice.Tests.TwoSlotRDirectCloseTransferTen.v1RDirectCloseTransferPremisesTen
#audit_axioms ProtogaLattice.Tests.TwoSlotRDirectCloseTransferTen.v1RDirectCloseTransferGivesTen
