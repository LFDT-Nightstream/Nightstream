import ProtogaLattice.Claims.Security.Open.Security
import tests.V1R.TwoSlotRDirectCloseAccOpen
import tests.V1R.TwoSlotRDirectCloseTransfer
import tests.V1R.TwoSlotRDirectCloseCanonicalCodes
import tests.Meta.AxiomAudit

/-!
# Variant R at its sizes: the open obligation of the table game of the deployed register

Decision record: `paper/decisions/DR-048-ideal-closing-lane.md`.

`OpenSecurity.two_slot_direct_close_compressed_transfer` states the soundness of the
interactive table game of the deployed register with the deployed step circuits, after seven
hypotheses. This file names the proposition at the deployed v1 instance with the constructed
setup `rAccSetup`, and shows that the hypotheses hold together there, so the proposition
there is its three conclusions and no more. It does not prove the proposition.

* `V1RDirectCloseCompressedTransferPremises`: **the seven hypotheses hold at the deployed
  instance.**
* `v1Setup_no_move_code`, `v1Setup_unread`: the moves of the deployed table game have no
  injective code, so the generic proposition takes `Restorer.Codes`, whose moves are read by
  a decoder, and at every codes some family of provers is printed within no profile.
* `V1RDirectCloseCompressedTransfer`: **the open proposition at the deployed instance, at the
  canonical codes** `v1Codes` (`tests.V1R.TwoSlotRDirectCloseCanonicalCodes`). It takes no
  codes and its provers' output is `Unit`.
* `V1RDirectCloseCompressedTransferGives`: at the deployed instance the setup's draws fit
  `2^−119`, the proposition holds exactly when its three conclusions do, it holds at the error
  1 where the class holds an honest family, it is false at a profile with no control and at a
  negative error, every family of sized provers is in the class at some profile, and a family
  with a table past the declared size is in it at none. Such a family is bounded all the same
  (`tests.V1R.TwoSlotRDirectCloseTableCut`), and the class holds an honest family at the
  reference block (`tests.V1R.TwoSlotRDirectCloseCompressedHonest`).
-/

namespace ProtogaLattice.Tests.TwoSlotRDirectCloseCompressedTransfer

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
  ProtogaLattice.Exec.Poseidon2.Pinned
open ProtogaLattice.Claims ProtogaLattice.Tests.TwoSlotRDirectCloseCanonicalCodes

attribute [local instance] fact_nonSquare_v1 fact_towerNonSquare_v1 fact_five_lt_v1
attribute [local instance high] neZero_64
local notation "Q" => Params.v1Modulus

/-- **The seven hypotheses of `OpenSecurity.two_slot_direct_close_compressed_transfer` hold
together at the deployed v1 instance of variant R** with nine children, for every base list and
every block that fits from row 120,278: the seed is in the parameter words, in the four tree
tags `rTreeTags` and in the deciders' tags `directCloseRoot`; each kind's deployed step circuit
is sound for the deployed layout with `Certified` on Poseidon2 and its layout is ranged; the
compiled steps are on the deployed circuits' systems; and each decider opens 134 positions. It
does not prove the proposition, and no theorem assumes the proposition. -/
def V1RDirectCloseCompressedTransferPremises : Prop :=
  ∀ (base : List ℕ) (circuits : Slots (LaneStepCircuit Q 64 6 20 21 4))
    (B : Block Q 4) (lays : Slots (LaneLayoutC 21 (2 ^ 20) 64))
    (words : Slots (List ℕ)), 120278 + B.rows.length ≤ 2 ^ 26 →
    (∀ seed, (v1Instance base circuits B lays words seed).params =
      base ++ seed.map UInt8.toNat) ∧
    (∀ seed kind,
      ((v1Scheme base circuits B lays words seed).steps kind).fresh.leafRoot =
        rTreeTags (v1Instance base circuits B lays words seed).params kind 0 ∧
      ((v1Scheme base circuits B lays words seed).steps kind).fresh.nodeRoot =
        rTreeTags (v1Instance base circuits B lays words seed).params kind 1 ∧
      ((v1Scheme base circuits B lays words seed).steps kind).acc.leafRoot =
        rTreeTags (v1Instance base circuits B lays words seed).params kind 2 ∧
      ((v1Scheme base circuits B lays words seed).steps kind).acc.nodeRoot =
        rTreeTags (v1Instance base circuits B lays words seed).params kind 3) ∧
    (∀ seed kind, (v1Deciders base seed kind).tag =
      directCloseRoot Q (v1Instance base circuits B lays words seed).params kind) ∧
    (∀ seed kind, (v1Scheme base circuits B lays words seed).StepSound kind
      (rDeployedLayout 9 nine_children (rWords base seed) seed circuits B
        (rCertTags (rWords base seed)) lays words kind)
      ((v1Scheme base circuits B lays words seed).Certified fieldPermutation)) ∧
    (∀ seed kind, (v1Scheme base circuits B lays words seed).StepRanged kind
      (rDeployedLayout 9 nine_children (rWords base seed) seed circuits B
        (rCertTags (rWords base seed)) lays words kind)) ∧
    (∀ seed, (v1Instance base circuits B lays words seed).Compiles
      (v1Scheme base circuits B lays words seed).steps) ∧
    ∀ seed kind, directClosePositions ≤ (v1Deciders base seed kind).queries

theorem v1RDirectCloseCompressedTransferPremises : V1RDirectCloseCompressedTransferPremises := by
  intro base circuits B lays words hR
  obtain ⟨h1, -, -, h4, h5, h6, -, h8⟩ :=
    v1RDirectCloseTransferPremises base circuits B lays words hR
  refine ⟨h1, fun _ _ => ⟨rfl, rfl, rfl, rfl⟩, fun _ _ => rfl, fun seed kind => ?_, h5, h6, h8⟩
  rw [coe_fieldPermutation]
  exact h4 seed kind

/-- **The draws of the deployed setup fit `2^−119`** at every seed. -/
theorem v1Setup_fits (base : List ℕ) (circuits : Slots (LaneStepCircuit Q 64 6 20 21 4))
    (B : Block Q 4) (lays : Slots (LaneLayoutC 21 (2 ^ 20) 64)) (words : Slots (List ℕ))
    (s : AccShape) (seed : List UInt8) :
    (v1Setup base circuits B lays words s seed).Fits (1 / 2 ^ 119) :=
  rAccSetup_fits 9 nine_children (rWords base seed) seed circuits B (rCertTags (rWords base seed))
    (rSideGadgets 9 (rWords base seed) seed circuits B (rCertTags (rWords base seed))) lays words
    s

/-- **The moves of the deployed table game have no injective code.** The game's main message
holds a table, a function on `ℕ`, and a position holds that message
(`Restorer.not_injective_of_tables`). So a class of provers over injective codes of the moves
is empty at this game. The open proposition takes `Restorer.Codes`, whose moves are read by a
decoder. -/
theorem v1Setup_no_move_code (base : List ℕ) (circuits : Slots (LaneStepCircuit Q 64 6 20 21 4))
    (B : Block Q 4) (lays : Slots (LaneLayoutC 21 (2 ^ 20) 64)) (words : Slots (List ℕ))
    (s : AccShape) (seed : List UInt8) (α : Type)
    (code : Restorer.Move (PermQuery (RoK.Block (ZMod Q) 12 4))
      (v1Setup base circuits B lays words s seed).game α → List Bool) :
    ¬ Function.Injective code := by
  intro injective
  let S := v1Setup base circuits B lays words s seed
  have f : S.First := (0, fun _ => 0, fun _ => 0, fun _ => none, fun _ _ => 0)
  have x : VariantR.SpotCoins (v1Deciders base seed) := Classical.arbitrary _
  refine Restorer.not_injective_of_tables (A := ZMod Q) (fun W => code
    (.restore (some ⟨some f, some ⟨x, some ⟨fun _ => 0, some ⟨some (⟨0, 0⟩, W), none⟩⟩⟩⟩)))
    fun W W' same => ?_
  have positions := Restorer.Move.restore.inj (injective same)
  cases positions
  rfl

/-- **At every codes of the deployed table game, some family of provers is printed within no
profile.** It has no tape and at most one restoration, and at each seed plays a move that the
seed's decoder leaves unread. So the open proposition at the codes `codes` bounds the families
whose moves `codes` reads, and no codes read every move. -/
theorem v1Setup_unread (base : List ℕ) (circuits : Slots (LaneStepCircuit Q 64 6 20 21 4))
    (B : Block Q 4) (lays : Slots (LaneLayoutC 21 (2 ^ 20) 64)) (words : Slots (List ℕ))
    (s : AccShape) {α : Type}
    (codes : ∀ seed, Restorer.Codes (PermQuery (RoK.Block (ZMod Q) 12 4))
      (RoK.Block (ZMod Q) 12 4) (v1Setup base circuits B lays words s seed).game α) (a : α) :
    ∃ prover : ∀ seed, (Fin 0 → Bool) →
        Restorer (PermQuery (RoK.Block (ZMod Q) 12 4)) (RoK.Block (ZMod Q) 12 4)
          (v1Setup base circuits B lays words s seed).game α,
      (∀ seed r, (prover seed r).AtMost 1) ∧
        ∀ profile : MachineProfile, ¬ Restorer.Prints profile 0 codes prover :=
  Restorer.exists_not_prints
    (fun seed => v1Setup_no_move_code base circuits B lays words s seed α) codes a

/-- **The open proposition of the table game at the deployed v1 instance of variant R**, with
nine children: `OpenSecurity.two_slot_direct_close_compressed_transfer` at the instances
`v1Instance`, the schemes `v1Scheme`, the deciders `v1Deciders`, the constructed setups
`rAccSetup` of a shape, the deployed layouts, the tags `rTreeTags` and `directCloseRoot`,
Poseidon2 as the permutation `Poseidon2.Pinned.fieldPermutation`, and the canonical codes
`v1Codes` at the declared sizes. The setup is not free: it is the constructed one, whose draws
fit `2^−119` (`v1Setup_fits`). The codes are not free: they are the canonical ones, which read
every sized move and under which the view is the events' codes in order (`v1CanonicalCodes`).
The provers' output is `Unit`, because the event reads none. The profile and the error are the
statement's own parameters.

The class is the families that one machine within the profile prints at these codes. It holds
every family of sized provers at some profile (`v1Codes_prints_of_sized`) and no family with a
move past the declared size.

It is the soundness of the interactive table game of the deployed register, for bounded
machines over a sampled seed, and not of the final output. It is assumed and not proved. -/
def V1RDirectCloseCompressedTransfer (base : List ℕ)
    (circuits : Slots (LaneStepCircuit Q 64 6 20 21 4)) (B : Block Q 4)
    (lays : Slots (LaneLayoutC 21 (2 ^ 20) 64)) (words : Slots (List ℕ)) (s : AccShape)
    (attackCost : MachineProfile) (ε : ℕ → ℝ) : Prop :=
  OpenSecurity.two_slot_direct_close_compressed_transfer (σ := fieldPermutation)
    (fun seed => v1Instance base circuits B lays words seed)
    (fun seed => v1Scheme base circuits B lays words seed)
    (fun seed => v1Deciders base seed) (v1Setup base circuits B lays words s)
    (fun seed kind => rDeployedLayout 9 nine_children (rWords base seed) seed circuits B
      (rCertTags (rWords base seed)) lays words kind)
    base rTreeTags (directCloseRoot Q) (v1Codes base circuits B lays words s) attackCost ε

/-- **What the open proposition of the table game says at the deployed instance, and where it
fails.** For every base list, every block that fits from row 120,278, every shape of the
register and profile, at the canonical codes:

* the setup's draws fit `2^−119` at every seed;
* `V1RDirectCloseCompressedTransfer` at an error `ε` holds if and only if `ε` is not negative,
  the class holds an honest family (`DirectCloseCompressedHonest`) and the bound holds
  (`DirectCloseCompressedSound`);
* where the class holds an honest family, it holds at the error 1;
* at a profile with no control it is false at every error;
* at an error with a negative value it is false;
* some family of provers with no tape and one restoration is printed within no profile: one
  whose move the canonical decoder does not read, so its table is past the declared size.

The second is an equivalence of two unproved statements. At the reference block some profile
prints an honest family, so the third applies there
(`V1RDirectCloseCompressedHonest`, `tests.V1R.TwoSlotRDirectCloseCompressedHonest`); that
profile is existential and its machine is a table. The family of the last item has the
experiment of the family with its tables cut at `2^29`, which the proposition bounds
(`V1RDirectCloseTableCut`, `tests.V1R.TwoSlotRDirectCloseTableCut`). No theorem assumes the
proposition. -/
def V1RDirectCloseCompressedTransferGives : Prop :=
  ∀ (base : List ℕ) (circuits : Slots (LaneStepCircuit Q 64 6 20 21 4))
    (B : Block Q 4) (lays : Slots (LaneLayoutC 21 (2 ^ 20) 64))
    (words : Slots (List ℕ)), 120278 + B.rows.length ≤ 2 ^ 26 →
    ∀ (s : AccShape) (attackCost : MachineProfile),
      (∀ seed, (v1Setup base circuits B lays words s seed).Fits (1 / 2 ^ 119)) ∧
      (∀ ε : ℕ → ℝ,
        V1RDirectCloseCompressedTransfer base circuits B lays words s attackCost ε ↔
          (∀ n, 0 ≤ ε n) ∧
            DirectCloseCompressedHonest (σ := fieldPermutation)
              (v1Setup base circuits B lays words s) (v1Codes base circuits B lays words s)
              attackCost ∧
            DirectCloseCompressedSound (σ := fieldPermutation)
              (v1Setup base circuits B lays words s) (v1Codes base circuits B lays words s)
              attackCost ε) ∧
      (DirectCloseCompressedHonest (σ := fieldPermutation)
          (v1Setup base circuits B lays words s) (v1Codes base circuits B lays words s)
          attackCost →
        V1RDirectCloseCompressedTransfer base circuits B lays words s attackCost fun _ => 1) ∧
      (∀ (tape time : Polynomial ℕ) (ε : ℕ → ℝ),
        ¬ V1RDirectCloseCompressedTransfer base circuits B lays words s ⟨0, tape, time⟩ ε) ∧
      (∀ (ε : ℕ → ℝ) (n : ℕ), ε n < 0 →
        ¬ V1RDirectCloseCompressedTransfer base circuits B lays words s attackCost ε) ∧
      ∃ prover : ∀ seed, (Fin 0 → Bool) →
          Restorer (PermQuery (RoK.Block (ZMod Q) 12 4)) (RoK.Block (ZMod Q) 12 4)
            (v1Setup base circuits B lays words s seed).game Unit,
        (∀ seed r, (prover seed r).AtMost 1) ∧
          ∀ profile : MachineProfile,
            ¬ Restorer.Prints profile 0 (v1Codes base circuits B lays words s) prover

theorem v1RDirectCloseCompressedTransferGives : V1RDirectCloseCompressedTransferGives := by
  intro base circuits B lays words hR s attackCost
  obtain ⟨h1, h2, h3, h4, h5, h6, h7⟩ :=
    v1RDirectCloseCompressedTransferPremises base circuits B lays words hR
  exact ⟨v1Setup_fits base circuits B lays words s,
    fun ε => compressed_transfer_iff h1 h2 h3 h4 h5 h6 h7,
    fun honest _ _ _ _ _ _ _ => ⟨fun _ => zero_le_one, honest,
      directCloseCompressedSound_one (σ := fieldPermutation)
        (X := fun seed => v1Instance base circuits B lays words seed)
        (R := fun seed => v1Scheme base circuits B lays words seed)
        (Ds := fun seed => v1Deciders base seed) (v1Setup base circuits B lays words s)
        (v1Codes base circuits B lays words s) attackCost⟩,
    fun tape time ε => compressed_transfer_false_of_no_control h1 h2 h3 h4 h5 h6 h7 tape time,
    fun ε n neg => compressed_transfer_false_of_neg h1 h2 h3 h4 h5 h6 h7 neg,
    v1Setup_unread base circuits B lays words s (v1Codes base circuits B lays words s) ()⟩

end ProtogaLattice.Tests.TwoSlotRDirectCloseCompressedTransfer

#audit_axioms ProtogaLattice.Tests.TwoSlotRDirectCloseCompressedTransfer.v1RDirectCloseCompressedTransferPremises
#audit_axioms ProtogaLattice.Tests.TwoSlotRDirectCloseCompressedTransfer.v1Setup_fits
#audit_axioms ProtogaLattice.Tests.TwoSlotRDirectCloseCompressedTransfer.v1Setup_no_move_code
#audit_axioms ProtogaLattice.Tests.TwoSlotRDirectCloseCompressedTransfer.v1Setup_unread
#audit_axioms ProtogaLattice.Tests.TwoSlotRDirectCloseCompressedTransfer.v1RDirectCloseCompressedTransferGives
#audit_axioms ProtogaLattice.Exec.IVC.LaneTwoSlotIVC.DirectCloseCompressedSound.mono
#audit_axioms ProtogaLattice.Exec.IVC.LaneTwoSlotIVC.directCloseCompressedSound_one
#audit_axioms ProtogaLattice.Exec.IVC.LaneTwoSlotIVC.two_slot_direct_close_compressed_transfer.mono
#audit_axioms ProtogaLattice.Exec.IVC.LaneTwoSlotIVC.compressed_transfer_one
#audit_axioms ProtogaLattice.Exec.IVC.LaneTwoSlotIVC.compressed_transfer_iff
#audit_axioms ProtogaLattice.Exec.IVC.LaneTwoSlotIVC.DirectCloseCompressedSound.certified
#audit_axioms ProtogaLattice.Exec.IVC.LaneTwoSlotIVC.compressed_transfer_false_of_family
