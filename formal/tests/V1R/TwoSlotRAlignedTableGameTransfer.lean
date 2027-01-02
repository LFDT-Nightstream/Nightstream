import ProtogaLattice.Proofs.IVC.Scheme.TwoSlotRTableGameTransfer
import tests.V1R.TwoSlotRDirectCloseCompressedTransfer
import tests.V1R.TwoSlotRFinalAlignedMilestone
import tests.Meta.AxiomAudit

/-!
# Variant R at its sizes: the open obligation of the table game of the register with every
reduction of its message

Decision record: `paper/decisions/DR-051-final-proof-size-reduction.md`, section 19.

`v1_aligned_final_composition` takes the bound of the table game of `rAlignedSolved`
(`TableGameSound`) as a hypothesis. This file names the open proposition
`two_slot_table_game_transfer` at the deployed v1 instance with that register's game and its
canonical codes, and shows that the seven hypotheses hold together there, so the proposition
there is its three conclusions and no more. It does not prove the proposition.
`tests/V1R/TwoSlotRDirectCloseCompressedTransfer.lean` has the same for the first register.

* `v1AlignedSolved_no_move_code`, `v1AlignedSolved_unread`: the moves of the register's game
  have no injective code, and at every codes some family of provers is printed within no
  profile.
* `V1RAlignedTableGameTransfer`: **the open proposition at the deployed instance, at the
  canonical codes** `v1AlignedCodes`.
* `V1RAlignedTableGameTransferGives`: at the deployed instance the register's draws fit
  `2^−119`, the proposition holds exactly when its three conclusions do, its bound is the
  hypothesis `table` of `v1_aligned_final_composition` at those codes, it holds at the error 1
  where the class holds an honest family, it is false at a profile with no control and at a
  negative error, and some family is in the class at no profile.

That the class holds an honest family at these codes is not proved: the canonical codes of
this register have no theorem on sized positions.
-/

namespace ProtogaLattice.Tests.TwoSlotRAlignedTableGameTransfer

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
  ProtogaLattice.Tests.TwoSlotRTransferPremises
  ProtogaLattice.Tests.TwoSlotRDirectClose ProtogaLattice.Tests.TwoSlotRDirectCloseTransfer
  ProtogaLattice.Tests.TwoSlotRDirectCloseCoin
  ProtogaLattice.Tests.TwoSlotRDirectCloseAccSetup
  ProtogaLattice.Tests.TwoSlotRDirectCloseAccHonest
  ProtogaLattice.Tests.TwoSlotRDirectCloseAligned
  ProtogaLattice.Tests.TwoSlotRDirectCloseAlignedHonest
  ProtogaLattice.Tests.TwoSlotRDirectCloseAlignedSolved
  ProtogaLattice.Tests.TwoSlotRDirectCloseAlignedSolvedHonest
  ProtogaLattice.Tests.TwoSlotRBlockFit
  ProtogaLattice.Tests.TwoSlotRFinalComposition
  ProtogaLattice.Exec.Poseidon2.Pinned ProtogaLattice.Exec.IVC.AdaptiveFoldGame
  ProtogaLattice.Exec.IVC.DirectFresh
open ProtogaLattice.Claims ProtogaLattice.Tests.TwoSlotRDirectCloseCanonicalCodes
  ProtogaLattice.Tests.TwoSlotRDirectCloseCompressedTransfer
  ProtogaLattice.Tests.TwoSlotRFinalAlignedSolved ProtogaLattice.Compression.Game.Interaction
  ProtogaLattice.RoK.PermQuery ProtogaLattice.Tests.TwoSlotRFinalAlignedMilestone
  ProtogaLattice.Tests.TwoSlotRDirectCloseAccOpen

attribute [local instance] fact_nonSquare_v1 fact_towerNonSquare_v1 fact_five_lt_v1
attribute [local instance high] neZero_64
local notation "Q" => Params.v1Modulus

/-- **The moves of the game of `rAlignedSolved` have no injective code.** The game's main
message holds a table, a function on `ℕ`, and a position holds that message
(`Restorer.not_injective_of_tables`). -/
theorem v1AlignedSolved_no_move_code (base : List ℕ)
    (circuits : Slots (LaneStepCircuit Q 64 6 20 21 4)) (B : Block Q 4)
    (lays : Slots (LaneLayoutC 21 (2 ^ 20) 64)) (words : Slots (List ℕ)) (s : AccShape)
    {fbase tbase : ℕ} (bases : AlignedBases s.hosted fbase tbase) (seed : List UInt8)
    (α : Type)
    (code : Restorer.Move (PermQuery (RoK.Block (ZMod Q) 12 4))
      (v1AlignedSolved base circuits B lays words s bases seed).game α → List Bool) :
    ¬ Function.Injective code := by
  intro injective
  let S := v1AlignedSetup base circuits B lays words s bases seed
  have f : S.First := (0, fun _ => 0, fun _ => 0, fun _ => none, fun _ _ => 0)
  have x : VariantR.SpotCoins (v1Deciders base seed) := Classical.arbitrary _
  refine Restorer.not_injective_of_tables (A := ZMod Q) (fun W => code
    (.restore (some ⟨some f, some ⟨x, some ⟨fun _ => 0, some ⟨some (⟨0, 0⟩, W), none⟩⟩⟩⟩)))
    fun W W' same => ?_
  have positions := Restorer.Move.restore.inj (injective same)
  cases positions
  rfl

/-- **At every codes of the game of `rAlignedSolved`, some family of provers is printed within
no profile.** It has no tape and at most one restoration, and at each seed plays a move that
the seed's decoder leaves unread. -/
theorem v1AlignedSolved_unread (base : List ℕ)
    (circuits : Slots (LaneStepCircuit Q 64 6 20 21 4)) (B : Block Q 4)
    (lays : Slots (LaneLayoutC 21 (2 ^ 20) 64)) (words : Slots (List ℕ)) (s : AccShape)
    {fbase tbase : ℕ} (bases : AlignedBases s.hosted fbase tbase) {α : Type}
    (codes : ∀ seed, Restorer.Codes (PermQuery (RoK.Block (ZMod Q) 12 4))
      (RoK.Block (ZMod Q) 12 4) (v1AlignedSolved base circuits B lays words s bases seed).game
      α) (a : α) :
    ∃ prover : ∀ seed, (Fin 0 → Bool) →
        Restorer (PermQuery (RoK.Block (ZMod Q) 12 4)) (RoK.Block (ZMod Q) 12 4)
          (v1AlignedSolved base circuits B lays words s bases seed).game α,
      (∀ seed r, (prover seed r).AtMost 1) ∧
        ∀ profile : MachineProfile, ¬ Restorer.Prints profile 0 codes prover :=
  Restorer.exists_not_prints
    (fun seed => v1AlignedSolved_no_move_code base circuits B lays words s bases seed α) codes a

/-- **The open proposition of the table game of `rAlignedSolved` at the deployed v1 instance
of variant R**, with nine children: `two_slot_table_game_transfer` at the instances
`v1Instance`, the schemes `v1Scheme`, the deciders `v1Deciders`, the games of the register
`rAlignedSolved` of a shape on an aligned map with the weights `rAlignedCube` and
`rAlignedTowerCube`, the deployed layouts, the tags `rTreeTags` and `directCloseRoot`,
Poseidon2 as the permutation, and the canonical codes `v1AlignedCodes`. The provers' output is
`Unit`. The profile and the error are the statement's own parameters.

It is the soundness of the interactive table game of the register whose messages
`rAlignedSolved_shape` counts, for bounded machines over a sampled seed, and not of the final
output. It is assumed and not proved. Its third conclusion at an error `ε` is the hypothesis
`table` of `v1_aligned_final_composition` at these codes. -/
def V1RAlignedTableGameTransfer (base : List ℕ)
    (circuits : Slots (LaneStepCircuit Q 64 6 20 21 4)) (B : Block Q 4)
    (lays : Slots (LaneLayoutC 21 (2 ^ 20) 64)) (words : Slots (List ℕ)) (s : AccShape)
    {fbase tbase : ℕ} (bases : AlignedBases s.hosted fbase tbase)
    (attackCost : MachineProfile) (ε : ℕ → ℝ) : Prop :=
  two_slot_table_game_transfer
    (fun seed => v1Instance base circuits B lays words seed)
    (fun seed => v1Scheme base circuits B lays words seed)
    (fun seed => v1Deciders base seed) fieldPermutation
    (fun seed => (v1AlignedSolved base circuits B lays words s bases seed).game)
    (fun seed kind => rDeployedLayout 9 nine_children (rWords base seed) seed circuits B
      (rCertTags (rWords base seed)) lays words kind)
    base rTreeTags (directCloseRoot Q) (v1AlignedCodes base circuits B lays words s bases)
    attackCost ε

/-- **What the open proposition of the table game of `rAlignedSolved` says at the deployed
instance, and where it fails.** For every base list, every block that fits from row 120,278,
every shape of the register, every aligned map and profile, at the canonical codes:

* the register's draws fit `2^−119` at every seed;
* `V1RAlignedTableGameTransfer` at an error `ε` holds if and only if `ε` is not negative, the
  class holds an honest family (`TableGameHonest`) and the bound holds (`TableGameSound`),
  and that bound is the one that `v1_aligned_final_composition` takes at these codes;
* where the class holds an honest family, it holds at the error 1;
* at a profile with no control it is false at every error;
* at an error with a negative value it is false;
* some family of provers with no tape and one restoration is printed within no profile.

The second is an equivalence of two unproved statements. No theorem assumes the
proposition, and no theorem here shows that the class holds an honest family. -/
def V1RAlignedTableGameTransferGives : Prop :=
  ∀ (base : List ℕ) (circuits : Slots (LaneStepCircuit Q 64 6 20 21 4))
    (B : Block Q 4) (lays : Slots (LaneLayoutC 21 (2 ^ 20) 64))
    (words : Slots (List ℕ)), 120278 + B.rows.length ≤ 2 ^ 26 →
    ∀ (s : AccShape) {fbase tbase : ℕ} (bases : AlignedBases s.hosted fbase tbase)
      (attackCost : MachineProfile),
      (∀ seed, (v1AlignedSolved base circuits B lays words s bases seed).split.base.Fits
        (1 / 2 ^ 119)) ∧
      (∀ ε : ℕ → ℝ,
        V1RAlignedTableGameTransfer base circuits B lays words s bases attackCost ε ↔
          (∀ n, 0 ≤ ε n) ∧
            TableGameHonest
              (fun seed => (v1AlignedSolved base circuits B lays words s bases seed).game)
              (v1AlignedCodes base circuits B lays words s bases) attackCost fieldPermutation ∧
            TableGameSound
              (fun seed => (v1AlignedSolved base circuits B lays words s bases seed).game)
              (v1AlignedCodes base circuits B lays words s bases) attackCost fieldPermutation
              ε) ∧
      (TableGameHonest
          (fun seed => (v1AlignedSolved base circuits B lays words s bases seed).game)
          (v1AlignedCodes base circuits B lays words s bases) attackCost fieldPermutation →
        V1RAlignedTableGameTransfer base circuits B lays words s bases attackCost fun _ => 1) ∧
      (∀ (tape time : Polynomial ℕ) (ε : ℕ → ℝ),
        ¬ V1RAlignedTableGameTransfer base circuits B lays words s bases ⟨0, tape, time⟩ ε) ∧
      (∀ (ε : ℕ → ℝ) (n : ℕ), ε n < 0 →
        ¬ V1RAlignedTableGameTransfer base circuits B lays words s bases attackCost ε) ∧
      ∃ prover : ∀ seed, (Fin 0 → Bool) →
          Restorer (PermQuery (RoK.Block (ZMod Q) 12 4)) (RoK.Block (ZMod Q) 12 4)
            (v1AlignedSolved base circuits B lays words s bases seed).game Unit,
        (∀ seed r, (prover seed r).AtMost 1) ∧
          ∀ profile : MachineProfile,
            ¬ Restorer.Prints profile 0 (v1AlignedCodes base circuits B lays words s bases)
              prover

theorem v1RAlignedTableGameTransferGives : V1RAlignedTableGameTransferGives := by
  intro base circuits B lays words hR s fbase tbase bases attackCost
  obtain ⟨h1, h2, h3, h4, h5, h6, h7⟩ :=
    v1RDirectCloseCompressedTransferPremises base circuits B lays words hR
  exact ⟨fun seed => rAlignedSolved_fits 9 nine_children (rWords base seed) seed circuits B
      (rCertTags (rWords base seed))
      (rSideGadgets 9 (rWords base seed) seed circuits B (rCertTags (rWords base seed))) lays
      words s bases _ _,
    fun ε => table_game_transfer_iff h1 h2 h3 h4 h5 h6 h7,
    fun honest => table_game_transfer_one _ _ _ _ _ _ _ _ _ _ _ honest,
    fun tape time ε => table_game_transfer_false_of_no_control h1 h2 h3 h4 h5 h6 h7 tape time,
    fun ε n neg => table_game_transfer_false_of_neg h1 h2 h3 h4 h5 h6 h7 neg,
    v1AlignedSolved_unread base circuits B lays words s bases
      (v1AlignedCodes base circuits B lays words s bases) ()⟩

end ProtogaLattice.Tests.TwoSlotRAlignedTableGameTransfer

#audit_axioms ProtogaLattice.Tests.TwoSlotRAlignedTableGameTransfer.v1AlignedSolved_no_move_code
#audit_axioms ProtogaLattice.Tests.TwoSlotRAlignedTableGameTransfer.v1AlignedSolved_unread
#audit_axioms ProtogaLattice.Tests.TwoSlotRAlignedTableGameTransfer.v1RAlignedTableGameTransferGives
