import ProtogaLattice.Proofs.IVC.Scheme.TwoSlotRTableGameTransfer
import tests.V1R.TwoSlotRDirectCloseCompressedTransfer
import tests.V1R.TwoSlotRFinalFreeHonest
import tests.V1R.TwoSlotRFinalAlignedHonest
import tests.V1R.TwoSlotRAlignedTableGameTransfer
import tests.Meta.AxiomAudit

/-!
# Variant R at its sizes: the open obligation of the table game on any first table of the
aligned blocks, and the profile at which it holds at the error 1

Decision record: `paper/decisions/DR-051-final-proof-size-reduction.md`, section 22.

`v1_free_final_composition` takes the bound of the table game on any first table
(`TableGameSound`) as a hypothesis. This file names the open proposition
`two_slot_table_game_transfer` at the deployed v1 instance with that game and its canonical
codes, as `tests/V1R/TwoSlotRAlignedTableGameTransfer.lean` does for the game of
`rAlignedSolved`, and shows that at the reference block the proposition holds at the error 1
at some profile, for this game and for that one. It does not prove the proposition at an
error below 1.

* `v1FreeSolved_no_move_code`, `v1FreeSolved_unread`: the moves of the game have no
  injective code, and at every codes some family of provers is printed within no profile.
* `V1RFreeTableGameTransfer`: **the open proposition at the deployed instance, at the
  canonical codes** `v1FreeCodes`.
* `V1RFreeTableGameTransferGives`: at the deployed instance the register's draws fit
  `2^−119`, the proposition holds exactly when its three conclusions do, it holds at the
  error 1 where the class holds an honest family, it is false at a profile with no control
  and at a negative error, and some family is in the class at no profile.
* `v1RFreeTableGameTransfer_one`, `v1RAlignedTableGameTransfer_one`: **at the reference block
  the class of some profile holds an honest family, so the proposition holds there at the
  error 1**, from the honest families of `v1_free_truncated_classes_honest` and
  `v1_aligned_truncated_classes_honest`.

The bound of the proposition at the error 1 says nothing. What the last two theorems add is
its second conclusion: the class of provers that the bound ranges over is not empty at that
profile. The profile is the one of `v1FreeCodes_prints_of_sized`: a table of the family's
moves, with no stated bound on its control.
-/

namespace ProtogaLattice.Tests.TwoSlotRFreeTableGameTransfer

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
  ProtogaLattice.Tests.TwoSlotRFinalFreeSolved ProtogaLattice.Compression.Game.Interaction
  ProtogaLattice.RoK.PermQuery ProtogaLattice.Tests.TwoSlotRFinalFreeMilestone
  ProtogaLattice.Tests.TwoSlotRFinalAlignedSolved ProtogaLattice.Tests.TwoSlotRFinalAlignedMilestone
  ProtogaLattice.Tests.TwoSlotRDirectCloseAlignedFreeRegister
  ProtogaLattice.Tests.TwoSlotRDirectCloseAccOpen

open ProtogaLattice.Tests.TwoSlotRDirectCloseAlignedGroups

attribute [local instance] fact_nonSquare_v1 fact_towerNonSquare_v1 fact_five_lt_v1
attribute [local instance high] neZero_64
local notation "Q" => Params.v1Modulus

/-- **The moves of the game on any first table have no injective code.** The game's main
message holds a table, a function on `ℕ`, and a position holds that message
(`Restorer.not_injective_of_tables`). -/
theorem v1FreeSolved_no_move_code (base : List ℕ)
    (circuits : Slots (LaneStepCircuit Q 64 6 20 21 4)) (B : Block Q 4)
    (lays : Slots (LaneLayoutC 21 (2 ^ 20) 64)) (words : Slots (List ℕ)) (μ : AlignedMap) (s : AccShape) (host : Hosts μ s) (seed : List UInt8)
    (α : Type)
    (code : Restorer.Move (PermQuery (RoK.Block (ZMod Q) 12 4))
      (v1FreeSolved base circuits B lays words μ s host seed).game α → List Bool) :
    ¬ Function.Injective code := by
  intro injective
  let S := v1FreeSetup base circuits B lays words μ s host seed
  have f : S.First := ⟨0, fun _ => 0, fun _ => 0, fun _ => none, fun _ _ => 0, fun _ => 0⟩
  have x : VariantR.SpotCoins (v1Deciders base seed) := Classical.arbitrary _
  refine Restorer.not_injective_of_tables (A := ZMod Q) (fun W => code
    (.restore (some ⟨some f, some ⟨x, some ⟨fun _ => 0, some ⟨some (⟨0, 0⟩, W), none⟩⟩⟩⟩)))
    fun W W' same => ?_
  have positions := Restorer.Move.restore.inj (injective same)
  cases positions
  rfl

/-- **At every codes of the game on any first table, some family of provers is printed within
no profile.** It has no tape and at most one restoration, and at each seed plays a move that
the seed's decoder leaves unread. -/
theorem v1FreeSolved_unread (base : List ℕ)
    (circuits : Slots (LaneStepCircuit Q 64 6 20 21 4)) (B : Block Q 4)
    (lays : Slots (LaneLayoutC 21 (2 ^ 20) 64)) (words : Slots (List ℕ)) (μ : AlignedMap) (s : AccShape) (host : Hosts μ s) {α : Type}
    (codes : ∀ seed, Restorer.Codes (PermQuery (RoK.Block (ZMod Q) 12 4))
      (RoK.Block (ZMod Q) 12 4) (v1FreeSolved base circuits B lays words μ s host seed).game
      α) (a : α) :
    ∃ prover : ∀ seed, (Fin 0 → Bool) →
        Restorer (PermQuery (RoK.Block (ZMod Q) 12 4)) (RoK.Block (ZMod Q) 12 4)
          (v1FreeSolved base circuits B lays words μ s host seed).game α,
      (∀ seed r, (prover seed r).AtMost 1) ∧
        ∀ profile : MachineProfile, ¬ Restorer.Prints profile 0 codes prover :=
  Restorer.exists_not_prints
    (fun seed => v1FreeSolved_no_move_code base circuits B lays words μ s host seed α) codes a

/-- **The open proposition of the table game on any first table at the deployed v1 instance
of variant R**, with nine children: `two_slot_table_game_transfer` at the instances
`v1Instance`, the schemes `v1Scheme`, the deciders `v1Deciders`, the games of the register
`rAlignedFreeSolved` of a shape on an aligned map with the weights `rAlignedCube` and
`rAlignedTowerCube`, the deployed layouts, the tags `rTreeTags` and `directCloseRoot`,
Poseidon2 as the permutation, and the canonical codes `v1FreeCodes`. The provers' output is
`Unit`. The profile and the error are the statement's own parameters.

It is the soundness of the interactive table game of the register whose messages
`rAlignedFreeWire` counts, for bounded machines over a sampled seed, and not of the final
output. It is assumed and not proved. Its third conclusion at an error `ε` is the hypothesis
`table` of `v1_free_final_composition` at these codes. -/
def V1RFreeTableGameTransfer (base : List ℕ)
    (circuits : Slots (LaneStepCircuit Q 64 6 20 21 4)) (B : Block Q 4)
    (lays : Slots (LaneLayoutC 21 (2 ^ 20) 64)) (words : Slots (List ℕ)) (μ : AlignedMap) (s : AccShape) (host : Hosts μ s)
    (attackCost : MachineProfile) (ε : ℕ → ℝ) : Prop :=
  two_slot_table_game_transfer
    (fun seed => v1Instance base circuits B lays words seed)
    (fun seed => v1Scheme base circuits B lays words seed)
    (fun seed => v1Deciders base seed) fieldPermutation
    (fun seed => (v1FreeSolved base circuits B lays words μ s host seed).game)
    (fun seed kind => rDeployedLayout 9 nine_children (rWords base seed) seed circuits B
      (rCertTags (rWords base seed)) lays words kind)
    base rTreeTags (directCloseRoot Q) (v1FreeCodes base circuits B lays words μ s host)
    attackCost ε

/-- **What the open proposition of the table game on any first table says at the deployed
instance, and where it fails.** For every base list, every block that fits from row 120,278,
every shape of the register, every aligned map and profile, at the canonical codes:

* the register's draws fit `2^−119` at every seed;
* `V1RFreeTableGameTransfer` at an error `ε` holds if and only if `ε` is not negative, the
  class holds an honest family (`TableGameHonest`) and the bound holds (`TableGameSound`),
  and that bound is the one that `v1_free_final_composition` takes at these codes;
* where the class holds an honest family, it holds at the error 1;
* at a profile with no control it is false at every error;
* at an error with a negative value it is false;
* some family of provers with no tape and one restoration is printed within no profile.

The second is an equivalence of two unproved statements. No theorem assumes the
proposition. `v1RFreeTableGameTransfer_one` shows that the class of some profile holds an
honest family at the reference block. -/
def V1RFreeTableGameTransferGives : Prop :=
  ∀ (base : List ℕ) (circuits : Slots (LaneStepCircuit Q 64 6 20 21 4))
    (B : Block Q 4) (lays : Slots (LaneLayoutC 21 (2 ^ 20) 64))
    (words : Slots (List ℕ)), 120278 + B.rows.length ≤ 2 ^ 26 →
    ∀ (μ : AlignedMap) (s : AccShape) (host : Hosts μ s)
      (attackCost : MachineProfile),
      (∀ seed, (v1FreeSolved base circuits B lays words μ s host seed).split.base.Fits
        (1 / 2 ^ 119)) ∧
      (∀ ε : ℕ → ℝ,
        V1RFreeTableGameTransfer base circuits B lays words μ s host attackCost ε ↔
          (∀ n, 0 ≤ ε n) ∧
            TableGameHonest
              (fun seed => (v1FreeSolved base circuits B lays words μ s host seed).game)
              (v1FreeCodes base circuits B lays words μ s host) attackCost fieldPermutation ∧
            TableGameSound
              (fun seed => (v1FreeSolved base circuits B lays words μ s host seed).game)
              (v1FreeCodes base circuits B lays words μ s host) attackCost fieldPermutation
              ε) ∧
      (TableGameHonest
          (fun seed => (v1FreeSolved base circuits B lays words μ s host seed).game)
          (v1FreeCodes base circuits B lays words μ s host) attackCost fieldPermutation →
        V1RFreeTableGameTransfer base circuits B lays words μ s host attackCost fun _ => 1) ∧
      (∀ (tape time : Polynomial ℕ) (ε : ℕ → ℝ),
        ¬ V1RFreeTableGameTransfer base circuits B lays words μ s host ⟨0, tape, time⟩ ε) ∧
      (∀ (ε : ℕ → ℝ) (n : ℕ), ε n < 0 →
        ¬ V1RFreeTableGameTransfer base circuits B lays words μ s host attackCost ε) ∧
      ∃ prover : ∀ seed, (Fin 0 → Bool) →
          Restorer (PermQuery (RoK.Block (ZMod Q) 12 4)) (RoK.Block (ZMod Q) 12 4)
            (v1FreeSolved base circuits B lays words μ s host seed).game Unit,
        (∀ seed r, (prover seed r).AtMost 1) ∧
          ∀ profile : MachineProfile,
            ¬ Restorer.Prints profile 0 (v1FreeCodes base circuits B lays words μ s host)
              prover

theorem v1RFreeTableGameTransferGives : V1RFreeTableGameTransferGives := by
  intro base circuits B lays words hR μ s host attackCost
  obtain ⟨h1, h2, h3, h4, h5, h6, h7⟩ :=
    v1RDirectCloseCompressedTransferPremises base circuits B lays words hR
  exact ⟨fun seed => rAlignedFreeSolved_fits 9 nine_children (rWords base seed) seed circuits B
      (rCertTags (rWords base seed))
      (rSideGadgets 9 (rWords base seed) seed circuits B (rCertTags (rWords base seed))) lays
      words μ s host _ _,
    fun ε => table_game_transfer_iff h1 h2 h3 h4 h5 h6 h7,
    fun honest => table_game_transfer_one _ _ _ _ _ _ _ _ _ _ _ honest,
    fun tape time ε => table_game_transfer_false_of_no_control h1 h2 h3 h4 h5 h6 h7 tape time,
    fun ε n neg => table_game_transfer_false_of_neg h1 h2 h3 h4 h5 h6 h7 neg,
    v1FreeSolved_unread base circuits B lays words μ s host
      (v1FreeCodes base circuits B lays words μ s host) ()⟩

/-- **At the reference block, the open proposition of the table game on any first table
holds at the error 1 at some profile.** For every aligned map and every shape of the register
that hosts an accumulator, the class of some profile holds an honest family at the canonical
codes (`v1_free_truncated_classes_honest`), and the proposition holds at that profile at the
error 1. The bound at the error 1 says nothing: the theorem shows that the class of provers
is not empty there. The profile's machine is a table of the family's moves. -/
theorem v1RFreeTableGameTransfer_one (base : List ℕ)
    (circuits : Slots (LaneStepCircuit Q 64 6 20 21 4)) (words : Slots (List ℕ))
    (μ : AlignedMap) (s : AccShape) (host : Hosts μ s) (hosted : 1 ≤ s.hosted) :
    ∃ profile : MachineProfile,
      TableGameHonest
          (fun seed => (v1FreeSolved base circuits chainApp.block (rLays chainApp.block.fields)
            words μ s host seed).game)
          (v1FreeCodes base circuits chainApp.block (rLays chainApp.block.fields) words μ s host)
          profile fieldPermutation ∧
        V1RFreeTableGameTransfer base circuits chainApp.block (rLays chainApp.block.fields)
          words μ s host profile fun _ => 1 := by
  obtain ⟨profile, -, honest⟩ :=
    ProtogaLattice.Tests.TwoSlotRFinalFreeHonest.v1_free_truncated_classes_honest base circuits
      words μ s host (fun _ : List UInt8 => ()) hosted
  exact ⟨profile, honest, table_game_transfer_one _ _ _ _ _ _ _ _ _ _ _ honest⟩

/-- **At the reference block, the open proposition of the table game of `rAlignedSolved`
holds at the error 1 at some profile**, for every shape of the register that hosts an
accumulator and every aligned map with room (`v1_aligned_truncated_classes_honest`). -/
theorem v1RAlignedTableGameTransfer_one (base : List ℕ)
    (circuits : Slots (LaneStepCircuit Q 64 6 20 21 4)) (words : Slots (List ℕ))
    (s : AccShape) {fbase tbase : ℕ} (bases : AlignedBases s.hosted fbase tbase)
    (hosted : 1 ≤ s.hosted) (room : tbase + 2 ^ 19 + (103974891 + 69 * 154) ≤ 2 ^ 29) :
    ∃ profile : MachineProfile,
      TableGameHonest
          (fun seed => (v1AlignedSolved base circuits chainApp.block
            (rLays chainApp.block.fields) words s bases seed).game)
          (v1AlignedCodes base circuits chainApp.block (rLays chainApp.block.fields) words s
            bases) profile fieldPermutation ∧
        ProtogaLattice.Tests.TwoSlotRAlignedTableGameTransfer.V1RAlignedTableGameTransfer base
          circuits chainApp.block (rLays chainApp.block.fields) words s bases profile
          fun _ => 1 := by
  obtain ⟨profile, -, honest⟩ :=
    ProtogaLattice.Tests.TwoSlotRFinalAlignedHonest.v1_aligned_truncated_classes_honest base
      circuits words s bases (fun _ : List UInt8 => ()) hosted room
  exact ⟨profile, honest, table_game_transfer_one _ _ _ _ _ _ _ _ _ _ _ honest⟩

end ProtogaLattice.Tests.TwoSlotRFreeTableGameTransfer

#audit_axioms ProtogaLattice.Tests.TwoSlotRFreeTableGameTransfer.v1FreeSolved_no_move_code
#audit_axioms ProtogaLattice.Tests.TwoSlotRFreeTableGameTransfer.v1FreeSolved_unread
#audit_axioms ProtogaLattice.Tests.TwoSlotRFreeTableGameTransfer.v1RFreeTableGameTransferGives
#audit_axioms ProtogaLattice.Tests.TwoSlotRFreeTableGameTransfer.v1RFreeTableGameTransfer_one
#audit_axioms ProtogaLattice.Tests.TwoSlotRFreeTableGameTransfer.v1RAlignedTableGameTransfer_one
