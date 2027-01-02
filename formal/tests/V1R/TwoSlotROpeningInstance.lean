import ProtogaLattice.Proofs.Compression.Opening.Instance
import tests.V1R.TwoSlotRFinalFreeSolved
import tests.Meta.AxiomAudit

/-!
# The final verifier's parameters at the register's game, with the two transcripts' audit

Decision record: `paper/decisions/DR-053-opening-argument-objects.md`, sections 6 and 8.

* `v1CommitFirst`, `v1CommitMain`, `v1Argue`, `v1OpeningVerify`, `v1OpeningVerify_eq`: **the final verifier of `v1FreeReduced` at the
  commitments of 32 coefficients, one key and the game of a list of steps**: it is
  `Argued.directCloseFinalVerify` at those parameters. The tag, the codec, the commit maps,
  the steps, the bad sets and the final check are still parameters.
* `not_words_example`: a final proof whose opening proof has 8 bytes is no string of field
  elements.
-/

namespace ProtogaLattice.Tests.TwoSlotROpeningInstance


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
  ProtogaLattice.Tests.TwoSlotRDirectCloseAlignedGroups
  ProtogaLattice.Tests.TwoSlotRDirectCloseAlignedFree
  ProtogaLattice.Tests.TwoSlotRDirectCloseAlignedFreeHonest
  ProtogaLattice.Tests.TwoSlotRDirectCloseAlignedFreeRegister
  ProtogaLattice.Tests.TwoSlotRFinalAlignedSolved
  ProtogaLattice.Tests.TwoSlotRBlockFit
  ProtogaLattice.Tests.TwoSlotRFinalComposition
  ProtogaLattice.Exec.Poseidon2.Pinned ProtogaLattice.Exec.IVC.AdaptiveFoldGame
  ProtogaLattice.Exec.IVC.DirectFresh
open ProtogaLattice.Claims ProtogaLattice.Compression.Game.Interaction
  ProtogaLattice.RoK.PermQuery

attribute [local instance] fact_nonSquare_v1 fact_towerNonSquare_v1 fact_five_lt_v1
attribute [local instance high] neZero_64
local notation "Q" => Params.v1Modulus
open ProtogaLattice.Tests.TwoSlotRFinalFreeSolved

open ProtogaLattice.Exec.IVC.LaneTwoSlotIVC.OpeningInstance ProtogaLattice.Exec.IVC.Lane

variable (base : List ℕ) (circuits : Slots (LaneStepCircuit Q 64 6 20 21 4)) (B : Block Q 4)
  (lays : Slots (LaneLayoutC 21 (2 ^ 20) 64)) (words : Slots (List ℕ)) (μ : AlignedMap)
  (s : AccShape) (host : Hosts μ s) {Key Tab₁ Tab₂ : Type}
  (table₁ : ∀ seed, Option (v1FreeSetup base circuits B lays words μ s host seed).First → Tab₁)
  (commit₁ : Key → Tab₁ → Com)
  (table₂ : ∀ seed, Option (v1FreeSetup base circuits B lays words μ s host seed).Main → Tab₂)
  (commit₂ : Key → Tab₂ → Com) (steps : List OpeningVerifier.Step)
  (bad : ∀ seed, Key → Com → Com →
    (v1FreeReduced base circuits B lays words μ s host seed).FineView → OpeningVerifier.Bad steps)
  (check : ∀ seed, Key → Com → Com →
    (v1FreeReduced base circuits B lays words μ s host seed).FineView →
      OpeningVerifier.Trace steps → Bool)
  (k : Key) (tag : List UInt8 → Fin 4 → ZMod Q)
  (cod : ∀ seed, Codec (ZMod Q)
    ((openingProtocol (σ := fieldPermutation) (v1FreeReduced base circuits B lays words μ s host)
      v1Sized table₁ commit₁ table₂ commit₂ steps bad check seed).real (fixedKey k seed)))

/-- **The final verifier of the register's game at the opening verifier's objects.** -/
noncomputable def v1OpeningVerify :=
  openingFinalVerify (σ := fieldPermutation) (v1FreeReduced base circuits B lays words μ s host)
    v1Sized table₁ commit₁ table₂ commit₂ steps bad check k tag cod

/-- `commit₁` of the register's game. -/
noncomputable def v1CommitFirst :=
  commitFirst (σ := fieldPermutation) (v1FreeReduced base circuits B lays words μ s host) table₁ commit₁

/-- `commit₂` of the register's game. -/
noncomputable def v1CommitMain :=
  commitMain (σ := fieldPermutation) (v1FreeReduced base circuits B lays words μ s host) table₂ commit₂

/-- `argue` of the register's game. -/
noncomputable def v1Argue :=
  argueGame (σ := fieldPermutation) (v1FreeReduced base circuits B lays words μ s host) steps bad check

theorem v1OpeningVerify_eq :
    v1OpeningVerify base circuits B lays words μ s host table₁ commit₁ table₂ commit₂ steps bad
        check k tag cod =
      Argued.directCloseFinalVerify (σ := fieldPermutation)
        (v1FreeReduced base circuits B lays words μ s host) v1Sized
        (v1CommitFirst base circuits B lays words μ s host table₁ commit₁)
        (v1CommitMain base circuits B lays words μ s host table₂ commit₂)
        (v1Argue base circuits B lays words μ s host steps bad check)
        (fixedKey k) tag cod :=
  rfl

theorem not_words_example {q : ℕ} (f : OpeningFinalProof.Format)
    (p : OpeningFinalProof.FinalProof f)
    (eight : (OpeningFinalProof.openingBytes f p).length = 8) (xs : List (Fin q)) :
    OpeningFinalProof.encode f p ≠ Exec.Duplex.bytesOfElems xs := by
  intro same
  have := encode_not_words f p xs same
  omega

end ProtogaLattice.Tests.TwoSlotROpeningInstance

#audit_axioms ProtogaLattice.Compression.fiat_shamir_bytes_one
#audit_axioms ProtogaLattice.Compression.fiat_shamir_bytes_false
#audit_axioms ProtogaLattice.Compression.byteForged_le
#audit_axioms ProtogaLattice.Compression.byteForged_elements
#audit_axioms ProtogaLattice.Compression.fiat_shamir_fixed_iff_bytes
#audit_axioms ProtogaLattice.Compression.Game.callsFrom_unerase
#audit_axioms ProtogaLattice.Compression.Game.calls_cast
#audit_axioms ProtogaLattice.Compression.twoTranscriptAccepts_length
#audit_axioms ProtogaLattice.Compression.byte_composition
#audit_axioms ProtogaLattice.Compression.withinLimit_iff
#audit_axioms ProtogaLattice.Compression.withinLimit_of_within
#audit_axioms ProtogaLattice.Exec.IVC.LaneTwoSlotIVC.OpeningInstance.length_bytesOfElems
#audit_axioms ProtogaLattice.Exec.IVC.LaneTwoSlotIVC.OpeningInstance.encode_not_words
#audit_axioms ProtogaLattice.Tests.TwoSlotROpeningInstance.v1OpeningVerify_eq
#audit_axioms ProtogaLattice.Tests.TwoSlotROpeningInstance.not_words_example
