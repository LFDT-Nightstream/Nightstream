import ProtogaLattice.Proofs.IVC.Scheme.TwoSlotRDirectCloseArguedCodec
import ProtogaLattice.Proofs.IVC.Scheme.TwoSlotRDirectCloseArguedSolvedEnds
import ProtogaLattice.Proofs.IVC.Scheme.TwoSlotRFinalArguedWitness
import tests.V1R.TwoSlotRFinalAlignedMilestone
import tests.Meta.AxiomAudit

/-!
# Variant R at its sizes: truncated tables as commitments for the register of degree 4 on an
aligned map

Decision records: `paper/decisions/DR-050-final-composition.md` and
`paper/decisions/DR-051-final-proof-size-reduction.md`, section 20.

`tests/V1R/TwoSlotRFinalWitness.lean` takes the truncated tables of the first register as
commitments. Here are the same truncated tables for the register of `v1Reduced`, whose last
test reads one value of each of its two committed tables (`Groups.group`, `Groups.main`).

* `v1AlignedTruncation`: **the truncated tables.** A first table with a step count below `q`
  is its own truncated table, and a main table with depths within `v1Sized` is cut at `2^29`
  cells.
* `v1_aligned_truncated_codable`, `v1_aligned_truncated_codec_exists`: **the committed game
  is codable and has a codec.**
* `v1_aligned_truncated_complete`: **the opening argument is complete.**
* `v1_aligned_truncated_accepts`: **the final verifier accepts a proof string** for a
  statement with a valid run, at the reference block.
-/

namespace ProtogaLattice.Tests.TwoSlotRFinalAlignedWitness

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
  ProtogaLattice.Tests.TwoSlotRFinalAlignedSolved
  ProtogaLattice.Tests.TwoSlotRFinalAlignedMilestone
  ProtogaLattice.Tests.TwoSlotRFinalWitness ProtogaLattice.Compression.Game.Interaction
  ProtogaLattice.RoK.PermQuery

attribute [local instance] fact_nonSquare_v1 fact_towerNonSquare_v1 fact_five_lt_v1
attribute [local instance high] neZero_64
local notation "Q" => Params.v1Modulus

/-- **The truncated tables of the register of degree 4 on an aligned map.** The table of a
truncated first table is itself, and that of a truncated main table has zero from cell `2^29`
on. A first table has a cut when its step count is below `q`, and a main table when its
depths are within `v1Sized`. The last test reads the first `2^29` cells of the table
committed with the main message (`Solved.argued_test_congr`), at a point of 29 coordinates
(`Solved.argued_ends`). -/
noncomputable def v1AlignedTruncation (base : List ℕ)
    (circuits : Slots (LaneStepCircuit Q 64 6 20 21 4)) (B : Block Q 4)
    (lays : Slots (LaneLayoutC 21 (2 ^ 20) 64)) (words : Slots (List ℕ)) (s : AccShape)
    {fbase tbase : ℕ} (bases : AlignedBases s.hosted fbase tbase) (seed : List UInt8) :
    (v1Reduced base circuits B lays words s bases seed).Truncation v1Sized V1Cut₁ V1Cut₂ where
  lift₁ t := t.1
  lift₂ u := (u.1.1, fun x => if h : x < 2 ^ 29 then u.1.2 ⟨x, h⟩ else 0)
  cut₁ f := sizedPart (fun f : V1First => f.1 < Q) f
  cut₂ m := v1Cut₂ m
  cut_lift₁ t := sizedPart_pos (P := fun f : V1First => f.1 < Q) (a := t.1) t.2
  cut_lift₂ u := by
    refine (dite_eq_left u.2).trans (congrArg some (Subtype.ext (Prod.ext rfl
      (funext fun i => ?_))))
    exact dite_eq_left i.2
  seen f sized := ⟨⟨f, sized⟩, sizedPart_pos (P := fun f : V1First => f.1 < Q) (a := f) sized,
    rfl⟩
  shown f t m _ sized := ⟨⟨(m.1, fun i => m.2 i.1), sized⟩, dite_eq_left sized, rfl⟩
  Sized := (v1AlignedSolved base circuits B lays words s bases seed).EndSized
  ends := (v1AlignedSolved base circuits B lays words s bases seed).argued_ends
  test f t m u first second V o sized := by
    obtain rfl : t.1 = f := sizedPart_eq_some first
    have cut := v1Cut₂_eq_some second
    refine DirectCloseCoin.Solved.argued_test_congr
      (v1AlignedSolved base circuits B lays words s bases seed) V (fun _ _ => rfl)
      (fun x below => ?_) o sized
    have inside : swapPerm _ _ _ (rAligned_apart (rCertTags (rWords base seed)) s bases) x < 2 ^ 29 :=
      (swapPerm_within (rAligned_apart (rCertTags (rWords base seed)) s bases) (rAligned_inside s bases) x).mpr below
    rw [cut]
    exact congrArg (algebraMap (ZMod Q) (Fq2 Q 2)) (dite_eq_left inside)

/-- The committed protocol of the truncated tables, at each seed. -/
noncomputable abbrev v1AlignedProtocol (base : List ℕ)
    (circuits : Slots (LaneStepCircuit Q 64 6 20 21 4)) (B : Block Q 4)
    (lays : Slots (LaneLayoutC 21 (2 ^ 20) 64)) (words : Slots (List ℕ)) (s : AccShape)
    {fbase tbase : ℕ} (bases : AlignedBases s.hosted fbase tbase) (Key : Type)
    (seed : List UInt8) :=
  Argued.truncatedProtocol (σ := fieldPermutation)
    (A := v1Reduced base circuits B lays words s bases)
    (v1AlignedTruncation base circuits B lays words s bases) (Key := Key) seed

section Witness

variable (base : List ℕ) (circuits : Slots (LaneStepCircuit Q 64 6 20 21 4)) (B : Block Q 4)
  (lays : Slots (LaneLayoutC 21 (2 ^ 20) 64)) (words : Slots (List ℕ)) (s : AccShape)
  {fbase tbase : ℕ} (bases : AlignedBases s.hosted fbase tbase)
  {Key : Type} (key : List UInt8 → Key) (tag : List UInt8 → Fin 4 → ZMod Q)

/-- **The committed game of the truncated tables is codable**, for every block, every shape
of the register and every aligned map. -/
theorem v1_aligned_truncated_codable (seed : List UInt8) :
    ((v1AlignedProtocol base circuits B lays words s bases Key seed).real (key seed)).Codable
      (ZMod Q) := by
  have : ∀ V α, Finite (((v1AlignedSolved base circuits B lays words s bases
      seed).split.base.codec V α).Msg) := fun _ _ => inferInstanceAs (Finite (Fin 4 → Fq2 Q 2))
  have : ∀ V α hint, Finite (((v1AlignedSolved base circuits B lays words s bases
      seed).split.tail V α hint).Msg) := fun _ _ _ => inferInstanceAs (Finite (Fin 3 → Fq2 Q 2))
  have : Finite (v1AlignedSolved base circuits B lays words s bases seed).Sent :=
    inferInstanceAs (Finite (SolvedNamed 2 s.hosted))
  have : Finite (v1Scheme base circuits B lays words seed).types.State :=
    inferInstanceAs (Finite (Fin 4 → ZMod Q))
  have : Finite RField := inferInstanceAs (Finite (Fq4 Q 2))
  have : Finite {c : (v1Reduced base circuits B lays words s bases seed).Clear //
      (v1Reduced base circuits B lays words s bases seed).ClearSized c} :=
    Blind.finite_sized (R := v1Scheme base circuits B lays words seed)
  exact (v1Reduced base circuits B lays words s bases seed).fine_real_codable v1Sized
    (v1AlignedTruncation base circuits B lays words s bases seed).commit₁
    (v1AlignedTruncation base circuits B lays words s bases seed).commit₂
    (v1AlignedTruncation base circuits B lays words s bases seed).argue ⟨2, Fq2.card _ _⟩
    (fun V => DirectCloseCoin.Solved.argued_codable
      (v1AlignedSolved base circuits B lays words s bases seed) ⟨2, Fq2.card _ _⟩ V)
    (fun _ _ _ _ => trivial) (key seed)

/-- **A codec of the committed game exists for the truncated tables**, in which each draw
reads at least one element. -/
theorem v1_aligned_truncated_codec_exists (seed : List UInt8) :
    ∃ cod : Codec (ZMod Q)
        ((v1AlignedProtocol base circuits B lays words s bases Key seed).real (key seed)),
      Codec.Positive _ cod :=
  (v1_aligned_truncated_codable base circuits B lays words s bases key seed).exists_codec (by
    rw [ZMod.card]; decide)

/-- **The opening argument of the truncated tables is complete.** -/
theorem v1_aligned_truncated_complete (seed : List UInt8) :
    (v1AlignedProtocol base circuits B lays words s bases Key seed).protocol.ArgueComplete
      (key seed) () () :=
  Argued.truncated_argueComplete (σ := fieldPermutation)
    (v1AlignedTruncation base circuits B lays words s bases) key seed

/-- **The final verifier of the truncated tables accepts a proof string for a statement with
a valid run**, at the reference block, at every seed, for every shape that hosts an
accumulator, every aligned map with room and every tags and codec. -/
theorem v1_aligned_truncated_accepts
    (cod : ∀ seed, Codec (ZMod Q) ((v1AlignedProtocol base circuits chainApp.block
      (rLays chainApp.block.fields) words s bases Key seed).real (key seed)))
    (hosted : 1 ≤ s.hosted) (room : tbase + 2 ^ 19 + (103974891 + 69 * 154) ≤ 2 ^ 29)
    (seed : List UInt8) :
    ∃ (proof : List (ZMod Q))
      (stmt : Claim (v1Scheme base circuits chainApp.block (rLays chainApp.block.fields) words
        seed).types Unit),
      Argued.directCloseFinalVerify (σ := fieldPermutation)
        (v1Reduced base circuits chainApp.block (rLays chainApp.block.fields) words s bases)
        v1Sized
        (fun seed => (v1AlignedTruncation base circuits chainApp.block
          (rLays chainApp.block.fields) words s bases seed).commit₁)
        (fun seed => (v1AlignedTruncation base circuits chainApp.block
          (rLays chainApp.block.fields) words s bases seed).commit₂)
        (fun seed => (v1AlignedTruncation base circuits chainApp.block
          (rLays chainApp.block.fields) words s bases seed).argue) key tag cod seed stmt
        proof = true ∧
      ¬ (v1Scheme base circuits chainApp.block (rLays chainApp.block.fields) words
        seed).NoValidRun stmt :=
  v1_aligned_final_accepts base circuits words s bases _ _ _ key tag cod seed hosted room
    (v1_aligned_truncated_complete base circuits chainApp.block (rLays chainApp.block.fields)
      words s bases key seed)

end Witness

end ProtogaLattice.Tests.TwoSlotRFinalAlignedWitness

#audit_axioms ProtogaLattice.Tests.TwoSlotRFinalAlignedWitness.v1AlignedTruncation
#audit_axioms ProtogaLattice.Tests.TwoSlotRFinalAlignedWitness.v1_aligned_truncated_codable
#audit_axioms ProtogaLattice.Tests.TwoSlotRFinalAlignedWitness.v1_aligned_truncated_codec_exists
#audit_axioms ProtogaLattice.Tests.TwoSlotRFinalAlignedWitness.v1_aligned_truncated_complete
#audit_axioms ProtogaLattice.Tests.TwoSlotRFinalAlignedWitness.v1_aligned_truncated_accepts
