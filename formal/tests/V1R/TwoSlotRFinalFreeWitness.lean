import ProtogaLattice.Proofs.IVC.Scheme.TwoSlotRDirectCloseArguedCodec
import ProtogaLattice.Proofs.IVC.Scheme.TwoSlotRDirectCloseArguedSolvedEnds
import ProtogaLattice.Proofs.IVC.Scheme.TwoSlotRFinalArguedWitness
import ProtogaLattice.Proofs.IVC.Scheme.DirectCloseRegister.FreeCut
import tests.V1R.TwoSlotRFinalFreeMilestone
import tests.Meta.AxiomAudit

/-!
# Variant R at its sizes: truncated tables as commitments for the game on any first table

Decision records: `paper/decisions/DR-050-final-composition.md` and
`paper/decisions/DR-051-final-proof-size-reduction.md`, section 22.

`tests/V1R/TwoSlotRFinalAlignedWitness.lean` takes the truncated tables of the register
`v1Reduced` as commitments. Here are the truncated tables for the register of `v1FreeReduced`,
whose first message holds a table of its own. Both messages are cut at `2^29` cells.

* `V1FreeCut₁`, `v1FreeCut₁`, `v1FreeLift₁`: a truncated first message, the cut of a first
  message and the message of a truncated one.
* `v1FreeLift₁_decode`, `v1FreeLift₁_group`: **the register reads a first message below cell
  `2^29`**: the cut message is read as the message, and the two have one committed table below
  `2^29`.
* `v1FreeTruncation`: **the truncated tables.** A first message with a step count below `q`
  is cut at `2^29` cells, and a main table with depths within `v1Sized` is cut at `2^29`
  cells.
* `v1_free_truncated_codable`, `v1_free_truncated_codec_exists`: **the committed game is
  codable and has a codec.**
* `v1_free_truncated_complete`: **the opening argument is complete.**
* `v1_free_truncated_accepts`: **the final verifier accepts a proof string** for a statement
  with a valid run, at the reference block.
-/

namespace ProtogaLattice.Tests.TwoSlotRFinalFreeWitness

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
  ProtogaLattice.Tests.TwoSlotRFinalFreeSolved
  ProtogaLattice.Tests.TwoSlotRFinalFreeMilestone
  ProtogaLattice.Tests.TwoSlotRFinalWitness ProtogaLattice.Compression.Game.Interaction
  ProtogaLattice.RoK.PermQuery

open ProtogaLattice.Tests.TwoSlotRDirectCloseAlignedGroups
open ProtogaLattice.Tests.TwoSlotRDirectCloseAlignedFree
  ProtogaLattice.Tests.TwoSlotRDirectCloseAlignedFreeRegister
  ProtogaLattice.Tests.TwoSlotRFinalAlignedSolved ProtogaLattice.Exec.IVC.DirectFresh

attribute [local instance] fact_nonSquare_v1 fact_towerNonSquare_v1 fact_five_lt_v1
attribute [local instance high] neZero_64
local notation "Q" => Params.v1Modulus

/-- **A truncated first message with a table**: a step count below `q`, the statement, the
kinds present with their `η`s, the declared words and the first `2^29` cells of the table. -/
abbrev V1FreeCut₁ : Type :=
  {f : ℕ × (Fin 4 → ZMod Q) × (Fin 4 → ZMod Q) × (CircuitKind → Option RField) ×
    (CircuitKind → (Fin 25 → Bool) → RField) × (Fin (2 ^ 29) → ZMod Q) // f.1 < Q}

instance v1FreeCut₁_finite : Finite V1FreeCut₁ := by
  have : Finite RField := inferInstanceAs (Finite (Fq4 Q 2))
  have : Finite CircuitKind :=
    Finite.of_injective (fun kind : CircuitKind => decide (kind = .light)) fun a b same => by
      cases a <;> cases b <;> first | rfl | exact absurd same (by decide)
  refine Finite.of_injective (fun t : V1FreeCut₁ => ((⟨t.1.1, t.2⟩ : Fin Q), t.1.2)) ?_
  rintro ⟨⟨steps, rest⟩, small⟩ ⟨⟨steps', rest'⟩, small'⟩ same
  obtain ⟨one, two⟩ := Prod.mk.inj same
  obtain rfl : steps = steps' := congrArg Fin.val one
  obtain rfl : rest = rest' := two
  rfl

/-- The first message of a truncated one: its table is zero from cell `2^29` on. -/
def v1FreeLift₁ (t : V1FreeCut₁) : TableFirst (Fin 4 → ZMod Q) 2 25 :=
  ⟨t.1.1, t.1.2.1, t.1.2.2.1, t.1.2.2.2.1, t.1.2.2.2.2.1,
    fun x => if h : x < 2 ^ 29 then t.1.2.2.2.2.2 ⟨x, h⟩ else 0⟩

open Classical in
/-- The cut of a first message with a table: the message with the first `2^29` cells of its
table, when its step count is below `q`. -/
noncomputable def v1FreeCut₁ (f : TableFirst (Fin 4 → ZMod Q) 2 25) : Option V1FreeCut₁ :=
  if h : f.steps < Q then
    some ⟨(f.steps, f.z0, f.zn, f.present, f.word, fun i => f.table i.1), h⟩
  else none

theorem v1FreeCut₁_eq_some {f : TableFirst (Fin 4 → ZMod Q) 2 25} {t : V1FreeCut₁}
    (same : v1FreeCut₁ f = some t) :
    t.1 = (f.steps, f.z0, f.zn, f.present, f.word, fun i => f.table i.1) := by
  unfold v1FreeCut₁ at same
  split at same
  · exact (congrArg Subtype.val (Option.some.inj same)).symm
  · cases same

/-- The message of the cut of a first message is the message with its table cut at `2^29`. -/
theorem v1FreeLift₁_cut {f : TableFirst (Fin 4 → ZMod Q) 2 25} {t : V1FreeCut₁}
    (same : v1FreeCut₁ f = some t) :
    v1FreeLift₁ t = { f with table := fun x => if x < 2 ^ 29 then f.table x else 0 } := by
  unfold v1FreeLift₁
  rw [v1FreeCut₁_eq_some same]
  simp only [dite_eq_ite]

/-- **The first message with a table of a seed at the deployed instance**: `rAlignedFree` on
`v1Scheme`, with the weights of `v1FreeSolved`. -/
noncomputable abbrev v1FreeFirst (base : List ℕ)
    (circuits : Slots (LaneStepCircuit Q 64 6 20 21 4)) (B : Block Q 4)
    (lays : Slots (LaneLayoutC 21 (2 ^ 20) 64)) (words : Slots (List ℕ)) (μ : AlignedMap)
    (s : AccShape) (host : Hosts μ s) (seed : List UInt8) :=
  rAlignedFree 9 nine_children (rWords base seed) seed circuits B (rCertTags (rWords base seed))
    (rSideGadgets 9 (rWords base seed) seed circuits B (rCertTags (rWords base seed))) lays words
    (rWords base seed) μ s host
    (rAlignedCube 9 nine_children (rWords base seed) seed circuits B
      (rCertTags (rWords base seed))
      (rSideGadgets 9 (rWords base seed) seed circuits B (rCertTags (rWords base seed))) lays
      words μ.tbase)
    (rAlignedTowerCube 9 nine_children (rWords base seed) seed circuits B
      (rCertTags (rWords base seed))
      (rSideGadgets 9 (rWords base seed) seed circuits B (rCertTags (rWords base seed))) lays
      words μ.tbase)

theorem aligned_fbase_le (μ : AlignedMap) : μ.fbase ≤ 160 * 2 ^ 21 := by
  cases μ <;> decide

/-- **The register reads the cut of a first message as the message**: the accumulators are
read from cells below `2^29`. -/
theorem v1FreeLift₁_decode (base : List ℕ)
    (circuits : Slots (LaneStepCircuit Q 64 6 20 21 4)) (B : Block Q 4)
    (lays : Slots (LaneLayoutC 21 (2 ^ 20) 64)) (words : Slots (List ℕ)) (μ : AlignedMap)
    (s : AccShape) (host : Hosts μ s) (seed : List UInt8)
    {f : TableFirst (Fin 4 → ZMod Q) 2 25} {t : V1FreeCut₁} (same : v1FreeCut₁ f = some t) :
    (v1FreeFirst base circuits B lays words μ s host seed).decode (v1FreeLift₁ t) =
      (v1FreeFirst base circuits B lays words μ s host seed).decode f := by
  rw [v1FreeLift₁_cut same]
  have hosted := s.le
  have first := aligned_fbase_le μ
  have width : closeInputWidth 2 17 6 20 3 1 (rVerifierStep (rCertTags (rWords base seed))).acc 4
      64 16 134 = 57768 := closeInputWidth_r 2 _ rfl rfl rfl
  exact congrArg (fun e : CircuitKind → Option (AccEntry 2 4 (6 + 20) 25 21) =>
      ((f.steps, f.z0, f.zn, e, f.word) : V1First))
    (cellEntries_below (D := 4) (m := 6 + 20) (ν := 25) (a := s.hosted) (fbase := μ.fbase)
      (qbase := closeInputWidth 2 17 6 20 3 1 (rVerifierStep (rCertTags (rWords base seed))).acc
        4 64 16 134) f.present (N := 2 ^ 29) (by norm_num) (by omega) (by
        have blocks : 2 * s.hosted * (4 * 2 ^ 21) ≤ 2 * 2 * (4 * 2 ^ 21) :=
          Nat.mul_le_mul_right _ (by omega)
        omega) (by rw [width]; norm_num [pointWidth])
      fun x below => ite_eq_left below)

/-- **The cut of a first message and the message have one committed table below `2^29`.** -/
theorem v1FreeLift₁_group (base : List ℕ)
    (circuits : Slots (LaneStepCircuit Q 64 6 20 21 4)) (B : Block Q 4)
    (lays : Slots (LaneLayoutC 21 (2 ^ 20) 64)) (words : Slots (List ℕ)) (μ : AlignedMap)
    (s : AccShape) (host : Hosts μ s) (seed : List UInt8)
    {f : TableFirst (Fin 4 → ZMod Q) 2 25} {t : V1FreeCut₁} (same : v1FreeCut₁ f = some t)
    (x : ℕ) (below : x < 2 ^ 29) :
    (v1FreeSolved base circuits B lays words μ s host seed).groups.group (v1FreeLift₁ t) x =
      (v1FreeSolved base circuits B lays words μ s host seed).groups.group f x := by
  rw [v1FreeLift₁_cut same]
  have inside : swapPerm _ _ _ (rAligned_apart (rCertTags (rWords base seed)) s
      (alignedMap_bases μ s host)) x < 2 ^ 29 :=
    (swapPerm_within (rAligned_apart (rCertTags (rWords base seed)) s
      (alignedMap_bases μ s host)) (rAligned_inside s (alignedMap_bases μ s host)) x).mpr below
  have table : ∀ g : TableFirst (Fin 4 → ZMod Q) 2 25,
      (v1FreeSolved base circuits B lays words μ s host seed).groups.group g x =
        onCells (fun y => decide (μ.fbase ≤ y ∧ y < μ.tbase))
          (fun y => algebraMap (ZMod Q) (Fq2 Q 2) (g.table (swapPerm
            (closeInputWidth 2 17 6 20 3 1 (rVerifierStep (rCertTags (rWords base seed))).acc 4
              64 16 134)
            (μ.fbase + firstWidth 21 s.hosted) (2 * pointWidth (6 + 20) 25)
            (rAligned_apart (rCertTags (rWords base seed)) s (alignedMap_bases μ s host)) y)))
          x :=
    fun _ => rfl
  rw [table, table]
  unfold onCells
  split
  · exact congrArg (algebraMap (ZMod Q) (Fq2 Q 2)) (ite_eq_left inside)
  · rfl

/-- **The truncated tables of the register on any first table.** A first message with a step
count below `q` is cut at `2^29` cells of its table, and a main table with depths within
`v1Sized` is cut at `2^29` cells. The rounds are public, and the last test reads the two
committed tables below cell `2^29` alone (`DirectCloseCoin.Solved.argued_test_congr`). -/
noncomputable def v1FreeTruncation (base : List ℕ)
    (circuits : Slots (LaneStepCircuit Q 64 6 20 21 4)) (B : Block Q 4)
    (lays : Slots (LaneLayoutC 21 (2 ^ 20) 64)) (words : Slots (List ℕ)) (μ : AlignedMap)
    (s : AccShape) (host : Hosts μ s) (seed : List UInt8) :
    (v1FreeReduced base circuits B lays words μ s host seed).Truncation v1Sized V1FreeCut₁
      V1Cut₂ where
  lift₁ t := v1FreeLift₁ t
  lift₂ u := (u.1.1, fun x => if h : x < 2 ^ 29 then u.1.2 ⟨x, h⟩ else 0)
  cut₁ f := v1FreeCut₁ f
  cut₂ m := v1Cut₂ m
  cut_lift₁ t := by
    refine (dite_eq_left t.2).trans (congrArg some (Subtype.ext ?_))
    refine Prod.ext rfl (Prod.ext rfl (Prod.ext rfl (Prod.ext rfl (Prod.ext rfl
      (funext fun i => ?_)))))
    exact dite_eq_left i.2
  cut_lift₂ u := by
    refine (dite_eq_left u.2).trans (congrArg some (Subtype.ext (Prod.ext rfl
      (funext fun i => ?_))))
    exact dite_eq_left i.2
  seen f sized := ⟨⟨(f.steps, f.z0, f.zn, f.present, f.word, fun i => f.table i.1), sized⟩,
    dite_eq_left sized,
    congrArg (fun d => ((v1AlignedSetup base circuits B lays words s (alignedMap_bases μ s host)
      seed).opening d).seen)
      (v1FreeLift₁_decode base circuits B lays words μ s host seed (dite_eq_left sized))⟩
  shown f t m _ sized := ⟨⟨(m.1, fun i => m.2 i.1), sized⟩, dite_eq_left sized, rfl⟩
  Sized := (v1FreeSolved base circuits B lays words μ s host seed).EndSized
  ends := (v1FreeSolved base circuits B lays words μ s host seed).argued_ends
  test f t m u first second V o sized := by
    have cut := v1Cut₂_eq_some second
    refine DirectCloseCoin.Solved.argued_test_congr
      (v1FreeSolved base circuits B lays words μ s host seed) V
      (v1FreeLift₁_group base circuits B lays words μ s host seed first)
      (fun x below => ?_) o sized
    have inside : swapPerm _ _ _ (rAligned_apart (rCertTags (rWords base seed)) s
        (alignedMap_bases μ s host)) x < 2 ^ 29 :=
      (swapPerm_within (rAligned_apart (rCertTags (rWords base seed)) s
        (alignedMap_bases μ s host)) (rAligned_inside s (alignedMap_bases μ s host)) x).mpr below
    rw [cut]
    exact congrArg (algebraMap (ZMod Q) (Fq2 Q 2)) (dite_eq_left inside)

/-- The committed protocol of the truncated tables, at each seed. -/
noncomputable abbrev v1FreeProtocol (base : List ℕ)
    (circuits : Slots (LaneStepCircuit Q 64 6 20 21 4)) (B : Block Q 4)
    (lays : Slots (LaneLayoutC 21 (2 ^ 20) 64)) (words : Slots (List ℕ)) (μ : AlignedMap) (s : AccShape) (host : Hosts μ s) (Key : Type)
    (seed : List UInt8) :=
  Argued.truncatedProtocol (σ := fieldPermutation)
    (A := v1FreeReduced base circuits B lays words μ s host)
    (v1FreeTruncation base circuits B lays words μ s host) (Key := Key) seed

section Witness

variable (base : List ℕ) (circuits : Slots (LaneStepCircuit Q 64 6 20 21 4)) (B : Block Q 4)
  (lays : Slots (LaneLayoutC 21 (2 ^ 20) 64)) (words : Slots (List ℕ)) (μ : AlignedMap) (s : AccShape) (host : Hosts μ s)
  {Key : Type} (key : List UInt8 → Key) (tag : List UInt8 → Fin 4 → ZMod Q)

/-- **The committed game of the truncated tables is codable**, for every block, every shape
of the register and each of the three aligned maps. -/
theorem v1_free_truncated_codable (seed : List UInt8) :
    ((v1FreeProtocol base circuits B lays words μ s host Key seed).real (key seed)).Codable
      (ZMod Q) := by
  have : ∀ V α, Finite (((v1FreeSolved base circuits B lays words μ s host
      seed).split.base.codec V α).Msg) := fun _ _ => inferInstanceAs (Finite (Fin 4 → Fq2 Q 2))
  have : ∀ V α hint, Finite (((v1FreeSolved base circuits B lays words μ s host
      seed).split.tail V α hint).Msg) := fun _ _ _ => inferInstanceAs (Finite (Fin 3 → Fq2 Q 2))
  have : Finite (v1FreeSolved base circuits B lays words μ s host seed).Sent :=
    inferInstanceAs (Finite (SolvedNamed 2 s.hosted))
  have : Finite (v1Scheme base circuits B lays words seed).types.State :=
    inferInstanceAs (Finite (Fin 4 → ZMod Q))
  have : Finite RField := inferInstanceAs (Finite (Fq4 Q 2))
  have : Finite {c : (v1FreeReduced base circuits B lays words μ s host seed).Clear //
      (v1FreeReduced base circuits B lays words μ s host seed).ClearSized c} :=
    Blind.finite_sized (R := v1Scheme base circuits B lays words seed)
  exact (v1FreeReduced base circuits B lays words μ s host seed).fine_real_codable v1Sized
    (v1FreeTruncation base circuits B lays words μ s host seed).commit₁
    (v1FreeTruncation base circuits B lays words μ s host seed).commit₂
    (v1FreeTruncation base circuits B lays words μ s host seed).argue ⟨2, Fq2.card _ _⟩
    (fun V => DirectCloseCoin.Solved.argued_codable
      (v1FreeSolved base circuits B lays words μ s host seed) ⟨2, Fq2.card _ _⟩ V)
    (fun _ _ _ _ => trivial) (key seed)

/-- **A codec of the committed game exists for the truncated tables**, in which each draw
reads at least one element. -/
theorem v1_free_truncated_codec_exists (seed : List UInt8) :
    ∃ cod : Codec (ZMod Q)
        ((v1FreeProtocol base circuits B lays words μ s host Key seed).real (key seed)),
      Codec.Positive _ cod :=
  (v1_free_truncated_codable base circuits B lays words μ s host key seed).exists_codec (by
    rw [ZMod.card]; decide)

/-- **The opening argument of the truncated tables is complete.** -/
theorem v1_free_truncated_complete (seed : List UInt8) :
    (v1FreeProtocol base circuits B lays words μ s host Key seed).protocol.ArgueComplete
      (key seed) () () :=
  Argued.truncated_argueComplete (σ := fieldPermutation)
    (v1FreeTruncation base circuits B lays words μ s host) key seed

/-- **The final verifier of the truncated tables accepts a proof string for a statement with
a valid run**, at the reference block, at every seed, for every shape that hosts an
accumulator, each of the three aligned maps and every tags and codec. -/
theorem v1_free_truncated_accepts
    (cod : ∀ seed, Codec (ZMod Q) ((v1FreeProtocol base circuits chainApp.block
      (rLays chainApp.block.fields) words μ s host Key seed).real (key seed)))
    (hosted : 1 ≤ s.hosted)
    (seed : List UInt8) :
    ∃ (proof : List (ZMod Q))
      (stmt : Claim (v1Scheme base circuits chainApp.block (rLays chainApp.block.fields) words
        seed).types Unit),
      Argued.directCloseFinalVerify (σ := fieldPermutation)
        (v1FreeReduced base circuits chainApp.block (rLays chainApp.block.fields) words μ s host)
        v1Sized
        (fun seed => (v1FreeTruncation base circuits chainApp.block
          (rLays chainApp.block.fields) words μ s host seed).commit₁)
        (fun seed => (v1FreeTruncation base circuits chainApp.block
          (rLays chainApp.block.fields) words μ s host seed).commit₂)
        (fun seed => (v1FreeTruncation base circuits chainApp.block
          (rLays chainApp.block.fields) words μ s host seed).argue) key tag cod seed stmt
        proof = true ∧
      ¬ (v1Scheme base circuits chainApp.block (rLays chainApp.block.fields) words
        seed).NoValidRun stmt :=
  v1_free_final_accepts base circuits words μ s host _ _ _ key tag cod seed hosted
    (v1_free_truncated_complete base circuits chainApp.block (rLays chainApp.block.fields)
      words μ s host key seed)

end Witness

end ProtogaLattice.Tests.TwoSlotRFinalFreeWitness

#audit_axioms ProtogaLattice.Tests.TwoSlotRFinalFreeWitness.v1FreeCut₁_eq_some
#audit_axioms ProtogaLattice.Tests.TwoSlotRFinalFreeWitness.v1FreeLift₁_cut
#audit_axioms ProtogaLattice.Tests.TwoSlotRFinalFreeWitness.aligned_fbase_le
#audit_axioms ProtogaLattice.Tests.TwoSlotRFinalFreeWitness.v1FreeLift₁_decode
#audit_axioms ProtogaLattice.Tests.TwoSlotRFinalFreeWitness.v1FreeLift₁_group
#audit_axioms ProtogaLattice.Tests.TwoSlotRFinalFreeWitness.v1FreeTruncation
#audit_axioms ProtogaLattice.Tests.TwoSlotRFinalFreeWitness.v1_free_truncated_codable
#audit_axioms ProtogaLattice.Tests.TwoSlotRFinalFreeWitness.v1_free_truncated_codec_exists
#audit_axioms ProtogaLattice.Tests.TwoSlotRFinalFreeWitness.v1_free_truncated_complete
#audit_axioms ProtogaLattice.Tests.TwoSlotRFinalFreeWitness.v1_free_truncated_accepts
