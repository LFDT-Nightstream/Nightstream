import ProtogaLattice.Proofs.IVC.Scheme.TwoSlotRFinalArguedHonest
import ProtogaLattice.Proofs.IVC.Scheme.TwoSlotRFinalArguedLevel
import tests.V1R.TwoSlotRFinalAlignedCodes
import tests.Meta.AxiomAudit

/-!
# Variant R at its sizes: an instance of the milestone of the register of degree 4 on an
aligned map

Decision record: `paper/decisions/DR-051-final-proof-size-reduction.md`, section 20.

`V1AlignedFinalMilestone` is the milestone of the final register at the v1 sizes, at the
canonical codes `v1AlignedCodes` of its table game. This file proves it for the truncated
tables (`v1AlignedTruncation`) at the reference block, from five statements, and shows that
its honesty premises hold at some profile.

* `v1AlignedImage`: the image of a family of provers of the committed games under the map of
  the trees.
* `v1_aligned_truncated_honest`: **the honest family of the committed games, with 72
  restorations**, whose image some profile prints at the canonical codes, and at every
  profile that prints the image both classes hold an honest family.
* `v1_aligned_truncated_classes_honest`: **both classes hold an honest family at some
  profile.**
* `v1_aligned_truncated_milestone_committed`: the milestone from an honest family of the
  committed class.
* `v1_aligned_milestone_of_prints`: **the milestone for every honest family, on every tape
  and at every number of restorations, from the bound on the table game, the Fiat-Shamir
  step, the inequality at a target error, a machine that prints an accepted honest proof, and
  a machine within `attackC` that prints the image of that family.**
* `v1_aligned_milestone_of_prints_ge`: the same at every `n ≥ 72` for the family of
  `v1_aligned_truncated_honest`, which an existence statement gives.

What is not shown. The instance is not succinct: its commitments are truncated tables, and
its opening argument reads them. The profile at which the image is printed is the one of
`v1AlignedCodes_prints_of_sized`: its machine holds a table of the family's moves, one for
each seed, and no bound on its control is stated. The family of
`v1_aligned_truncated_honest` comes from an existence statement, and no plan of the game of
the register is written out. `table`, `fs`, `below`, `printer` and `prints` stay hypotheses
at the profiles `attack` and `attackC` of the statement.
-/

namespace ProtogaLattice.Tests.TwoSlotRFinalAlignedHonest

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
  ProtogaLattice.Tests.TwoSlotRFinalWitness ProtogaLattice.Tests.TwoSlotRFinalAlignedWitness
  ProtogaLattice.Tests.TwoSlotRFinalAlignedCodes
  ProtogaLattice.Tests.TwoSlotRDirectCloseTableCut ProtogaLattice.Compression.Game.Interaction
  ProtogaLattice.RoK.PermQuery

attribute [local instance] fact_nonSquare_v1 fact_towerNonSquare_v1 fact_five_lt_v1
attribute [local instance high] neZero_64
local notation "Q" => Params.v1Modulus



variable (base : List ℕ) (circuits : Slots (LaneStepCircuit Q 64 6 20 21 4))
  (words : Slots (List ℕ)) (s : AccShape) {fbase tbase : ℕ}
  (bases : AlignedBases s.hosted fbase tbase)

local notation "A₀" =>
  v1Reduced base circuits chainApp.block (rLays chainApp.block.fields) words s bases
local notation "U₀" =>
  v1AlignedTruncation base circuits chainApp.block (rLays chainApp.block.fields) words s bases
local notation "C₀" =>
  v1AlignedCodes base circuits chainApp.block (rLays chainApp.block.fields) words s bases
local notation "P₀" =>
  Argued.truncatedProtocol (σ := fieldPermutation) (A := A₀) U₀

variable {Key : Type} (key : List UInt8 → Key) (tag : List UInt8 → Fin 4 → ZMod Q)

/-- **The image of a family of provers of the committed games of the register under the map
of the trees**: a family of provers of the table games. -/
noncomputable def v1AlignedImage {tape : ℕ}
    (prover : CommittedProvers (PermQuery (RoK.Block (ZMod Q) 12 4)) (RoK.Block (ZMod Q) 12 4)
      P₀ key Unit tape) (seed : List UInt8) (b : Fin tape → Bool) :
    Restorer (PermQuery (RoK.Block (ZMod Q) 12 4)) (RoK.Block (ZMod Q) 12 4) (A₀ seed).game
      Unit :=
  (prover seed b).along ((A₀ seed).fineEmb v1Sized (U₀ seed).commit₂ (U₀ seed).argue (key seed)
    (U₀ seed).commit₁ (Argued.truncatedTables (σ := fieldPermutation) (A := A₀) U₀ Key seed))

/-- **The honest family of the committed games of the truncated tables of the register at the
v1 sizes.** At the reference block, for every shape of the register that hosts an
accumulator and every aligned map with room, some family of provers of the committed games,
on no tape, has the following.

* At every seed the prover asks no query, restores at most 72 times and no position twice,
  and restores and names positions that the map of the trees keeps.
* Some profile prints its image under the map of the trees at the canonical codes of the
  table game.
* At every profile that prints the image, the committed class at the codes read through the
  map holds an honest family with 72 restorations, and the table class holds one.

The 72 is the 69 draws of a path of the rounds (`v1Reduced_fits`) and the three draws before
them (`Argued.game_drawsLe`). The profile of the second line is the one of
`v1AlignedCodes_prints_of_sized`: a table of the family's moves, with no stated bound. It
shows that the third line is about a profile that exists, and nothing of the cost of an
honest prover. -/
theorem v1_aligned_truncated_honest (hosted : 1 ≤ s.hosted)
    (room : tbase + 2 ^ 19 + (103974891 + 69 * 154) ≤ 2 ^ 29) :
    ∃ prover : CommittedProvers (PermQuery (RoK.Block (ZMod Q) 12 4)) (RoK.Block (ZMod Q) 12 4)
      P₀ key Unit 0,
      (∀ seed b, (prover seed b).AtMost 72 ∧ (prover seed b).Asks 0 ∧ (prover seed b).Fresh [] ∧
        (prover seed b).Names
          (Argued.TruncatedKept (σ := fieldPermutation) (A := A₀) U₀ key seed)) ∧
      (∃ profile : MachineProfile,
        Restorer.Prints profile 0 C₀ (v1AlignedImage base circuits words s bases key prover)) ∧
      ∀ profile : MachineProfile,
        Restorer.Prints profile 0 C₀ (v1AlignedImage base circuits words s bases key prover) →
        Argued.DirectCloseCommittedHonest (σ := fieldPermutation) A₀ v1Sized
          (fun seed => (U₀ seed).commit₁) (fun seed => (U₀ seed).commit₂)
          (fun seed => (U₀ seed).argue) key
          (Argued.truncatedCodes (σ := fieldPermutation) (A := A₀) U₀ key C₀) profile 72 ∧
          TableGameHonest (fun seed => (A₀ seed).game) C₀ profile fieldPermutation := by
  obtain ⟨prover, each, both⟩ := Argued.truncated_honest_of_prints (σ := fieldPermutation)
    (A := A₀) (n := 72) U₀ key () (V1AlignedGood base circuits words s bases)
    (fun seed T good => good.1)
    (fun seed f x point m batch good => good.2 f x point m batch rfl)
    (fun seed => v1_aligned_game_canEnsure base circuits words s bases seed hosted room)
    (fun seed => DirectCloseCoin.Argued.game_drawsLe
      (v1Reduced_fits base circuits chainApp.block (rLays chainApp.block.fields) words s bases seed))
  refine ⟨prover, each, ?_, fun profile prints => both C₀ profile prints⟩
  refine v1AlignedCodes_prints_of_sized base circuits chainApp.block (rLays chainApp.block.fields)
    words s bases 0 _ fun z b es m plays => ?_
  have total := v1AlignedMessageCodes_total base circuits chainApp.block (rLays chainApp.block.fields)
    words s bases (List.ofFn z)
  have argument := fun pl f point m batch =>
    DirectCloseCoin.Solved.argumentCodes_total total pl f point m batch
  refine BitCodes.sized_of_names _ queryCode blockCode BitCode.unit queryCode_total
    blockCode_total (fun _ => trivial)
    (DirectCloseCoin.Argued.gameCodes_drawsTotal (A := A₀ (List.ofFn z)) total.spot total.field
      argument)
    (Restorer.Names.along _ (fun p live => ?_) (each (List.ofFn z) b).2.2.2) plays
  refine DirectCloseCoin.Argued.sizedPos_of_on (A := A₀ (List.ofFn z)) total.spot total.field
    argument _ (DirectCloseCoin.Argued.PosOn.mono ?_ ?_ _
      ((U₀ (List.ofFn z)).fine_pos_on (key (List.ofFn z)) p live))
  · rintro f ⟨t, rfl⟩
    exact (firstCode_sized _).mpr (t.2.trans_le modulus_le)
  · rintro _ m _ ⟨u, rfl⟩
    exact (mainCode_sized _).mpr ⟨⟨(u.2 .light).trans_lt (by norm_num [Params.TwoSlot.cap]),
      (u.2 .refresh).trans_lt (by norm_num [Params.TwoSlot.cap])⟩,
      fun i past => dite_eq_right (not_lt.mpr past)⟩

/-- **Both classes hold an honest family at some profile**, at the reference block: the
committed class at the codes read through the map of the trees, with 72 restorations, and
the table class at the canonical codes. The profile is the one of
`v1AlignedCodes_prints_of_sized`, a table of moves with no stated bound. -/
theorem v1_aligned_truncated_classes_honest (hosted : 1 ≤ s.hosted)
    (room : tbase + 2 ^ 19 + (103974891 + 69 * 154) ≤ 2 ^ 29) :
    ∃ profile : MachineProfile,
      Argued.DirectCloseCommittedHonest (σ := fieldPermutation) A₀ v1Sized
          (fun seed => (U₀ seed).commit₁) (fun seed => (U₀ seed).commit₂)
          (fun seed => (U₀ seed).argue) key
          (Argued.truncatedCodes (σ := fieldPermutation) (A := A₀) U₀ key C₀) profile 72 ∧
        TableGameHonest (fun seed => (A₀ seed).game) C₀ profile fieldPermutation := by
  obtain ⟨prover, -, ⟨profile, prints⟩, both⟩ := v1_aligned_truncated_honest base circuits
    words s bases key hosted room
  exact ⟨profile, both profile prints⟩

set_option maxRecDepth 8192 in
/-- **The milestone of the register at the v1 sizes for the truncated tables, from an honest
family of the committed class.** At the reference block, for every shape of the register
that hosts an accumulator and every aligned map with room. The final verifier accepts a
proof for a statement with a valid run (`v1_aligned_truncated_accepts`), the canonical codes
of the table game are faithful (`v1AlignedCodes_faithful`), some claim has no valid run
(`v1_nontrivial`), the honest family of the table class follows from `committed`, and the
opening assumption and the lift are theorems of the truncated tables. -/
theorem v1_aligned_truncated_milestone_committed (hosted : 1 ≤ s.hosted)
    (room : tbase + 2 ^ 19 + (103974891 + 69 * 154) ≤ 2 ^ 29) {n : ℕ}
    {slack fserr target : ℝ} {ε : ℕ → ℝ} {attack attackC : MachineProfile}
    (cod : ∀ seed, Codec (ZMod Q) ((P₀ seed).real (key seed)))
    (printer : ∃ (bits : ℕ → ℕ) (Adv : Run bits), attack.Admits bits Adv ∧
      evidenceChance 32 Adv (Argued.FinalHonest (σ := fieldPermutation) A₀ v1Sized
        (fun seed => (U₀ seed).commit₁) (fun seed => (U₀ seed).commit₂)
        (fun seed => (U₀ seed).argue) key tag cod) = 1)
    (committed : Argued.DirectCloseCommittedHonest (σ := fieldPermutation) A₀ v1Sized
          (fun seed => (U₀ seed).commit₁) (fun seed => (U₀ seed).commit₂)
          (fun seed => (U₀ seed).argue) key
          (Argued.truncatedCodes (σ := fieldPermutation) (A := A₀) U₀ key C₀) attackC n)
    (table : TableGameSound (fun seed => (A₀ seed).game) C₀ attackC fieldPermutation ε)
    (fs : fiat_shamir_fixed P₀ key tag cod (answer fieldPermutation)
      (Argued.FinalBad (σ := fieldPermutation) A₀)
      (Argued.truncatedCodes (σ := fieldPermutation) (A := A₀) U₀ key C₀) attack attackC n slack
      fserr)
    (below : finalBound slack fserr 0 0 0 (ε n) 0 (List.replicate 72 (1 / 2 ^ 119)) n ≤ target)
    (small : target < 1) :
    V1AlignedFinalMilestone base circuits chainApp.block (rLays chainApp.block.fields) words s bases
      (fun seed => (U₀ seed).commit₁) (fun seed => (U₀ seed).commit₂)
      (fun seed => (U₀ seed).argue) key tag cod
      (Argued.truncatedCodes (σ := fieldPermutation) (A := A₀) U₀ key C₀)
      (fun _ => CommitProtocol.Relaxation.exact _) (fun (_ : Key) (_ : Empty) => False)
      (PathExtractor.reader P₀ key Unit Empty
        (Argued.truncatedTables (σ := fieldPermutation) (A := A₀) U₀ Key))
      (fun _ _ => 0) attack attackC attackC n n 0 slack fserr 0 0 0 ε target :=
  Argued.truncated_milestone_of_committed (σ := fieldPermutation) (A := A₀) U₀ key C₀ tag cod
    (v1_aligned_truncated_accepts base circuits words s bases key tag cod hosted room) printer
    (v1AlignedCodes_faithful base circuits chainApp.block (rLays chainApp.block.fields) words s bases)
    committed table fs
    (v1_nontrivial base circuits chainApp.block (rLays chainApp.block.fields) words) below small

set_option maxRecDepth 8192 in
/-- **The milestone of the register at the v1 sizes for the truncated tables, for every
honest family, on every tape and at every number of restorations.** At the reference block,
for every shape of the register that hosts an accumulator and every aligned map with room,
take any family `prover` of provers of the committed games, on a tape of any length, that
restores at most `n` times and no position twice, names positions that the map of the trees
keeps, and that the committed verifier accepts with probability 1 with a view whose
statement has a valid run. For every profiles `attack` and `attackC` and every target error
`target < 1`, the milestone holds at `n` from five statements:

* `table`: the bound `ε` on the table game for machines within `attackC`. Not proved.
* `fs`: the Fiat-Shamir step of the committed game at Poseidon2. Not proved.
* `below`: the bound at the numbers is at most `target`.
* `printer`: one machine that `attack` admits prints an accepted honest proof at every
  seed.
* `prints`: one machine within `attackC` prints the image of **this** family under the map
  of the trees at the canonical codes of the table game.

The honest families of the two classes are no hypotheses: they follow from `prints`.

What `n` restricts. `n` is no bound on the work of the machine that attacks the final
verifier, which is bounded by `attack` alone. It bounds the restorations of the family
`prover`, of the family of the committed game that `fs` asserts for each machine within
`attack`, and of the provers of the table game that `table` ranges over, at `ε n`. The
family of `v1_aligned_truncated_honest` restores at most 72 times, so the theorem applies
to it at every `n ≥ 72` (`v1_aligned_milestone_of_prints_ge`), and to no accepted family at
`n = 0` (`Argued.not_milestone_zero`). -/
theorem v1_aligned_milestone_of_prints (hosted : 1 ≤ s.hosted)
    (room : tbase + 2 ^ 19 + (103974891 + 69 * 154) ≤ 2 ^ 29)
    (cod : ∀ seed, Codec (ZMod Q) ((P₀ seed).real (key seed))) {n tape : ℕ}
    (prover : CommittedProvers (PermQuery (RoK.Block (ZMod Q) 12 4)) (RoK.Block (ZMod Q) 12 4)
      P₀ key Unit tape)
    (atMost : ∀ (z : Fin 32 → UInt8) (b : Fin tape → Bool), (prover (List.ofFn z) b).AtMost n)
    (unseen : ∀ (z : Fin 32 → UInt8) (b : Fin tape → Bool), (prover (List.ofFn z) b).Fresh [])
    (names : ∀ (z : Fin 32 → UInt8) (b : Fin tape → Bool),
      (prover (List.ofFn z) b).Names
        (Argued.TruncatedKept (σ := fieldPermutation) (A := A₀) U₀ key (List.ofFn z)))
    (accepted : ∀ (z : Fin 32 → UInt8) (b : Fin tape → Bool),
      Interaction.prob (answer fieldPermutation) ((prover (List.ofFn z) b).replay [] [])
        (fun _ y => ∃ v, follow ((P₀ (List.ofFn z)).real (key (List.ofFn z))) y.1 y.2.1 =
          some (v, true) ∧ Argued.FinalGood (σ := fieldPermutation) A₀ (List.ofFn z) v) = 1)
    {slack fserr target : ℝ} {ε : ℕ → ℝ} {attack attackC : MachineProfile}
    (table : TableGameSound (fun seed => (A₀ seed).game) C₀ attackC fieldPermutation ε)
    (fs : fiat_shamir_fixed P₀ key tag cod (answer fieldPermutation)
      (Argued.FinalBad (σ := fieldPermutation) A₀)
      (Argued.truncatedCodes (σ := fieldPermutation) (A := A₀) U₀ key C₀) attack attackC n slack
      fserr)
    (below : finalBound slack fserr 0 0 0 (ε n) 0 (List.replicate 72 (1 / 2 ^ 119)) n ≤ target)
    (small : target < 1)
    (printer : ∃ (bits : ℕ → ℕ) (Adv : Run bits), attack.Admits bits Adv ∧
      evidenceChance 32 Adv (Argued.FinalHonest (σ := fieldPermutation) A₀ v1Sized
        (fun seed => (U₀ seed).commit₁) (fun seed => (U₀ seed).commit₂)
        (fun seed => (U₀ seed).argue) key tag cod) = 1)
    (prints : Restorer.Prints attackC tape C₀
      (v1AlignedImage base circuits words s bases key prover)) :
    V1AlignedFinalMilestone base circuits chainApp.block (rLays chainApp.block.fields) words s bases
      (fun seed => (U₀ seed).commit₁) (fun seed => (U₀ seed).commit₂)
      (fun seed => (U₀ seed).argue) key tag cod
      (Argued.truncatedCodes (σ := fieldPermutation) (A := A₀) U₀ key C₀)
      (fun _ => CommitProtocol.Relaxation.exact _) (fun (_ : Key) (_ : Empty) => False)
      (PathExtractor.reader P₀ key Unit Empty
        (Argued.truncatedTables (σ := fieldPermutation) (A := A₀) U₀ Key))
      (fun _ _ => 0) attack attackC attackC n n 0 slack fserr 0 0 0 ε target :=
  v1_aligned_truncated_milestone_committed base circuits words s bases key tag hosted room cod
    printer
    (Argued.truncated_committed_of_prints (σ := fieldPermutation) (A := A₀) U₀ key C₀ prover
      atMost unseen names accepted prints) table fs below small

set_option maxRecDepth 8192 in
/-- **The milestone of the register at the v1 sizes at every number `n ≥ 72` of
restorations, for the family of `v1_aligned_truncated_honest`.** It is
`v1_aligned_milestone_of_prints` at a family that an existence statement gives, so its
premise `prints` is about a family that the statement does not name. Some profile prints
the image of that family, so `prints` holds at some `attackC`. The 72 is that family's own
count and no limit of the proof. -/
theorem v1_aligned_milestone_of_prints_ge (hosted : 1 ≤ s.hosted)
    (room : tbase + 2 ^ 19 + (103974891 + 69 * 154) ≤ 2 ^ 29)
    (cod : ∀ seed, Codec (ZMod Q) ((P₀ seed).real (key seed))) :
    ∃ prover : CommittedProvers (PermQuery (RoK.Block (ZMod Q) 12 4)) (RoK.Block (ZMod Q) 12 4)
      P₀ key Unit 0,
      (∀ seed b, (prover seed b).AtMost 72 ∧ (prover seed b).Asks 0) ∧
      (∃ profile : MachineProfile,
        Restorer.Prints profile 0 C₀ (v1AlignedImage base circuits words s bases key prover)) ∧
      ∀ {n : ℕ} {slack fserr target : ℝ} {ε : ℕ → ℝ} {attack attackC : MachineProfile},
        72 ≤ n →
        TableGameSound (fun seed => (A₀ seed).game) C₀ attackC fieldPermutation ε →
        fiat_shamir_fixed P₀ key tag cod (answer fieldPermutation)
      (Argued.FinalBad (σ := fieldPermutation) A₀)
      (Argued.truncatedCodes (σ := fieldPermutation) (A := A₀) U₀ key C₀) attack attackC n slack
      fserr →
        finalBound slack fserr 0 0 0 (ε n) 0 (List.replicate 72 (1 / 2 ^ 119)) n ≤ target →
        target < 1 →
        (∃ (bits : ℕ → ℕ) (Adv : Run bits), attack.Admits bits Adv ∧
      evidenceChance 32 Adv (Argued.FinalHonest (σ := fieldPermutation) A₀ v1Sized
        (fun seed => (U₀ seed).commit₁) (fun seed => (U₀ seed).commit₂)
        (fun seed => (U₀ seed).argue) key tag cod) = 1) →
        Restorer.Prints attackC 0 C₀ (v1AlignedImage base circuits words s bases key prover) →
        V1AlignedFinalMilestone base circuits chainApp.block (rLays chainApp.block.fields) words s bases
      (fun seed => (U₀ seed).commit₁) (fun seed => (U₀ seed).commit₂)
      (fun seed => (U₀ seed).argue) key tag cod
      (Argued.truncatedCodes (σ := fieldPermutation) (A := A₀) U₀ key C₀)
      (fun _ => CommitProtocol.Relaxation.exact _) (fun (_ : Key) (_ : Empty) => False)
      (PathExtractor.reader P₀ key Unit Empty
        (Argued.truncatedTables (σ := fieldPermutation) (A := A₀) U₀ Key))
      (fun _ _ => 0) attack attackC attackC n n 0 slack fserr 0 0 0 ε target := by
  obtain ⟨prover, each, printed, both⟩ := v1_aligned_truncated_honest base circuits words s
    bases key hosted room
  refine ⟨prover, fun seed b => ⟨(each seed b).1, (each seed b).2.1⟩, printed, ?_⟩
  intro n slack fserr target ε attack attackC le table fs below small printer prints
  exact v1_aligned_truncated_milestone_committed base circuits words s bases key tag hosted
    room cod printer (Argued.committedHonest_mono le (both attackC prints).1) table fs below
    small

end ProtogaLattice.Tests.TwoSlotRFinalAlignedHonest

#audit_axioms ProtogaLattice.Tests.TwoSlotRFinalAlignedHonest.v1AlignedImage
#audit_axioms ProtogaLattice.Tests.TwoSlotRFinalAlignedHonest.v1_aligned_truncated_honest
#audit_axioms ProtogaLattice.Tests.TwoSlotRFinalAlignedHonest.v1_aligned_truncated_classes_honest
#audit_axioms ProtogaLattice.Tests.TwoSlotRFinalAlignedHonest.v1_aligned_truncated_milestone_committed
#audit_axioms ProtogaLattice.Tests.TwoSlotRFinalAlignedHonest.v1_aligned_milestone_of_prints
#audit_axioms ProtogaLattice.Tests.TwoSlotRFinalAlignedHonest.v1_aligned_milestone_of_prints_ge
