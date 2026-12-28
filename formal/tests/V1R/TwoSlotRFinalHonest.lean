import ProtogaLattice.Proofs.IVC.Scheme.TwoSlotRFinalImage
import tests.V1R.TwoSlotRFinalWitness
import tests.Meta.AxiomAudit

/-!
# Variant R at its sizes: the honest families of the truncated tables

Decision record: `paper/decisions/DR-050-final-composition.md`.

`v1_truncated_milestone` takes three honesty facts: a machine that prints an accepted
honest proof (`printer`), an honest family in the table class (`honest`) and one in the
committed class at the codes read through the map of the trees (`committed`). At the
reference block this file reduces the last two to one statement about one machine, and
shows that the statement holds at some profile.

* `v1_game_canEnsure`: the table game can be won with a transcript of a valid run whose
  clear parts are within the bounds of the final verifier.
* `v1_truncated_honest`: **the honest family of the committed games, with 72
  restorations**, whose image under the map of the trees some profile prints at the
  canonical codes, and at every profile that prints the image both classes hold an honest
  family.
* `v1_truncated_classes_honest`: **both classes hold an honest family at some profile.**
* `v1_truncated_milestone_committed`: the milestone without `honest`.
* `v1_truncated_milestone_of_prints`: **the milestone from the bound on the table game, the
  Fiat-Shamir step, the inequality, a machine that prints an accepted honest proof, and a
  machine within `attackC` that prints the image of the honest family.**

What is not shown. The profile at which the image is printed is the one of
`v1Codes_prints_of_sized`: its machine holds a table of the family's moves, one for each
seed, and no bound on its control is stated. It is no profile of an honest prover that
computes its messages, and none is built: the machines of the tree
(`ProtogaLattice/Implementation/Machines`) hold no multiplication in the field, no
Poseidon2 and no sum-check prover, and the honest messages come from an existence
statement (`v1RDirectCloseAccSetupNonVacuous`). At a profile wide enough to hold the table
the two unproved statements of the milestone are as strong as the absence of any break at
that size. So `printer` and the machine that prints the image stay hypotheses of the
milestone at the profiles `attack` and `attackC` of the statement.
-/

namespace ProtogaLattice.Tests.TwoSlotRFinalHonest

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
  ProtogaLattice.Exec.Poseidon2.Pinned ProtogaLattice.Exec.IVC.AdaptiveFoldGame
  ProtogaLattice.Exec.IVC.DirectFresh
open ProtogaLattice.Claims ProtogaLattice.Tests.TwoSlotRDirectCloseCanonicalCodes
  ProtogaLattice.Tests.TwoSlotRDirectCloseCompressedTransfer
  ProtogaLattice.Compression.Game.Interaction ProtogaLattice.RoK.PermQuery
  ProtogaLattice.Tests.TwoSlotRFinalComposition
  ProtogaLattice.Tests.TwoSlotRFinalNonVacuity
  ProtogaLattice.Tests.TwoSlotRDirectCloseTableCut
  ProtogaLattice.Tests.TwoSlotRDirectCloseCompressedHonest
  ProtogaLattice.Tests.TwoSlotRDirectCloseAccHonest ProtogaLattice.Tests.TwoSlotRNonVacuity
  ProtogaLattice.Tests.TwoSlotRFinalWitness

attribute [local instance] fact_nonSquare_v1 fact_towerNonSquare_v1 fact_five_lt_v1
attribute [local instance high] neZero_64
local notation "Q" => Params.v1Modulus

variable (base : List ℕ) (circuits : Slots (LaneStepCircuit Q 64 6 20 21 4))
  (words : Slots (List ℕ)) (s : AccShape)

local notation "S₀" =>
  v1Setup base circuits chainApp.block (rLays chainApp.block.fields) words s
local notation "U₀" =>
  v1Truncation base circuits chainApp.block (rLays chainApp.block.fields) words s
local notation "C₀" =>
  v1Codes base circuits chainApp.block (rLays chainApp.block.fields) words s
local notation "P₀" => truncatedProtocol (σ := fieldPermutation) (S := S₀) U₀

/-- **A transcript of a valid run within the bounds of the final verifier**: its claim has
a valid run of the application, and where it is the transcript of two tables the first has
a step count below `q` and the second has depths within `v1Sized`. -/
def V1Good (seed : List UInt8)
    (T : (v1Scheme base circuits chainApp.block (rLays chainApp.block.fields) words
      seed).CoinTranscript (v1Deciders base seed) (Fq2 Q 2)) : Prop :=
  ¬ (v1Scheme base circuits chainApp.block (rLays chainApp.block.fields) words
      seed).NoValidRun T.close.claim.statement ∧
    ∀ f x point m batch, T = ⟨(S₀ seed).transcript f point m batch, x, (S₀ seed).word f⟩ →
      ((S₀ seed).opening f).seen.Sized ∧ v1Sized ((S₀ seed).shown f m)

/-- **The table game can be won with a transcript of a valid run within the bounds**, at
the reference block, at every seed, for every shape of the register that hosts an
accumulator. The run is the one of 66 steps of `honest_sized`. -/
theorem v1_game_canEnsure (seed : List UInt8) (hosted : 1 ≤ s.hosted) :
    CanEnsure (S₀ seed).game fun res => ∃ T, res = some T ∧ V1Good base circuits words s seed T := by
  obtain ⟨z0, ωs, length, run, accepts⟩ :=
    (v1RDirectCloseAccSetupNonVacuous base seed).2 circuits words 66 (by norm_num) (by decide)
  obtain ⟨-, p, proof, -, -, -, sure⟩ := accepts
    (fun kind => baseLayout _ (rDeployedLayout 9 nine_children (rWords base seed) seed circuits
      chainApp.block (rCertTags (rWords base seed)) (rLays chainApp.block.fields) words kind))
    s hosted (fun _ => by norm_num)
  refine (canEnsure_of_prob_one sure).mono fun res held => ?_
  obtain ⟨T, same, claimed, -, relaxed, -⟩ := held
  refine ⟨T, same, ?_, fun f x point m batch shape => ?_⟩
  · have valid : ∀ c : Claim (v1Scheme base circuits chainApp.block (rLays chainApp.block.fields)
        words seed).types Unit, c = ⟨ωs.length, z0, ωs.foldl (v1Scheme base circuits chainApp.block
          (rLays chainApp.block.fields) words seed).scheme.step z0, none⟩ →
        ¬ (v1Scheme base circuits chainApp.block (rLays chainApp.block.fields) words
          seed).NoValidRun c := by
      rintro _ rfl
      rw [VariantR.noValidRun_iff, not_not]
      exact ⟨ωs, rfl, run, rfl⟩
    exact valid _ (congrArg DirectCloseClaim.statement
      (claimed.trans (coinClaim_acc _ _ _ _ _ _ _ _ _ _ proof)))
  · subst shape
    obtain ⟨small, -, -, within, -⟩ := relaxed.1
    exact ⟨small, within⟩

variable {Key : Type} (key : List UInt8 → Key) (tag : List UInt8 → Fin 4 → ZMod Q)

/-- **The image of a family of provers of the committed games under the map of the trees**:
a family of provers of the table games. -/
noncomputable def v1Image {tape : ℕ}
    (prover : CommittedProvers (PermQuery (RoK.Block (ZMod Q) 12 4)) (RoK.Block (ZMod Q) 12 4)
      P₀ key Unit tape) (seed : List UInt8) (b : Fin tape → Bool) :
    Restorer (PermQuery (RoK.Block (ZMod Q) 12 4)) (RoK.Block (ZMod Q) 12 4) (S₀ seed).game Unit :=
  (prover seed b).along ((S₀ seed).fineEmb v1Sized (U₀ seed).commit₂ (U₀ seed).argue (key seed)
    (U₀ seed).commit₁ (truncatedTables (σ := fieldPermutation) (S := S₀) U₀ Key seed))

/-- **The honest family of the committed games of the truncated tables at the v1 sizes.**
At the reference block, for every shape of the register that hosts an accumulator, some
family of provers of the committed games, on no tape, has the following.

* At every seed the prover asks no query, restores at most 72 times and no position twice,
  and restores and names positions that the map of the trees keeps.
* Some profile prints its image under the map of the trees at the canonical codes of the
  table game.
* At every profile that prints the image, the committed class at the codes read through
  the map holds an honest family with 72 restorations, and the table class holds one.

The profile of the second line is the one of `v1Codes_prints_of_sized`: a table of the
family's moves, with no stated bound. It shows that the third line is about a profile that
exists, and nothing of the cost of an honest prover. -/
theorem v1_truncated_honest (hosted : 1 ≤ s.hosted) :
    ∃ prover : CommittedProvers (PermQuery (RoK.Block (ZMod Q) 12 4)) (RoK.Block (ZMod Q) 12 4)
        P₀ key Unit 0,
      (∀ seed b, (prover seed b).AtMost 72 ∧ (prover seed b).Asks 0 ∧ (prover seed b).Fresh [] ∧
        (prover seed b).Names (TruncatedKept (σ := fieldPermutation) (S := S₀) U₀ key seed)) ∧
      (∃ profile : MachineProfile,
        Restorer.Prints profile 0 C₀ (v1Image base circuits words s key prover)) ∧
      ∀ profile : MachineProfile,
        Restorer.Prints profile 0 C₀ (v1Image base circuits words s key prover) →
        DirectCloseCommittedHonest (σ := fieldPermutation) S₀ v1Sized
            (fun seed => (U₀ seed).commit₁) (fun seed => (U₀ seed).commit₂)
            (fun seed => (U₀ seed).argue) key
            (truncatedCodes (σ := fieldPermutation) (S := S₀) U₀ key C₀) profile 72 ∧
          DirectCloseCompressedHonest (σ := fieldPermutation) S₀ C₀ profile := by
  obtain ⟨prover, each, both⟩ := truncated_honest_of_prints (σ := fieldPermutation) (S := S₀)
    (n := 72) U₀ key () (V1Good base circuits words s) (fun seed T good => good.1)
    (fun seed f x point m batch good => good.2 f x point m batch rfl)
    (fun seed => v1_game_canEnsure base circuits words s seed hosted)
    (fun seed => DirectCloseCoin.game_drawsLe (S := S₀ seed) (rounds := 33) fun _ => le_of_eq rfl)
  refine ⟨prover, each, ?_, fun profile prints => both C₀ profile prints⟩
  refine v1Codes_prints_of_sized base circuits chainApp.block (rLays chainApp.block.fields)
    words s 0 _ fun z b es m plays => ?_
  have total := v1MessageCodes_total base circuits chainApp.block (rLays chainApp.block.fields)
    words s (List.ofFn z)
  refine BitCodes.sized_of_names _ queryCode blockCode BitCode.unit queryCode_total
    blockCode_total (fun _ => trivial) (DirectCloseCoin.bitCodes_drawsTotal total)
    (Restorer.Names.along _ (fun p live => ?_) (each (List.ofFn z) b).2.2.2) plays
  refine DirectCloseCoin.sizedPos_of_on total _ (DirectCloseCoin.PosOn.mono ?_ ?_ _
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
`v1Codes_prints_of_sized`, a table of moves with no stated bound. -/
theorem v1_truncated_classes_honest (hosted : 1 ≤ s.hosted) :
    ∃ profile : MachineProfile,
      DirectCloseCommittedHonest (σ := fieldPermutation) S₀ v1Sized
          (fun seed => (U₀ seed).commit₁) (fun seed => (U₀ seed).commit₂)
          (fun seed => (U₀ seed).argue) key
          (truncatedCodes (σ := fieldPermutation) (S := S₀) U₀ key C₀) profile 72 ∧
        DirectCloseCompressedHonest (σ := fieldPermutation) S₀ C₀ profile := by
  obtain ⟨prover, -, ⟨profile, prints⟩, both⟩ := v1_truncated_honest base circuits words s key
    hosted
  exact ⟨profile, both profile prints⟩

set_option maxRecDepth 8192 in
/-- **The milestone at the v1 sizes for the truncated tables without the honest family of
the table class.** It is `v1_truncated_milestone` without `honest`, which follows from
`committed` (`truncated_compressed_of_committed`). -/
theorem v1_truncated_milestone_committed (hosted : 1 ≤ s.hosted) {n : ℕ} {slack fserr : ℝ}
    {ε : ℕ → ℝ} {attack attackC : MachineProfile}
    (cod : ∀ seed, Codec (ZMod Q) ((P₀ seed).real (key seed)))
    (printer : ∃ (bits : ℕ → ℕ) (Adv : Run bits), attack.Admits bits Adv ∧
      evidenceChance 32 Adv (FinalHonest (σ := fieldPermutation) S₀ v1Sized
        (fun seed => (U₀ seed).commit₁) (fun seed => (U₀ seed).commit₂)
        (fun seed => (U₀ seed).argue) key tag cod) = 1)
    (committed : DirectCloseCommittedHonest (σ := fieldPermutation) S₀ v1Sized
      (fun seed => (U₀ seed).commit₁) (fun seed => (U₀ seed).commit₂)
      (fun seed => (U₀ seed).argue) key
      (truncatedCodes (σ := fieldPermutation) (S := S₀) U₀ key C₀) attackC n)
    (table : DirectCloseCompressedSound (σ := fieldPermutation) S₀ C₀ attackC ε)
    (fs : fiat_shamir_fixed P₀ key tag cod (answer fieldPermutation)
      (FinalBad (σ := fieldPermutation) S₀)
      (truncatedCodes (σ := fieldPermutation) (S := S₀) U₀ key C₀) attack attackC n slack fserr)
    (below : finalBound slack fserr 0 0 0 (ε n) 0 (List.replicate 72 (1 / 2 ^ 119)) n < 1) :
    DirectCloseFinalMilestone (σ := fieldPermutation) S₀ v1Sized
      (fun seed => (U₀ seed).commit₁) (fun seed => (U₀ seed).commit₂)
      (fun seed => (U₀ seed).argue) key tag cod
      (truncatedCodes (σ := fieldPermutation) (S := S₀) U₀ key C₀) C₀
      (fun _ => CommitProtocol.Relaxation.exact _) (fun (_ : Key) (_ : Empty) => False)
      (PathExtractor.reader P₀ key Unit Empty
        (truncatedTables (σ := fieldPermutation) (S := S₀) U₀ Key))
      (fun _ _ => 0) attack attackC attackC n n 0 72 slack fserr 0 0 0 (1 / 2 ^ 119) ε :=
  v1_truncated_milestone base circuits words s key tag hosted cod printer
    (truncated_compressed_of_committed (σ := fieldPermutation) (S := S₀) U₀ key C₀ committed)
    committed table fs below

set_option maxRecDepth 8192 in
/-- **The milestone at the v1 sizes for the truncated tables, from the bound on the table
game, the Fiat-Shamir step, the inequality and two machines.** At the reference block, for
every shape of the register that hosts an accumulator, some family of provers of the
committed games on no tape, which asks no query and restores at most 72 times, has the
following. Some profile prints its image under the map of the trees at the canonical codes.
And for every profiles `attack` and `attackC`, the milestone holds with 72 restorations
from five statements:

* `table`: the bound `ε` on the table game for machines within `attackC`. Not proved.
* `fs`: the Fiat-Shamir step of the committed game at Poseidon2. Not proved.
* `below`: the bound at the numbers is below 1.
* `printer`: one machine that `attack` admits prints an accepted honest proof at every
  seed.
* `prints`: one machine within `attackC` prints the image of the family at the canonical
  codes of the table game.

The honest families of the two classes are no hypotheses: they follow from `prints`. The
last two statements are about machines of honest provers. No such machine is built within
a stated profile, so they are not proved at any `attack` and `attackC` at which `table` and
`fs` are believed. -/
theorem v1_truncated_milestone_of_prints (hosted : 1 ≤ s.hosted)
    (cod : ∀ seed, Codec (ZMod Q) ((P₀ seed).real (key seed))) :
    ∃ prover : CommittedProvers (PermQuery (RoK.Block (ZMod Q) 12 4)) (RoK.Block (ZMod Q) 12 4)
        P₀ key Unit 0,
      (∀ seed b, (prover seed b).AtMost 72 ∧ (prover seed b).Asks 0) ∧
      (∃ profile : MachineProfile,
        Restorer.Prints profile 0 C₀ (v1Image base circuits words s key prover)) ∧
      ∀ {slack fserr : ℝ} {ε : ℕ → ℝ} {attack attackC : MachineProfile},
        DirectCloseCompressedSound (σ := fieldPermutation) S₀ C₀ attackC ε →
        fiat_shamir_fixed P₀ key tag cod (answer fieldPermutation)
          (FinalBad (σ := fieldPermutation) S₀)
          (truncatedCodes (σ := fieldPermutation) (S := S₀) U₀ key C₀) attack attackC 72 slack
          fserr →
        finalBound slack fserr 0 0 0 (ε 72) 0 (List.replicate 72 (1 / 2 ^ 119)) 72 < 1 →
        (∃ (bits : ℕ → ℕ) (Adv : Run bits), attack.Admits bits Adv ∧
          evidenceChance 32 Adv (FinalHonest (σ := fieldPermutation) S₀ v1Sized
            (fun seed => (U₀ seed).commit₁) (fun seed => (U₀ seed).commit₂)
            (fun seed => (U₀ seed).argue) key tag cod) = 1) →
        Restorer.Prints attackC 0 C₀ (v1Image base circuits words s key prover) →
        DirectCloseFinalMilestone (σ := fieldPermutation) S₀ v1Sized
          (fun seed => (U₀ seed).commit₁) (fun seed => (U₀ seed).commit₂)
          (fun seed => (U₀ seed).argue) key tag cod
          (truncatedCodes (σ := fieldPermutation) (S := S₀) U₀ key C₀) C₀
          (fun _ => CommitProtocol.Relaxation.exact _) (fun (_ : Key) (_ : Empty) => False)
          (PathExtractor.reader P₀ key Unit Empty
            (truncatedTables (σ := fieldPermutation) (S := S₀) U₀ Key))
          (fun _ _ => 0) attack attackC attackC 72 72 0 72 slack fserr 0 0 0 (1 / 2 ^ 119) ε := by
  obtain ⟨prover, each, printed, both⟩ := v1_truncated_honest base circuits words s key hosted
  refine ⟨prover, fun seed b => ⟨(each seed b).1, (each seed b).2.1⟩, printed, ?_⟩
  intro slack fserr ε attack attackC table fs below printer prints
  exact v1_truncated_milestone_committed base circuits words s key tag hosted cod printer
    (both attackC prints).1 table fs below

end ProtogaLattice.Tests.TwoSlotRFinalHonest

#audit_axioms ProtogaLattice.Tests.TwoSlotRFinalHonest.V1Good
#audit_axioms ProtogaLattice.Tests.TwoSlotRFinalHonest.v1_game_canEnsure
#audit_axioms ProtogaLattice.Tests.TwoSlotRFinalHonest.v1Image
#audit_axioms ProtogaLattice.Tests.TwoSlotRFinalHonest.v1_truncated_honest
#audit_axioms ProtogaLattice.Tests.TwoSlotRFinalHonest.v1_truncated_classes_honest
#audit_axioms ProtogaLattice.Tests.TwoSlotRFinalHonest.v1_truncated_milestone_committed
#audit_axioms ProtogaLattice.Tests.TwoSlotRFinalHonest.v1_truncated_milestone_of_prints
