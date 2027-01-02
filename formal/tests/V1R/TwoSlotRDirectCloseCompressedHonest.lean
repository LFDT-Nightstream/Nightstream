import ProtogaLattice.Proofs.IVC.Scheme.TwoSlotScheduledExact
import tests.V1R.TwoSlotRDirectCloseTableCut
import tests.V1R.TwoSlotRDirectCloseAccHonest
import tests.V1R.TwoSlotRNonVacuity
import tests.Meta.AxiomAudit

/-!
# Variant R at its sizes: the class of the open proposition holds an honest family

Decision record: `paper/decisions/DR-049-canonical-codes-and-machine-composition.md`, section 1.

`V1RDirectCloseCompressedTransfer` bounds the families of provers that one machine within a
profile prints at the canonical codes `v1Codes`. This file shows that the class holds an
honest family at the reference block `chainApp.block`, so the proposition there holds at the
error 1 with no hypothesis.

* `honest_sized`: **an honest prover with sized positions at every seed**: for a run of 66
  steps of the reference application on the schedule, a prover of the deployed table game
  that asks no query, restores at most 72 times, restores and names sized positions alone,
  and is accepted with probability 1 on every oracle on a transcript whose claim has a valid
  run.
* `V1RDirectCloseCompressedHonest`, `v1RDirectCloseCompressedHonest`: **the statement**: some
  profile prints the family, `DirectCloseCompressedHonest` holds there, and
  `V1RDirectCloseCompressedTransfer` holds there at the error 1.

The profile is the one of `v1Codes_prints_of_sized`. It exists, and its machine is a table of
the family's moves with no content: no bound on its size is stated. The honest main message
is the one that `V1RDirectCloseAccSetupNonVacuous` gives with its table cut at `2^29`
(`DirectCloseCoin.Reads`); no theorem says that the uncut table is zero from there on.
-/

namespace ProtogaLattice.Tests.TwoSlotRDirectCloseCompressedHonest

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
  ProtogaLattice.Exec.Poseidon2.Pinned ProtogaLattice.Exec.IVC.DirectFresh
open ProtogaLattice.Claims ProtogaLattice.Tests.TwoSlotRDirectCloseCompressedTransfer
  ProtogaLattice.Tests.TwoSlotRDirectCloseCanonicalCodes
  ProtogaLattice.Compression.Game.Interaction
  ProtogaLattice.Tests.TwoSlotRDirectCloseTableCut
  ProtogaLattice.Tests.TwoSlotRDirectCloseAccHonest ProtogaLattice.Tests.TwoSlotRNonVacuity

attribute [local instance] fact_nonSquare_v1 fact_towerNonSquare_v1 fact_five_lt_v1
attribute [local instance high] neZero_64
local notation "Q" => Params.v1Modulus

variable (base : List ℕ) (circuits : Slots (LaneStepCircuit Q 64 6 20 21 4))
  (words : Slots (List ℕ)) (s : AccShape) (seed : List UInt8)


/-- **An honest prover of the deployed table game with sized positions**, at the reference
block, at every base list, circuits, lane words, seed and shape that hosts an accumulator. It
is the prover of a run on the schedule of 66 steps of `chainApp`, whose final proof holds an
accumulator of the light kind. It asks no query, restores at most 72 times on every path,
restores and names positions with a step count and depths below `2^64` and a main table that
is zero from cell `2^29` on, and on every oracle the game accepts it with probability 1 on a
transcript whose claim has a valid run of the application. -/
theorem honest_sized (hosted : 1 ≤ s.hosted) :
    ∃ X : Restorer (PermQuery (RoK.Block (ZMod Q) 12 4)) (RoK.Block (ZMod Q) 12 4)
        (v1Setup base circuits chainApp.block (rLays chainApp.block.fields) words s seed).game Unit,
      X.AtMost 72 ∧ X.Asks 0 ∧ X.Names (BitCodes.SizedPos (v1Setup base circuits chainApp.block (rLays chainApp.block.fields) words s seed).game (v1BitCodes base circuits chainApp.block (rLays chainApp.block.fields) words s seed)) ∧
        ∀ O : PermQuery (RoK.Block (ZMod Q) 12 4) → RoK.Block (ZMod Q) 12 4,
          prob O (X.erase []) (fun _ y => ∃ T, y.2 = some (some T) ∧
            ¬ (v1Scheme base circuits chainApp.block (rLays chainApp.block.fields) words
              seed).NoValidRun T.close.claim.statement) = 1 := by
  obtain ⟨z0, ωs, length, run, accepts⟩ :=
    (v1RDirectCloseAccSetupNonVacuous base seed).2 circuits words 66 (by norm_num) (by decide)
  obtain ⟨-, p, proof, -, -, -, sure⟩ := accepts
    (fun kind => baseLayout _ (rDeployedLayout 9 nine_children (rWords base seed) seed circuits
      chainApp.block (rCertTags (rWords base seed)) (rLays chainApp.block.fields) words kind))
    s hosted (fun _ => by norm_num)
  have ensure := canEnsure_of_prob_one sure
  have sized := DirectCloseCoin.bitCodes_ensures_of_accepted
    (v1MessageCodes_total base circuits chainApp.block (rLays chainApp.block.fields) words s seed)
    (v1Setup_reads base circuits chainApp.block (rLays chainApp.block.fields) words s seed)
    (by rintro ⟨t, held, -⟩; cases held)
    (fun f x point m batch held => by
      obtain ⟨t, same, -, -, relaxed, -⟩ := held
      obtain rfl := Option.some.inj same
      obtain ⟨small, -, -, within, -⟩ := relaxed.1
      refine ⟨(firstCode_sized f).mpr (lt_trans small (by decide)),
        (mainCode_sized_cut m).mpr ⟨?_, ?_⟩⟩
      · exact lt_of_le_of_lt (within .light) (show Params.TwoSlot.cap < 2 ^ 64 by decide)
      · exact lt_of_le_of_lt (within .refresh) (show Params.TwoSlot.cap < 2 ^ 64 by decide))
    ensure
  obtain ⟨X, atMost, asks, names, accepted⟩ :=
    BitCodes.exists_honest_sized (T := PermQuery (RoK.Block (ZMod Q) 12 4))
      (F := RoK.Block (ZMod Q) 12 4) (v1BitCodes base circuits chainApp.block (rLays chainApp.block.fields) words s seed)
      (DirectCloseCoin.game_drawsLe (S := v1Setup base circuits chainApp.block (rLays chainApp.block.fields) words s seed) (rounds := 33) fun _ => le_of_eq rfl)
      (DirectCloseCoin.bitCodes_drawsTotal
        (v1MessageCodes_total base circuits chainApp.block (rLays chainApp.block.fields) words s
          seed)) sized
  refine ⟨X.mapOut fun _ => (), Restorer.atMost_mapOut _ atMost, Restorer.asks_mapOut _ asks,
    Restorer.names_mapOut _ names, fun O => le_antisymm (Interaction.prob_le_one _ _ _) ?_⟩
  rw [Restorer.prob_erase_mapOut, ← accepted O]
  refine Interaction.prob_mono _ _ fun _ y both => ?_
  obtain ⟨result, t, held, claimed, -⟩ := both
  refine ⟨t, result.trans (congrArg some held), ?_⟩
  have valid : ∀ c : Claim (v1Scheme base circuits chainApp.block (rLays chainApp.block.fields)
      words seed).types Unit, c = ⟨ωs.length, z0, ωs.foldl (v1Scheme base circuits chainApp.block
        (rLays chainApp.block.fields) words seed).scheme.step z0, none⟩ →
      ¬ (v1Scheme base circuits chainApp.block (rLays chainApp.block.fields) words
        seed).NoValidRun c := by
    rintro _ rfl
    rw [VariantR.noValidRun_iff, not_not]
    exact ⟨ωs, rfl, run, rfl⟩
  exact valid _ (congrArg DirectCloseClaim.statement
    (claimed.trans (coinClaim_acc _ _ _ _ _ _ _ _ _ _ proof)))

/-- **The class of the open proposition holds an honest family at the reference block.** For
every base list, circuits, lane words and shape of the register that hosts an accumulator, at
the deployed v1 instance with the block `chainApp.block` on its `field` spans and the
canonical codes `v1Codes`, there is a family of provers with no tape, one for each seed, such
that

* at every seed the prover asks no query and restores at most 72 times on every path;
* at every seed it restores and names sized positions alone: a step count and depths below
  `2^64` and a main table that is zero from cell `2^29` on;
* at every seed, on every oracle, the game accepts it with probability 1 on a transcript whose
  claim has a valid run of the application (`¬ NoValidRun`);
* some profile prints the family at the canonical codes, and at that profile
  `DirectCloseCompressedHonest` holds and `V1RDirectCloseCompressedTransfer` holds at the
  error 1.

The profile is existential: it is the one of `v1Codes_prints_of_sized`, whose machine holds a
table of the family's moves, and no bound on its tape or time is stated. So the last line says
that the proposition is not empty at the reference block, and nothing of the cost of an honest
prover. The honest main table is the accepted one cut at `2^29`. -/
def V1RDirectCloseCompressedHonest : Prop :=
  ∀ (base : List ℕ) (circuits : Slots (LaneStepCircuit Q 64 6 20 21 4))
    (words : Slots (List ℕ)) (s : AccShape), 1 ≤ s.hosted →
    ∃ prover : ∀ seed, (Fin 0 → Bool) →
        Restorer (PermQuery (RoK.Block (ZMod Q) 12 4)) (RoK.Block (ZMod Q) 12 4)
          (v1Setup base circuits chainApp.block (rLays chainApp.block.fields) words s seed).game Unit,
      (∀ seed r, (prover seed r).AtMost 72 ∧ (prover seed r).Asks 0) ∧
      (∀ seed r, (prover seed r).Names (BitCodes.SizedPos (v1Setup base circuits chainApp.block (rLays chainApp.block.fields) words s seed).game (v1BitCodes base circuits chainApp.block (rLays chainApp.block.fields) words s seed))) ∧
      (∀ seed r (O : PermQuery (RoK.Block (ZMod Q) 12 4) → RoK.Block (ZMod Q) 12 4),
        prob O ((prover seed r).erase []) (fun _ y => ∃ T, y.2 = some (some T) ∧
          ¬ (v1Scheme base circuits chainApp.block (rLays chainApp.block.fields) words
            seed).NoValidRun T.close.claim.statement) = 1) ∧
      ∃ profile : MachineProfile,
        Restorer.Prints profile 0 (v1Codes base circuits chainApp.block (rLays chainApp.block.fields) words s) prover ∧
        DirectCloseCompressedHonest (σ := fieldPermutation) (v1Setup base circuits chainApp.block (rLays chainApp.block.fields) words s)
          (v1Codes base circuits chainApp.block (rLays chainApp.block.fields) words s) profile ∧
        V1RDirectCloseCompressedTransfer base circuits chainApp.block
          (rLays chainApp.block.fields) words s profile fun _ => 1

theorem v1RDirectCloseCompressedHonest : V1RDirectCloseCompressedHonest := by
  intro base circuits words s hosted
  choose X atMost asks names accepted using
    fun seed => honest_sized base circuits words s seed hosted
  obtain ⟨profile, prints⟩ := v1Codes_prints_of_sized base circuits chainApp.block
    (rLays chainApp.block.fields) words s 0 (fun seed _ => X seed) fun z _ _ _ plays =>
      BitCodes.sized_of_names _ queryCode blockCode BitCode.unit queryCode_total blockCode_total
        (fun _ => trivial)
        (DirectCloseCoin.bitCodes_drawsTotal (v1MessageCodes_total base circuits chainApp.block
          (rLays chainApp.block.fields) words s (List.ofFn z)))
        (names (List.ofFn z)) plays
  have honest : DirectCloseCompressedHonest (σ := fieldPermutation) (v1Setup base circuits chainApp.block (rLays chainApp.block.fields) words s)
          (v1Codes base circuits chainApp.block (rLays chainApp.block.fields) words s) profile :=
    ⟨0, fun seed _ => X seed, 72, prints, fun z _ => atMost (List.ofFn z),
      fun z _ => accepted (List.ofFn z) _⟩
  exact ⟨fun seed _ => X seed, fun seed _ => ⟨atMost seed, asks seed⟩, fun seed _ => names seed,
    fun seed _ O => accepted seed O, profile, prints, honest,
    compressed_transfer_one _ _ _ _ _ _ _ _ _ _ honest⟩

end ProtogaLattice.Tests.TwoSlotRDirectCloseCompressedHonest

#audit_axioms ProtogaLattice.Tests.TwoSlotRDirectCloseCompressedHonest.honest_sized
#audit_axioms ProtogaLattice.Tests.TwoSlotRDirectCloseCompressedHonest.v1RDirectCloseCompressedHonest
