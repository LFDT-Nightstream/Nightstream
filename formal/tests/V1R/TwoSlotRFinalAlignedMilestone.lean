import ProtogaLattice.Proofs.IVC.Scheme.TwoSlotRDirectCloseSolvedCodes
import ProtogaLattice.Proofs.IVC.Scheme.TwoSlotRFinalArguedMilestone
import tests.V1R.TwoSlotRFinalAlignedSolved
import tests.V1R.TwoSlotRFinalWitness
import tests.Meta.AxiomAudit

/-!
# Variant R at its sizes: the milestone for the final verifier of the register with every
reduction of its message, on an aligned map

Decision records: `paper/decisions/DR-050-final-composition.md` and
`paper/decisions/DR-051-final-proof-size-reduction.md`, section 17.

`tests/V1R/TwoSlotRFinalHonest.lean` states `V1FinalMilestone` for the final verifier whose
argument is the first register's. Here is the same proposition for the final verifier whose
argument is `rAlignedSolved`'s, at the canonical codes of that register's game.

* `v1AlignedMessageCodes`, `v1AlignedBitCodes`, `v1AlignedCodes`: **the canonical codes of
  the game of `rAlignedSolved`**: the codes of `v1Codes` for the two tables, the positions and
  the field, four elements for a round of the first phase, three for a round of the second,
  and the sent values cell by cell.
* `V1AlignedFinalMilestone`: **the milestone, as a proposition.**
* `V1AlignedFinalMilestone.sound`: what it gives.
* `v1_aligned_milestone_accepting`: **three of its premises hold at the reference block**
  where the opening argument is complete: the final verifier accepts a proof of a statement
  with a valid run at every seed, some profile admits a machine that prints one, and some
  claim has no valid run.

No instance of `V1AlignedFinalMilestone` is proved. The instance of `V1FinalMilestone`
(`v1_milestone_of_prints`) is for truncated tables of the first register and rests on
theorems about that register's rounds that are not restated for this one.
-/

namespace ProtogaLattice.Tests.TwoSlotRFinalAlignedMilestone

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
  ProtogaLattice.RoK.PermQuery

attribute [local instance] fact_nonSquare_v1 fact_towerNonSquare_v1 fact_five_lt_v1
attribute [local instance high] neZero_64
local notation "Q" => Params.v1Modulus

/-- **The codes of the message types of the register on an aligned map.** -/
noncomputable def v1AlignedMessageCodes (base : List ℕ)
    (circuits : Slots (LaneStepCircuit Q 64 6 20 21 4)) (B : Block Q 4)
    (lays : Slots (LaneLayoutC 21 (2 ^ 20) 64)) (words : Slots (List ℕ)) (s : AccShape)
    {fbase tbase : ℕ} (bases : AlignedBases s.hosted fbase tbase) (seed : List UInt8) :
    (v1AlignedSolved base circuits B lays words s bases seed).MessageCodes where
  first := firstCode
  main := mainCode
  spot := (BitCode.vec baseCode 134).prod (BitCode.vec baseCode 134)
  field := fieldCode
  head _ _ := (BitCode.vec fieldCode 4 : BitCode (Fin 4 → Fq2 Q 2))
  tail _ _ _ := (BitCode.vec fieldCode 3 : BitCode (Fin 3 → Fq2 Q 2))
  sent := ((((BitCode.vec (BitCode.vec fieldCode 4) 3).prod ((BitCode.vec fieldCode 2).prod
    (BitCode.vec (BitCode.vec (BitCode.vec fieldCode 4) 2) s.hosted))).prod
    (((BitCode.vec fieldCode 3).prod (BitCode.vec (BitCode.vec fieldCode 2) s.hosted)).prod
      ((BitCode.vec (BitCode.vec fieldCode 4) 2).prod
        ((BitCode.vec (BitCode.vec fieldCode 2) s.hosted).prod
          (BitCode.vec (BitCode.vec fieldCode 4) s.hosted))))) :
      BitCode (SolvedNamed 2 s.hosted))

/-- **The codes of the nodes of the register's game.** -/
noncomputable def v1AlignedBitCodes (base : List ℕ)
    (circuits : Slots (LaneStepCircuit Q 64 6 20 21 4)) (B : Block Q 4)
    (lays : Slots (LaneLayoutC 21 (2 ^ 20) 64)) (words : Slots (List ℕ)) (s : AccShape)
    {fbase tbase : ℕ} (bases : AlignedBases s.hosted fbase tbase) (seed : List UInt8) :
    BitCodes (v1AlignedSolved base circuits B lays words s bases seed).game :=
  DirectCloseCoin.Solved.bitCodes (v1AlignedMessageCodes base circuits B lays words s bases seed)

/-- **The canonical codes of the table game of the register on an aligned map**, with the
output `Unit`. -/
noncomputable def v1AlignedCodes (base : List ℕ)
    (circuits : Slots (LaneStepCircuit Q 64 6 20 21 4)) (B : Block Q 4)
    (lays : Slots (LaneLayoutC 21 (2 ^ 20) 64)) (words : Slots (List ℕ)) (s : AccShape)
    {fbase tbase : ℕ} (bases : AlignedBases s.hosted fbase tbase) (seed : List UInt8) :
    Restorer.Codes (PermQuery (RoK.Block (ZMod Q) 12 4)) (RoK.Block (ZMod Q) 12 4)
      (v1AlignedSolved base circuits B lays words s bases seed).game Unit :=
  BitCodes.codes (v1AlignedBitCodes base circuits B lays words s bases seed) queryCode blockCode
    BitCode.unit

section Pinned

variable (base : List ℕ) (circuits : Slots (LaneStepCircuit Q 64 6 20 21 4)) (B : Block Q 4)
  (lays : Slots (LaneLayoutC 21 (2 ^ 20) 64)) (words : Slots (List ℕ)) (s : AccShape)
  {fbase tbase : ℕ} (bases : AlignedBases s.hosted fbase tbase)
  {Key Com₁ Com₂ : Type} [Nonempty Com₁] [Nonempty Com₂]
  (commit₁ : ∀ seed, Key →
    Option (v1AlignedSetup base circuits B lays words s bases seed).First → Com₁)
  (commit₂ : ∀ seed, Key →
    Option (v1AlignedSetup base circuits B lays words s bases seed).Main → Com₂)
  (argue : ∀ seed, Key → Com₁ → Com₂ →
    (v1Reduced base circuits B lays words s bases seed).FineView → Game Bool)
  (key : List UInt8 → Key) (tag : List UInt8 → Fin 4 → ZMod Q)
  (cod : ∀ seed, Codec (ZMod Q)
    ((Argued.finalProtocol (σ := fieldPermutation) (v1Reduced base circuits B lays words s bases)
      v1Sized commit₁ commit₂ argue seed).real (key seed)))
  {α Sol : Type}
  (codes : ∀ seed, Restorer.Codes (PermQuery (RoK.Block (ZMod Q) 12 4)) (RoK.Block (ZMod Q) 12 4)
    ((Argued.finalProtocol (σ := fieldPermutation)
      (v1Reduced base circuits B lays words s bases) v1Sized commit₁ commit₂ argue seed).real
        (key seed)) α)
  (rel : ∀ seed, (Argued.finalProtocol (σ := fieldPermutation)
    (v1Reduced base circuits B lays words s bases) v1Sized commit₁ commit₂ argue
      seed).protocol.Relaxation)
  (Solves : Key → Sol → Prop)
  (strategy : PathExtractor (Argued.finalProtocol (σ := fieldPermutation)
    (v1Reduced base circuits B lays words s bases) v1Sized commit₁ commit₂ argue) key α Sol)
  (δ : MachineProfile → ℕ → ℝ) (attack attackC attackT : MachineProfile)

/-- **The milestone at the v1 sizes for the register of degree 4 on an aligned map, at the
canonical codes of its table game.** It is `Argued.DirectCloseFinalMilestone` for the
argument of `rAlignedSolved` at a block `B`, the bound `v1Sized`, the 72 stage errors
`2^−119` and the canonical codes `v1AlignedCodes`. The codes of the table game are no
parameter. Its parameters are the commitments, the opening argument, the key, the codec, the
codes of the committed game, the relaxation, the strategy of the opening assumption, the
profiles, the numbers and the target error. -/
def V1AlignedFinalMilestone (n m tree : ℕ) (slack fserr εopen δsetup lifterr : ℝ)
    (ε : ℕ → ℝ) (target : ℝ) : Prop :=
  Argued.DirectCloseFinalMilestone (σ := fieldPermutation)
    (v1Reduced base circuits B lays words s bases) v1Sized commit₁ commit₂ argue key tag cod
    codes (v1AlignedCodes base circuits B lays words s bases) rel Solves strategy δ attack
    attackC attackT n m tree 72 slack fserr εopen δsetup lifterr (1 / 2 ^ 119) ε target

variable {base circuits B lays words s bases key tag commit₁ commit₂ argue cod codes rel Solves
  strategy δ attack attackC attackT}

/-- **What the milestone at the v1 sizes gives**, with nothing else assumed: every machine
that `attack` admits prints, on a 32-byte seed and its own coins, a proof string that the
final verifier of the register of degree 4 accepts for a statement with no valid run of the
application with probability at most `target`, and `target < 1`. -/
theorem V1AlignedFinalMilestone.sound {n m tree : ℕ}
    {slack fserr εopen δsetup lifterr target : ℝ} {ε : ℕ → ℝ}
    (milestone : V1AlignedFinalMilestone base circuits B lays words s bases commit₁ commit₂
      argue key tag cod codes rel Solves strategy δ attack attackC attackT n m tree slack fserr
      εopen δsetup lifterr ε target)
    {bits : ℕ → ℕ} (Adv : Run bits) (admitted : attack.Admits bits Adv) :
    ((evidenceChance 32 Adv (Argued.FinalBreak (σ := fieldPermutation)
        (v1Reduced base circuits B lays words s bases) v1Sized commit₁ commit₂ argue key tag
        cod) : ℚ) : ℝ) ≤ target ∧ target < 1 :=
  Argued.DirectCloseFinalMilestone.sound (draws := 69) milestone
    (v1Reduced_fits base circuits B lays words s bases)
    (fun _ _ => ZMod.val_injective Q) (fun _ _ x => by rw [ZMod.card]; exact ZMod.val_lt x)
    Adv admitted

end Pinned

/-- **Three premises of the milestone hold at the reference block where the opening argument
is complete**, for every shape that hosts an accumulator and every aligned map with room:

* at every seed the final verifier accepts some proof string for a statement with a valid
  run of the application (`v1_aligned_final_accepts`);
* some profile admits a machine that prints such a proof at every 32-byte seed;
* at every seed some claim has no valid run of the application (`v1_nontrivial`).

The profile of the second line is a table of one proof string for each seed, with no stated
bound (`Argued.direct_close_honest_printer_exists`). -/
theorem v1_aligned_milestone_accepting (base : List ℕ)
    (circuits : Slots (LaneStepCircuit Q 64 6 20 21 4)) (words : Slots (List ℕ)) (s : AccShape)
    {fbase tbase : ℕ} (bases : AlignedBases s.hosted fbase tbase)
    {Key Com₁ Com₂ : Type} [Nonempty Com₁] [Nonempty Com₂]
    (commit₁ : ∀ seed, Key → Option (v1AlignedSetup base circuits chainApp.block
      (rLays chainApp.block.fields) words s bases seed).First → Com₁)
    (commit₂ : ∀ seed, Key → Option (v1AlignedSetup base circuits chainApp.block
      (rLays chainApp.block.fields) words s bases seed).Main → Com₂)
    (argue : ∀ seed, Key → Com₁ → Com₂ →
      (v1Reduced base circuits chainApp.block (rLays chainApp.block.fields) words s bases
        seed).FineView → Game Bool)
    (key : List UInt8 → Key) (tag : List UInt8 → Fin 4 → ZMod Q)
    (cod : ∀ seed, Codec (ZMod Q)
      ((Argued.finalProtocol (σ := fieldPermutation)
        (v1Reduced base circuits chainApp.block (rLays chainApp.block.fields) words s bases)
        v1Sized commit₁ commit₂ argue seed).real (key seed)))
    (hosted : 1 ≤ s.hosted) (room : tbase + 2 ^ 19 + (103974891 + 69 * 154) ≤ 2 ^ 29)
    (complete : ∀ seed, (Argued.finalProtocol (σ := fieldPermutation)
      (v1Reduced base circuits chainApp.block (rLays chainApp.block.fields) words s bases)
      v1Sized commit₁ commit₂ argue seed).protocol.ArgueComplete (key seed) () ()) :
    (∀ seed, ∃ (proof : List (ZMod Q))
        (stmt : Claim (v1Scheme base circuits chainApp.block (rLays chainApp.block.fields) words
          seed).types Unit),
        Argued.directCloseFinalVerify (σ := fieldPermutation)
          (v1Reduced base circuits chainApp.block (rLays chainApp.block.fields) words s bases)
          v1Sized commit₁ commit₂ argue key tag cod seed stmt proof = true ∧
        ¬ (v1Scheme base circuits chainApp.block (rLays chainApp.block.fields) words
          seed).NoValidRun stmt) ∧
      (∃ (attack : MachineProfile) (Adv : Run fun _ => 0), attack.Admits (fun _ => 0) Adv ∧
        evidenceChance 32 Adv (Argued.FinalHonest (σ := fieldPermutation)
          (v1Reduced base circuits chainApp.block (rLays chainApp.block.fields) words s bases)
          v1Sized commit₁ commit₂ argue key tag cod) = 1) ∧
      ∀ seed, ∃ c : Claim (v1Scheme base circuits chainApp.block (rLays chainApp.block.fields)
        words seed).types Unit,
        (v1Scheme base circuits chainApp.block (rLays chainApp.block.fields) words
          seed).NoValidRun c := by
  have accepted := fun seed => v1_aligned_final_accepts base circuits words s bases commit₁
    commit₂ argue key tag cod seed hosted room (complete seed)
  refine ⟨accepted, Argued.direct_close_honest_printer_exists (σ := fieldPermutation) _ _ _ _ _
    _ _ _ accepted, fun seed => ?_⟩
  exact ProtogaLattice.Tests.TwoSlotRFinalWitness.v1_nontrivial base circuits chainApp.block
    (rLays chainApp.block.fields) words seed

end ProtogaLattice.Tests.TwoSlotRFinalAlignedMilestone

#audit_axioms ProtogaLattice.Tests.TwoSlotRFinalAlignedMilestone.V1AlignedFinalMilestone.sound
#audit_axioms ProtogaLattice.Tests.TwoSlotRFinalAlignedMilestone.v1_aligned_milestone_accepting
