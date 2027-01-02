import ProtogaLattice.Proofs.IVC.Scheme.TwoSlotRDirectCloseSolvedCodes
import ProtogaLattice.Proofs.IVC.Scheme.TwoSlotRFinalArguedMilestone
import tests.V1R.TwoSlotRFinalFreeSolved
import tests.V1R.TwoSlotRFinalWitness
import tests.Meta.AxiomAudit

/-!
# Variant R at its sizes: the milestone for the final verifier of the game on any first table
of the aligned blocks

Decision records: `paper/decisions/DR-050-final-composition.md` and
`paper/decisions/DR-051-final-proof-size-reduction.md`, section 22.

`tests/V1R/TwoSlotRFinalAlignedMilestone.lean` states the milestone for the final verifier
whose argument is `rAlignedSolved`'s. Here is the same proposition for the final verifier
whose argument is that of `v1FreeSolved`, the register of the game on any first table of the
aligned blocks, at the canonical codes of that register's game.

* `freeFirstCode`, `freeFirstCode_width`, `freeFirstCode_sized`: **the code of a first message
  with a table**: the step count in 64 bits, two states, each kind's `η` or a zero bit, the
  declared word of each kind, and the first `2^29` cells of the table. It has
  `2^35 + 2^34 + 1090` bits, and the first messages read back are those with a step count
  below `2^64` and a table that is zero from cell `2^29` on.
* `v1FreeMessageCodes`, `v1FreeBitCodes`, `v1FreeCodes`: **the canonical codes of the game on
  any first table**: `freeFirstCode` for the first message and the codes of
  `v1AlignedMessageCodes` for every other message.
* `V1FreeFinalMilestone`: **the milestone, as a proposition.**
* `V1FreeFinalMilestone.sound`: what it gives.
* `v1_free_milestone_accepting`: **three of its premises hold at the reference block** where
  the opening argument is complete: the final verifier accepts a proof of a statement with a
  valid run at every seed, some profile admits a machine that prints one, and some claim has
  no valid run.

No instance of `V1FreeFinalMilestone` is proved here. The instance for truncated tables, from
five statements, is `v1_free_milestone_of_prints` in `tests/V1R/TwoSlotRFinalFreeHonest.lean`.
-/

namespace ProtogaLattice.Tests.TwoSlotRFinalFreeMilestone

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
  ProtogaLattice.RoK.PermQuery

open ProtogaLattice.Tests.TwoSlotRDirectCloseAlignedGroups

attribute [local instance] fact_nonSquare_v1 fact_towerNonSquare_v1 fact_five_lt_v1
attribute [local instance high] neZero_64
local notation "Q" => Params.v1Modulus

/-- **A first message with a table**: the step count in 64 bits, two states of four elements,
each kind's `η` or a zero bit, the declared word of each kind on `2^25` vertices, and the
first `2^29` cells of the table. -/
def freeFirstCode : BitCode (TableFirst (Fin 4 → ZMod Q) 2 25) :=
  ((BitCode.nat 64).prod ((BitCode.vec baseCode 4).prod ((BitCode.vec baseCode 4).prod
    ((kindsCode (BitCode.option towerCode)).prod ((kindsCode (cubeCode towerCode 25)).prod
      (BitCode.table baseCode 0 (2 ^ 29))))))).retractOn
    (fun f => (f.steps, f.z0, f.zn, f.present, f.word, f.table))
    (fun p => ⟨p.1, p.2.1, p.2.2.1, p.2.2.2.1, p.2.2.2.2.1, p.2.2.2.2.2⟩) (fun _ => True)
    fun _ _ => rfl

theorem freeFirstCode_width : freeFirstCode.width = 2 ^ 35 + 2 ^ 34 + 1090 := by
  simp [freeFirstCode, kindsCode, cubeCode, towerCode, fieldCode, baseCode]

/-- **The sized first messages with a table** are those with a step count below `2^64` and a
table that is zero from cell `2^29` on. -/
theorem freeFirstCode_sized (f : TableFirst (Fin 4 → ZMod Q) 2 25) :
    freeFirstCode.Sized f ↔ f.steps < 2 ^ 64 ∧ ∀ i, 2 ^ 29 ≤ i → f.table i = 0 := by
  simp [freeFirstCode, kindsCode, cubeCode, towerCode, fieldCode, baseCode]

/-- **The codes of the message types of the register on any first table.** -/
noncomputable def v1FreeMessageCodes (base : List ℕ)
    (circuits : Slots (LaneStepCircuit Q 64 6 20 21 4)) (B : Block Q 4)
    (lays : Slots (LaneLayoutC 21 (2 ^ 20) 64)) (words : Slots (List ℕ)) (μ : AlignedMap) (s : AccShape) (host : Hosts μ s) (seed : List UInt8) :
    (v1FreeSolved base circuits B lays words μ s host seed).MessageCodes where
  first := freeFirstCode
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
noncomputable def v1FreeBitCodes (base : List ℕ)
    (circuits : Slots (LaneStepCircuit Q 64 6 20 21 4)) (B : Block Q 4)
    (lays : Slots (LaneLayoutC 21 (2 ^ 20) 64)) (words : Slots (List ℕ)) (μ : AlignedMap) (s : AccShape) (host : Hosts μ s) (seed : List UInt8) :
    BitCodes (v1FreeSolved base circuits B lays words μ s host seed).game :=
  DirectCloseCoin.Solved.bitCodes (v1FreeMessageCodes base circuits B lays words μ s host seed)

/-- **The canonical codes of the table game of the register on any first table**, with the
output `Unit`. -/
noncomputable def v1FreeCodes (base : List ℕ)
    (circuits : Slots (LaneStepCircuit Q 64 6 20 21 4)) (B : Block Q 4)
    (lays : Slots (LaneLayoutC 21 (2 ^ 20) 64)) (words : Slots (List ℕ)) (μ : AlignedMap) (s : AccShape) (host : Hosts μ s) (seed : List UInt8) :
    Restorer.Codes (PermQuery (RoK.Block (ZMod Q) 12 4)) (RoK.Block (ZMod Q) 12 4)
      (v1FreeSolved base circuits B lays words μ s host seed).game Unit :=
  BitCodes.codes (v1FreeBitCodes base circuits B lays words μ s host seed) queryCode blockCode
    BitCode.unit

section Pinned

variable (base : List ℕ) (circuits : Slots (LaneStepCircuit Q 64 6 20 21 4)) (B : Block Q 4)
  (lays : Slots (LaneLayoutC 21 (2 ^ 20) 64)) (words : Slots (List ℕ)) (μ : AlignedMap) (s : AccShape) (host : Hosts μ s)
  {Key Com₁ Com₂ : Type} [Nonempty Com₁] [Nonempty Com₂]
  (commit₁ : ∀ seed, Key →
    Option (v1FreeSetup base circuits B lays words μ s host seed).First → Com₁)
  (commit₂ : ∀ seed, Key →
    Option (v1FreeSetup base circuits B lays words μ s host seed).Main → Com₂)
  (argue : ∀ seed, Key → Com₁ → Com₂ →
    (v1FreeReduced base circuits B lays words μ s host seed).FineView → Game Bool)
  (key : List UInt8 → Key) (tag : List UInt8 → Fin 4 → ZMod Q)
  (cod : ∀ seed, Codec (ZMod Q)
    ((Argued.finalProtocol (σ := fieldPermutation) (v1FreeReduced base circuits B lays words μ s host)
      v1Sized commit₁ commit₂ argue seed).real (key seed)))
  {α Sol : Type}
  (codes : ∀ seed, Restorer.Codes (PermQuery (RoK.Block (ZMod Q) 12 4)) (RoK.Block (ZMod Q) 12 4)
    ((Argued.finalProtocol (σ := fieldPermutation)
      (v1FreeReduced base circuits B lays words μ s host) v1Sized commit₁ commit₂ argue seed).real
        (key seed)) α)
  (rel : ∀ seed, (Argued.finalProtocol (σ := fieldPermutation)
    (v1FreeReduced base circuits B lays words μ s host) v1Sized commit₁ commit₂ argue
      seed).protocol.Relaxation)
  (Solves : Key → Sol → Prop)
  (strategy : PathExtractor (Argued.finalProtocol (σ := fieldPermutation)
    (v1FreeReduced base circuits B lays words μ s host) v1Sized commit₁ commit₂ argue) key α Sol)
  (δ : MachineProfile → ℕ → ℝ) (attack attackC attackT : MachineProfile)

/-- **The milestone at the v1 sizes for the register of degree 4 on any first table, at the
canonical codes of its table game.** It is `Argued.DirectCloseFinalMilestone` for the
argument of `v1FreeSolved` at a block `B`, the bound `v1Sized`, the 72 stage errors
`2^−119` and the canonical codes `v1FreeCodes`. The codes of the table game are no
parameter. Its parameters are the commitments, the opening argument, the key, the codec, the
codes of the committed game, the relaxation, the strategy of the opening assumption, the
profiles, the numbers and the target error. -/
def V1FreeFinalMilestone (n m tree : ℕ) (slack fserr εopen δsetup lifterr : ℝ)
    (ε : ℕ → ℝ) (target : ℝ) : Prop :=
  Argued.DirectCloseFinalMilestone (σ := fieldPermutation)
    (v1FreeReduced base circuits B lays words μ s host) v1Sized commit₁ commit₂ argue key tag cod
    codes (v1FreeCodes base circuits B lays words μ s host) rel Solves strategy δ attack
    attackC attackT n m tree 72 slack fserr εopen δsetup lifterr (1 / 2 ^ 119) ε target

variable {base circuits B lays words μ s host key tag commit₁ commit₂ argue cod codes rel Solves
  strategy δ attack attackC attackT}

/-- **What the milestone at the v1 sizes gives**, with nothing else assumed: every machine
that `attack` admits prints, on a 32-byte seed and its own coins, a proof string that the
final verifier of the register of degree 4 accepts for a statement with no valid run of the
application with probability at most `target`, and `target < 1`. -/
theorem V1FreeFinalMilestone.sound {n m tree : ℕ}
    {slack fserr εopen δsetup lifterr target : ℝ} {ε : ℕ → ℝ}
    (milestone : V1FreeFinalMilestone base circuits B lays words μ s host commit₁ commit₂
      argue key tag cod codes rel Solves strategy δ attack attackC attackT n m tree slack fserr
      εopen δsetup lifterr ε target)
    {bits : ℕ → ℕ} (Adv : Run bits) (admitted : attack.Admits bits Adv) :
    ((evidenceChance 32 Adv (Argued.FinalBreak (σ := fieldPermutation)
        (v1FreeReduced base circuits B lays words μ s host) v1Sized commit₁ commit₂ argue key tag
        cod) : ℚ) : ℝ) ≤ target ∧ target < 1 :=
  Argued.DirectCloseFinalMilestone.sound (draws := 69) milestone
    (v1FreeReduced_fits base circuits B lays words μ s host)
    (fun _ _ => ZMod.val_injective Q) (fun _ _ x => by rw [ZMod.card]; exact ZMod.val_lt x)
    Adv admitted

end Pinned

/-- **Three premises of the milestone hold at the reference block where the opening argument
is complete**, for every shape that hosts an accumulator and each of the three aligned maps:

* at every seed the final verifier accepts some proof string for a statement with a valid
  run of the application (`v1_free_final_accepts`);
* some profile admits a machine that prints such a proof at every 32-byte seed;
* at every seed some claim has no valid run of the application (`v1_nontrivial`).

The profile of the second line is a table of one proof string for each seed, with no stated
bound (`Argued.direct_close_honest_printer_exists`). -/
theorem v1_free_milestone_accepting (base : List ℕ)
    (circuits : Slots (LaneStepCircuit Q 64 6 20 21 4)) (words : Slots (List ℕ)) (μ : AlignedMap) (s : AccShape) (host : Hosts μ s)
    {Key Com₁ Com₂ : Type} [Nonempty Com₁] [Nonempty Com₂]
    (commit₁ : ∀ seed, Key → Option (v1FreeSetup base circuits chainApp.block
      (rLays chainApp.block.fields) words μ s host seed).First → Com₁)
    (commit₂ : ∀ seed, Key → Option (v1FreeSetup base circuits chainApp.block
      (rLays chainApp.block.fields) words μ s host seed).Main → Com₂)
    (argue : ∀ seed, Key → Com₁ → Com₂ →
      (v1FreeReduced base circuits chainApp.block (rLays chainApp.block.fields) words μ s host
        seed).FineView → Game Bool)
    (key : List UInt8 → Key) (tag : List UInt8 → Fin 4 → ZMod Q)
    (cod : ∀ seed, Codec (ZMod Q)
      ((Argued.finalProtocol (σ := fieldPermutation)
        (v1FreeReduced base circuits chainApp.block (rLays chainApp.block.fields) words μ s host)
        v1Sized commit₁ commit₂ argue seed).real (key seed)))
    (hosted : 1 ≤ s.hosted)
    (complete : ∀ seed, (Argued.finalProtocol (σ := fieldPermutation)
      (v1FreeReduced base circuits chainApp.block (rLays chainApp.block.fields) words μ s host)
      v1Sized commit₁ commit₂ argue seed).protocol.ArgueComplete (key seed) () ()) :
    (∀ seed, ∃ (proof : List (ZMod Q))
        (stmt : Claim (v1Scheme base circuits chainApp.block (rLays chainApp.block.fields) words
          seed).types Unit),
        Argued.directCloseFinalVerify (σ := fieldPermutation)
          (v1FreeReduced base circuits chainApp.block (rLays chainApp.block.fields) words μ s host)
          v1Sized commit₁ commit₂ argue key tag cod seed stmt proof = true ∧
        ¬ (v1Scheme base circuits chainApp.block (rLays chainApp.block.fields) words
          seed).NoValidRun stmt) ∧
      (∃ (attack : MachineProfile) (Adv : Run fun _ => 0), attack.Admits (fun _ => 0) Adv ∧
        evidenceChance 32 Adv (Argued.FinalHonest (σ := fieldPermutation)
          (v1FreeReduced base circuits chainApp.block (rLays chainApp.block.fields) words μ s host)
          v1Sized commit₁ commit₂ argue key tag cod) = 1) ∧
      ∀ seed, ∃ c : Claim (v1Scheme base circuits chainApp.block (rLays chainApp.block.fields)
        words seed).types Unit,
        (v1Scheme base circuits chainApp.block (rLays chainApp.block.fields) words
          seed).NoValidRun c := by
  have accepted := fun seed => v1_free_final_accepts base circuits words μ s host commit₁
    commit₂ argue key tag cod seed hosted (complete seed)
  refine ⟨accepted, Argued.direct_close_honest_printer_exists (σ := fieldPermutation) _ _ _ _ _
    _ _ _ accepted, fun seed => ?_⟩
  exact ProtogaLattice.Tests.TwoSlotRFinalWitness.v1_nontrivial base circuits chainApp.block
    (rLays chainApp.block.fields) words seed

end ProtogaLattice.Tests.TwoSlotRFinalFreeMilestone

#audit_axioms ProtogaLattice.Tests.TwoSlotRFinalFreeMilestone.V1FreeFinalMilestone.sound
#audit_axioms ProtogaLattice.Tests.TwoSlotRFinalFreeMilestone.v1_free_milestone_accepting
#audit_axioms ProtogaLattice.Tests.TwoSlotRFinalFreeMilestone.freeFirstCode_width
#audit_axioms ProtogaLattice.Tests.TwoSlotRFinalFreeMilestone.freeFirstCode_sized
