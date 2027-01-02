import ProtogaLattice.Proofs.IVC.Scheme.TwoSlotRFinalArguedDegenerate
import ProtogaLattice.Proofs.IVC.Scheme.TwoSlotRFinalArguedKeyed
import ProtogaLattice.Proofs.IVC.Scheme.TwoSlotRFinalArguedAcceptAll
import tests.V1R.TwoSlotRFinalFreeCodes
import tests.Meta.AxiomAudit

/-!
# Variant R at its sizes: degenerate parameters of the milestone of the game on any first
table of the aligned blocks

Decision record: `paper/decisions/DR-051-final-proof-size-reduction.md`, section 22.

`tests/V1R/TwoSlotRFinalFreeHonest.lean` proves `V1FreeFinalMilestone` for the
truncated tables from five statements. Here are parameters that must not meet it, at every
block, shape and aligned map.

* `v1_free_not_milestone_rejectAll`: **the opening argument that rejects everything does
  not meet the milestone.**
* `v1_free_not_milestone_acceptAll`: **the opening argument that accepts everything does
  not meet the milestone at any profile that admits one named machine**, which some profile
  admits.
* `v1_free_cleanCodes_table_zero`, `v1_free_not_milestone_cleanCodes`: the codes cut
  from the canonical codes have the bound on the table game at 0, and **do not meet the
  milestone** where a path within the bounds is walked to an accepted transcript with no
  valid run.
* `v1_free_keyedCodes_faithful`, `v1_free_keyed_table_zero`: the canonical codes keyed
  by a string for each seed are faithful, and a machine that never prints the key prints
  only families that the table game never accepts on a claim with no valid run.

What is not shown. `V1FreeFinalMilestone` names the canonical codes, so the cut codes and
the keyed codes are no parameter of it: the two statements about them are about
`Argued.DirectCloseFinalMilestone` at the register's game with those codes in place of the
canonical ones. No path of the register's game is shown to be walked to an accepted
transcript with no valid run, so the premises of `v1_free_not_milestone_cleanCodes` are
not shown to hold at any position. The keyed codes are faithful, so no premise of the
generic milestone excludes them; what excludes them is that the milestone at the v1 sizes
names its codes.
-/

namespace ProtogaLattice.Tests.TwoSlotRFinalFreeDegenerate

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
  ProtogaLattice.Tests.TwoSlotRFinalWitness ProtogaLattice.Tests.TwoSlotRFinalFreeWitness
  ProtogaLattice.Tests.TwoSlotRFinalFreeCodes ProtogaLattice.Tests.TwoSlotRFinalNonVacuity
  ProtogaLattice.Tests.TwoSlotRDirectCloseTableCut ProtogaLattice.Compression.Game.Interaction
  ProtogaLattice.RoK.PermQuery

open ProtogaLattice.Tests.TwoSlotRDirectCloseAlignedGroups

attribute [local instance] fact_nonSquare_v1 fact_towerNonSquare_v1 fact_five_lt_v1
attribute [local instance high] neZero_64
local notation "Q" => Params.v1Modulus




variable (base : List ℕ) (circuits : Slots (LaneStepCircuit Q 64 6 20 21 4)) (B : Block Q 4)
  (lays : Slots (LaneLayoutC 21 (2 ^ 20) 64)) (words : Slots (List ℕ)) (μ : AlignedMap) (s : AccShape) (host : Hosts μ s)
  {Key Com₁ Com₂ : Type} [Nonempty Com₁] [Nonempty Com₂]
  (commit₁ : ∀ seed, Key →
    Option (v1FreeSetup base circuits B lays words μ s host seed).First → Com₁)
  (commit₂ : ∀ seed, Key →
    Option (v1FreeSetup base circuits B lays words μ s host seed).Main → Com₂)
  (key : List UInt8 → Key) (tag : List UInt8 → Fin 4 → ZMod Q)

section RejectAll

variable
  (cod : ∀ seed, Codec (ZMod Q) ((Argued.finalProtocol (σ := fieldPermutation) (v1FreeReduced base circuits B lays words μ s host)
      v1Sized commit₁ commit₂ (Argued.rejectAll (σ := fieldPermutation) (v1FreeReduced base circuits B lays words μ s host)) seed).real (key seed)))
  {α Sol : Type}
  (codes : ∀ seed, Restorer.Codes (PermQuery (RoK.Block (ZMod Q) 12 4)) (RoK.Block (ZMod Q) 12 4)
    ((Argued.finalProtocol (σ := fieldPermutation) (v1FreeReduced base circuits B lays words μ s host)
      v1Sized commit₁ commit₂ (Argued.rejectAll (σ := fieldPermutation) (v1FreeReduced base circuits B lays words μ s host)) seed).real (key seed)) α)
  (rel : ∀ seed, (Argued.finalProtocol (σ := fieldPermutation) (v1FreeReduced base circuits B lays words μ s host)
      v1Sized commit₁ commit₂ (Argued.rejectAll (σ := fieldPermutation) (v1FreeReduced base circuits B lays words μ s host)) seed).protocol.Relaxation)
  (Solves : Key → Sol → Prop)
  (strategy : PathExtractor (Argued.finalProtocol (σ := fieldPermutation) (v1FreeReduced base circuits B lays words μ s host)
      v1Sized commit₁ commit₂ (Argued.rejectAll (σ := fieldPermutation) (v1FreeReduced base circuits B lays words μ s host))) key α Sol)
  (δ : MachineProfile → ℕ → ℝ) (attack attackC attackT : MachineProfile)

/-- **The opening argument that rejects everything does not meet the milestone of the
register at the v1 sizes**, at any commitments, codes, profiles and numbers: its final
verifier accepts no proof string. -/
theorem v1_free_not_milestone_rejectAll {n m tree : ℕ} {slack fserr εopen δsetup lifterr target : ℝ} {ε : ℕ → ℝ} :
    ¬ V1FreeFinalMilestone base circuits B lays words μ s host commit₁ commit₂
      (Argued.rejectAll (σ := fieldPermutation) (v1FreeReduced base circuits B lays words μ s host)) key tag cod codes rel Solves strategy δ attack attackC attackT n m tree slack
      fserr εopen δsetup lifterr ε target :=
  fun milestone => Argued.not_milestone_of_rejecting
    (Argued.direct_close_rejectAll_rejecting (σ := fieldPermutation) (v1FreeReduced base circuits B lays words μ s host)
      v1Sized commit₁ commit₂ key) milestone

end RejectAll

section AcceptAll

variable
  (cod : ∀ seed, Codec (ZMod Q) ((Argued.finalProtocol (σ := fieldPermutation) (v1FreeReduced base circuits B lays words μ s host)
      v1Sized commit₁ commit₂ (fun seed => (v1FreeReduced base circuits B lays words μ s host seed).acceptAll) seed).real (key seed)))
  {α Sol : Type}
  (codes : ∀ seed, Restorer.Codes (PermQuery (RoK.Block (ZMod Q) 12 4)) (RoK.Block (ZMod Q) 12 4)
    ((Argued.finalProtocol (σ := fieldPermutation) (v1FreeReduced base circuits B lays words μ s host)
      v1Sized commit₁ commit₂ (fun seed => (v1FreeReduced base circuits B lays words μ s host seed).acceptAll) seed).real (key seed)) α)
  (rel : ∀ seed, (Argued.finalProtocol (σ := fieldPermutation) (v1FreeReduced base circuits B lays words μ s host)
      v1Sized commit₁ commit₂ (fun seed => (v1FreeReduced base circuits B lays words μ s host seed).acceptAll) seed).protocol.Relaxation)
  (Solves : Key → Sol → Prop)
  (strategy : PathExtractor (Argued.finalProtocol (σ := fieldPermutation) (v1FreeReduced base circuits B lays words μ s host)
      v1Sized commit₁ commit₂ (fun seed => (v1FreeReduced base circuits B lays words μ s host seed).acceptAll)) key α Sol)
  (δ : MachineProfile → ℕ → ℝ) (attack attackC attackT : MachineProfile)

/-- **The opening argument that accepts everything does not meet the milestone of the
register at the v1 sizes at any profile that admits one named machine.** Some profile admits
a machine that prints, at every seed, a proof string that the final verifier with this
argument accepts for a statement with no valid run (`Argued.direct_close_acceptAll_forged`).
At every profile `attack` that admits that machine, the milestone fails at every codes,
strategy, profiles and numbers, since it bounds that machine's chance by `target < 1`
(`V1FreeFinalMilestone.sound`). -/
theorem v1_free_not_milestone_acceptAll :
    ∃ (profile : MachineProfile) (Adv : Run fun _ => 0), profile.Admits (fun _ => 0) Adv ∧
      ∀ {α Sol : Type}
        (codes : ∀ seed, Restorer.Codes (PermQuery (RoK.Block (ZMod Q) 12 4))
          (RoK.Block (ZMod Q) 12 4)
          ((Argued.finalProtocol (σ := fieldPermutation) (v1FreeReduced base circuits B lays words μ s host)
      v1Sized commit₁ commit₂ (fun seed => (v1FreeReduced base circuits B lays words μ s host seed).acceptAll) seed).real (key seed)) α)
        (rel : ∀ seed, (Argued.finalProtocol (σ := fieldPermutation) (v1FreeReduced base circuits B lays words μ s host)
      v1Sized commit₁ commit₂ (fun seed => (v1FreeReduced base circuits B lays words μ s host seed).acceptAll) seed).protocol.Relaxation)
        (Solves : Key → Sol → Prop)
        (strategy : PathExtractor (Argued.finalProtocol (σ := fieldPermutation) (v1FreeReduced base circuits B lays words μ s host)
      v1Sized commit₁ commit₂ (fun seed => (v1FreeReduced base circuits B lays words μ s host seed).acceptAll)) key α Sol)
        (δ : MachineProfile → ℕ → ℝ) (attack attackC attackT : MachineProfile)
        {n m tree : ℕ} {slack fserr εopen δsetup lifterr target : ℝ} {ε : ℕ → ℝ},
        attack.Admits (fun _ => 0) Adv →
        ¬ V1FreeFinalMilestone base circuits B lays words μ s host commit₁ commit₂
          (fun seed => (v1FreeReduced base circuits B lays words μ s host seed).acceptAll) key tag cod codes rel Solves strategy δ attack attackC attackT n m tree slack
          fserr εopen δsetup lifterr ε target := by
  obtain ⟨profile, Adv, admitted, forged⟩ :=
    Argued.direct_close_acceptAll_forged (σ := fieldPermutation) (v1FreeReduced base circuits B lays words μ s host)
      v1Sized commit₁ commit₂ key tag cod v1Shown (v1_states base circuits B lays words)
  refine ⟨profile, Adv, admitted, ?_⟩
  intro α Sol codes rel Solves strategy δ attack attackC attackT n m tree slack fserr εopen
    δsetup lifterr target ε admits milestone
  have bound := milestone.sound Adv admits
  have one := congrArg (fun x : ℚ => (x : ℝ)) forged
  exact not_lt.mpr ((Rat.cast_one (α := ℝ)).symm.le.trans (one.symm.le.trans bound.1)) bound.2

end AcceptAll

section Codes

variable (argue : ∀ seed, Key → Com₁ → Com₂ →
    (v1FreeReduced base circuits B lays words μ s host seed).FineView → Game Bool)
  (cod : ∀ seed, Codec (ZMod Q) ((Argued.finalProtocol (σ := fieldPermutation) (v1FreeReduced base circuits B lays words μ s host)
      v1Sized commit₁ commit₂ argue seed).real (key seed)))
  {α Sol : Type}
  (codes : ∀ seed, Restorer.Codes (PermQuery (RoK.Block (ZMod Q) 12 4)) (RoK.Block (ZMod Q) 12 4)
    ((Argued.finalProtocol (σ := fieldPermutation) (v1FreeReduced base circuits B lays words μ s host)
      v1Sized commit₁ commit₂ argue seed).real (key seed)) α)
  (rel : ∀ seed, (Argued.finalProtocol (σ := fieldPermutation) (v1FreeReduced base circuits B lays words μ s host)
      v1Sized commit₁ commit₂ argue seed).protocol.Relaxation)
  (Solves : Key → Sol → Prop)
  (strategy : PathExtractor (Argued.finalProtocol (σ := fieldPermutation) (v1FreeReduced base circuits B lays words μ s host)
      v1Sized commit₁ commit₂ argue) key α Sol)
  (δ : MachineProfile → ℕ → ℝ) (attack attackC attackT : MachineProfile)

/-- **The bound on the table game of the register holds at 0 at the codes cut from the
canonical codes**, at every profile: the class at these codes holds no prover that names a
path to an accepted transcript with no valid run. No property of the game is used. -/
theorem v1_free_cleanCodes_table_zero :
    TableGameSound (fun seed => (v1FreeReduced base circuits B lays words μ s host seed).game)
      (Argued.cleanCodes (σ := fieldPermutation) (v1FreeReduced base circuits B lays words μ s host)
        (v1FreeCodes base circuits B lays words μ s host)) attackT fieldPermutation (fun _ => 0) :=
  Argued.direct_close_table_zero_of_cleanCodes (σ := fieldPermutation) (v1FreeReduced base circuits B lays words μ s host)
    (v1FreeCodes base circuits B lays words μ s host) attackT

/-- **The codes cut from the canonical codes do not meet the milestone of the register's
game at the v1 sizes** where a path within the bounds of the final verifier is walked to an
accepted transcript with no valid run, although the bound on the table game holds at 0 for
them (`v1_free_cleanCodes_table_zero`): they are not faithful there. -/
theorem v1_free_not_milestone_cleanCodes {seed : List UInt8}
    {p : Pos (v1FreeReduced base circuits B lays words μ s host seed).game}
    (here : Argued.FinalWithin (σ := fieldPermutation) (v1FreeReduced base circuits B lays words μ s host) v1Sized seed p)
    {log : Log (Option ((v1Scheme base circuits B lays words seed).CoinTranscript
      (v1Deciders base seed) (Fq2 Q 2)))}
    {T : (v1Scheme base circuits B lays words seed).CoinTranscript (v1Deciders base seed)
      (Fq2 Q 2)}
    (walked : walk log (v1FreeReduced base circuits B lays words μ s host seed).game p = some (some T))
    (bad : (v1Scheme base circuits B lays words seed).NoValidRun T.close.claim.statement)
    {n m tree : ℕ} {slack fserr εopen δsetup lifterr target : ℝ} {ε : ℕ → ℝ} :
    ¬ Argued.DirectCloseFinalMilestone (σ := fieldPermutation) (v1FreeReduced base circuits B lays words μ s host) v1Sized
      commit₁ commit₂ argue key tag cod codes
      (Argued.cleanCodes (σ := fieldPermutation) (v1FreeReduced base circuits B lays words μ s host)
        (v1FreeCodes base circuits B lays words μ s host)) rel Solves strategy δ attack attackC attackT n m tree 72 slack
      fserr εopen δsetup lifterr (1 / 2 ^ 119) ε target :=
  Argued.not_milestone_of_cleanCodes (σ := fieldPermutation) (v1FreeReduced base circuits B lays words μ s host) v1Sized
    commit₁ commit₂ argue key tag cod codes (v1FreeCodes base circuits B lays words μ s host) rel Solves strategy δ attack
    attackC attackT here walked bad

end Codes

/-- **The canonical codes of the register's game keyed by a string for each seed are
faithful** within the bounds of the final verifier, for every key: the premise of the
milestone on the codes does not tell them from the canonical codes. -/
theorem v1_free_keyedCodes_faithful (word : List UInt8 → List Bool) (seed : List UInt8) :
    (Argued.keyedCodes (σ := fieldPermutation) (v1FreeReduced base circuits B lays words μ s host)
      (v1FreeCodes base circuits B lays words μ s host) word seed).Faithful
      (Argued.FinalWithin (σ := fieldPermutation) (v1FreeReduced base circuits B lays words μ s host) v1Sized seed) :=
  Argued.keyedCodes_faithful (σ := fieldPermutation) (v1FreeReduced base circuits B lays words μ s host) v1Sized
    (v1FreeCodes base circuits B lays words μ s host) word (v1FreeCodes_faithful base circuits B lays words μ s host) seed

/-- **At the keyed codes of the register's game a machine that never prints a string with
the seed's key prints only families that the table game never accepts on a claim with no
valid run.** So a bound on the table game at the keyed codes is a bound on the chance that a
machine within the profile prints the key, and no property of the register. The milestone at
the v1 sizes names the canonical codes, and the keyed codes are no parameter of it. -/
theorem v1_free_keyed_table_zero (word : List UInt8 → List Bool) {tape : ℕ}
    (prover : ∀ seed, (Fin tape → Bool) →
      Restorer (PermQuery (RoK.Block (ZMod Q) 12 4)) (RoK.Block (ZMod Q) 12 4)
        (v1FreeReduced base circuits B lays words μ s host seed).game Unit)
    (play : Run (fun _ => 0))
    (reads : ∀ (z : Fin 32 → UInt8) (b : Fin tape → Bool) es m,
      Restorer.Plays (prover (List.ofFn z) b) es m →
        (Argued.keyedCodes (σ := fieldPermutation) (v1FreeReduced base circuits B lays words μ s host)
          (v1FreeCodes base circuits B lays words μ s host) word (List.ofFn z)).move
          (play (extractorInput (extractorInput (seedBits (List.ofFn z)) (List.ofFn b))
            ((Argued.keyedCodes (σ := fieldPermutation) (v1FreeReduced base circuits B lays words μ s host)
              (v1FreeCodes base circuits B lays words μ s host) word (List.ofFn z)).view es)) Fin.elim0) = some m)
    (plain : ∀ (z : Fin 32 → UInt8) (x : List Bool), ¬ word (List.ofFn z) <+: play x Fin.elim0) :
    seedMean tape (fun z b =>
      Interaction.prob (answer fieldPermutation) ((prover (List.ofFn z) b).erase [])
        (fun _ y => ∃ T, y.2 = some (some T) ∧
          (v1Scheme base circuits B lays words (List.ofFn z)).NoValidRun
            T.close.claim.statement)) = 0 :=
  Argued.keyed_table_zero (σ := fieldPermutation) (v1FreeReduced base circuits B lays words μ s host)
    (v1FreeCodes base circuits B lays words μ s host) word prover play reads plain

end ProtogaLattice.Tests.TwoSlotRFinalFreeDegenerate

#audit_axioms ProtogaLattice.Tests.TwoSlotRFinalFreeDegenerate.v1_free_not_milestone_rejectAll
#audit_axioms ProtogaLattice.Tests.TwoSlotRFinalFreeDegenerate.v1_free_not_milestone_acceptAll
#audit_axioms ProtogaLattice.Tests.TwoSlotRFinalFreeDegenerate.v1_free_cleanCodes_table_zero
#audit_axioms ProtogaLattice.Tests.TwoSlotRFinalFreeDegenerate.v1_free_not_milestone_cleanCodes
#audit_axioms ProtogaLattice.Tests.TwoSlotRFinalFreeDegenerate.v1_free_keyedCodes_faithful
#audit_axioms ProtogaLattice.Tests.TwoSlotRFinalFreeDegenerate.v1_free_keyed_table_zero
