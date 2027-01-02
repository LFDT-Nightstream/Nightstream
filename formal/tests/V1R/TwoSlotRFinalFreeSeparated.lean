import ProtogaLattice.Proofs.IVC.Scheme.TwoSlotRFinalArguedSeparated
import ProtogaLattice.Proofs.IVC.Scheme.TwoSlotRFinalArguedRuns
import tests.V1R.TwoSlotRFinalFreeHonest
import tests.V1R.TwoSlotRFinalFreeDegenerate
import tests.Meta.AxiomAudit

/-!
# Variant R at its sizes: the milestone of the game on any first table, with the honest
machines at profiles of their own

Decision record: `paper/decisions/DR-052-two-slot-ivc-sound.md`, choices 4, 5 and 7.

`V1FreeFinalMilestone` asks an honest machine within the profile of the bound and an honest
family within each class of printed provers. Here those conjuncts sit at profiles of their
own (`Argued.SeparatedMilestone`), for the register of the game on any first table at the v1
sizes with nine children, at the canonical codes `v1FreeCodes`, 72 stages of `2^−119`.

* `V1FreeSeparatedMilestone`: **the separated milestone, as a proposition.**
* `V1FreeSeparatedMilestone.sound`: **what it gives.**
* `v1_free_truncated_honest_side`: **the honest side holds at profiles of its own for the
  truncated tables**, at the reference block, from existing theorems.
* `v1_free_truncated_runs`: **the committed game of the truncated tables has runs of at most
  72 draws.**
* `v1_free_separated_of_truncated`: **the truncated tables meet the separated milestone at
  every number of restorations from 72**, from the bound on the table game, the Fiat-Shamir
  step and the inequality. It is evidence
  that the shape of the statement can be met, and it is not the succinct instance.
* `v1_free_not_separated_rejectAll`, `v1_free_not_separated_acceptAll`: the opening argument
  that rejects everything does not meet it, and neither does the one that accepts everything
  at a profile that admits one named machine.

What is not shown. No succinct instance is proved. The profiles of the honest side are tables
with no stated bound. The floor of `v1_free_separated_of_truncated` is the length of one
honest proof under a codec that an existence statement gives, so it has no number. The
profile that admits the machine of `v1_free_not_separated_acceptAll` is a table of `2^256`
strings.
-/

namespace ProtogaLattice.Tests.TwoSlotRFinalFreeSeparated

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
  ProtogaLattice.Tests.TwoSlotRDirectCloseTableCut ProtogaLattice.Tests.TwoSlotRFinalFreeHonest
  ProtogaLattice.Tests.TwoSlotRFinalFreeDegenerate ProtogaLattice.Compression.Game.Interaction
  ProtogaLattice.RoK.PermQuery

open ProtogaLattice.Tests.TwoSlotRDirectCloseAlignedGroups

attribute [local instance] fact_nonSquare_v1 fact_towerNonSquare_v1 fact_five_lt_v1
attribute [local instance high] neZero_64
local notation "Q" => Params.v1Modulus

section Pinned

variable (base : List ℕ) (circuits : Slots (LaneStepCircuit Q 64 6 20 21 4)) (B : Block Q 4)
  (lays : Slots (LaneLayoutC 21 (2 ^ 20) 64)) (words : Slots (List ℕ)) (μ : AlignedMap)
  (s : AccShape) (host : Hosts μ s)
  {Key Com₁ Com₂ : Type} [Nonempty Com₁] [Nonempty Com₂]
  (commit₁ : ∀ seed, Key →
    Option (v1FreeSetup base circuits B lays words μ s host seed).First → Com₁)
  (commit₂ : ∀ seed, Key →
    Option (v1FreeSetup base circuits B lays words μ s host seed).Main → Com₂)
  (argue : ∀ seed, Key → Com₁ → Com₂ →
    (v1FreeReduced base circuits B lays words μ s host seed).FineView → Game Bool)
  (key : List UInt8 → Key) (tag : List UInt8 → Fin 4 → ZMod Q)
  (cod : ∀ seed, Codec (ZMod Q)
    ((Argued.finalProtocol (σ := fieldPermutation)
      (v1FreeReduced base circuits B lays words μ s host) v1Sized commit₁ commit₂ argue
      seed).real (key seed)))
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

/-- **The separated milestone at the v1 sizes, with nine children, for the register of the
game on any first table, at the canonical codes of its table game.** It is
`Argued.SeparatedMilestone` for the argument of `v1FreeSolved` at a block `B`, the bound
`v1Sized`, the 72 stage errors `2^−119` and the codes `v1FreeCodes`. The honest machines are
within `honest`, `honestC` and `honestT`; the bound is about `attack`, `attackC` and
`attackT`. -/
def V1FreeSeparatedMilestone (honest honestC honestT : MachineProfile) (floor n m tree : ℕ)
    (slack fserr εopen δsetup lifterr : ℝ) (ε : ℕ → ℝ) (target : ℝ) : Prop :=
  Argued.SeparatedMilestone (σ := fieldPermutation)
    (v1FreeReduced base circuits B lays words μ s host) v1Sized commit₁ commit₂ argue key tag cod
    codes (v1FreeCodes base circuits B lays words μ s host) rel Solves strategy δ attack
    attackC attackT honest honestC honestT floor n m tree 72 slack fserr εopen δsetup lifterr
    (1 / 2 ^ 119) ε target

variable {base circuits B lays words μ s host key tag commit₁ commit₂ argue cod codes rel Solves
  strategy δ attack attackC attackT}

/-- **What the separated milestone at the v1 sizes gives**, with nothing else assumed: every
machine that `attack` admits prints, on a 32-byte seed and its own coins, a proof string
that the final verifier accepts for a statement with no valid run of the application with
probability at most `target`, and `target < 1`. No field of the honest side is read. -/
theorem V1FreeSeparatedMilestone.sound {honest honestC honestT : MachineProfile}
    {floor n m tree : ℕ} {slack fserr εopen δsetup lifterr target : ℝ} {ε : ℕ → ℝ}
    (milestone : V1FreeSeparatedMilestone base circuits B lays words μ s host commit₁ commit₂
      argue key tag cod codes rel Solves strategy δ attack attackC attackT honest honestC
      honestT floor n m tree slack fserr εopen δsetup lifterr ε target)
    {bits : ℕ → ℕ} (Adv : Run bits) (admitted : attack.Admits bits Adv) :
    ((evidenceChance 32 Adv (Argued.FinalBreak (σ := fieldPermutation)
        (v1FreeReduced base circuits B lays words μ s host) v1Sized commit₁ commit₂ argue key tag
        cod) : ℚ) : ℝ) ≤ target ∧ target < 1 :=
  Argued.SeparatedMilestone.sound (draws := 69) milestone
    (v1FreeReduced_fits base circuits B lays words μ s host)
    (fun _ _ => ZMod.val_injective Q) (fun _ _ x => by rw [ZMod.card]; exact ZMod.val_lt x)
    Adv admitted

end Pinned

section Truncated

variable (base : List ℕ) (circuits : Slots (LaneStepCircuit Q 64 6 20 21 4))
  (words : Slots (List ℕ)) (μ : AlignedMap) (s : AccShape) (host : Hosts μ s)

local notation "A₀" =>
  v1FreeReduced base circuits chainApp.block (rLays chainApp.block.fields) words μ s host
local notation "U₀" =>
  v1FreeTruncation base circuits chainApp.block (rLays chainApp.block.fields) words μ s host
local notation "C₀" =>
  v1FreeCodes base circuits chainApp.block (rLays chainApp.block.fields) words μ s host
local notation "P₀" =>
  Argued.truncatedProtocol (σ := fieldPermutation) (A := A₀) U₀

variable {Key : Type} (key : List UInt8 → Key) (tag : List UInt8 → Fin 4 → ZMod Q)

/-- **The honest side holds at profiles of its own for the truncated tables**, at the
reference block, for every shape that hosts an accumulator, each aligned map, every key,
tags and codec, with 72 restorations. The profiles are tables with no stated bound
(`Argued.direct_close_honest_printer_exists`, `v1_free_truncated_classes_honest`). -/
theorem v1_free_truncated_honest_side (hosted : 1 ≤ s.hosted)
    (cod : ∀ seed, Codec (ZMod Q) ((P₀ seed).real (key seed))) :
    ∃ honest honestC : MachineProfile,
      Argued.HonestSide (σ := fieldPermutation) A₀ v1Sized (fun seed => (U₀ seed).commit₁)
        (fun seed => (U₀ seed).commit₂) (fun seed => (U₀ seed).argue) key tag cod
        (Argued.truncatedCodes (σ := fieldPermutation) (A := A₀) U₀ key C₀) C₀ honest honestC
        honestC 72 := by
  have accepted := v1_free_truncated_accepts base circuits words μ s host key tag cod hosted
  obtain ⟨honest, Adv, admitted, prints⟩ :=
    Argued.direct_close_honest_printer_exists (σ := fieldPermutation) A₀ v1Sized _ _ _ key tag
      cod accepted
  obtain ⟨honestC, committed, table⟩ :=
    v1_free_truncated_classes_honest base circuits words μ s host key hosted
  exact ⟨honest, honestC,
    ⟨v1_free_truncated_complete base circuits chainApp.block (rLays chainApp.block.fields) words
        μ s host key, accepted, ⟨_, Adv, admitted, prints⟩,
      v1FreeCodes_faithful base circuits chainApp.block (rLays chainApp.block.fields) words μ s
        host, table, committed⟩⟩

/-- **The committed game of the truncated tables has runs of at most 72 draws**, at the
reference block, for every shape that hosts an accumulator, each aligned map, every key
and codec, at every seed: three draws, the 69 of the rounds, and none of the opening
argument. It is the premise `runs` of the proved Fiat-Shamir step over a uniform permutation
(`Committed.final_uniform_le_sim`) at `D = 72`. -/
theorem v1_free_truncated_runs (hosted : 1 ≤ s.hosted)
    (cod : ∀ seed, Codec (ZMod Q) ((P₀ seed).real (key seed))) (seed : List UInt8) :
    RunsLe 72 ((P₀ seed).real (key seed)) 0 := by
  obtain ⟨proof, stmt, verified, -⟩ :=
    v1_free_truncated_accepts base circuits words μ s host key (fun _ _ => 0) cod hosted seed
  obtain ⟨v, result, -⟩ := (finalVerify_eq_true_iff _ _ _ _ _ _ _ _ _).mp verified
  exact Argued.truncated_runsLe (σ := fieldPermutation) (A := A₀) U₀ key (fun _ _ => 0) cod seed
    (v1FreeReduced_fits base circuits chainApp.block (rLays chainApp.block.fields) words μ s
      host seed) proof v result

set_option maxRecDepth 8192 in
/-- **The truncated tables meet the separated milestone at the v1 sizes, at every number of
restorations from 72.** At the reference block, for every shape that hosts an accumulator,
each aligned map and every codec, there are profiles `honest` and `honestC` and a length
`floor` such that, for every `n` with `72 ≤ n`, every profile `attack` with
`floor + 14 ≤ attack.control` and `k + 2 ≤ attack.time.eval k`, every profile `attackC`
whose class holds a family with at most `n` restorations (`inhabited`), and every target
below 1, the separated milestone holds at `n` restorations from three statements:

* `table`: the bound `ε` on the table game for machines within `attackC`. Not proved.
* `fs`: the Fiat-Shamir step of the committed game at Poseidon2, at `n` restorations. Not
  proved.
* `below`: the bound at the numbers is at most `target`.

The profiles and the floor do not depend on `n`. The honest side is no hypothesis: the
honest family restores 72 times. The opening assumption and the lift are theorems of the
truncated tables, at errors 0. This instance is not succinct: a commitment is a table. -/
theorem v1_free_separated_of_truncated (hosted : 1 ≤ s.hosted)
    (cod : ∀ seed, Codec (ZMod Q) ((P₀ seed).real (key seed))) :
    ∃ (honest honestC : MachineProfile) (floor : ℕ),
      ∀ {n : ℕ} {slack fserr target : ℝ} {ε : ℕ → ℝ} {attack attackC : MachineProfile},
        72 ≤ n → floor + 14 ≤ attack.control → (∀ k, k + 2 ≤ attack.time.eval k) →
        (∃ (tape : ℕ) (prover : CommittedProvers (PermQuery (RoK.Block (ZMod Q) 12 4))
            (RoK.Block (ZMod Q) 12 4) P₀ key Unit tape),
          Restorer.Prints (g := fun seed => (P₀ seed).real (key seed)) attackC tape
            (Argued.truncatedCodes (σ := fieldPermutation) (A := A₀) U₀ key C₀) prover ∧
          ∀ (z : Fin 32 → UInt8) (b : Fin tape → Bool), (prover (List.ofFn z) b).AtMost n) →
        TableGameSound (fun seed => (A₀ seed).game) C₀ attackC fieldPermutation ε →
        fiat_shamir_fixed P₀ key tag cod (answer fieldPermutation)
          (Argued.FinalBad (σ := fieldPermutation) A₀)
          (Argued.truncatedCodes (σ := fieldPermutation) (A := A₀) U₀ key C₀) attack attackC n
          slack fserr →
        finalBound slack fserr 0 0 0 (ε n) 0 (List.replicate 72 (1 / 2 ^ 119)) n ≤ target →
        target < 1 →
        V1FreeSeparatedMilestone base circuits chainApp.block (rLays chainApp.block.fields) words
          μ s host (fun seed => (U₀ seed).commit₁) (fun seed => (U₀ seed).commit₂)
          (fun seed => (U₀ seed).argue) key tag cod
          (Argued.truncatedCodes (σ := fieldPermutation) (A := A₀) U₀ key C₀)
          (fun _ => CommitProtocol.Relaxation.exact _) (fun (_ : Key) (_ : Empty) => False)
          (PathExtractor.reader P₀ key Unit Empty
            (Argued.truncatedTables (σ := fieldPermutation) (A := A₀) U₀ Key))
          (fun _ _ => 0) attack attackC attackC honest honestC honestC floor n n 0 slack fserr
          0 0 0 ε target := by
  obtain ⟨honest, honestC, side⟩ :=
    v1_free_truncated_honest_side base circuits words μ s host key tag hosted cod
  obtain ⟨proof, stmt, verified, valid⟩ := side.accepted (List.ofFn fun _ : Fin 32 => 0)
  obtain ⟨out, good⟩ := Argued.finalHonest_of_accepted (σ := fieldPermutation) (A := A₀)
    (sized := v1Sized) (commit₁ := fun seed => (U₀ seed).commit₁)
    (commit₂ := fun seed => (U₀ seed).commit₂) (argue := fun seed => (U₀ seed).argue) (key := key)
    (tag := tag) (cod := cod) _ proof stmt verified valid
  refine ⟨honest, honestC, out.length, ?_⟩
  intro n slack fserr target ε attack attackC least space time inhabited table fs below small
  exact ⟨side.mono least, space, time, ⟨_, out, le_rfl, good⟩, table,
    Argued.truncated_opening (σ := fieldPermutation) (A := A₀) U₀ key
      (fun (_ : Key) (_ : Empty) => False) 0 _, fs,
    Argued.truncated_aligned_lift (σ := fieldPermutation) (A := A₀) U₀ key C₀ attackC n
      inhabited,
    v1_nontrivial base circuits chainApp.block (rLays chainApp.block.fields) words, below, small⟩

end Truncated

section Degenerate

variable (base : List ℕ) (circuits : Slots (LaneStepCircuit Q 64 6 20 21 4)) (B : Block Q 4)
  (lays : Slots (LaneLayoutC 21 (2 ^ 20) 64)) (words : Slots (List ℕ)) (μ : AlignedMap)
  (s : AccShape) (host : Hosts μ s)
  {Key Com₁ Com₂ : Type} [Nonempty Com₁] [Nonempty Com₂]
  (commit₁ : ∀ seed, Key →
    Option (v1FreeSetup base circuits B lays words μ s host seed).First → Com₁)
  (commit₂ : ∀ seed, Key →
    Option (v1FreeSetup base circuits B lays words μ s host seed).Main → Com₂)
  (key : List UInt8 → Key) (tag : List UInt8 → Fin 4 → ZMod Q)

local notation "A₁" => v1FreeReduced base circuits B lays words μ s host

/-- **The opening argument that rejects everything does not meet the separated milestone**,
at any commitments, codes, profiles and numbers: its final verifier accepts no proof
string. -/
theorem v1_free_not_separated_rejectAll
    (cod : ∀ seed, Codec (ZMod Q) ((Argued.finalProtocol (σ := fieldPermutation) A₁ v1Sized
      commit₁ commit₂ (Argued.rejectAll (σ := fieldPermutation) A₁) seed).real (key seed)))
    {α Sol : Type}
    (codes : ∀ seed, Restorer.Codes (PermQuery (RoK.Block (ZMod Q) 12 4))
      (RoK.Block (ZMod Q) 12 4)
      ((Argued.finalProtocol (σ := fieldPermutation) A₁ v1Sized commit₁ commit₂
        (Argued.rejectAll (σ := fieldPermutation) A₁) seed).real (key seed)) α)
    (rel : ∀ seed, (Argued.finalProtocol (σ := fieldPermutation) A₁ v1Sized commit₁ commit₂
      (Argued.rejectAll (σ := fieldPermutation) A₁) seed).protocol.Relaxation)
    (Solves : Key → Sol → Prop)
    (strategy : PathExtractor (Argued.finalProtocol (σ := fieldPermutation) A₁ v1Sized commit₁
      commit₂ (Argued.rejectAll (σ := fieldPermutation) A₁)) key α Sol)
    (δ : MachineProfile → ℕ → ℝ) (attack attackC attackT honest honestC honestT : MachineProfile)
    {floor n m tree : ℕ} {slack fserr εopen δsetup lifterr target : ℝ} {ε : ℕ → ℝ} :
    ¬ V1FreeSeparatedMilestone base circuits B lays words μ s host commit₁ commit₂
      (Argued.rejectAll (σ := fieldPermutation) A₁) key tag cod codes rel Solves strategy δ
      attack attackC attackT honest honestC honestT floor n m tree slack fserr εopen δsetup
      lifterr ε target :=
  Argued.not_separated_of_rejecting
    (Argued.direct_close_rejectAll_rejecting (σ := fieldPermutation) A₁ v1Sized commit₁ commit₂
      key)

/-- **The opening argument that accepts everything does not meet the separated milestone at
any profile that admits one named machine.** Some profile admits a machine that prints, at
every seed, a proof string that the final verifier with this argument accepts for a
statement with no valid run (`Argued.direct_close_acceptAll_forged`). At every profile
`attack` that admits that machine the separated milestone fails, at every codes, strategy,
profiles and numbers. The machine is a table of one string for each seed, so the profile is
not shown to be within any stated control. -/
theorem v1_free_not_separated_acceptAll
    (cod : ∀ seed, Codec (ZMod Q) ((Argued.finalProtocol (σ := fieldPermutation) A₁ v1Sized
      commit₁ commit₂ (fun seed => (A₁ seed).acceptAll) seed).real (key seed))) :
    ∃ (profile : MachineProfile) (Adv : Run fun _ => 0), profile.Admits (fun _ => 0) Adv ∧
      ∀ {α Sol : Type}
        (codes : ∀ seed, Restorer.Codes (PermQuery (RoK.Block (ZMod Q) 12 4))
          (RoK.Block (ZMod Q) 12 4)
          ((Argued.finalProtocol (σ := fieldPermutation) A₁ v1Sized commit₁ commit₂
            (fun seed => (A₁ seed).acceptAll) seed).real (key seed)) α)
        (rel : ∀ seed, (Argued.finalProtocol (σ := fieldPermutation) A₁ v1Sized commit₁ commit₂
          (fun seed => (A₁ seed).acceptAll) seed).protocol.Relaxation)
        (Solves : Key → Sol → Prop)
        (strategy : PathExtractor (Argued.finalProtocol (σ := fieldPermutation) A₁ v1Sized
          commit₁ commit₂ (fun seed => (A₁ seed).acceptAll)) key α Sol)
        (δ : MachineProfile → ℕ → ℝ)
        (attack attackC attackT honest honestC honestT : MachineProfile)
        {floor n m tree : ℕ} {slack fserr εopen δsetup lifterr target : ℝ} {ε : ℕ → ℝ},
        attack.Admits (fun _ => 0) Adv →
        ¬ V1FreeSeparatedMilestone base circuits B lays words μ s host commit₁ commit₂
          (fun seed => (A₁ seed).acceptAll) key tag cod codes rel Solves strategy δ attack
          attackC attackT honest honestC honestT floor n m tree slack fserr εopen δsetup lifterr
          ε target := by
  obtain ⟨profile, Adv, admitted, forged⟩ :=
    Argued.direct_close_acceptAll_forged (σ := fieldPermutation) A₁ v1Sized commit₁ commit₂ key
      tag cod v1Shown (v1_states base circuits B lays words)
  refine ⟨profile, Adv, admitted, ?_⟩
  intro α Sol codes rel Solves strategy δ attack attackC attackT honest honestC honestT floor n
    m tree slack fserr εopen δsetup lifterr target ε admits
  exact Argued.not_separated_of_breaker (draws := 69)
    (v1FreeReduced_fits base circuits B lays words μ s host)
    (fun _ _ => ZMod.val_injective Q) (fun _ _ x => by rw [ZMod.card]; exact ZMod.val_lt x)
    Adv admits forged

end Degenerate

end ProtogaLattice.Tests.TwoSlotRFinalFreeSeparated

#audit_axioms ProtogaLattice.Tests.TwoSlotRFinalFreeSeparated.V1FreeSeparatedMilestone.sound
#audit_axioms ProtogaLattice.Tests.TwoSlotRFinalFreeSeparated.v1_free_truncated_honest_side
#audit_axioms ProtogaLattice.Tests.TwoSlotRFinalFreeSeparated.v1_free_truncated_runs
#audit_axioms ProtogaLattice.Tests.TwoSlotRFinalFreeSeparated.v1_free_separated_of_truncated
#audit_axioms ProtogaLattice.Tests.TwoSlotRFinalFreeSeparated.v1_free_not_separated_rejectAll
#audit_axioms ProtogaLattice.Tests.TwoSlotRFinalFreeSeparated.v1_free_not_separated_acceptAll
