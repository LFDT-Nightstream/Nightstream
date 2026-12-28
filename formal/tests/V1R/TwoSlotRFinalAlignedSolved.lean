import ProtogaLattice.Proofs.IVC.Scheme.TwoSlotRDirectCloseArguedHidden
import ProtogaLattice.Proofs.IVC.Scheme.TwoSlotRFinalArgued
import tests.V1R.TwoSlotRDirectCloseAlignedSolvedHonest
import ProtogaLattice.Proofs.IVC.Scheme.TwoSlotScheduledExact
import tests.V1R.TwoSlotRFinalComposition
import tests.Meta.AxiomAudit

/-!
# Variant R at its sizes: the conditional end-to-end bound for the final verifier of the
register with every reduction of its message, on an aligned map

Decision records: `paper/decisions/DR-050-final-composition.md` and
`paper/decisions/DR-051-final-proof-size-reduction.md`, section 17.

`tests/V1R/TwoSlotRFinalComposition.lean` states the bound for the final verifier whose
argument is that of the first register, of degree 8 (`v1Setup`). The sizes of section 16 of
DR-051 are those of another argument: `rAlignedSolved`, of degree 4, on a cell map whose
cells committed before the challenges are in aligned blocks. Here the bound, its premises at
errors 1 and completeness are stated for the final verifier whose argument is that register's
(`Argued.direct_close_final_composition` at `Solved.argued`).

* `v1AlignedSetup`, `v1AlignedSolved`, `v1Reduced`: the setup, the register and its argument
  of a seed at the deployed instance, on an aligned map, with the weights `rAlignedCube` and
  `rAlignedTowerCube` that the honest prover's table is written for.
* `v1AlignedSolved_blind`, `v1_aligned_clear_blind`: **the register's rounds and test read no
  point, and the first message of its committed protocol holds no point in the clear.**
* `v1Reduced_fits`: its draws fit `2^−119` and a path of its rounds has at most 69 draws.
* `v1_aligned_final_composition`: **the bound**, with every error a symbol.
* `v1_aligned_final_composition_trivial`: the four statements hold together at errors 1.
* `V1AlignedGood`, `v1_aligned_game_canEnsure`: **the game can be won with a transcript of a
  valid run within the bounds of the final verifier**, at the reference block, from the
  honest acceptance of `rAlignedSolved`.
* `v1_aligned_final_complete`, `v1_aligned_final_accepts`: **completeness**, and the final
  verifier accepts a proof string for a statement with a valid run where the opening argument
  is complete.
* `v1_aligned_final_maps`: the three maps of section 16 are instances.

The codes of the table game are a parameter here. The canonical codes of this game are
`v1AlignedCodes`, in `tests/V1R/TwoSlotRFinalAlignedMilestone.lean`.
-/

namespace ProtogaLattice.Tests.TwoSlotRFinalAlignedSolved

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
open ProtogaLattice.Claims ProtogaLattice.Compression.Game.Interaction
  ProtogaLattice.RoK.PermQuery

attribute [local instance] fact_nonSquare_v1 fact_towerNonSquare_v1 fact_five_lt_v1
attribute [local instance high] neZero_64
local notation "Q" => Params.v1Modulus

/-- **The setup of a seed at the deployed instance on an aligned map**: `rAlignedSetup` at a
shape on `v1Scheme`, with the deciders `v1Deciders`. -/
noncomputable abbrev v1AlignedSetup (base : List ℕ)
    (circuits : Slots (LaneStepCircuit Q 64 6 20 21 4)) (B : Block Q 4)
    (lays : Slots (LaneLayoutC 21 (2 ^ 20) 64)) (words : Slots (List ℕ)) (s : AccShape)
    {fbase tbase : ℕ} (bases : AlignedBases s.hosted fbase tbase) (seed : List UInt8) :=
  rAlignedSetup 9 nine_children (rWords base seed) seed circuits B (rCertTags (rWords base seed))
    (rSideGadgets 9 (rWords base seed) seed circuits B (rCertTags (rWords base seed))) lays words
    (rWords base seed) s bases

/-- **The register of a seed at the deployed instance on an aligned map**: `rAlignedSolved`
with the weights of the map, `rAlignedCube` and `rAlignedTowerCube`. -/
noncomputable abbrev v1AlignedSolved (base : List ℕ)
    (circuits : Slots (LaneStepCircuit Q 64 6 20 21 4)) (B : Block Q 4)
    (lays : Slots (LaneLayoutC 21 (2 ^ 20) 64)) (words : Slots (List ℕ)) (s : AccShape)
    {fbase tbase : ℕ} (bases : AlignedBases s.hosted fbase tbase) (seed : List UInt8) :
    (v1AlignedSetup base circuits B lays words s bases seed).Solved :=
  rAlignedSolved 9 nine_children (rWords base seed) seed circuits B (rCertTags (rWords base seed))
    (rSideGadgets 9 (rWords base seed) seed circuits B (rCertTags (rWords base seed))) lays words
    (rWords base seed) s bases
    (rAlignedCube 9 nine_children (rWords base seed) seed circuits B
      (rCertTags (rWords base seed))
      (rSideGadgets 9 (rWords base seed) seed circuits B (rCertTags (rWords base seed))) lays
      words tbase)
    (rAlignedTowerCube 9 nine_children (rWords base seed) seed circuits B
      (rCertTags (rWords base seed))
      (rSideGadgets 9 (rWords base seed) seed circuits B (rCertTags (rWords base seed))) lays
      words tbase)

/-- **The rounds and the test of the register's argument read no point.** At a view and at
the view without the points (`CompactView.hide`) the batch, the weights, the forms, the sent
values, the claimed values and the ends are the same (`rAlignedSolved_blind`), the encoding
of the first rounds is one constant, and the encoding of the later rounds reads the view
only in the batch's number of rounds. -/
theorem v1AlignedSolved_blind (base : List ℕ)
    (circuits : Slots (LaneStepCircuit Q 64 6 20 21 4)) (B : Block Q 4)
    (lays : Slots (LaneLayoutC 21 (2 ^ 20) 64)) (words : Slots (List ℕ)) (s : AccShape)
    {fbase tbase : ℕ} (bases : AlignedBases s.hosted fbase tbase) (seed : List UInt8) :
    (v1AlignedSolved base circuits B lays words s bases seed).argued.Blind := by
  intro V
  obtain ⟨batch, weights, forms, sent, claimed, ends⟩ :=
    rAlignedSolved_blind 9 nine_children (rWords base seed) seed circuits B
      (rCertTags (rWords base seed))
      (rSideGadgets 9 (rWords base seed) seed circuits B (rCertTags (rWords base seed))) lays
      words (rWords base seed) s bases
      (rAlignedCube 9 nine_children (rWords base seed) seed circuits B
        (rCertTags (rWords base seed))
        (rSideGadgets 9 (rWords base seed) seed circuits B (rCertTags (rWords base seed))) lays
        words tbase)
      (rAlignedTowerCube 9 nine_children (rWords base seed) seed circuits B
        (rCertTags (rWords base seed))
        (rSideGadgets 9 (rWords base seed) seed circuits B (rCertTags (rWords base seed))) lays
        words tbase) V.hide V (CompactView.hide_hide V)
  refine DirectCloseCoin.Solved.argued_congr _ rfl rfl rfl batch weights ?_ ?_ forms claimed
    ends sent
  · exact heq_of_rounds (congrArg (fun b => b.n) batch) fun _ _ =>
      (v1AlignedSolved base circuits B lays words s bases seed).split.base.codec V fun _ => 0
  · exact heq_of_rounds (E := Fq2 Q 2) (congrArg (fun b => b.n) batch)
      fun n (α : Fin n → Fq2 Q 2) (hint : Fq2 Q 2) => RoundCodec.offsetQuotient (fun i => (List.ofFn α).getD i 0)
        (fun i => 2 ^ (n - i - 1) * hint) 3

/-- **The argument of the register of a seed**, as public rounds and one test, with the
clear part that the register sends: the statement and each accumulator's `η`, without its
points (`Argued.hidden`). -/
noncomputable abbrev v1Reduced (base : List ℕ)
    (circuits : Slots (LaneStepCircuit Q 64 6 20 21 4)) (B : Block Q 4)
    (lays : Slots (LaneLayoutC 21 (2 ^ 20) 64)) (words : Slots (List ℕ)) (s : AccShape)
    {fbase tbase : ℕ} (bases : AlignedBases s.hosted fbase tbase) (seed : List UInt8) :
    (v1AlignedSetup base circuits B lays words s bases seed).Argued :=
  DirectCloseCoin.Argued.hidden (v1AlignedSolved_blind base circuits B lays words s bases seed)

/-- **The game around the argument is the register's game.** -/
theorem v1Reduced_game (base : List ℕ) (circuits : Slots (LaneStepCircuit Q 64 6 20 21 4))
    (B : Block Q 4) (lays : Slots (LaneLayoutC 21 (2 ^ 20) 64)) (words : Slots (List ℕ))
    (s : AccShape) {fbase tbase : ℕ} (bases : AlignedBases s.hosted fbase tbase)
    (seed : List UInt8) :
    (v1Reduced base circuits B lays words s bases seed).game =
      (v1AlignedSolved base circuits B lays words s bases seed).game :=
  rfl

/-- **The register's draws fit `2^−119` and a path of its rounds has at most 69 draws**: the
mixing challenge, four challenges, 33 rounds, two challenges and the 29 rounds of the main
sum-check. -/
theorem v1Reduced_fits (base : List ℕ) (circuits : Slots (LaneStepCircuit Q 64 6 20 21 4))
    (B : Block Q 4) (lays : Slots (LaneLayoutC 21 (2 ^ 20) 64)) (words : Slots (List ℕ))
    (s : AccShape) {fbase tbase : ℕ} (bases : AlignedBases s.hosted fbase tbase)
    (seed : List UInt8) :
    (v1Reduced base circuits B lays words s bases seed).Fits (1 / 2 ^ 119) 69 :=
  DirectCloseCoin.Argued.hidden_fits _ (DirectCloseCoin.Solved.argued_fits _
    (rAlignedSolved_fits 9 nine_children (rWords base seed) seed circuits B
      (rCertTags (rWords base seed))
      (rSideGadgets 9 (rWords base seed) seed circuits B (rCertTags (rWords base seed))) lays
      words s bases _ _) (rounds := 33) fun _ => le_of_eq rfl)

section Bound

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
  {α α' Sol : Type}
  (codes : ∀ seed, Restorer.Codes (PermQuery (RoK.Block (ZMod Q) 12 4)) (RoK.Block (ZMod Q) 12 4)
    ((Argued.finalProtocol (σ := fieldPermutation)
      (v1Reduced base circuits B lays words s bases) v1Sized commit₁ commit₂ argue seed).real
        (key seed)) α)
  (codesT : ∀ seed, Restorer.Codes (PermQuery (RoK.Block (ZMod Q) 12 4))
    (RoK.Block (ZMod Q) 12 4) (v1AlignedSolved base circuits B lays words s bases seed).game α')
  (rel : ∀ seed, (Argued.finalProtocol (σ := fieldPermutation)
    (v1Reduced base circuits B lays words s bases) v1Sized commit₁ commit₂ argue
      seed).protocol.Relaxation)
  (Solves : Key → Sol → Prop)
  (strategy : PathExtractor (Argued.finalProtocol (σ := fieldPermutation)
    (v1Reduced base circuits B lays words s bases) v1Sized commit₁ commit₂ argue) key α Sol)
  (δ : MachineProfile → ℕ → ℝ) (attack attackC attackT : MachineProfile)

/-- **The first message of the committed protocol of the final register holds no point in
the clear.** At every seed, two first tables with one statement, the same kinds held and the
same `η`s have the same clear part, whatever their `α`s and `τ`s. The clear part is a
`VariantR.Blind`: the step count, the two states and each held accumulator's `η`
(`Blind.ext_of_held`). -/
theorem v1_aligned_clear_blind (seed : List UInt8)
    (f f' : (v1AlignedSetup base circuits B lays words s bases seed).First)
    (statement :
      ((v1AlignedSetup base circuits B lays words s bases seed).opening f).seen.statement =
        ((v1AlignedSetup base circuits B lays words s bases seed).opening f').seen.statement)
    (etas : ∀ kind,
      (((v1AlignedSetup base circuits B lays words s bases seed).opening f).seen.accs kind).map
          (·.η) =
        (((v1AlignedSetup base circuits B lays words s bases seed).opening f').seen.accs
          kind).map (·.η)) :
    (Argued.finalProtocol (σ := fieldPermutation) (v1Reduced base circuits B lays words s bases)
        v1Sized commit₁ commit₂ argue seed).clear (some f) =
      (Argued.finalProtocol (σ := fieldPermutation) (v1Reduced base circuits B lays words s bases)
        v1Sized commit₁ commit₂ argue seed).clear (some f') :=
  DirectCloseCoin.Argued.hidden_clear_eq _ v1Sized (commit₁ seed) (commit₂ seed) (argue seed) f f'
    statement etas

/-- **The conditional end-to-end bound at the v1 sizes of variant R for the register of
degree 4 on an aligned map**, with nine children, for every base list, every block, every
shape of the register and every aligned map (`AlignedBases`), on Poseidon2. The final
verifier is the one whose argument is `rAlignedSolved`'s: the register whose messages
`rAlignedSolved_shape` counts.

It takes the four statements of `v1_final_composition`, for this game, none of them proved:
the bound of the table game of `rAlignedSolved` for bounded machines at the codes `codesT`
(`TableGameSound`), the opening assumption with a second commitment
(`two_checkpoint_opening_assumption`), the Fiat-Shamir step at Poseidon2
(`fiat_shamir_fixed`), and the lift from the committed games to the table games
(`explained_path_lift`), which is an unfinished proof.

The conclusion: for every machine that `attack` admits, the probability, over a uniform
32-byte seed and the machine's tape, that it prints a proof string that the final verifier
accepts for a statement with no valid run of the application is at most

`slack · ((n + 1) · (εopen + 72 · 2^−119) + δsetup + δ attackC n + ε m + lifterr) + fserr`.

The 72 stages are the three draws before the argument and the 69 of its rounds, as for the
first register. Every error is a symbol of the statement. No number is claimed for any of
them. The codes `codesT` of the table game are a parameter. -/
theorem v1_aligned_final_composition {n m tree : ℕ}
    {slack fserr εopen δsetup lifterr : ℝ} {ε : ℕ → ℝ}
    (table : TableGameSound
      (fun seed => (v1AlignedSolved base circuits B lays words s bases seed).game) codesT attackT
      fieldPermutation ε)
    (opening : two_checkpoint_opening_assumption
      (Argued.finalProtocol (σ := fieldPermutation) (v1Reduced base circuits B lays words s bases)
        v1Sized commit₁ commit₂ argue) key (fun _ : Unit => answer fieldPermutation) rel Solves
      tree εopen δsetup codes δ strategy)
    (fs : fiat_shamir_fixed
      (Argued.finalProtocol (σ := fieldPermutation) (v1Reduced base circuits B lays words s bases)
        v1Sized commit₁ commit₂ argue) key tag cod (answer fieldPermutation)
      (Argued.FinalBad (σ := fieldPermutation) (v1Reduced base circuits B lays words s bases))
      codes attack attackC n slack fserr)
    (lift : explained_path_lift
      (Argued.finalProtocol (σ := fieldPermutation) (v1Reduced base circuits B lays words s bases)
        v1Sized commit₁ commit₂ argue) key (fun _ : Unit => answer fieldPermutation) rel strategy
      (fun seed => (v1AlignedSolved base circuits B lays words s bases seed).game)
      (fun seed T => (v1Scheme base circuits B lays words seed).NoValidRun
        T.close.claim.statement)
      codes codesT attackC attackT n m lifterr)
    {bits : ℕ → ℕ} (Adv : Run bits) (admitted : attack.Admits bits Adv) :
    ((evidenceChance 32 Adv (Argued.FinalBreak (σ := fieldPermutation)
        (v1Reduced base circuits B lays words s bases) v1Sized commit₁ commit₂ argue key tag
        cod) : ℚ) : ℝ) ≤
      finalBound slack fserr εopen δsetup (δ attackC n) (ε m) lifterr
        (List.replicate 72 (1 / 2 ^ 119)) n :=
  Argued.direct_close_final_composition (σ := fieldPermutation)
    (v1Reduced base circuits B lays words s bases) v1Sized commit₁ commit₂ argue key tag cod codes
    codesT rel Solves strategy δ attack attackC attackT table opening fs lift
    (v1Reduced_fits base circuits B lays words s bases)
    (fun _ _ => ZMod.val_injective Q) (fun _ _ x => by rw [ZMod.card]; exact ZMod.val_lt x)
    Adv admitted

/-- **The four statements hold together at the v1 sizes at errors 1 for the register of
degree 4**, where one machine within `attackC` prints a family of provers of the committed
games and one within `attackT` a family of provers of the table games; the bound is then at
least 1. -/
theorem v1_aligned_final_composition_trivial {n m tree tape tape' : ℕ}
    (prover : CommittedProvers (PermQuery (RoK.Block (ZMod Q) 12 4)) (RoK.Block (ZMod Q) 12 4)
      (Argued.finalProtocol (σ := fieldPermutation) (v1Reduced base circuits B lays words s bases)
        v1Sized commit₁ commit₂ argue) key α tape)
    (prints : Restorer.Prints
      (g := fun seed => (Argued.finalProtocol (σ := fieldPermutation)
        (v1Reduced base circuits B lays words s bases) v1Sized commit₁ commit₂ argue seed).real
          (key seed))
      attackC tape codes prover)
    (atMost : ∀ (z : Fin 32 → UInt8) (b : Fin tape → Bool), (prover (List.ofFn z) b).AtMost n)
    (lifted : ∀ seed, (Fin tape' → Bool) →
      Restorer (PermQuery (RoK.Block (ZMod Q) 12 4)) (RoK.Block (ZMod Q) 12 4)
        (v1AlignedSolved base circuits B lays words s bases seed).game α')
    (printsT : Restorer.Prints
      (g := fun seed => (v1AlignedSolved base circuits B lays words s bases seed).game) attackT
      tape' codesT lifted)
    (atMostT : ∀ (z : Fin 32 → UInt8) (b : Fin tape' → Bool),
      (lifted (List.ofFn z) b).AtMost m) :
    TableGameSound
        (fun seed => (v1AlignedSolved base circuits B lays words s bases seed).game) codesT
        attackT fieldPermutation (fun _ => 1) ∧
      two_checkpoint_opening_assumption
        (Argued.finalProtocol (σ := fieldPermutation)
          (v1Reduced base circuits B lays words s bases) v1Sized commit₁ commit₂ argue) key
        (fun _ : Unit => answer fieldPermutation) rel Solves tree 0 1 codes (fun _ _ => 0)
        (PathExtractor.silent (Argued.finalProtocol (σ := fieldPermutation)
          (v1Reduced base circuits B lays words s bases) v1Sized commit₁ commit₂ argue) key α
          Sol) ∧
      fiat_shamir_fixed
        (Argued.finalProtocol (σ := fieldPermutation)
          (v1Reduced base circuits B lays words s bases) v1Sized commit₁ commit₂ argue) key tag
        cod (answer fieldPermutation)
        (Argued.FinalBad (σ := fieldPermutation) (v1Reduced base circuits B lays words s bases))
        codes attack attackC n 1 1 ∧
      explained_path_lift
        (Argued.finalProtocol (σ := fieldPermutation)
          (v1Reduced base circuits B lays words s bases) v1Sized commit₁ commit₂ argue) key
        (fun _ : Unit => answer fieldPermutation) rel
        (PathExtractor.silent (Argued.finalProtocol (σ := fieldPermutation)
          (v1Reduced base circuits B lays words s bases) v1Sized commit₁ commit₂ argue) key α
          Sol)
        (fun seed => (v1AlignedSolved base circuits B lays words s bases seed).game)
        (fun seed T => (v1Scheme base circuits B lays words seed).NoValidRun
          T.close.claim.statement)
        codes codesT attackC attackT n m 1 ∧
      ∀ (es : List ℝ), (∀ e ∈ es, 0 ≤ e) → 1 ≤ finalBound 1 1 0 1 0 1 1 es n :=
  Argued.direct_close_final_composition_trivial (σ := fieldPermutation)
    (v1Reduced base circuits B lays words s bases) v1Sized commit₁ commit₂ argue key tag cod codes
    codesT rel Solves attack attackC attackT prover prints atMost lifted printsT atMostT

/-- **Completeness of the final verifier of the register of degree 4 at the v1 sizes.** At a
seed, if the register's game can be won with a transcript in `Good`, every transcript in
`Good` has a step count below `q` and depths at most the cap, and the opening argument is
complete, then the final verifier accepts some proof string for the statement of a transcript
in `Good`. -/
theorem v1_aligned_final_complete (seed : List UInt8)
    (Good : (v1Scheme base circuits B lays words seed).CoinTranscript (v1Deciders base seed)
      (Fq2 Q 2) → Prop)
    (within : ∀ f x point m batch,
      Good ⟨(v1AlignedSetup base circuits B lays words s bases seed).transcript f point m batch,
        x, (v1AlignedSetup base circuits B lays words s bases seed).word f⟩ →
        ((v1AlignedSetup base circuits B lays words s bases seed).opening f).seen.Sized ∧
          v1Sized ((v1AlignedSetup base circuits B lays words s bases seed).shown f m))
    (ensure : CanEnsure (v1AlignedSolved base circuits B lays words s bases seed).game
      fun res => ∃ T, res = some T ∧ Good T)
    (complete : (Argued.finalProtocol (σ := fieldPermutation)
      (v1Reduced base circuits B lays words s bases) v1Sized commit₁ commit₂ argue
        seed).protocol.ArgueComplete (key seed) () ()) :
    ∃ proof T, Argued.directCloseFinalVerify (σ := fieldPermutation)
      (v1Reduced base circuits B lays words s bases) v1Sized commit₁ commit₂ argue key tag cod
      seed T.close.claim.statement proof = true ∧ Good T :=
  Argued.direct_close_final_complete (σ := fieldPermutation)
    (v1Reduced base circuits B lays words s bases) v1Sized commit₁ commit₂ argue key tag cod seed
    Good within ensure complete

end Bound

section Honest

variable (base : List ℕ) (circuits : Slots (LaneStepCircuit Q 64 6 20 21 4))
  (words : Slots (List ℕ)) (s : AccShape) {fbase tbase : ℕ}
  (bases : AlignedBases s.hosted fbase tbase)

local notation "S₀" =>
  v1AlignedSetup base circuits chainApp.block (rLays chainApp.block.fields) words s bases
local notation "D₀" =>
  v1AlignedSolved base circuits chainApp.block (rLays chainApp.block.fields) words s bases

/-- **A transcript of a valid run within the bounds of the final verifier**, for the setup on
an aligned map: its claim has a valid run of the application, and where it is the transcript
of two tables the first has a step count below `q` and the second has depths within
`v1Sized`. -/
def V1AlignedGood (seed : List UInt8)
    (T : (v1Scheme base circuits chainApp.block (rLays chainApp.block.fields) words
      seed).CoinTranscript (v1Deciders base seed) (Fq2 Q 2)) : Prop :=
  ¬ (v1Scheme base circuits chainApp.block (rLays chainApp.block.fields) words
      seed).NoValidRun T.close.claim.statement ∧
    ∀ f x point m batch, T = ⟨(S₀ seed).transcript f point m batch, x, (S₀ seed).word f⟩ →
      ((S₀ seed).opening f).seen.Sized ∧ v1Sized ((S₀ seed).shown f m)

/-- **The game of the register of degree 4 can be won with a transcript of a valid run within
the bounds**, at the reference block, at every seed, for every shape of the register that
hosts an accumulator, on every aligned map with room for the cubes of a block with 154 rows
whose seventh form is written. The run is one of 66 steps of the reference application, and
the acceptance is that of `rAlignedSolved` (`v1RAlignedSolvedNonVacuousAt`): the honest
prover's table, with no table among the hypotheses. -/
theorem v1_aligned_game_canEnsure (seed : List UInt8) (hosted : 1 ≤ s.hosted)
    (room : tbase + 2 ^ 19 + (103974891 + 69 * 154) ≤ 2 ^ 29) :
    CanEnsure (D₀ seed).game
      fun res => ∃ T, res = some T ∧ V1AlignedGood base circuits words s bases seed T := by
  obtain ⟨z0, ωs, length, run, accepts⟩ :=
    (v1RAlignedSolvedNonVacuousAt fbase tbase 154 (fun s' => s' = s) (fun _ same => same ▸ bases)
      le_rfl room (rWords base seed) seed (rCertTags (rWords base seed))).2.2 circuits words 66
      (by norm_num) (by decide)
  obtain ⟨-, p, proof, -, -, -, sure⟩ := accepts
    (fun kind => baseLayout _ (rDeployedLayout 9 nine_children (rWords base seed) seed circuits
      chainApp.block (rCertTags (rWords base seed)) (rLays chainApp.block.fields) words kind))
    s rfl hosted (fun _ => by norm_num)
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

/-- **The final verifier of the register of degree 4 accepts a proof string for a statement
with a valid run**, at the reference block, at every seed at which the opening argument is
complete, for every shape that hosts an accumulator and every aligned map with room. The
acceptance of the table game is `v1_aligned_game_canEnsure`. -/
theorem v1_aligned_final_accepts {Key Com₁ Com₂ : Type} [Nonempty Com₁] [Nonempty Com₂]
    (commit₁ : ∀ seed, Key → Option (S₀ seed).First → Com₁)
    (commit₂ : ∀ seed, Key → Option (S₀ seed).Main → Com₂)
    (argue : ∀ seed, Key → Com₁ → Com₂ →
      (v1Reduced base circuits chainApp.block (rLays chainApp.block.fields) words s bases
        seed).FineView → Game Bool)
    (key : List UInt8 → Key) (tag : List UInt8 → Fin 4 → ZMod Q)
    (cod : ∀ seed, Codec (ZMod Q)
      ((Argued.finalProtocol (σ := fieldPermutation)
        (v1Reduced base circuits chainApp.block (rLays chainApp.block.fields) words s bases)
        v1Sized commit₁ commit₂ argue seed).real (key seed)))
    (seed : List UInt8) (hosted : 1 ≤ s.hosted)
    (room : tbase + 2 ^ 19 + (103974891 + 69 * 154) ≤ 2 ^ 29)
    (complete : (Argued.finalProtocol (σ := fieldPermutation)
      (v1Reduced base circuits chainApp.block (rLays chainApp.block.fields) words s bases)
      v1Sized commit₁ commit₂ argue seed).protocol.ArgueComplete (key seed) () ()) :
    ∃ (proof : List (ZMod Q))
      (stmt : Claim (v1Scheme base circuits chainApp.block (rLays chainApp.block.fields) words
        seed).types Unit),
      Argued.directCloseFinalVerify (σ := fieldPermutation)
        (v1Reduced base circuits chainApp.block (rLays chainApp.block.fields) words s bases)
        v1Sized commit₁ commit₂ argue key tag cod seed stmt proof = true ∧
      ¬ (v1Scheme base circuits chainApp.block (rLays chainApp.block.fields) words
        seed).NoValidRun stmt := by
  obtain ⟨proof, T, verified, good⟩ := v1_aligned_final_complete base circuits chainApp.block
    (rLays chainApp.block.fields) words s bases commit₁ commit₂ argue key tag cod seed
    (V1AlignedGood base circuits words s bases seed)
    (fun f x point m batch good => good.2 f x point m batch rfl)
    (v1_aligned_game_canEnsure base circuits words s bases seed hosted room) complete
  exact ⟨proof, _, verified, good.1⟩

end Honest

/-- **The three maps of section 16 of DR-051 are instances**: on the map with one aligned
block of `2^26` cells and on the map with two aligned blocks of `2^25` cells, at every shape
that hosts an accumulator, and on the map with one aligned block of `2^25` cells at the shape
with one accumulator, the game of the register of degree 4 can be won with a transcript of a
valid run within the bounds of the final verifier, at the reference block, at every base list
and seed. -/
theorem v1_aligned_final_maps (base : List ℕ)
    (circuits : Slots (LaneStepCircuit Q 64 6 20 21 4)) (words : Slots (List ℕ)) (s : AccShape)
    (hosted : 1 ≤ s.hosted) (seed : List UInt8) :
    CanEnsure (v1AlignedSolved base circuits chainApp.block (rLays chainApp.block.fields) words
        s (bothBlockBases s) seed).game
        (fun res => ∃ T, res = some T ∧
          V1AlignedGood base circuits words s (bothBlockBases s) seed T) ∧
      CanEnsure (v1AlignedSolved base circuits chainApp.block (rLays chainApp.block.fields)
        words s (bothTablesBases s) seed).game
        (fun res => ∃ T, res = some T ∧
          V1AlignedGood base circuits words s (bothTablesBases s) seed T) ∧
      ∀ one : s.hosted ≤ 1,
        CanEnsure (v1AlignedSolved base circuits chainApp.block (rLays chainApp.block.fields)
          words s (oneBlockBases s one) seed).game
          (fun res => ∃ T, res = some T ∧
            V1AlignedGood base circuits words s (oneBlockBases s one) seed T) :=
  ⟨v1_aligned_game_canEnsure base circuits words s _ seed hosted (by norm_num),
    v1_aligned_game_canEnsure base circuits words s _ seed hosted (by norm_num),
    fun _ => v1_aligned_game_canEnsure base circuits words s _ seed hosted (by norm_num)⟩

end ProtogaLattice.Tests.TwoSlotRFinalAlignedSolved

#audit_axioms ProtogaLattice.Tests.TwoSlotRFinalAlignedSolved.v1AlignedSolved_blind
#audit_axioms ProtogaLattice.Tests.TwoSlotRFinalAlignedSolved.v1Reduced_game
#audit_axioms ProtogaLattice.Tests.TwoSlotRFinalAlignedSolved.v1_aligned_clear_blind
#audit_axioms ProtogaLattice.Tests.TwoSlotRFinalAlignedSolved.v1Reduced_fits
#audit_axioms ProtogaLattice.Tests.TwoSlotRFinalAlignedSolved.v1_aligned_final_composition
#audit_axioms ProtogaLattice.Tests.TwoSlotRFinalAlignedSolved.v1_aligned_final_composition_trivial
#audit_axioms ProtogaLattice.Tests.TwoSlotRFinalAlignedSolved.v1_aligned_final_complete
#audit_axioms ProtogaLattice.Tests.TwoSlotRFinalAlignedSolved.v1_aligned_game_canEnsure
#audit_axioms ProtogaLattice.Tests.TwoSlotRFinalAlignedSolved.v1_aligned_final_accepts
#audit_axioms ProtogaLattice.Tests.TwoSlotRFinalAlignedSolved.v1_aligned_final_maps
