import ProtogaLattice.Proofs.IVC.Scheme.DirectCloseRegister.AccSetupTable
import ProtogaLattice.Proofs.IVC.Scheme.TwoSlotRDirectCloseCompressedRelabel
import tests.V1R.TwoSlotRDirectCloseCompressedTransfer
import tests.Meta.AxiomAudit

/-!
# Variant R at its sizes: no prover of the table game escapes by a table past `2^29` cells

Decision record: `paper/decisions/DR-049-canonical-codes-and-machine-composition.md`, section 1.

The main message of the deployed table game holds a table on `ℕ`, and the canonical codes
`v1Codes` read its first `2^29` cells. A family of provers with a table that is not zero from
cell `2^29` on is printed within no profile (`v1Setup_unread`), so the class of the open
proposition leaves it out. This file shows that the open proposition bounds it all the same:
the game reads no cell from `2^29` on, so the family has, at every seed and tape, the
experiment of the family with its tables cut at `2^29`, and that family is in the class.

* `v1Setup_reads`: **the deployed game does not read a main table from cell `2^29` on**: the
  body, the depths and the first `2^29` cells of the opened table are those of the cut table.
* `v1Cut`: the relabelling of the deployed game that cuts each main table at `2^29`.
* `v1MessageCodes_total`: every coin, round message and named message is sized.
* `mainCode_sized_cut`: a main message with its table cut is sized when its depths are below
  `2^64`.
* `V1RDirectCloseTableCut`, `v1RDirectCloseTableCut`: **the statement**, with the corollary on
  `DirectCloseCompressedSound`.
-/

namespace ProtogaLattice.Tests.TwoSlotRDirectCloseTableCut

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

attribute [local instance] fact_nonSquare_v1 fact_towerNonSquare_v1 fact_five_lt_v1
attribute [local instance high] neZero_64
local notation "Q" => Params.v1Modulus

variable (base : List ℕ) (circuits : Slots (LaneStepCircuit Q 64 6 20 21 4)) (B : Block Q 4)
  (lays : Slots (LaneLayoutC 21 (2 ^ 20) 64)) (words : Slots (List ℕ)) (s : AccShape)
  (seed : List UInt8)

/-- **The deployed game does not read a main table from cell `2^29` on.** -/
theorem v1Setup_reads :
    (v1Setup base circuits B lays words s seed).Reads fun _ m => (m.1, cutTable 29 m.2) :=
  accSetup_reads _ _ _ _ _ _ _ _ _ _ _ _ _ _ _ _ _ _

/-- **The relabelling of the deployed game that cuts each main table at `2^29`.** -/
noncomputable def v1Cut : Relabel (v1Setup base circuits B lays words s seed).game :=
  (v1Setup base circuits B lays words s seed).relabel _
    (v1Setup_reads base circuits B lays words s seed)

/-- **Every coin, round message and named message of the deployed game is sized.** -/
theorem v1MessageCodes_total : (v1MessageCodes base circuits B lays words s seed).Total where
  spot _ := ⟨fun _ => trivial, fun _ => trivial⟩
  field _ := ⟨trivial, trivial, trivial⟩
  round _ _ _ _ := ⟨trivial, trivial, trivial⟩
  named _ := ⟨fun _ _ => ⟨trivial, trivial, trivial⟩, fun _ => ⟨trivial, trivial, trivial⟩,
    fun _ _ _ => ⟨trivial, trivial, trivial⟩⟩

/-- **A main message with its table cut at `2^29` is sized when its depths are below
`2^64`**, whatever the table holds. -/
theorem mainCode_sized_cut (m : Slots ℕ × (ℕ → ZMod Q)) :
    mainCode.Sized (m.1, cutTable 29 m.2) ↔ m.1.light < 2 ^ 64 ∧ m.1.refresh < 2 ^ 64 :=
  (mainCode_sized _).trans
    ⟨fun sized => sized.1, fun depths => ⟨depths, fun _ past => cutTable_past m.2 past⟩⟩

theorem queryCode_total (t : PermQuery (RoK.Block (ZMod Q) 12 4)) : queryCode.Sized t :=
  ⟨trivial, trivial, fun _ => trivial, fun _ => trivial⟩

theorem blockCode_total (u : RoK.Block (ZMod Q) 12 4) : blockCode.Sized u :=
  ⟨fun _ => trivial, fun _ => trivial⟩

/-- **No prover of the deployed table game escapes the open proposition by a table past
`2^29` cells.** For every base list, circuits, block, layouts, lane words and shape:

* at every seed the game after a main message is the game after the message with its table
  cut at `2^29` (`DirectCloseCoin.Reads`);
* a main message with its table cut is sized exactly when its depths are below `2^64`;
* under `DirectCloseCompressedSound` at a profile and an `ε`, at the canonical codes, every
  family of provers with at most `n` restorations whose family with cut tables is printed
  within the profile has mean probability at most `ε n` of being accepted on a claim with no
  valid run, with its own tables;
* for every family of provers with at most `n` restorations whose step counts and depths are
  below `2^64`, whatever its tables hold, some profile prints the family with cut tables, and
  `DirectCloseCompressedSound` at that profile and any `ε` bounds the family's own mean
  probability by `ε n`.

The profile of the fourth is the one of `v1Codes_prints_of_sized`: its machine is a table of
the family's moves. A step count or a depth of `2^64` or more is still past the declared size,
and no map brings it back: the game reads the step count and the depths. -/
def V1RDirectCloseTableCut : Prop :=
  ∀ (base : List ℕ) (circuits : Slots (LaneStepCircuit Q 64 6 20 21 4)) (B : Block Q 4)
    (lays : Slots (LaneLayoutC 21 (2 ^ 20) 64)) (words : Slots (List ℕ)) (s : AccShape),
    (∀ seed, (v1Setup base circuits B lays words s seed).Reads
      fun _ m => (m.1, cutTable 29 m.2)) ∧
    (∀ m : Slots ℕ × (ℕ → ZMod Q),
      mainCode.Sized (m.1, cutTable 29 m.2) ↔ m.1.light < 2 ^ 64 ∧ m.1.refresh < 2 ^ 64) ∧
    (∀ (attackCost : MachineProfile) (ε : ℕ → ℝ),
      DirectCloseCompressedSound (σ := fieldPermutation) (v1Setup base circuits B lays words s)
        (v1Codes base circuits B lays words s) attackCost ε →
      ∀ (tape : ℕ)
        (prover : ∀ seed, (Fin tape → Bool) →
          Restorer (PermQuery (RoK.Block (ZMod Q) 12 4)) (RoK.Block (ZMod Q) 12 4)
            (v1Setup base circuits B lays words s seed).game Unit) (n : ℕ),
        Restorer.Prints attackCost tape (v1Codes base circuits B lays words s)
          (fun seed r => (prover seed r).relabel (v1Cut base circuits B lays words s seed)) →
        (∀ (z : Fin 32 → UInt8) (r : Fin tape → Bool), (prover (List.ofFn z) r).AtMost n) →
        seedMean tape (fun z r =>
          prob (PermQuery.answer fieldPermutation) ((prover (List.ofFn z) r).erase [])
            (fun _ y => ∃ T, y.2 = some (some T) ∧
              (v1Scheme base circuits B lays words (List.ofFn z)).NoValidRun
                T.close.claim.statement)) ≤ ε n) ∧
    ∀ (tape : ℕ)
      (prover : ∀ seed, (Fin tape → Bool) →
        Restorer (PermQuery (RoK.Block (ZMod Q) 12 4)) (RoK.Block (ZMod Q) 12 4)
          (v1Setup base circuits B lays words s seed).game Unit) (n : ℕ),
      (∀ (z : Fin 32 → UInt8) (r : Fin tape → Bool), (prover (List.ofFn z) r).AtMost n) →
      (∀ (z : Fin 32 → UInt8) (r : Fin tape → Bool),
        (prover (List.ofFn z) r).Names
          ((v1Setup base circuits B lays words s (List.ofFn z)).PosOn (fun f => f.1 < 2 ^ 64)
            fun _ m => m.1.light < 2 ^ 64 ∧ m.1.refresh < 2 ^ 64)) →
      ∃ profile : MachineProfile,
        Restorer.Prints profile tape (v1Codes base circuits B lays words s)
          (fun seed r => (prover seed r).relabel (v1Cut base circuits B lays words s seed)) ∧
        ∀ ε : ℕ → ℝ,
          DirectCloseCompressedSound (σ := fieldPermutation)
            (v1Setup base circuits B lays words s) (v1Codes base circuits B lays words s)
            profile ε →
          seedMean tape (fun z r =>
            prob (PermQuery.answer fieldPermutation) ((prover (List.ofFn z) r).erase [])
              (fun _ y => ∃ T, y.2 = some (some T) ∧
                (v1Scheme base circuits B lays words (List.ofFn z)).NoValidRun
                  T.close.claim.statement)) ≤ ε n

theorem v1RDirectCloseTableCut : V1RDirectCloseTableCut := by
  intro base circuits B lays words s
  refine ⟨v1Setup_reads base circuits B lays words s, mainCode_sized_cut,
    fun attackCost ε sound tape prover n prints atMost =>
      sound.relabel (v1Cut base circuits B lays words s) prints atMost,
    fun tape prover n atMost names => ?_⟩
  exact DirectCloseCompressedSound.reaches (σ := fieldPermutation)
    (S := v1Setup base circuits B lays words s)
    (v1MessageCodes base circuits B lays words s)
    (v1MessageCodes_total base circuits B lays words s) _
    (v1Setup_reads base circuits B lays words s) queryCode blockCode queryCode_total
    blockCode_total prover atMost fun z r =>
      Restorer.Names.mono (DirectCloseCoin.PosOn.mono
        (fun f small => (firstCode_sized f).mpr small)
        (fun _ m _ small => (mainCode_sized_cut m).mpr small)) (names z r)

end ProtogaLattice.Tests.TwoSlotRDirectCloseTableCut

#audit_axioms ProtogaLattice.Tests.TwoSlotRDirectCloseTableCut.v1Setup_reads
#audit_axioms ProtogaLattice.Tests.TwoSlotRDirectCloseTableCut.v1MessageCodes_total
#audit_axioms ProtogaLattice.Tests.TwoSlotRDirectCloseTableCut.mainCode_sized_cut
#audit_axioms ProtogaLattice.Tests.TwoSlotRDirectCloseTableCut.queryCode_total
#audit_axioms ProtogaLattice.Tests.TwoSlotRDirectCloseTableCut.blockCode_total
#audit_axioms ProtogaLattice.Tests.TwoSlotRDirectCloseTableCut.v1RDirectCloseTableCut
