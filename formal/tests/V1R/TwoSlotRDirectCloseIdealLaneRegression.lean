import ProtogaLattice.Proofs.IVC.Scheme.TwoSlotRDirectCloseCoinIdeal
import ProtogaLattice.Proofs.IVC.Scheme.TwoSlotRDirectCloseIdealLaneTransfer
import tests.V1R.TwoSlotRDirectCloseAccOpen
import tests.Meta.AxiomAudit

/-!
# The ideal closing lane: regression tests from its review

Decision record: `paper/decisions/DR-048-ideal-closing-lane.md`.

Each theorem here is a finding of the review of the ideal closing lane, kept as a test.

* `collision_share_zero_of_free`: **the term that `ideal_prover_no_run` leaves is a collision of
  the instance's fixed sponges.** If no extraction is such a collision, the term is zero on
  every permutation, so no sampled permutation bounds it.
* `rAccSetup_no_move_code`: **the moves of the game of the constructed setup have no injective
  code**, at any number of children. A class of provers over injective codes of the moves is
  empty there: the seeded proposition on the two Poseidon2 terms was over such a class and is
  deleted.
* `rAccSetup_unread`: **at every codes of that game, some family is printed within no
  profile.** A statement over `Restorer.Prints` bounds the families whose moves the named
  decoder reads, and no decoder reads every move.
-/

namespace ProtogaLattice.Tests.TwoSlotRDirectCloseIdealLaneRegression

section Collision

open Finset Equiv ProtogaLattice.Math ProtogaLattice.Protocols ProtogaLattice.Protocols.IVC
  ProtogaLattice.Protocols.TwoSlot ProtogaLattice.Protocols.HashAccumulation
  ProtogaLattice.Protocols.HashAccumulation.CompiledStep
  ProtogaLattice.RoK ProtogaLattice.RoK.Code ProtogaLattice.RoK.HashTree
  ProtogaLattice.Compression ProtogaLattice.Compression.Lib ProtogaLattice.Compression.Game
  ProtogaLattice.Compression.Game.Interaction ProtogaLattice.Exec ProtogaLattice.Exec.IVC
  ProtogaLattice.Exec.IVC.LaneTwoSlotIVC ProtogaLattice.Exec.IVC.LaneTwoSlotIVC.VariantR
  ProtogaLattice.Exec.IVC.DirectFresh
open ProtogaLattice.RoK.PermQuery

variable {q r N M κ ℓ₀ ℓ₁ ℓz s ℓ₂ t : ℕ} [NeZero q] [Fact q.Prime]
  {X : LaneTwoSlotIVC q r N M κ ℓ₀ ℓ₁ ℓz s ℓ₂ t} {K : Type} [Field K] [Algebra (ZMod q) K]
  {rt cp ν lam l₂ sp tq ρ : ℕ} {R : X.VariantR K cp ν lam l₂ sp tq ρ}
  {Ds : CircuitKind → SpotDecider (ZMod q) cp} {E Y : Type}
  [Fact (NonSquare q r)] [NeZero N] [DecidableEq K]

/-- **The term that `ideal_prover_no_run` leaves is zero exactly under collision-freeness of
the instance's fixed sponges, which no sampled permutation supplies.** If no extraction is a
collision of the fixed sponges, then on every permutation and for every interaction the event
`CoinCollisionExtracted` has probability zero, so its share over the permutations is zero. The
collision predicate `IsCollision` names no permutation. -/
theorem collision_share_zero_of_free (free : ∀ e, ¬ R.IsCollision e)
    (lay : ∀ kind, R.Layout kind) (C₀ : Code.LinearCode (ZMod q) (2 ^ ℓz) (2 ^ ν))
    (ec : ((Fin ν → Bool) → Option K) → Option ((Fin ν → Bool) → K))
    (bound : CircuitKind → ℕ) (res : Y → Option (Option (R.CoinTranscript Ds E)))
    (claimOf : Y → R.DirectCloseIdealClaim Ds)
    (I : Interaction (PermQuery (Block (ZMod q) rt cp)) (Block (ZMod q) rt cp) Y) :
    share (fun σ : Perm (Block (ZMod q) rt cp) => answer σ) I
      (R.CoinCollisionExtracted Ds lay C₀ ec bound res claimOf) = 0 := by
  unfold share
  rw [Finset.sum_eq_zero fun σ _ => Interaction.prob_eq_zero _ _ fun tr y => ?_, zero_div]
  rintro ⟨T, -, collision⟩
  exact free _ collision

end Collision

section Codes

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
  ProtogaLattice.Tests.TwoSlotRTen ProtogaLattice.Tests.TwoSlotRIdealRun
  ProtogaLattice.Tests.TwoSlotRDirectClose
  ProtogaLattice.Tests.TwoSlotRDirectCloseCoin
  ProtogaLattice.Tests.TwoSlotRDirectCloseSetup
  ProtogaLattice.Tests.TwoSlotRDirectCloseAccSetup
  ProtogaLattice.Tests.TwoSlotRDirectCloseAccHonest
  ProtogaLattice.Tests.TwoSlotRDirectCloseAccEvery
  ProtogaLattice.Tests.TwoSlotRDirectCloseRun ProtogaLattice.Tests.TwoSlotRProverExplicit
  ProtogaLattice.Tests.TwoSlotRIdealTen
  ProtogaLattice.Compression.Game.Interaction ProtogaLattice.Exec.Poseidon2.Pinned
open ProtogaLattice.Claims

open ProtogaLattice.Tests.TwoSlotRDirectCloseAccOpen

attribute [local instance] fact_nonSquare_v1 fact_towerNonSquare_v1 fact_five_lt_v1
attribute [local instance high] neZero_64
local notation "Q" => Params.v1Modulus

/-- **The moves of the game of the constructed setup `rAccSetup` have no injective code**, at
any number of children, parameter words, circuits, block, tags, side gadgets and shape. The
main message of the game holds a table, a function on `ℕ`, and a position holds that message.
So a class of provers over injective codes of the moves is empty at this game. -/
theorem rAccSetup_no_move_code (children : ℕ) (hK : children + 1 < 2 ^ 32) (params : List ℕ)
    (seed : List UInt8) (circuits : Slots (LaneStepCircuit Q 64 6 20 21 4)) (B : Block Q 4)
    (T : V1Tags) (Ms : CircuitKind → SideGadget) (lays : Slots (LaneLayoutC 21 (2 ^ 20) 64))
    (words : Slots (List ℕ)) (tags : List ℕ) (s : AccShape) (α : Type)
    (code : Restorer.Move (PermQuery (RoK.Block (ZMod Q) 12 4))
      (rAccSetup children hK params seed circuits B T Ms lays words tags s).game α →
        List Bool) :
    ¬ Function.Injective code := by
  intro injective
  let S := rAccSetup children hK params seed circuits B T Ms lays words tags s
  have f : S.First := (0, fun _ => 0, fun _ => 0, fun _ => none, fun _ _ => 0)
  have x : VariantR.SpotCoins (rSpot tags) := Classical.arbitrary _
  refine Restorer.not_injective_of_tables (A := ZMod Q) (fun W => code
    (.restore (some ⟨some f, some ⟨x, some ⟨fun _ => 0, some ⟨some (⟨0, 0⟩, W), none⟩⟩⟩⟩)))
    fun W W' same => ?_
  have positions := Restorer.Move.restore.inj (injective same)
  cases positions
  rfl

/-- **At every codes of the game of the constructed setup, some family of provers is printed
within no profile.** The family is keyed by the seed, has no tape and at most one restoration,
and at each seed plays a move that the seed's decoder leaves unread. So no codes make
`Restorer.Prints` hold every family at some profile, at any number of children. -/
theorem rAccSetup_unread (children : ℕ) (hK : children + 1 < 2 ^ 32) (params : List UInt8 → List ℕ)
    (circuits : Slots (LaneStepCircuit Q 64 6 20 21 4)) (B : Block Q 4)
    (T : List UInt8 → V1Tags) (Ms : List UInt8 → CircuitKind → SideGadget)
    (lays : Slots (LaneLayoutC 21 (2 ^ 20) 64)) (words : Slots (List ℕ))
    (tags : List UInt8 → List ℕ) (s : AccShape) {α : Type}
    (codes : ∀ seed, Restorer.Codes (PermQuery (RoK.Block (ZMod Q) 12 4))
      (RoK.Block (ZMod Q) 12 4)
      (rAccSetup children hK (params seed) seed circuits B (T seed) (Ms seed) lays words
        (tags seed) s).game α) (a : α) :
    ∃ prover : ∀ seed, (Fin 0 → Bool) →
        Restorer (PermQuery (RoK.Block (ZMod Q) 12 4)) (RoK.Block (ZMod Q) 12 4)
          (rAccSetup children hK (params seed) seed circuits B (T seed) (Ms seed) lays words
            (tags seed) s).game α,
      (∀ seed r, (prover seed r).AtMost 1) ∧
        ∀ profile : MachineProfile, ¬ Restorer.Prints profile 0 codes prover :=
  Restorer.exists_not_prints
    (fun seed => rAccSetup_no_move_code children hK (params seed) seed circuits B (T seed)
      (Ms seed) lays words (tags seed) s α) codes a

end Codes

end ProtogaLattice.Tests.TwoSlotRDirectCloseIdealLaneRegression

#audit_axioms ProtogaLattice.Tests.TwoSlotRDirectCloseIdealLaneRegression.collision_share_zero_of_free
#audit_axioms ProtogaLattice.Tests.TwoSlotRDirectCloseIdealLaneRegression.rAccSetup_no_move_code
#audit_axioms ProtogaLattice.Tests.TwoSlotRDirectCloseIdealLaneRegression.rAccSetup_unread
