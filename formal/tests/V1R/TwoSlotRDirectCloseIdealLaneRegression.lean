import ProtogaLattice.Proofs.IVC.Scheme.TwoSlotRDirectCloseCoinIdeal
import ProtogaLattice.Proofs.IVC.Scheme.TwoSlotRDirectCloseIdealLaneTransfer
import ProtogaLattice.Proofs.IVC.Scheme.TwoSlotRDirectClosePoseidonTermsSeeded
import tests.V1R.TwoSlotRDirectCloseAccOpen
import tests.Meta.AxiomAudit

/-!
# The ideal closing lane: regression tests from its review

Decision record: `paper/decisions/DR-048-ideal-closing-lane.md`.

Each theorem here is a finding of the review of the ideal closing lane, kept as a test.

* `collision_share_zero_of_free`: **the term that `ideal_prover_no_run` leaves is a collision of
  the instance's fixed sponges.** If no extraction is such a collision, the term is zero on
  every permutation, so no sampled permutation bounds it.
* `seeded_forces_extraction`: **what `two_slot_direct_close_poseidon_terms_seeded` forces on an
  accepted family**: a fixed extractor succeeds on its lift, however few queries it asks.
* `rAccSetup_no_wire`, `seededSetup_no_wire`: **no `Restorer.Wire` exists at the game of the
  constructed setup**, so the class of provers of the seeded proposition is empty at variant
  R's sizes, and `V1RDirectCloseAccSeededNonVacuous`, which is over every wire, is over none.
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

section Seeded

open Finset Equiv ProtogaLattice.Math ProtogaLattice.Protocols ProtogaLattice.Protocols.IVC
  ProtogaLattice.Protocols.TwoSlot ProtogaLattice.Protocols.HashAccumulation
  ProtogaLattice.Protocols.HashAccumulation.CompiledStep
  ProtogaLattice.RoK ProtogaLattice.RoK.Code ProtogaLattice.RoK.HashTree
  ProtogaLattice.Compression ProtogaLattice.Compression.Game
  ProtogaLattice.Compression.Game.Interaction ProtogaLattice.Exec ProtogaLattice.Exec.IVC
  ProtogaLattice.Exec.IVC.LaneTwoSlotIVC ProtogaLattice.Exec.IVC.LaneTwoSlotIVC.VariantR
open ProtogaLattice.RoK.PermQuery

variable {q r N M κ ℓ₀ ℓ₁ ℓz s ℓ₂ t : ℕ} [NeZero q] [Fact q.Prime] [Fact (NonSquare q r)]
  [NeZero N] {K : Type} [Field K] [DecidableEq K] [Algebra (ZMod q) K]
  {rt cp ν lam l₂ sp tq ρ : ℕ} {E Shown : Type} [Field E] [Fintype E] [DecidableEq E]
  [Algebra E K]
  {X : List UInt8 → LaneTwoSlotIVC q r N M κ ℓ₀ ℓ₁ ℓz s ℓ₂ t}
  {R : ∀ seed, (X seed).VariantR K cp ν lam l₂ sp tq ρ}
  {Ds : List UInt8 → CircuitKind → SpotDecider (ZMod q) cp}
  {σ : Perm (Block (ZMod q) rt cp)}
  {S : ∀ seed, (R seed).DirectCloseCoin (Ds seed) Shown σ E}
  {lay : ∀ seed kind, (R seed).Layout kind} {base : List ℕ}
  {certTags : List ℕ → CircuitKind → Fin 4 → Fin cp → ZMod q}
  {spotTag : List ℕ → CircuitKind → Fin cp → ZMod q}
  {C₀ : Code.LinearCode (ZMod q) (2 ^ ℓz) (2 ^ ν)}
  {ec : ((Fin ν → Bool) → Option K) → Option ((Fin ν → Bool) → K)} {bound : CircuitKind → ℕ}
  {α : Type}
  {wire : ∀ seed, Restorer.Wire (PermQuery (Block (ZMod q) rt cp)) (Block (ZMod q) rt cp)
    (S seed).game α}
  {claimOf : ∀ seed, α → (R seed).DirectCloseIdealClaim (Ds seed)}
  {attackCost : MachineProfile}

/-- **What the seeded proposition forces on accepted provers.** Under
`two_slot_direct_close_poseidon_terms_seeded` at `ε`, for every family in the class, the mean
probability that the game accepts it with valid certificates is at most `n ε₀ + ε n m` plus
the mean probability that the fixed extractor succeeds on the queries of the family's lift.
The event on the left has no `NoValidRun`, so it covers a prover of a valid run. So the
proposition at a small `ε` says that the fixed extractor succeeds on the lift of every
accepted family of the class, however few queries that family asks. -/
theorem seeded_forces_extraction {ε₀ : ℝ} {ε : ℕ → ℕ → ℝ}
    (fits : ∀ seed, (S seed).Fits ε₀)
    (hval : ∀ seed kind, Function.Injective ((R seed).steps kind).val)
    (hlt : ∀ seed kind x, ((R seed).steps kind).val x < Fintype.card (ZMod q))
    (har : ∀ seed kind, ((R seed).steps kind).acc.digest ≤ rt)
    (hary : ∀ seed kind, 0 < ((R seed).steps kind).acc.arity)
    (params : ∀ seed, (X seed).params = base ++ seed.map UInt8.toNat)
    (tags : ∀ seed kind,
      ((R seed).steps kind).fresh.leafRoot = certTags (X seed).params kind 0 ∧
      ((R seed).steps kind).fresh.nodeRoot = certTags (X seed).params kind 1 ∧
      ((R seed).steps kind).acc.leafRoot = certTags (X seed).params kind 2 ∧
      ((R seed).steps kind).acc.nodeRoot = certTags (X seed).params kind 3)
    (spot : ∀ seed kind, (Ds seed kind).tag = spotTag (X seed).params kind)
    (terms : two_slot_direct_close_poseidon_terms_seeded X R Ds S lay base certTags spotTag C₀
      ec bound wire claimOf attackCost ε)
    {tape : ℕ}
    {prover : ∀ seed, (Fin tape → Bool) →
      Restorer (PermQuery (Block (ZMod q) rt cp)) (Block (ZMod q) rt cp) (S seed).game α}
    {m n : ℕ} (computes : Restorer.Computes attackCost tape wire prover)
    (asks : ∀ (z : Fin 32 → UInt8) (r : Fin tape → Bool), (prover (List.ofFn z) r).Asks m)
    (atMost : ∀ (z : Fin 32 → UInt8) (r : Fin tape → Bool),
      (prover (List.ofFn z) r).AtMost n) :
    seedMean tape (fun z r =>
        prob (answer σ) ((prover (List.ofFn z) r).erase [])
          (fun _ y => (R (List.ofFn z)).CoinCertified (Ds (List.ofFn z)) bound Prod.snd
              (claimOf (List.ofFn z) ∘ Prod.fst) σ y)) ≤
      n * ε₀ + ε n m +
        seedMean tape (fun z r =>
          prob (answer σ) (((S (List.ofFn z)).lift ((prover (List.ofFn z) r).padTo n)).erase [])
            ((R (List.ofFn z)).CoinExtracted (Ds (List.ofFn z)) (lay (List.ofFn z)) C₀ ec bound
              Prod.snd (claimOf (List.ofFn z) ∘ Prod.fst) σ)) := by
  have named := terms params tags spot tape prover m n computes asks atMost
  have each : ∀ (z : Fin 32 → UInt8) (r : Fin tape → Bool),
      prob (answer σ) ((prover (List.ofFn z) r).erase [])
          (fun _ y => (R (List.ofFn z)).CoinCertified (Ds (List.ofFn z)) bound Prod.snd
              (claimOf (List.ofFn z) ∘ Prod.fst) σ y) ≤
        (n * ε₀ + seededTerms S lay C₀ ec bound claimOf n (List.ofFn z)
          (prover (List.ofFn z) r)) +
        prob (answer σ) (((S (List.ofFn z)).lift ((prover (List.ofFn z) r).padTo n)).erase [])
            ((R (List.ofFn z)).CoinExtracted (Ds (List.ofFn z)) (lay (List.ofFn z)) C₀ ec bound
              Prod.snd (claimOf (List.ofFn z) ∘ Prod.fst) σ) := fun z r => by
    have bounded := DirectCloseCoin.every_prover_atMost (lay := lay (List.ofFn z)) (C₀ := C₀) (ec := ec)
      bound (S (List.ofFn z)) (fits _) (hval _) (hlt _) (har _) (hary _)
      (claimOf (List.ofFn z)) (atMost z r)
    have nonneg := Interaction.prob_nonneg (answer σ)
      (((S (List.ofFn z)).lift ((prover (List.ofFn z) r).padTo n)).erase [])
      ((R (List.ofFn z)).CoinCollisionExtracted (Ds (List.ofFn z)) (lay (List.ofFn z)) C₀ ec
        bound Prod.snd (claimOf (List.ofFn z) ∘ Prod.fst) σ)
    unfold seededTerms
    linarith
  refine (seedMean_mono each).trans ?_
  rw [seedMean_add, seedMean_add, seedMean_const]
  linarith

end Seeded

section Wire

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

/-- **No `Restorer.Wire` exists at the game of the constructed setup `rAccSetup`**, at any
number of children, parameter words, circuits, block, tags, side gadgets and shape. The main
message of the game holds a table, a function on `ℕ`, and a position holds that message, so
the game's moves have no injective code. -/
theorem rAccSetup_no_wire (children : ℕ) (hK : children + 1 < 2 ^ 32) (params : List ℕ)
    (seed : List UInt8) (circuits : Slots (LaneStepCircuit Q 64 6 20 21 4)) (B : Block Q 4)
    (T : V1Tags) (Ms : CircuitKind → SideGadget) (lays : Slots (LaneLayoutC 21 (2 ^ 20) 64))
    (words : Slots (List ℕ)) (tags : List ℕ) (s : AccShape) (α : Type) :
    IsEmpty (Restorer.Wire (PermQuery (RoK.Block (ZMod Q) 12 4)) (RoK.Block (ZMod Q) 12 4)
      (rAccSetup children hK params seed circuits B T Ms lays words tags s).game α) := by
  refine ⟨fun wire => ?_⟩
  let S := rAccSetup children hK params seed circuits B T Ms lays words tags s
  have f : S.First := (0, fun _ => 0, fun _ => 0, fun _ => none, fun _ _ => 0)
  have x : VariantR.SpotCoins (rSpot tags) := Classical.arbitrary _
  refine Restorer.not_injective_of_tables (A := ZMod Q) (fun W => wire.move.encode
    (.restore (some ⟨some f, some ⟨x, some ⟨fun _ => 0, some ⟨some (⟨0, 0⟩, W), none⟩⟩⟩⟩)))
    fun W W' same => ?_
  have positions := Restorer.Move.restore.inj (wire.move.encode_injective same)
  cases positions
  rfl

/-- **The class of provers of `V1RDirectCloseAccSeeded` is over no wire.** At the family of
`V1RDirectCloseAccSeededNonVacuous`, no `Restorer.Wire` exists at any seed's game, so that
target, which is stated for every wire, is over none, and the seeded proposition says nothing
at variant R's sizes. -/
theorem seededSetup_no_wire (base : List ℕ) (circuits : Slots (LaneStepCircuit Q 64 6 20 21 4))
    (words : Slots (List ℕ)) (seed : List UInt8) (α : Type) :
    IsEmpty (Restorer.Wire (PermQuery (RoK.Block (ZMod Q) 12 4)) (RoK.Block (ZMod Q) 12 4)
      (seededSetup 9 nine_children base circuits chainApp.block
        (idealSidesOf 9 base circuits chainApp.block) (rIdealLays chainApp.block.fields) words
        oneAccumulatorShape seed).game α) :=
  rAccSetup_no_wire 9 nine_children (rWords base seed) seed circuits chainApp.block
    (rCertTags (rWords base seed)) (idealSidesOf 9 base circuits chainApp.block seed)
    (rIdealLays chainApp.block.fields) words (rWords base seed) oneAccumulatorShape α

end Wire

end ProtogaLattice.Tests.TwoSlotRDirectCloseIdealLaneRegression

#audit_axioms ProtogaLattice.Tests.TwoSlotRDirectCloseIdealLaneRegression.collision_share_zero_of_free
#audit_axioms ProtogaLattice.Tests.TwoSlotRDirectCloseIdealLaneRegression.seeded_forces_extraction
#audit_axioms ProtogaLattice.Tests.TwoSlotRDirectCloseIdealLaneRegression.rAccSetup_no_wire
#audit_axioms ProtogaLattice.Tests.TwoSlotRDirectCloseIdealLaneRegression.seededSetup_no_wire
