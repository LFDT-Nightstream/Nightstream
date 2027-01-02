import tests.V1R.TwoSlotRDirectCloseNonInteractive
import ProtogaLattice.Proofs.IVC.Scheme.TwoSlotRDirectCloseSimulator

/-!
# Variant R at its sizes: the compiled direct close against the simulator of its adversary

Decision records: `paper/decisions/DR-013-fiat-shamir-assumption.md`, Next item 1, and
`paper/decisions/DR-045-direct-close-compression.md`, section 10.

`DirectCloseCoin.compiled_no_run_le_sim` (`Proofs.IVC.Scheme.TwoSlotRDirectCloseSimulator`) at
the setup `rRegisterSetup` of variant R with handles of field elements: rate 12 and capacity 4
over `q = 2^64 − 59`, runs of at most six draws.

* `RDirectCloseSimulatorFor`, `rDirectCloseSimulator_of`: the statement for a scheme whose
  tags are off the roots, and its proof.
* `V1RDirectCloseSimulator`, `V1RDirectCloseSimulatorTen`: at the deployed words and tags, with
  the separation of the tags from `v1RTagSeparation`.

Not proved. A number for the simulator's probability: it is at most `noRunValue`
(`DirectCloseCoin.sim_share_le_noRunValue`), which `V1RDirectCloseNonInteractive` bounds by a
term with `collisionValue`.
-/

namespace ProtogaLattice.Tests.TwoSlotRDirectCloseSimulator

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
  ProtogaLattice.Tests.TwoSlotRTen ProtogaLattice.Tests.TwoSlotRIdealRun
  ProtogaLattice.Tests.TwoSlotRTransferPremises
  ProtogaLattice.Tests.TwoSlotRDirectClose ProtogaLattice.Tests.TwoSlotRDirectCloseTransfer
  ProtogaLattice.Tests.TwoSlotRDirectCloseCompression
  ProtogaLattice.Tests.TwoSlotRDirectCloseCompact
  ProtogaLattice.Tests.TwoSlotRDirectCloseCoin
  ProtogaLattice.Tests.TwoSlotRSharedLane ProtogaLattice.Tests.AccVerifierR
  ProtogaLattice.Tests.TwoSlotRDirectCloseSetup
  ProtogaLattice.Tests.TwoSlotRDirectCloseAccSetup
  ProtogaLattice.Tests.TwoSlotRDirectCloseAccEvery
  ProtogaLattice.Tests.TwoSlotRDirectCloseHonest
  ProtogaLattice.Tests.TwoSlotRDirectCloseAccHonest
  ProtogaLattice.Tests.TwoSlotRDirectCloseRun ProtogaLattice.Tests.TwoSlotRProverExplicit
  ProtogaLattice.Tests.GameCompileNumbers
  ProtogaLattice.Tests.TwoSlotRDirectCloseNonInteractive
  ProtogaLattice.Tests.TwoSlotRTagSeparation
  ProtogaLattice.Tests.TwoSlotRIdealTen
  ProtogaLattice.Compression.Game.Interaction ProtogaLattice.Exec.Poseidon2.Pinned
open ProtogaLattice.RoK.PermQuery
open ProtogaLattice.Params.TwoSlot (limit digitRange)

attribute [local instance] fact_nonSquare_v1 fact_towerNonSquare_v1 fact_five_lt_v1
attribute [local instance high] neZero_64
local notation "Q" => Params.v1Modulus

section Scheme

variable (children : ℕ) (hK : children + 1 < 2 ^ 32) (params : List ℕ) (seed : List UInt8)
  (circuits : Slots (LaneStepCircuit Q 64 6 20 21 4)) (B : Block Q 4) (T : V1Tags)
  (Ms : CircuitKind → SideGadget) (lays : Slots (LaneLayoutC 21 (2 ^ 20) 64))
  (words : Slots (List ℕ)) (tags : List ℕ)

local notation "𝐑" => rScheme children hK params seed circuits B T Ms lays words

open Classical in
/-- **The compiled direct close before the first refresh against the simulator of its
adversary, at variant R's sizes.** For a shape `s`, take the setup `rRegisterSetup` on any
function `O` and any maps from first handles of `first` elements and main handles of `main`
elements to its statements and its main messages. The game with handles has a codec over
`ZMod q` whose draws each read an element, under which the compiled verifier at rate 12 calls
the permutation at most `first + main + 794 + 18 index + 8 k + 6 wVars` times, such that the
following holds for the sponge from the capacity of any tag `tg` of two elements.

Take any computation of at most `Qn` forward and inverse queries of one permutation of the
`q^16` blocks that returns a proof string and an ideal claim, and let
`N = Qn + calls + rCoinCalls 134 (bound .light) (bound .refresh)` with `N ≤ 2^64`. The
simulator of the computation, the compiled verifier and the check asks at most `N` queries and
restores at most `6 · N` times. Over a uniform permutation, the probability that the compiled
verifier accepts the proof string with `AcceptedNoRun` is at most `permSlack` times the
probability, over the permutation and the simulator's coins, that the simulator is accepted
with valid certificates at a claim with no valid run, plus the capacity collisions of `N`
queries among at most eleven roots; and that is at most `1/2^119` plus `16/15` times the
simulator's probability.

The simulator's probability is not bounded here. -/
def RDirectCloseSimulatorFor (children : ℕ) (hK : children + 1 < 2 ^ 32) (params : List ℕ)
    (seed : List UInt8) (circuits : Slots (LaneStepCircuit Q 64 6 20 21 4)) (B : Block Q 4)
    (T : V1Tags) (Ms : CircuitKind → SideGadget) (lays : Slots (LaneLayoutC 21 (2 ^ 20) 64))
    (words : Slots (List ℕ)) (s : RegisterShape) : Prop :=
  let R := rScheme children hK params seed circuits B T Ms lays words
  ∀ (O : RoK.Block (ZMod Q) 12 4 → RoK.Block (ZMod Q) 12 4) (first main : ℕ)
    (toFirst : (Fin first → ZMod Q) →
      (rRegisterSetup children hK params seed circuits B T Ms lays words params s O).First)
    (toMain : (Fin first → ZMod Q) → (Fin main → ZMod Q) →
      (rRegisterSetup children hK params seed circuits B T Ms lays words params s O).Main),
    let S := (rRegisterSetup children hK params seed circuits B T Ms lays words params s
      O).restrict toFirst toMain
    ∃ cod : Codec (ZMod Q) S.game, Codec.Positive S.game cod ∧
      calls S.game cod 12 ≤
        first + main + 794 + 18 * s.index + 8 * cond s.both 3 2 + 6 * s.wVars ∧
      ∀ (tg : Fin Q × Fin Q) (bound : CircuitKind → ℕ)
        (A : OracleComp (PermQuery (RoK.Block (ZMod Q) 12 4)) (RoK.Block (ZMod Q) 12 4)
          (List (ZMod Q) × R.DirectCloseIdealClaim (rSpot params))) (Qn : ℕ), A.QueryBound Qn →
      Qn + calls S.game cod 12 + rCoinCalls 134 (bound .light) (bound .refresh) ≤ 2 ^ 64 →
      let simulator := sim S.game cod (taggedRoot tg) 6
        (fun b : R.CheckedOutput (rSpot params) (Fq2 Q 2) => b.1.2)
        (compiledAux S.game (taggedRoot tg) cod A (R.closeCheck (rSpot params) bound))
      let simulated := share (fun σ : Perm (RoK.Block (ZMod Q) 12 4) => answer σ)
        (simulator.erase [])
        (fun σ _ y => R.CoinCertified (rSpot params) bound Prod.snd (auxOf ∘ Prod.fst) σ y ∧
          R.NoValidRun (auxOf y.1).1.statement)
      let accepted := (#{σ : Perm (RoK.Block (ZMod Q) 12 4) |
            ((compiledAux S.game (taggedRoot tg) cod A
              (R.closeCheck (rSpot params) bound)).run (answer σ)).1.2.isSome ∧
            R.AcceptedNoRun (rSpot params) ((compiledAux S.game (taggedRoot tg) cod A
              (R.closeCheck (rSpot params) bound)).run (answer σ))} : ℝ) /
          (Fintype.card (RoK.Block (ZMod Q) 12 4)).factorial
      simulator.Asks
          (Qn + calls S.game cod 12 + rCoinCalls 134 (bound .light) (bound .refresh)) ∧
        simulator.AtMost
          (6 * (Qn + calls S.game cod 12 + rCoinCalls 134 (bound .light) (bound .refresh))) ∧
        accepted ≤
          permSlack (Fintype.card (RoK.Block (ZMod Q) 12 4))
              (Qn + calls S.game cod 12 + rCoinCalls 134 (bound .light) (bound .refresh)) *
              simulated +
            ((Duplex.spongeError #(R.closeRoots (taggedRoot tg)) 0 (Fintype.card (ZMod Q) ^ 12)
              (Fintype.card (ZMod Q) ^ 4)
              (Qn + calls S.game cod 12 + rCoinCalls 134 (bound .light) (bound .refresh)) :
                ℚ) : ℝ) ∧
        accepted ≤ 1 / 2 ^ 119 + 16 / 15 * simulated

theorem rDirectCloseSimulator_of (off : (𝐑).TagsOffRoots) (s : RegisterShape) :
    RDirectCloseSimulatorFor children hK params seed circuits B T Ms lays words s := by
  intro O first main toFirst toMain
  have hw : ∀ kind, 0 < ((𝐑).steps kind).acc.width := fun _ => by
    change 0 < 4
    norm_num
  have hmid : ∀ kind, 0 < ((𝐑).steps kind).midSize := fun _ => by
    change 0 < 164
    norm_num
  obtain ⟨cod, positive, within⟩ := DirectCloseCoin.exists_codec
    ((rRegisterSetup_lengths children hK params seed circuits B T Ms lays words params s
      O).restrict_vectors first main toFirst toMain) 12
  refine ⟨cod, positive, within.trans (rRegisterSetup_wireLength children hK params seed
    circuits B T Ms lays words params s O first main _).le, fun tg bound A Qn hA small => ?_⟩
  have calls_eq := rScheme_coinCloseCalls children hK params seed circuits B T Ms lays words
    params bound
  have hC : 2 ≤ Fintype.card (ZMod Q) ^ 4 := by
    rw [card_field_pow]
    norm_num
  have hN : Qn + calls _ cod 12 + coinCloseCalls (𝐑).steps (rSpot params) 12 bound ≤
      Fintype.card (ZMod Q) ^ 12 := by
    rw [card_field_pow, calls_eq]
    exact le_trans small (by norm_num)
  obtain ⟨asks, atMost, simulated⟩ := ((rRegisterSetup children hK params seed circuits B T Ms
    lays words params s O).restrict toFirst toMain).compiled_no_run_le_sim cod positive
    (by norm_num) (tag_mem_closeRoots _ (taggedRoot tg)) ((𝐑).stepRootsOff off tg) hw hmid bound
    hA hN hC
  rw [calls_eq] at asks atMost simulated
  refine ⟨asks, atMost, simulated, simulated.trans ?_⟩
  generalize calls _ cod 12 = c at small ⊢
  have hsq : (Qn + c + rCoinCalls 134 (bound .light) (bound .refresh)) ^ 2 <
      Fintype.card (RoK.Block (ZMod Q) 12 4) := by
    rw [card_block_v1]
    exact lt_of_le_of_lt (Nat.pow_le_pow_left small 2)
      (lt_of_lt_of_le (by norm_num : (2 ^ 64) ^ 2 < 2 ^ 134)
        (by norm_num : 2 ^ 134 ≤ (2 ^ 64 - 59) ^ 16))
  have slack := permSlack_le_inv hsq
  rw [card_block_v1] at slack
  rw [card_block_v1, card_field_pow 12, card_field_pow 4]
  exact value_numbers _ _ small ((card_closeRoots_le _ _).trans (by norm_num)) _ _ slack
    (ProtogaLattice.Compression.Game.Interaction.share_nonneg _ _ _)

end Scheme

/-- **The compiled direct close before the first refresh against the simulator of its
adversary, with 9 children**: `RDirectCloseSimulatorFor` at the deployed words and tags, for
every circuits, block, side gadgets, layouts, words and shape of the register. The tags are
off the roots by `v1RTagSeparation`. -/
def V1RDirectCloseSimulator : Prop :=
  AtDeployed fun params seed T =>
    ∀ (circuits : Slots (LaneStepCircuit Q 64 6 20 21 4)) (B : Block Q 4)
      (Ms : CircuitKind → SideGadget) (lays : Slots (LaneLayoutC 21 (2 ^ 20) 64))
      (words : Slots (List ℕ)) (s : RegisterShape),
      RDirectCloseSimulatorFor 9 nine_children params seed circuits B T Ms lays words s

theorem v1RDirectCloseSimulator : V1RDirectCloseSimulator :=
  fun base seed circuits B Ms lays words s =>
    rDirectCloseSimulator_of 9 nine_children _ seed circuits B _ Ms lays words
      (v1RTagSeparation base seed 9 nine_children circuits B Ms lays words).2.1 s

/-- **The same with 10 children.** -/
def V1RDirectCloseSimulatorTen : Prop :=
  AtDeployed fun params seed T =>
    ∀ (circuits : Slots (LaneStepCircuit Q 64 6 20 21 4)) (B : Block Q 4)
      (Ms : CircuitKind → SideGadget) (lays : Slots (LaneLayoutC 21 (2 ^ 20) 64))
      (words : Slots (List ℕ)) (s : RegisterShape),
      RDirectCloseSimulatorFor 10 ten_children params seed circuits B T Ms lays words s

theorem v1RDirectCloseSimulatorTen : V1RDirectCloseSimulatorTen :=
  fun base seed circuits B Ms lays words s =>
    rDirectCloseSimulator_of 10 ten_children _ seed circuits B _ Ms lays words
      (v1RTagSeparation base seed 10 ten_children circuits B Ms lays words).2.1 s

end ProtogaLattice.Tests.TwoSlotRDirectCloseSimulator
