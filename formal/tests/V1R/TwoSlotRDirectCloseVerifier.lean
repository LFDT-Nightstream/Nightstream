import ProtogaLattice.Proofs.IVC.Scheme.TwoSlotRDirectCloseCalls
import tests.V1R.TwoSlotRDirectClose
import tests.V1R.TwoSlotRVerifier

/-!
# The clear direct close of variant R at its sizes: the verifier's calls and the proof's size

Decision record: `paper/decisions/DR-044-direct-close.md`. The clear final verifier of the direct
close `DirectCloseAccepts` is one counted computation, `VariantR.directCloseVerifierM`: the
digests of the state on DR-008's fixed Poseidon2 sponge, and one spot-check decider a kind on
the certificates' permutation. Each `def … : Prop` states one claim, and the `theorem` after it
proves it from the library.

* `rDirectCloseCalls`: one clear verification makes at most 1,403,359 permutation calls: 637
  for the digests and 701,361 for each kind's decider of 134 positions.
* `rDirectProofBound`: an accepted final proof holds at most 287,366,797 elements of `ℤ_q`.
* `RDirectCloseVerifier`, `V1RDirectCloseVerifier`, `V1RDirectCloseVerifierTen`: **the clear
  verifier of the direct close is the counted computation, its calls and its proof's size**,
  independent of the run's length and of the number of children.
-/

namespace ProtogaLattice.Tests.TwoSlotRDirectCloseVerifier

open ProtogaLattice.Math ProtogaLattice.Protocols ProtogaLattice.Protocols.IVC
  ProtogaLattice.Protocols.TwoSlot ProtogaLattice.Protocols.HashAccumulation
  ProtogaLattice.Protocols.HashAccumulation.CompiledStep ProtogaLattice.RoK
  ProtogaLattice.Exec ProtogaLattice.Exec.IVC
  ProtogaLattice.Exec.IVC.LaneTwoSlotIVC ProtogaLattice.Exec.Circuit
  ProtogaLattice.Exec.Circuit.TwoSlotStep ProtogaLattice.Tests.TwoSlotClosed
  ProtogaLattice.Tests.AccumulationCompiledV1 ProtogaLattice.Tests.CertTagsR
  ProtogaLattice.Tests.AccumulationCompiledR
  ProtogaLattice.Tests.AccumulationStepR
  ProtogaLattice.Tests.TwoSlotRInstance
  ProtogaLattice.Tests.TwoSlotRSteps ProtogaLattice.Tests.TwoSlotRRun
  ProtogaLattice.Tests.TwoSlotRVerifier ProtogaLattice.Tests.DirectCloseNumbers
  ProtogaLattice.Tests.TwoSlotRDirectClose

attribute [local instance] fact_nonSquare_v1 fact_towerNonSquare_v1 fact_five_lt_v1

attribute [local instance high] neZero_64

local notation "Q" => Params.v1Modulus

section Counts

variable (children : ℕ) (hK : children + 1 < 2 ^ 32) (params : List ℕ) (seed : List UInt8)
  (circuits : Slots (LaneStepCircuit Q 64 6 20 21 4)) (B : Block Q 4) (T : V1Tags)
  (Ms : CircuitKind → SideGadget) (lays : Slots (LaneLayoutC 21 (2 ^ 20) 64))
  (words : Slots (List ℕ)) (tags : List ℕ)

local notation "𝐑" => rScheme children hK params seed circuits B T Ms lays words

/-- **One clear verification of the direct close at variant R's sizes makes at most 1,403,359
permutation calls**: 637 of the fixed sponge for the digests, and 701,361 for each kind's
spot-check decider of 134 positions. -/
theorem rDirectCloseCalls : (𝐑).directCloseCalls (rSpot tags) 12 = 1403359 := by
  rw [VariantR.directCloseCalls, rDigestCalls, rScheme_spotCalls, rScheme_spotCalls,
    rSpotCalls_values.1]

/-- **The bound on an accepted final proof of the direct close at variant R's sizes is
287,366,797 elements of `ℤ_q`**: 3,989 for the running instance and the side state, for each
kind 64 pending steps of 8 public elements and an assignment of `2^21`, an accumulator of 248,
its message of `2^21` elements of `RField` and 134 paths of 16 steps of 12 elements, and the
last step's 8 public elements and assignment. -/
theorem rDirectProofBound : (𝐑).directProofBound (rSpot tags) = 287366797 := by
  show laneAccLen 64 17 6 20 4 3 1 + laneAccLen 64 17 6 20 4 3 1 + 3 + 26 +
    (64 * ((4 + 4) + 2 ^ 21) +
        (4 + (25 + 1 + (6 + 20) + (4 + 4) + 1) * 4 + 2 ^ 21 * 4 + 134 * (16 * (3 * 4))) +
      (64 * ((4 + 4) + 2 ^ 21) +
        (4 + (25 + 1 + (6 + 20) + (4 + 4) + 1) * 4 + 2 ^ 21 * 4 + 134 * (16 * (3 * 4)))) +
      ((4 + 4) + 2 ^ 21)) = 287366797
  simp only [laneAccLen]
  norm_num

end Counts

/-- **The clear verifier of the direct close of variant R as one counted computation, its
calls and its proof's size**, at `children` children. At a parameter list, a seed and five
tags, take any side gadgets, so the deployed step circuits and the ideal ones, any circuits,
block, lane layouts and lane words, and the spot-check deciders `rSpot` of the parameter list.

* `directCloseVerifierM` makes at most 1,403,359 permutation calls on every claim, of any
  number of steps, and on every answer of either permutation.
* `DirectCloseAccepts` accepts a claim on `O` exactly when `directCloseVerifierM` returns a true
  proposition, with the fixed Poseidon2 sponge answering its calls of the fixed sponge and `O`
  its calls of the spot-check deciders' permutation. So the count is of the predicate that
  `V1RDirectCloseComplete` and `V1RDirectCloseSound` state.
* The digests `directDigestsM` of a final proof within the cap take at most 637 calls of the
  fixed sponge: the state hash with both lattice accumulators' digests, both pending chains and
  one hash accumulator's digest a kind. Each kind's spot-check decider takes 701,361 calls of
  `O`: the sponge that draws the 134 positions absorbs the accumulator's 248 elements and the
  message's `2^21` elements of `RField`, and each of the 134 paths of 16 steps takes 17 calls.
* An accepted final proof holds at most 287,366,797 elements of `ℤ_q` (`directProofElems`),
  whatever the number of steps: no tail certificate, no accumulator codeword and no lattice
  witness, and up to 129 assignments of `2^21` elements.

What the counted verifier does with a proof it cannot bound. A final proof with a pending list
above the cap is rejected with no call, as `DirectCloseAccepts` rejects it.

What a verifier does beyond the counted calls. The count bounds the queries of
`directCloseVerifierM` and nothing else, and the computation returns a proposition. A program
that runs the check also does the following, and none of it is a counted query.

* It evaluates the compiled constraint system of the kind on each uncertified step's
  assignment: up to 129 assignments of `2^21` elements, `2^26` rows each.
* It encodes each accumulator's message at the 134 opened positions and evaluates the
  accumulator's claim on the message (`CompiledStep.SpotAcceptsOn`).
* It computes each kind's parameter digest, a Poseidon2 hash of the seed, the kind's whole
  constraint system and its layout words, read as the key. `RKeyedVerifierCalls` counts it for
  the deployed final verifier, and the count is the same here.
* It derives the sponges' tags with SHAKE256 (`Duplex.tag`), and the two deciders' capacities
  (`directCloseRoot`).
* It compares the last public input's output half with the claimed state's hash and checks the
  depth caps and that the step count is below `q`.

It derives no commitment key, runs no lattice decider and no fold verifier: the direct close
does not decide the lattice accumulators.

The binder `circuits` is not read: the instance is the same at any two values of it
(`rSteps_circuits`). -/
def RDirectCloseVerifier (children : ℕ) (hK : children + 1 < 2 ^ 32)
    (params : List ℕ) (seed : List UInt8) (T : V1Tags) : Prop :=
  ∀ (Ms : CircuitKind → SideGadget) (circuits : Slots (LaneStepCircuit Q 64 6 20 21 4))
    (B : Block Q 4) (lays : Slots (LaneLayoutC 21 (2 ^ 20) 64))
    (words : Slots (List ℕ)),
    let X := rSteps children hK params seed circuits B T Ms lays words
    let R := rScheme children hK params seed circuits B T Ms lays words
    (∀ claim : R.DirectCloseClaim (rSpot params),
      (R.directCloseVerifierM (rt := 12) claim).QueryBound 1403359) ∧
    (∀ (O : RoK.Block (ZMod Q) 12 4 → RoK.Block (ZMod Q) 12 4)
      (claim : R.DirectCloseClaim (rSpot params)),
      R.DirectCloseAccepts (rSpot params) O claim ↔
        (R.directCloseVerifierM claim).run (Sum.map X.sponge.permute O)) ∧
    (∀ (h : HashInput R.types) (f : R.DirectClose (rSpot params)),
      VariantR.DirectClose.Short (R := R) (Ds := rSpot params) f →
        (R.directDigestsM h f).QueryBound 637) ∧
    (∀ kind, (R.steps kind).spotCalls (rSpot params kind) 12 = 701361) ∧
    637 + (701361 + 701361) = 1403359 ∧
    ∀ (O : RoK.Block (ZMod Q) 12 4 → RoK.Block (ZMod Q) 12 4)
      (claim : R.DirectCloseClaim (rSpot params))
      (p : DirectCloseProof R.types R.shape (SpotOpenings R.steps (rSpot params))),
      R.DirectCloseAccepts (rSpot params) O claim → claim.proof = some p →
        R.directProofElems p ≤ 287366797

theorem rDirectCloseVerifier_of (children : ℕ) (hK : children + 1 < 2 ^ 32)
    (params : List ℕ) (seed : List UInt8) (T : V1Tags) :
    RDirectCloseVerifier children hK params seed T := by
  intro Ms circuits B lays words X R
  exact ⟨fun claim => rDirectCloseCalls children hK params seed circuits B T Ms lays words
        params ▸
      R.queryBound_directCloseVerifierM (by norm_num) (fun _ => by show 0 < 4; norm_num)
        (fun _ => by show 0 < 164; norm_num) claim,
    fun O claim => R.directCloseAccepts_iff_verifierM O claim,
    fun h _ hf => rDigestCalls children hK params seed circuits B T Ms lays words ▸
      R.queryBound_directDigestsM h hf,
    fun kind => (rScheme_spotCalls children hK params seed circuits B T Ms lays words params
      kind).trans rSpotCalls_values.1,
    rfl,
    fun _ _ _ h hp => rDirectProofBound children hK params seed circuits B T Ms lays words
        params ▸ R.directProofElems_le_of_accepts h hp⟩

/-- **One clear verification of the direct close of variant R with 9 children makes at most
1,403,359 permutation calls, and an accepted final proof holds at most 287,366,797 elements of
`ℤ_q`**, on every claim of any number of steps: `RDirectCloseVerifier` at 9 children, which
also states that the counted computation is the verifier `DirectCloseAccepts` and lists what
the count leaves out. The deployed final verifier with tail certificates makes 129,153,736
calls on a proof of at most 419,573,410 elements (`V1RVerifierCalls`, `V1RProofSize`). -/
def V1RDirectCloseVerifier : Prop :=
  AtDeployed (RDirectCloseVerifier 9 nine_children)

theorem v1RDirectCloseVerifier : V1RDirectCloseVerifier := fun _ _ =>
  rDirectCloseVerifier_of 9 nine_children _ _ _

/-- **The same with 10 children**: neither number reads the number of children.
`RDirectCloseVerifier` at 10 children. -/
def V1RDirectCloseVerifierTen : Prop :=
  AtDeployed (RDirectCloseVerifier 10 ten_children)

theorem v1RDirectCloseVerifierTen : V1RDirectCloseVerifierTen := fun _ _ =>
  rDirectCloseVerifier_of 10 ten_children _ _ _

end ProtogaLattice.Tests.TwoSlotRDirectCloseVerifier

#audit_axioms ProtogaLattice.Tests.TwoSlotRDirectCloseVerifier.rDirectCloseCalls
#audit_axioms ProtogaLattice.Tests.TwoSlotRDirectCloseVerifier.rDirectProofBound
#audit_axioms ProtogaLattice.Tests.TwoSlotRDirectCloseVerifier.rDirectCloseVerifier_of
#audit_axioms ProtogaLattice.Tests.TwoSlotRDirectCloseVerifier.v1RDirectCloseVerifier
#audit_axioms ProtogaLattice.Tests.TwoSlotRDirectCloseVerifier.v1RDirectCloseVerifierTen
