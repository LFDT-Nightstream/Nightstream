import ProtogaLattice.Proofs.IVC.Scheme.TwoSlotRSize
import ProtogaLattice.Proofs.IVC.Scheme.TwoSlotRKeyTerms
import tests.V1R.TwoSlotRTen

/-!
# Deployed variant R at its sizes: the whole final verifier's calls and the final proof's size

Decision record: `paper/decisions/DR-041-refresh-certificate.md`, section 7 (variant R).
`rClaimCalls` (`tests.V1R.TwoSlotRRun`) bounds the calls of the deployed final verifier to the
certificates' permutation alone. `RAccepts` also evaluates DR-008's fixed Poseidon2 sponge: the
state hash with both lattice accumulators' digests, each kind's pending chain, one hash
accumulator's digest a kind, and the last fold's verifier. Each `def … : Prop` states one
claim, and the `theorem` after it proves it from the library.

* `rDigestCalls`: the digests of a final proof within the cap take at most 637 calls of the
  fixed sponge: 335 for the state hash, 130 a kind for a pending chain of 64 public inputs, and
  21 a kind for a hash accumulator's digest.
* `rRefreshCalls_ten`, `rVerifierCalls`, `rVerifierCalls_values`: the last fold's transcript is
  at most 1,093 calls with 9 children and 1,195 with 10, and the total is 129,153,736 and
  129,153,838.
* `rFinalElems`, `rProofBound`, `rProofBound_values`: the certificate part of an accepted final
  proof is at most 285,338,912 elements of `ℤ_q`, and the whole proof at most 419,573,410 with
  9 children and 419,574,638 with 10.
* `RVerifierCalls`, `V1RVerifierCalls`, `V1RVerifierCallsTen`: **the calls of one deployed final
  verification**, independent of the run's length. `RVerifierCalls` lists what a verifier does
  beyond those calls.
* `RKeyedVerifierCalls`, `V1RKeyedVerifierCalls`, `V1RKeyedVerifierCallsTen`: **the calls of
  one deployed final verification that computes its key**: the same totals and one call for
  each 12 elements of each kind's parameter digest, which grows with the kind's constraint
  system.
* `RKeyedVerifierTerms`, `V1RKeyedVerifierTerms`, `V1RKeyedVerifierTermsTen`: **the same calls
  from the terms of the step circuits' rows**: three digest elements for each term of a kind's
  rows and of its block's, the application's for the light kind and the rest block for the
  refresh kind. The terms of a kind's rows have no number.
* `RProofSize`, `V1RProofSize`, `V1RProofSizeTen`: **the size of an accepted deployed final
  proof**, independent of the run's length.
-/

namespace ProtogaLattice.Tests.TwoSlotRVerifier

open ProtogaLattice.Math ProtogaLattice.Protocols ProtogaLattice.Protocols.IVC
  ProtogaLattice.Protocols.TwoSlot ProtogaLattice.Protocols.HashAccumulation
  ProtogaLattice.Protocols.HashAccumulation.CompiledStep ProtogaLattice.RoK
  ProtogaLattice.Exec ProtogaLattice.Exec.IVC
  ProtogaLattice.Exec.IVC.LaneTwoSlotIVC ProtogaLattice.Exec.Circuit
  ProtogaLattice.Exec.Circuit.TwoSlotStep ProtogaLattice.Tests.TwoSlotClosed
  ProtogaLattice.Tests.AccumulationCompiledV1 ProtogaLattice.Tests.CertTagsR
  ProtogaLattice.Tests.AccumulationCompiledR
  ProtogaLattice.Tests.AccumulationStepR ProtogaLattice.Tests.AccVerifierR
  ProtogaLattice.Tests.AccVerifierCount
  ProtogaLattice.Tests.RStepCount ProtogaLattice.Tests.RStepCountTen
  ProtogaLattice.Tests.TwoSlotRInstance
  ProtogaLattice.Tests.TwoSlotRSteps ProtogaLattice.Tests.TwoSlotRRun

attribute [local instance] fact_nonSquare_v1 fact_towerNonSquare_v1 fact_five_lt_v1

attribute [local instance high] neZero_64

local notation "Q" => Params.v1Modulus

section Counts

variable (children : ℕ) (hK : children + 1 < 2 ^ 32) (params : List ℕ) (seed : List UInt8)
  (circuits : Slots (LaneStepCircuit Q 64 6 20 21 4)) (B : Block Q 4) (T : V1Tags)
  (Ms : CircuitKind → SideGadget) (lays : Slots (LaneLayoutC 21 (2 ^ 20) 64))
  (words : Slots (List ℕ))

local notation "𝐒" => rSteps children hK params seed circuits B T Ms lays words
local notation "𝐑" => rScheme children hK params seed circuits B T Ms lays words

/-- **The digests of the deployed final verifier at variant R's sizes take at most 637 calls of
the fixed sponge**: 165 for each lattice accumulator's digest of 1,980 elements and 5 for the
state's 54 elements, 2 for each of the 65 hashes of a kind's pending chain, and 21 for each
kind's hash accumulator of 248 elements. -/
theorem rDigestCalls : (𝐑).digestCalls = 637 := by
  show RoK.Duplex.hashCalls 12 (laneAccLen 64 17 6 20 4 3 1) 4 +
      (RoK.Duplex.hashCalls 12 (laneAccLen 64 17 6 20 4 3 1) 4 +
        RoK.Duplex.hashCalls 12 (4 + 4 + 1 + 4 + 4 + 4 + 4 + 3 + 26) 4) +
    ((64 + 1) * RoK.Duplex.hashCalls 12 (1 + 4 + (4 + 4)) 4 +
      ((64 + 1) * RoK.Duplex.hashCalls 12 (1 + 4 + (4 + 4)) 4 +
        (RoK.Duplex.hashCalls 12 (4 + (25 + 1 + (6 + 20) + (4 + 4) + 1) * 4) 4 +
          (RoK.Duplex.hashCalls 12 (4 + (25 + 1 + (6 + 20) + (4 + 4) + 1) * 4) 4 + 0)))) = 637
  simp only [hashCalls_twelve, laneAccLen]

/-- **The certificate part of an accepted deployed final proof at variant R's sizes is at most
285,338,912 elements of `ℤ_q`**: for each kind 512 for 64 pending public inputs, 62,360 for a
certificate, 248 for an accumulator and 142,606,336 for its witness. -/
theorem rFinalElems : (𝐑).finalElems = 285338912 := by
  show (64 * (4 + 4) + (rCompiled (rSystems children hK params seed circuits B T Ms lays words
      .light) T).certElems + (4 + (25 + 1 + (6 + 20) + (4 + 4) + 1) * 4 +
        (2 ^ 25 + 2 ^ 21) * 4)) +
    (64 * (4 + 4) + (rCompiled (rSystems children hK params seed circuits B T Ms lays words
      .refresh) T).certElems + (4 + (25 + 1 + (6 + 20) + (4 + 4) + 1) * 4 +
        (2 ^ 25 + 2 ^ 21) * 4)) = 285338912
  have hc : ∀ S : EquationSystem (ZMod Q) 26 (4 + 4) (2 ^ 21), (rCompiled S T).certElems = 62360 :=
    fun S => by
      show 65 * (4 + 4) + 4 + 1 * (4 + (25 + 1 + 26 + (4 + 4) + 1) * 4) +
        (4 + (25 + 1 + 26 + (4 + 4) + 1) * 4) + (65 + 7 * (34 + 1) + 1 + 25 * 3) * 4 +
        132 * (65 + 16 * (3 * 4)) + 132 * (1 * (4 + 16 * (3 * 4))) = 62360
      norm_num
  rw [hc, hc]
  norm_num

/-- An accepted fold proof at variant R's sizes: 6,080 bytes for a light fold and
`laneRefreshProofLen` at the number of children for a refresh fold, for either kind of fresh
instance. -/
theorem rFoldLen (proof kind : CircuitKind) :
    (𝐑).foldLen proof kind =
      match proof with
      | .light => 6080
      | .refresh => laneRefreshProofLen 64 17 6 20 8 6 1 children := by
  have hd := (rSystems_degree children hK params seed circuits B T Ms lays words kind).1
  cases proof
  · show stackProofLen 64 6 20 (mergedKh 2 ((𝐒).cs kind).degree)
      (mergedKh 2 ((𝐒).cs kind).degree) (4 + 2) 1 = 6080
    rw [hd]
    rfl
  · show laneRefreshProofLen 64 17 6 20 (mergedKh 2 ((𝐒).cs kind).degree) (4 + 2) 1 children = _
    rw [hd]
    rfl

/-- **The bound on an accepted deployed final proof at variant R's sizes**, in elements of
`ℤ_q`: 134,222,826 for the lattice part other than the fold proof, the side state's 38
included, the fold proof's 8-byte words, and 285,338,912 for the certificate part. -/
theorem rProofBound :
    (𝐑).proofBound = 134222826 +
      (max 6080 (laneRefreshProofLen 64 17 6 20 8 6 1 children) + 7) / 8 + 285338912 := by
  have hfold : (𝐑).foldBound = max 6080 (laneRefreshProofLen 64 17 6 20 8 6 1 children) := by
    simp only [VariantR.foldBound, rFoldLen, max_self]
  rw [VariantR.proofBound, rFinalElems, VariantR.latticeBound, hfold]
  show laneAccLen 64 17 6 20 4 3 1 + laneAccLen 64 17 6 20 4 3 1 + 3 + (1 + 17 * 64 + (4 + 4)) +
    (max 6080 (laneRefreshProofLen 64 17 6 20 8 6 1 children) + 7) / 8 +
      (2 ^ 20 * 64 + 2 ^ 20 * 64) + (26 + 12) + 285338912 = _
  simp only [laneAccLen]
  omega

/-- **The last fold's verifier at variant R's sizes takes at most the larger of the light
step's 180 calls and the refresh step's at the number of children.** -/
theorem rFoldCalls :
    (𝐒).foldCalls =
      max 180 (refreshStepCalls 64 17 6 20 (mergedKh 2 7) (4 + 2) 3 1 4 children) := by
  have hl := (rSystems_degree children hK params seed circuits B T Ms lays words .light).1
  have hr := (rSystems_degree children hK params seed circuits B T Ms lays words .refresh).1
  show max (max (stackStepCalls 64 17 6 20 (mergedKh 2 ((𝐒).cs .light).degree)
        (mergedKh 2 ((𝐒).cs .light).degree) (4 + 2) 3 1 4)
      (stackStepCalls 64 17 6 20 (mergedKh 2 ((𝐒).cs .refresh).degree)
        (mergedKh 2 ((𝐒).cs .refresh).degree) (4 + 2) 3 1 4))
    (max (refreshStepCalls 64 17 6 20 (mergedKh 2 ((𝐒).cs .light).degree) (4 + 2) 3 1 4 children)
      (refreshStepCalls 64 17 6 20 (mergedKh 2 ((𝐒).cs .refresh).degree) (4 + 2) 3 1 4
        children)) = _
  rw [hl, hr, laneStepCalls_r, max_self, max_self]

end Counts

/-- The refresh step's Poseidon2 calls at `2^20` with 10 children: 1,195. -/
theorem rRefreshCalls_ten :
    refreshStepCalls 64 17 6 20 (mergedKh 2 7) (4 + 2) 3 1 4 10 = 1195 := by
  decide +kernel

/-- **The calls of one deployed final verification**: 129,152,006 of the certificates'
permutation, 637 of the fixed sponge for the digests, and the last fold's transcript at the
number of children. -/
def rVerifierCalls (children : ℕ) : ℕ :=
  129152006 + 637 + refreshStepCalls 64 17 6 20 (mergedKh 2 7) (4 + 2) 3 1 4 children

/-- 129,153,736 calls with 9 children and 129,153,838 with 10. -/
theorem rVerifierCalls_values :
    rVerifierCalls 9 = 129153736 ∧ rVerifierCalls 10 = 129153838 := by
  rw [rVerifierCalls, rVerifierCalls, refreshStepCalls_r, rRefreshCalls_ten]
  exact ⟨rfl, rfl⟩

/-- The bound on an accepted deployed final proof: 419,573,410 elements of `ℤ_q` with 9
children and 419,574,638 with 10. -/
theorem rProofBound_values :
    134222826 + (max 6080 (laneRefreshProofLen 64 17 6 20 8 6 1 9) + 7) / 8 + 285338912 =
        419573410 ∧
      134222826 + (max 6080 (laneRefreshProofLen 64 17 6 20 8 6 1 10) + 7) / 8 + 285338912 =
        419574638 := by
  decide

/-! ## The claims -/

/-- **The calls of one deployed final verification of variant R**, at `children` children with
`fold` calls for the last fold's transcript. At a parameter list, a seed and five tags, take any
circuits, block, lane layouts and lane words.

* **The whole verifier is one counted computation.** `verifierM` makes at most `total` queries
  on every claim, of any number of steps, and on every answer to a query. Its queries are the
  calls of the fixed sponge's permutation and of the certificates' permutation.
* **It is the deployed final verifier.** On every function `O` and every claim, `RAccepts`
  holds exactly when the proposition that `verifierM` returns holds, with the fixed sponge's
  permutation answering its calls of the fixed sponge and `O` its calls of the certificates'
  permutation.
* The parts. The certificate checks `claimCheckM` call the certificates' permutation at most
  129,152,006 times. For a final proof whose pending lists are within the cap, the digests
  `digestsM` take at most 637 calls of the fixed sponge: the state hash with both lattice
  accumulators' digests, both pending chains and one hash accumulator's digest a kind. The last
  fold's verifier `foldM` takes at most `fold` calls on every proof and every two digests of 4
  elements, and reads the digest of its accumulator from the state hash's computation.
* `fold` is the refresh step's transcript at `children` children, the light step's is 180, and
  the three counts sum to `total`.

What the counted verifier does with a proof it cannot bound. A final proof with a pending list
above the cap is rejected with no call, as `RAccepts` rejects it. A fold proof of another length
than its kind's, or one that does not decode, is rejected with no call of the fold's transcript.

What a verifier does beyond the counted calls. `total` bounds the queries of `verifierM` and
nothing else, and the computation returns a proposition. A program that runs the check also
does the following, and none of it is a counted query.

* It derives the commitment key from the seed with SHAKE128, 17 × 2^20 ring elements
  (`deriveKey`, which the lattice final check `finalCheck` reads).
* It runs the lattice decider `laneDecide` on each of the two slot witnesses in full: the
  commitment equation `A w = cm`, the claim rows and the norm bound.
* It computes each kind's parameter digest, a Poseidon2 hash of the seed, the kind's whole
  constraint system and its layout words (`ppDigest`, read as the key `ppElems`). These are
  calls of the fixed sponge's permutation outside `total`. The digest is a constant of the
  parameter set, so a verifier can compute it once and keep it. `RKeyedVerifierCalls` counts
  them: they grow with the constraint system and so with the application's block.
* It derives the sponges' tags with SHAKE256 (`Duplex.tag`).
* It runs the fold verifier's sum-check and recombination checks (`laneHolds`,
  `laneRefreshHolds`).
* It does the algebra of the compiled verifier and of the two hash deciders between their
  calls.
* It compares the fresh instance's output with the state hash and checks that the step count
  is below `q`.

The binder `circuits` is not read: the instance is the same at any two values of it
(`rSteps_circuits`). -/
def RVerifierCalls (children : ℕ) (hK : children + 1 < 2 ^ 32) (fold total : ℕ)
    (params : List ℕ) (seed : List UInt8) (T : V1Tags) : Prop :=
  ∀ (circuits : Slots (LaneStepCircuit Q 64 6 20 21 4))
    (B : Block Q 4) (lays : Slots (LaneLayoutC 21 (2 ^ 20) 64))
    (words : Slots (List ℕ)),
    let X := rSteps children hK params seed circuits B T
      (rSideGadgets children params seed circuits B T) lays words
    let R := rScheme children hK params seed circuits B T
      (rSideGadgets children params seed circuits B T) lays words
    (∀ claim : Claim R.types (Slots X.shape.AccWitness × R.Final),
      (R.verifierM (rt := 12) claim).QueryBound total) ∧
    (∀ (O : RoK.Block (ZMod Q) 12 4 → RoK.Block (ZMod Q) 12 4)
      (claim : Claim R.types (Slots X.shape.AccWitness × R.Final)),
      R.RAccepts O claim ↔ (R.verifierM claim).run (Sum.map X.sponge.permute O)) ∧
    (∀ claim : Claim R.types (Slots X.shape.AccWitness × R.Final),
      (R.claimCheckM (rt := 12) claim).QueryBound 129152006) ∧
    (∀ (h : HashInput R.types) (f : R.Final), f.Short R → (R.digestsM h f).QueryBound 637) ∧
    (∀ (key : X.shape.Key) (U : Running X.shape.Acc) (u : Fresh X.shape.Inst)
      (π : X.shape.LightProof ⊕ X.shape.RefreshProof) (ds : Slots (List (Fin Q))),
      ds.light.length = 4 → ds.refresh.length = 4 → (X.foldM key U u π ds).QueryBound fold) ∧
    refreshStepCalls 64 17 6 20 (mergedKh 2 7) (4 + 2) 3 1 4 children = fold ∧
    stackStepCalls 64 17 6 20 (mergedKh 2 7) (mergedKh 2 7) (4 + 2) 3 1 4 = 180 ∧
    129152006 + 637 + fold = total

theorem rVerifierCalls_of (children : ℕ) (hK : children + 1 < 2 ^ 32) {fold : ℕ}
    (hfold : refreshStepCalls 64 17 6 20 (mergedKh 2 7) (4 + 2) 3 1 4 children = fold)
    (hlight : 180 ≤ fold) (params : List ℕ) (seed : List UInt8) (T : V1Tags) :
    RVerifierCalls children hK fold (129152006 + 637 + fold) params seed T := by
  intro circuits B lays words X R
  have hcalls : X.foldCalls = fold :=
    (rFoldCalls children hK params seed circuits B T _ lays words).trans
      (hfold ▸ max_eq_right (hfold ▸ hlight))
  have hsponge : R.spongeCalls + R.finalCalls 12 = 129152006 + 637 + fold := by
    rw [VariantR.spongeCalls, rDigestCalls, hcalls,
      rFinalCalls_deployed children hK params seed circuits B T _ lays words]
    omega
  exact ⟨fun claim => hsponge ▸ R.queryBound_verifierM (by norm_num)
      (fun _ => by show 0 < 4; norm_num) (fun _ => by show 0 < 164; norm_num) claim,
    fun O claim => R.rAccepts_iff_verifierM rfl modulus_le_pow64 (by norm_num) (by norm_num) hK
      O claim,
    rClaimCalls children hK params seed circuits B T _ lays words,
    fun h _ hf => rDigestCalls children hK params seed circuits B T _ lays words ▸
      VariantR.queryBound_digestsM _ h hf,
    fun key U u π _ hl hr => hcalls ▸ X.queryBound_foldM key U u π hl hr, hfold,
    laneStepCalls_r, rfl⟩

/-- **One deployed final verification of variant R with 9 children makes at most 129,153,736
permutation calls**, on every claim of any number of steps: `RVerifierCalls` with 1,093 calls
for the last fold. The number counts the queries of `verifierM`. It leaves out the key's
derivation, the lattice deciders on both witnesses, the parameter digest, the tags, the fold
verifier's checks, the algebra between calls and the final comparisons, which `RVerifierCalls`
lists. -/
def V1RVerifierCalls : Prop :=
  AtDeployed (RVerifierCalls 9 nine_children 1093 129153736)

theorem v1RVerifierCalls : V1RVerifierCalls := fun _ _ =>
  rVerifierCalls_of 9 nine_children refreshStepCalls_r (by norm_num) _ _ _

/-- **One deployed final verification of variant R with 10 children makes at most 129,153,838
permutation calls**: `RVerifierCalls` with 1,195 calls for the last fold. What the number
leaves out is listed at `RVerifierCalls`. -/
def V1RVerifierCallsTen : Prop :=
  AtDeployed (RVerifierCalls 10 ten_children 1195 129153838)

theorem v1RVerifierCallsTen : V1RVerifierCallsTen := fun _ _ =>
  rVerifierCalls_of 10 ten_children rRefreshCalls_ten (by norm_num) _ _ _

/-- **The calls of one deployed final verification of variant R that computes its key**, at
`children` children, where `total` is the count of `RVerifierCalls` for a verifier that holds
the key. At a parameter list, a seed and five tags, take any circuits, block, lane layouts and
lane words. A kind's parameter digest absorbs `len kind` elements: 8 for the seed, 2 for the
rank and the key's length, the words of the kind's constraint system (`ccsWords`: its sizes,
its terms, and for each of the four matrices its number of cells and each cell's row, column
and value) and the kind's lane words.

* **The key is a counted computation.** `keyM` makes at most
  `(len light - 1) / 12 + 1 + ((len refresh - 1) / 12 + 1)` calls of the fixed sponge's
  permutation, and on the fixed sponge it returns the scheme's key.
* **The whole verifier, its key computed, is one counted computation.** `keyedVerifierM`
  computes the key and runs the final verifier under it. It makes at most that many calls and
  `total` more, on every claim, of any number of steps, and on every answer to a query.
* **It is the deployed final verifier.** On every function `O` and every claim, `RAccepts`
  holds exactly when the proposition that `keyedVerifierM` returns holds, with the fixed
  sponge's permutation answering its calls of the fixed sponge and `O` its calls of the
  certificates' permutation.

The key's term is a formula in the constraint systems' words and not a number. The words of a
kind's constraint system count the nonzero cells of its four matrices, three words a cell, and
no theorem here counts the cells of the step circuits, for the reference block or any other.

What is still outside the count: the commitment key's derivation with SHAKE128, the lattice
deciders on both witnesses, the tags' derivation with SHAKE256, the fold verifier's sum-check
and recombination checks, the algebra between calls and the final comparisons, as
`RVerifierCalls` lists them. -/
def RKeyedVerifierCalls (children : ℕ) (hK : children + 1 < 2 ^ 32) (total : ℕ)
    (params : List ℕ) (seed : List UInt8) (T : V1Tags) : Prop :=
  ∀ (circuits : Slots (LaneStepCircuit Q 64 6 20 21 4))
    (B : Block Q 4) (lays : Slots (LaneLayoutC 21 (2 ^ 20) 64))
    (words : Slots (List ℕ)),
    let X := rSteps children hK params seed circuits B T
      (rSideGadgets children params seed circuits B T) lays words
    let R := rScheme children hK params seed circuits B T
      (rSideGadgets children params seed circuits B T) lays words
    let len := fun kind : CircuitKind =>
      10 + (ccsWords (X.cs kind)).length + (words.get kind).length
    let key := (len .light - 1) / 12 + 1 + ((len .refresh - 1) / 12 + 1)
    X.keyM.QueryBound key ∧ X.keyM.run X.sponge.permute = R.scheme.key ∧
    (∀ claim : Claim R.types (Slots X.shape.AccWitness × R.Final),
      (R.keyedVerifierM (rt := 12) claim).QueryBound (key + total)) ∧
    (∀ (O : RoK.Block (ZMod Q) 12 4 → RoK.Block (ZMod Q) 12 4)
      (claim : Claim R.types (Slots X.shape.AccWitness × R.Final)),
      R.RAccepts O claim ↔ (R.keyedVerifierM claim).run (Sum.map X.sponge.permute O))

theorem rKeyedVerifierCalls_of (children : ℕ) (hK : children + 1 < 2 ^ 32) {fold : ℕ}
    (hfold : refreshStepCalls 64 17 6 20 (mergedKh 2 7) (4 + 2) 3 1 4 children = fold)
    (hlight : 180 ≤ fold) (params : List ℕ) (seed : List UInt8) (T : V1Tags) :
    RKeyedVerifierCalls children hK (129152006 + 637 + fold) params seed T := by
  intro circuits B lays words X R len key
  have hkey : X.keyCalls = key := by
    show RoK.Duplex.hashCalls 12 (8 + 2 + (ccsWords (X.cs .light)).length + words.light.length) 4 +
      RoK.Duplex.hashCalls 12 (8 + 2 + (ccsWords (X.cs .refresh)).length +
        words.refresh.length) 4 = _
    rw [hashCalls_twelve, hashCalls_twelve]
    rfl
  have hcalls : X.foldCalls = fold :=
    (rFoldCalls children hK params seed circuits B T _ lays words).trans
      (hfold ▸ max_eq_right (hfold ▸ hlight))
  have hsponge : R.spongeCalls + R.finalCalls 12 = 129152006 + 637 + fold := by
    rw [VariantR.spongeCalls, rDigestCalls, hcalls,
      rFinalCalls_deployed children hK params seed circuits B T _ lays words]
    omega
  exact ⟨hkey ▸ X.queryBound_keyM, X.run_keyM,
    fun claim => hkey ▸ hsponge ▸ R.queryBound_keyedVerifierM (by norm_num)
      (fun _ => by show 0 < 4; norm_num) (fun _ => by show 0 < 164; norm_num) claim,
    fun O claim => R.rAccepts_iff_keyedVerifierM rfl modulus_le_pow64 (by norm_num)
      (by norm_num) hK O claim⟩

/-- **One deployed final verification of variant R with 9 children, its key computed, makes at
most 129,153,736 permutation calls and the key's**: `RKeyedVerifierCalls` at the total of
`V1RVerifierCalls`. The key's calls are one for each 12 elements of each kind's parameter
digest. -/
def V1RKeyedVerifierCalls : Prop :=
  AtDeployed (RKeyedVerifierCalls 9 nine_children 129153736)

theorem v1RKeyedVerifierCalls : V1RKeyedVerifierCalls := fun _ _ =>
  rKeyedVerifierCalls_of 9 nine_children refreshStepCalls_r (by norm_num) _ _ _

/-- **One deployed final verification of variant R with 10 children, its key computed, makes at
most 129,153,838 permutation calls and the key's**: `RKeyedVerifierCalls` at the total of
`V1RVerifierCallsTen`. -/
def V1RKeyedVerifierCallsTen : Prop :=
  AtDeployed (RKeyedVerifierCalls 10 ten_children 129153838)

theorem v1RKeyedVerifierCallsTen : V1RKeyedVerifierCallsTen := fun _ _ =>
  rKeyedVerifierCalls_of 10 ten_children rRefreshCalls_ten (by norm_num) _ _ _

/-- **The calls of one deployed final verification of variant R that computes its key, from the
terms of the step circuits' rows**, at `children` children. At a parameter list, a seed and five
tags, take any circuits, block, lane layouts and lane words. For a kind, `terms` is
`Circuit.cellBound` of the kind's rows (`rRows`) and of its block's (`kindBlock`): for each row, the terms of
its four linear forms and one for each form's constant. Then `keyedVerifierM` makes at most
`(179 + 3 * terms + words) / 12 + 1` calls for each kind and `total` more, on every claim, of
any number of steps, and on every answer to a query.

The count replaces the words of a kind's constraint system in `RKeyedVerifierCalls` by a bound
on them. A constraint system's words hold three for each nonzero cell of its four matrices, a
form's cells are on column `0` and on the columns of its terms, and the 8 link rows have 48
terms.

`terms` is a formula and not a number. The size theorems of the step circuits count rows and
columns. A form's terms are not bounded by a constant: a gadget returns sums of its columns
(`eMul`), and sums of such forms are added with no row (`ELin.add`). -/
def RKeyedVerifierTerms (children : ℕ) (hK : children + 1 < 2 ^ 32) (total : ℕ)
    (params : List ℕ) (seed : List UInt8) (T : V1Tags) : Prop :=
  ∀ (circuits : Slots (LaneStepCircuit Q 64 6 20 21 4))
    (B : Block Q 4) (lays : Slots (LaneLayoutC 21 (2 ^ 20) 64))
    (words : Slots (List ℕ)),
    let R := rScheme children hK params seed circuits B T
      (rSideGadgets children params seed circuits B T) lays words
    let terms := fun kind : CircuitKind =>
      cellBound (rRows (rFolds children hK params seed circuits B kind)
        (rTags children params seed circuits B T)
        (rSideGadgets children params seed circuits B T kind)) +
        cellBound (kindBlock (rTwoSlot children params seed circuits B) kind).rows
    let key := fun kind : CircuitKind =>
      (179 + 3 * terms kind + (words.get kind).length) / 12 + 1
    ∀ claim : Claim R.types
        (Slots (rSteps children hK params seed circuits B T
          (rSideGadgets children params seed circuits B T) lays words).shape.AccWitness ×
          R.Final),
      (R.keyedVerifierM (rt := 12) claim).QueryBound (key .light + key .refresh + total)

theorem rKeyedVerifierTerms_of (children : ℕ) (hK : children + 1 < 2 ^ 32) {fold : ℕ}
    (hfold : refreshStepCalls 64 17 6 20 (mergedKh 2 7) (4 + 2) 3 1 4 children = fold)
    (hlight : 180 ≤ fold) (params : List ℕ) (seed : List UInt8) (T : V1Tags) :
    RKeyedVerifierTerms children hK (129152006 + 637 + fold) params seed T := by
  intro circuits B lays words R terms key claim
  have h := (rKeyedVerifierCalls_of children hK hfold hlight params seed T circuits B lays
    words).2.2.1 claim
  have hl := length_ccsWords_rStepIVC_le (rTwoSlot children params seed circuits B) rColumns
    (rFolds children hK params seed circuits B) (rTags children params seed circuits B T)
    (rSideGadgets children params seed circuits B T) lays words .light
  have hr := length_ccsWords_rStepIVC_le (rTwoSlot children params seed circuits B) rColumns
    (rFolds children hK params seed circuits B) (rTags children params seed circuits B T)
    (rSideGadgets children params seed circuits B T) lays words .refresh
  have step : ∀ a b w : ℕ, a ≤ 170 + 3 * b →
      (10 + a + w - 1) / 12 + 1 ≤ (179 + 3 * b + w) / 12 + 1 := fun a b w hab => by
    have := Nat.div_le_div_right (c := 12) (show 10 + a + w - 1 ≤ 179 + 3 * b + w by omega)
    omega
  exact h.mono (Nat.add_le_add_right (Nat.add_le_add (step _ _ _ hl) (step _ _ _ hr)) _)

/-- **One deployed final verification of variant R with 9 children, its key computed, makes at
most 129,153,736 permutation calls and, for each kind, one for each 12 of 179 elements, three
for each term of the kind's rows and its block's, and the kind's layout words, and one**:
`RKeyedVerifierTerms` at the total of `V1RVerifierCalls`. -/
def V1RKeyedVerifierTerms : Prop :=
  AtDeployed (RKeyedVerifierTerms 9 nine_children 129153736)

theorem v1RKeyedVerifierTerms : V1RKeyedVerifierTerms := fun _ _ =>
  rKeyedVerifierTerms_of 9 nine_children refreshStepCalls_r (by norm_num) _ _ _

/-- **The same with 10 children, at 129,153,838**: `RKeyedVerifierTerms` at the total of
`V1RVerifierCallsTen`. -/
def V1RKeyedVerifierTermsTen : Prop :=
  AtDeployed (RKeyedVerifierTerms 10 ten_children 129153838)

theorem v1RKeyedVerifierTermsTen : V1RKeyedVerifierTermsTen := fun _ _ =>
  rKeyedVerifierTerms_of 10 ten_children rRefreshCalls_ten (by norm_num) _ _ _

/-- **The size of an accepted deployed final proof of variant R**, at `children` children. At a
parameter list, a seed and five tags, take any circuits, block, lane layouts and lane words. For
every function `O`, every claim that `RAccepts` accepts on `O`, of any number of steps, and its
proof `p`:

* the certificate part holds at most 285,338,912 elements of `ℤ_q` (`Final.elems`): for each
  kind at most 64 pending public inputs of 8 elements, one tail certificate of 62,360 elements
  with paths of the trees' heights, and one accumulator of 248 elements with its witness of
  `2^25 + 2^21` elements of `RField`, 142,606,336 elements;
* the whole proof holds at most `bound` elements of `ℤ_q` (`proofElems`).

What the counts are. An accumulator and its witness are counted by injective encodings
(`CompiledStep.encAcc`, `VariantR.encWord`). A certificate is counted field by field of its
type, a path step as its sibling digests. The lattice part is counted by the two-slot scheme's
own encodings in 8-byte words: two accumulators of 1,980, two witnesses of `2^20` ring elements
of 64 coefficients, the fresh instance and the fold proof, whose length the fold verifier
fixes. No encoding of the whole proof is given.

The binder `circuits` is not read: the instance is the same at any two values of it
(`rSteps_circuits`). -/
def RProofSize (children : ℕ) (hK : children + 1 < 2 ^ 32) (bound : ℕ)
    (params : List ℕ) (seed : List UInt8) (T : V1Tags) : Prop :=
  ∀ (circuits : Slots (LaneStepCircuit Q 64 6 20 21 4))
    (B : Block Q 4) (lays : Slots (LaneLayoutC 21 (2 ^ 20) 64))
    (words : Slots (List ℕ)),
    let X := rSteps children hK params seed circuits B T
      (rSideGadgets children params seed circuits B T) lays words
    let R := rScheme children hK params seed circuits B T
      (rSideGadgets children params seed circuits B T) lays words
    ∀ (O : Block (ZMod Q) 12 4 → Block (ZMod Q) 12 4)
      (claim : Claim R.types (Slots X.shape.AccWitness × R.Final))
      (p : FinalProof R.types (Slots X.shape.AccWitness × R.Final)),
      R.RAccepts O claim → claim.proof = some p →
      p.decider.2.elems R ≤ 285338912 ∧ R.proofElems p ≤ bound

theorem rProofSize_of (children : ℕ) (hK : children + 1 < 2 ^ 32) {bound : ℕ}
    (hbound : 134222826 + (max 6080 (laneRefreshProofLen 64 17 6 20 8 6 1 children) + 7) / 8 +
      285338912 = bound) (params : List ℕ) (seed : List UInt8) (T : V1Tags) :
    RProofSize children hK bound params seed T :=
  fun circuits B lays words _ _ _ h hp =>
    ⟨rFinalElems children hK params seed circuits B T _ lays words ▸
        VariantR.elems_le_of_rAccepts _ h hp,
      hbound ▸ rProofBound children hK params seed circuits B T _ lays words ▸
        VariantR.proofElems_le_of_rAccepts _ h hp⟩

/-- **An accepted deployed final proof of variant R with 9 children holds at most 419,573,410
elements of `ℤ_q`**, whatever the number of steps. -/
def V1RProofSize : Prop :=
  AtDeployed (RProofSize 9 nine_children 419573410)

theorem v1RProofSize : V1RProofSize := fun _ _ =>
  rProofSize_of 9 nine_children rProofBound_values.1 _ _ _

/-- **An accepted deployed final proof of variant R with 10 children holds at most 419,574,638
elements of `ℤ_q`**, whatever the number of steps. -/
def V1RProofSizeTen : Prop :=
  AtDeployed (RProofSize 10 ten_children 419574638)

theorem v1RProofSizeTen : V1RProofSizeTen := fun _ _ =>
  rProofSize_of 10 ten_children rProofBound_values.2 _ _ _

end ProtogaLattice.Tests.TwoSlotRVerifier

#audit_axioms ProtogaLattice.Tests.TwoSlotRVerifier.rDigestCalls
#audit_axioms ProtogaLattice.Tests.TwoSlotRVerifier.rFinalElems
#audit_axioms ProtogaLattice.Tests.TwoSlotRVerifier.rFoldLen
#audit_axioms ProtogaLattice.Tests.TwoSlotRVerifier.rProofBound
#audit_axioms ProtogaLattice.Tests.TwoSlotRVerifier.rFoldCalls
#audit_axioms ProtogaLattice.Tests.TwoSlotRVerifier.rRefreshCalls_ten
#audit_axioms ProtogaLattice.Tests.TwoSlotRVerifier.rVerifierCalls_values
#audit_axioms ProtogaLattice.Tests.TwoSlotRVerifier.rProofBound_values
#audit_axioms ProtogaLattice.Tests.TwoSlotRVerifier.rVerifierCalls_of
#audit_axioms ProtogaLattice.Tests.TwoSlotRVerifier.v1RVerifierCalls
#audit_axioms ProtogaLattice.Tests.TwoSlotRVerifier.v1RVerifierCallsTen
#audit_axioms ProtogaLattice.Tests.TwoSlotRVerifier.rKeyedVerifierCalls_of
#audit_axioms ProtogaLattice.Tests.TwoSlotRVerifier.v1RKeyedVerifierCalls
#audit_axioms ProtogaLattice.Tests.TwoSlotRVerifier.v1RKeyedVerifierCallsTen
#audit_axioms ProtogaLattice.Tests.TwoSlotRVerifier.rKeyedVerifierTerms_of
#audit_axioms ProtogaLattice.Tests.TwoSlotRVerifier.v1RKeyedVerifierTerms
#audit_axioms ProtogaLattice.Tests.TwoSlotRVerifier.v1RKeyedVerifierTermsTen
#audit_axioms ProtogaLattice.Tests.TwoSlotRVerifier.rProofSize_of
#audit_axioms ProtogaLattice.Tests.TwoSlotRVerifier.v1RProofSize
#audit_axioms ProtogaLattice.Tests.TwoSlotRVerifier.v1RProofSizeTen
