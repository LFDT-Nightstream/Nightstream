import ProtogaLattice.Proofs.IVC.Scheme.TwoSlotRDirectCloseCoinHonestWithin
import ProtogaLattice.Proofs.Accumulation.Hash.SpotDecider.CommittedRoot
import tests.V1R.TwoSlotRDirectCloseAccHonest
import tests.Meta.AxiomAudit

/-!
# Variant R at its sizes: an honest run with legal positions past the first refresh

Decision record: `paper/decisions/DR-045-direct-close-compression.md`, section 12.

`tests/V1R/TwoSlotRDirectCloseAccSetup.lean` bounds a run with legal positions of the game
`(rAccSetup …).withLog`, whose first message carries a list of permutation queries and
declares the word read from it (`V1RDirectCloseAccSetupAnchored`). The legality asks that the
list was asked and that each accumulator's root is fixed on it. Here that class of runs has a
member for every claim that the clear final verifier accepts: the honest prover's.

* `rCommitQueries`: the calls of recomputing each accumulator's commitment on Poseidon2, as
  forward queries.
* `rAccSetup_honest_run`: **the honest experiment is a run with legal positions, and the game
  accepts it with probability 1.**
* `RDirectCloseAccLoggedHonest`, `V1RDirectCloseAccLoggedHonest`,
  `V1RDirectCloseAccLoggedHonestTen`: the same at the deployed words and tags, with 9 and 10
  children.
* `rAccSetup_honest_run_within`, `RDirectCloseAccLoggedHonestWithin`,
  `V1RDirectCloseAccLoggedHonestWithin`, `V1RDirectCloseAccLoggedHonestWithinTen`: **the
  same with the number of restorations stated: 72**, the draws of the game on its longest
  path.

What is and is not stated of the accepted transcript. Its clear claim is the claim with the
honest openings at the drawn elements, and it has the relaxed final predicate there. Nothing
is stated of its declared word, which is the word read from the prover's queries under each
root. That the word read is the codeword of the accumulator's message needs that the queries
of the honest tree hold no second preimage of a digest, a property of Poseidon2 that no
theorem here proves. Acceptance does not need it: the verifier's checks do not read the word.
`RootFixed` does not need it either: the list holds the top hash call of each tree.
-/

namespace ProtogaLattice.Tests.TwoSlotRDirectCloseAccLogged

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
  ProtogaLattice.Tests.TwoSlotRProverExplicit
  ProtogaLattice.Tests.TwoSlotRDirectClose ProtogaLattice.Tests.TwoSlotRDirectCloseRun
  ProtogaLattice.Tests.TwoSlotRDirectCloseCompression
  ProtogaLattice.Tests.TwoSlotRDirectCloseCompact
  ProtogaLattice.Tests.TwoSlotRDirectCloseCoin
  ProtogaLattice.Tests.TwoSlotRDirectCloseSetup
  ProtogaLattice.Tests.TwoSlotRDirectCloseAccSetup
  ProtogaLattice.Tests.TwoSlotRDirectCloseAccHonest
  ProtogaLattice.Tests.TwoSlotRSharedLane ProtogaLattice.Tests.AccVerifierR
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
local notation "𝐆" => rFolds children hK params seed circuits B
local notation "𝐒" => rSystems children hK params seed circuits B T Ms lays words
local notation "𝐙" => rVerifierStep T

/-- **The calls of recomputing each accumulator's commitment on Poseidon2, as forward
queries**: for each kind whose accumulator the final proof holds, the calls of the tree over
the codeword of the accumulator's message, the light kind's first. -/
noncomputable def rCommitQueries
    (f : (𝐑).DirectClose (rSpot tags)) : List (PermQuery (RoK.Block (ZMod Q) 12 4)) :=
  [CircuitKind.light, CircuitKind.refresh].flatMap fun kind =>
    match f.acc kind with
    | none => []
    | some held =>
      ((((𝐑).steps kind).acc.commitM (r := 12) ((𝐑).steps kind).accHeight fun j =>
        ((𝐑).steps kind).coords
          ((RoK.Code.cubeWord 25).symm (((𝐑).steps kind).step.code.encode held.2.msg) j)).trace
        (Duplex.poseidonZ Q)).map fun call => Sum.inl call.1

/-- **The honest experiment past the first refresh is a run with legal positions and 72
restorations, and the game accepts it with probability 1.** Take a claim that the clear final
verifier accepts on Poseidon2 and that fits the shape (`AccClaimFits`), and an oracle `O'`
that answers forward queries by Poseidon2. Some experiment asks the queries `rCommitQueries`,
and is a run on `O'` of the state-restoration experiment of `(rAccSetup …).withLog.game` with
72 restorations whose named positions are `LogLegal`. With probability 1 its result is an
accepted transcript whose clear claim is `rRoutedCoinClaim` of the claim at the drawn elements
and has the relaxed final predicate there. The 72 are the draws of the game on its longest
path: 33 rounds of the shared sum-check, 29 of the main one, and ten challenges. -/
theorem rAccSetup_honest_run_within (s : AccShape) (claim : (𝐑).DirectCloseClaim (rSpot tags))
    {p : DirectCloseProof (𝐑).types (𝐑).shape (SpotOpenings (𝐑).steps (rSpot tags))}
    (proof : claim.proof = some p)
    (accepts : (𝐑).DirectCloseAccepts (rSpot tags) (Duplex.poseidonZ Q) claim)
    (fits : AccClaimFits 𝐆 Ms lays words 𝐙 𝐒 Nat.one_pos 64 s.hosted claim)
    (O' : PermQuery (RoK.Block (ZMod Q) 12 4) → RoK.Block (ZMod Q) 12 4)
    (forward : ∀ x, O' (Sum.inl x) = Duplex.poseidonZ Q x) :
    ∃ I : Interaction (PermQuery (RoK.Block (ZMod Q) 12 4))
        (RoK.Block (ZMod Q) 12 4)
        (Option (Option ((𝐑).CoinTranscript (rSpot tags) (Fq2 Q 2)))),
      Interaction.Restores O' id
          (rAccSetup children hK params seed circuits B T Ms lays words tags s).withLog.game
          (rAccSetup children hK params seed circuits B T Ms lays words tags s).LogLegal []
          72 [] I ∧
        I.QueryBound
          (rCommitQueries children hK params seed circuits B T Ms lays words tags
            p.close).length ∧
        Interaction.prob O' I (fun _ res => ∃ b, res = some b ∧ ∃ t, b = some t ∧
          t.close.claim = rRoutedCoinClaim children hK params seed circuits B T Ms lays words
            tags t.coins.lists claim ∧
          (𝐑).DirectCloseRelaxed (rSpot tags) (Duplex.poseidonZ Q) t.coins.lists
            t.close.claim) = 1 := by
  have clears := accSetup_honest_clears 𝐆 Ms lays words 𝐙 𝐒 Nat.one_pos
    (rAccSizes children hK params seed circuits B T Ms lays words s)
    rfl (rCompiled_towerCoords _ _) (by norm_num) (rAcc_leaves_lt T) (rCompiled_accLeaves _ _)
    (fun _ => rfl)
    (fun kind => (rSharedLongest children hK params seed T circuits B Ms lays words kind).le)
    (algebraMap (ZMod Q) RField 2)
    (rCompactField children hK params seed T circuits B Ms lays words).1
    (rCompactField children hK params seed T circuits B Ms lays words).2.2
    rAccNodes_injective
    (fun P => rAccLane_inside children hK params seed circuits B T Ms lays words P)
    (by norm_num) (by norm_num)
    (rSharedTerms children hK params seed T circuits B Ms lays words) (Ds := rSpot tags)
    (hq := rSpot_queries tags) claim proof accepts fits
  refine (rAccSetup children hK params seed circuits B T Ms lays words tags s).honest_run_within
    (rAccSetup_lossless children hK params seed circuits B T Ms lays words tags s)
    (rounds := 33) (fun _ => le_rfl) O'
    (rCommitQueries children hK params seed circuits B T Ms lays words tags p.close)
    (claim.steps, claim.z0, claim.zn,
      accEntries 𝐆 Ms lays words 𝐙 𝐒 Nat.one_pos (algebraMap (ZMod Q) RField 2) p.close,
      accWords 𝐆 Ms lays words 𝐙 𝐒 Nat.one_pos p.close) ?_
    (fun t => t.close.claim = rRoutedCoinClaim children hK params seed circuits B T Ms lays
        words tags t.coins.lists claim ∧
      (𝐑).DirectCloseRelaxed (rSpot tags) (Duplex.poseidonZ Q) t.coins.lists t.close.claim)
    fun x point => ?_
  · intro kind entry present
    have hosted : hostedFirst s.hosted
        (accEntries 𝐆 Ms lays words 𝐙 𝐒 Nat.one_pos (algebraMap (ZMod Q) RField 2) p.close)
        kind = some entry := present
    unfold hostedFirst at hosted
    split_ifs at hosted
    unfold accEntries at hosted
    rcases holds : p.close.acc kind with _ | held
    · rw [holds] at hosted
      cases hosted
    rw [holds] at hosted
    obtain rfl := Option.some.inj hosted
    have rooted := (fits p proof).2.2 kind held.1 held.2 holds
    change ((𝐑).steps kind).RootFixed _ held.1.root
    rw [rooted]
    refine CompiledStep.rootFixed_commit ((𝐑).steps kind) (by show 0 < 4; norm_num)
      (by show 4 ≤ 12; norm_num) (Duplex.poseidonZ Q) O' forward _ _ _ fun call member => ?_
    refine List.mem_flatMap.mpr ⟨kind, by cases kind <;> simp, ?_⟩
    rw [holds]
    exact List.mem_map.mpr ⟨call, member, rfl⟩
  · obtain ⟨m, each⟩ := clears x point
    exact ⟨m, fun batch => ⟨(each batch).1, (each batch).2.1, (each batch).2.2,
      (each batch).2.2.symm ▸ coinClaim_relaxed 𝐆 Ms lays words 𝐙 𝐒 Nat.one_pos
        (rCompiled_accLeaves _ _) (fun _ => rfl) _ claim accepts
        (fun p' held => (fits p' held).2.2) x.lists⟩⟩

/-- **The honest experiment past the first refresh is a run with legal positions, and the game
accepts it with probability 1.** Take a claim that the clear final verifier accepts on
Poseidon2 and that fits the shape (`AccClaimFits`), and an oracle `O'` that answers forward
queries by Poseidon2. Some experiment asks the queries `rCommitQueries`, and is a run on `O'`
of the state-restoration experiment of `(rAccSetup …).withLog.game` whose named positions are
`LogLegal`. With probability 1 its result is an accepted transcript whose clear claim is
`rRoutedCoinClaim` of the claim at the drawn elements and has the relaxed final predicate
there. -/
theorem rAccSetup_honest_run (s : AccShape) (claim : (𝐑).DirectCloseClaim (rSpot tags))
    {p : DirectCloseProof (𝐑).types (𝐑).shape (SpotOpenings (𝐑).steps (rSpot tags))}
    (proof : claim.proof = some p)
    (accepts : (𝐑).DirectCloseAccepts (rSpot tags) (Duplex.poseidonZ Q) claim)
    (fits : AccClaimFits 𝐆 Ms lays words 𝐙 𝐒 Nat.one_pos 64 s.hosted claim)
    (O' : PermQuery (RoK.Block (ZMod Q) 12 4) → RoK.Block (ZMod Q) 12 4)
    (forward : ∀ x, O' (Sum.inl x) = Duplex.poseidonZ Q x) :
    ∃ (queries : ℕ) (I : Interaction (PermQuery (RoK.Block (ZMod Q) 12 4))
        (RoK.Block (ZMod Q) 12 4)
        (Option (Option ((𝐑).CoinTranscript (rSpot tags) (Fq2 Q 2))))),
      Interaction.Restores O' id
          (rAccSetup children hK params seed circuits B T Ms lays words tags s).withLog.game
          (rAccSetup children hK params seed circuits B T Ms lays words tags s).LogLegal []
          queries [] I ∧
        I.QueryBound
          (rCommitQueries children hK params seed circuits B T Ms lays words tags
            p.close).length ∧
        Interaction.prob O' I (fun _ res => ∃ b, res = some b ∧ ∃ t, b = some t ∧
          t.close.claim = rRoutedCoinClaim children hK params seed circuits B T Ms lays words
            tags t.coins.lists claim ∧
          (𝐑).DirectCloseRelaxed (rSpot tags) (Duplex.poseidonZ Q) t.coins.lists
            t.close.claim) = 1 :=
  ⟨72, rAccSetup_honest_run_within children hK params seed circuits B T Ms lays words tags s
    claim proof accepts fits O' forward⟩

/-- **The honest experiment past the first refresh is a run with legal positions that the game
accepts**, at `children` children. At a parameter list, a seed and five tags, take any
circuits, block, side gadgets, lane layouts and lane words, and a shape of the register. Take
a clear claim with a final proof `p` that the clear final verifier `DirectCloseAccepts`
accepts on Poseidon2, whose final proof holds an accumulator of a hosted kind alone, each with
root the commitment on Poseidon2 to the codeword of its opening's message. Take an oracle `O'`
for forward and backward queries that answers forward queries by Poseidon2.

Then some experiment `I`, of as many queries as recomputing the accumulators' commitments
calls the permutation, is a run on `O'` of the state-restoration experiment of
`(rAccSetup …).withLog.game`, with some number of restorations, whose named positions are
`LogLegal`: its first message carries the list of those calls with their answers, and each
accumulator's root is fixed on it (`RootFixed`). With probability 1 over the coins its result
is an accepted transcript whose clear claim is `rRoutedCoinClaim` of the claim at the drawn
elements and has the relaxed final predicate there on Poseidon2.

So the hypothesis of `V1RDirectCloseAccSetupAnchored` holds of the honest prover. The
statement says nothing of the accepted transcript's declared word, which is the word read
from the list under each root: that it is the codeword of the accumulator's message needs
that the honest tree's calls hold no second preimage of a digest, which is a property of
Poseidon2 and is not proved. `O'` answers backward queries in any way: the honest experiment
asks none. The experiment is built for `O'`. -/
def RDirectCloseAccLoggedHonest (children : ℕ) (hK : children + 1 < 2 ^ 32) (params : List ℕ)
    (seed : List UInt8) (T : V1Tags) : Prop :=
  ∀ (circuits : Slots (LaneStepCircuit Q 64 6 20 21 4)) (B : Block Q 4)
    (Ms : CircuitKind → SideGadget) (lays : Slots (LaneLayoutC 21 (2 ^ 20) 64))
    (words : Slots (List ℕ)) (s : AccShape),
    let R := rScheme children hK params seed circuits B T Ms lays words
    let S := rAccSetup children hK params seed circuits B T Ms lays words params s
    ∀ (claim : R.DirectCloseClaim (rSpot params))
      (p : DirectCloseProof R.types R.shape (SpotOpenings R.steps (rSpot params))),
      claim.proof = some p → R.DirectCloseAccepts (rSpot params) (Duplex.poseidonZ Q) claim →
      (∀ kind, ¬kindIndex kind < s.hosted → p.close.acc kind = none) →
      (∀ kind inst opening, p.close.acc kind = some (inst, opening) →
        inst.root = treeCommit (R.steps kind).acc (Duplex.poseidonZ Q) (R.steps kind).accHeight
          (R.steps kind).coords ((R.steps kind).step.code.encode opening.msg)) →
      ∀ O' : PermQuery (RoK.Block (ZMod Q) 12 4) → RoK.Block (ZMod Q) 12 4,
        (∀ x, O' (Sum.inl x) = Duplex.poseidonZ Q x) →
        ∃ (queries : ℕ) (I : Interaction (PermQuery (RoK.Block (ZMod Q) 12 4))
            (RoK.Block (ZMod Q) 12 4)
            (Option (Option (R.CoinTranscript (rSpot params) (Fq2 Q 2))))),
          Interaction.Restores O' id S.withLog.game S.LogLegal [] queries [] I ∧
            I.QueryBound
              (rCommitQueries children hK params seed circuits B T Ms lays words params
                p.close).length ∧
            Interaction.prob O' I (fun _ res => ∃ b, res = some b ∧ ∃ t, b = some t ∧
              t.close.claim = rRoutedCoinClaim children hK params seed circuits B T Ms lays
                words params t.coins.lists claim ∧
              R.DirectCloseRelaxed (rSpot params) (Duplex.poseidonZ Q) t.coins.lists
                t.close.claim) = 1

theorem rDirectCloseAccLoggedHonest_of (T : V1Tags) :
    RDirectCloseAccLoggedHonest children hK params seed T := by
  intro circuits B Ms lays words s R S claim p proof accepts hosted rooted O' forward
  have held : ∀ p', claim.proof = some p' → p' = p := fun _ eq =>
    Option.some.inj (eq.symm.trans proof)
  have fits : AccClaimFits (rFolds children hK params seed circuits B) Ms lays words
      (rVerifierStep T) (rSystems children hK params seed circuits B T Ms lays words)
      Nat.one_pos 64 s.hosted claim := fun p' eq => by
    obtain rfl := held p' eq
    exact ⟨((R.directCloseAccepts_iff (Duplex.poseidonZ Q) claim).mp accepts).2 _ eq |>.2,
      hosted, rooted⟩
  exact rAccSetup_honest_run children hK params seed circuits B T Ms lays words params s claim
    proof accepts fits O' forward

/-- **The honest experiment past the first refresh is a run with legal positions and 72
restorations that the game accepts**, at `children` children: `RDirectCloseAccLoggedHonest`
with the number of restorations stated. The premises are those of `RDirectCloseAccLoggedHonest`:
a clear claim that `DirectCloseAccepts` accepts on Poseidon2, whose final proof holds an
accumulator of a hosted kind alone, each with root the commitment on Poseidon2 to the codeword
of its opening's message, and an oracle that answers forward queries by Poseidon2.

The experiment asks as many queries as recomputing the accumulators' commitments calls the
permutation, and restores the game 72 times: once for each draw on the game's longest path,
which has 33 rounds of the shared sum-check, 29 of the main one, and ten challenges. So the
composed bound's count `restorations / 2^119` is `72 / 2^119` at the honest run. -/
def RDirectCloseAccLoggedHonestWithin (children : ℕ) (hK : children + 1 < 2 ^ 32) (params : List ℕ)
    (seed : List UInt8) (T : V1Tags) : Prop :=
  ∀ (circuits : Slots (LaneStepCircuit Q 64 6 20 21 4)) (B : Block Q 4)
    (Ms : CircuitKind → SideGadget) (lays : Slots (LaneLayoutC 21 (2 ^ 20) 64))
    (words : Slots (List ℕ)) (s : AccShape),
    let R := rScheme children hK params seed circuits B T Ms lays words
    let S := rAccSetup children hK params seed circuits B T Ms lays words params s
    ∀ (claim : R.DirectCloseClaim (rSpot params))
      (p : DirectCloseProof R.types R.shape (SpotOpenings R.steps (rSpot params))),
      claim.proof = some p → R.DirectCloseAccepts (rSpot params) (Duplex.poseidonZ Q) claim →
      (∀ kind, ¬kindIndex kind < s.hosted → p.close.acc kind = none) →
      (∀ kind inst opening, p.close.acc kind = some (inst, opening) →
        inst.root = treeCommit (R.steps kind).acc (Duplex.poseidonZ Q) (R.steps kind).accHeight
          (R.steps kind).coords ((R.steps kind).step.code.encode opening.msg)) →
      ∀ O' : PermQuery (RoK.Block (ZMod Q) 12 4) → RoK.Block (ZMod Q) 12 4,
        (∀ x, O' (Sum.inl x) = Duplex.poseidonZ Q x) →
        ∃ I : Interaction (PermQuery (RoK.Block (ZMod Q) 12 4))
            (RoK.Block (ZMod Q) 12 4)
            (Option (Option (R.CoinTranscript (rSpot params) (Fq2 Q 2)))),
          Interaction.Restores O' id S.withLog.game S.LogLegal [] 72 [] I ∧
            I.QueryBound
              (rCommitQueries children hK params seed circuits B T Ms lays words params
                p.close).length ∧
            Interaction.prob O' I (fun _ res => ∃ b, res = some b ∧ ∃ t, b = some t ∧
              t.close.claim = rRoutedCoinClaim children hK params seed circuits B T Ms lays
                words params t.coins.lists claim ∧
              R.DirectCloseRelaxed (rSpot params) (Duplex.poseidonZ Q) t.coins.lists
                t.close.claim) = 1

theorem rDirectCloseAccLoggedHonestWithin_of (T : V1Tags) :
    RDirectCloseAccLoggedHonestWithin children hK params seed T := by
  intro circuits B Ms lays words s R S claim p proof accepts hosted rooted O' forward
  have held : ∀ p', claim.proof = some p' → p' = p := fun _ eq =>
    Option.some.inj (eq.symm.trans proof)
  have fits : AccClaimFits (rFolds children hK params seed circuits B) Ms lays words
      (rVerifierStep T) (rSystems children hK params seed circuits B T Ms lays words)
      Nat.one_pos 64 s.hosted claim := fun p' eq => by
    obtain rfl := held p' eq
    exact ⟨((R.directCloseAccepts_iff (Duplex.poseidonZ Q) claim).mp accepts).2 _ eq |>.2,
      hosted, rooted⟩
  exact rAccSetup_honest_run_within children hK params seed circuits B T Ms lays words params s claim
    proof accepts fits O' forward

end Scheme

/-- **The honest experiment past the first refresh is a run with legal positions that the game
accepts, with 9 children**: `RDirectCloseAccLoggedHonest` at the deployed words and tags. The
runs that `V1RDirectCloseAccSetupAnchored` covers are not an empty class. -/
def V1RDirectCloseAccLoggedHonest : Prop :=
  AtDeployed (RDirectCloseAccLoggedHonest 9 nine_children)

theorem v1RDirectCloseAccLoggedHonest : V1RDirectCloseAccLoggedHonest := fun _ _ =>
  rDirectCloseAccLoggedHonest_of 9 nine_children _ _ _

/-- **The same with 10 children.** -/
def V1RDirectCloseAccLoggedHonestTen : Prop :=
  AtDeployed (RDirectCloseAccLoggedHonest 10 ten_children)

theorem v1RDirectCloseAccLoggedHonestTen : V1RDirectCloseAccLoggedHonestTen := fun _ _ =>
  rDirectCloseAccLoggedHonest_of 10 ten_children _ _ _

/-- **The honest experiment past the first refresh is a run with legal positions and 72
restorations that the game accepts, with 9 children**: `RDirectCloseAccLoggedHonestWithin` at
the deployed words and tags. -/
def V1RDirectCloseAccLoggedHonestWithin : Prop :=
  AtDeployed (RDirectCloseAccLoggedHonestWithin 9 nine_children)

theorem v1RDirectCloseAccLoggedHonestWithin : V1RDirectCloseAccLoggedHonestWithin := fun _ _ =>
  rDirectCloseAccLoggedHonestWithin_of 9 nine_children _ _ _

/-- **The same with 10 children.** -/
def V1RDirectCloseAccLoggedHonestWithinTen : Prop :=
  AtDeployed (RDirectCloseAccLoggedHonestWithin 10 ten_children)

theorem v1RDirectCloseAccLoggedHonestWithinTen : V1RDirectCloseAccLoggedHonestWithinTen :=
  fun _ _ => rDirectCloseAccLoggedHonestWithin_of 10 ten_children _ _ _

end ProtogaLattice.Tests.TwoSlotRDirectCloseAccLogged

#audit_axioms ProtogaLattice.Tests.TwoSlotRDirectCloseAccLogged.rAccSetup_honest_run
#audit_axioms ProtogaLattice.Tests.TwoSlotRDirectCloseAccLogged.rDirectCloseAccLoggedHonest_of
#audit_axioms ProtogaLattice.Tests.TwoSlotRDirectCloseAccLogged.v1RDirectCloseAccLoggedHonest
#audit_axioms ProtogaLattice.Tests.TwoSlotRDirectCloseAccLogged.v1RDirectCloseAccLoggedHonestTen
#audit_axioms ProtogaLattice.Compression.Game.Interaction.queryBound_ask
#audit_axioms ProtogaLattice.Compression.Game.Interaction.restores_ask
#audit_axioms ProtogaLattice.Compression.Game.Interaction.prob_ask
#audit_axioms ProtogaLattice.Compression.Game.Interaction.Restores.pad
#audit_axioms ProtogaLattice.Compression.Game.Interaction.exists_restores_of_canEnsure
#audit_axioms ProtogaLattice.Compression.Game.Interaction.exists_honest_run
#audit_axioms ProtogaLattice.RoK.HashTree.SpongeTree.rootM_last_call
#audit_axioms ProtogaLattice.Protocols.HashAccumulation.CompiledStep.rootFixed_commit
#audit_axioms ProtogaLattice.Exec.IVC.LaneTwoSlotIVC.VariantR.DirectCloseCoin.withLog_lossless
#audit_axioms ProtogaLattice.Exec.IVC.LaneTwoSlotIVC.VariantR.DirectCloseCoin.honest_run
#audit_axioms ProtogaLattice.Tests.TwoSlotRDirectCloseAccLogged.rAccSetup_honest_run_within
#audit_axioms ProtogaLattice.Tests.TwoSlotRDirectCloseAccLogged.rDirectCloseAccLoggedHonestWithin_of
#audit_axioms ProtogaLattice.Tests.TwoSlotRDirectCloseAccLogged.v1RDirectCloseAccLoggedHonestWithin
#audit_axioms ProtogaLattice.Tests.TwoSlotRDirectCloseAccLogged.v1RDirectCloseAccLoggedHonestWithinTen
#audit_axioms ProtogaLattice.Compression.Game.DrawsLe.mono
#audit_axioms ProtogaLattice.Compression.Game.DrawsLe.bind
#audit_axioms ProtogaLattice.Compression.Game.Interaction.exists_restores_within
#audit_axioms ProtogaLattice.Compression.Game.Interaction.exists_honest_run_within
#audit_axioms ProtogaLattice.Exec.IVC.DirectFresh.codedSumcheck_drawsLe
#audit_axioms ProtogaLattice.Exec.IVC.DirectFresh.compactMainGame_drawsLe
#audit_axioms ProtogaLattice.Exec.IVC.DirectFresh.sharedGame_drawsLe
#audit_axioms ProtogaLattice.Exec.IVC.LaneTwoSlotIVC.VariantR.DirectCloseCoin.afterFirst_drawsLe
#audit_axioms ProtogaLattice.Exec.IVC.LaneTwoSlotIVC.VariantR.DirectCloseCoin.honest_run_within
