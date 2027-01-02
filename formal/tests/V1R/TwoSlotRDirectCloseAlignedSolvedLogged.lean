import tests.V1R.TwoSlotRDirectCloseAlignedSolvedEvery
import tests.Meta.AxiomAudit

/-!
# Variant R at its sizes: an honest run with legal positions of the game of the register with
every reduction of its message, on an aligned map

Decision record: `paper/decisions/DR-051-final-proof-size-reduction.md`, section 19.

`rAlignedSolved_restores` and the game half of `RAlignedSolvedEveryFor` are about a run with
legal positions of the game of `rAlignedSolved` whose first message carries a list of
permutation queries. Here that class of runs has a member for every claim that the clear
final verifier accepts, as `tests/V1R/TwoSlotRDirectCloseAccLogged.lean` shows for the first
register: the honest prover's, with the queries `rCommitQueries`.

* `rAlignedSolved_honest_run_within`: **the honest experiment is a run with legal positions
  and 72 restorations, and the game accepts it with probability 1.**
* `RAlignedSolvedLoggedHonest`, `rAlignedSolvedLoggedHonest_of`: the same from a claim whose
  final proof holds committed accumulators of the hosted kinds, on a map whose cubes end
  inside the table.
* `V1RDirectCloseAlignedSolvedLoggedHonest`, `V1RDirectCloseAlignedSolvedLoggedHonestTen`: at
  the deployed words and tags and the deployed step circuits, on each of the three maps, with
  9 and 10 children.

What is and is not stated of the accepted transcript is as for the first register. Its clear
claim is the claim with the honest openings at the drawn elements, and it has the relaxed
final predicate there. Nothing is stated of its declared word, which is the word read from
the prover's queries under each root.
-/

namespace ProtogaLattice.Tests.TwoSlotRDirectCloseAlignedSolvedLogged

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
  ProtogaLattice.Tests.TwoSlotRDirectCloseAccHonest
  ProtogaLattice.Tests.TwoSlotRDirectCloseAccEvery
  ProtogaLattice.Tests.TwoSlotRDirectCloseAccLogged
  ProtogaLattice.Tests.TwoSlotRDirectCloseAlignedSolvedEvery
  ProtogaLattice.Tests.TwoSlotRDirectCloseRun ProtogaLattice.Tests.TwoSlotRProverExplicit
  ProtogaLattice.Tests.TwoSlotRIdealTen
  ProtogaLattice.Tests.TwoSlotRDirectCloseCubed
  ProtogaLattice.Tests.TwoSlotRDirectCloseHidden
  ProtogaLattice.Tests.TwoSlotRDirectCloseHiddenCells
  ProtogaLattice.Tests.TwoSlotRCubeCount ProtogaLattice.Tests.TwoSlotRBlockFit
  ProtogaLattice.Tests.TwoSlotRDirectCloseHiddenShared
  ProtogaLattice.Tests.TwoSlotRDirectCloseAligned
  ProtogaLattice.Tests.TwoSlotRDirectCloseAlignedShared
  ProtogaLattice.Tests.TwoSlotRDirectCloseAlignedHonest
  ProtogaLattice.Tests.TwoSlotRDirectCloseAlignedSolved
  ProtogaLattice.Tests.TwoSlotRDirectCloseAlignedSolvedHonest
  ProtogaLattice.Tests.TwoSlotRDirectCloseHiddenSplit
  ProtogaLattice.Tests.TwoSlotRDirectCloseHiddenSolved
  ProtogaLattice.Exec.IVC.DirectFresh ProtogaLattice.Exec.IVC.DirectFresh.SharedLane
  ProtogaLattice.Compression.Game.Interaction ProtogaLattice.Exec.Poseidon2.Pinned
open ProtogaLattice.Params.TwoSlot (limit digitRange)

attribute [local instance] fact_nonSquare_v1 fact_towerNonSquare_v1 fact_five_lt_v1
attribute [local instance high] neZero_64
local notation "Q" => Params.v1Modulus

section Scheme

variable (children : ℕ) (hK : children + 1 < 2 ^ 32) (params : List ℕ) (seed : List UInt8)
  (circuits : Slots (LaneStepCircuit Q 64 6 20 21 4)) (B : Block Q 4) (T : V1Tags)
  (Ms : CircuitKind → SideGadget) (lays : Slots (LaneLayoutC 21 (2 ^ 20) 64))
  (words : Slots (List ℕ)) (tags : List ℕ)

local notation "𝐗" => rSteps children hK params seed circuits B T Ms lays words
local notation "𝐑" => rScheme children hK params seed circuits B T Ms lays words
local notation "𝐆" => rFolds children hK params seed circuits B
local notation "𝐒" => rSystems children hK params seed circuits B T Ms lays words
local notation "𝐙" => rVerifierStep T

/-- **The honest experiment of the game of `rAlignedSolved` is a run with legal positions and
72 restorations, and the game accepts it with probability 1.** Take a claim that the clear
final verifier accepts on Poseidon2 and that fits the shape (`AccClaimFits`), an aligned map
whose cubes end inside the table (`AlignedRoom`), and an oracle `O'` that answers forward
queries by Poseidon2. Some experiment asks the queries `rCommitQueries`, and is a run on `O'`
of the state-restoration experiment of the register's game with the list, with 72
restorations, whose named positions are `LogLegal`. With probability 1 its result is an
accepted transcript whose clear claim is `rRoutedCoinClaim` of the claim at the drawn elements
and has the relaxed final predicate there. The 72 are the draws of the game on its longest
path: 33 rounds of the sum-check in two phases, 29 of the main one, and ten challenges. The
weights are `rAlignedCube` and `rAlignedTowerCube`. -/
theorem rAlignedSolved_honest_run_within (s : AccShape) {fbase tbase : ℕ}
    (bases : AlignedBases s.hosted fbase tbase) (claim : (𝐑).DirectCloseClaim (rSpot tags))
    {p : DirectCloseProof (𝐑).types (𝐑).shape (SpotOpenings (𝐑).steps (rSpot tags))}
    (proof : claim.proof = some p)
    (accepts : (𝐑).DirectCloseAccepts (rSpot tags) (Duplex.poseidonZ Q) claim)
    (fits : AccClaimFits 𝐆 Ms lays words 𝐙 𝐒 Nat.one_pos 64 s.hosted claim)
    (room : AlignedRoom children hK params seed circuits B T Ms lays words tbase)
    (O' : PermQuery (RoK.Block (ZMod Q) 12 4) → RoK.Block (ZMod Q) 12 4)
    (forward : ∀ x, O' (Sum.inl x) = Duplex.poseidonZ Q x) :
    ∃ I : Interaction (PermQuery (RoK.Block (ZMod Q) 12 4))
        (RoK.Block (ZMod Q) 12 4)
        (Option (Option ((𝐑).CoinTranscript (rSpot tags) (Fq2 Q 2)))),
      Interaction.Restores O' id
          (rAlignedSolved children hK params seed circuits B T Ms lays words tags s bases
            (rAlignedCube children hK params seed circuits B T Ms lays words tbase)
            (rAlignedTowerCube children hK params seed circuits B T Ms lays words
              tbase)).withLog.game
          (rAlignedSolved children hK params seed circuits B T Ms lays words tags s bases
            (rAlignedCube children hK params seed circuits B T Ms lays words tbase)
            (rAlignedTowerCube children hK params seed circuits B T Ms lays words
              tbase)).LogLegal []
          72 [] I ∧
        I.QueryBound
          (rCommitQueries children hK params seed circuits B T Ms lays words tags
            p.close).length ∧
        Interaction.prob O' I (fun _ res => ∃ b, res = some b ∧ ∃ t, b = some t ∧
          t.close.claim = rRoutedCoinClaim children hK params seed circuits B T Ms lays words
            tags t.coins.lists claim ∧
          (𝐑).DirectCloseRelaxed (rSpot tags) (Duplex.poseidonZ Q) t.coins.lists
            t.close.claim) = 1 := by
  have honest := hiddenRegister_honest_at_on 𝐆 Ms lays words 𝐙 𝐒 Nat.one_pos
    (rAlignedAccSizes children hK params seed circuits B T Ms lays words s bases)
    (rAlignedHiddenSizes children hK params seed circuits B T Ms lays words s bases)
    (rAlignedTreeSizes bases)
    (rAlignedMap children hK params seed circuits B T Ms lays words s bases room)
    rfl (rCompiled_towerCoords _ _) (by norm_num) (rAcc_leaves_lt T) (rCompiled_accLeaves _ _)
    (fun _ => rfl)
    (fun kind => (rSharedLongest children hK params seed T circuits B Ms lays words kind).le)
    (algebraMap (ZMod Q) RField 2)
    (rCompactField children hK params seed T circuits B Ms lays words).1
    (rCompactField children hK params seed T circuits B Ms lays words).2.2
    (fun kind => (rSharedCubedLongest children hK params seed T circuits B Ms lays words kind).le)
    rAccNodes_injective
    (fun P => (rHiddenLane_inside children hK params seed circuits B T Ms lays words P).1.le.trans
      (rHiddenLane_inside children hK params seed circuits B T Ms lays words P).2)
    (fun V => by
      refine le_of_le_of_eq ?_ (rHiddenLane_rows children hK params seed circuits B T Ms lays
        words (accPublic 𝐆 Ms lays words 𝐙 𝐒 Nat.one_pos 134 (rSpot tags) (rSpot_queries tags) V))
      change List.length (_ ++ _) ≤ _
      rw [List.length_append]
      exact Nat.add_le_add_left (accRows_length 𝐆 Ms lays words 𝐙 𝐒 Nat.one_pos 64 134
        (rSpot tags) (rSpot_queries tags) _ _ _ V) _)
    (by norm_num)
    (by
      have slots := bases.slots
      norm_num at slots ⊢
      omega)
    (rSharedTerms children hK params seed T circuits B Ms lays words)
    (Duplex.poseidonZ Q) (.of rfl) claim proof accepts fits
  refine DirectCloseCoin.Solved.honest_run_within
    (D := rAlignedSolved children hK params seed circuits B T Ms lays words tags s bases
      (rAlignedCube children hK params seed circuits B T Ms lays words tbase)
      (rAlignedTowerCube children hK params seed circuits B T Ms lays words tbase))
    (rAlignedSolved_lossless children hK params seed circuits B T Ms lays words tags s bases _ _)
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
  · obtain ⟨m, each⟩ := honest ((𝐑).placesAt (rSpot tags) x.lists) point
    refine ⟨m, fun batch => ⟨DirectCloseCoin.Sided.moved_clears
        ((hiddenSolved_clears _ _ _ _ _ _ _ _ _ _ _ _ _ _ _ _ _ _ _ _ _ _ _ s.le _ _ point m
          batch).mpr (each batch).1),
      DirectCloseCoin.Sided.moved_starts (each batch).2.1, (each batch).2.2.1, ?_⟩⟩
    exact (each batch).2.2.1.symm ▸ coinClaim_relaxed 𝐆 Ms lays words 𝐙 𝐒 Nat.one_pos
      (rCompiled_accLeaves _ _) (fun _ => rfl) _ claim accepts
      (fun p' held => (fits p' held).2.2) x.lists

/-- **The honest experiment of the game of `rAlignedSolved` is a run with legal positions and
72 restorations that the game accepts**, at a shape and an aligned map whose cubes end inside
the table. Take a clear claim with a final proof `p` that the clear final verifier
`DirectCloseAccepts` accepts on Poseidon2, whose final proof holds an accumulator of a hosted
kind alone, each with root the commitment on Poseidon2 to the codeword of its opening's
message. Take an oracle `O'` for forward and backward queries that answers forward queries by
Poseidon2.

Then some experiment `I`, of as many queries as recomputing the accumulators' commitments
calls the permutation, is a run on `O'` of the state-restoration experiment of the register's
game with the list, with 72 restorations, whose named positions are `LogLegal`: its first
message carries the list of those calls with their answers, and each accumulator's root is
fixed on it (`RootFixed`). With probability 1 over the coins its result is an accepted
transcript whose clear claim is `rRoutedCoinClaim` of the claim at the drawn elements and has
the relaxed final predicate there on Poseidon2.

So the hypothesis of `rAlignedSolved_restores` holds of the honest prover, and the count
`restorations / 2^119` is `72 / 2^119` at the honest run. The statement says nothing of the
accepted transcript's declared word. `O'` answers backward queries in any way: the honest
experiment asks none. The experiment is built for `O'`. -/
def RAlignedSolvedLoggedHonest (s : AccShape) {fbase tbase : ℕ}
    (bases : AlignedBases s.hosted fbase tbase) : Prop :=
  let R := rScheme children hK params seed circuits B T Ms lays words
  let D := rAlignedSolved children hK params seed circuits B T Ms lays words params s bases
    (rAlignedCube children hK params seed circuits B T Ms lays words tbase)
    (rAlignedTowerCube children hK params seed circuits B T Ms lays words tbase)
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
        Interaction.Restores O' id D.withLog.game D.LogLegal [] 72 [] I ∧
          I.QueryBound
            (rCommitQueries children hK params seed circuits B T Ms lays words params
              p.close).length ∧
          Interaction.prob O' I (fun _ res => ∃ b, res = some b ∧ ∃ t, b = some t ∧
            t.close.claim = rRoutedCoinClaim children hK params seed circuits B T Ms lays
              words params t.coins.lists claim ∧
            R.DirectCloseRelaxed (rSpot params) (Duplex.poseidonZ Q) t.coins.lists
              t.close.claim) = 1

theorem rAlignedSolvedLoggedHonest_of (s : AccShape) {fbase tbase : ℕ}
    (bases : AlignedBases s.hosted fbase tbase)
    (room : AlignedRoom children hK params seed circuits B T Ms lays words tbase) :
    RAlignedSolvedLoggedHonest children hK params seed circuits B T Ms lays words s bases := by
  intro claim p proof accepts hosted rooted O' forward
  have held : ∀ p', claim.proof = some p' → p' = p := fun _ eq =>
    Option.some.inj (eq.symm.trans proof)
  have fits : AccClaimFits (rFolds children hK params seed circuits B) Ms lays words
      (rVerifierStep T) (rSystems children hK params seed circuits B T Ms lays words)
      Nat.one_pos 64 s.hosted claim := fun p' eq => by
    obtain rfl := held p' eq
    exact ⟨(((𝐑).directCloseAccepts_iff (Duplex.poseidonZ Q) claim).mp accepts).2 _ eq |>.2,
      hosted, rooted⟩
  exact rAlignedSolved_honest_run_within children hK params seed circuits B T Ms lays words
    params s bases claim proof accepts fits room O' forward

end Scheme

/-- The statement of `V1RDirectCloseAlignedSolvedLoggedHonest` on one map, at a parameter
list, a seed and any five tags: the map's bases `fbase` and `tbase` for the shapes that
`hosts` allows, and the bound `rowBound` on the block's rows whose seventh form is written. -/
def V1RAlignedSolvedLoggedHonestAt (fbase tbase rowBound : ℕ) (hosts : AccShape → Prop)
    (bases : ∀ s, hosts s → AlignedBases s.hosted fbase tbase) (params : List ℕ)
    (seed : List UInt8) (T : V1Tags) : Prop :=
  ∀ (circuits : Slots (LaneStepCircuit Q 64 6 20 21 4)) (B : Block Q 4)
    (lays : Slots (LaneLayoutC 21 (2 ^ 20) 64)) (words : Slots (List ℕ)),
    seventhRows B.rows ≤ rowBound → ∀ (s : AccShape) (host : hosts s),
      RAlignedSolvedLoggedHonest 9 nine_children params seed circuits B T
        (rSideGadgets 9 params seed circuits B T) lays words s (bases s host)

theorem v1RAlignedSolvedLoggedHonestAt (fbase tbase rowBound : ℕ)
    (hosts : AccShape → Prop) (bases : ∀ s, hosts s → AlignedBases s.hosted fbase tbase)
    (fits : tbase + 2 ^ 19 + (103974891 + 69 * rowBound) ≤ 2 ^ 29) (params : List ℕ)
    (seed : List UInt8) (T : V1Tags) :
    V1RAlignedSolvedLoggedHonestAt fbase tbase rowBound hosts bases params seed T :=
  fun circuits B lays words block s host =>
    rAlignedSolvedLoggedHonest_of 9 nine_children params seed circuits B T _ lays words s
      (bases s host) (by
        have cells :=
          rAlignedCells_nine params seed circuits B T lays words tbase rowBound block fits
        unfold rHiddenBaseCubes rHiddenLightTowers rHiddenRefreshTowers at cells
        rw [ite_eq_left (by norm_num), ite_eq_left (by norm_num)] at cells
        exact cells)

/-- The statement of `V1RDirectCloseAlignedSolvedLoggedHonestTen` on one map, at a parameter
list, a seed and any five tags: the map's bases `fbase` and `tbase` for the shapes that
`hosts` allows, and the bound `rowBound` on the block's rows whose seventh form is written. -/
def V1RAlignedSolvedLoggedHonestTenAt (fbase tbase rowBound : ℕ) (hosts : AccShape → Prop)
    (bases : ∀ s, hosts s → AlignedBases s.hosted fbase tbase) (params : List ℕ)
    (seed : List UInt8) (T : V1Tags) : Prop :=
  ∀ (circuits : Slots (LaneStepCircuit Q 64 6 20 21 4)) (B : Block Q 4)
    (lays : Slots (LaneLayoutC 21 (2 ^ 20) 64)) (words : Slots (List ℕ)),
    seventhRows B.rows ≤ rowBound → ∀ (s : AccShape) (host : hosts s),
      RAlignedSolvedLoggedHonest 10 ten_children params seed circuits B T
        (rSideGadgets 10 params seed circuits B T) lays words s (bases s host)

theorem v1RAlignedSolvedLoggedHonestTenAt (fbase tbase rowBound : ℕ)
    (hosts : AccShape → Prop) (bases : ∀ s, hosts s → AlignedBases s.hosted fbase tbase)
    (fits : tbase + 2 ^ 19 + (105257739 + 69 * rowBound) ≤ 2 ^ 29) (params : List ℕ)
    (seed : List UInt8) (T : V1Tags) :
    V1RAlignedSolvedLoggedHonestTenAt fbase tbase rowBound hosts bases params seed T :=
  fun circuits B lays words block s host =>
    rAlignedSolvedLoggedHonest_of 10 ten_children params seed circuits B T _ lays words s
      (bases s host) (by
        have cells :=
          rAlignedCells_ten params seed circuits B T lays words tbase rowBound block fits
        unfold rHiddenBaseCubes rHiddenLightTowers rHiddenRefreshTowers at cells
        rw [ite_eq_left (by norm_num), ite_eq_left (by norm_num)] at cells
        exact cells)

/-- **The honest experiment is a run with legal positions of the game of `rAlignedSolved` that
the game accepts, on each aligned map, with 9 children**: `RAlignedSolvedLoggedHonest` at the
deployed words and tags and the deployed step circuits' side gadgets, with the weights
`rAlignedCube` and `rAlignedTowerCube`,

* on the map with one aligned block of `2^26` cells from `160 · 2^21`, at every shape, for a
  block with at most 430,703 rows whose seventh form is written;
* on the map with two aligned blocks of `2^25` cells from `144 · 2^21`, at every shape, for
  at most 916,999 such rows;
* on the map with one aligned block of `2^25` cells from `144 · 2^21`, at a shape with one
  accumulator, for at most 1,403,295 such rows. -/
def V1RDirectCloseAlignedSolvedLoggedHonest : Prop :=
  AtDeployed (V1RAlignedSolvedLoggedHonestAt (160 * 2 ^ 21) (192 * 2 ^ 21) 430703
      (fun _ => True) fun s _ => bothBlockBases s) ∧
    AtDeployed (V1RAlignedSolvedLoggedHonestAt (144 * 2 ^ 21) (176 * 2 ^ 21) 916999
      (fun _ => True) fun s _ => bothTablesBases s) ∧
    AtDeployed (V1RAlignedSolvedLoggedHonestAt (144 * 2 ^ 21) (160 * 2 ^ 21) 1403295
      (fun s => s.hosted ≤ 1) oneBlockBases)

theorem v1RDirectCloseAlignedSolvedLoggedHonest : V1RDirectCloseAlignedSolvedLoggedHonest :=
  ⟨fun _ _ => v1RAlignedSolvedLoggedHonestAt _ _ _ _ _ aligned_bounds.1 _ _ _,
    fun _ _ => v1RAlignedSolvedLoggedHonestAt _ _ _ _ _ aligned_bounds.2.2.2.2.1 _ _ _,
    fun _ _ => v1RAlignedSolvedLoggedHonestAt _ _ _ _ _ aligned_bounds.2.2.2.2.2.2.2.2.1 _ _ _⟩

/-- **The same with 10 children**, for a block with at most 412,111, 898,407 and 1,384,703
rows whose seventh form is written. -/
def V1RDirectCloseAlignedSolvedLoggedHonestTen : Prop :=
  AtDeployed (V1RAlignedSolvedLoggedHonestTenAt (160 * 2 ^ 21) (192 * 2 ^ 21) 412111
      (fun _ => True) fun s _ => bothBlockBases s) ∧
    AtDeployed (V1RAlignedSolvedLoggedHonestTenAt (144 * 2 ^ 21) (176 * 2 ^ 21) 898407
      (fun _ => True) fun s _ => bothTablesBases s) ∧
    AtDeployed (V1RAlignedSolvedLoggedHonestTenAt (144 * 2 ^ 21) (160 * 2 ^ 21) 1384703
      (fun s => s.hosted ≤ 1) oneBlockBases)

theorem v1RDirectCloseAlignedSolvedLoggedHonestTen :
    V1RDirectCloseAlignedSolvedLoggedHonestTen :=
  ⟨fun _ _ => v1RAlignedSolvedLoggedHonestTenAt _ _ _ _ _ aligned_bounds.2.2.1 _ _ _,
    fun _ _ => v1RAlignedSolvedLoggedHonestTenAt _ _ _ _ _ aligned_bounds.2.2.2.2.2.2.1 _ _ _,
    fun _ _ => v1RAlignedSolvedLoggedHonestTenAt _ _ _ _ _
      aligned_bounds.2.2.2.2.2.2.2.2.2.2.1 _ _ _⟩

end ProtogaLattice.Tests.TwoSlotRDirectCloseAlignedSolvedLogged

#audit_axioms ProtogaLattice.Tests.TwoSlotRDirectCloseAlignedSolvedLogged.rAlignedSolved_honest_run_within
#audit_axioms ProtogaLattice.Tests.TwoSlotRDirectCloseAlignedSolvedLogged.rAlignedSolvedLoggedHonest_of
#audit_axioms ProtogaLattice.Tests.TwoSlotRDirectCloseAlignedSolvedLogged.v1RAlignedSolvedLoggedHonestAt
#audit_axioms ProtogaLattice.Tests.TwoSlotRDirectCloseAlignedSolvedLogged.v1RAlignedSolvedLoggedHonestTenAt
#audit_axioms ProtogaLattice.Tests.TwoSlotRDirectCloseAlignedSolvedLogged.v1RDirectCloseAlignedSolvedLoggedHonest
#audit_axioms ProtogaLattice.Tests.TwoSlotRDirectCloseAlignedSolvedLogged.v1RDirectCloseAlignedSolvedLoggedHonestTen
