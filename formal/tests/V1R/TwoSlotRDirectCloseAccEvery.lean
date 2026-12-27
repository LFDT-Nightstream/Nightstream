import ProtogaLattice.Proofs.IVC.Scheme.TwoSlotRDirectCloseCoinEvery
import ProtogaLattice.Proofs.Transcript.FiatShamir.PermutationBlocks
import tests.V1R.TwoSlotRDirectCloseAccSetup
import tests.Meta.AxiomAudit

/-!
# Variant R at its sizes: every prover past the first refresh, and the one term on Poseidon2

Decision record: `paper/decisions/DR-045-direct-close-compression.md`, section 12.

`tests/V1R/TwoSlotRDirectCloseAccSetup.lean` has the two halves of the bound for the setup
past the first refresh in two places: the game half for a run with legal positions at every
side gadget and block, and the extraction half at the ideal step circuits and a bounded
block. Here they are stated for one experiment at one instance, for every state-restoration
prover of the game without the list, on Poseidon2 as a permutation
(`Poseidon2.Pinned.fieldPermutation`, whose forward map is `Duplex.poseidonZ`).

* `RDirectCloseAccEveryFor`, `rDirectCloseAccEvery_of`: **both halves for the lift of any
  prover**, at layouts whose step circuits are sound.
* `V1RDirectCloseAccEvery`, `V1RDirectCloseAccEveryTen`: at the deployed words and tags and
  the ideal step circuits, with 9 and 10 children.

The one term. On Poseidon2 the lift of the prover has `CoinExtractionFails` with probability
at most `restorations / 2^119` plus the probability, on Poseidon2, of
`AnchoredExtractionFails` for that same experiment. Over a uniform permutation the same
experiment has the same event with probability at most `rCoinError`, below `2^−54`. The step
between them, bounding the term on Poseidon2 by its share over a uniform permutation, is not
proved, and for a fixed permutation it does not hold for every experiment: an experiment can
have a collision of that permutation built in. Nothing else in the statement is unproved.

The events are the lift's. The extractor reads the prover's queries with the root queries
that the lift inserts, at most `2 · (restorations + 1)` of them. The prover is accepted with
valid certificates at most as often as its lift (`CoinCertified`). The step circuits are the
ideal ones, and the event is not a bound on accepting a false statement.
-/

namespace ProtogaLattice.Tests.TwoSlotRDirectCloseAccEvery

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
  ProtogaLattice.Compression.Game.Interaction ProtogaLattice.Exec.Poseidon2.Pinned

attribute [local instance] fact_nonSquare_v1 fact_towerNonSquare_v1 fact_five_lt_v1
attribute [local instance high] neZero_64
local notation "Q" => Params.v1Modulus

section Scheme

variable (children : ℕ) (hK : children + 1 < 2 ^ 32) (params : List ℕ) (seed : List UInt8)
  (circuits : Slots (LaneStepCircuit Q 64 6 20 21 4)) (B : Block Q 4) (T : V1Tags)
  (Ms : CircuitKind → SideGadget) (lays : Slots (LaneLayoutC 21 (2 ^ 20) 64))
  (words : Slots (List ℕ))

local notation "𝐑" => rScheme children hK params seed circuits B T Ms lays words

/-- **Both halves of the bound past the first refresh, for the lift of any prover, with the one
term on Poseidon2.** For variant R at its sizes with 134 positions a kind, the layouts `L`, a
shape, and the setup `rAccSetup`: take any state-restoration prover of the game without the
list, with at most `m` queries and `n` restorations, `m + 2 · (n + 1) ≤ 2^64`, and a bound of
at most `2^49` exported certificates a kind. Its lift `I` asks at most `m + 2 · (n + 1)`
queries, is on every oracle a run with `LogLegal` positions of the game with the list, and:

* **The prover and its lift.** On Poseidon2 the game accepts the prover with valid
  certificates (`CoinCertified`) at most as often as it accepts `I` with them.
* **The game half, on Poseidon2.** `I` has `CoinExtractionFails` with probability at most
  `n / 2^119` plus the probability of `AnchoredExtractionFails` for `I` on Poseidon2.
* **The extraction half, over a uniform permutation.** The same `I` has the same event
  `AnchoredExtractionFails` with probability at most `rCoinError` at `m + 2 · (n + 1)` queries
  plus the ideal verifier's, and `rCoinError` there is below `2^−54`.

The probability of `AnchoredExtractionFails` for `I` on Poseidon2 is the one quantity that
nothing here bounds. Poseidon2 is `Poseidon2.Pinned.fieldPermutation`, queried forwards and
backwards. -/
def RDirectCloseAccEveryFor {children : ℕ} {hK : children + 1 < 2 ^ 32}
    {params : List ℕ} {seed : List UInt8} {circuits : Slots (LaneStepCircuit Q 64 6 20 21 4)}
    {B : Block Q 4} {T : V1Tags} {Ms : CircuitKind → SideGadget}
    {lays : Slots (LaneLayoutC 21 (2 ^ 20) 64)} {words : Slots (List ℕ)}
    (L : ∀ kind, (rScheme children hK params seed circuits B T Ms lays words).Layout kind)
    (s : AccShape) : Prop :=
  let R := rScheme children hK params seed circuits B T Ms lays words
  let S := rAccSetup children hK params seed circuits B T Ms lays words params s
  ∀ (α : Type) (claimOf : α → R.DirectCloseIdealClaim (rSpot params))
    (prover : Restorer (PermQuery (RoK.Block (ZMod Q) 12 4)) (RoK.Block (ZMod Q) 12 4)
      S.game α) (m n : ℕ),
    prover.Asks m → prover.Rounds n → m + 2 * (n + 1) ≤ 2 ^ 64 →
    ∀ bound : CircuitKind → ℕ, (∀ kind, bound kind ≤ 2 ^ 49) →
      ((S.lift prover).erase []).QueryBound (m + 2 * (n + 1)) ∧
      (∀ O' : PermQuery (RoK.Block (ZMod Q) 12 4) → RoK.Block (ZMod Q) 12 4,
        Restores O' Prod.snd S.withLog.game S.LogLegal [] n [] ((S.lift prover).erase [])) ∧
      prob (PermQuery.answer fieldPermutation) (prover.erase [])
          (fun _ y => R.CoinCertified (rSpot params) bound Prod.snd (claimOf ∘ Prod.fst)
            fieldPermutation y) ≤
        prob (PermQuery.answer fieldPermutation) ((S.lift prover).erase [])
          (fun _ y => R.CoinCertified (rSpot params) bound Prod.snd (claimOf ∘ Prod.fst)
            fieldPermutation y) ∧
      prob (PermQuery.answer fieldPermutation) ((S.lift prover).erase [])
          (R.CoinExtractionFails L rStepCode (rStepCorrector RField) bound Prod.snd
            (claimOf ∘ Prod.fst) fieldPermutation) ≤
        n * (1 / 2 ^ 119) +
          prob (PermQuery.answer fieldPermutation) ((S.lift prover).erase [])
            (R.AnchoredExtractionFails L rStepCode (rStepCorrector RField) bound Prod.snd
              (claimOf ∘ Prod.fst) fieldPermutation) ∧
      share (fun σ : Perm (RoK.Block (ZMod Q) 12 4) => PermQuery.answer σ)
          ((S.lift prover).erase [])
          (R.AnchoredExtractionFails L rStepCode (rStepCorrector RField) bound Prod.snd
            (claimOf ∘ Prod.fst)) ≤
        ((rCoinError (bound .light) (bound .refresh)
          (m + 2 * (n + 1) + rCoinCalls 134 (bound .light) (bound .refresh)) : ℚ) : ℝ) ∧
      rCoinError (bound .light) (bound .refresh)
        (m + 2 * (n + 1) + rCoinCalls 134 (bound .light) (bound .refresh)) < 1 / 2 ^ 54

theorem rDirectCloseAccEvery_of (L : ∀ kind, (𝐑).Layout kind)
    (sound : ∀ kind, (𝐑).StepSound kind (L kind) fun _ _ => True)
    (ranged : ∀ kind, (𝐑).StepRanged kind (L kind)) (s : AccShape) :
    RDirectCloseAccEveryFor L s := by
  intro α claimOf prover m n asks rounds hn bound hb
  let S := rAccSetup children hK params seed circuits B T Ms lays words params s
  have hval : ∀ kind, Function.Injective ((𝐑).steps kind).val := fun _ => ZMod.val_injective Q
  have hlt : ∀ kind x, ((𝐑).steps kind).val x < Fintype.card (ZMod Q) := fun _ x => by
    rw [card_v1Field]
    exact ZMod.val_lt x
  have har : ∀ kind, ((𝐑).steps kind).acc.digest ≤ 12 := fun _ => by
    change 4 ≤ 12
    norm_num
  have hary : ∀ kind, 0 < ((𝐑).steps kind).acc.arity := fun _ => by
    change 0 < 3
    norm_num
  have fits := rAccSetup_fits children hK params seed circuits B T Ms lays words s
  have binds : S.BindsOn fieldPermutation := S.binds
  have preserved := S.lift_preserves har hary asks rounds
  have extraction := rDirectCloseAnchoredExtraction_of children hK params seed circuits B T Ms
    lays words params L sound ranged _ Prod.snd (claimOf ∘ Prod.fst) (m + 2 * (n + 1)) hn bound
    hb
  exact ⟨preserved.2.2.1, fun O' => (preserved.2.2.2 O').1,
    S.lift_certified (PermQuery.answer fieldPermutation) bound claimOf fieldPermutation prover,
    DirectCloseCoin.lifted_extraction_at bound S binds fits hval hlt har hary claimOf rounds,
    extraction.1 _ preserved.2.2.1, extraction.2⟩

end Scheme

/-- The statement of `V1RDirectCloseAccEvery` at a parameter list, a seed and any five tags. -/
def V1RDirectCloseAccEveryAt (params : List ℕ) (seed : List UInt8) (T : V1Tags) : Prop :=
  ∀ (circuits : Slots (LaneStepCircuit Q 64 6 20 21 4))
    (B : Block Q 4) (lays : Slots (LaneLayoutC 21 (2 ^ 20) 64))
    (words : Slots (List ℕ)) (s : AccShape), 314309 + B.rows.length ≤ 2 ^ 26 →
    RDirectCloseAccEveryFor
      (rIdealLayout 9 nine_children params seed circuits B T lays words) s

theorem v1RDirectCloseAccEveryAt (params : List ℕ) (seed : List UInt8) (T : V1Tags) :
    V1RDirectCloseAccEveryAt params seed T := fun circuits B lays words s _ =>
  rDirectCloseAccEvery_of 9 nine_children params seed circuits B T _ lays words _
    (fun kind => rIdealStep_sound 9 nine_children params seed circuits B T lays words
      (rIdeal_refresh params seed circuits B T).2 (by norm_num) (by omega) kind)
    (rIdealStep_ranged 9 nine_children params seed circuits B T lays words) s

/-- **Every prover past the first refresh, with the one term on Poseidon2, with 9 children.**
At the deployed words and tags, the ideal step circuits of `V1RDirectCloseSound`, the setup
`rAccSetup` at those circuits' side gadgets, and a block whose rows from row 314,309 end
within `2^26`: `RDirectCloseAccEveryFor` at the ideal layouts.

Both halves are about one experiment at one instance: the lift of any state-restoration
prover of the game without the list. On Poseidon2, `CoinExtractionFails` has probability at
most `restorations / 2^119` plus that of `AnchoredExtractionFails`. Over a uniform
permutation, `AnchoredExtractionFails` for the same experiment has probability at most
`rCoinError`, below `2^−54`. The one quantity not bounded is the probability of
`AnchoredExtractionFails` for the lift on Poseidon2. The step circuits are the ideal ones,
and the event is not a bound on accepting a false statement. -/
def V1RDirectCloseAccEvery : Prop :=
  AtDeployed V1RDirectCloseAccEveryAt

theorem v1RDirectCloseAccEvery : V1RDirectCloseAccEvery := fun _ _ =>
  v1RDirectCloseAccEveryAt _ _ _

/-- The statement of `V1RDirectCloseAccEveryTen` at a parameter list, a seed and any five
tags. -/
def V1RDirectCloseAccEveryTenAt (params : List ℕ) (seed : List UInt8) (T : V1Tags) : Prop :=
  ∀ (circuits : Slots (LaneStepCircuit Q 64 6 20 21 4))
    (B : Block Q 4) (lays : Slots (LaneLayoutC 21 (2 ^ 20) 64))
    (words : Slots (List ℕ)) (s : AccShape), 332901 + B.rows.length ≤ 2 ^ 26 →
    RDirectCloseAccEveryFor
      (rIdealLayout 10 ten_children params seed circuits B T lays words) s

theorem v1RDirectCloseAccEveryTenAt (params : List ℕ) (seed : List UInt8) (T : V1Tags) :
    V1RDirectCloseAccEveryTenAt params seed T := fun circuits B lays words s _ =>
  rDirectCloseAccEvery_of 10 ten_children params seed circuits B T _ lays words _
    (fun kind => rIdealStep_sound 10 ten_children params seed circuits B T lays words
      (TwoSlotRIdealTen.rIdeal_refresh_ten params seed circuits B T).2 (by norm_num)
      (by omega) kind)
    (rIdealStep_ranged 10 ten_children params seed circuits B T lays words) s

/-- **The same with 10 children**, for a block whose rows from row 332,901 end within
`2^26`. -/
def V1RDirectCloseAccEveryTen : Prop :=
  AtDeployed V1RDirectCloseAccEveryTenAt

theorem v1RDirectCloseAccEveryTen : V1RDirectCloseAccEveryTen := fun _ _ =>
  v1RDirectCloseAccEveryTenAt _ _ _

end ProtogaLattice.Tests.TwoSlotRDirectCloseAccEvery

#audit_axioms ProtogaLattice.Tests.TwoSlotRDirectCloseAccEvery.rDirectCloseAccEvery_of
#audit_axioms ProtogaLattice.Tests.TwoSlotRDirectCloseAccEvery.v1RDirectCloseAccEveryAt
#audit_axioms ProtogaLattice.Tests.TwoSlotRDirectCloseAccEvery.v1RDirectCloseAccEvery
#audit_axioms ProtogaLattice.Tests.TwoSlotRDirectCloseAccEvery.v1RDirectCloseAccEveryTenAt
#audit_axioms ProtogaLattice.Tests.TwoSlotRDirectCloseAccEvery.v1RDirectCloseAccEveryTen
#audit_axioms ProtogaLattice.Compression.Game.Pos.node_map
#audit_axioms ProtogaLattice.Compression.Game.Pos.node_mapTo
#audit_axioms ProtogaLattice.Compression.Game.Restorer.asks_ask
#audit_axioms ProtogaLattice.Compression.Game.Restorer.asks_erase
#audit_axioms ProtogaLattice.Compression.Game.Restorer.asks_restoreAs
#audit_axioms ProtogaLattice.Compression.Game.Restorer.Asks.mono
#audit_axioms ProtogaLattice.Compression.Game.Restorer.erase_restoreAs
#audit_axioms ProtogaLattice.Compression.Game.Restorer.legalOn_ask
#audit_axioms ProtogaLattice.Compression.Game.Restorer.legalOn_true
#audit_axioms ProtogaLattice.Compression.Game.Restorer.plays
#audit_axioms ProtogaLattice.Compression.Game.Restorer.prob_done_le
#audit_axioms ProtogaLattice.Compression.Game.Restorer.prob_erase_ask
#audit_axioms ProtogaLattice.Compression.Game.Restorer.restores
#audit_axioms ProtogaLattice.Compression.Game.Restorer.restores_into
#audit_axioms ProtogaLattice.Compression.Game.Restorer.rounds_ask
#audit_axioms ProtogaLattice.Compression.Game.Restorer.rounds_restoreAs
#audit_axioms ProtogaLattice.Compression.Game.walk_map
#audit_axioms ProtogaLattice.Compression.Game.walk_mapTo
#audit_axioms ProtogaLattice.Exec.IVC.DirectFresh.compactMainGame_free
#audit_axioms ProtogaLattice.Exec.IVC.DirectFresh.compactMainGame_not_opens
#audit_axioms ProtogaLattice.Exec.IVC.DirectFresh.free_codedSumcheck_bind
#audit_axioms ProtogaLattice.Exec.IVC.DirectFresh.not_opens_draw_codedSumcheck
#audit_axioms ProtogaLattice.Exec.IVC.DirectFresh.not_opens_recv_codedSumcheck
#audit_axioms ProtogaLattice.Exec.IVC.DirectFresh.sharedGame_free
#audit_axioms ProtogaLattice.Exec.IVC.DirectFresh.sharedGame_not_opens
#audit_axioms ProtogaLattice.Exec.IVC.DirectFresh.sharedGame_not_opens_move
#audit_axioms ProtogaLattice.Exec.IVC.LaneTwoSlotIVC.VariantR.coin_certified_knowledge_every
#audit_axioms ProtogaLattice.Exec.IVC.LaneTwoSlotIVC.VariantR.coin_composed_knowledge_every
#audit_axioms ProtogaLattice.Exec.IVC.LaneTwoSlotIVC.VariantR.coin_composed_knowledge_real_every
#audit_axioms ProtogaLattice.Exec.IVC.LaneTwoSlotIVC.VariantR.coinCertified_iff
#audit_axioms ProtogaLattice.Exec.IVC.LaneTwoSlotIVC.VariantR.DirectCloseCoin.afterFirst_eq
#audit_axioms ProtogaLattice.Exec.IVC.LaneTwoSlotIVC.VariantR.DirectCloseCoin.afterFirst_opens
#audit_axioms ProtogaLattice.Exec.IVC.LaneTwoSlotIVC.VariantR.DirectCloseCoin.afterSpot_ends
#audit_axioms ProtogaLattice.Exec.IVC.LaneTwoSlotIVC.VariantR.DirectCloseCoin.afterSpot_free
#audit_axioms ProtogaLattice.Exec.IVC.LaneTwoSlotIVC.VariantR.DirectCloseCoin.argument_avoids_on
#audit_axioms ProtogaLattice.Exec.IVC.LaneTwoSlotIVC.VariantR.DirectCloseCoin.composed_certified_every
#audit_axioms ProtogaLattice.Exec.IVC.LaneTwoSlotIVC.VariantR.DirectCloseCoin.composed_extraction_every
#audit_axioms ProtogaLattice.Exec.IVC.LaneTwoSlotIVC.VariantR.DirectCloseCoin.Corresponds.cons
#audit_axioms ProtogaLattice.Exec.IVC.LaneTwoSlotIVC.VariantR.DirectCloseCoin.Corresponds.grow
#audit_axioms ProtogaLattice.Exec.IVC.LaneTwoSlotIVC.VariantR.DirectCloseCoin.every_prover_at
#audit_axioms ProtogaLattice.Exec.IVC.LaneTwoSlotIVC.VariantR.DirectCloseCoin.every_run_at
#audit_axioms ProtogaLattice.Exec.IVC.LaneTwoSlotIVC.VariantR.DirectCloseCoin.extraction_at_on
#audit_axioms ProtogaLattice.Exec.IVC.LaneTwoSlotIVC.VariantR.DirectCloseCoin.firstOf_liftPos
#audit_axioms ProtogaLattice.Exec.IVC.LaneTwoSlotIVC.VariantR.DirectCloseCoin.game_avoids_on
#audit_axioms ProtogaLattice.Exec.IVC.LaneTwoSlotIVC.VariantR.DirectCloseCoin.length_rootTouches
#audit_axioms ProtogaLattice.Exec.IVC.LaneTwoSlotIVC.VariantR.DirectCloseCoin.lift_asks
#audit_axioms ProtogaLattice.Exec.IVC.LaneTwoSlotIVC.VariantR.DirectCloseCoin.lift_certified
#audit_axioms ProtogaLattice.Exec.IVC.LaneTwoSlotIVC.VariantR.DirectCloseCoin.lift_le
#audit_axioms ProtogaLattice.Exec.IVC.LaneTwoSlotIVC.VariantR.DirectCloseCoin.lift_preserves
#audit_axioms ProtogaLattice.Exec.IVC.LaneTwoSlotIVC.VariantR.DirectCloseCoin.lift_restores
#audit_axioms ProtogaLattice.Exec.IVC.LaneTwoSlotIVC.VariantR.DirectCloseCoin.lift_rounds
#audit_axioms ProtogaLattice.Exec.IVC.LaneTwoSlotIVC.VariantR.DirectCloseCoin.lifted_extraction_at
#audit_axioms ProtogaLattice.Exec.IVC.LaneTwoSlotIVC.VariantR.DirectCloseCoin.liftFrom_asks
#audit_axioms ProtogaLattice.Exec.IVC.LaneTwoSlotIVC.VariantR.DirectCloseCoin.liftFrom_le
#audit_axioms ProtogaLattice.Exec.IVC.LaneTwoSlotIVC.VariantR.DirectCloseCoin.liftFrom_legalOn
#audit_axioms ProtogaLattice.Exec.IVC.LaneTwoSlotIVC.VariantR.DirectCloseCoin.liftFrom_rounds
#audit_axioms ProtogaLattice.Exec.IVC.LaneTwoSlotIVC.VariantR.DirectCloseCoin.liftRestore_asks
#audit_axioms ProtogaLattice.Exec.IVC.LaneTwoSlotIVC.VariantR.DirectCloseCoin.liftRestore_le
#audit_axioms ProtogaLattice.Exec.IVC.LaneTwoSlotIVC.VariantR.DirectCloseCoin.liftRestore_legalOn
#audit_axioms ProtogaLattice.Exec.IVC.LaneTwoSlotIVC.VariantR.DirectCloseCoin.liftRestore_rounds
#audit_axioms ProtogaLattice.Exec.IVC.LaneTwoSlotIVC.VariantR.DirectCloseCoin.logLegal_liftPos
#audit_axioms ProtogaLattice.Exec.IVC.LaneTwoSlotIVC.VariantR.DirectCloseCoin.prepare_asks
#audit_axioms ProtogaLattice.Exec.IVC.LaneTwoSlotIVC.VariantR.DirectCloseCoin.prepare_cases
#audit_axioms ProtogaLattice.Exec.IVC.LaneTwoSlotIVC.VariantR.DirectCloseCoin.prepare_legalOn
#audit_axioms ProtogaLattice.Exec.IVC.LaneTwoSlotIVC.VariantR.DirectCloseCoin.prepare_prob
#audit_axioms ProtogaLattice.Exec.IVC.LaneTwoSlotIVC.VariantR.DirectCloseCoin.prepare_rounds
#audit_axioms ProtogaLattice.Exec.IVC.LaneTwoSlotIVC.VariantR.DirectCloseCoin.restores_le_add_on
#audit_axioms ProtogaLattice.Exec.IVC.LaneTwoSlotIVC.VariantR.DirectCloseCoin.rootTouches_fixed
#audit_axioms ProtogaLattice.Exec.IVC.LaneTwoSlotIVC.VariantR.DirectCloseCoin.walk_liftPos
#audit_axioms ProtogaLattice.Exec.IVC.LaneTwoSlotIVC.VariantR.DirectCloseCoin.withLog_afterFirst_congr
#audit_axioms ProtogaLattice.Exec.IVC.LaneTwoSlotIVC.VariantR.DirectCloseCoin.withLog_afterSpot
#audit_axioms ProtogaLattice.Exec.IVC.LaneTwoSlotIVC.VariantR.share_le_add_share
#audit_axioms ProtogaLattice.Exec.Poseidon2.Pinned.coe_fieldPermutation
#audit_axioms ProtogaLattice.Exec.Poseidon2.Pinned.fieldPermutation_apply
#audit_axioms ProtogaLattice.Exec.Poseidon2.Pinned.poseidonZ_bijective
#audit_axioms ProtogaLattice.Protocols.HashAccumulation.CompiledStep.rootFixed_touch
#audit_axioms ProtogaLattice.Protocols.HashAccumulation.CompiledStep.RootFixed.append
#audit_axioms ProtogaLattice.Compression.Game.Drawn.log_back
#audit_axioms ProtogaLattice.Compression.Game.Drawn.log_unmap
#audit_axioms ProtogaLattice.Compression.Game.Drawn.prob_into_back
#audit_axioms ProtogaLattice.Compression.Game.Drawn.prob_into_le
#audit_axioms ProtogaLattice.Compression.Game.Drawn.prob_into_unmap
#audit_axioms ProtogaLattice.Compression.Game.Drawn.queryBound_into
#audit_axioms ProtogaLattice.Compression.Game.Ends.node
#audit_axioms ProtogaLattice.Compression.Game.free_bind
#audit_axioms ProtogaLattice.Compression.Game.Free.mono
#audit_axioms ProtogaLattice.Compression.Game.Free.node
#audit_axioms ProtogaLattice.Compression.Game.Interaction.Plays.exists_restorer
#audit_axioms ProtogaLattice.Compression.Game.map_bind
#audit_axioms ProtogaLattice.Compression.Game.map_congr_of_ends
#audit_axioms ProtogaLattice.Compression.Game.opens_bind
