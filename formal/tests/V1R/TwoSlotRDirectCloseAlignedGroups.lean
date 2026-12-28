import tests.V1R.TwoSlotRDirectCloseAlignedSolved
import tests.Meta.AxiomAudit

/-!
# Variant R past the first refresh: the committed tables of the register on an aligned map

Decision record: `paper/decisions/DR-051-final-proof-size-reduction.md`, section 18.

The register `rAlignedSolved` runs its main sum-check over two committed tables
(`DirectCloseCoin.Groups`, `pairMainGame`): the table committed with the first message, before
the positions and the consistency point are drawn, and the table committed with the main
message. The main table is any table of cells of `ℤ_q` and nothing is assumed of it at the
cells of the first: the verifier reads the weights at those cells against the first table
alone. Here are the two tables on each aligned map, the values that the last check takes of
them, and the output as a function of a play's messages.

* `Hosts`, `alignedMap_bases`: the shapes and the bases of each map of `AlignedMap`.
* `rAlignedSolved_early`, `rAlignedSolved_group_off`: **the cells read from the table
  committed before the challenges** are the `firstWidth + 408` cells from `fbase`, and that
  table is zero at every other cell.
* `rAlignedSolved_main_free`, `rAlignedSolved_unread`, `rAlignedSolved_zeroed`: **the main
  table is the prover's at every cell**, the setup's table does not read it at the cells from
  `fbase`, and a main message has one whose main table is zero there with the same depths,
  the same table of the setup and the same body. The two main tables differ, and so does the
  value that the last check takes of them.
* `rAlignedSolved_blocks`, `alignedValues`, `rAlignedSolved_reads`: **the form of the last
  check on one value of each committed table of the map**: the main table's at a point and
  each aligned block's table's at the point's first 25 or 26 coordinates. It is an identity at
  any point. At the final point of a path of the game it is `Solved.gameLast_reads`.
* `etaCoords`, `rAlignedSolvedWire`, `rAlignedSolvedWire_keeps`, `rAlignedSolved_output`:
  **an output outside Akita's part from messages given as arguments**, with the map's number
  of committed tables, which fits the map's bytes. It is no function of a path of the game,
  and it does not hold which kinds have an accumulator: two first messages that differ in
  that alone have one output. `rAlignedFreeWire` of
  `tests/V1R/TwoSlotRDirectCloseAlignedFree.lean` is a function of a play and holds them, in
  one more byte.
* `rRegister_late`: before the first refresh the table is the main message's alone.

The knowledge bound, the lossless encodings and the acceptance of the honest prover of
`tests/V1R/TwoSlotRDirectCloseAlignedSolved.lean` and
`tests/V1R/TwoSlotRDirectCloseAlignedSolvedHonest.lean` are statements about this game. The
commitments and the opening argument are no objects here: the game reads the two tables, and
`OpeningKnowledge` stays a hypothesis.
-/

namespace ProtogaLattice.Tests.TwoSlotRDirectCloseAlignedGroups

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
  ProtogaLattice.Tests.TwoSlotRDirectCloseCubed
  ProtogaLattice.Tests.TwoSlotRDirectCloseHidden
  ProtogaLattice.Tests.TwoSlotRDirectCloseHiddenCells
  ProtogaLattice.Tests.TwoSlotRCubeCount ProtogaLattice.Tests.TwoSlotRBlockFit
  ProtogaLattice.Tests.TwoSlotRDirectCloseHiddenShared
  ProtogaLattice.Tests.TwoSlotRDirectCloseAligned
  ProtogaLattice.Tests.TwoSlotRDirectCloseAlignedShared
  ProtogaLattice.Tests.TwoSlotRDirectCloseHiddenSplit
  ProtogaLattice.Tests.TwoSlotRDirectCloseHiddenSolved
  ProtogaLattice.Tests.TwoSlotRDirectCloseAlignedSolved
  ProtogaLattice.Compression.Lib
  ProtogaLattice.Exec.IVC.DirectFresh ProtogaLattice.Exec.IVC.DirectFresh.SharedLane

attribute [local instance] fact_nonSquare_v1 fact_towerNonSquare_v1 fact_five_lt_v1
attribute [local instance high] neZero_64
local notation "Q" => Params.v1Modulus

/-- **The shapes that a map hosts**: those with at most the map's accumulators. -/
def Hosts (μ : AlignedMap) (s : AccShape) : Prop :=
  s.hosted ≤ μ.most

/-- **The bases of each map** are those of `bothBlockBases`, `bothTablesBases` and
`oneBlockBases`. -/
theorem alignedMap_bases (μ : AlignedMap) (s : AccShape) (host : Hosts μ s) :
    AlignedBases s.hosted μ.fbase μ.tbase := by
  cases μ
  · exact bothBlockBases s
  · exact bothTablesBases s
  · exact oneBlockBases s host

/-- **The values that the last check of the main sum-check takes of the committed tables of a
map** at the point `p ++ q`, for the table `F` committed before the challenges and the main
table `M`: the main table's value at the point, and the value of each block's table at `p`. -/
noncomputable def alignedValues {E : Type} [Field E] (μ : AlignedMap) (F M : ℕ → E)
    (p q : List E) : Fin μ.committed → E :=
  Fin.cons (mle (p ++ q) M) fun i => mle p (blockTable μ.blockVars (μ.blockAt i) F)

/-- **The four coordinates in `ℤ_q` of `η` of an accumulator of the first message**, and zero
for none. -/
noncomputable def etaCoords {Root W : Type} {m κ ν : ℕ}
    (entry : Option (AccInstance Root RField m κ ν × W)) : Fin 4 → ZMod Q :=
  match entry with
  | some entry => Fq4.coordEquiv entry.1.claim.η
  | none => 0

section Scheme

variable (children : ℕ) (hK : children + 1 < 2 ^ 32) (params : List ℕ) (seed : List UInt8)
  (circuits : Slots (LaneStepCircuit Q 64 6 20 21 4)) (B : Block Q 4) (T : V1Tags)
  (Ms : CircuitKind → SideGadget) (lays : Slots (LaneLayoutC 21 (2 ^ 20) 64))
  (words : Slots (List ℕ)) (tags : List ℕ)

local notation "𝐑" => rScheme children hK params seed circuits B T Ms lays words
local notation "𝐆" => rFolds children hK params seed circuits B
local notation "𝐒" => rSystems children hK params seed circuits B T Ms lays words
local notation "𝐙" => rVerifierStep T
set_option quotPrecheck false in
local notation "𝐖" => closeInputWidth 2 17 6 20 3 1 (rVerifierStep T).acc 4 64 16 134

local notation "𝐄" => Fq2 Q 2

/-- **The cells that the register reads from the table committed before the challenges are
the `firstWidth + 408` cells from `fbase`.** -/
theorem rAlignedSolved_early (s : AccShape) {fbase tbase : ℕ}
    (bases : AlignedBases s.hosted fbase tbase) (cube : Fin 3 → ℕ → ℕ → 𝐄)
    (ycube : CircuitKind → Fin 2 → ℕ → ℕ → 𝐄) (x : ℕ) :
    (rAlignedSolved children hK params seed circuits B T Ms lays words tags s bases cube
      ycube).groups.early x = decide (fbase ≤ x ∧ x < fbase + firstWidth 21 s.hosted + 408) := by
  have before : 𝐖 + 2 * pointWidth (6 + 20) 25 ≤ fbase :=
    (pointBlock_eq (6 + 20) 25) ▸
      (rAlignedHiddenSizes children hK params seed circuits B T Ms lays words s bases).apart
  exact earlyCell_swapped before x

/-- **The table committed before the challenges is zero at every other cell.** -/
theorem rAlignedSolved_group_off (s : AccShape) {fbase tbase : ℕ}
    (bases : AlignedBases s.hosted fbase tbase) (cube : Fin 3 → ℕ → ℕ → 𝐄)
    (ycube : CircuitKind → Fin 2 → ℕ → ℕ → 𝐄)
    (f : (rAlignedSetup children hK params seed circuits B T Ms lays words tags s bases).First)
    {x : ℕ} (outside : ¬(fbase ≤ x ∧ x < fbase + firstWidth 21 s.hosted + 408)) :
    (rAlignedSolved children hK params seed circuits B T Ms lays words tags s bases cube
      ycube).groups.group f x = 0 :=
  pointGroups_group_off 𝐆 Ms lays words 𝐙 𝐒 Nat.one_pos (Ds := rSpot tags)
    (hq := rSpot_queries tags)
    (rAlignedAccSizes children hK params seed circuits B T Ms lays words s bases)
    rfl (rCompiled_towerCoords _ _) (by norm_num) (rAcc_leaves_lt T) (rCompiled_accLeaves _ _)
    (fun _ => rfl)
    (fun kind => (rSharedLongest children hK params seed T circuits B Ms lays words kind).le)
    (algebraMap (ZMod Q) RField 2)
    (rCompactField children hK params seed T circuits B Ms lays words).1
    (rCompactField children hK params seed T circuits B Ms lays words).2.2 f
    ((rAlignedSolved_early children hK params seed circuits B T Ms lays words tags s bases cube
      ycube x).trans (decide_eq_false outside))

/-- **Every table of cells of `ℤ_q` is the main table of a main message**, with any depths
shown: the prover chooses the main table at every cell, the cells from `fbase` included. -/
theorem rAlignedSolved_main_free (s : AccShape) {fbase tbase : ℕ}
    (bases : AlignedBases s.hosted fbase tbase) (cube : Fin 3 → ℕ → ℕ → 𝐄)
    (ycube : CircuitKind → Fin 2 → ℕ → ℕ → 𝐄)
    (f : (rAlignedSetup children hK params seed circuits B T Ms lays words tags s bases).First)
    (depths : Slots ℕ) (W : ℕ → ZMod Q) :
    ∃ m : (rAlignedSetup children hK params seed circuits B T Ms lays words tags s bases).Main,
      (rAlignedSetup children hK params seed circuits B T Ms lays words tags s bases).shown f
          m = depths ∧
        (rAlignedSolved children hK params seed circuits B T Ms lays words tags s bases cube
          ycube).groups.main m = fun x => algebraMap (ZMod Q) 𝐄 (W x) :=
  ⟨(depths, fun y => W (swapCells (𝐖) (fbase + firstWidth 21 s.hosted)
      (2 * pointWidth (6 + 20) 25) y)), rfl,
    funext fun x => congrArg (fun y => algebraMap (ZMod Q) 𝐄 (W y))
      (swapCells_involutive (rAligned_apart T s bases) x)⟩

/-- **The setup's table is the same for two main messages whose tables differ at the cells
from `fbase` alone**: what the main table holds there has no weight in the game. -/
theorem rAlignedSolved_unread (s : AccShape) {fbase tbase : ℕ}
    (bases : AlignedBases s.hosted fbase tbase) (cube : Fin 3 → ℕ → ℕ → 𝐄)
    (ycube : CircuitKind → Fin 2 → ℕ → ℕ → 𝐄)
    (f : (rAlignedSetup children hK params seed circuits B T Ms lays words tags s bases).First)
    (m m' : (rAlignedSetup children hK params seed circuits B T Ms lays words tags s
      bases).Main)
    (same : ∀ x, ¬(fbase ≤ x ∧ x < fbase + firstWidth 21 s.hosted + 408) →
      (rAlignedSolved children hK params seed circuits B T Ms lays words tags s bases cube
        ycube).groups.main m x =
      (rAlignedSolved children hK params seed circuits B T Ms lays words tags s bases cube
        ycube).groups.main m' x) :
    (rAlignedSetup children hK params seed circuits B T Ms lays words tags s bases).table f m =
      (rAlignedSetup children hK params seed circuits B T Ms lays words tags s bases).table f
        m' :=
  (rAlignedSolved children hK params seed circuits B T Ms lays words tags s bases cube
    ycube).groups.table_early f fun x late => same x fun inside =>
      Bool.false_ne_true (late.symm.trans ((rAlignedSolved_early children hK params seed circuits
        B T Ms lays words tags s bases cube ycube x).trans (decide_eq_true inside)))

/-- **Every main message has one with a main table that is zero at the cells from `fbase`,
with the same depths, the same table of the setup and the same body.** The theorem states
those three equalities and no more. The two main tables differ, and the value that the last
check of the main sum-check takes of the main table at its final point is the value of the
one sent. The honest prover may commit zero at those cells or anything else. -/
theorem rAlignedSolved_zeroed (s : AccShape) {fbase tbase : ℕ}
    (bases : AlignedBases s.hosted fbase tbase) (cube : Fin 3 → ℕ → ℕ → 𝐄)
    (ycube : CircuitKind → Fin 2 → ℕ → ℕ → 𝐄)
    (f : (rAlignedSetup children hK params seed circuits B T Ms lays words tags s bases).First)
    (m : (rAlignedSetup children hK params seed circuits B T Ms lays words tags s bases).Main) :
    ∃ m' : (rAlignedSetup children hK params seed circuits B T Ms lays words tags s bases).Main,
      (∀ x, fbase ≤ x ∧ x < fbase + firstWidth 21 s.hosted + 408 →
        (rAlignedSolved children hK params seed circuits B T Ms lays words tags s bases cube
        ycube).groups.main m' x = 0) ∧
      (rAlignedSetup children hK params seed circuits B T Ms lays words tags s bases).shown f m' =
        (rAlignedSetup children hK params seed circuits B T Ms lays words tags s bases).shown f m ∧
      (rAlignedSetup children hK params seed circuits B T Ms lays words tags s bases).table f m' =
        (rAlignedSetup children hK params seed circuits B T Ms lays words tags s bases).table f m ∧
      (rAlignedSetup children hK params seed circuits B T Ms lays words tags s bases).body f m' =
        (rAlignedSetup children hK params seed circuits B T Ms lays words tags s bases).body f m := by
  have before : 𝐖 + 2 * pointWidth (6 + 20) 25 ≤ fbase :=
    (pointBlock_eq (6 + 20) 25) ▸
      (rAlignedHiddenSizes children hK params seed circuits B T Ms lays words s bases).apart
  have early := rAlignedSolved_early children hK params seed circuits B T Ms lays words tags s
    bases cube ycube
  let σ := swapCells (𝐖) (fbase + firstWidth 21 s.hosted) (2 * pointWidth (6 + 20) 25)
  have twice : ∀ x, σ (σ x) = x := swapCells_involutive (rAligned_apart T s bases)
  let W' : ℕ → ZMod Q := fun y =>
    if fbase ≤ σ y ∧ σ y < fbase + firstWidth 21 s.hosted + 408 then 0 else m.2 y
  have cells : ∀ x, (rAlignedSolved children hK params seed circuits B T Ms lays words tags s bases cube
        ycube).groups.main (m.1, W') x =
      if fbase ≤ x ∧ x < fbase + firstWidth 21 s.hosted + 408 then 0
      else (rAlignedSolved children hK params seed circuits B T Ms lays words tags s bases cube
        ycube).groups.main m x := fun x => by
    change algebraMap (ZMod Q) 𝐄 (W' (σ x)) = if _ then 0 else algebraMap (ZMod Q) 𝐄 (m.2 (σ x))
    simp only [W', twice]
    split_ifs
    · exact map_zero _
    · rfl
  have merged : accTable s.hosted fbase (hostedFirst s.hosted f.2.2.2.1)
        (pointTable (𝐖) (hostedFirst s.hosted f.2.2.2.1) W') =
      accTable s.hosted fbase (hostedFirst s.hosted f.2.2.2.1)
        (pointTable (𝐖) (hostedFirst s.hosted f.2.2.2.1) m.2) := funext fun y => by
    have at' : earlyCell s.hosted fbase (𝐖) (6 + 20) 25 21 (σ (σ y)) =
        decide (fbase ≤ σ y ∧ σ y < fbase + firstWidth 21 s.hosted + 408) := early (σ y)
    rw [twice] at at'
    unfold accTable pointTable
    by_cases first : fbase ≤ y ∧ y < fbase + firstWidth 21 s.hosted
    · rw [ite_eq_left first, ite_eq_left first]
    · rw [ite_eq_right first, ite_eq_right first]
      by_cases points : 𝐖 ≤ y ∧ y < 𝐖 + 2 * pointWidth (6 + 20) 25
      · rw [ite_eq_left points, ite_eq_left points]
      · rw [ite_eq_right points, ite_eq_right points]
        have late : earlyCell s.hosted fbase (𝐖) (6 + 20) 25 21 y = false := by
          simp [earlyCell, first, points]
        have out : ¬(fbase ≤ σ y ∧ σ y < fbase + firstWidth 21 s.hosted + 408) := fun inside =>
          Bool.false_ne_true (late.symm.trans (at'.trans (decide_eq_true inside)))
        exact ite_eq_right out
  refine ⟨(m.1, W'), fun x inside => (cells x).trans (ite_eq_left inside), rfl, ?_, ?_⟩
  · exact rAlignedSolved_unread children hK params seed circuits B T Ms lays words tags s bases
      cube ycube f _ _ fun x outside => (cells x).trans (ite_eq_right outside)
  · exact congrArg (fun W => accBody 𝐆 Ms lays words 𝐙 𝐒 Nat.one_pos 64 134 (rSpot tags)
      (rSpot_queries tags) (2 ^ 21) 2 (2 ^ 20) m.1 (tableEnv 29 W) W) merged

/-- **The table committed before the challenges is read at a point through one value of each
block's table**, on each map: at a point `p ++ q` with `p` of the block's variables, its value
is the sum over the map's blocks of a factor that reads no table and the value of the block's
table of `2^blockVars` cells at `p`. -/
theorem rAlignedSolved_blocks (μ : AlignedMap) (s : AccShape) (host : Hosts μ s)
    (cube : Fin 3 → ℕ → ℕ → 𝐄) (ycube : CircuitKind → Fin 2 → ℕ → ℕ → 𝐄)
    (f : (rAlignedSetup children hK params seed circuits B T Ms lays words tags s
      (alignedMap_bases μ s host)).First) (p q : List 𝐄) (length : p.length = μ.blockVars) :
    mle (p ++ q) ((rAlignedSolved children hK params seed circuits B T Ms lays words tags s
        (alignedMap_bases μ s host) cube ycube).groups.group f) =
      ∑ i, mle q (fun j => if j = μ.blockAt i then 1 else 0) *
        mle p (blockTable μ.blockVars (μ.blockAt i)
          ((rAlignedSolved children hK params seed circuits B T Ms lays words tags s
            (alignedMap_bases μ s host) cube ycube).groups.group f)) := by
  rw [← length]
  refine mle_blocks p q _ μ.blockAt μ.blockAt_apart fun x other => ?_
  rw [length] at other
  have group := (alignedMap_bases μ s host).group
  exact rAlignedSolved_group_off children hK params seed circuits B T Ms lays words tags s _
    cube ycube f fun inside =>
      (not_exists.mpr other) ((μ.blocks_hold x).2.2.mpr ⟨inside.1, by omega⟩)

/-- **The last check of the main sum-check reads the committed tables through
`alignedValues`**: one value of each committed table of the map, the main table's at the point
and each block's table's at the point's first coordinates. -/
theorem rAlignedSolved_reads (μ : AlignedMap) (s : AccShape) (host : Hosts μ s)
    (cube : Fin 3 → ℕ → ℕ → 𝐄) (ycube : CircuitKind → Fin 2 → ℕ → ℕ → 𝐄)
    (f : (rAlignedSetup children hK params seed circuits B T Ms lays words tags s
      (alignedMap_bases μ s host)).First)
    (m : (rAlignedSetup children hK params seed circuits B T Ms lays words tags s
      (alignedMap_bases μ s host)).Main) (p q : List 𝐄) (length : p.length = μ.blockVars)
    (G : ℕ → 𝐄) :
    let Γ := (rAlignedSolved children hK params seed circuits B T Ms lays words tags s
      (alignedMap_bases μ s host) cube ycube).groups
    let values := alignedValues μ (Γ.group f) (Γ.main m) p q
    mle (p ++ q) (Γ.group f) * mle (p ++ q) (onCells Γ.early G) +
        mle (p ++ q) (Γ.main m) * mle (p ++ q) (offCells Γ.early G) =
      (∑ i, mle q (fun j => if j = μ.blockAt i then 1 else 0) * values i.succ) *
          mle (p ++ q) (onCells Γ.early G) +
        values (0 : Fin (μ.blockCount + 1)) * mle (p ++ q) (offCells Γ.early G) := by
  intro Γ values
  rw [rAlignedSolved_blocks children hK params seed circuits B T Ms lays words tags μ s host
    cube ycube f p q length]
  rfl

/-- **The output outside Akita's part of a play of the game on a map**, from the frame's
bytes, the two messages `f` and `m`, the messages of the sum-check's two phases with the
element between them, the message of values, the messages of the main sum-check, and one
value for each committed table of the map. Of `f` it holds the statement and `η` of each
hosted accumulator, and of `m` the depths, each in `ℤ_q`. Each message has the type that the
register gives it. -/
noncomputable def rAlignedSolvedWire (μ : AlignedMap) (s : AccShape) (host : Hosts μ s)
    (cube : Fin 3 → ℕ → ℕ → 𝐄) (ycube : CircuitKind → Fin 2 → ℕ → ℕ → 𝐄)
    (V : (𝐑).CompactView (rSpot tags) (Slots ℕ) 𝐄)
    (α : Fin (((rAlignedSolved children hK params seed circuits B T Ms lays words tags s
      (alignedMap_bases μ s host) cube ycube).split.base.batch V).n) → 𝐄) (mid : 𝐄)
    (frame : (Fin 5 → Fin 256) × (Fin 8 → Fin 256) × (Fin 8 → Fin 256))
    (f : (rAlignedSetup children hK params seed circuits B T Ms lays words tags s
      (alignedMap_bases μ s host)).First)
    (m : (rAlignedSetup children hK params seed circuits B T Ms lays words tags s
      (alignedMap_bases μ s host)).Main)
    (head : Fin (6 + 20) → ((rAlignedSolved children hK params seed circuits B T Ms lays words
      tags s (alignedMap_bases μ s host) cube ycube).split.base.codec V α).Msg)
    (hint : 𝐄)
    (tail : Fin 7 → ((rAlignedSolved children hK params seed circuits B T Ms lays words tags s
      (alignedMap_bases μ s host) cube ycube).split.tail V α mid).Msg)
    (named : (rAlignedSolved children hK params seed circuits B T Ms lays words tags s
      (alignedMap_bases μ s host) cube ycube).Sent)
    (main : Fin (rAlignedSetup children hK params seed circuits B T Ms lays words tags s
      (alignedMap_bases μ s host)).wVars → (RoundCodec.derived (K := 𝐄) 1).Msg)
    (values : Fin μ.committed → 𝐄) :
    AlignedWire (ZMod Q) 𝐄 (solvedPointsShape s.hosted) μ.committed where
  header := frame.1
  values := values
  openingLength := frame.2.1
  mainCount := frame.2.2
  outside :=
    { steps := (((rAlignedSetup children hK params seed circuits B T Ms lays words tags s
        (alignedMap_bases μ s host)).opening f).steps : ZMod Q)
      z0 := ((rAlignedSetup children hK params seed circuits B T Ms lays words tags s
        (alignedMap_bases μ s host)).opening f).z0
      zn := ((rAlignedSetup children hK params seed circuits B T Ms lays words tags s
        (alignedMap_bases μ s host)).opening f).zn
      shown := fun i => (((rAlignedSetup children hK params seed circuits B T Ms lays words tags
        s (alignedMap_bases μ s host)).shown f m).get (kindAt i) : ZMod Q)
      accs := fun i => etaCoords (((rAlignedSetup children hK params seed circuits B T Ms lays
        words tags s (alignedMap_bases μ s host)).opening f).first (kindAt i))
      headRounds := head
      hint := hint
      tailRounds := tail
      named := Fintype.equivOfCardEq (α := SolvedNamed 2 s.hosted)
        (β := Fin (solvedPointsShape s.hosted).named → 𝐄)
        (by rw [solvedNamed_card, Fintype.card_fun, Fintype.card_fin, solvedPointsShape_named])
        named
      mainRounds := main }

/-- **The output keeps the messages that it is given.** Two lists of arguments with one
output have the same frame, the same messages of the two phases, the same element between
them, the same message of values, the same messages of the main sum-check and the same values
of the committed tables. Their statements and depths are the same in `ℤ_q`, and each hosted
accumulator that both have has the same `η`. Whether a kind has an accumulator is not kept. -/
theorem rAlignedSolvedWire_keeps (μ : AlignedMap) (s : AccShape) (host : Hosts μ s)
    (cube : Fin 3 → ℕ → ℕ → 𝐄) (ycube : CircuitKind → Fin 2 → ℕ → ℕ → 𝐄)
    (V : (𝐑).CompactView (rSpot tags) (Slots ℕ) 𝐄)
    (α : Fin (((rAlignedSolved children hK params seed circuits B T Ms lays words
      tags s (alignedMap_bases μ s host) cube ycube).split.base.batch V).n) → 𝐄) (mid : 𝐄)
    (frame frame' : (Fin 5 → Fin 256) × (Fin 8 → Fin 256) × (Fin 8 → Fin 256))
    (f f' : (rAlignedSetup children hK params seed circuits B T Ms lays words tags s
      (alignedMap_bases μ s host)).First)
    (m m' : (rAlignedSetup children hK params seed circuits B T Ms lays words tags s
      (alignedMap_bases μ s host)).Main)
    (head head' : Fin (6 + 20) → ((rAlignedSolved children hK params seed circuits B T Ms lays words
      tags s (alignedMap_bases μ s host) cube ycube).split.base.codec V α).Msg)
    (hint hint' : 𝐄)
    (tail tail' : Fin 7 → ((rAlignedSolved children hK params seed circuits B T Ms lays words
      tags s (alignedMap_bases μ s host) cube ycube).split.tail V α mid).Msg)
    (named named' : (rAlignedSolved children hK params seed circuits B T Ms lays words
      tags s (alignedMap_bases μ s host) cube ycube).Sent)
    (main main' : Fin (rAlignedSetup children hK params seed circuits B T Ms lays words tags s
      (alignedMap_bases μ s host)).wVars → (RoundCodec.derived (K := 𝐄) 1).Msg)
    (values values' : Fin μ.committed → 𝐄)
    (same : rAlignedSolvedWire children hK params seed circuits B T Ms lays words tags μ s host
        cube ycube V α mid frame f m head hint tail named main values =
      rAlignedSolvedWire children hK params seed circuits B T Ms lays words tags μ s host
        cube ycube V α mid frame' f' m' head' hint' tail' named' main' values') :
    frame = frame' ∧ head = head' ∧ hint = hint' ∧ tail = tail' ∧ named = named' ∧
      main = main' ∧ values = values' ∧
      (((rAlignedSetup children hK params seed circuits B T Ms lays words tags s
      (alignedMap_bases μ s host)).opening f).steps : ZMod Q) = ((rAlignedSetup children hK params seed circuits B T Ms lays words tags s
      (alignedMap_bases μ s host)).opening f').steps ∧
      ((rAlignedSetup children hK params seed circuits B T Ms lays words tags s
      (alignedMap_bases μ s host)).opening f).z0 = ((rAlignedSetup children hK params seed circuits B T Ms lays words tags s
      (alignedMap_bases μ s host)).opening f').z0 ∧
      ((rAlignedSetup children hK params seed circuits B T Ms lays words tags s
      (alignedMap_bases μ s host)).opening f).zn = ((rAlignedSetup children hK params seed circuits B T Ms lays words tags s
      (alignedMap_bases μ s host)).opening f').zn ∧
      (∀ kind, ((((rAlignedSetup children hK params seed circuits B T Ms lays words tags s
      (alignedMap_bases μ s host)).shown f m).get kind : ℕ) : ZMod Q) =
        (((rAlignedSetup children hK params seed circuits B T Ms lays words tags s
      (alignedMap_bases μ s host)).shown f' m').get kind : ℕ)) ∧
      ∀ (i : Fin s.hosted) entry entry',
        ((rAlignedSetup children hK params seed circuits B T Ms lays words tags s
      (alignedMap_bases μ s host)).opening f).first (kindAt i) = some entry →
        ((rAlignedSetup children hK params seed circuits B T Ms lays words tags s
      (alignedMap_bases μ s host)).opening f').first (kindAt i) = some entry' →
        entry.1.claim.η = entry'.1.claim.η := by
  have outside := congrArg AlignedWire.outside same
  refine ⟨Prod.ext (congrArg AlignedWire.header same)
      (Prod.ext (congrArg AlignedWire.openingLength same) (congrArg AlignedWire.mainCount same)),
    congrArg SplitOutside.headRounds outside, congrArg SplitOutside.hint outside,
    congrArg SplitOutside.tailRounds outside,
    (Equiv.injective _) (congrArg SplitOutside.named outside),
    congrArg SplitOutside.mainRounds outside, congrArg AlignedWire.values same,
    congrArg SplitOutside.steps outside, congrArg SplitOutside.z0 outside,
    congrArg SplitOutside.zn outside, fun kind => ?_, fun i entry entry' at' at'' => ?_⟩
  · have depth := congrFun (congrArg SplitOutside.shown outside)
      ⟨kindIndex kind, kindIndex_lt_two kind⟩
    simpa only [rAlignedSolvedWire, kindAt_kindIndex] using depth
  · have eta := congrFun (congrArg SplitOutside.accs outside) i
    change etaCoords _ = etaCoords _ at eta
    rw [at', at''] at eta
    exact Fq4.coordEquiv.injective eta

/-- **The output of a play on a map fits the map's bytes**: the outputs with `a` accumulators
number at most `256 ^ μ.bytes a`, and `μ.bytes a` is `(429 + 36 a) · 8 + 21 + 16 · committed`
with the map's own number of committed tables. -/
theorem rAlignedSolved_output (μ : AlignedMap) (a : ℕ) :
    Fintype.card (AlignedWire (ZMod Q) 𝐄 (solvedPointsShape a) μ.committed) ≤
        256 ^ μ.bytes a ∧
      μ.bytes a = (429 + 36 * a) * 8 + (21 + 16 * μ.committed) :=
  ⟨(rAlignedSolved_wire a μ.committed).2.1, (μ.bytes_eq a).1⟩

/-- **Before the first refresh the table is the main message's alone.** The setup
`rRegisterSetup` of a run with no hash accumulator reads no cell from its first message, which
is the statement: its table is the same for every first message, and its committed tables are
one, with no cell read from a table committed before the challenges. -/
theorem rRegister_late (s : RegisterShape) (O : Block (ZMod Q) 12 4 → Block (ZMod Q) 12 4) :
    let S := rRegisterSetup children hK params seed circuits B T Ms lays words tags s O
    (∀ (f f' : S.First) (m : S.Main), S.table f m = S.table f' m) ∧
      ∃ Γ : S.Groups, (∀ x, Γ.early x = false) ∧ (∀ f x, Γ.group f x = 0) ∧
        ∀ f m, S.table f m = Γ.main m :=
  ⟨fun _ _ _ => rfl,
    DirectCloseCoin.Groups.late (fun m x => algebraMap (ZMod Q) 𝐄 (m.2 x)) (fun _ _ => rfl),
    fun _ => rfl, fun _ _ => rfl, fun _ _ => rfl⟩

end Scheme

end ProtogaLattice.Tests.TwoSlotRDirectCloseAlignedGroups

#audit_axioms ProtogaLattice.Tests.TwoSlotRDirectCloseAlignedGroups.alignedMap_bases
#audit_axioms ProtogaLattice.Tests.TwoSlotRDirectCloseAlignedGroups.rAlignedSolved_early
#audit_axioms ProtogaLattice.Tests.TwoSlotRDirectCloseAlignedGroups.rAlignedSolved_group_off
#audit_axioms ProtogaLattice.Tests.TwoSlotRDirectCloseAlignedGroups.rAlignedSolved_main_free
#audit_axioms ProtogaLattice.Tests.TwoSlotRDirectCloseAlignedGroups.rAlignedSolved_unread
#audit_axioms ProtogaLattice.Tests.TwoSlotRDirectCloseAlignedGroups.rAlignedSolved_zeroed
#audit_axioms ProtogaLattice.Tests.TwoSlotRDirectCloseAlignedGroups.rAlignedSolved_blocks
#audit_axioms ProtogaLattice.Tests.TwoSlotRDirectCloseAlignedGroups.rAlignedSolved_reads
#audit_axioms ProtogaLattice.Tests.TwoSlotRDirectCloseAlignedGroups.rAlignedSolvedWire_keeps
#audit_axioms ProtogaLattice.Tests.TwoSlotRDirectCloseAlignedGroups.rAlignedSolved_output
#audit_axioms ProtogaLattice.Tests.TwoSlotRDirectCloseAlignedGroups.rRegister_late
