import ProtogaLattice.Proofs.IVC.Scheme.DirectCloseRegister.HiddenHonest
import ProtogaLattice.Proofs.IVC.Scheme.TwoSlotRDirectCloseMoved

/-!
# The register with committed points, with the points' cells in another place

Decision record: `paper/decisions/DR-051-final-proof-size-reduction.md`, section 15.
`pointSetup` holds the accumulators' points on the cells after the closing lane's input
columns. The cells committed before the challenges are then two runs far apart: the points and
the first table. Here the points' cells are exchanged with a run of idle cells from `pbase'`
(`swapPerm`), so that the points can sit beside the first table. The setup and the register
are the moved ones of `DirectCloseCoin.moved` and `Sided.moved`.

* `Sided.moved_complete_coins`: **the moved register's game accepts a prover whose table
  clears the first register.**
* `movedPoints_point`, `movedPoints_first`, `movedPoints_main`: **what each cell of the moved
  table holds**: a cell of the run from `pbase'` holds a point's cell of the first message, a
  cell of the first table holds the first message's, and every other cell holds a cell of the
  main message.
* `hiddenRegister_moved_complete_on`, `hiddenRegister_moved_complete`: **completeness of the
  moved register's game**, with probability 1, for the claims of `hiddenRegister_complete`.
-/

namespace ProtogaLattice.Exec.IVC.LaneTwoSlotIVC.VariantR

open Finset Polynomial ProtogaLattice.Math ProtogaLattice.Protocols ProtogaLattice.Protocols.IVC
  ProtogaLattice.Protocols.TwoSlot ProtogaLattice.Protocols.HashAccumulation
  ProtogaLattice.Protocols.HashAccumulation.CompiledStep
  ProtogaLattice.RoK ProtogaLattice.RoK.Code ProtogaLattice.RoK.HashTree
  ProtogaLattice.Compression ProtogaLattice.Compression.Lib ProtogaLattice.Compression.Game
  ProtogaLattice.Exec.IVC.DirectFresh

variable {q r N M κ ℓ₀ ℓ₁ ℓz s ℓ₂ t : ℕ} [NeZero q] [Fact q.Prime]
  {X : LaneTwoSlotIVC q r N M κ ℓ₀ ℓ₁ ℓz s ℓ₂ t} {K : Type} [Field K] [Algebra (ZMod q) K]
  {rt cp ν lam l₂ sp tq ρ : ℕ} {R : X.VariantR K cp ν lam l₂ sp tq ρ}
  {Ds : CircuitKind → SpotDecider (ZMod q) cp} {E : Type}
  [Field E] [Algebra E K] [Fintype E] [DecidableEq E] [Fact (NonSquare q r)] [NeZero N]
  [DecidableEq K]

namespace DirectCloseCoin.Sided

variable {Shown : Type} {O : Block (ZMod q) rt cp → Block (ZMod q) rt cp}
  {Paths : (∀ kind, Fin (Ds kind).queries → Fin ν → Bool) → R.CloseTranscript Ds E → Prop}
  {S : R.DirectCloseCoin Ds Shown O E Paths} (D : S.Sided)

/-- **The moved register's game accepts a prover whose table clears the first register.** The
prover's messages are those that the first register's game accepts: at each draw of the
positions and each consistency point a main message that clears `D` at every batching
challenge, with every sum at its claimed value and a property `Good` of the two tables, the
draw and the declared words. -/
theorem moved_complete_coins (σ : Equiv.Perm ℕ)
    (within : ∀ x, σ x < 2 ^ S.wVars ↔ x < 2 ^ S.wVars) (lossless : D.Lossless) (f : S.First)
    (Good : R.CoinTranscript Ds E → Prop)
    (honest : ∀ (x : SpotCoins Ds) (point : Fin ℓz → E), ∃ m, ∀ batch,
      D.Clears (R.placesAt Ds x.lists) f point m batch ∧
        D.Starts (R.placesAt Ds x.lists) f point m batch ∧
        Good ⟨S.transcript f point m batch, x, S.word f⟩) :
    CanEnsure (D.moved σ within).game fun res => ∃ T, res = some T ∧ Good T :=
  game_complete_coins (D.moved σ within) (moved_lossless lossless) f Good fun x point => by
    obtain ⟨m, each⟩ := honest x point
    exact ⟨m, fun batch =>
      ⟨moved_clears (each batch).1, moved_starts (each batch).2.1, (each batch).2.2⟩⟩

end DirectCloseCoin.Sided

end ProtogaLattice.Exec.IVC.LaneTwoSlotIVC.VariantR

namespace ProtogaLattice.Exec.Circuit.TwoSlotStep

open ProtogaLattice.Relations ProtogaLattice.Protocols.TwoSlot ProtogaLattice.Exec.IVC
open ProtogaLattice.Protocols ProtogaLattice.Protocols.IVC ProtogaLattice.Math
open ProtogaLattice.Protocols.HashAccumulation
    ProtogaLattice.Protocols.HashAccumulation.CompiledStep
open ProtogaLattice.Exec.IVC.LaneTwoSlotIVC ProtogaLattice.RoK ProtogaLattice.RoK.Code
open ProtogaLattice.RoK.HashTree ProtogaLattice.Compression ProtogaLattice.Compression.Lib
open ProtogaLattice.Compression.Game
open ProtogaLattice.Exec.IVC.DirectFresh ProtogaLattice.Exec.IVC.DirectFresh.SharedLane
open ProtogaLattice.Exec.IVC.LaneTwoSlotIVC.VariantR

local notation "Q" => Params.v1Modulus

attribute [local instance high] neZero_64

attribute [local instance] fact_five_lt_v1

variable {r M κ ℓ₀ ℓ₁ ℓz ℓ₂ t : ℕ} [Fact (NonSquare Q r)] [Fact (TowerNonSquare Q r)]
  {X : LaneTwoSlotIVC Q r 64 M κ ℓ₀ ℓ₁ ℓz 4 ℓ₂ t} {h8 : 4 + 4 < 2 ^ ℓz}
  {ν lam l₂ sp tq ρ : ℕ}
  (G : ∀ kind, FoldGadget (stepShape X h8) kind) (Ms : CircuitKind → SideGadget)
  (lays : Slots (LaneLayoutC ℓz (2 ^ ℓ₁) 64)) (words : Slots (List ℕ))
  (Z : CompiledStep (ZMod Q) (Fq4 Q r) 4 (ℓ₀ + ℓ₁) (4 + 4) (2 ^ ℓz) ν lam l₂ sp tq ρ)
  (S : CircuitKind → EquationSystem (ZMod Q) (ℓ₀ + ℓ₁) (4 + 4) (2 ^ ℓz)) (hold : 0 < l₂)
  {cap pq : ℕ} {Ds : CircuitKind → SpotDecider (ZMod Q) 4}
  {hq : ∀ kind, (Ds kind).queries = pq}

local notation "𝐑" => rVariant X h8 G (rConsts X (CompiledStep.accLen Z)) Ms lays words Z S hold
local notation "𝐗" => rStepIVC X h8 G (rConsts X (CompiledStep.accLen Z)) Ms lays words
local notation "𝐄" => Fq2 Q r
local notation "𝐓" => rConsts X (CompiledStep.accLen Z)
local notation "𝐁" => stepShape X h8
local notation "𝐂" => closeCells (stepShape X h8) Z.acc cap Z.accHeight pq 0
local notation "𝐖" => closeInputWidth r κ ℓ₀ ℓ₁ ℓ₂ t Z.acc 4 cap Z.accHeight pq
local notation "𝐇" => closeInputWidth r κ ℓ₀ ℓ₁ ℓ₂ t Z.acc 4 cap Z.accHeight pq +
  2 * pointBlock (ℓ₀ + ℓ₁) ν

variable {hT : 0 < Z.acc.arity} {hT2 : 2 * Z.acc.arity ≤ Q}

/-- **A cell of the run from `pbase'` holds a point's cell of the first message**, whatever
the main message, when the first table starts after the closing lane's point columns. -/
theorem movedPoints_point [CloseMode Z.acc]
    {a wVars fbase pbase base index pbase' : ℕ}
    (sizes : AccSizes G Ms lays words Z S hold cap pq hT hT2 a wVars fbase pbase base index)
    (hX : X.sponge = Duplex.v1) (hc : TowerCoords Z) (hν : ν ≤ 64)
    (hQ : Z.acc.arity ^ Z.accHeight < Q) (hleaves : 2 ^ ν ≤ Z.acc.arity ^ Z.accHeight)
    (hS : ∀ kind, S kind = ((𝐗).cs kind).toSystem)
    (long : ∀ kind, ((𝐗).cs kind).longest ≤ 7) (g : Fq4 Q r)
    (evaluates : ∀ kind, EvaluatesOn g ((𝐑).steps kind).step.code) (two : (2 : 𝐄) ≠ 0)
    (apart : 𝐖 + 2 * pointWidth (ℓ₀ + ℓ₁) ν ≤ pbase')
    (inside : pbase' + 2 * pointWidth (ℓ₀ + ℓ₁) ν ≤ 2 ^ wVars)
    (before : 𝐖 + 2 * pointWidth (ℓ₀ + ℓ₁) ν ≤ fbase)
    (f : ℕ × (𝐑).types.State × (𝐑).types.State ×
      (CircuitKind → Option (AccEntry r Z.acc.digest (ℓ₀ + ℓ₁) ν ℓz)) ×
      (CircuitKind → (Fin ν → Bool) → Fq4 Q r)) (m : Slots ℕ × (ℕ → ZMod Q)) {y : ℕ}
    (small : y < 2 * pointWidth (ℓ₀ + ℓ₁) ν) :
    ((pointSetup G Ms lays words Z S hold (Ds := Ds) (hq := hq) sizes hX hc hν hQ hleaves hS long g
        evaluates two).moved (swapPerm (𝐖) pbase' (2 * pointWidth (ℓ₀ + ℓ₁) ν) apart)
        (swapPerm_within apart inside)).table f m (pbase' + y) =
      algebraMap (ZMod Q) 𝐄 (pointCells (hostedFirst a f.2.2.2.1) y) := by
  change algebraMap (ZMod Q) 𝐄 (accTable a fbase (hostedFirst a f.2.2.2.1)
    (pointTable 𝐖 (hostedFirst a f.2.2.2.1) m.2)
    (swapCells (𝐖) pbase' (2 * pointWidth (ℓ₀ + ℓ₁) ν) (pbase' + y))) = _
  rw [swapCells_second apart ⟨Nat.le_add_right _ _, Nat.add_lt_add_left small _⟩,
    accTable_apart _ (Or.inl (by omega))]
  unfold pointTable
  rw [ite_eq_left ⟨by omega, by omega⟩]
  congr 2
  omega

/-- **A cell of the first table holds the first message's**, whatever the main message, when
the first table is apart from the closing lane's point columns and from the run from
`pbase'`. -/
theorem movedPoints_first [CloseMode Z.acc]
    {a wVars fbase pbase base index pbase' : ℕ}
    (sizes : AccSizes G Ms lays words Z S hold cap pq hT hT2 a wVars fbase pbase base index)
    (hX : X.sponge = Duplex.v1) (hc : TowerCoords Z) (hν : ν ≤ 64)
    (hQ : Z.acc.arity ^ Z.accHeight < Q) (hleaves : 2 ^ ν ≤ Z.acc.arity ^ Z.accHeight)
    (hS : ∀ kind, S kind = ((𝐗).cs kind).toSystem)
    (long : ∀ kind, ((𝐗).cs kind).longest ≤ 7) (g : Fq4 Q r)
    (evaluates : ∀ kind, EvaluatesOn g ((𝐑).steps kind).step.code) (two : (2 : 𝐄) ≠ 0)
    (apart : 𝐖 + 2 * pointWidth (ℓ₀ + ℓ₁) ν ≤ pbase')
    (inside : pbase' + 2 * pointWidth (ℓ₀ + ℓ₁) ν ≤ 2 ^ wVars)
    (before : 𝐖 + 2 * pointWidth (ℓ₀ + ℓ₁) ν ≤ fbase)
    (off : fbase + firstWidth ℓz a ≤ pbase' ∨ pbase' + 2 * pointWidth (ℓ₀ + ℓ₁) ν ≤ fbase)
    (f : ℕ × (𝐑).types.State × (𝐑).types.State ×
      (CircuitKind → Option (AccEntry r Z.acc.digest (ℓ₀ + ℓ₁) ν ℓz)) ×
      (CircuitKind → (Fin ν → Bool) → Fq4 Q r)) (m : Slots ℕ × (ℕ → ZMod Q)) {x : ℕ}
    (low : fbase ≤ x) (high : x < fbase + firstWidth ℓz a) :
    ((pointSetup G Ms lays words Z S hold (Ds := Ds) (hq := hq) sizes hX hc hν hQ hleaves hS long g
        evaluates two).moved (swapPerm (𝐖) pbase' (2 * pointWidth (ℓ₀ + ℓ₁) ν) apart)
        (swapPerm_within apart inside)).table f m x =
      algebraMap (ZMod Q) 𝐄 (firstCells a (hostedFirst a f.2.2.2.1) (x - fbase)) := by
  change algebraMap (ZMod Q) 𝐄 (accTable a fbase (hostedFirst a f.2.2.2.1)
    (pointTable 𝐖 (hostedFirst a f.2.2.2.1) m.2)
    (swapCells (𝐖) pbase' (2 * pointWidth (ℓ₀ + ℓ₁) ν) x)) = _
  rw [swapCells_off (Or.inr (by omega)) (by omega)]
  unfold accTable
  rw [ite_eq_left ⟨low, high⟩]

/-- **Every other cell holds a cell of the main message**: the cell itself, or for a cell of
the closing lane's point columns the cell of the run from `pbase'` that it is exchanged
with. No accumulator of the first message is read. -/
theorem movedPoints_main [CloseMode Z.acc]
    {a wVars fbase pbase base index pbase' : ℕ}
    (sizes : AccSizes G Ms lays words Z S hold cap pq hT hT2 a wVars fbase pbase base index)
    (hX : X.sponge = Duplex.v1) (hc : TowerCoords Z) (hν : ν ≤ 64)
    (hQ : Z.acc.arity ^ Z.accHeight < Q) (hleaves : 2 ^ ν ≤ Z.acc.arity ^ Z.accHeight)
    (hS : ∀ kind, S kind = ((𝐗).cs kind).toSystem)
    (long : ∀ kind, ((𝐗).cs kind).longest ≤ 7) (g : Fq4 Q r)
    (evaluates : ∀ kind, EvaluatesOn g ((𝐑).steps kind).step.code) (two : (2 : 𝐄) ≠ 0)
    (apart : 𝐖 + 2 * pointWidth (ℓ₀ + ℓ₁) ν ≤ pbase')
    (inside : pbase' + 2 * pointWidth (ℓ₀ + ℓ₁) ν ≤ 2 ^ wVars)
    (before : 𝐖 + 2 * pointWidth (ℓ₀ + ℓ₁) ν ≤ fbase)
    (off : fbase + firstWidth ℓz a ≤ pbase' ∨ pbase' + 2 * pointWidth (ℓ₀ + ℓ₁) ν ≤ fbase)
    (f : ℕ × (𝐑).types.State × (𝐑).types.State ×
      (CircuitKind → Option (AccEntry r Z.acc.digest (ℓ₀ + ℓ₁) ν ℓz)) ×
      (CircuitKind → (Fin ν → Bool) → Fq4 Q r)) (m : Slots ℕ × (ℕ → ZMod Q)) {x : ℕ}
    (first : x < fbase ∨ fbase + firstWidth ℓz a ≤ x)
    (run : x < pbase' ∨ pbase' + 2 * pointWidth (ℓ₀ + ℓ₁) ν ≤ x) :
    ((pointSetup G Ms lays words Z S hold (Ds := Ds) (hq := hq) sizes hX hc hν hQ hleaves hS long g
        evaluates two).moved (swapPerm (𝐖) pbase' (2 * pointWidth (ℓ₀ + ℓ₁) ν) apart)
        (swapPerm_within apart inside)).table f m x =
      algebraMap (ZMod Q) 𝐄 (m.2 (swapCells (𝐖) pbase' (2 * pointWidth (ℓ₀ + ℓ₁) ν) x)) := by
  change algebraMap (ZMod Q) 𝐄 (accTable a fbase (hostedFirst a f.2.2.2.1)
    (pointTable 𝐖 (hostedFirst a f.2.2.2.1) m.2)
    (swapCells (𝐖) pbase' (2 * pointWidth (ℓ₀ + ℓ₁) ν) x)) = _
  by_cases lane : 𝐖 ≤ x ∧ x < 𝐖 + 2 * pointWidth (ℓ₀ + ℓ₁) ν
  · rw [swapCells_first lane, accTable_apart _ (by omega), pointTable_outside _ (by omega)]
  · rw [swapCells_off (by omega) run, accTable_apart _ first, pointTable_outside _ (by omega)]


variable [DecidableEq (Fq4 Q r)]

/-- **Completeness of the game of the moved register, on a permutation `O`.** Under the
hypotheses of `hiddenRegister_complete_on`, for any rearrangement `σ` of the cells of the
table, the prover of `hiddenRegister_honest_at_on` is accepted by the game of the moved
register at every challenge. Its main table is `hiddenTable` with cell `x` holding the content
of cell `σ x`. The accepted transcript has what `hiddenRegister_complete_on` states. -/
theorem hiddenRegister_moved_complete_on [CloseMode Z.acc]
    {a wVars fbase pbase base index lo hi tbase rows cubeBase : ℕ}
    (sizes : AccSizes G Ms lays words Z S hold cap pq hT hT2 a wVars fbase pbase base index)
    (hidden : HiddenSizes G Ms lays words Z S hold cap pq hT hT2 a wVars fbase pbase base index)
    (trees : TreeSizes (ℓ₀ + ℓ₁) ν wVars index lo hi tbase)
    (map : CellMap G Ms lays words Z cap pq a wVars fbase pbase base lo hi tbase rows cubeBase)
    (hX : X.sponge = Duplex.v1) (hc : TowerCoords Z) (hν : ν ≤ 64)
    (hQ : Z.acc.arity ^ Z.accHeight < Q) (hleaves : 2 ^ ν ≤ Z.acc.arity ^ Z.accHeight)
    (hS : ∀ kind, S kind = ((𝐗).cs kind).toSystem)
    (long : ∀ kind, ((𝐗).cs kind).longest ≤ 7) (g : Fq4 Q r)
    (evaluates : ∀ kind, EvaluatesOn g ((𝐑).steps kind).step.code) (two : (2 : 𝐄) ≠ 0)
    (cubed : ∀ kind, ((𝐗).cs kind).cubedLongest 3 ≤ 3)
    (nodes : Function.Injective fun j : Fin (2 ^ ℓz) => g ^ j.val)
    (own : ∀ P : ClosePublic (Fq4 Q r) 𝐁.zw (ℓ₀ + ℓ₁) ν pq,
      𝐇 + hiddenWidth Z cap pq hT hT2 (𝐑).scheme.key P ≤ pbase)
    (lane : ∀ V : (𝐑).CompactView Ds (Slots ℕ) 𝐄,
      (hiddenLane G Ms lays words Z S hold cap pq Ds hq hT hT2 a fbase pbase V).rows.length ≤
        rows)
    (queries : pbase + 2 * pq ≤ base) (blocks : base + 2 * (cap + 1) * 2 ^ ℓz ≤ fbase)
    (terms : ∀ kind, ∀ T ∈ ((𝐗).cs kind).terms, T.2 ≠ [])
    (σ : Equiv.Perm ℕ) (within : ∀ x, σ x < 2 ^ wVars ↔ x < 2 ^ wVars)
    (O : RoK.Block (ZMod Q) 12 4 → RoK.Block (ZMod Q) 12 4)
    (same : CloseMode.Hashed Z.acc (O = Duplex.poseidonZ Q))
    (claim : (𝐑).DirectCloseClaim Ds) {p : DirectCloseProof (𝐑).types (𝐑).shape
      (SpotOpenings (𝐑).steps Ds)} (proof : claim.proof = some p)
    (accepts : (𝐑).DirectCloseAccepts Ds (O) claim)
    (fits : AccClaimFitsOn G Ms lays words Z S hold cap a O claim) :
    CanEnsure ((hiddenRegister G Ms lays words Z S hold (Ds := Ds) (hq := hq) sizes hidden trees
        hX hc hν
      hQ hleaves hS long g evaluates two cubed
      (cubeAt (Register.cubeCell (fun kind => (𝐗).cs kind) (fun _ => cap + 1) rows cubeBase))
      (hiddenCube G Ms lays words Z cap rows cubeBase)).moved σ within).game fun res =>
        ∃ T, res = some T ∧
      T.close.claim = routedClaim G Ms lays words Z S hold
        (coinClaim G Ms lays words Z S hold O T.coins.lists claim) ∧
      T.word = accWords G Ms lays words Z S hold p.close ∧
      (𝐑).DirectCloseRelaxed Ds O T.coins.lists T.close.claim ∧
      SpotChecked T ∧ PathsHashOn O T.close ∧
      ∀ O', AccOpensOn G Ms lays words Z S hold O O' p.close → PathsHashOn O' T.close := by
  refine DirectCloseCoin.Sided.moved_complete_coins _ σ within
    (hiddenRegister_lossless G Ms lays words Z S hold (Ds := Ds) (hq := hq) sizes hidden trees hX
      hc hν hQ hleaves hS long g evaluates two cubed _ _)
    (claim.steps, claim.z0, claim.zn, accEntries G Ms lays words Z S hold g p.close,
      accWords G Ms lays words Z S hold p.close)
    (fun T => T.close.claim = routedClaim G Ms lays words Z S hold
        (coinClaim G Ms lays words Z S hold O T.coins.lists claim) ∧
      T.word = accWords G Ms lays words Z S hold p.close ∧
      (𝐑).DirectCloseRelaxed Ds O T.coins.lists T.close.claim ∧
      SpotChecked T ∧ PathsHashOn O T.close ∧
      ∀ O', AccOpensOn G Ms lays words Z S hold O O' p.close → PathsHashOn O' T.close)
    fun x point => ?_
  obtain ⟨m, each⟩ := hiddenRegister_honest_at_on G Ms lays words Z S hold sizes hidden trees map
      hX hc hν hQ
    hleaves hS long g evaluates two cubed nodes own lane queries blocks terms O same
    claim proof accepts fits ((𝐑).placesAt Ds x.lists) point
  refine ⟨m, fun batch => ⟨(each batch).1, (each batch).2.1, (each batch).2.2.1, rfl, ?_, ?_,
    (each batch).2.2.2.1, (each batch).2.2.2.2⟩⟩
  · exact (each batch).2.2.1.symm ▸ coinClaim_relaxed G Ms lays words Z S hold hleaves hS _ claim
      accepts (fun p' held => (fits p' held).2.2) x.lists
  · intro kind inst w c entry far
    have word := accWords_entry G Ms lays words Z S hold g p.close a kind entry
    have same : accWords G Ms lays words Z S hold p.close kind =
        ((𝐑).steps kind).step.code.encode w := word
    change _ < hammingDist (accWords G Ms lays words Z S hold p.close kind) _ at far
    rw [same, hammingDist_self] at far
    exact absurd far (Nat.not_lt_zero _)

/-- **Completeness of the game of the moved register**, on Poseidon2: under the hypotheses of
`hiddenRegister_complete`, for any rearrangement `σ` of the cells of the table, the game of
the moved register accepts with probability 1, under the strategy `ensuring`, a transcript
with what `hiddenRegister_complete` states. -/
theorem hiddenRegister_moved_complete [CloseMode Z.acc]
    {a wVars fbase pbase base index lo hi tbase rows cubeBase : ℕ}
    (sizes : AccSizes G Ms lays words Z S hold cap pq hT hT2 a wVars fbase pbase base index)
    (hidden : HiddenSizes G Ms lays words Z S hold cap pq hT hT2 a wVars fbase pbase base index)
    (trees : TreeSizes (ℓ₀ + ℓ₁) ν wVars index lo hi tbase)
    (map : CellMap G Ms lays words Z cap pq a wVars fbase pbase base lo hi tbase rows cubeBase)
    (hX : X.sponge = Duplex.v1) (hc : TowerCoords Z) (hν : ν ≤ 64)
    (hQ : Z.acc.arity ^ Z.accHeight < Q) (hleaves : 2 ^ ν ≤ Z.acc.arity ^ Z.accHeight)
    (hS : ∀ kind, S kind = ((𝐗).cs kind).toSystem)
    (long : ∀ kind, ((𝐗).cs kind).longest ≤ 7) (g : Fq4 Q r)
    (evaluates : ∀ kind, EvaluatesOn g ((𝐑).steps kind).step.code) (two : (2 : 𝐄) ≠ 0)
    (cubed : ∀ kind, ((𝐗).cs kind).cubedLongest 3 ≤ 3)
    (nodes : Function.Injective fun j : Fin (2 ^ ℓz) => g ^ j.val)
    (own : ∀ P : ClosePublic (Fq4 Q r) 𝐁.zw (ℓ₀ + ℓ₁) ν pq,
      𝐇 + hiddenWidth Z cap pq hT hT2 (𝐑).scheme.key P ≤ pbase)
    (lane : ∀ V : (𝐑).CompactView Ds (Slots ℕ) 𝐄,
      (hiddenLane G Ms lays words Z S hold cap pq Ds hq hT hT2 a fbase pbase V).rows.length ≤
        rows)
    (queries : pbase + 2 * pq ≤ base) (blocks : base + 2 * (cap + 1) * 2 ^ ℓz ≤ fbase)
    (terms : ∀ kind, ∀ T ∈ ((𝐗).cs kind).terms, T.2 ≠ [])
    (σ : Equiv.Perm ℕ) (within : ∀ x, σ x < 2 ^ wVars ↔ x < 2 ^ wVars)
    (claim : (𝐑).DirectCloseClaim Ds) {p : DirectCloseProof (𝐑).types (𝐑).shape
      (SpotOpenings (𝐑).steps Ds)} (proof : claim.proof = some p)
    (accepts : (𝐑).DirectCloseAccepts Ds (Duplex.poseidonZ Q) claim)
    (fits : AccClaimFits G Ms lays words Z S hold cap a claim) :
    prob (ensuring fun res => ∃ T, res = some T ∧
          T.close.claim = routedClaim G Ms lays words Z S hold
            (coinClaim G Ms lays words Z S hold (Duplex.poseidonZ Q) T.coins.lists claim) ∧
          T.word = accWords G Ms lays words Z S hold p.close ∧
          (𝐑).DirectCloseRelaxed Ds (Duplex.poseidonZ Q) T.coins.lists T.close.claim ∧
          SpotChecked T)
        ((hiddenRegister G Ms lays words Z S hold (Ds := Ds) (hq := hq) sizes hidden trees hX hc
            hν
      hQ hleaves hS long g evaluates two cubed
      (cubeAt (Register.cubeCell (fun kind => (𝐗).cs kind) (fun _ => cap + 1) rows cubeBase))
      (hiddenCube G Ms lays words Z cap rows cubeBase)).moved σ within).game
        (fun res => ∃ T, res = some T ∧
          T.close.claim = routedClaim G Ms lays words Z S hold
            (coinClaim G Ms lays words Z S hold (Duplex.poseidonZ Q) T.coins.lists claim) ∧
          T.word = accWords G Ms lays words Z S hold p.close ∧
          (𝐑).DirectCloseRelaxed Ds (Duplex.poseidonZ Q) T.coins.lists T.close.claim ∧
          SpotChecked T) = 1 :=
  ((hiddenRegister_moved_complete_on G Ms lays words Z S hold sizes hidden trees map hX hc hν hQ
    hleaves hS long g evaluates two cubed nodes own lane queries blocks terms σ within
    (Duplex.poseidonZ Q) (.of rfl)
    claim proof accepts fits).mono fun _ ⟨T, e, claimed, word, relaxed, spot, _⟩ =>
      ⟨T, e, claimed, word, relaxed, spot⟩).prob_one

end ProtogaLattice.Exec.Circuit.TwoSlotStep
