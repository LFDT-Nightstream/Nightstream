import ProtogaLattice.Proofs.IVC.Scheme.DirectCloseRegister.HiddenSolved
import ProtogaLattice.Proofs.IVC.Scheme.TwoSlotRDirectCloseSolvedMoved
import ProtogaLattice.Proofs.IVC.Scheme.TwoSlotRDirectCloseSolvedOutput

/-!
# The register with committed points and every reduction of its message, with the points'
cells in another place

Decision record: `paper/decisions/DR-051-final-proof-size-reduction.md`, section 16.
`hiddenSolved` is the register with committed points whose message has every reduction of
section 13. `Solved.moved` puts it on a setup whose cells are rearranged, as section 15 does
for `hiddenRegister`. Its batch and weights are those of `hiddenRegister`, so the honest table
of `hiddenRegister` clears it, and its game on the rearranged cells accepts the honest prover.

* `solvedNamed_card`, `solvedPointsShape_named`: **the message of values has `25 + 16 a`
  elements of the opening field**, as a type and as the count `solvedPointsShape` takes.
* `hiddenSolved_clears`: **a table clears the register exactly when it clears
  `hiddenRegister`.**
* `hiddenSolved_moved_complete_on`, `hiddenSolved_moved_complete`: **completeness of the moved
  register's game**, with probability 1, for the claims of `hiddenRegister_complete`.
-/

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

omit [Fact (NonSquare Q r)] [Fact (TowerNonSquare Q r)] in
/-- **The message of values of `hiddenSolved` is `25 + 16 a` elements of the opening field**,
for `a` hosted kinds. -/
theorem solvedNamed_card (a : ℕ) :
    Fintype.card (SolvedNamed r a) = Fintype.card 𝐄 ^ (25 + 16 * a) := by
  simp only [Fintype.card_prod, Fintype.card_pi, Finset.prod_const, Finset.card_univ,
    Fintype.card_fin, ← pow_mul, ← pow_add]
  congr 1
  ring

/-- **The count of `solvedPointsShape` takes that number for the message of values.** -/
theorem solvedPointsShape_named (a : ℕ) : (solvedPointsShape a).named = 25 + 16 * a := by
  change 14 + 8 * a + 3 + 2 * a + 2 * 4 + (2 + 4) * a = _
  ring

/-- **A table clears the register `hiddenSolved` exactly when it clears `hiddenRegister`**:
the two have one batch and the same weights. -/
theorem hiddenSolved_clears [mode : CloseMode Z.acc]
    {a wVars fbase pbase base index lo hi tbase : ℕ}
    (sizes : AccSizes G Ms lays words Z S hold cap pq hT hT2 a wVars fbase pbase base index)
    (hidden : HiddenSizes G Ms lays words Z S hold cap pq hT hT2 a wVars fbase pbase base index)
    (trees : TreeSizes (ℓ₀ + ℓ₁) ν wVars index lo hi tbase)
    (hX : X.sponge = Duplex.v1) (hc : TowerCoords Z) (hν : ν ≤ 64)
    (hQ : Z.acc.arity ^ Z.accHeight < Q) (hleaves : 2 ^ ν ≤ Z.acc.arity ^ Z.accHeight)
    (hS : ∀ kind, S kind = ((𝐗).cs kind).toSystem)
    (long : ∀ kind, ((𝐗).cs kind).longest ≤ 7) (g : Fq4 Q r)
    (evaluates : ∀ kind, EvaluatesOn g ((𝐑).steps kind).step.code) (two : (2 : 𝐄) ≠ 0)
    (short : ∀ kind, ((𝐗).cs kind).cubedLongest 3 ≤ 3) (cube : Fin 3 → ℕ → ℕ → 𝐄)
    (ycube : CircuitKind → Fin 2 → ℕ → ℕ → 𝐄) (few : a ≤ 2)
    (pl : ∀ kind, Fin (Ds kind).queries → Fin ν → Bool)
    (f : (pointSetup G Ms lays words Z S hold (Ds := Ds) (hq := hq) sizes hX hc hν hQ hleaves hS
      long g evaluates two).First) (point : Fin ℓz → 𝐄)
    (m : (pointSetup G Ms lays words Z S hold (Ds := Ds) (hq := hq) sizes hX hc hν hQ hleaves hS
      long g evaluates two).Main) (batch' : 𝐄) :
    (hiddenSolved G Ms lays words Z S hold (Ds := Ds) (hq := hq) sizes hidden trees hX hc hν hQ
      hleaves hS long g evaluates two short cube ycube few).split.base.Clears pl f point m
        batch' ↔
      (hiddenRegister G Ms lays words Z S hold (Ds := Ds) (hq := hq) sizes hidden trees hX hc hν
        hQ hleaves hS long g evaluates two short cube ycube).Clears pl f point m batch' :=
  hiddenMerged_clears G Ms lays words Z S hold sizes hidden trees hX hc hν hQ hleaves hS long g
    evaluates two short cube ycube few pl f point m batch'

variable [DecidableEq (Fq4 Q r)]

/-- **Completeness of the game of the moved register, on a permutation `O`.** Under the
hypotheses of `hiddenRegister_complete_on`, for any rearrangement `σ` of the cells of the
table, the prover of `hiddenRegister_honest_at_on` is accepted by the game of `hiddenSolved`
on the moved setup at every challenge. Its main table is `hiddenTable` with cell `x` holding
the content of cell `σ x`. The accepted transcript has what `hiddenRegister_complete_on`
states. No table is assumed. -/
theorem hiddenSolved_moved_complete_on [CloseMode Z.acc]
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
    (cubed : ∀ kind, ((𝐗).cs kind).cubedLongest 3 ≤ 3) (few : a ≤ 2)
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
    CanEnsure ((hiddenSolved G Ms lays words Z S hold (Ds := Ds) (hq := hq) sizes hidden trees hX hc hν
      hQ hleaves hS long g evaluates two cubed
      (cubeAt (Register.cubeCell (fun kind => (𝐗).cs kind) (fun _ => cap + 1) rows cubeBase))
      (hiddenCube G Ms lays words Z cap rows cubeBase) few).moved σ within).game fun res =>
        ∃ T, res = some T ∧
      T.close.claim = routedClaim G Ms lays words Z S hold
        (coinClaim G Ms lays words Z S hold O T.coins.lists claim) ∧
      T.word = accWords G Ms lays words Z S hold p.close ∧
      (𝐑).DirectCloseRelaxed Ds O T.coins.lists T.close.claim ∧
      SpotChecked T ∧ PathsHashOn O T.close ∧
      ∀ O', AccOpensOn G Ms lays words Z S hold O O' p.close → PathsHashOn O' T.close := by
  refine DirectCloseCoin.Solved.moved_complete_coins
    (hiddenSolved_lossless G Ms lays words Z S hold (Ds := Ds) (hq := hq) sizes hidden trees hX
      hc hν hQ hleaves hS long g evaluates two cubed _ _ few)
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
  refine ⟨m, fun batch => ⟨(hiddenSolved_clears G Ms lays words Z S hold sizes hidden trees hX hc
    hν hQ hleaves hS long g evaluates two cubed _ _ few _ _ point m batch).mpr (each batch).1,
    (each batch).2.1, (each batch).2.2.1, rfl, ?_, ?_,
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
`hiddenSolved` on the moved setup accepts with probability 1, under the strategy `ensuring`, a
transcript with what `hiddenRegister_complete` states. -/
theorem hiddenSolved_moved_complete [CloseMode Z.acc]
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
    (cubed : ∀ kind, ((𝐗).cs kind).cubedLongest 3 ≤ 3) (few : a ≤ 2)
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
        ((hiddenSolved G Ms lays words Z S hold (Ds := Ds) (hq := hq) sizes hidden trees hX hc hν
      hQ hleaves hS long g evaluates two cubed
      (cubeAt (Register.cubeCell (fun kind => (𝐗).cs kind) (fun _ => cap + 1) rows cubeBase))
      (hiddenCube G Ms lays words Z cap rows cubeBase) few).moved σ within).game
        (fun res => ∃ T, res = some T ∧
          T.close.claim = routedClaim G Ms lays words Z S hold
            (coinClaim G Ms lays words Z S hold (Duplex.poseidonZ Q) T.coins.lists claim) ∧
          T.word = accWords G Ms lays words Z S hold p.close ∧
          (𝐑).DirectCloseRelaxed Ds (Duplex.poseidonZ Q) T.coins.lists T.close.claim ∧
          SpotChecked T) = 1 :=
  ((hiddenSolved_moved_complete_on G Ms lays words Z S hold sizes hidden trees map hX hc hν hQ
    hleaves hS long g evaluates two cubed few nodes own lane queries blocks terms σ within
    (Duplex.poseidonZ Q) (.of rfl)
    claim proof accepts fits).mono fun _ ⟨T, e, claimed, word, relaxed, spot, _⟩ =>
      ⟨T, e, claimed, word, relaxed, spot⟩).prob_one

end ProtogaLattice.Exec.Circuit.TwoSlotStep
