import ProtogaLattice.Proofs.IVC.Scheme.DirectCloseRegister.HiddenSolved
import ProtogaLattice.Proofs.IVC.Scheme.DirectCloseRegister.AccSetupTable
import ProtogaLattice.Proofs.IVC.Scheme.TwoSlotRDirectCloseSolvedSized

/-!
# The register with committed points reads its main table below `2^wVars` alone

Decision record: `paper/decisions/DR-051-final-proof-size-reduction.md`, section 20.

The main message of `pointSetup` holds a table on `ℕ`. The body reads the packed table below
`2^wVars` (`accBody_congr`), the table committed with the main message is the main table, and
each of the four sums of `hiddenShared` reads the packed table through sums over `2^wVars`
cells (`rowValue`, `cubeTable`). So the register `hiddenSolved` does not tell a main table
from its first `2^wVars` cells.

* `rowValue_congr`, `cubeTable_congr`: the values that weights read from two tables that agree
  below `2^w` are the same.
* `hiddenTruth_congr`, `hiddenRound_congr`: **the four sums and their rounds are those of a
  main table that gives the same packed table below `2^wVars`.**
* `packed_cut`: the packed table of a cut main table is the packed table, below `2^wVars`.
* `hiddenSolved_reads`: **the map that cuts the main table at `2^wVars` is one that
  `hiddenSolved` does not tell from the identity** (`DirectCloseCoin.Solved.Reads`).
-/

namespace ProtogaLattice.Exec.Circuit.TwoSlotStep

open ProtogaLattice.Relations ProtogaLattice.Protocols.TwoSlot ProtogaLattice.Exec.IVC
open ProtogaLattice.Protocols ProtogaLattice.Protocols.IVC ProtogaLattice.Math
open ProtogaLattice.Protocols.HashAccumulation
open ProtogaLattice.Protocols.HashAccumulation.CompiledStep
open ProtogaLattice.Exec.IVC.LaneTwoSlotIVC ProtogaLattice.RoK ProtogaLattice.RoK.Code
open ProtogaLattice.RoK.HashTree ProtogaLattice.Compression ProtogaLattice.Compression.Lib
open ProtogaLattice.Compression.Game
open ProtogaLattice.Exec.IVC.DirectFresh ProtogaLattice.Exec.IVC.DirectFresh.SharedLane
open ProtogaLattice.Exec.IVC.LaneTwoSlotIVC.VariantR

local notation "Q" => Params.v1Modulus

attribute [local instance high] neZero_64

attribute [local instance] fact_five_lt_v1

section Values

variable {q r : ℕ} [NeZero q] [Fact q.Prime] [Fact (NonSquare q r)] [Fact (TowerNonSquare q r)]

/-- The value that two weights read from two tables that agree below `2^w` is the same. -/
theorem rowValue_congr (w : ℕ) {T T' : ℕ → Fq2 q r} (same : ∀ x < 2 ^ w, T x = T' x)
    (y : Fin 2 → ℕ → ℕ → Fq2 q r) : rowValue w T y = rowValue w T' y := by
  funext i
  unfold rowValue
  exact Finset.sum_congr rfl fun e _ => by
    rw [cubeSum_congr w fun x below => by rw [same x below]]

end Values

variable {r M κ ℓ₀ ℓ₁ ℓz ℓ₂ t : ℕ} [Fact (NonSquare Q r)] [Fact (TowerNonSquare Q r)]
  {X : LaneTwoSlotIVC Q r 64 M κ ℓ₀ ℓ₁ ℓz 4 ℓ₂ t} {h8 : 4 + 4 < 2 ^ ℓz}
  {ν lam l₂ sp tq ρ : ℕ}
  (G : ∀ kind, FoldGadget (stepShape X h8) kind) (Ms : CircuitKind → SideGadget)
  (lays : Slots (LaneLayoutC ℓz (2 ^ ℓ₁) 64)) (words : Slots (List ℕ))
  (Z : CompiledStep (ZMod Q) (Fq4 Q r) 4 (ℓ₀ + ℓ₁) (4 + 4) (2 ^ ℓz) ν lam l₂ sp tq ρ)
  (S : CircuitKind → EquationSystem (ZMod Q) (ℓ₀ + ℓ₁) (4 + 4) (2 ^ ℓz)) (hold : 0 < l₂)
  (cap pq : ℕ) (Ds : CircuitKind → SpotDecider (ZMod Q) 4)
  (hq : ∀ kind, (Ds kind).queries = pq)

local notation "𝐑" => rVariant X h8 G (rConsts X (CompiledStep.accLen Z)) Ms lays words Z S hold
local notation "𝐗" => rStepIVC X h8 G (rConsts X (CompiledStep.accLen Z)) Ms lays words
local notation "𝐖" => closeInputWidth r κ ℓ₀ ℓ₁ ℓ₂ t Z.acc 4 cap Z.accHeight pq
local notation "𝐄" => Fq2 Q r

/-- The table of cubes that weights read from two tables that agree below `2^wVars` is the
same. -/
theorem cubeTable_congr (m wVars : ℕ) {T T' : ℕ → 𝐄} (same : ∀ x < 2 ^ wVars, T x = T' x)
    (yc : Fin 2 → ℕ → ℕ → 𝐄) : cubeTable m wVars T yc = cubeTable m wVars T' yc := by
  funext i
  unfold cubeTable
  exact Finset.sum_congr rfl fun e _ => by
    rw [cubeSum_congr wVars fun x below => by rw [same x below]]

/-- **The four sums are those of a main table that gives the same packed table below
`2^wVars`.** -/
theorem hiddenTruth_congr (a wVars fbase lo hi tbase : ℕ) (g : Fq4 Q r)
    (ycube : CircuitKind → Fin 2 → ℕ → ℕ → 𝐄)
    (first : CircuitKind → Option (AccEntry r Z.acc.digest (ℓ₀ + ℓ₁) ν ℓz)) {W W' : ℕ → ZMod Q}
    (same : ∀ x < 2 ^ wVars, accTable a fbase first W x = accTable a fbase first W' x) :
    hiddenTruth G Ms lays words Z cap pq a wVars fbase lo hi tbase g ycube first W =
      hiddenTruth G Ms lays words Z cap pq a wVars fbase lo hi tbase g ycube first W' := by
  have cells : ∀ x < 2 ^ wVars, algebraMap (ZMod Q) 𝐄 (accTable a fbase first W x) =
      algebraMap (ZMod Q) 𝐄 (accTable a fbase first W' x) := fun x below => by
    rw [same x below]
  unfold hiddenTruth hiddenBundleTruth hiddenEvalTruth
  simp only [rowValue_congr wVars cells, cubeTable_congr _ wVars cells]

/-- **The rounds of the four sums are those of a main table that gives the same packed table
below `2^wVars`.** -/
theorem hiddenRound_congr (a wVars fbase lo hi tbase : ℕ) (g : Fq4 Q r)
    (ycube : CircuitKind → Fin 2 → ℕ → ℕ → 𝐄)
    (first : CircuitKind → Option (AccEntry r Z.acc.digest (ℓ₀ + ℓ₁) ν ℓz)) {W W' : ℕ → ZMod Q}
    (same : ∀ x < 2 ^ wVars, accTable a fbase first W x = accTable a fbase first W' x) :
    hiddenRound G Ms lays words Z cap pq a wVars fbase lo hi tbase g ycube first W =
      hiddenRound G Ms lays words Z cap pq a wVars fbase lo hi tbase g ycube first W' := by
  have cells : ∀ x < 2 ^ wVars, algebraMap (ZMod Q) 𝐄 (accTable a fbase first W x) =
      algebraMap (ZMod Q) 𝐄 (accTable a fbase first W' x) := fun x below => by
    rw [same x below]
  unfold hiddenRound hiddenBundleRound hiddenEvalRound
  simp only [rowValue_congr wVars cells, cubeTable_congr _ wVars cells]

omit [Fact (NonSquare Q r)] [Fact (TowerNonSquare Q r)] in
/-- **The packed table of a cut main table is the packed table, below `2^wVars`.** -/
theorem packed_cut {D m : ℕ} (a fbase qbase wVars : ℕ)
    (first : CircuitKind → Option (AccEntry r D m ν ℓz)) (W : ℕ → ZMod Q) {x : ℕ}
    (below : x < 2 ^ wVars) :
    accTable a fbase first (pointTable qbase first (cutTable wVars W)) x =
      accTable a fbase first (pointTable qbase first W) x := by
  unfold accTable pointTable
  rw [cutTable_below W below]

variable {cap pq Ds hq} {hT : 0 < Z.acc.arity} {hT2 : 2 * Z.acc.arity ≤ Q}

/-- **The map that cuts the main table at `2^wVars` is one that `hiddenSolved` does not tell
from the identity**: it keeps the body, the depths, the first `2^wVars` cells of the table
committed with the main message, and the four sums with their rounds. -/
theorem hiddenSolved_reads [mode : CloseMode Z.acc]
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
    (ycube : CircuitKind → Fin 2 → ℕ → ℕ → 𝐄) (few : a ≤ 2) :
    (hiddenSolved G Ms lays words Z S hold (Ds := Ds) (hq := hq) sizes hidden trees hX hc hν hQ
      hleaves hS long g evaluates two short cube ycube few).Reads
        fun _ m => (m.1, cutTable wVars m.2) where
  body f m := accBody_congr G Ms lays words Z S hold sizes m.1 fun _ below =>
    packed_cut a fbase 𝐖 wVars (hostedFirst a f.2.2.2.1) m.2 below
  shown _ _ := rfl
  main _ m _ below := congrArg (algebraMap (ZMod Q) 𝐄) (cutTable_below m.2 below)
  sideTruth _ f _ m _ := hiddenTruth_congr G Ms lays words Z cap pq a wVars fbase lo hi tbase g
    ycube (hostedFirst a f.2.2.2.1) fun _ below =>
      packed_cut a fbase 𝐖 wVars (hostedFirst a f.2.2.2.1) m.2 below
  sideRound _ f _ m _ := hiddenRound_congr G Ms lays words Z cap pq a wVars fbase lo hi tbase g
    ycube (hostedFirst a f.2.2.2.1) fun _ below =>
      packed_cut a fbase 𝐖 wVars (hostedFirst a f.2.2.2.1) m.2 below

end ProtogaLattice.Exec.Circuit.TwoSlotStep
