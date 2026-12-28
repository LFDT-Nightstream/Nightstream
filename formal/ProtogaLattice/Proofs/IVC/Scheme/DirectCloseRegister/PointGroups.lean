import ProtogaLattice.Proofs.IVC.Scheme.DirectCloseRegister.HiddenSetup
import ProtogaLattice.Proofs.IVC.Scheme.TwoSlotRDirectCloseGroups

/-!
# The two committed tables of the setup with committed points

Decision record: `paper/decisions/DR-051-final-proof-size-reduction.md`, section 18.

The packed table of `pointSetup` is the first message's cells on the cells of the first table
and of the points, and the main message's table at every other cell (`accTable`,
`pointTable`). Here it is written as two tables (`DirectCloseCoin.Groups`). The table
committed with the first message holds the first message's cells and zero elsewhere. The table
committed with the main message is the main message's table of cells of `ℤ_q` at every cell,
the cells of the first table and of the points included: the prover chooses all of it after
the coins.

* `earlyCell`: **the cells read from the first message**: the first table's and the points'.
* `earlyCell_swapped`: with the points' cells exchanged with those after the first table,
  they are one run of cells.
* `pointGroups`: **the two tables.**
* `pointGroups_group_off`: the table committed with the first message is zero at every cell
  that is not read from it.
* `pointGroups_main_free`: **every table of cells of `ℤ_q` is the main table of a main
  message**, with any depths.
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

/-- **The cells that the setup with committed points reads from the first message**: the
`firstWidth ℓz a` cells of the first table from `fbase`, and the `2 · pointWidth m ν` cells of
the points from `qbase`. -/
def earlyCell (a fbase qbase m ν ℓz x : ℕ) : Bool :=
  decide (fbase ≤ x ∧ x < fbase + firstWidth ℓz a) ||
    decide (qbase ≤ x ∧ x < qbase + 2 * pointWidth m ν)

/-- **With the points' cells exchanged with the cells after the first table, the cells read
from the first message are one run**: the first table and then the points, from `fbase`. -/
theorem earlyCell_swapped {a fbase qbase m ν ℓz : ℕ}
    (before : qbase + 2 * pointWidth m ν ≤ fbase) (x : ℕ) :
    earlyCell a fbase qbase m ν ℓz
        (swapCells qbase (fbase + firstWidth ℓz a) (2 * pointWidth m ν) x) =
      decide (fbase ≤ x ∧ x < fbase + firstWidth ℓz a + 2 * pointWidth m ν) := by
  rw [Bool.eq_iff_iff]
  unfold earlyCell swapCells
  simp only [Bool.or_eq_true, decide_eq_true_eq]
  split_ifs <;> omega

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
local notation "𝐖" => closeInputWidth r κ ℓ₀ ℓ₁ ℓ₂ t Z.acc 4 cap Z.accHeight pq
local notation "𝐄" => Fq2 Q r

variable {hT : 0 < Z.acc.arity} {hT2 : 2 * Z.acc.arity ≤ Q}

/-- **The two committed tables of `pointSetup`.** The table committed with the first message
is the setup's table over the zero main table: the first message's cells on the cells of
`earlyCell`. The table committed with the main message is the image of the main message's
table of cells of `ℤ_q`, at every cell. -/
noncomputable def pointGroups [mode : CloseMode Z.acc] {a wVars fbase pbase base index : ℕ}
    (sizes : AccSizes G Ms lays words Z S hold cap pq hT hT2 a wVars fbase pbase base index)
    (hX : X.sponge = Duplex.v1) (hc : TowerCoords Z) (hν : ν ≤ 64)
    (hQ : Z.acc.arity ^ Z.accHeight < Q) (hleaves : 2 ^ ν ≤ Z.acc.arity ^ Z.accHeight)
    (hS : ∀ kind, S kind = ((𝐗).cs kind).toSystem)
    (long : ∀ kind, ((𝐗).cs kind).longest ≤ 7) (g : Fq4 Q r)
    (evaluates : ∀ kind, EvaluatesOn g ((𝐑).steps kind).step.code) (two : (2 : 𝐄) ≠ 0) :
    (pointSetup G Ms lays words Z S hold (Ds := Ds) (hq := hq) sizes hX hc hν hQ hleaves hS long
      g evaluates two).Groups where
  early := earlyCell a fbase 𝐖 (ℓ₀ + ℓ₁) ν ℓz
  group f x := algebraMap (ZMod Q) 𝐄 (accTable a fbase (hostedFirst a f.2.2.2.1)
    (pointTable 𝐖 (hostedFirst a f.2.2.2.1) 0) x)
  main m x := algebraMap (ZMod Q) 𝐄 (m.2 x)
  reads f m := funext fun x => by
    change algebraMap (ZMod Q) 𝐄 _ = _
    unfold mergeTable earlyCell accTable pointTable
    by_cases first : fbase ≤ x ∧ x < fbase + firstWidth ℓz a
    · simp [first]
    · by_cases points : 𝐖 ≤ x ∧ x < 𝐖 + 2 * pointWidth (ℓ₀ + ℓ₁) ν
      · simp [first, points]
      · simp [first, points]

/-- **The table committed with the first message is zero at every cell that is not read from
it.** -/
theorem pointGroups_group_off [mode : CloseMode Z.acc] {a wVars fbase pbase base index : ℕ}
    (sizes : AccSizes G Ms lays words Z S hold cap pq hT hT2 a wVars fbase pbase base index)
    (hX : X.sponge = Duplex.v1) (hc : TowerCoords Z) (hν : ν ≤ 64)
    (hQ : Z.acc.arity ^ Z.accHeight < Q) (hleaves : 2 ^ ν ≤ Z.acc.arity ^ Z.accHeight)
    (hS : ∀ kind, S kind = ((𝐗).cs kind).toSystem)
    (long : ∀ kind, ((𝐗).cs kind).longest ≤ 7) (g : Fq4 Q r)
    (evaluates : ∀ kind, EvaluatesOn g ((𝐑).steps kind).step.code) (two : (2 : 𝐄) ≠ 0)
    (f : (pointSetup G Ms lays words Z S hold (Ds := Ds) (hq := hq) sizes hX hc hν hQ hleaves hS
      long g evaluates two).First) {x : ℕ}
    (late : (pointGroups G Ms lays words Z S hold (Ds := Ds) (hq := hq) sizes hX hc hν hQ hleaves
      hS long g evaluates two).early x = false) :
    (pointGroups G Ms lays words Z S hold (Ds := Ds) (hq := hq) sizes hX hc hν hQ hleaves hS long
      g evaluates two).group f x = 0 := by
  have off : ¬(fbase ≤ x ∧ x < fbase + firstWidth ℓz a) ∧
      ¬(𝐖 ≤ x ∧ x < 𝐖 + 2 * pointWidth (ℓ₀ + ℓ₁) ν) := by
    simpa [pointGroups, earlyCell] using late
  change algebraMap (ZMod Q) 𝐄 _ = 0
  unfold accTable pointTable
  rw [ite_eq_right off.1, ite_eq_right off.2]
  exact map_zero _

/-- **Every table of cells of `ℤ_q` is the main table of a main message**, with any depths
shown. The prover chooses the main table at every cell, the cells read from the first message
included. -/
theorem pointGroups_main_free [mode : CloseMode Z.acc] {a wVars fbase pbase base index : ℕ}
    (sizes : AccSizes G Ms lays words Z S hold cap pq hT hT2 a wVars fbase pbase base index)
    (hX : X.sponge = Duplex.v1) (hc : TowerCoords Z) (hν : ν ≤ 64)
    (hQ : Z.acc.arity ^ Z.accHeight < Q) (hleaves : 2 ^ ν ≤ Z.acc.arity ^ Z.accHeight)
    (hS : ∀ kind, S kind = ((𝐗).cs kind).toSystem)
    (long : ∀ kind, ((𝐗).cs kind).longest ≤ 7) (g : Fq4 Q r)
    (evaluates : ∀ kind, EvaluatesOn g ((𝐑).steps kind).step.code) (two : (2 : 𝐄) ≠ 0)
    (f : (pointSetup G Ms lays words Z S hold (Ds := Ds) (hq := hq) sizes hX hc hν hQ hleaves hS
      long g evaluates two).First) (depths : Slots ℕ) (W : ℕ → ZMod Q) :
    ∃ m : (pointSetup G Ms lays words Z S hold (Ds := Ds) (hq := hq) sizes hX hc hν hQ hleaves
        hS long g evaluates two).Main,
      (pointSetup G Ms lays words Z S hold (Ds := Ds) (hq := hq) sizes hX hc hν hQ hleaves hS
        long g evaluates two).shown f m = depths ∧
      (pointGroups G Ms lays words Z S hold (Ds := Ds) (hq := hq) sizes hX hc hν hQ hleaves hS
        long g evaluates two).main m = fun x => algebraMap (ZMod Q) 𝐄 (W x) :=
  ⟨(depths, W), rfl, rfl⟩

end ProtogaLattice.Exec.Circuit.TwoSlotStep
