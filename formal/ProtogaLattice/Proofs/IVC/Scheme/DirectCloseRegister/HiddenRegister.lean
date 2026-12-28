import ProtogaLattice.Proofs.IVC.Scheme.DirectCloseRegister.HiddenBatch
import ProtogaLattice.Proofs.IVC.Scheme.DirectCloseRegister.HiddenTrees
import ProtogaLattice.Proofs.IVC.Scheme.DirectCloseRegister.AccCubedRegister

/-!
# The batch of the register that keeps each accumulator's points committed, of degree 4

Decision record: `paper/decisions/DR-051-final-proof-size-reduction.md`, section 10. The batch
that reads no accumulator point (`hiddenBatch`) is extended twice:

* by the three cube members and the two tower members of the register of degree 4
  (`AccRegister.towerCubes`), so that every row has degree at most 3;
* by the two tie members of the eight trees of the points (`Extension.ties`), and by three
  members for each kind that have no row and name the six tables that the register's sums
  read (`leafMember`).

* `Extension.members_degree`: the rows of an extended batch have the degree of its parts.
* `TreeSizes`: what the trees' layout needs of the sizes.
* `hiddenCubes`, `hiddenTies`, `hiddenFull`: **the batch**, of 17 members on 21 lanes.
* `kindLeaves`, `tieCells`, `cubedCells`, `fullWeights`, `baseForms`, `fullForms`,
  `fullForms_lanes`: its weights and the forms that the verifier evaluates.
* `hiddenFull_degree`: **its degree is 4.**
* `HiddenCleared`, `hiddenFull_base`, `hiddenFull_towers`, `hiddenFull_tied`: **a table that
  clears the batch** clears the batch that reads no point, holds each tower member's cube, and
  holds eight trees tied to the points in its cells.
-/

namespace ProtogaLattice.Exec.IVC.DirectFresh.Extension

open MvPolynomial

variable {E : Type} [Field E] {k eqs : ℕ} {B : DirectBatch E k eqs} {extra : ℕ}
  (P : Extension B extra)

/-- **The rows of an extended batch have the degree of the batch's lanes, the rows that replace
the batch's, and the new members' rows.** -/
theorem members_degree {d : ℕ} (d' : ℕ) (lanes : ∀ j, (B.lane j).totalDegree ≤ d)
    (ccs : ∀ j, (P.ccs j).totalDegree ≤ d) (newLanes : ∀ t, (P.lane t).totalDegree ≤ d)
    (newRows : ∀ t, (P.rows t).totalDegree ≤ d) (j : Fin (P.extended d').members) :
    ((P.extended d').lane j).totalDegree ≤ d ∧ ((P.extended d').ccs j).totalDegree ≤ d := by
  induction j using Fin.addCases with
  | left j =>
    exact ⟨P.lane_old d' j ▸ (totalDegree_rename_le _ _).trans (lanes j), P.ccs_old d' j ▸ ccs j⟩
  | right t => exact ⟨P.lane_new d' t ▸ newLanes t, P.ccs_new d' t ▸ newRows t⟩

end ProtogaLattice.Exec.IVC.DirectFresh.Extension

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

/-- **What the trees' layout needs of the sizes**: the two halves are the point's `m`
coordinates and neither is empty, `α` is no longer than `τ`, the eight trees' rows are rows of
the batch, and their nodes' cells are cells of the table. -/
structure TreeSizes (m ν wVars index lo hi tbase : ℕ) : Prop where
  split : lo + hi = m
  low : 1 ≤ lo
  high : 1 ≤ hi
  pad : ν ≤ m
  rows : 8 * 2 ^ max lo hi ≤ 2 ^ (m + index)
  cells : tbase + 4 * (8 * 2 ^ (max lo hi + 1)) ≤ 2 ^ wVars

variable {r M κ ℓ₀ ℓ₁ ℓz ℓ₂ t : ℕ} [Fact (NonSquare Q r)] [Fact (TowerNonSquare Q r)]
  {X : LaneTwoSlotIVC Q r 64 M κ ℓ₀ ℓ₁ ℓz 4 ℓ₂ t} {h8 : 4 + 4 < 2 ^ ℓz}
  {ν lam l₂ sp tq ρ : ℕ}
  (G : ∀ kind, FoldGadget (stepShape X h8) kind) (Ms : CircuitKind → SideGadget)
  (lays : Slots (LaneLayoutC ℓz (2 ^ ℓ₁) 64)) (words : Slots (List ℕ))
  (Z : CompiledStep (ZMod Q) (Fq4 Q r) 4 (ℓ₀ + ℓ₁) (4 + 4) (2 ^ ℓz) ν lam l₂ sp tq ρ)
  (S : CircuitKind → EquationSystem (ZMod Q) (ℓ₀ + ℓ₁) (4 + 4) (2 ^ ℓz)) (hold : 0 < l₂)
  (cap pq : ℕ) (Ds : CircuitKind → SpotDecider (ZMod Q) 4)
  (hq : ∀ kind, (Ds kind).queries = pq)

local notation "𝐓" => rConsts X (CompiledStep.accLen Z)
local notation "𝐑" => rVariant X h8 G (rConsts X (CompiledStep.accLen Z)) Ms lays words Z S hold
local notation "𝐁" => stepShape X h8
local notation "𝐗" => rStepIVC X h8 G (rConsts X (CompiledStep.accLen Z)) Ms lays words
local notation "𝐂" => closeCells (stepShape X h8) Z.acc cap Z.accHeight pq 0
local notation "𝐖" => closeInputWidth r κ ℓ₀ ℓ₁ ℓ₂ t Z.acc 4 cap Z.accHeight pq
local notation "𝐄" => Fq2 Q r

variable (hT : 0 < Z.acc.arity) (hT2 : 2 * Z.acc.arity ≤ Q)

/-- **The extension of the batch that reads no point by the three cube members and the two
tower members.** -/
noncomputable def hiddenCubes [mode : CloseMode Z.acc] (a fbase pbase base index : ℕ)
    (V : (𝐑).CompactView Ds (Slots ℕ) 𝐄) :
    Extension (hiddenBatch G Ms lays words Z S hold cap pq Ds hq hT hT2 a fbase pbase base index V)
        (3 + 2) :=
  AccRegister.towerCubes (fun kind => (𝐗).cs kind) (fun _ => cap + 1)
    (stepRead X h8 Z cap pq base 2)
    (hiddenLane G Ms lays words Z S hold cap pq Ds hq hT hT2 a fbase pbase V) index
    (RegisterClear G Ms lays words Z S hold Ds V) Fq2.root
    fun k => towerKnown G Ms lays words Z S hold Ds a V (kindAt k.val)

/-- **The extension by the two tie members of the eight trees and the six members that name
the tables of the sums.** -/
noncomputable def hiddenTies [mode : CloseMode Z.acc] (a fbase pbase base index lo hi tbase : ℕ)
    (V : (𝐑).CompactView Ds (Slots ℕ) 𝐄) :
    Extension ((hiddenCubes G Ms lays words Z S hold cap pq Ds hq hT hT2 a fbase pbase base index
        V).extended (3 + 1)) (2 + (3 + 3)) :=
  Extension.ties _ Fq2.root (3 + 3) (tieRoot (hiddenTrees 𝐖 (ℓ₀ + ℓ₁) ν lo hi tbase))

/-- **The batch of a view**: 17 members on 21 lanes, of degree 4. -/
noncomputable abbrev hiddenFull [mode : CloseMode Z.acc]
    (a fbase pbase base index lo hi tbase : ℕ) (V : (𝐑).CompactView Ds (Slots ℕ) 𝐄) :
    DirectBatch 𝐄 (8 + (3 + 2) + (2 + (3 + 3))) 4 :=
  (hiddenTies G Ms lays words Z S hold cap pq Ds hq hT hT2 a fbase pbase base index lo hi tbase
      V).extended (3 + 1)

/-- **The weights of the three members that name a kind's tables**, zero for a kind that the
register does not host and for a kind with no accumulator in the view. -/
noncomputable def kindLeaves (a fbase lo hi tbase : ℕ) (g : Fq4 Q r)
    (V : (𝐑).CompactView Ds (Slots ℕ) 𝐄) (kind : CircuitKind) : Fin 3 → Fin 4 → ℕ → ℕ → 𝐄 :=
  fun t e i x =>
    if kindIndex kind < a then
      (V.accs kind).elim 0 fun _ =>
        leafMember (hiddenTrees 𝐖 (ℓ₀ + ℓ₁) ν lo hi tbase) lo hi
          (fun n : Fin (2 ^ ℓz) => vecCell ℓz fbase 1 kind n.val) (headCell ℓz a fbase kind 0) g
          (kindIndex kind) t e i x
    else 0

/-- **The weights of the tie members and of the members that name the sums' tables.** -/
noncomputable def tieCells (a fbase lo hi tbase : ℕ) (g : Fq4 Q r)
    (V : (𝐑).CompactView Ds (Slots ℕ) 𝐄) : Fin (2 + (3 + 3)) → Fin 4 → ℕ → ℕ → 𝐄 :=
  Fin.append
    ![tieWeightsA (hiddenTrees 𝐖 (ℓ₀ + ℓ₁) ν lo hi tbase),
      tieWeightsB (hiddenTrees 𝐖 (ℓ₀ + ℓ₁) ν lo hi tbase)]
    (Fin.append (kindLeaves G Ms lays words Z S hold cap pq Ds a fbase lo hi tbase g V .light)
      (kindLeaves G Ms lays words Z S hold cap pq Ds a fbase lo hi tbase g V .refresh))

/-- **The weights of the cube members and the tower members.** -/
noncomputable def cubedCells (a fbase : ℕ) (cube : Fin 3 → ℕ → ℕ → 𝐄)
    (ycube : CircuitKind → Fin 2 → ℕ → ℕ → 𝐄) (V : (𝐑).CompactView Ds (Slots ℕ) 𝐄) :
    Fin (3 + 2) → Fin 4 → ℕ → ℕ → 𝐄 :=
  Fin.append (cubeCells cube)
    fun k => towerWeights G Ms lays words Z S hold Ds a fbase V ycube (kindAt k.val)

/-- **The weights of the batch of a view.** -/
noncomputable def fullWeights [mode : CloseMode Z.acc] (a fbase pbase base lo hi tbase : ℕ)
    (g : Fq4 Q r) (cube : Fin 3 → ℕ → ℕ → 𝐄) (ycube : CircuitKind → Fin 2 → ℕ → ℕ → 𝐄)
    (V : (𝐑).CompactView Ds (Slots ℕ) 𝐄) : Fin (8 + (3 + 2) + (2 + (3 + 3))) → Fin 4 → ℕ → ℕ → 𝐄 :=
  Fin.append
    (Fin.append (hiddenWeights G Ms lays words Z S hold cap pq Ds hq hT hT2 a fbase pbase base g V)
      (cubedCells G Ms lays words Z S hold Ds a fbase cube ycube V))
    (tieCells G Ms lays words Z S hold cap pq Ds a fbase lo hi tbase g V)

/-- **The forms of the batch that reads no point**: for the lanes of its members the extension
of the lane's weights, and for the lanes `4` to `7` the coordinates of each kind's matrices. -/
noncomputable def baseForms [mode : CloseMode Z.acc] (a fbase pbase base : ℕ) (g : Fq4 Q r)
    (V : (𝐑).CompactView Ds (Slots ℕ) 𝐄) (point : List 𝐄) : Fin 8 → Fin 4 → ℕ → 𝐄 :=
  ![fun e x => mle point fun i => hiddenWeights G Ms lays words Z S hold cap pq Ds hq hT hT2 a
      fbase pbase base g V 0 e i x,
    fun e x => mle point fun i => hiddenWeights G Ms lays words Z S hold cap pq Ds hq hT hT2 a
        fbase pbase base g V 1 e i x,
    fun e x => mle point fun i => hiddenWeights G Ms lays words Z S hold cap pq Ds hq hT hT2 a
        fbase pbase base g V 2 e i x,
    fun e x => mle point fun i => hiddenWeights G Ms lays words Z S hold cap pq Ds hq hT hT2 a
        fbase pbase base g V 3 e i x,
    fun l x => bundleForm G Ms lays words Z S hold Ds a fbase V .light 0 l point x,
    fun l x => bundleForm G Ms lays words Z S hold Ds a fbase V .light 1 l point x,
    fun l x => bundleForm G Ms lays words Z S hold Ds a fbase V .refresh 0 l point x,
    fun l x => bundleForm G Ms lays words Z S hold Ds a fbase V .refresh 1 l point x]

/-- **The forms of a view at a point**: those of the batch that reads no point, and the
extension of each new lane's weights. -/
noncomputable def fullForms [mode : CloseMode Z.acc] (a fbase pbase base lo hi tbase : ℕ)
    (g : Fq4 Q r) (cube : Fin 3 → ℕ → ℕ → 𝐄) (ycube : CircuitKind → Fin 2 → ℕ → ℕ → 𝐄)
    (V : (𝐑).CompactView Ds (Slots ℕ) 𝐄) (point : List 𝐄) :
    Fin (8 + (3 + 2) + (2 + (3 + 3))) → Fin 4 → ℕ → 𝐄 :=
  Fin.append
    (Fin.append (baseForms G Ms lays words Z S hold cap pq Ds hq hT hT2 a fbase pbase base g V
        point)
      fun t e x => mle point fun i =>
        cubedCells G Ms lays words Z S hold Ds a fbase cube ycube V t e i x)
    fun t e x => mle point fun i =>
      tieCells G Ms lays words Z S hold cap pq Ds a fbase lo hi tbase g V t e i x

theorem fullForms_lanes [CloseMode Z.acc] (a fbase pbase base index lo hi tbase : ℕ)
    (g : Fq4 Q r) (cube : Fin 3 → ℕ → ℕ → 𝐄) (ycube : CircuitKind → Fin 2 → ℕ → ℕ → 𝐄)
    (V : (𝐑).CompactView Ds (Slots ℕ) 𝐄) (point : List 𝐄)
    (j : Fin (hiddenFull G Ms lays words Z S hold cap pq Ds hq hT hT2 a fbase pbase base index lo
        hi tbase V).members) (e : Fin 4)
    (x : ℕ) :
    fullForms G Ms lays words Z S hold cap pq Ds hq hT hT2 a fbase pbase base lo hi tbase g cube
        ycube V point
        ((hiddenFull G Ms lays words Z S hold cap pq Ds hq hT hT2 a fbase pbase base index lo hi
            tbase V).run j) e x =
      mle point fun i => fullWeights G Ms lays words Z S hold cap pq Ds hq hT hT2 a fbase pbase
          base lo hi tbase g cube ycube V
        ((hiddenFull G Ms lays words Z S hold cap pq Ds hq hT hT2 a fbase pbase base index lo hi
            tbase V).run j) e i x := by
  induction j using Fin.addCases with
  | left j =>
    rw [(hiddenTies G Ms lays words Z S hold cap pq Ds hq hT hT2 a fbase pbase base index lo hi
        tbase V).run_old (3 + 1) j]
    unfold fullForms fullWeights
    simp only [Fin.append_left]
    induction j using Fin.addCases with
    | left j =>
      rw [(hiddenCubes G Ms lays words Z S hold cap pq Ds hq hT hT2 a fbase pbase base index
          V).run_old (3 + 1) j]
      simp only [Fin.append_left]
      change Fin 4 at j
      fin_cases j <;> rfl
    | right t =>
      rw [(hiddenCubes G Ms lays words Z S hold cap pq Ds hq hT hT2 a fbase pbase base index
          V).run_new (3 + 1) t]
      simp only [Fin.append_right]
  | right t =>
    rw [(hiddenTies G Ms lays words Z S hold cap pq Ds hq hT hT2 a fbase pbase base index lo hi
        tbase V).run_new (3 + 1) t]
    unfold fullForms fullWeights
    simp only [Fin.append_right]

/-- **The batch has degree 4**, for CCSs whose terms with cubes have at most 3 factors. -/
theorem hiddenFull_degree [CloseMode Z.acc] (a fbase pbase base index lo hi tbase : ℕ)
    (short : ∀ kind, ((𝐗).cs kind).cubedLongest 3 ≤ 3) (V : (𝐑).CompactView Ds (Slots ℕ) 𝐄) :
    (hiddenFull G Ms lays words Z S hold cap pq Ds hq hT hT2 a fbase pbase base index lo hi tbase
        V).Degree := by
  have inner := (hiddenCubes G Ms lays words Z S hold cap pq Ds hq hT hT2 a fbase pbase base index
      V).members_degree (3 + 1)
    (AccRegister.lane_degree (RegisterClear G Ms lays words Z S hold Ds V))
    (AccRegister.towerCubes_degree _ _ _ _ _ _ _ _ short).2.1
    (AccRegister.towerCubes_degree _ _ _ _ _ _ _ _ short).2.2.1
    (AccRegister.towerCubes_degree _ _ _ _ _ _ _ _ short).2.2.2
  have ties := Extension.ties_degree ((hiddenCubes G Ms lays words Z S hold cap pq Ds hq hT hT2 a
      fbase pbase base index V).extended (3 + 1))
    Fq2.root (3 + 3) (tieRoot (hiddenTrees 𝐖 (ℓ₀ + ℓ₁) ν lo hi tbase)) (d := 3) (by norm_num)
    fun j => (inner j).2
  exact (hiddenTies G Ms lays words Z S hold cap pq Ds hq hT hT2 a fbase pbase base index lo hi
      tbase V).degree (fun j => (inner j).1)
    ties.1 ties.2.1 ties.2.2

/-- **A table clears the batch of a view**: every residual of every member vanishes. -/
def HiddenCleared [mode : CloseMode Z.acc] (a wVars fbase pbase base index lo hi tbase : ℕ)
    (g : Fq4 Q r) (cube : Fin 3 → ℕ → ℕ → 𝐄) (ycube : CircuitKind → Fin 2 → ℕ → ℕ → 𝐄)
    (V : (𝐑).CompactView Ds (Slots ℕ) 𝐄) (T : ℕ → 𝐄) : Prop :=
  ∀ j, (∀ i < 2 ^ (hiddenFull G Ms lays words Z S hold cap pq Ds hq hT hT2 a fbase pbase base index
      lo hi tbase V).n,
      (hiddenFull G Ms lays words Z S hold cap pq Ds hq hT hT2 a fbase pbase base index lo hi tbase
          V).residual
        ((hiddenFull G Ms lays words Z S hold cap pq Ds hq hT hT2 a fbase pbase base index lo hi
            tbase V).lane j)
        ((hiddenFull G Ms lays words Z S hold cap pq Ds hq hT hT2 a fbase pbase base index lo hi
            tbase V).columns wVars T
          (fullWeights G Ms lays words Z S hold cap pq Ds hq hT hT2 a fbase pbase base lo hi tbase
              g cube ycube V)) i = 0) ∧
    ∀ i < 2 ^ (hiddenFull G Ms lays words Z S hold cap pq Ds hq hT hT2 a fbase pbase base index lo
        hi tbase V).n,
      (hiddenFull G Ms lays words Z S hold cap pq Ds hq hT hT2 a fbase pbase base index lo hi tbase
          V).residual
        ((hiddenFull G Ms lays words Z S hold cap pq Ds hq hT hT2 a fbase pbase base index lo hi
            tbase V).ccs j)
        ((hiddenFull G Ms lays words Z S hold cap pq Ds hq hT hT2 a fbase pbase base index lo hi
            tbase V).columns wVars T
          (fullWeights G Ms lays words Z S hold cap pq Ds hq hT hT2 a fbase pbase base lo hi tbase
              g cube ycube V)) i = 0

variable {cap pq Ds hq} {hT hT2}

/-- **A table that clears the batch clears the batch with the cube and tower members.** -/
theorem hiddenFull_cubes [CloseMode Z.acc] {a wVars fbase pbase base index lo hi tbase : ℕ}
    {g : Fq4 Q r} {cube : Fin 3 → ℕ → ℕ → 𝐄} {ycube : CircuitKind → Fin 2 → ℕ → ℕ → 𝐄}
    {V : (𝐑).CompactView Ds (Slots ℕ) 𝐄} {T : ℕ → 𝐄}
    (cleared : HiddenCleared G Ms lays words Z S hold cap pq Ds hq hT hT2 a wVars fbase pbase base
        index lo hi tbase g cube ycube V T)
    (j : Fin ((hiddenCubes G Ms lays words Z S hold cap pq Ds hq hT hT2 a fbase pbase base index
        V).extended (3 + 1)).members) :
    (∀ i < 2 ^ ((hiddenCubes G Ms lays words Z S hold cap pq Ds hq hT hT2 a fbase pbase base index
        V).extended (3 + 1)).n,
      ((hiddenCubes G Ms lays words Z S hold cap pq Ds hq hT hT2 a fbase pbase base index
          V).extended (3 + 1)).residual
        (((hiddenCubes G Ms lays words Z S hold cap pq Ds hq hT hT2 a fbase pbase base index
            V).extended (3 + 1)).lane j)
        (((hiddenCubes G Ms lays words Z S hold cap pq Ds hq hT hT2 a fbase pbase base index
            V).extended (3 + 1)).columns wVars T
          ((hiddenCubes G Ms lays words Z S hold cap pq Ds hq hT hT2 a fbase pbase base index
              V).weights
            (hiddenWeights G Ms lays words Z S hold cap pq Ds hq hT hT2 a fbase pbase base g V)
            (cubedCells G Ms lays words Z S hold Ds a fbase cube ycube V))) i = 0) ∧
      ∀ i < 2 ^ ((hiddenCubes G Ms lays words Z S hold cap pq Ds hq hT hT2 a fbase pbase base index
          V).extended (3 + 1)).n,
        ((hiddenCubes G Ms lays words Z S hold cap pq Ds hq hT hT2 a fbase pbase base index
            V).extended (3 + 1)).residual
          (((hiddenCubes G Ms lays words Z S hold cap pq Ds hq hT hT2 a fbase pbase base index
              V).extended (3 + 1)).ccs j)
          (((hiddenCubes G Ms lays words Z S hold cap pq Ds hq hT hT2 a fbase pbase base index
              V).extended (3 + 1)).columns wVars T
            ((hiddenCubes G Ms lays words Z S hold cap pq Ds hq hT hT2 a fbase pbase base index
                V).weights
              (hiddenWeights G Ms lays words Z S hold cap pq Ds hq hT hT2 a fbase pbase base g V)
              (cubedCells G Ms lays words Z S hold Ds a fbase cube ycube V))) i = 0 :=
  (hiddenTies G Ms lays words Z S hold cap pq Ds hq hT hT2 a fbase pbase base index lo hi tbase
      V).cleared_of_extended (3 + 1) wVars T
    ((hiddenCubes G Ms lays words Z S hold cap pq Ds hq hT hT2 a fbase pbase base index V).weights
      (hiddenWeights G Ms lays words Z S hold cap pq Ds hq hT hT2 a fbase pbase base g V)
      (cubedCells G Ms lays words Z S hold Ds a fbase cube ycube V))
    (tieCells G Ms lays words Z S hold cap pq Ds a fbase lo hi tbase g V) cleared j

/-- **A table that clears the batch clears the batch that reads no point.** -/
theorem hiddenFull_base [CloseMode Z.acc] {a wVars fbase pbase base index lo hi tbase : ℕ}
    {g : Fq4 Q r} {cube : Fin 3 → ℕ → ℕ → 𝐄} {ycube : CircuitKind → Fin 2 → ℕ → ℕ → 𝐄}
    {V : (𝐑).CompactView Ds (Slots ℕ) 𝐄} {T : ℕ → 𝐄}
    (cleared : HiddenCleared G Ms lays words Z S hold cap pq Ds hq hT hT2 a wVars fbase pbase base
        index lo hi tbase g cube ycube V T)
    (j : Fin (hiddenBatch G Ms lays words Z S hold cap pq Ds hq hT hT2 a fbase pbase base index
        V).members) :
    (∀ i < 2 ^ (hiddenBatch G Ms lays words Z S hold cap pq Ds hq hT hT2 a fbase pbase base index
        V).n,
      (hiddenBatch G Ms lays words Z S hold cap pq Ds hq hT hT2 a fbase pbase base index V).residual
        ((hiddenBatch G Ms lays words Z S hold cap pq Ds hq hT hT2 a fbase pbase base index V).lane
            j)
        ((hiddenBatch G Ms lays words Z S hold cap pq Ds hq hT hT2 a fbase pbase base index
            V).columns wVars T
          (hiddenWeights G Ms lays words Z S hold cap pq Ds hq hT hT2 a fbase pbase base g V)) i =
              0) ∧
      ∀ i < 2 ^ (hiddenBatch G Ms lays words Z S hold cap pq Ds hq hT hT2 a fbase pbase base index
          V).n,
        (hiddenBatch G Ms lays words Z S hold cap pq Ds hq hT hT2 a fbase pbase base index
            V).residual
          ((hiddenBatch G Ms lays words Z S hold cap pq Ds hq hT hT2 a fbase pbase base index
              V).ccs j)
          ((hiddenBatch G Ms lays words Z S hold cap pq Ds hq hT hT2 a fbase pbase base index
              V).columns wVars T
            (hiddenWeights G Ms lays words Z S hold cap pq Ds hq hT hT2 a fbase pbase base g V)) i
                = 0 :=
  (hiddenCubes G Ms lays words Z S hold cap pq Ds hq hT hT2 a fbase pbase base index
      V).cleared_of_extended (3 + 1) wVars T
    (hiddenWeights G Ms lays words Z S hold cap pq Ds hq hT hT2 a fbase pbase base g V)
    (cubedCells G Ms lays words Z S hold Ds a fbase cube ycube V)
    (hiddenFull_cubes G Ms lays words Z S hold cleared) j

/-- **A table that clears the batch holds each tower member's cube** at every row. -/
theorem hiddenFull_towers [CloseMode Z.acc] {a wVars fbase pbase base index lo hi tbase : ℕ}
    {g : Fq4 Q r} {cube : Fin 3 → ℕ → ℕ → 𝐄} {ycube : CircuitKind → Fin 2 → ℕ → ℕ → 𝐄}
    {V : (𝐑).CompactView Ds (Slots ℕ) 𝐄} {T : ℕ → 𝐄}
    (cleared : HiddenCleared G Ms lays words Z S hold cap pq Ds hq hT hT2 a wVars fbase pbase base
        index lo hi tbase g cube ycube V T)
    (k : Fin 2) (i : ℕ) (row : i < 2 ^ (ℓ₀ + ℓ₁ + index)) :
    TowerHeld G Ms lays words Z S hold a wVars fbase V ycube T (kindAt k.val) i :=
  AccRegister.towerCubes_held (fun kind => (𝐗).cs kind) (fun _ => cap + 1)
    (stepRead X h8 Z cap pq base 2)
    (hiddenLane G Ms lays words Z S hold cap pq Ds hq hT hT2 a fbase pbase V) index
    (RegisterClear G Ms lays words Z S hold Ds V) Fq2.root
    (fun k => towerKnown G Ms lays words Z S hold Ds a V (kindAt k.val)) (3 + 1) wVars T
    (hiddenWeights G Ms lays words Z S hold cap pq Ds hq hT hT2 a fbase pbase base g V) (cubeCells
        cube)
    (fun k => towerWeights G Ms lays words Z S hold Ds a fbase V ycube (kindAt k.val)) k i
    ((hiddenFull_cubes G Ms lays words Z S hold cleared (Fin.natAdd 4 (Fin.natAdd 3 k))).1 i row)
    ((hiddenFull_cubes G Ms lays words Z S hold cleared (Fin.natAdd 4 (Fin.natAdd 3 k))).2 i row)

/-- **A table of cells of `ℤ_q` that clears the batch holds eight trees, each tied to the
point in its cells.** -/
theorem hiddenFull_tied [CloseMode Z.acc] {a wVars fbase pbase base index lo hi tbase : ℕ}
    {g : Fq4 Q r} {cube : Fin 3 → ℕ → ℕ → 𝐄} {ycube : CircuitKind → Fin 2 → ℕ → ℕ → 𝐄}
    {V : (𝐑).CompactView Ds (Slots ℕ) 𝐄} {W : ℕ → ZMod Q}
    (sizes : TreeSizes (ℓ₀ + ℓ₁) ν wVars index lo hi tbase)
    (inputs : 𝐖 + 2 * pointWidth (ℓ₀ + ℓ₁) ν ≤ 2 ^ wVars)
    (cleared : HiddenCleared G Ms lays words Z S hold cap pq Ds hq hT hT2 a wVars fbase pbase base
        index lo hi tbase g cube ycube V
      fun x => algebraMap (ZMod Q) 𝐄 (W x)) (u : ℕ) (tree : u < 8) :
    EqTied ((hiddenTrees 𝐖 (ℓ₀ + ℓ₁) ν lo hi tbase).depth u)
      (tiePoint (r := r) (hiddenTrees 𝐖 (ℓ₀ + ℓ₁) ν lo hi tbase) W u)
      (tieNode (r := r) (hiddenTrees 𝐖 (ℓ₀ + ℓ₁) ν lo hi tbase) W u) :=
  ties_tied (hiddenTrees 𝐖 (ℓ₀ + ℓ₁) ν lo hi tbase)
    ((hiddenCubes G Ms lays words Z S hold cap pq Ds hq hT hT2 a fbase pbase base index V).extended
        (3 + 1)) (3 + 3) (3 + 1) wVars W
    ((hiddenCubes G Ms lays words Z S hold cap pq Ds hq hT hT2 a fbase pbase base index V).weights
      (hiddenWeights G Ms lays words Z S hold cap pq Ds hq hT hT2 a fbase pbase base g V)
      (cubedCells G Ms lays words Z S hold Ds a fbase cube ycube V))
    (tieCells G Ms lays words Z S hold cap pq Ds a fbase lo hi tbase g V)
    (by unfold tieCells; rw [Fin.append_left]; rfl)
    (by unfold tieCells; rw [Fin.append_left]; rfl)
    sizes.rows
    (fun u _ => by
      unfold hiddenTrees
      simp only
      split_ifs
      · exact le_max_left _ _
      · exact le_max_right _ _)
    (fun u small h node b =>
      Nat.lt_of_lt_of_le (hiddenTrees_node_inside _ _ _ lo hi tbase u h small node b) sizes.cells)
    (fun u _ s addr cells b =>
      Nat.lt_of_lt_of_le (hiddenTrees_coord_inside _ _ _ lo hi tbase u s addr cells b) inputs)
    (fun t => cleared (Fin.natAdd (4 + (3 + 2)) (Fin.castAdd (3 + 3) t))) u tree

end ProtogaLattice.Exec.Circuit.TwoSlotStep
