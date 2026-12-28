import ProtogaLattice.Proofs.IVC.Scheme.DirectCloseRegister.AccSetupComplete
import ProtogaLattice.Proofs.IVC.Scheme.DirectCloseRegister.CubedSetup
import ProtogaLattice.Proofs.Compression.Fresh.Direct.CubedAccRegister
import ProtogaLattice.Proofs.Compression.Fresh.Direct.CubedBundle

/-!
# The setup past the first refresh with cube members: a sum-check of degree 4

Decision record: `paper/decisions/DR-051-final-proof-size-reduction.md`, section 8. The setup
of a run past its first refresh (`accSetup`) runs one sum-check of degree 8: its batch has
rows with a seventh power, and each hash accumulator's bundled sum has rounds of degree 8.
Here the batch has five more members (`AccRegister.towerCubes`). Three hold the cubes of the
members with a seventh power. Two hold, for each kind's accumulator and each row `i` of its
system, the value `D_i = (M_3 z)_i` of `F_{q^4}` and a cube `Y_i`, by their coordinates over
`F_{q^2}`, with the two rows of `Y_i = D_i^3`. The bundled sum reads `Y` in place of `D^3`, so
every row and every round has degree at most 4.

The weights of the cube cells, `cube` for the three lanes and `ycube` for each kind's `Y`, are
any: knowledge does not depend on them.

* `cubeRowCoef`, `towerWeights`, `towerKnown`: a tower member's columns: the two coordinates
  of `D_i`, as forms of the first table, and the two coordinates of `Y_i`.
* `accCubes`: **the extension of the setup.**
* `accCubes_names`: the new lanes' message can hold the table's true values.
-/

namespace ProtogaLattice.Exec.Circuit.TwoSlotStep

open ProtogaLattice.Relations ProtogaLattice.Protocols.TwoSlot ProtogaLattice.Exec.IVC
open ProtogaLattice.Protocols ProtogaLattice.Protocols.IVC ProtogaLattice.Math
open ProtogaLattice.Protocols.HashAccumulation ProtogaLattice.Protocols.HashAccumulation.CompiledStep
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
  {cap pq : ℕ} (Ds : CircuitKind → SpotDecider (ZMod Q) 4)
  {hq : ∀ kind, (Ds kind).queries = pq}

local notation "𝐑" => rVariant X h8 G (rConsts X (CompiledStep.accLen Z)) Ms lays words Z S hold
local notation "𝐗" => rStepIVC X h8 G (rConsts X (CompiledStep.accLen Z)) Ms lays words
local notation "𝐄" => Fq2 Q r

/-- **The coefficient of column `c` in matrix `3` at row `i`**, zero at the constant
column. -/
noncomputable def cubeRowCoef (kind : CircuitKind) (i : ℕ) (c : Fin (2 ^ ℓz)) : Fq4 Q r :=
  if c.val = 0 then 0 else algebraMap 𝐄 (Fq4 Q r) (entry (E := 𝐄) ((𝐗).cs kind) 3 i c)

/-- **The weights of a kind's tower member.** At row `i` values `0` and `1` are the two
coordinates of matrix `3`'s form on the accumulator's `(x, w)` at row `i mod 2^(ℓ₀ + ℓ₁)`, and
values `2` and `3` read the weights `ycube` of the cube's two coordinates at that row. They are
zero for a kind that the register does not host and for a kind with no accumulator in the
view. -/
noncomputable def towerWeights (a fbase : ℕ) (V : (𝐑).CompactView Ds (Slots ℕ) 𝐄)
    (ycube : CircuitKind → Fin 2 → ℕ → ℕ → 𝐄) (kind : CircuitKind) : Fin 4 → ℕ → ℕ → 𝐄 :=
  fun e i x =>
    if kindIndex kind < a then
      (V.accs kind).elim 0 fun _ =>
        (![formWeight ((Fq4.towerBasis (q := Q) (r := r)).coord 0) (bundleAddr a fbase kind)
              (cubeRowCoef G Ms lays words Z kind (i % 2 ^ (ℓ₀ + ℓ₁))) x,
            formWeight ((Fq4.towerBasis (q := Q) (r := r)).coord 1) (bundleAddr a fbase kind)
              (cubeRowCoef G Ms lays words Z kind (i % 2 ^ (ℓ₀ + ℓ₁))) x,
            ycube kind 0 (i % 2 ^ (ℓ₀ + ℓ₁)) x, ycube kind 1 (i % 2 ^ (ℓ₀ + ℓ₁)) x] :
          Fin 4 → 𝐄) e
    else 0

/-- **The known part of a kind's tower member**: matrix `3`'s entry at the constant column, in
the first coordinate of `D`. -/
noncomputable def towerKnown (a : ℕ) (V : (𝐑).CompactView Ds (Slots ℕ) 𝐄)
    (kind : CircuitKind) : Option (Fin 4) → ℕ → 𝐄 :=
  fun o i =>
    if kindIndex kind < a then
      (V.accs kind).elim 0 fun _ =>
        if o = some 0 then
          entry (E := 𝐄) ((𝐗).cs kind) 3 (i % 2 ^ (ℓ₀ + ℓ₁)) ⟨0, Nat.two_pow_pos ℓz⟩
        else 0
    else 0

variable {Ds}

omit [Fact (NonSquare Q r)] [Fact (TowerNonSquare Q r)] in
theorem kindIndex_kindAt (k : Fin 2) : kindIndex (kindAt k.val) = k.val := by
  fin_cases k <;> rfl

omit [Fact (NonSquare Q r)] [Fact (TowerNonSquare Q r)] in
/-- **The new lanes' message holds given values**, when a cube lane's values past the first
are zero and so are the values of the tower lane of a kind that is not hosted. -/
theorem accCubesNamed_of (a : ℕ) (val : Fin (3 + 2) → Fin 4 → 𝐄)
    (cubes : ∀ t e, e ≠ 0 → val (Fin.castAdd 2 t) e = 0)
    (unhosted : ∀ k e, ¬k.val < a → val (Fin.natAdd 3 k) e = 0) :
    ∃ msg : (Fin 3 → 𝐄) × (Fin a → Fin 4 → 𝐄),
      Fin.append (fun t (e : Fin 4) => if e = 0 then msg.1 t else 0)
        (fun (k : Fin 2) (e : Fin 4) => if hosted : k.val < a then msg.2 ⟨k.val, hosted⟩ e else 0) =
          val := by
  refine ⟨(fun t => val (Fin.castAdd 2 t) 0,
    fun k e => if small : k.val < 2 then val (Fin.natAdd 3 ⟨k.val, small⟩) e else 0), ?_⟩
  funext t e
  induction t using Fin.addCases with
  | left t =>
    rw [Fin.append_left]
    by_cases first : e = 0
    · rw [ite_eq_left first, first]
    · rw [ite_eq_right first, cubes t e first]
  | right k =>
    rw [Fin.append_right]
    by_cases hosted : k.val < a
    · rw [dite_eq_left hosted]
      exact dite_eq_left k.isLt
    · rw [dite_eq_right hosted, unhosted k e hosted]

variable {hT : 0 < Z.acc.arity} {hT2 : 2 * Z.acc.arity ≤ Q}

/-- **The extension of the setup past the first refresh by three cube members and two tower
members**, for CCSs whose terms with cubes have at most 3 factors. The message of the new
lanes' named values is one element a cube lane and four a hosted kind's tower lane. -/
noncomputable def accCubes [mode : CloseMode Z.acc] {a wVars fbase pbase base index : ℕ}
    (sizes : AccSizes G Ms lays words Z S hold cap pq hT hT2 a wVars fbase pbase base index)
    (hX : X.sponge = Duplex.v1) (hc : TowerCoords Z) (hν : ν ≤ 64)
    (hQ : Z.acc.arity ^ Z.accHeight < Q) (hleaves : 2 ^ ν ≤ Z.acc.arity ^ Z.accHeight)
    (hS : ∀ kind, S kind = ((𝐗).cs kind).toSystem)
    (long : ∀ kind, ((𝐗).cs kind).longest ≤ 7) (g : Fq4 Q r)
    (evaluates : ∀ kind, EvaluatesOn g ((𝐑).steps kind).step.code) (two : (2 : 𝐄) ≠ 0)
    (short : ∀ kind, ((𝐗).cs kind).cubedLongest 3 ≤ 3) (cube : Fin 3 → ℕ → ℕ → 𝐄)
    (ycube : CircuitKind → Fin 2 → ℕ → ℕ → 𝐄) :
    (accSetup G Ms lays words Z S hold (Ds := Ds) (hq := hq) sizes hX hc hν hQ hleaves hS long g
      evaluates two).Extra where
  extra := 3 + 2
  rowDegree := 3
  ext V := AccRegister.towerCubes (fun kind => (𝐗).cs kind) (fun _ => cap + 1)
    (stepRead X h8 Z cap pq base 2)
    (accLane G Ms lays words Z S hold cap pq Ds hq hT hT2 a fbase pbase V) index
    (RegisterClear G Ms lays words Z S hold Ds V) Fq2.root
    fun k => towerKnown G Ms lays words Z S hold Ds a V (kindAt k.val)
  cells V := Fin.append (cubeCells cube)
    fun k => towerWeights G Ms lays words Z S hold Ds a fbase V ycube (kindAt k.val)
  lanes_degree V := AccRegister.lane_degree (RegisterClear G Ms lays words Z S hold Ds V)
  ccs_degree _ := (AccRegister.towerCubes_degree _ _ _ _ _ _ _ _ short).2.1
  newLanes_degree _ := (AccRegister.towerCubes_degree _ _ _ _ _ _ _ _ short).2.2.1
  newRows_degree _ := (AccRegister.towerCubes_degree _ _ _ _ _ _ _ _ short).2.2.2
  Named := (Fin 3 → 𝐄) × (Fin a → Fin 4 → 𝐄)
  named_nonempty := ⟨0⟩
  named _ msg := Fin.append (fun t (e : Fin 4) => if e = 0 then msg.1 t else 0)
    fun k (e : Fin 4) => if hosted : k.val < a then msg.2 ⟨k.val, hosted⟩ e else 0

/-- **The new lanes' message can hold the table's true values.** -/
theorem accCubes_names [mode : CloseMode Z.acc] {a wVars fbase pbase base index : ℕ}
    (sizes : AccSizes G Ms lays words Z S hold cap pq hT hT2 a wVars fbase pbase base index)
    (hX : X.sponge = Duplex.v1) (hc : TowerCoords Z) (hν : ν ≤ 64)
    (hQ : Z.acc.arity ^ Z.accHeight < Q) (hleaves : 2 ^ ν ≤ Z.acc.arity ^ Z.accHeight)
    (hS : ∀ kind, S kind = ((𝐗).cs kind).toSystem)
    (long : ∀ kind, ((𝐗).cs kind).longest ≤ 7) (g : Fq4 Q r)
    (evaluates : ∀ kind, EvaluatesOn g ((𝐑).steps kind).step.code) (two : (2 : 𝐄) ≠ 0)
    (short : ∀ kind, ((𝐗).cs kind).cubedLongest 3 ≤ 3) (cube : Fin 3 → ℕ → ℕ → 𝐄)
    (ycube : CircuitKind → Fin 2 → ℕ → ℕ → 𝐄) :
    (accCubes G Ms lays words Z S hold (Ds := Ds) (hq := hq) sizes hX hc hν hQ hleaves hS long g
      evaluates two short cube ycube).Names := by
  intro pl f point m batch' at'
  obtain ⟨msg, holds⟩ := accCubesNamed_of a
    (fun t e => cubeSum wVars fun x =>
      algebraMap (ZMod Q) 𝐄 (accTable a fbase (hostedFirst a f.2.2.2.1) m.2 x) *
        mle at' fun i => Fin.append (cubeCells cube)
          (fun k : Fin 2 => towerWeights G Ms lays words Z S hold Ds a fbase
            (CompactView.at pl ⟨f.1, f.2.1, f.2.2.1, hostedFirst a f.2.2.2.1⟩ m.1 point batch')
            ycube (kindAt k.val)) t e i x)
    (fun t e later => by
      simp only [Fin.append_left, cubeCells, ite_eq_right later, mle_const, mul_zero,
        Lib.cubeSum_zero])
    fun k e unhosted => by
      have zero : ¬kindIndex (kindAt k.val) < a := by rwa [kindIndex_kindAt]
      simp only [Fin.append_right, towerWeights, ite_eq_right zero, mle_const, mul_zero,
        Lib.cubeSum_zero]
  exact ⟨msg, holds⟩

end ProtogaLattice.Exec.Circuit.TwoSlotStep
