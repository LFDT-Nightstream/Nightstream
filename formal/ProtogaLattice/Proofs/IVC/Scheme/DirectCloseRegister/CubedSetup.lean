import ProtogaLattice.Proofs.IVC.Scheme.DirectCloseRegister.SetupComplete
import ProtogaLattice.Proofs.IVC.Scheme.TwoSlotRDirectCloseExtended
import ProtogaLattice.Proofs.Compression.Fresh.Direct.CubedRegister

/-!
# The register's setup with cube members: a sum-check of degree 4

Decision record: `paper/decisions/DR-051-final-proof-size-reduction.md`, section 4. The
register's setup (`registerSetup`) runs one sum-check of degree 8 on a batch of three members.
Here the batch has three more members that hold cubes (`Register.cubes`), every row has degree
at most 3, and the one sum-check has degree 4. A round's message is 3 elements where the
setup's is 7. The new lanes' weights `cube` are any: knowledge does not depend on them.

* `cubeCells`: the weights of the cube lanes: value `0` reads `cube`, the others nothing.
* `registerCubes`: **the extension of the setup.**
* `registerReduced`: **the second register**, with no sum of bundled claims.
* `registerCubes_names`, `registerReduced_lossless`: **its encodings lose nothing.**
* `registerReduced_clears`: a table that clears the setup's batch and holds the cubes clears
  the second register.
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
  {cap : ℕ} {Ds : CircuitKind → SpotDecider (ZMod Q) 4}

local notation "𝐑" => rVariant X h8 G (rConsts X (CompiledStep.accLen Z)) Ms lays words Z S hold
local notation "𝐗" => rStepIVC X h8 G (rConsts X (CompiledStep.accLen Z)) Ms lays words
local notation "𝐄" => Fq2 Q r

/-- **The weights of the cube lanes**: value `0` of cube `t` reads the weights `cube t`, and
the other values read nothing. -/
def cubeCells {E : Type} [Zero E] (cube : Fin 3 → ℕ → ℕ → E) : Fin 3 → Fin 4 → ℕ → ℕ → E :=
  fun t e i x => if e = 0 then cube t i x else 0

variable {hT : 0 < Z.acc.arity} {hT2 : 2 * Z.acc.arity ≤ Q} {both : Bool}

/-- **The extension of the register's setup by three cube members**, for CCSs whose terms with
cubes have at most 3 factors. The message of the new lanes' named values is one element a
cube lane. -/
noncomputable def registerCubes
    {rt wVars base index : ℕ}
    (sizes : RegisterSizes G Ms lays words Z S hold cap hT hT2 both wVars base index)
    (hX : X.sponge = Duplex.v1) (hc : TowerCoords Z) (hν : ν ≤ 64)
    (hQ : Z.acc.arity ^ Z.accHeight < Q) (hleaves : 2 ^ ν ≤ Z.acc.arity ^ Z.accHeight)
    (hS : ∀ kind, S kind = ((𝐗).cs kind).toSystem)
    (long : ∀ kind, ((𝐗).cs kind).longest ≤ 7) (g : Fq4 Q r)
    (evaluates : ∀ kind, EvaluatesOn g ((𝐑).steps kind).step.code) (coords : ℕ)
    (coord : Fin coords → Fq4 Q r →ₗ[𝐄] 𝐄)
    (faithful : ∀ x : Fq4 Q r, (∀ i, coord i x = 0) → x = 0) (two : (2 : 𝐄) ≠ 0)
    (O : RoK.Block (ZMod Q) rt 4 → RoK.Block (ZMod Q) rt 4)
    (short : ∀ kind, ((𝐗).cs kind).cubedLongest 3 ≤ 3) (cube : Fin 3 → ℕ → ℕ → 𝐄) :
    (registerSetup G Ms lays words Z S hold (Ds := Ds) sizes hX hc hν hQ hleaves hS long g
      evaluates coords coord faithful two O).Extra where
  extra := 3
  rowDegree := 3
  ext V := Register.cubes (fun kind => (𝐗).cs kind) (registerCount cap both)
    (stepRead X h8 Z cap 0 base (registerStride both))
    (registerLane G Ms lays words Z S hold cap Ds hT hT2 both V) index
    (RegisterClear G Ms lays words Z S hold Ds V)
  cells _ := cubeCells cube
  lanes_degree _ := (Register.cubes_degree _ _ _ _ _ _ short).1
  ccs_degree _ := (Register.cubes_degree _ _ _ _ _ _ short).2.1
  newLanes_degree _ := (Register.cubes_degree _ _ _ _ _ _ short).2.2.1
  newRows_degree _ := (Register.cubes_degree _ _ _ _ _ _ short).2.2.2
  Named := Fin 3 → 𝐄
  named_nonempty := ⟨0⟩
  named _ msg t := fun e : Fin 4 => if e = 0 then msg t else 0

/-- **The second register of the register's setup**: the batch with cube members, one
sum-check of degree 4 whose round sends 3 elements, and no sum of bundled claims. -/
noncomputable def registerReduced
    {rt wVars base index : ℕ}
    (sizes : RegisterSizes G Ms lays words Z S hold cap hT hT2 both wVars base index)
    (hX : X.sponge = Duplex.v1) (hc : TowerCoords Z) (hν : ν ≤ 64)
    (hQ : Z.acc.arity ^ Z.accHeight < Q) (hleaves : 2 ^ ν ≤ Z.acc.arity ^ Z.accHeight)
    (hS : ∀ kind, S kind = ((𝐗).cs kind).toSystem)
    (long : ∀ kind, ((𝐗).cs kind).longest ≤ 7) (g : Fq4 Q r)
    (evaluates : ∀ kind, EvaluatesOn g ((𝐑).steps kind).step.code) (coords : ℕ)
    (coord : Fin coords → Fq4 Q r →ₗ[𝐄] 𝐄)
    (faithful : ∀ x : Fq4 Q r, (∀ i, coord i x = 0) → x = 0) (two : (2 : 𝐄) ≠ 0)
    (O : RoK.Block (ZMod Q) rt 4 → RoK.Block (ZMod Q) rt 4)
    (short : ∀ kind, ((𝐗).cs kind).cubedLongest 3 ≤ 3) (cube : Fin 3 → ℕ → ℕ → 𝐄) :
    (registerSetup G Ms lays words Z S hold (Ds := Ds) sizes hX hc hν hQ hleaves hS long g
      evaluates coords coord faithful two O).Reduced :=
  (registerCubes G Ms lays words Z S hold (Ds := Ds) sizes hX hc hν hQ hleaves hS long g evaluates coords
    coord faithful two O short cube).reduced (DirectCloseCoin.Extra.Side.absent _ fun _ _ => rfl)

/-- **The cube lanes' message can hold the table's true values.** -/
theorem registerCubes_names
    {rt wVars base index : ℕ}
    (sizes : RegisterSizes G Ms lays words Z S hold cap hT hT2 both wVars base index)
    (hX : X.sponge = Duplex.v1) (hc : TowerCoords Z) (hν : ν ≤ 64)
    (hQ : Z.acc.arity ^ Z.accHeight < Q) (hleaves : 2 ^ ν ≤ Z.acc.arity ^ Z.accHeight)
    (hS : ∀ kind, S kind = ((𝐗).cs kind).toSystem)
    (long : ∀ kind, ((𝐗).cs kind).longest ≤ 7) (g : Fq4 Q r)
    (evaluates : ∀ kind, EvaluatesOn g ((𝐑).steps kind).step.code) (coords : ℕ)
    (coord : Fin coords → Fq4 Q r →ₗ[𝐄] 𝐄)
    (faithful : ∀ x : Fq4 Q r, (∀ i, coord i x = 0) → x = 0) (two : (2 : 𝐄) ≠ 0)
    (O : RoK.Block (ZMod Q) rt 4 → RoK.Block (ZMod Q) rt 4)
    (short : ∀ kind, ((𝐗).cs kind).cubedLongest 3 ≤ 3) (cube : Fin 3 → ℕ → ℕ → 𝐄) :
    (registerCubes G Ms lays words Z S hold (Ds := Ds) sizes hX hc hν hQ hleaves hS long g evaluates coords
      coord faithful two O short cube).Names := by
  intro pl f point m batch' at'
  refine ⟨fun t => cubeSum wVars fun x => algebraMap (ZMod Q) 𝐄 (m.2 x) *
    mle at' fun i => cube t i x, ?_⟩
  funext t e
  change Fin 4 at e
  change (if e = 0 then _ else (0 : 𝐄)) = cubeSum wVars fun x =>
    algebraMap (ZMod Q) 𝐄 (m.2 x) * mle at' fun i => cubeCells cube t e i x
  by_cases first : e = 0
  · rw [ite_eq_left first]
    simp only [cubeCells, ite_eq_left first]
  · rw [ite_eq_right first]
    simp only [cubeCells, ite_eq_right first, mle_const, mul_zero, Lib.cubeSum_zero]

/-- **A table that clears the setup's batch and holds the cubes clears the second register.**
The cubes are held when, at every row of the batch, the table against the weights `cube t` is
the cube of value `3` of member `t`. -/
theorem registerReduced_clears
    {rt wVars base index : ℕ}
    (sizes : RegisterSizes G Ms lays words Z S hold cap hT hT2 both wVars base index)
    (hX : X.sponge = Duplex.v1) (hc : TowerCoords Z) (hν : ν ≤ 64)
    (hQ : Z.acc.arity ^ Z.accHeight < Q) (hleaves : 2 ^ ν ≤ Z.acc.arity ^ Z.accHeight)
    (hS : ∀ kind, S kind = ((𝐗).cs kind).toSystem)
    (long : ∀ kind, ((𝐗).cs kind).longest ≤ 7) (g : Fq4 Q r)
    (evaluates : ∀ kind, EvaluatesOn g ((𝐑).steps kind).step.code) (coords : ℕ)
    (coord : Fin coords → Fq4 Q r →ₗ[𝐄] 𝐄)
    (faithful : ∀ x : Fq4 Q r, (∀ i, coord i x = 0) → x = 0) (two : (2 : 𝐄) ≠ 0)
    (O : RoK.Block (ZMod Q) rt 4 → RoK.Block (ZMod Q) rt 4)
    (short : ∀ kind, ((𝐗).cs kind).cubedLongest 3 ≤ 3) (cube : Fin 3 → ℕ → ℕ → 𝐄)
    (pl : ∀ kind, Fin (Ds kind).queries → Fin ν → Bool)
    (f : (registerSetup G Ms lays words Z S hold (Ds := Ds) sizes hX hc hν hQ hleaves hS long g
      evaluates coords coord faithful two O).First) (point : Fin ℓz → 𝐄)
    (m : (registerSetup G Ms lays words Z S hold (Ds := Ds) sizes hX hc hν hQ hleaves hS long g
      evaluates coords coord faithful two O).Main) (batch' : 𝐄)
    (cleared : (registerSetup G Ms lays words Z S hold (Ds := Ds) sizes hX hc hν hQ hleaves hS long g
      evaluates coords coord faithful two O).Clears pl f point m batch')
    (cubes : ∀ (t : Fin 3) (i : ℕ), i < 2 ^ (ℓ₀ + ℓ₁ + index) →
      (cubeSum wVars fun z => algebraMap (ZMod Q) 𝐄 (m.2 z) * cube t i z) =
        (registerBatch G Ms lays words Z S hold cap Ds hT hT2 both base index
          ((registerSetup G Ms lays words Z S hold (Ds := Ds) sizes hX hc hν hQ hleaves hS long g
      evaluates coords coord faithful two O).view pl f point m batch')).columns wVars
          (fun z => algebraMap (ZMod Q) 𝐄 (m.2 z))
          (registerWeights G Ms lays words Z S hold cap Ds hT hT2 both base
            ((registerSetup G Ms lays words Z S hold (Ds := Ds) sizes hX hc hν hQ hleaves hS long g
      evaluates coords coord faithful two O).view pl f point m batch')) (t, some 3) i ^ 3) :
    (registerReduced G Ms lays words Z S hold (Ds := Ds) sizes hX hc hν hQ hleaves hS long g
      evaluates coords coord faithful two O short cube).Clears pl f point m batch' :=
  DirectCloseCoin.Extra.reduced_clears _ _ pl f point m batch' cleared fun t i row =>
    Register.cubes_held _ _ _ _ _ _ _ _ _ _ _ t i (cubes t i row)

/-- **The second register's encodings lose nothing**: the quotient encoding has a message of 3
elements for each true round polynomial. -/
theorem registerReduced_lossless
    {rt wVars base index : ℕ}
    (sizes : RegisterSizes G Ms lays words Z S hold cap hT hT2 both wVars base index)
    (hX : X.sponge = Duplex.v1) (hc : TowerCoords Z) (hν : ν ≤ 64)
    (hQ : Z.acc.arity ^ Z.accHeight < Q) (hleaves : 2 ^ ν ≤ Z.acc.arity ^ Z.accHeight)
    (hS : ∀ kind, S kind = ((𝐗).cs kind).toSystem)
    (long : ∀ kind, ((𝐗).cs kind).longest ≤ 7) (g : Fq4 Q r)
    (evaluates : ∀ kind, EvaluatesOn g ((𝐑).steps kind).step.code) (coords : ℕ)
    (coord : Fin coords → Fq4 Q r →ₗ[𝐄] 𝐄)
    (faithful : ∀ x : Fq4 Q r, (∀ i, coord i x = 0) → x = 0) (two : (2 : 𝐄) ≠ 0)
    (O : RoK.Block (ZMod Q) rt 4 → RoK.Block (ZMod Q) rt 4)
    (short : ∀ kind, ((𝐗).cs kind).cubedLongest 3 ≤ 3) (cube : Fin 3 → ℕ → ℕ → 𝐄) :
    (registerReduced G Ms lays words Z S hold (Ds := Ds) sizes hX hc hν hQ hleaves hS long g evaluates
      coords coord faithful two O short cube).Lossless :=
  DirectCloseCoin.Extra.absent_lossless _ _
    (registerSetup_lossless G Ms lays words Z S hold (Ds := Ds) sizes hX hc hν hQ hleaves hS long g
      evaluates coords coord faithful two O)
    (registerCubes_names G Ms lays words Z S hold sizes hX hc hν hQ hleaves hS long g evaluates
      coords coord faithful two O short cube)

end ProtogaLattice.Exec.Circuit.TwoSlotStep
