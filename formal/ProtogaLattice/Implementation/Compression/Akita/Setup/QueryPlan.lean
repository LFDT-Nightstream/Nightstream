import ProtogaLattice.Implementation.Compression.Akita.Setup.Query
import ProtogaLattice.Implementation.Compression.Akita.Relation.Matrix

/-!
# Registered ordinary Akita Stage 3 setup layout

Akita d50f700, `SetupContributionPlan::prepare`,
`build_group_role_tensors` and `build_group_b_setup_tensors`. Each registered
root group has one claim and one witness unit. The common opening ring has
256 coefficients, and its two 128-coefficient planes share each digit index.
-/

namespace ProtogaLattice.Exec.IVC.Lane.AkitaSetupQueryPlan

open AkitaSetupQuery CompressedArgument Compression.Lib
attribute [local instance] Circuit.fact_nonSquare_v1

private structure Group extends AkitaRelationMatrix.Group where
  dOffset : ℕ

private def openingDim : ℕ := 256

private def Group.dWidth (g : Group) : ℕ :=
  g.profile.geometry.blocks * AkitaStageTwoPacking.openingGadget.depth

private def Group.aRatio (g : Group) (base : ℕ) : ℕ := g.profile.inner.dimension / base
private def Group.bRatio (g : Group) (base : ℕ) : ℕ := g.profile.outer.dimension / base

private def unit (count left right : ℕ) : Axis := ⟨left, right, List.replicate count 1⟩

private def Group.aRole (g : Group) (base : ℕ) (tau1 : List E) : Role :=
  let ratio := g.aRatio base
  let p := g.profile
  let fold : Axis := ⟨0, ratio, (List.range g.layout.foldDepth).map fun i =>
    -(AkitaStageTwoPacking.openingGadget.weight i)⟩
  let rows : Axis := ⟨p.inner.width, 0, (List.range p.inner.rank).map fun i =>
    eqAt tau1 (g.toGroup.innerRow + i)⟩
  ⟨ratio.log2, [⟨0, g.layout.zStart / base, 1,
    [unit p.inner.width 1 (ratio * g.layout.foldDepth), fold, rows]⟩]⟩

private def Group.bRole (g : Group) (base : ℕ) (tau1 : List E) : Role :=
  let ratio := g.bRatio base
  let p := g.profile
  let start := g.toGroup.tStart / base
  ⟨ratio.log2, (List.range g.toGroup.outerRows).map fun row =>
    ⟨0, start + row * p.outer.width * ratio, eqAt tau1 (g.toGroup.outerRow + row),
      [unit p.outer.width 1 ratio]⟩⟩

private def Group.dRole (g : Group) (base : ℕ) (tau1 : List E) (row : ℕ) : Role :=
  let ratio := openingDim / base
  ⟨ratio.log2, [⟨g.dOffset, g.layout.eStart / base, eqAt tau1 row,
    [unit g.dWidth 1 ratio]⟩]⟩

private def groups (gs : Fin 3 → AkitaRelationMatrix.Group) : List Group :=
  let inv : Group := ⟨gs 2, 0⟩
  let key : Group := ⟨gs 0, inv.dWidth⟩
  let witness : Group := ⟨gs 1, inv.dWidth + key.dWidth⟩
  [inv,key,witness]

private def Group.commonDim (g : Group) : ℕ :=
  min g.profile.inner.dimension g.profile.outer.dimension

private def Group.indexExtent (g : Group) (base : ℕ) : ℕ :=
  max ((g.dOffset + g.dWidth) * (openingDim / base))
    (max (g.profile.inner.rank * g.profile.inner.width * g.aRatio base)
      (g.profile.outer.width * g.bRatio base))

/-- Compile the A, B, and D tensors using the replayed relation row point.
Fails for an unregistered schedule or a row point of the wrong length. -/
def prepare (row : ℕ × ℕ) (tau1 : List E) : Option (Geometry × List Role) := do
  let matrixGroups ← AkitaRelationMatrix.groups row
  let gs := groups matrixGroups
  let shape ← AkitaRingSwitch.shape row
  guard (tau1.length = shape.tau1Vars)
  let relationBits := AkitaRelationMatrix.coefficientBits
  let base := (gs.map Group.commonDim).foldl min openingDim
  let setupBits := base.log2
  let extent := (gs.map fun g => g.indexExtent base).foldl max 0
  let geometry : Geometry := ⟨relationBits, setupBits, shape.tau0Vars - relationBits,
    (extent - 1).log2 + 1⟩
  let witness := matrixGroups 1
  let setupRow := witness.outerRow + witness.outerRows
  let roles := gs.flatMap fun g => [g.dRole base tau1 setupRow, g.bRole base tau1, g.aRole base tau1]
  return (geometry,roles)

/-- Evaluate the ordinary root singleton's weight on the replayed sumcheck points.
The Stage 3 point must have exactly the schedule's natural setup-domain arity. -/
def weight (row : ℕ × ℕ) (alpha : E) (tau1 stageTwo stageThree : List E) : Option E := do
  let (geometry,roles) ← prepare row tau1
  guard (stageThree.length = geometry.setupBits + geometry.setupIndexBits)
  AkitaSetupQuery.weight geometry roles alpha stageTwo stageThree

def check (row : ℕ × ℕ) (alpha : E) (tau1 stageTwo stageThree : List E)
    (prefixEval output : E) : Bool :=
  (weight row alpha tau1 stageTwo stageThree).any fun w => decide (output = prefixEval * w)

theorem checked_iff (row : ℕ × ℕ) (alpha : E) (tau1 stageTwo stageThree : List E)
    (prefixEval output : E) :
    check row alpha tau1 stageTwo stageThree prefixEval output = true ↔
      ∃ w, weight row alpha tau1 stageTwo stageThree = some w ∧ output = prefixEval * w := by
  unfold check
  cases h : weight row alpha tau1 stageTwo stageThree <;> simp

end ProtogaLattice.Exec.IVC.Lane.AkitaSetupQueryPlan
