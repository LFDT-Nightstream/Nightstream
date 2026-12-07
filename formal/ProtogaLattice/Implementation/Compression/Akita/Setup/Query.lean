import ProtogaLattice.Proofs.Compression.Lib.Cube
import ProtogaLattice.Implementation.Compression.Akita.Relation.Matrix

/-!
# Ordinary Akita Stage 3 setup-query weight

Akita d50f700, `akita-types/src/setup_claims/query.rs::SetupQuery::evaluate_weight`
and `setup_contribution/setup_index_weight.rs::SetupIndexWeightMle::evaluate`.
The singleton uses a lifted power functional and a coefficient of one.
-/

namespace ProtogaLattice.Exec.IVC.Lane.AkitaSetupQuery

open Compression.Lib CompressedArgument
attribute [local instance] Circuit.fact_nonSquare_v1

def powerEval {K : Type} [CommRing K] (a : K) : List K → K
  | [] => 1
  | x :: xs => (1 - x + a * x) * powerEval (a ^ 2) xs

theorem fold_power {K : Type} [CommRing K] (a : K) (point : List K) (j : ℕ) :
    fold point (fun i => a ^ i) j = powerEval a point * (a ^ (2 ^ point.length)) ^ j := by
  induction point generalizing a with
  | nil => simp [fold, powerEval]
  | cons x xs ih =>
    have step : bindLow x (fun i => a ^ i) =
        fun i => (1 - x + a * x) * (a ^ 2) ^ i := by
      funext i
      rw [bindLow, pow_add, pow_mul a]
      ring
    simp only [fold, step, fold_mul_left, ih, powerEval, List.length_cons]
    rw [← pow_mul a 2, pow_succ (2 : ℕ) xs.length, Nat.mul_comm 2]
    ring

theorem powerEval_eq_mle {K : Type} [CommRing K] (a : K) (point : List K) :
    powerEval a point = mle point (fun i => a ^ i) := by
  simp [mle, fold_power]

structure Axis where
  leftStride : ℕ
  rightStride : ℕ
  scalars : List E

structure Tensor where
  leftOffset : ℕ
  rightOffset : ℕ
  scalar : E
  axes : List Axis

def contractAxes (left right : ℕ → E) : List Axis → ℕ → ℕ → E
  | [], i, j => left i * right j
  | axis :: rest, i, j =>
      (axis.scalars.foldl (fun (k, total) value =>
        (k + 1, total + value * contractAxes left right rest
          (i + k * axis.leftStride) (j + k * axis.rightStride))) (0, 0)).2

def Tensor.contract (t : Tensor) (left right : ℕ → E) : E :=
  t.scalar * contractAxes left right t.axes t.leftOffset t.rightOffset

def Tensor.fits (t : Tensor) (leftBits rightBits rightLanes : ℕ) : Bool :=
  t.axes.all (fun axis => !axis.scalars.isEmpty) &&
    let leftExtent := (t.axes.map fun axis => (axis.scalars.length - 1) * axis.leftStride).sum
    let rightExtent := (t.axes.map fun axis => (axis.scalars.length - 1) * axis.rightStride).sum
    decide (t.leftOffset + leftExtent < 2 ^ leftBits ∧
      t.rightOffset + rightExtent + (rightLanes - 1) < 2 ^ rightBits)

structure Role where
  laneBits : ℕ
  tensors : List Tensor

/-- Tensor left addresses use native role-ring indices. Right addresses use setup-base
indices after the relation-base bridge, before factoring the role's relation lanes. -/
def Role.project (role : Role) (basePower : E) : List Tensor :=
  let axis : Axis := ⟨0, 1, (List.range (2 ^ role.laneBits)).map fun i => basePower ^ i⟩
  role.tensors.map fun t => { t with axes := t.axes ++ [axis] }

def Role.evaluate (role : Role) (baseBits : ℕ) (alpha : E) (setup relation : List E) : E :=
  let basePower := alpha ^ (2 ^ baseBits : ℕ)
  let left := AkitaRelationMatrix.selector (setup.drop role.laneBits)
  let right := AkitaRelationMatrix.selector relation
  powerEval basePower (setup.take role.laneBits) *
    ((role.project basePower).map fun t => t.contract left.get right.get).sum

structure Geometry where
  relationBits : ℕ
  setupBits : ℕ
  relationAddressBits : ℕ
  setupIndexBits : ℕ

/-- The relation point is the Stage 2 replay point including its low coefficient coordinates.
The tensor roles are the A, B, and D contributions after native row weighting and embedding. -/
def weight (g : Geometry) (roles : List Role) (alpha : E)
    (stageTwo stageThree : List E) : Option E := do
  guard (g.relationBits ≤ g.setupBits ∧
    stageTwo.length = g.relationBits + g.relationAddressBits ∧
    g.setupBits + g.setupIndexBits ≤ stageThree.length ∧
    g.setupBits - g.relationBits ≤ g.relationAddressBits ∧
    roles.all (fun role => decide (role.laneBits ≤ g.setupIndexBits ∧
      role.laneBits ≤ g.relationAddressBits - (g.setupBits - g.relationBits))))
  let bridge := (stageTwo.drop g.relationBits).take (g.setupBits - g.relationBits)
  let relation := stageTwo.drop g.setupBits
  guard (roles.all fun role => role.tensors.all fun t =>
    t.fits (g.setupIndexBits - role.laneBits) relation.length (2 ^ role.laneBits))
  let coefficient := stageThree.take g.setupBits
  let setup := (stageThree.drop g.setupBits).take g.setupIndexBits
  let high := stageThree.drop (g.setupBits + g.setupIndexBits)
  return powerEval alpha coefficient *
    (powerEval (alpha ^ (2 ^ g.relationBits : ℕ)) bridge *
      (roles.map fun role => role.evaluate g.setupBits alpha setup relation).sum) * eqAt high 0

def check (g : Geometry) (roles : List Role) (alpha : E)
    (stageTwo stageThree : List E) (prefixEval output : E) : Bool :=
  (weight g roles alpha stageTwo stageThree).any fun w => decide (output = prefixEval * w)

theorem checked_iff (g : Geometry) (roles : List Role) (alpha : E)
    (stageTwo stageThree : List E) (prefixEval output : E) :
    check g roles alpha stageTwo stageThree prefixEval output = true ↔
      ∃ w, weight g roles alpha stageTwo stageThree = some w ∧ output = prefixEval * w := by
  unfold check
  cases h : weight g roles alpha stageTwo stageThree <;> simp

end ProtogaLattice.Exec.IVC.Lane.AkitaSetupQuery
