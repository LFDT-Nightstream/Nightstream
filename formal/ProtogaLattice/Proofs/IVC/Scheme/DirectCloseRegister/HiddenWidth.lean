import ProtogaLattice.Proofs.IVC.Scheme.DirectCloseRegister.HiddenLane

/-!
# The columns of the closing lane with the points on columns

Decision record: `paper/decisions/DR-051-final-proof-size-reduction.md`, section 12. The lane
of `hiddenRegisterFC` starts at the first column past its inputs and the points' columns, 408
columns later than the lane of DR-045 at variant R's sizes, and it has as many own columns as
that lane.

* `hiddenRegisterFC_sized`: the lane's columns and rows.
* `hiddenWidth`, `hiddenWidth_eq`: **the lane's own columns are the closing lane's.**
-/

namespace ProtogaLattice.Exec.Circuit.TwoSlotStep

open ProtogaLattice.Relations ProtogaLattice.Protocols.TwoSlot ProtogaLattice.Exec.IVC
open ProtogaLattice.Protocols ProtogaLattice.Protocols.IVC
open ProtogaLattice.Protocols.HashAccumulation ProtogaLattice.RoK ProtogaLattice.RoK.HashTree
open ProtogaLattice.Exec.IVC.DirectFresh FormalCircuit

local notation "Q" => Params.v1Modulus

attribute [local instance high] neZero_64

attribute [local instance] fact_five_lt_v1

variable {r M κ ℓ₀ ℓ₁ ℓz ℓ₂ t : ℕ} [Fact (NonSquare Q r)] [Fact (TowerNonSquare Q r)]
  {X : LaneTwoSlotIVC Q r 64 M κ ℓ₀ ℓ₁ ℓz 4 ℓ₂ t} {h8 : 4 + 4 < 2 ^ ℓz}
  {ν lam l₂ sp tq ρ : ℕ}
  (Z : CompiledStep (ZMod Q) (Fq4 Q r) 4 (ℓ₀ + ℓ₁) (4 + 4) (2 ^ ℓz) ν lam l₂ sp tq ρ)
  (cap pq : ℕ)

local notation "𝐓" => rConsts X (CompiledStep.accLen Z)
local notation "𝐁" => stepShape X h8
local notation "𝐇" => closeInputWidth r κ ℓ₀ ℓ₁ ℓ₂ t Z.acc 4 cap Z.accHeight pq +
  2 * pointBlock (ℓ₀ + ℓ₁) ν

variable (hT : 0 < Z.acc.arity) (hT2 : 2 * Z.acc.arity ≤ Q)

/-- **The lane with the points on columns has the closing lane's own columns and its rows with
eleven more.** -/
theorem hiddenRegisterFC_sized [CloseMode Z.acc] (key : Slots (Fin 4 → Fin Q))
    (P : ClosePublic (Fq4 Q r) 𝐁.zw (ℓ₀ + ℓ₁) ν pq) :
    (hiddenRegisterFC Z cap pq hT hT2 key P).Sized
      (closeLaneWidth Z.acc 64 κ ℓ₀ ℓ₁ 4 ℓ₂ t 𝐁.zw 𝐁.w cap (4 + 4) (ℓ₀ + ℓ₁) (4 + 4) ν
        Z.accHeight pq + (0 + 0) + (0 + (4 * 0 + 4 * 0)))
      (closeLaneHeight Z.acc 64 κ ℓ₀ ℓ₁ 4 ℓ₂ t 𝐁.zw 𝐁.w cap (4 + 4) (ℓ₀ + ℓ₁) (4 + 4) ν
        Z.accHeight pq + (1 + 1) + (1 + (4 * 1 + 4 * 1))) := by
  have shown : ((closeLaneFC 𝐁 𝐓 Z.acc hT hT2 (hiddenInputs Z cap pq key P)).andThen fun _ =>
      (condEqCircuit (Lin.ofConst (closeAbsent 𝐁 P .light))
        (sideFlag (hiddenInputs Z cap pq key P).sides.light) (Lin.ofConst 0)).andThen fun _ =>
      condEqCircuit (Lin.ofConst (closeAbsent 𝐁 P .refresh))
        (sideFlag (hiddenInputs Z cap pq key P).sides.refresh) (Lin.ofConst 0)).Sized
      (closeLaneWidth Z.acc 64 κ ℓ₀ ℓ₁ 4 ℓ₂ t 𝐁.zw 𝐁.w cap (4 + 4) (ℓ₀ + ℓ₁) (4 + 4) ν
        Z.accHeight pq + (0 + 0))
      (closeLaneHeight Z.acc 64 κ ℓ₀ ℓ₁ 4 ℓ₂ t 𝐁.zw 𝐁.w cap (4 + 4) (ℓ₀ + ℓ₁) (4 + 4) ν
        Z.accHeight pq + (1 + 1)) := by
    refine (closeLaneFC_sized 𝐁 𝐓 Z.acc hT hT2 _).andThen fun _ => ?_
    exact (condEqCircuit_sized _ _ _).andThen fun _ => condEqCircuit_sized _ _ _
  have last : (closeLastFC (cap := cap) (h := Z.accHeight) (tq := pq) 𝐁 Z.acc).Sized
      (0 + (4 * 0 + 4 * 0)) (1 + (4 * 1 + 4 * 1)) := by
    unfold closeLastFC
    refine (eqCircuit_sized _ _).andThen fun _ => ?_
    exact (eachFC_sized _ fun _ => condEqCircuit_sized _ _ _).andThen fun _ =>
      eachFC_sized _ fun _ => condEqCircuit_sized _ _ _
  exact shown.andThen fun _ => last

/-- The number of own columns of the lane with the points on columns. -/
def hiddenWidth [mode : CloseMode Z.acc] (key : Slots (Fin 4 → Fin Q))
    (P : ClosePublic (Fq4 Q r) 𝐁.zw (ℓ₀ + ℓ₁) ν pq) : ℕ :=
  width ((hiddenRegisterFC Z cap pq hT hT2 key P).main.ops (𝐇))

/-- **The lane with the points on columns has as many own columns as the closing lane.** -/
theorem hiddenWidth_eq [CloseMode Z.acc] (key : Slots (Fin 4 → Fin Q))
    (P : ClosePublic (Fq4 Q r) 𝐁.zw (ℓ₀ + ℓ₁) ν pq) :
    hiddenWidth Z cap pq hT hT2 key P =
      closeLaneWidth Z.acc 64 κ ℓ₀ ℓ₁ 4 ℓ₂ t 𝐁.zw 𝐁.w cap (4 + 4) (ℓ₀ + ℓ₁) (4 + 4) ν
        Z.accHeight pq :=
  ((hiddenRegisterFC_sized Z cap pq hT hT2 key P).width _).trans (by omega)

end ProtogaLattice.Exec.Circuit.TwoSlotStep
