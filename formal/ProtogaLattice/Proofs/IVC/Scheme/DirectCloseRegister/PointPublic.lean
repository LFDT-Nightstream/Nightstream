import ProtogaLattice.Proofs.IVC.Scheme.DirectCloseRegister.PointFree
import ProtogaLattice.Proofs.IVC.Scheme.TwoSlotRDirectCloseFreeRegister

/-!
# The setup with committed points: the cells that are not read are a function of the view

Decision record: `paper/decisions/DR-051-final-proof-size-reduction.md`, section 22.

The cells that `pointFree` reads of a first message's table are those of the hosted kinds
that are present. The verifier's view holds which kinds have an accumulator, so the cells
with no weight are a function of the view (`Free.Public`), and the game on a first message
with a table is the game of a register (`Solved.freeGame_eq`).

* `freeCell_hosted`: the cells read are those of the hosted kinds that are present.
* `pointPublic`: **the cells of `pointFree` with no weight, as a function of the view.**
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
local notation "𝐖" => closeInputWidth r κ ℓ₀ ℓ₁ ℓ₂ t Z.acc 4 cap Z.accHeight pq
local notation "𝐇" => closeInputWidth r κ ℓ₀ ℓ₁ ℓ₂ t Z.acc 4 cap Z.accHeight pq +
  2 * pointBlock (ℓ₀ + ℓ₁) ν

variable {hT : 0 < Z.acc.arity} {hT2 : 2 * Z.acc.arity ≤ Q}

omit [Fact (NonSquare Q r)] [Fact (TowerNonSquare Q r)] in
/-- **The cells read are those of the hosted kinds that are present.** -/
theorem freeCell_hosted {a : ℕ} (fbase qbase m ν ℓz D : ℕ) (few : a ≤ 2)
    (present : CircuitKind → Bool) (x : ℕ) :
    freeCell a fbase qbase m ν ℓz D present x =
      freeCell a fbase qbase m ν ℓz D
        (fun kind => decide (kindIndex kind < a) && present kind) x := by
  have index : ∀ i, i < a → kindIndex (kindAt i) < a := fun i small => by
    rw [kindIndex_kindAt_lt (by omega)]
    exact small
  unfold freeCell
  split_ifs with first points
  · unfold firstMarked
    have width : x - fbase < 2 * a * (4 * 2 ^ ℓz) + 2 * a * 64 := by
      have := first.2
      unfold firstWidth at this
      omega
    split_ifs with low
    · have hosted : (x - fbase) / (4 * 2 ^ ℓz) / 2 < a := by
        have : (x - fbase) / (4 * 2 ^ ℓz) < 2 * a :=
          Nat.div_lt_of_lt_mul (by rw [Nat.mul_comm]; exact low)
        omega
      dsimp only
      rw [decide_eq_true (index _ hosted), Bool.true_and]
    · have hosted : (x - fbase - 2 * a * (4 * 2 ^ ℓz)) / 64 / 2 < a := by omega
      dsimp only
      rw [decide_eq_true (index _ hosted), Bool.true_and]
    · have hosted : (x - fbase - 2 * a * (4 * 2 ^ ℓz)) / 64 / 2 < a := by omega
      dsimp only
      rw [decide_eq_true (index _ hosted), Bool.true_and]
  · unfold pointMarked
    cases held : decide (kindIndex (kindAt ((x - qbase) / pointWidth m ν)) < a) <;>
      simp [held]
  · rfl

/-- **The cells of `pointFree` with no weight, as a function of the view**: the cells that
the setup takes from the first message, less those of the hosted kinds whose accumulator the
view holds. -/
def pointPublic [mode : CloseMode Z.acc] {a wVars fbase pbase base index : ℕ}
    (sizes : AccSizes G Ms lays words Z S hold cap pq hT hT2 a wVars fbase pbase base index)
    (hX : X.sponge = Duplex.v1) (hc : TowerCoords Z) (hν : ν ≤ 64)
    (hQ : Z.acc.arity ^ Z.accHeight < Q) (hleaves : 2 ^ ν ≤ Z.acc.arity ^ Z.accHeight)
    (hS : ∀ kind, S kind = ((𝐗).cs kind).toSystem)
    (long : ∀ kind, ((𝐗).cs kind).longest ≤ 7) (g : Fq4 Q r)
    (evaluates : ∀ kind, EvaluatesOn g ((𝐑).steps kind).step.code) (two : (2 : 𝐄) ≠ 0)
    (few : a ≤ 2) :
    (pointFree G Ms lays words Z S hold (Ds := Ds) (hq := hq) sizes hX hc hν hQ hleaves hS long g
      evaluates two few).Public where
  mask V := unreadCells (earlyCell a fbase 𝐖 (ℓ₀ + ℓ₁) ν ℓz)
    (freeCell a fbase 𝐖 (ℓ₀ + ℓ₁) ν ℓz Z.acc.digest fun kind => (V.accs kind).isSome)
  unread pl f point m batch := by
    refine congrArg (unreadCells (earlyCell a fbase 𝐖 (ℓ₀ + ℓ₁) ν ℓz)) (funext fun x => ?_)
    change freeCell a fbase 𝐖 (ℓ₀ + ℓ₁) ν ℓz Z.acc.digest (fun kind => (f.present kind).isSome)
        x =
      freeCell a fbase 𝐖 (ℓ₀ + ℓ₁) ν ℓz Z.acc.digest (fun kind =>
        ((hostedFirst a (cellEntries ℓz a fbase 𝐖 f.present f.table) kind).map fun t =>
          (⟨t.1.claim.α, t.1.claim.τ, t.1.claim.η⟩ : AccShown (Fq4 Q r) (ℓ₀ + ℓ₁) ν)).isSome) x
    rw [freeCell_hosted fbase 𝐖 (ℓ₀ + ℓ₁) ν ℓz Z.acc.digest few]
    refine congrArg (fun present => freeCell a fbase 𝐖 (ℓ₀ + ℓ₁) ν ℓz Z.acc.digest present x)
      (funext fun kind => ?_)
    unfold hostedFirst cellEntries
    by_cases hosted : kindIndex kind < a
    · rw [decide_eq_true hosted, ite_eq_left hosted, Bool.true_and, Option.isSome_map,
        Option.isSome_map]
    · rw [decide_eq_false hosted, ite_eq_right hosted]
      rfl
  inside f x read := pointFree_cells_early G Ms lays words Z S hold sizes hX hc hν hQ hleaves hS
    long g evaluates two few f read

end ProtogaLattice.Exec.Circuit.TwoSlotStep
