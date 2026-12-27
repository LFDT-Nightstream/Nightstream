import ProtogaLattice.Proofs.IVC.Scheme.DirectCloseRegister.Setup
import ProtogaLattice.Proofs.IVC.Scheme.TwoSlotRDirectCloseCoinCompiled
import tests.Meta.AxiomAudit

/-!
# Variant R: the direct close's game compiled over a duplex sponge, at the tree's setups

Decision record: `paper/decisions/DR-013-fiat-shamir-assumption.md`, Next item 1.

`DirectCloseCoin.compiled_relaxed_on` and `DirectCloseCoin.compiled_composed_on`
(`Proofs.IVC.Scheme.TwoSlotRDirectCloseCoinCompiled`) take a codec of the setup's game. The
setup of a run with no hash accumulator, `registerSetup`, has a first message that holds a
natural number, so its game has no codec over a finite field and the two bounds say nothing of
it.

* `registerSetup_no_codec`: no codec of the game of `registerSetup` over a finite field.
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
  {G : ∀ kind, FoldGadget (stepShape X h8) kind} {Ms : CircuitKind → SideGadget}
  {lays : Slots (LaneLayoutC ℓz (2 ^ ℓ₁) 64)} {words : Slots (List ℕ)}
  {Z : CompiledStep (ZMod Q) (Fq4 Q r) 4 (ℓ₀ + ℓ₁) (4 + 4) (2 ^ ℓz) ν lam l₂ sp tq ρ}
  {S : CircuitKind → EquationSystem (ZMod Q) (ℓ₀ + ℓ₁) (4 + 4) (2 ^ ℓz)} {hold : 0 < l₂}
  {cap : ℕ} {Ds : CircuitKind → SpotDecider (ZMod Q) 4}
  {hT : 0 < Z.acc.arity} {hT2 : 2 * Z.acc.arity ≤ Q} {both : Bool}
  [DecidableEq (Fq4 Q r)]

local notation "𝐑" => rVariant X h8 G (rConsts X (CompiledStep.accLen Z)) Ms lays words Z S hold
local notation "𝐗" => rStepIVC X h8 G (rConsts X (CompiledStep.accLen Z)) Ms lays words
local notation "𝐄" => Fq2 Q r

/-- **The game of `registerSetup` has no codec over a finite field.** Its first message is a
natural number with two states, and a codec encodes it injectively in a fixed number of
elements. -/
theorem registerSetup_no_codec {rt wVars base index : ℕ}
    (sizes : RegisterSizes G Ms lays words Z S hold cap hT hT2 both wVars base index)
    (hX : X.sponge = Duplex.v1) (hc : TowerCoords Z) (hν : ν ≤ 64)
    (hQ : Z.acc.arity ^ Z.accHeight < Q) (hleaves : 2 ^ ν ≤ Z.acc.arity ^ Z.accHeight)
    (hS : ∀ kind, S kind = ((𝐗).cs kind).toSystem)
    (long : ∀ kind, ((𝐗).cs kind).longest ≤ 7) (g : Fq4 Q r)
    (evaluates : ∀ kind, EvaluatesOn g ((𝐑).steps kind).step.code) (coords : ℕ)
    (coord : Fin coords → Fq4 Q r →ₗ[𝐄] 𝐄)
    (faithful : ∀ x : Fq4 Q r, (∀ i, coord i x = 0) → x = 0) (two : (2 : 𝐄) ≠ 0)
    (O : RoK.Block (ZMod Q) rt 4 → RoK.Block (ZMod Q) rt 4) (F : Type) [Fintype F] :
    IsEmpty (Codec F (registerSetup (Ds := Ds) G Ms lays words Z S hold sizes hX hc hν hQ hleaves hS long g evaluates
      coords coord faithful two O).game) := by
  have infinite : Infinite (registerSetup (Ds := Ds) G Ms lays words Z S hold sizes hX hc hν hQ hleaves hS long g
      evaluates coords coord faithful two O).First :=
    inferInstanceAs (Infinite (ℕ × (𝐑).types.State × (𝐑).types.State))
  exact DirectCloseCoin.not_codec_of_infinite_first _

end ProtogaLattice.Exec.Circuit.TwoSlotStep

#audit_axioms ProtogaLattice.Exec.IVC.LaneTwoSlotIVC.VariantR.DirectCloseCoin.not_codec_of_infinite_first
#audit_axioms ProtogaLattice.Exec.IVC.LaneTwoSlotIVC.VariantR.DirectCloseCoin.compiled_relaxed_on
#audit_axioms ProtogaLattice.Exec.IVC.LaneTwoSlotIVC.VariantR.DirectCloseCoin.compiled_composed_on
#audit_axioms ProtogaLattice.Exec.Circuit.TwoSlotStep.registerSetup_no_codec
