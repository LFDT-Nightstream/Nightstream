import ProtogaLattice.Proofs.IVC.Scheme.DirectCloseRegister.Setup
import ProtogaLattice.Proofs.IVC.Scheme.TwoSlotRDirectCloseCoinClear
import ProtogaLattice.Proofs.IVC.Scheme.TwoSlotRDirectCloseCoinComplete

/-!
# The register's setup: its encodings lose nothing, and what the game shows with it

Decision record: `paper/decisions/DR-045-direct-close-compression.md`, section 11.

* `registerSetup_absent`: the setup's first message holds no hash accumulator.
* `registerSetup_lossless`: **the setup's encodings lose nothing** (`DirectCloseCoin.Lossless`):
  the quotient encoding has a message of 7 elements for each true round polynomial, because
  the setup has no side claim, and the named message holds the true named values, because the
  refresh kind's lane of the register of the light kind alone has zero weights.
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

variable {hT : 0 < Z.acc.arity} {hT2 : 2 * Z.acc.arity ≤ Q} {both : Bool}

/-- **The setup's first message holds no hash accumulator.** -/
theorem registerSetup_absent
    {rt wVars base index : ℕ}
    (sizes : RegisterSizes G Ms lays words Z S hold cap hT hT2 both wVars base index)
    (hX : X.sponge = Duplex.v1) (hc : TowerCoords Z) (hν : ν ≤ 64)
    (hQ : Z.acc.arity ^ Z.accHeight < Q) (hleaves : 2 ^ ν ≤ Z.acc.arity ^ Z.accHeight)
    (hS : ∀ kind, S kind = ((𝐗).cs kind).toSystem)
    (long : ∀ kind, ((𝐗).cs kind).longest ≤ 7) (g : Fq4 Q r)
    (evaluates : ∀ kind, EvaluatesOn g ((𝐑).steps kind).step.code) (coords : ℕ)
    (coord : Fin coords → Fq4 Q r →ₗ[𝐄] 𝐄)
    (faithful : ∀ x : Fq4 Q r, (∀ i, coord i x = 0) → x = 0) (two : (2 : 𝐄) ≠ 0)
    (O : RoK.Block (ZMod Q) rt 4 → RoK.Block (ZMod Q) rt 4) (f : (registerSetup G Ms lays words Z S hold (Ds := Ds) sizes hX hc hν hQ hleaves hS long g
      evaluates coords coord faithful two O).First) (kind : CircuitKind) :
    ((registerSetup G Ms lays words Z S hold (Ds := Ds) sizes hX hc hν hQ hleaves hS long g
      evaluates coords coord faithful two O).opening f).first kind = none :=
  rfl

/-- **The setup's encodings lose nothing.** -/
theorem registerSetup_lossless
    {rt wVars base index : ℕ}
    (sizes : RegisterSizes G Ms lays words Z S hold cap hT hT2 both wVars base index)
    (hX : X.sponge = Duplex.v1) (hc : TowerCoords Z) (hν : ν ≤ 64)
    (hQ : Z.acc.arity ^ Z.accHeight < Q) (hleaves : 2 ^ ν ≤ Z.acc.arity ^ Z.accHeight)
    (hS : ∀ kind, S kind = ((𝐗).cs kind).toSystem)
    (long : ∀ kind, ((𝐗).cs kind).longest ≤ 7) (g : Fq4 Q r)
    (evaluates : ∀ kind, EvaluatesOn g ((𝐑).steps kind).step.code) (coords : ℕ)
    (coord : Fin coords → Fq4 Q r →ₗ[𝐄] 𝐄)
    (faithful : ∀ x : Fq4 Q r, (∀ i, coord i x = 0) → x = 0) (two : (2 : 𝐄) ≠ 0)
    (O : RoK.Block (ZMod Q) rt 4 → RoK.Block (ZMod Q) rt 4) : (registerSetup G Ms lays words Z S hold (Ds := Ds) sizes hX hc hν hQ hleaves hS long g
      evaluates coords coord faithful two O).Lossless := by
  refine ⟨fun pl f point m batch' ζ α γ β mix at' inside => ?_,
    fun pl f point m batch' at' => ?_⟩
  · refine quotient_encodes_rounds (d := 7) (fun j => ?_) rfl (fun _ => ?_) (fun _ => ?_) _ α γ β
      mix at' inside
    · exact Register.members _ _ _ _ _ _ long j
    · exact (DirectCloseCompact.side_absent _ _ (fun _ => rfl) ζ _).1
    · exact (DirectCloseCompact.side_absent _ _ (fun _ => rfl) ζ _).2
  · cases both
    · refine ⟨fun k e => cubeSum wVars fun x => algebraMap (ZMod Q) 𝐄 (m.2 x) *
        mle at' fun i => registerWeights G Ms lays words Z S hold cap Ds hT hT2 false base
          (CompactView.at pl ⟨f.1, f.2.1, f.2.2, fun _ => none⟩ m.1 point batch')
          (![0, 2] k) e i x, ?_⟩
      funext c e
      fin_cases c
      · rfl
      · have zero : ∀ i x, SharedLane.weights (E := 𝐄) ((𝐗).cs .refresh) 0
            (stepRead X h8 Z cap 0 base (registerStride false) .refresh) e i x = 0 :=
          fun i x => ite_eq_right (Nat.not_lt_zero _)
        symm
        change cubeSum wVars (fun x => algebraMap (ZMod Q) 𝐄 (m.2 x) *
          mle at' fun i => SharedLane.weights (E := 𝐄) ((𝐗).cs .refresh) 0
            (stepRead X h8 Z cap 0 base (registerStride false) .refresh) e i x) = 0
        simp only [zero, mle_const, mul_zero, Lib.cubeSum_zero]
      · rfl
    · exact ⟨_, rfl⟩

end ProtogaLattice.Exec.Circuit.TwoSlotStep
