import ProtogaLattice.Claims.TwoAccumulator.DirectCloseAccSetup
import ProtogaLattice.Claims.TwoAccumulator.DirectCloseAccHonest
import ProtogaLattice.Proofs.IVC.Scheme.DirectCloseRegister.AccSetupIdeal
import tests.Meta.AxiomAudit

/-!
# The mode of the closing lane: the five claims of the register in the deployed mode

Decision record: `paper/decisions/DR-048-ideal-closing-lane.md`.

Five claims of `Claims.TwoAccumulator` take the lane's mode as an instance, `[CloseMode Z.acc]`,
and say of the deployed register what the default instance `CloseMode.deployed` makes them say.
This file has no instance of `CloseMode` of its own. It states each claim with no mode in its
binders, the paths' binding written as `PathsOpenAt` on Poseidon2, and proves it from the claim.
An instance that changed the mode where a claim is used would change these statements, and the
file would not build.

* `closeMode_default`, `accPathsBound_default`, `accPathsBound_ideal`: instance resolution
  gives the deployed mode, in which the register binds the paths on Poseidon2, and the ideal
  mode binds their shape alone.
* `direct_close_acc_register_binds_deployed`, `direct_close_acc_register_clears_deployed`,
  `direct_close_acc_setup_lossless_deployed`, `direct_close_acc_honest_clears_deployed`,
  `direct_close_acc_setup_complete_deployed`: **the five claims in the deployed mode.**
-/

namespace ProtogaLattice.Tests.DirectCloseModePin

open ProtogaLattice.Claims.TwoAccumulator

open ProtogaLattice ProtogaLattice.Exec ProtogaLattice.Exec.Circuit
open ProtogaLattice.Exec.Circuit.TwoSlotStep
open ProtogaLattice.Relations ProtogaLattice.Protocols.TwoSlot ProtogaLattice.Exec.IVC
open ProtogaLattice.Protocols ProtogaLattice.Protocols.IVC ProtogaLattice.Math
open ProtogaLattice.Protocols.HashAccumulation ProtogaLattice.Protocols.HashAccumulation.CompiledStep
open ProtogaLattice.Exec.IVC.LaneTwoSlotIVC ProtogaLattice.RoK ProtogaLattice.RoK.Code
open ProtogaLattice.RoK.HashTree ProtogaLattice.Compression ProtogaLattice.Compression.Lib
open ProtogaLattice.Compression.Game
open ProtogaLattice.Exec.IVC.DirectFresh ProtogaLattice.Exec.IVC.DirectFresh.SharedLane
open ProtogaLattice.Exec.IVC.LaneTwoSlotIVC.VariantR


attribute [local instance high] neZero_64

attribute [local instance] fact_five_lt_v1

variable {r M κ ℓ₀ ℓ₁ ℓz ℓ₂ t : ℕ} [Fact (NonSquare Params.v1Modulus r)] [Fact (TowerNonSquare Params.v1Modulus r)]
  {X : LaneTwoSlotIVC Params.v1Modulus r 64 M κ ℓ₀ ℓ₁ ℓz 4 ℓ₂ t} {h8 : 4 + 4 < 2 ^ ℓz}
  {ν lam l₂ sp tq ρ : ℕ}
  (G : ∀ kind, FoldGadget (stepShape X h8) kind) (Ms : CircuitKind → SideGadget)
  (lays : Slots (LaneLayoutC ℓz (2 ^ ℓ₁) 64)) (words : Slots (List ℕ))
  (Z : CompiledStep (ZMod Params.v1Modulus) (Fq4 Params.v1Modulus r) 4 (ℓ₀ + ℓ₁) (4 + 4) (2 ^ ℓz) ν lam l₂ sp tq ρ)
  (S : CircuitKind → EquationSystem (ZMod Params.v1Modulus) (ℓ₀ + ℓ₁) (4 + 4) (2 ^ ℓz)) (hold : 0 < l₂)
  {cap pq : ℕ} {Ds : CircuitKind → SpotDecider (ZMod Params.v1Modulus) 4}
  {hq : ∀ kind, (Ds kind).queries = pq}

variable {hT : 0 < Z.acc.arity} {hT2 : 2 * Z.acc.arity ≤ Params.v1Modulus}

/-- With no instance in scope, resolution gives the deployed mode. -/
theorem closeMode_default : (inferInstance : CloseMode Z.acc) = CloseMode.deployed := rfl

/-- In the deployed mode the register binds the paths on Poseidon2. -/
theorem accPathsBound_default {E : Type} (pl : ∀ kind, Fin (Ds kind).queries → Fin ν → Bool)
    (T : (rVariant X h8 G (rConsts X (CompiledStep.accLen Z)) Ms lays words Z S hold).CloseTranscript Ds E) :
    AccPathsBound G Ms lays words Z S hold Ds pl T =
      PathsOpenAt (Duplex.poseidonZ Params.v1Modulus) pl T := rfl

/-- In the ideal mode the register binds the paths' shape alone. -/
theorem accPathsBound_ideal {E : Type} (pl : ∀ kind, Fin (Ds kind).queries → Fin ν → Bool)
    (T : (rVariant X h8 G (rConsts X (CompiledStep.accLen Z)) Ms lays words Z S hold).CloseTranscript Ds E) :
    AccPathsBound (mode := .ideal) G Ms lays words Z S hold Ds pl T = PathsShapedAt pl T := rfl

/-- `direct_close_acc_register_binds` in the deployed mode: the paths open on Poseidon2. -/
theorem direct_close_acc_register_binds_deployed {a wVars fbase pbase base index : ℕ}
    (sizes : AccSizes G Ms lays words Z S hold cap pq hT hT2 a wVars fbase pbase base index)
    (hX : X.sponge = Duplex.v1) (hc : TowerCoords Z) (hν : ν ≤ 64)
    (hQ : Z.acc.arity ^ Z.accHeight < Params.v1Modulus) (hleaves : 2 ^ ν ≤ Z.acc.arity ^ Z.accHeight)
    (hS : ∀ kind, S kind = ((rStepIVC X h8 G (rConsts X (CompiledStep.accLen Z)) Ms lays words).cs kind).toSystem) (g : Fq4 Params.v1Modulus r)
    (V : (rVariant X h8 G (rConsts X (CompiledStep.accLen Z)) Ms lays words Z S hold).CompactView Ds (Slots ℕ) (Fq2 Params.v1Modulus r))
    (first : CircuitKind → Option (AccEntry r Z.acc.digest (ℓ₀ + ℓ₁) ν ℓz))
    (accs : ∀ kind, V.accs kind =
      (first kind).map fun f => ⟨f.1.claim.α, f.1.claim.τ, f.1.claim.η⟩)
    (hosted : ∀ kind, (first kind).isSome → kindIndex kind < a)
    (W : ℕ → ZMod Params.v1Modulus)
    (cleared : ∀ j,
      (∀ i < 2 ^ (accBatch G Ms lays words Z S hold cap pq Ds hq hT hT2 a fbase pbase base index
          V).n,
        (accBatch G Ms lays words Z S hold cap pq Ds hq hT hT2 a fbase pbase base index
            V).residual
          ((accBatch G Ms lays words Z S hold cap pq Ds hq hT hT2 a fbase pbase base index
            V).lane j)
          ((accBatch G Ms lays words Z S hold cap pq Ds hq hT hT2 a fbase pbase base index
            V).columns wVars (fun x => algebraMap (ZMod Params.v1Modulus) (Fq2 Params.v1Modulus r) (accTable a fbase first W x))
            (accWeights G Ms lays words Z S hold cap pq Ds hq hT hT2 a fbase pbase base g V))
          i = 0) ∧
      ∀ i < 2 ^ (accBatch G Ms lays words Z S hold cap pq Ds hq hT hT2 a fbase pbase base index
          V).n,
        (accBatch G Ms lays words Z S hold cap pq Ds hq hT hT2 a fbase pbase base index
            V).residual
          ((accBatch G Ms lays words Z S hold cap pq Ds hq hT hT2 a fbase pbase base index
            V).ccs j)
          ((accBatch G Ms lays words Z S hold cap pq Ds hq hT hT2 a fbase pbase base index
            V).columns wVars (fun x => algebraMap (ZMod Params.v1Modulus) (Fq2 Params.v1Modulus r) (accTable a fbase first W x))
            (accWeights G Ms lays words Z S hold cap pq Ds hq hT hT2 a fbase pbase base g V))
          i = 0) :
    LaneChecked (⟨⟨V.steps, V.z0, V.zn, first⟩, V.point,
        accBody G Ms lays words Z S hold cap pq Ds hq base 2 pbase V.shown
          (tableEnv wVars (accTable a fbase first W)) (accTable a fbase first W),
        V.batch⟩ : (rVariant X h8 G (rConsts X (CompiledStep.accLen Z)) Ms lays words Z S hold).CloseTranscript Ds (Fq2 Params.v1Modulus r)) ∧
      PathsOpenAt (Duplex.poseidonZ Params.v1Modulus) V.places (⟨⟨V.steps, V.z0, V.zn, first⟩, V.point,
        accBody G Ms lays words Z S hold cap pq Ds hq base 2 pbase V.shown
          (tableEnv wVars (accTable a fbase first W)) (accTable a fbase first W),
        V.batch⟩ : (rVariant X h8 G (rConsts X (CompiledStep.accLen Z)) Ms lays words Z S hold).CloseTranscript Ds (Fq2 Params.v1Modulus r)) ∧
      JointAcceptedAt g V.places (⟨⟨V.steps, V.z0, V.zn, first⟩, V.point,
        accBody G Ms lays words Z S hold cap pq Ds hq base 2 pbase V.shown
          (tableEnv wVars (accTable a fbase first W)) (accTable a fbase first W),
        V.batch⟩ : (rVariant X h8 G (rConsts X (CompiledStep.accLen Z)) Ms lays words Z S hold).CloseTranscript Ds (Fq2 Params.v1Modulus r)) :=
  direct_close_acc_register_binds G Ms lays words Z S hold sizes hX hc hν hQ hleaves hS g V first accs hosted W cleared

/-- `direct_close_acc_register_clears` in the deployed mode. -/
theorem direct_close_acc_register_clears_deployed {a wVars fbase pbase base index : ℕ}
    (sizes : AccSizes G Ms lays words Z S hold cap pq hT hT2 a wVars fbase pbase base index)
    (hX : X.sponge = Duplex.v1) (hc : TowerCoords Z) (hν : ν ≤ 64)
    (hQ : Z.acc.arity ^ Z.accHeight < Params.v1Modulus) (hleaves : 2 ^ ν ≤ Z.acc.arity ^ Z.accHeight)
    (hS : ∀ kind, S kind = ((rStepIVC X h8 G (rConsts X (CompiledStep.accLen Z)) Ms lays words).cs kind).toSystem)
    (long : ∀ kind, ((rStepIVC X h8 G (rConsts X (CompiledStep.accLen Z)) Ms lays words).cs kind).longest ≤ 7) (g : Fq4 Params.v1Modulus r)
    (evaluates : ∀ kind, EvaluatesOn g ((rVariant X h8 G (rConsts X (CompiledStep.accLen Z)) Ms lays words Z S hold).steps kind).step.code) (two : (2 : (Fq2 Params.v1Modulus r)) ≠ 0)
    (pl : ∀ kind, Fin (Ds kind).queries → Fin ν → Bool)
    (f : (accSetup G Ms lays words Z S hold (Ds := Ds) (hq := hq) sizes hX hc hν hQ hleaves hS
      long g evaluates two).First) (point : Fin ℓz → (Fq2 Params.v1Modulus r)) (depths : Slots ℕ) (batch : (Fq2 Params.v1Modulus r))
    (clear : RegisterClear G Ms lays words Z S hold Ds
      (CompactView.at pl ⟨f.1, f.2.1, f.2.2.1, hostedFirst a f.2.2.2.1⟩ depths point batch))
    (own : (closeInputWidth r κ ℓ₀ ℓ₁ ℓ₂ t Z.acc 4 cap Z.accHeight pq) + closeWidth (cap := cap) (h := Z.accHeight) (stepShape X h8) (rConsts X (CompiledStep.accLen Z)) Z.acc hT hT2 (rVariant X h8 G (rConsts X (CompiledStep.accLen Z)) Ms lays words Z S hold).scheme.key
      (accPublic G Ms lays words Z S hold pq Ds hq
        (CompactView.at pl ⟨f.1, f.2.1, f.2.2.1, hostedFirst a f.2.2.2.1⟩ depths point batch)) ≤ base)
    (ownP : (closeInputWidth r κ ℓ₀ ℓ₁ ℓ₂ t Z.acc 4 cap Z.accHeight pq) + closeWidth (cap := cap) (h := Z.accHeight) (stepShape X h8) (rConsts X (CompiledStep.accLen Z)) Z.acc hT hT2 (rVariant X h8 G (rConsts X (CompiledStep.accLen Z)) Ms lays words Z S hold).scheme.key
      (accPublic G Ms lays words Z S hold pq Ds hq
        (CompactView.at pl ⟨f.1, f.2.1, f.2.2.1, hostedFirst a f.2.2.2.1⟩ depths point batch)) ≤ pbase)
    (ownF : (closeInputWidth r κ ℓ₀ ℓ₁ ℓ₂ t Z.acc 4 cap Z.accHeight pq) + closeWidth (cap := cap) (h := Z.accHeight) (stepShape X h8) (rConsts X (CompiledStep.accLen Z)) Z.acc hT hT2 (rVariant X h8 G (rConsts X (CompiledStep.accLen Z)) Ms lays words Z S hold).scheme.key
      (accPublic G Ms lays words Z S hold pq Ds hq
        (CompactView.at pl ⟨f.1, f.2.1, f.2.2.1, hostedFirst a f.2.2.2.1⟩ depths point batch)) ≤ fbase)
    (terms : ∀ kind, ∀ T ∈ ((rStepIVC X h8 G (rConsts X (CompiledStep.accLen Z)) Ms lays words).cs kind).terms, T.2 ≠ []) (W : ℕ → ZMod Params.v1Modulus)
    (opens : CloseCellsOpen G Ms lays words Z S hold cap pq
      (accPublic G Ms lays words Z S hold pq Ds hq
        (CompactView.at pl ⟨f.1, f.2.1, f.2.2.1, hostedFirst a f.2.2.2.1⟩ depths point batch))
      (tableEnv wVars (accTable a fbase (hostedFirst a f.2.2.2.1) W)))
    (added : RowsHold (tableEnv wVars (accTable a fbase (hostedFirst a f.2.2.2.1) W))
      (accRows G Ms lays words Z S hold cap pq Ds hq a fbase pbase
        (CompactView.at pl ⟨f.1, f.2.1, f.2.2.1, hostedFirst a f.2.2.2.1⟩ depths point batch)))
    (steps : ∀ kind, ∀ s < cap + 1,
      ((stepGate X h8 Z cap pq kind s).elim 1 (accTable a fbase (hostedFirst a f.2.2.2.1) W) = 1 ∧
        ((rStepIVC X h8 G (rConsts X (CompiledStep.accLen Z)) Ms lays words).cs kind).toSystem.Sat
          (fun c => (accTable a fbase (hostedFirst a f.2.2.2.1) W) (stepCell X h8 Z cap pq kind s c))
          (slotWit (accTable a fbase (hostedFirst a f.2.2.2.1) W) (stepRead X h8 Z cap pq base 2 kind) s)) ∨
      ∀ c, slotVal (accTable a fbase (hostedFirst a f.2.2.2.1) W) (stepRead X h8 Z cap pq base 2 kind) s c = 0)
    (joint : ∀ kind entry, hostedFirst a f.2.2.2.1 kind = some entry →
      JointClaim g ((rVariant X h8 G (rConsts X (CompiledStep.accLen Z)) Ms lays words Z S hold).steps kind).step.code entry.2.1 entry.2.2 entry.1.claim.α
        entry.1.claim.μ (pl kind)
        fun j => accSymbol X h8 Z cap pq (tableEnv wVars (accTable a fbase (hostedFirst a f.2.2.2.1) W)) kind (Fin.cast (hq kind) j)) :
    ∃ W' : ℕ → ZMod Params.v1Modulus,
      (∀ x, x < (closeInputWidth r κ ℓ₀ ℓ₁ ℓ₂ t Z.acc 4 cap Z.accHeight pq) ∨ (closeInputWidth r κ ℓ₀ ℓ₁ ℓ₂ t Z.acc 4 cap Z.accHeight pq) + closeWidth (cap := cap) (h := Z.accHeight) (stepShape X h8) (rConsts X (CompiledStep.accLen Z)) Z.acc hT hT2 (rVariant X h8 G (rConsts X (CompiledStep.accLen Z)) Ms lays words Z S hold).scheme.key
      (accPublic G Ms lays words Z S hold pq Ds hq
        (CompactView.at pl ⟨f.1, f.2.1, f.2.2.1, hostedFirst a f.2.2.2.1⟩ depths point batch)) ≤ x → W' x = (accTable a fbase (hostedFirst a f.2.2.2.1) W) x) ∧
      ∀ batch', (accSetup G Ms lays words Z S hold (Ds := Ds) (hq := hq) sizes hX hc hν hQ
        hleaves hS long g evaluates two).Clears pl f point (depths, W') batch' :=
  direct_close_acc_register_clears G Ms lays words Z S hold sizes hX hc hν hQ hleaves hS long g evaluates two pl f
    point depths batch clear own ownP ownF terms W opens added steps joint

/-- `direct_close_acc_setup_lossless` in the deployed mode. -/
theorem direct_close_acc_setup_lossless_deployed {a wVars fbase pbase base index : ℕ}
    (sizes : AccSizes G Ms lays words Z S hold cap pq hT hT2 a wVars fbase pbase base index)
    (hX : X.sponge = Duplex.v1) (hc : TowerCoords Z) (hν : ν ≤ 64)
    (hQ : Z.acc.arity ^ Z.accHeight < Params.v1Modulus) (hleaves : 2 ^ ν ≤ Z.acc.arity ^ Z.accHeight)
    (hS : ∀ kind, S kind = ((rStepIVC X h8 G (rConsts X (CompiledStep.accLen Z)) Ms lays words).cs kind).toSystem)
    (long : ∀ kind, ((rStepIVC X h8 G (rConsts X (CompiledStep.accLen Z)) Ms lays words).cs kind).longest ≤ 7) (g : Fq4 Params.v1Modulus r)
    (evaluates : ∀ kind, EvaluatesOn g ((rVariant X h8 G (rConsts X (CompiledStep.accLen Z)) Ms lays words Z S hold).steps kind).step.code) (two : (2 : (Fq2 Params.v1Modulus r)) ≠ 0) :
    (accSetup G Ms lays words Z S hold (Ds := Ds) (hq := hq) sizes hX hc hν hQ hleaves hS long g
      evaluates two).Lossless :=
  direct_close_acc_setup_lossless G Ms lays words Z S hold sizes hX hc hν hQ hleaves hS long g evaluates two

/-- `direct_close_acc_honest_clears` in the deployed mode. -/
theorem direct_close_acc_honest_clears_deployed {a wVars fbase pbase base index : ℕ}
    (sizes : AccSizes G Ms lays words Z S hold cap pq hT hT2 a wVars fbase pbase base index)
    (hX : X.sponge = Duplex.v1) (hc : TowerCoords Z) (hν : ν ≤ 64)
    (hQ : Z.acc.arity ^ Z.accHeight < Params.v1Modulus) (hleaves : 2 ^ ν ≤ Z.acc.arity ^ Z.accHeight)
    (hS : ∀ kind, S kind = ((rStepIVC X h8 G (rConsts X (CompiledStep.accLen Z)) Ms lays words).cs kind).toSystem)
    (long : ∀ kind, ((rStepIVC X h8 G (rConsts X (CompiledStep.accLen Z)) Ms lays words).cs kind).longest ≤ 7) (g : Fq4 Params.v1Modulus r)
    (evaluates : ∀ kind, EvaluatesOn g ((rVariant X h8 G (rConsts X (CompiledStep.accLen Z)) Ms lays words Z S hold).steps kind).step.code) (two : (2 : (Fq2 Params.v1Modulus r)) ≠ 0)
    (nodes : Function.Injective fun j : Fin (2 ^ ℓz) => g ^ j.val)
    (own : ∀ P : ClosePublic (Fq4 Params.v1Modulus r) (stepShape X h8).zw (ℓ₀ + ℓ₁) ν pq,
      closeInputWidth r κ ℓ₀ ℓ₁ ℓ₂ t Z.acc 4 cap Z.accHeight pq +
        closeWidth (cap := cap) (h := Z.accHeight) (stepShape X h8)
          (rConsts X (CompiledStep.accLen Z)) Z.acc hT hT2 (rVariant X h8 G (rConsts X (CompiledStep.accLen Z)) Ms lays words Z S hold).scheme.key P ≤ pbase)
    (queries : pbase + 2 * pq ≤ base) (blocks : base + 2 * (cap + 1) * 2 ^ ℓz ≤ fbase)
    (terms : ∀ kind, ∀ T ∈ ((rStepIVC X h8 G (rConsts X (CompiledStep.accLen Z)) Ms lays words).cs kind).terms, T.2 ≠ [])
    (claim : (rVariant X h8 G (rConsts X (CompiledStep.accLen Z)) Ms lays words Z S hold).DirectCloseClaim Ds) {p : DirectCloseProof (rVariant X h8 G (rConsts X (CompiledStep.accLen Z)) Ms lays words Z S hold).types (rVariant X h8 G (rConsts X (CompiledStep.accLen Z)) Ms lays words Z S hold).shape
      (SpotOpenings (rVariant X h8 G (rConsts X (CompiledStep.accLen Z)) Ms lays words Z S hold).steps Ds)} (proof : claim.proof = some p)
    (accepts : (rVariant X h8 G (rConsts X (CompiledStep.accLen Z)) Ms lays words Z S hold).DirectCloseAccepts Ds (Duplex.poseidonZ Params.v1Modulus) claim)
    (fits : AccClaimFits G Ms lays words Z S hold cap a claim) :
    ∀ (x : SpotCoins Ds) (point : Fin ℓz → (Fq2 Params.v1Modulus r)), ∃ m, ∀ batch,
      (accSetup G Ms lays words Z S hold (Ds := Ds) (hq := hq) sizes hX hc hν hQ hleaves hS
      long g evaluates two).Clears ((rVariant X h8 G (rConsts X (CompiledStep.accLen Z)) Ms lays words Z S hold).placesAt Ds x.lists) (claim.steps, claim.z0, claim.zn,
          accEntries G Ms lays words Z S hold g p.close,
          accWords G Ms lays words Z S hold p.close) point m batch ∧
        Bundled ((accSetup G Ms lays words Z S hold (Ds := Ds) (hq := hq) sizes hX hc hν hQ hleaves hS
      long g evaluates two).transcript (claim.steps, claim.z0, claim.zn,
          accEntries G Ms lays words Z S hold g p.close,
          accWords G Ms lays words Z S hold p.close) point m batch) ∧
        ((accSetup G Ms lays words Z S hold (Ds := Ds) (hq := hq) sizes hX hc hν hQ hleaves hS
      long g evaluates two).transcript (claim.steps, claim.z0, claim.zn,
          accEntries G Ms lays words Z S hold g p.close,
          accWords G Ms lays words Z S hold p.close) point m batch).claim =
          routedClaim G Ms lays words Z S hold
            (coinClaim G Ms lays words Z S hold (Duplex.poseidonZ Params.v1Modulus) x.lists claim) :=
  direct_close_acc_honest_clears G Ms lays words Z S hold sizes hX hc hν hQ hleaves hS long g evaluates
    two nodes own queries blocks terms claim proof accepts fits

/-- `direct_close_acc_setup_complete` in the deployed mode. -/
theorem direct_close_acc_setup_complete_deployed [DecidableEq (Fq4 Params.v1Modulus r)] {a wVars fbase pbase base index : ℕ}
    (sizes : AccSizes G Ms lays words Z S hold cap pq hT hT2 a wVars fbase pbase base index)
    (hX : X.sponge = Duplex.v1) (hc : TowerCoords Z) (hν : ν ≤ 64)
    (hQ : Z.acc.arity ^ Z.accHeight < Params.v1Modulus) (hleaves : 2 ^ ν ≤ Z.acc.arity ^ Z.accHeight)
    (hS : ∀ kind, S kind = ((rStepIVC X h8 G (rConsts X (CompiledStep.accLen Z)) Ms lays words).cs kind).toSystem)
    (long : ∀ kind, ((rStepIVC X h8 G (rConsts X (CompiledStep.accLen Z)) Ms lays words).cs kind).longest ≤ 7) (g : Fq4 Params.v1Modulus r)
    (evaluates : ∀ kind, EvaluatesOn g ((rVariant X h8 G (rConsts X (CompiledStep.accLen Z)) Ms lays words Z S hold).steps kind).step.code) (two : (2 : (Fq2 Params.v1Modulus r)) ≠ 0)
    (nodes : Function.Injective fun j : Fin (2 ^ ℓz) => g ^ j.val)
    (own : ∀ P : ClosePublic (Fq4 Params.v1Modulus r) (stepShape X h8).zw (ℓ₀ + ℓ₁) ν pq,
      closeInputWidth r κ ℓ₀ ℓ₁ ℓ₂ t Z.acc 4 cap Z.accHeight pq +
        closeWidth (cap := cap) (h := Z.accHeight) (stepShape X h8)
          (rConsts X (CompiledStep.accLen Z)) Z.acc hT hT2 (rVariant X h8 G (rConsts X (CompiledStep.accLen Z)) Ms lays words Z S hold).scheme.key P ≤ pbase)
    (queries : pbase + 2 * pq ≤ base) (blocks : base + 2 * (cap + 1) * 2 ^ ℓz ≤ fbase)
    (terms : ∀ kind, ∀ T ∈ ((rStepIVC X h8 G (rConsts X (CompiledStep.accLen Z)) Ms lays words).cs kind).terms, T.2 ≠ [])
    (claim : (rVariant X h8 G (rConsts X (CompiledStep.accLen Z)) Ms lays words Z S hold).DirectCloseClaim Ds) {p : DirectCloseProof (rVariant X h8 G (rConsts X (CompiledStep.accLen Z)) Ms lays words Z S hold).types (rVariant X h8 G (rConsts X (CompiledStep.accLen Z)) Ms lays words Z S hold).shape
      (SpotOpenings (rVariant X h8 G (rConsts X (CompiledStep.accLen Z)) Ms lays words Z S hold).steps Ds)} (proof : claim.proof = some p)
    (accepts : (rVariant X h8 G (rConsts X (CompiledStep.accLen Z)) Ms lays words Z S hold).DirectCloseAccepts Ds (Duplex.poseidonZ Params.v1Modulus) claim)
    (fits : AccClaimFits G Ms lays words Z S hold cap a claim) :
    prob (ensuring (fun res => ∃ T, res = some T ∧
          T.close.claim = routedClaim G Ms lays words Z S hold
            (coinClaim G Ms lays words Z S hold (Duplex.poseidonZ Params.v1Modulus) T.coins.lists claim) ∧
          T.word = accWords G Ms lays words Z S hold p.close ∧
          (rVariant X h8 G (rConsts X (CompiledStep.accLen Z)) Ms lays words Z S hold).DirectCloseRelaxed Ds (Duplex.poseidonZ Params.v1Modulus) T.coins.lists T.close.claim ∧
          SpotChecked T))
        (accSetup G Ms lays words Z S hold (Ds := Ds) (hq := hq) sizes hX hc hν hQ hleaves hS
      long g evaluates two).game
        (fun res => ∃ T, res = some T ∧
          T.close.claim = routedClaim G Ms lays words Z S hold
            (coinClaim G Ms lays words Z S hold (Duplex.poseidonZ Params.v1Modulus) T.coins.lists claim) ∧
          T.word = accWords G Ms lays words Z S hold p.close ∧
          (rVariant X h8 G (rConsts X (CompiledStep.accLen Z)) Ms lays words Z S hold).DirectCloseRelaxed Ds (Duplex.poseidonZ Params.v1Modulus) T.coins.lists T.close.claim ∧
          SpotChecked T) = 1 :=
  direct_close_acc_setup_complete G Ms lays words Z S hold sizes hX hc hν hQ hleaves hS long g evaluates two
    nodes own queries blocks terms claim proof accepts fits

end ProtogaLattice.Tests.DirectCloseModePin

#audit_axioms ProtogaLattice.Tests.DirectCloseModePin.closeMode_default
#audit_axioms ProtogaLattice.Tests.DirectCloseModePin.accPathsBound_default
#audit_axioms ProtogaLattice.Tests.DirectCloseModePin.accPathsBound_ideal
#audit_axioms ProtogaLattice.Tests.DirectCloseModePin.direct_close_acc_register_binds_deployed
#audit_axioms ProtogaLattice.Tests.DirectCloseModePin.direct_close_acc_register_clears_deployed
#audit_axioms ProtogaLattice.Tests.DirectCloseModePin.direct_close_acc_setup_lossless_deployed
#audit_axioms ProtogaLattice.Tests.DirectCloseModePin.direct_close_acc_honest_clears_deployed
#audit_axioms ProtogaLattice.Tests.DirectCloseModePin.direct_close_acc_setup_complete_deployed
