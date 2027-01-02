import ProtogaLattice.Proofs.IVC.Scheme.DirectCloseRegister.AccSetupClears

/-! # Two-slot IVC, variant R: the constructed setup of the direct close past the first refresh -/

namespace ProtogaLattice.Claims.TwoAccumulator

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

/-- DR-045, section 12: binding of the constructed register for a run past its first refresh. A
table of cells of `ℤ_q`, the first table's cells from `fbase` and the main message's elsewhere,
clears the batch of a view whose accumulators are those of the first table, each of a hosted
kind. Then the two tables that the cells decode to have `LaneChecked`, each accumulator's paths
open its root on Poseidon2 at the view's positions (`PathsOpenAt`; in the ideal mode of the
lane their shape alone, `AccPathsBound`), and the check on each
accumulator's two tables holds (`JointAcceptedAt`). The batch is the kinds' shared step lanes,
the closing lane with its openings and the rows that tie it to the first table and to the
drawn positions, the clear check, and the linear claims of the check on the two tables. It is
the field `binds` of the setup `accSetup`. -/
theorem direct_close_acc_register_binds [CloseMode Z.acc] {a wVars fbase pbase base index : ℕ}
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
      AccPathsBound G Ms lays words Z S hold Ds V.places (⟨⟨V.steps, V.z0, V.zn, first⟩, V.point,
        accBody G Ms lays words Z S hold cap pq Ds hq base 2 pbase V.shown
          (tableEnv wVars (accTable a fbase first W)) (accTable a fbase first W),
        V.batch⟩ : (rVariant X h8 G (rConsts X (CompiledStep.accLen Z)) Ms lays words Z S hold).CloseTranscript Ds (Fq2 Params.v1Modulus r)) ∧
      JointAcceptedAt g V.places (⟨⟨V.steps, V.z0, V.zn, first⟩, V.point,
        accBody G Ms lays words Z S hold cap pq Ds hq base 2 pbase V.shown
          (tableEnv wVars (accTable a fbase first W)) (accTable a fbase first W),
        V.batch⟩ : (rVariant X h8 G (rConsts X (CompiledStep.accLen Z)) Ms lays words Z S hold).CloseTranscript Ds (Fq2 Params.v1Modulus r)) :=
  acc_binds G Ms lays words Z S hold sizes hX hc hν hQ hleaves hS g V first accs hosted W cleared

/-- DR-045, section 12: completeness of that register at the level of the cells. A table whose
closing-lane input cells open, whose position rows and tie rows hold, whose step slots hold
satisfied steps or zeros, and whose hosted accumulators have `JointClaim` at the drawn
positions with the symbols in the lane's leaf cells, at a first message with the clear check,
is completed on the closing lane's own columns alone to a main message that clears the batch
of the setup at every batching challenge. That a run of variant R gives such a table is not
proved. -/
theorem direct_close_acc_register_clears [CloseMode Z.acc] {a wVars fbase pbase base index : ℕ}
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
  accSetup_clears G Ms lays words Z S hold sizes hX hc hν hQ hleaves hS long g evaluates two pl f
    point depths batch clear own ownP ownF terms W opens added steps joint

/-- DR-045, section 12: the setup's encodings lose nothing. A round of the one sum-check has a
message of 8 elements for each true round polynomial, every coefficient but the linear one,
which the verifier derives from the running claim, and the named message holds the true named
values. -/
theorem direct_close_acc_setup_lossless [CloseMode Z.acc] {a wVars fbase pbase base index : ℕ}
    (sizes : AccSizes G Ms lays words Z S hold cap pq hT hT2 a wVars fbase pbase base index)
    (hX : X.sponge = Duplex.v1) (hc : TowerCoords Z) (hν : ν ≤ 64)
    (hQ : Z.acc.arity ^ Z.accHeight < Params.v1Modulus) (hleaves : 2 ^ ν ≤ Z.acc.arity ^ Z.accHeight)
    (hS : ∀ kind, S kind = ((rStepIVC X h8 G (rConsts X (CompiledStep.accLen Z)) Ms lays words).cs kind).toSystem)
    (long : ∀ kind, ((rStepIVC X h8 G (rConsts X (CompiledStep.accLen Z)) Ms lays words).cs kind).longest ≤ 7) (g : Fq4 Params.v1Modulus r)
    (evaluates : ∀ kind, EvaluatesOn g ((rVariant X h8 G (rConsts X (CompiledStep.accLen Z)) Ms lays words Z S hold).steps kind).step.code) (two : (2 : (Fq2 Params.v1Modulus r)) ≠ 0) :
    (accSetup G Ms lays words Z S hold (Ds := Ds) (hq := hq) sizes hX hc hν hQ hleaves hS long g
      evaluates two).Lossless :=
  accSetup_lossless G Ms lays words Z S hold sizes hX hc hν hQ hleaves hS long g evaluates two

end ProtogaLattice.Claims.TwoAccumulator
