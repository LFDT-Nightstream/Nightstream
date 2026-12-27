import ProtogaLattice.Proofs.IVC.Scheme.DirectCloseRegister.SetupClears

/-! # Two-slot IVC, variant R: the constructed setup of the direct close with drawn positions -/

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
  {cap : ℕ} {Ds : CircuitKind → SpotDecider (ZMod Params.v1Modulus) 4}


variable {hT : 0 < Z.acc.arity} {hT2 : 2 * Z.acc.arity ≤ Params.v1Modulus} {both : Bool}

variable {hT : 0 < Z.acc.arity} {hT2 : 2 * Z.acc.arity ≤ Params.v1Modulus} {both : Bool}

/-- DR-045, section 11: binding of the constructed register. A table of cells of `ℤ_q` that
clears the batch of a view with no accumulator decodes to a main table with `LaneChecked` at
the view's statement. The batch is the kinds' shared step lanes, the closing lane with no
opening, and the clear check of the step count and the depths. It is the field `binds` of the
setup `registerSetup` of the game with drawn positions, whose other conclusions have nothing to
say with no accumulator. -/
theorem direct_close_register_binds {wVars base index : ℕ}
    (sizes : RegisterSizes G Ms lays words Z S hold cap hT hT2 both wVars base index)
    (hX : X.sponge = Duplex.v1) (hc : TowerCoords Z) (hν : ν ≤ 64)
    (hQ : Z.acc.arity ^ Z.accHeight < Params.v1Modulus) (hleaves : 2 ^ ν ≤ Z.acc.arity ^ Z.accHeight)
    (hS : ∀ kind, S kind = ((rStepIVC X h8 G (rConsts X (CompiledStep.accLen Z)) Ms lays words).cs kind).toSystem)
    (V : (rVariant X h8 G (rConsts X (CompiledStep.accLen Z)) Ms lays words Z S hold).CompactView Ds (Slots ℕ) (Fq2 Params.v1Modulus r)) (absent : ∀ kind, V.accs kind = none)
    (W : ℕ → ZMod Params.v1Modulus)
    (cleared : ∀ j,
      (∀ i < 2 ^ (registerBatch G Ms lays words Z S hold cap Ds hT hT2 both base index V).n,
        (registerBatch G Ms lays words Z S hold cap Ds hT hT2 both base index V).residual
          ((registerBatch G Ms lays words Z S hold cap Ds hT hT2 both base index V).lane j)
          ((registerBatch G Ms lays words Z S hold cap Ds hT hT2 both base index V).columns wVars
            (fun x => algebraMap (ZMod Params.v1Modulus) (Fq2 Params.v1Modulus r) (W x))
            (registerWeights G Ms lays words Z S hold cap Ds hT hT2 both base V)) i = 0) ∧
      ∀ i < 2 ^ (registerBatch G Ms lays words Z S hold cap Ds hT hT2 both base index V).n,
        (registerBatch G Ms lays words Z S hold cap Ds hT hT2 both base index V).residual
          ((registerBatch G Ms lays words Z S hold cap Ds hT hT2 both base index V).ccs j)
          ((registerBatch G Ms lays words Z S hold cap Ds hT hT2 both base index V).columns wVars
            (fun x => algebraMap (ZMod Params.v1Modulus) (Fq2 Params.v1Modulus r) (W x))
            (registerWeights G Ms lays words Z S hold cap Ds hT hT2 both base V)) i = 0)
    (paths : ∀ kind, Fin (Ds kind).queries →
      List (Step ((rVariant X h8 G (rConsts X (CompiledStep.accLen Z)) Ms lays words Z S hold).steps kind).acc.Digest ((rVariant X h8 G (rConsts X (CompiledStep.accLen Z)) Ms lays words Z S hold).steps kind).acc.arity))
    (symbols : ∀ kind, Fin (Ds kind).queries → Fq4 Params.v1Modulus r) (batch : (Fq2 Params.v1Modulus r)) :
    LaneChecked (⟨⟨V.steps, V.z0, V.zn, fun _ => none⟩, V.point,
      registerBody G Ms lays words Z S hold cap 0 Ds base (registerStride both) V.shown
        ((registerLane G Ms lays words Z S hold cap Ds hT hT2 both V).env wVars W) W paths
        symbols,
      batch⟩ : (rVariant X h8 G (rConsts X (CompiledStep.accLen Z)) Ms lays words Z S hold).CloseTranscript Ds (Fq2 Params.v1Modulus r)) :=
  register_binds G Ms lays words Z S hold sizes hX hc hν hQ hleaves hS V absent W cleared paths
    symbols batch

/-- DR-045, section 11: completeness of the constructed register at the level of the cells. A
table whose closing-lane input cells open and whose step slots hold satisfied steps or zeros,
at a view with the clear check, is completed on the closing lane's own columns alone to a table
that clears the batch. That a run of variant R gives such a table is not proved. -/
theorem direct_close_register_clears {wVars base index : ℕ}
    (sizes : RegisterSizes G Ms lays words Z S hold cap hT hT2 both wVars base index)
    (hX : X.sponge = Duplex.v1) (hc : TowerCoords Z) (hν : ν ≤ 64)
    (hQ : Z.acc.arity ^ Z.accHeight < Params.v1Modulus) (hleaves : 2 ^ ν ≤ Z.acc.arity ^ Z.accHeight)
    (V : (rVariant X h8 G (rConsts X (CompiledStep.accLen Z)) Ms lays words Z S hold).CompactView Ds (Slots ℕ) (Fq2 Params.v1Modulus r))
    (clear : RegisterClear G Ms lays words Z S hold Ds V)
    (own : (closeInputWidth r κ ℓ₀ ℓ₁ ℓ₂ t Z.acc 4 cap Z.accHeight 0) + closeWidth (cap := cap) (h := Z.accHeight) ((stepShape X h8)) ((rConsts X (CompiledStep.accLen Z))) Z.acc hT hT2 (rVariant X h8 G (rConsts X (CompiledStep.accLen Z)) Ms lays words Z S hold).scheme.key
      (registerPublic G Ms lays words Z S hold Ds V) ≤ base)
    (terms : ∀ kind, ∀ T ∈ ((rStepIVC X h8 G (rConsts X (CompiledStep.accLen Z)) Ms lays words).cs kind).terms, T.2 ≠ []) (W : ℕ → ZMod Params.v1Modulus)
    (opens : CloseCellsOpen G Ms lays words Z S hold cap 0
      (registerPublic G Ms lays words Z S hold Ds V) (tableEnv wVars W))
    (single : both = false → RowsHold (tableEnv wVars W) (lightOnlyRows X h8 Z cap))
    (steps : ∀ kind, ∀ s < registerCount cap both kind,
      ((stepGate X h8 Z cap 0 kind s).elim 1 W = 1 ∧
        ((rStepIVC X h8 G (rConsts X (CompiledStep.accLen Z)) Ms lays words).cs kind).toSystem.Sat (fun a => W (stepCell X h8 Z cap 0 kind s a))
          (slotWit W (stepRead X h8 Z cap 0 base (registerStride both) kind) s)) ∨
      ∀ c, slotVal W (stepRead X h8 Z cap 0 base (registerStride both) kind) s c = 0) :
    ∃ W' : ℕ → ZMod Params.v1Modulus, (∀ x, x < (closeInputWidth r κ ℓ₀ ℓ₁ ℓ₂ t Z.acc 4 cap Z.accHeight 0) ∨ base ≤ x → W' x = W x) ∧ ∀ j,
      (∀ i < 2 ^ (registerBatch G Ms lays words Z S hold cap Ds hT hT2 both base index V).n,
        (registerBatch G Ms lays words Z S hold cap Ds hT hT2 both base index V).residual
          ((registerBatch G Ms lays words Z S hold cap Ds hT hT2 both base index V).lane j)
          ((registerBatch G Ms lays words Z S hold cap Ds hT hT2 both base index V).columns wVars
            (fun x => algebraMap (ZMod Params.v1Modulus) (Fq2 Params.v1Modulus r) (W' x))
            (registerWeights G Ms lays words Z S hold cap Ds hT hT2 both base V)) i = 0) ∧
      ∀ i < 2 ^ (registerBatch G Ms lays words Z S hold cap Ds hT hT2 both base index V).n,
        (registerBatch G Ms lays words Z S hold cap Ds hT hT2 both base index V).residual
          ((registerBatch G Ms lays words Z S hold cap Ds hT hT2 both base index V).ccs j)
          ((registerBatch G Ms lays words Z S hold cap Ds hT hT2 both base index V).columns wVars
            (fun x => algebraMap (ZMod Params.v1Modulus) (Fq2 Params.v1Modulus r) (W' x))
            (registerWeights G Ms lays words Z S hold cap Ds hT hT2 both base V)) i = 0 :=
  register_clears G Ms lays words Z S hold sizes hX hc hν hQ hleaves V clear own terms W opens
    single steps

/-- DR-045, section 11: the constructed setup's encodings lose nothing. A round of the one
sum-check has a message of 7 elements for each true round polynomial, the quotient by the
round's equality factor, and the named message holds the true named values. -/
theorem direct_close_setup_lossless
    {rt wVars base index : ℕ}
    (sizes : RegisterSizes G Ms lays words Z S hold cap hT hT2 both wVars base index)
    (hX : X.sponge = Duplex.v1) (hc : TowerCoords Z) (hν : ν ≤ 64)
    (hQ : Z.acc.arity ^ Z.accHeight < Params.v1Modulus) (hleaves : 2 ^ ν ≤ Z.acc.arity ^ Z.accHeight)
    (hS : ∀ kind, S kind = ((rStepIVC X h8 G (rConsts X (CompiledStep.accLen Z)) Ms lays words).cs kind).toSystem)
    (long : ∀ kind, ((rStepIVC X h8 G (rConsts X (CompiledStep.accLen Z)) Ms lays words).cs kind).longest ≤ 7) (g : Fq4 Params.v1Modulus r)
    (evaluates : ∀ kind, EvaluatesOn g ((rVariant X h8 G (rConsts X (CompiledStep.accLen Z)) Ms lays words Z S hold).steps kind).step.code) (coords : ℕ)
    (coord : Fin coords → Fq4 Params.v1Modulus r →ₗ[(Fq2 Params.v1Modulus r)] (Fq2 Params.v1Modulus r))
    (faithful : ∀ x : Fq4 Params.v1Modulus r, (∀ i, coord i x = 0) → x = 0) (two : (2 : (Fq2 Params.v1Modulus r)) ≠ 0)
    (O : RoK.Block (ZMod Params.v1Modulus) rt 4 → RoK.Block (ZMod Params.v1Modulus) rt 4) :
    (registerSetup G Ms lays words Z S hold (Ds := Ds) sizes hX hc hν hQ hleaves hS long g
      evaluates coords coord faithful two O).Lossless :=
  registerSetup_lossless G Ms lays words Z S hold sizes hX hc hν hQ hleaves hS long g evaluates
    coords coord faithful two O

end ProtogaLattice.Claims.TwoAccumulator

namespace ProtogaLattice.Claims.TwoAccumulator

open Finset ProtogaLattice.Math ProtogaLattice.Protocols ProtogaLattice.Protocols.IVC
  ProtogaLattice.Protocols.TwoSlot ProtogaLattice.Protocols.HashAccumulation
  ProtogaLattice.RoK ProtogaLattice.RoK.Code ProtogaLattice.RoK.HashTree
  ProtogaLattice.Compression ProtogaLattice.Compression.Game
  ProtogaLattice.Exec ProtogaLattice.Exec.IVC ProtogaLattice.Exec.IVC.LaneTwoSlotIVC
  ProtogaLattice.Exec.IVC.LaneTwoSlotIVC.VariantR ProtogaLattice.Exec.IVC.DirectFresh

variable {q r N M κ ℓ₀ ℓ₁ ℓz s ℓ₂ t : ℕ} [NeZero q] [Fact q.Prime]
  {X : LaneTwoSlotIVC q r N M κ ℓ₀ ℓ₁ ℓz s ℓ₂ t} {K : Type} [Field K] [Algebra (ZMod q) K]
  {rt cp ν lam l₂ sp tq ρ : ℕ} {R : X.VariantR K cp ν lam l₂ sp tq ρ}
  {Ds : CircuitKind → SpotDecider (ZMod q) cp} {E : Type}
  [Fact (NonSquare q r)] [NeZero N] [Field E] [Algebra E K] [Fintype E] [DecidableEq E]
  [DecidableEq K] {O : Block (ZMod q) rt cp → Block (ZMod q) rt cp} {Shown : Type}

/-- DR-045, section 11: knowledge of the game with drawn positions for the clear final verifier,
on a setup with no hash accumulator. With ideal openings, a prover with `Q` queries in the
state-restoration experiment makes the verifier accept two tables whose clear claim the clear
final verifier `DirectCloseAccepts` rejects on `O` with probability at most `Q · ε`. With no
accumulator the relaxed predicate is the clear verifier's, and no declared word is in the
statement. -/
theorem direct_close_coin_knowledge_clear (S : R.DirectCloseCoin Ds Shown O E)
    (absent : ∀ f kind, (S.opening f).first kind = none) {ε : ℝ} (fits : S.Fits ε)
    (hval : ∀ kind, Function.Injective (R.steps kind).val)
    (hlt : ∀ kind x, (R.steps kind).val x < Fintype.card (ZMod q))
    (st : Strategy (Option (Option (R.CoinTranscript Ds E)))) (Q : ℕ) :
    prob st (restore S.game Q [])
        (fun res => ¬ ∀ a, res = some a → ∀ T, a = some T →
          R.DirectCloseAccepts Ds O T.close.claim) ≤ Q * ε :=
  S.sound_clear absent fits hval hlt st Q

/-- DR-045, section 11: the same with Akita's openings. Under DR-028's opening knowledge for the
game and the event that the clear final verifier rejects an accepted transcript's clear claim,
with the error `εAkita`, each prover has that event with probability at most `Q · ε + εAkita`.
`εAkita` has no number in Lean. -/
theorem direct_close_coin_knowledge_clear_real (S : R.DirectCloseCoin Ds Shown O E)
    (absent : ∀ f kind, (S.opening f).first kind = none) {ε : ℝ} (fits : S.Fits ε)
    (hval : ∀ kind, Function.Injective (R.steps kind).val)
    (hlt : ∀ kind x, (R.steps kind).val x < Fintype.card (ZMod q)) {Real : Type}
    (winsOf : Real → ℝ) (Q : ℕ) (εAkita : ℝ)
    (akita : OpeningKnowledge S.game winsOf
      (fun res => ¬ ∀ a, res = some a → ∀ T, a = some T →
        R.DirectCloseAccepts Ds O T.close.claim) Q εAkita)
    (real : Real) : winsOf real ≤ Q * ε + εAkita :=
  S.real_sound_clear absent fits hval hlt winsOf Q εAkita akita real

/-- DR-045, section 11: the game with drawn positions accepts a prover whose table clears the
register, with probability 1 under the strategy `ensuring`. The prover names a first message,
and at each draw of the positions and each consistency point it has a main message whose table
clears the batch at every batching challenge, with true bundled claims and a property `Good` of
the two tables. The setup's encodings lose nothing (`Lossless`). The hypothesis is on the
prover's table, not on every table that decodes to the same claim. -/
theorem direct_close_coin_game_complete (S : R.DirectCloseCoin Ds Shown O E)
    (lossless : S.Lossless) (f : S.First) (Good : R.CloseTranscript Ds E → Prop)
    (honest : ∀ (x : SpotCoins Ds) (point : Fin ℓz → E), ∃ m, ∀ batch,
      S.Clears (R.placesAt Ds x.lists) f point m batch ∧
        Bundled (S.transcript f point m batch) ∧ Good (S.transcript f point m batch)) :
    prob (ensuring fun res => ∃ T, res = some T ∧ Good T.close) S.game
      (fun res => ∃ T, res = some T ∧ Good T.close) = 1 :=
  S.game_complete_prob lossless f Good honest

end ProtogaLattice.Claims.TwoAccumulator
