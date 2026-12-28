import tests.Whiteout.RefBinary
import tests.Whiteout.RefFinish

/-! # Prover commitment evaluations and the independently replayed stage weights -/

namespace Whiteout.RefPhysical
open ProtogaLattice.Exec ProtogaLattice.Exec.IVC.Lane CompressedArgument
open ProtogaLattice.Compression.Lib ProtogaLattice.Math Whiteout.Native
attribute [local instance] Circuit.fact_nonSquare_v1 baseModule
local notation "Q" => ProtogaLattice.Params.v1Modulus
noncomputable section

run_cmd do
  for m in [`RefMessages,`RefBinary,`RefLevel,`RefLayer,`BindingMasked,`SetupLayout,`SetupWeights,
      `SaltDigits,`RefTape] do
    let ns := Lean.mkPrivateNameCore (`tests.Whiteout ++ m) (`Whiteout ++ m)
    Lean.Elab.Command.modifyScope fun s => { s with openDecls := .simple ns [] :: s.openDecls }

run_cmd do
  let ns := Lean.mkPrivateNameCore `tests.Whiteout.BindingMasked `Whiteout.BindingMasked
  Lean.Elab.Command.modifyScope fun s =>
    { s with openDecls := .explicit `WeightsAt (ns ++ `Weights) ::
      .explicit `lower (ns ++ `stage) :: .explicit `batchWt (ns ++ `Weights.packed) ::
      .explicit `parentWt (ns ++ `Weights.parent) :: .explicit `binWt (ns ++ `Weights.binary) ::
      .explicit `linWt (ns ++ `Weights.linear) :: s.openDecls }

run_cmd do
  let ns := Lean.mkPrivateNameCore `tests.Whiteout.RefPad `Whiteout.RefPad
  Lean.Elab.Command.modifyScope fun s =>
    { s with openDecls := .explicit `padAt (ns ++ `slots) :: .explicit `cell (ns ++ `stage) :: s.openDecls }

run_cmd do
  let ns := Lean.mkPrivateNameCore `tests.Whiteout.SetupWeights `Whiteout.SetupWeights
  Lean.Elab.Command.modifyScope fun s =>
    { s with openDecls := .explicit `onTable (ns ++ `physical) :: s.openDecls }

open AkitaStageTwoRelation
open CompressedPrefix (Field)

variable (i : Fin 3) (matrix : Array Field) (prev : Words32) (prior : List E)
    (l : LayerWire (arity i)) (d : AkitaRecursiveFold.Drawn)

private def linearAt := linearTable (shape i) matrix (LayerWire.alpha l)
  (List.ofFn (LayerWire.relations l)) prior d (arity i)

private def tables (digits : ℕ → E) : Tables E :=
  ⟨digits,linearAt i matrix prior l d,binary (shape i) (x l) (LayerWire.binary l)⟩

private def mix :=
  let tau := List.ofFn (LayerWire.relations l)
  let alpha := LayerWire.alpha l
  let offset := scalar (shape i)
  eqAt tau (offset-2) * poly32 prev alpha +
    eqAt tau (offset-1) * poly32 (LayerWire.opening l) alpha

private def inherited := eqAt (List.ofFn (LayerWire.relations l)) (scalar (shape i))

private def proverWeights : WeightsAt :=
  Weights.mk (mix i prev l) (inherited i l)
    (LayerWire.batch l * eqEval (x l) (y l) +
      mle (y l) (binary (shape i) (x l) (LayerWire.binary l)))
    (mle (y l) (linearAt i matrix prior l d))

private theorem matchWeights :
    evaluate matrix (shape i) prev prior l d = proverWeights i matrix prev prior l d := by
  have hx : (x l).length = arity i := List.length_ofFn
  have hy : (y l).length = arity i := List.length_ofFn
  rw [evaluate_eq]
  delta proverWeights
  rw [binary_eq i _ _ _ hx hy,← mle_eqAt _ _ (hy.trans hx.symm)]
  delta onTable
  dsimp only
  rw [List.length_ofFn]
  rfl

private theorem replay (m : Message) (index : Fin 3) (parent : Fin 816)
    (drawn : supports (shape i) (LayerWire.foldTape l) = some d) :
    compute matrix (shape i) prev prior (emit l m index parent) =
      some (proverWeights i matrix prev prior l d) := by
  delta compute
  change (supports (shape i) (LayerWire.foldTape l)).map _ = _
  rw [drawn,Option.map_some,← matchWeights]
  rfl

private theorem honestStage (a : Head) (m : Message) (parent : Fin 816) (src : E)
    (digits : ℕ → E) (ring : ℕ)
    (small : Small digits)
    (bits : ∀ j, Selected (shape i) j → digits j = 0 ∨ digits j = -1)
    (linear : cubeSum (arity i) (fun j => digits j * linearAt i matrix prior l d j) =
      mix i prev l + inherited i l * (src - padAt m parent)) :
    Stage.Holds (level l ring (tables i matrix prior l d digits) m i parent src
      (evaluate matrix (shape i) prev prior l d)) i (nativeVec a m middle) := by
  rw [matchWeights]
  apply holds _ _ _ _ _ _ _ _ _ small _ rfl rfl
  have h := zero_sum (shape i) (x l) (LayerWire.binary l) digits (linearAt i matrix prior l d) bits
  rw [show (x l).length = arity i from List.length_ofFn] at h
  exact h.trans linear

end
end Whiteout.RefPhysical
