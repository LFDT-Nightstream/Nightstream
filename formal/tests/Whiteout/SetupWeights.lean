import tests.Whiteout.SetupRelation
import tests.Whiteout.SetupPacking

/-! # Stage weights from the masked prefix and public coefficient table -/

namespace Whiteout.SetupWeights
open ProtogaLattice.Exec ProtogaLattice.Exec.IVC.Lane CompressedArgument
open ProtogaLattice.Compression.Lib Whiteout.Native
attribute [local instance] Circuit.fact_nonSquare_v1

run_cmd do
  let ns := Lean.mkPrivateNameCore `tests.Whiteout.BindingMasked `Whiteout.BindingMasked
  Lean.Elab.Command.modifyScope fun s => { s with openDecls := .simple ns [] :: s.openDecls }

run_cmd do
  let ns := Lean.mkPrivateNameCore `tests.Whiteout.SetupLayout `Whiteout.SetupLayout
  Lean.Elab.Command.modifyScope fun s => { s with openDecls := .simple ns [] :: s.openDecls }

run_cmd do
  let ns := Lean.mkPrivateNameCore `tests.Whiteout.SetupRelation `Whiteout.SetupRelation
  Lean.Elab.Command.modifyScope fun s => { s with openDecls := .simple ns [] :: s.openDecls }

run_cmd do
  let ns := Lean.mkPrivateNameCore `tests.Whiteout.SetupPacking `Whiteout.SetupPacking
  Lean.Elab.Command.modifyScope fun s => { s with openDecls := .simple ns [] :: s.openDecls }

open CompressedPrefix (Field)
private abbrev Words32 := Fin 32 → Field

private def atAlpha (words : Words32) (a : E) :=
  AkitaFactored.horner (List.ofFn fun i => (⟨words i,0⟩ : E)) a

-- akita-types/src/proof/relation_range_image.rs and akita-verifier/src/stages/stage2.rs.
private def evaluate {n : ℕ} (m : Array Field) (g : Shape) (prev : Words32) (p : List E)
    (l : LayerWire n) (d : AkitaRecursiveFold.Drawn) : Weights :=
  let a := LayerWire.alpha l
  let tau := List.ofFn (LayerWire.relations l)
  let x := List.ofFn (LayerWire.rangePoint l)
  let y := List.ofFn (LayerWire.evalPoint l)
  let initial := eqAt tau (scalar g-2) * atAlpha prev a +
    eqAt tau (scalar g-1) * atAlpha (LayerWire.opening l) a
  let bin := LayerWire.batch l * eqEval x y + LayerWire.binary l * (mask g).eval x y
  let lin := direct g m d.supports.toList a tau y + packing g a tau p y d + compression g m a tau y
  Weights.mk initial (eqAt tau (scalar g)) bin lin

private def compute {n : ℕ} (m : Array Field) (g : Shape) (prev : Words32) (p : List E)
    (l : LayerWire n) : Option Weights :=
  (supports g (LayerWire.foldTape l)).map (evaluate m g prev p l)

private def derive (m : Array Field) (w : Native.Payload) (pt : Chunk 22) (path : PathWire) :
    Option (Fin 3 → Weights) := do
  let a := PathWire.root path
  let b := PathWire.middle path
  let c := PathWire.cut path
  let u ← compute m (shape 0) (canonicalWords w) (List.ofFn pt) a
  let v ← compute m (shape 1) (LayerWire.child a) (List.ofFn (LayerWire.evalPoint a)) b
  let z ← compute m (shape 2) (LayerWire.child b) (List.ofFn (LayerWire.evalPoint b)) c
  return ![u,v,z]

private def poly32 (w : Words32) (a : E) := ∑ i : Fin 32, (⟨w i,0⟩ : E) * a ^ i.val

private theorem atAlpha_eq (w : Words32) (a : E) : atAlpha w a = poly32 w a := by
  rw [atAlpha,AkitaFactored.horner_eq,coeffPoly_eval]
  rfl

private def restricted (g : Shape) (x y : List E) :=
  (∑ i ∈ Finset.Ico (mapStart g) (mapEnd g), AkitaBinaryWeight.joint x y i) +
  (∑ i ∈ Finset.Ico (topStart g) (topEnd g), AkitaBinaryWeight.joint x y i)

private def linearTable (g : Shape) (m : Array Field) (a : E) (tau p : List E)
    (d : AkitaRecursiveFold.Drawn) (vars : ℕ) := fun i =>
  table g m d.supports.toList a tau vars i + packedTable g a tau p d vars i +
    compressionTable g m a tau vars i

private def physical {n : ℕ} (m : Array Field) (g : Shape) (prev : Words32) (p : List E)
    (l : LayerWire n) (d : AkitaRecursiveFold.Drawn) : Weights :=
  let a := LayerWire.alpha l
  let tau := List.ofFn (LayerWire.relations l)
  let x := List.ofFn (LayerWire.rangePoint l)
  let y := List.ofFn (LayerWire.evalPoint l)
  Weights.mk
    (eqAt tau (scalar g-2) * poly32 prev a +
      eqAt tau (scalar g-1) * poly32 (LayerWire.opening l) a)
    (eqAt tau (scalar g))
    (LayerWire.batch l * mle y (eqAt x) + LayerWire.binary l * restricted g x y)
    (mle y (linearTable g m a tau p d y.length))

private theorem evaluate_eq (i : Fin 3) (m : Array Field) (prev : Words32) (p : List E)
    (l : LayerWire (arity i)) (d : AkitaRecursiveFold.Drawn) :
    evaluate m (shape i) prev p l d = physical m (shape i) prev p l d := by
  let g := shape i
  let x := List.ofFn (LayerWire.rangePoint l)
  let y := List.ofFn (LayerWire.evalPoint l)
  have len : x.length = y.length := by simp [x,y]
  have depth : 6 ≤ y.length := by
    simp only [y,List.length_ofFn]
    fin_cases i <;> decide
  obtain ⟨_,_,_,_,_,_,_,wide,fits,left,right⟩ := geometry i
  have bound : Shape.ringBits g ≤ y.length := by simpa only [y,List.length_ofFn] using wide
  have eq : (mask g).eval x y = restricted g x y :=
    (mask g).eval_eq x y len left right
  dsimp only [x,y,g] at eq bound depth len
  dsimp only [evaluate,physical]
  unfold linearTable
  rw [atAlpha_eq,atAlpha_eq,eq,mle_eqAt _ _ len.symm,mle_add,mle_add,
    direct_eq _ _ _ _ _ _ (le_trans fits bound),packing_eq _ _ _ _ _ _ fits bound,
    compression_eq _ _ _ _ _ depth]

end Whiteout.SetupWeights
