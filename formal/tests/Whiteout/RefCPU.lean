import tests.Whiteout.RefFold
import tests.Whiteout.RefPhysical
import tests.Whiteout.RefProduce

/-! # Computing the cut value from compact stages and replaying the masked prefix -/

namespace Whiteout.RefCPU
open ProtogaLattice.Exec ProtogaLattice.Exec.IVC.Lane CompressedArgument
open ProtogaLattice.Compression.Lib ProtogaLattice.Math Whiteout.Native
attribute [local instance] Circuit.fact_nonSquare_v1 baseModule
local notation "Q" => ProtogaLattice.Params.v1Modulus
noncomputable section

run_cmd do
  for m in [`RefCut,`RefFold,`RefPhysical,`RefChain,`RefTape,`BindingMasked,`SaltDigits,
      `SetupWeights,`SetupLayout,`RefFinish,`RefRes] do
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
  let ns := Lean.mkPrivateNameCore `tests.Whiteout.RefFold `Whiteout.RefFold
  Lean.Elab.Command.modifyScope fun s =>
    { s with openDecls := .explicit `cpuValue (ns ++ `result) :: s.openDecls }

run_cmd do
  let ns := Lean.mkPrivateNameCore `tests.Whiteout.RefFinish `Whiteout.RefFinish
  Lean.Elab.Command.modifyScope fun s =>
    { s with openDecls := .explicit `finishCPU (ns ++ `finish) :: s.openDecls }

run_cmd do
  let ns := Lean.mkPrivateNameCore `tests.Whiteout.RefPhysical `Whiteout.RefPhysical
  Lean.Elab.Command.modifyScope fun s =>
    { s with openDecls := .explicit `weightReplay (ns ++ `replay) :: s.openDecls }

variable (p : Sessions) (m : Message)

private def cpuLast := writeLast (Sessions.last p)
  (cpuValue (Sessions.cut p) (LayerWire.evalPoint (Sessions.last p)))

private def execute (src : E) : Option (Chunk 3) := do
  let w := Sessions.weights p
  let c := Sessions.claims p
  let a ← finishCPU (Sessions.root p) 7 (w 0) (src - padAt m 358) (c 0)
  let b ← finishCPU (Sessions.mid p) 7 (w 1) (LayerWire.value (Sessions.root p)) (c 1)
  let z ← finishCPU (cpuLast p) 6 (w 2) (LayerWire.value (Sessions.mid p)) (c 2)
  return ![a,b,z]

private theorem run_eq (src : E) : execute p m src = run p m src := by
  have eq : cpuLast p = last p := close_eq (Sessions.last p) (Sessions.cut p)
  delta execute
  rw [eq]
  rfl

open CompressedPrefix (Field)
variable (matrix : Array Field) (w : Native.Payload) (pt : Chunk 22)
    (ds : Fin 3 → AkitaRecursiveFold.Drawn)

private def layer : (i : Fin 3) → LayerWire (arity i) :=
  Fin.cases (Sessions.root p) (Fin.cases (Sessions.mid p)
    (Fin.cases (last p) (fun i => Fin.elim0 i)))

private def prev : Fin 3 → Words32 :=
  ![canonicalWords w,LayerWire.child (Sessions.root p),LayerWire.child (Sessions.mid p)]

private def prior : Fin 3 → List E :=
  ![List.ofFn pt,List.ofFn (LayerWire.evalPoint (Sessions.root p)),
    List.ofFn (LayerWire.evalPoint (Sessions.mid p))]

private def sourceWeights (i : Fin 3) :=
  proverWeights i matrix (prev p w i) (prior p pt i) (layer p i) (ds i)

private def SupportedFolds :=
  ∀ i, supports (shape i) (LayerWire.foldTape (layer p i)) = some (ds i)

private theorem shared (ok : SupportedFolds p ds) :
    derive matrix w pt (path p m) = some (sourceWeights p matrix w pt ds) := by
  have each (i : Fin 3) (slot : Fin 816) :=
    weightReplay i matrix (prev p w i) (prior p pt i) (layer p i) (ds i) m i slot (ok i)
  let v := sourceWeights p matrix w pt ds
  have e : ![v 0,v 1,v 2] = v := by funext i; fin_cases i <;> rfl
  have eq (a b c : Option WeightsAt)
      (ha : a = some (v 0)) (hb : b = some (v 1)) (hc : c = some (v 2)) :
      (do let x ← a; let y ← b; let z ← c; pure ![x,y,z]) = some v := by
    rw [ha,hb,hc,← congrArg some e]
    rfl
  exact eq _ _ _ (each 0 358) (each 1 521) (each 2 670)

end
end Whiteout.RefCPU
