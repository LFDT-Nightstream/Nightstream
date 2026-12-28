import tests.Whiteout.RefCut

/-! # Chaining the three successful sessions at the actual masked parent slots -/

namespace Whiteout.RefChain
open ProtogaLattice.Exec ProtogaLattice.Exec.IVC.Lane CompressedArgument
open ProtogaLattice.Compression.Lib ProtogaLattice.Math Whiteout.Native
attribute [local instance] Circuit.fact_nonSquare_v1 baseModule
local notation "Q" => ProtogaLattice.Params.v1Modulus
noncomputable section

run_cmd do
  for m in [`RefPad,`RefCut,`RefFinish,`BindingMasked,`SaltDigits,`RefRes,`RefTape,`LinearMatrix] do
    let ns := Lean.mkPrivateNameCore (`tests.Whiteout ++ m) (`Whiteout ++ m)
    Lean.Elab.Command.modifyScope fun s => { s with openDecls := .simple ns [] :: s.openDecls }

run_cmd do
  let ns := Lean.mkPrivateNameCore `tests.Whiteout.RefPad `Whiteout.RefPad
  Lean.Elab.Command.modifyScope fun s =>
    { s with openDecls := .explicit `padAt (ns ++ `slots) :: .explicit `cell (ns ++ `stage) :: s.openDecls }

run_cmd do
  let ns := Lean.mkPrivateNameCore `tests.Whiteout.BindingMasked `Whiteout.BindingMasked
  Lean.Elab.Command.modifyScope fun s =>
    { s with openDecls := .explicit `WeightsAt (ns ++ `Weights) ::
      .explicit `lower (ns ++ `stage) :: .explicit `batchWt (ns ++ `Weights.packed) ::
      .explicit `parentWt (ns ++ `Weights.parent) :: .explicit `binWt (ns ++ `Weights.binary) ::
      .explicit `linWt (ns ++ `Weights.linear) :: s.openDecls }

private structure Sessions where
  root : LayerWire 23
  mid : LayerWire 21
  last : LayerWire 20
  cut : CutDigits
  windows : Windows
  weights : Fin 3 → WeightsAt
  claims : Fin 3 → E

variable (p : Sessions) (m : Message) (src : E)

private def last := close p.last p.cut

private def path :=
  PathWire.mk (emit p.root m 0 358) (emit p.mid m 1 521) (emit (last p) m 2 670) p.windows

private def run : Option (Chunk 3) := do
  let a ← finish p.root 7 (p.weights 0) (src - padAt m 358) (p.claims 0)
  let b ← finish p.mid 7 (p.weights 1) (LayerWire.value p.root) (p.claims 1)
  let c ← finish (last p) 6 (p.weights 2) (LayerWire.value p.mid) (p.claims 2)
  return ![a,b,c]

private def aux (s : Chunk 3) := fun i => s i + padAt m (stageIndex i 1)

private def levels (s : Chunk 3) := stages (path p m) src (aux m s) p.weights
private def pre (s : Chunk 3) : Native.Prefix :=
  ⟨levels p m src s,List.ofFn (LayerWire.evalPoint (PathWire.cut (path p m)))⟩

private def squares := ![LayerWire.image p.root ^ 2,LayerWire.image p.mid ^ 2,LayerWire.image (last p) ^ 2]

private theorem root_eq : (pre p m src (squares p)).level 0 =
    stageAtWire p.root 7 m 0 358 src (p.weights 0) := rfl

private theorem mid_eq : (pre p m src (squares p)).level 1 =
    stageAtWire p.mid 7 m 1 521 (LayerWire.value (emit p.root m 0 358)) (p.weights 1) := rfl

private theorem last_eq : (pre p m src (squares p)).level 2 =
    stageAtWire (last p) 6 m 2 670 (LayerWire.value (emit p.mid m 1 521)) (p.weights 2) := rfl

private theorem chain (s : Chunk 3) (ok : run p m src = some s) (a : Head) :
    s = squares p ∧ ∀ i, ((pre p m src s).level i).Holds i (nativeVec a m middle) := by
  simp only [run,Option.bind_eq_bind,Option.bind_eq_some_iff,pure,Option.some.injEq] at ok
  obtain ⟨u,hu,v,hv,z,hz,rfl⟩ := ok
  obtain ⟨rfl,first⟩ := passed p.root 7 m a 0 358 src (p.weights 0) _ _ u rfl hu
  obtain ⟨rfl,second⟩ := passed p.mid 7 m a 1 521 (LayerWire.value (emit p.root m 0 358))
    (p.weights 1) (LayerWire.value p.root) _ v (add_sub_cancel_right _ (padAt m 521)).symm hv
  obtain ⟨rfl,third⟩ := passed (last p) 6 m a 2 670 (LayerWire.value (emit p.mid m 1 521))
    (p.weights 2) (LayerWire.value p.mid) _ z (add_sub_cancel_right _ (padAt m 670)).symm hz
  refine ⟨rfl,fun i => ?_⟩
  change ((pre p m src (squares p)).level i).Holds i _
  fin_cases i
  · rw [show (⟨0,by decide⟩ : Fin 3) = 0 from rfl,root_eq]
    exact first
  · rw [show (⟨1,by decide⟩ : Fin 3) = 1 from rfl,mid_eq]
    exact second
  · rw [show (⟨2,by decide⟩ : Fin 3) = 2 from rfl,last_eq]
    exact third

private theorem point_emit (l : LayerWire 20) :
    LayerWire.evalPoint (emit l m 2 670) = LayerWire.evalPoint l := rfl

private theorem point_close (l : LayerWire 20) (d : CutDigits) :
    LayerWire.evalPoint (close l d) = LayerWire.evalPoint l :=
  point_write l (reduce (List.ofFn (LayerWire.evalPoint l)) (digits d) 0)

private theorem point_eq (s : Chunk 3) :
    (pre p m src s).point = List.ofFn (LayerWire.evalPoint p.last) := by
  exact congrArg (fun pt : Chunk 20 => List.ofFn pt)
    ((point_emit m (last p)).trans (point_close p.last p.cut))

private theorem transfer (pre' : Native.Prefix) (a : Stage) (pt : List E) (z : Vec slices)
    (h : pre'.level 2 = a) (q : pre'.point = pt)
    (e : value z (a.w 2) = mle pt (cutTable z)) :
    value z ((pre'.level 2).w 2) = mle pre'.point (cutTable z) := by
  rw [h,q,e]

private theorem ended (st : Stream) (r : Randomness) (s : Chunk 3) (ok : run p m src = some s) :
    let a := makeHead st p.cut r
    let k := pre p m src s
    value (nativeVec a m middle) ((k.level 2).w 2) = mle k.point (cutTable (nativeVec a m middle)) := by
  have eq := (chain p m src s ok (makeHead st p.cut r)).1
  subst s
  exact transfer (pre p m src (squares p))
    (stageAtWire (last p) 6 m 2 670 (LayerWire.value (emit p.mid m 1 521)) (p.weights 2))
    (List.ofFn (LayerWire.evalPoint p.last)) (nativeVec (makeHead st p.cut r) m middle)
    (last_eq p m src) (point_eq p m src (squares p))
    (endpoint st p.cut r m p.last (LayerWire.value (emit p.mid m 1 521)) (p.weights 2))

end
end Whiteout.RefChain
