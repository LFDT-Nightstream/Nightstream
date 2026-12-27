import tests.Whiteout.SetupWeights

/-! # The three physical oracle tables of an accepted masked prefix -/

namespace Whiteout.SetupChain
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
  let ns := Lean.mkPrivateNameCore `tests.Whiteout.SetupWeights `Whiteout.SetupWeights
  Lean.Elab.Command.modifyScope fun s => { s with openDecls := .simple ns [] :: s.openDecls }

open CompressedPrefix (Field)

private def Correct (i : Fin 3) (m : Array Field) (prev : Words32) (p : List E)
    (l : LayerWire (arity i)) (w : Weights) : Prop :=
  ∃ d, Decoded (shape i) (LayerWire.foldTape l) d ∧ physical m (shape i) prev p l d = w

private theorem compute_iff (i : Fin 3) (m : Array Field) (prev : Words32) (p : List E)
    (l : LayerWire (arity i)) (w : Weights) :
    compute m (shape i) prev p l = some w ↔ Correct i m prev p l w := by
  delta compute
  simp only [Option.map_eq_some_iff,supports_iff,evaluate_eq,Correct]

private def Chain (m : Array Field) (w : Native.Payload) (pt : Chunk 22) (path : PathWire)
    (ws : Fin 3 → Weights) : Prop :=
  let a := PathWire.root path
  let b := PathWire.middle path
  Correct 0 m (canonicalWords w) (List.ofFn pt) a (ws 0) ∧
  Correct 1 m (LayerWire.child a) (List.ofFn (LayerWire.evalPoint a)) b (ws 1) ∧
  Correct 2 m (LayerWire.child b) (List.ofFn (LayerWire.evalPoint b)) (PathWire.cut path) (ws 2)

private theorem derive_iff (m : Array Field) (w : Native.Payload) (pt : Chunk 22)
    (path : PathWire) (ws : Fin 3 → Weights) :
    derive m w pt path = some ws ↔ Chain m w pt path ws := by
  dsimp only [derive,Chain]
  simp only [Option.bind_eq_bind,Option.bind_eq_some_iff,pure,Option.some.injEq]
  constructor
  · rintro ⟨a,ha,b,hb,c,hc,rfl⟩
    exact ⟨(compute_iff 0 ..).mp ha,(compute_iff 1 ..).mp hb,(compute_iff 2 ..).mp hc⟩
  · rintro ⟨ha,hb,hc⟩
    refine ⟨ws 0,(compute_iff 0 ..).mpr ha,ws 1,(compute_iff 1 ..).mpr hb,
      ws 2,(compute_iff 2 ..).mpr hc,?_⟩
    funext i
    fin_cases i <;> rfl

end Whiteout.SetupChain
