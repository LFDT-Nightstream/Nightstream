import tests.Whiteout.RefCPU
import tests.Whiteout.RefWitness

/-! # Direct create with independent prover and replay weight calculations -/

namespace Whiteout.RefDirect
open ProtogaLattice.Exec ProtogaLattice.Exec.IVC.Lane CompressedArgument
open ProtogaLattice.Compression.Lib ProtogaLattice.Math Whiteout.Native
attribute [local instance] Circuit.fact_nonSquare_v1 baseModule
local notation "Q" => ProtogaLattice.Params.v1Modulus
noncomputable section

run_cmd do
  for m in [`RefCPU,`RefChain,`RefApp,`RefProduce,`BindingMasked,`SetupLayout,`SetupWeights,`RefRes,
      `SaltUnit,`LinearMatrix,`SaltDigits] do
    let ns := Lean.mkPrivateNameCore (`tests.Whiteout ++ m) (`Whiteout ++ m)
    Lean.Elab.Command.modifyScope fun s => { s with openDecls := .simple ns [] :: s.openDecls }

run_cmd do
  let ns := Lean.mkPrivateNameCore `tests.Whiteout.BindingMasked `Whiteout.BindingMasked
  Lean.Elab.Command.modifyScope fun s =>
    { s with openDecls := .explicit `WeightsAt (ns ++ `Weights) ::
      .explicit `lower (ns ++ `stage) :: .explicit `batchWt (ns ++ `Weights.packed) ::
      .explicit `parentWt (ns ++ `Weights.parent) :: .explicit `binWt (ns ++ `Weights.binary) ::
      .explicit `linWt (ns ++ `Weights.linear) :: s.openDecls }

open CompressedPrefix (Field)
variable (st : Stream) (c : Call) (p : Sessions) (d : Context)
    (matrix : Array Field) (r : Randomness) (m : Message) (s : Coins)

private def assign (w : Fin 3 → WeightsAt) :=
  Sessions.mk (Sessions.root p) (Sessions.mid p) (Sessions.last p) (Sessions.cut p)
    (Sessions.windows p) w (Sessions.claims p)

private def draw (i : Fin 3) := supports (shape i) (LayerWire.foldTape (layer p i))

private def readFolds : Option (Fin 3 → AkitaRecursiveFold.Drawn) := do
  let a ← draw p 0
  let b ← draw p 1
  let z ← draw p 2
  return ![a,b,z]

private theorem found (ds : Fin 3 → AkitaRecursiveFold.Drawn) (h : readFolds p = some ds) :
    SupportedFolds p ds := by
  simp only [readFolds,Option.bind_eq_bind,Option.bind_eq_some_iff,pure,Option.some.injEq] at h
  obtain ⟨a,ha,b,hb,z,hz,rfl⟩ := h
  intro i
  fin_cases i
  · exact ha
  · exact hb
  · exact hz

private def submit : Option Entry := do
  let (wire,t) ← issue c m
  let ds ← readFolds p
  let w := sourceWeights p matrix (Context.digest d) t.rho ds
  let sq ← execute (assign p w) m (wire 358)
  let replayed ← derive matrix (Context.digest d) t.rho (path p m)
  return assemble st c (assign p replayed) d r m s wire t sq

private theorem emitted (e : Entry) (ok : submit st c p d matrix r m s = some e) :
    ∃ w, produce st c (assign p w) d r m s = some e := by
  simp only [submit,Option.bind_eq_bind,Option.bind_eq_some_iff,pure,Option.some.injEq] at ok
  obtain ⟨⟨wire,t⟩,sent,ds,hs,sq,hq,w,hw,rfl⟩ := ok
  have eq := shared p m matrix (Context.digest d) t.rho ds (found p ds hs)
  have same := Option.some.inj (hw.symm.trans eq)
  subst w
  rw [run_eq] at hq
  refine ⟨sourceWeights p matrix (Context.digest d) t.rho ds,?_⟩
  simp only [produce,Option.bind_eq_bind,Option.bind_eq_some_iff,pure]
  exact ⟨(wire,t),sent,sq,hq,rfl⟩

private theorem every (e : Entry) (ok : submit st c p d matrix r m s = some e) :
    Base st e (headAt st p r) m := by
  obtain ⟨w,hw⟩ := emitted st c p d matrix r m s e ok
  exact base st c (assign p w) d r m s e hw

end
end Whiteout.RefDirect
