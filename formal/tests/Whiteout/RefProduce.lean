import tests.Whiteout.RefChain
import tests.Whiteout.RefSquare
import tests.Whiteout.RefApp
import tests.Whiteout.RefPadScatter
import tests.Whiteout.RefResFixed

/-! # The assembled direct create satisfies all four reference conditions -/

namespace Whiteout.RefProduce
open ProtogaLattice.Exec ProtogaLattice.Exec.IVC.Lane CompressedArgument
open ProtogaLattice.Compression.Lib ProtogaLattice.Math Whiteout.Native
attribute [local instance] Circuit.fact_nonSquare_v1 baseModule
local notation "Q" => ProtogaLattice.Params.v1Modulus
noncomputable section

run_cmd do
  for m in [`RefChain,`RefApp,`RefRes,`RefSquare,`RefPad,`SaltDigits,`SaltUnit,`SetupProfile,
      `BindingSponge,`BindingPrefix,`LinearMatrix,`RefPadScatter,`RefResHash,`LawGeometry,
      `SaltMatrix,`PrivateInput,`BindingMasked] do
    let ns := Lean.mkPrivateNameCore (`tests.Whiteout ++ m) (`Whiteout ++ m)
    Lean.Elab.Command.modifyScope fun s => { s with openDecls := .simple ns [] :: s.openDecls }

run_cmd do
  let ns := Lean.mkPrivateNameCore `tests.Whiteout.RefApp `Whiteout.RefApp
  Lean.Elab.Command.modifyScope fun s =>
    { s with openDecls := .explicit `appRows (ns ++ `rows) ::
      .explicit `appRel (ns ++ `relation) ::
      .explicit `appLayout (ns ++ `layout) :: s.openDecls }

run_cmd do
  let ns := Lean.mkPrivateNameCore `tests.Whiteout.RefRes `Whiteout.RefRes
  Lean.Elab.Command.modifyScope fun s =>
    { s with openDecls := .explicit `resRows (ns ++ `residual) :: s.openDecls }

run_cmd do
  let ns := Lean.mkPrivateNameCore `tests.Whiteout.RefPad `Whiteout.RefPad
  Lean.Elab.Command.modifyScope fun s =>
    { s with openDecls := .explicit `zeroMask (ns ++ `mask) ::
      .explicit `scalarPads (ns ++ `scalar) :: s.openDecls }

run_cmd do
  let ns := Lean.mkPrivateNameCore `tests.Whiteout.RefChain `Whiteout.RefChain
  Lean.Elab.Command.modifyScope fun s =>
    { s with openDecls := .explicit `runStages (ns ++ `run) ::
      .explicit `profilePrefix (ns ++ `pre) :: s.openDecls }

run_cmd do
  let ns := Lean.mkPrivateNameCore `tests.Whiteout.BindingPrefix `Whiteout.BindingPrefix
  Lean.Elab.Command.modifyScope fun s =>
    { s with openDecls := .explicit `CutData (ns ++ `Cut) ::
      .explicit `newCut (ns ++ `Cut.mk) :: s.openDecls }

private structure Context where
  policy : Policy
  digest : Native.Payload
  cm : BaseWords
  rho : Chunk 11
  state : Sponge

variable (st : Stream) (c : Call) (p : Sessions) (d : Context)
    (r : Randomness) (m : Message) (s : Coins)

private def headAt := makeHead st (Sessions.cut p) r

private def assemble (wire : Slots E) (t : Trace) (sq : Chunk 3) : Entry :=
  let l := levels p m (wire 358) sq
  let u := Started.mk t d.digest (newCut l (path p m)) d.cm d.rho d.state
  let rel := appRel c wire t
  Entry.mk d.policy u rel (makeRes st (Sessions.cut p) r)
    (e2 rel (profilePrefix p m (wire 358) sq) d.rho (nativeVec (headAt st p r) m s))

private def produce : Option Entry := do
  let (wire,t) ← issue c m
  let sq ← runStages p m (wire 358)
  return assemble st c p d r m s wire t sq

private theorem packaged (a : Head) (u : Started) (rel : Residual.Relation E)
    (k : Native.Prefix) (rho : Chunk 11) (z : Raw) (square : ExtRing)
    (hp : (⟨Cut.stage (Started.cut u),List.ofFn (Cut.point (Started.cut u))⟩ : Native.Prefix) = k)
    (hr : Started.rho u = rho)
    (layout : Aligned rel) (dec : Decoded rel k (nativeVec a m middle))
    (res : ResidualOK st a m z)
    (value : square = e2 rel k rho (nativeVec a m s)) :
    Base st (Entry.mk d.policy u rel z square) a m := by
  subst k rho
  refine Base.mk layout dec res ?_
  exact (reference rel _ _ layout a m s).trans value.symm

private theorem preEq (l : Fin 3 → Stage) (path' : PathWire) (t : Trace) :
    let u := Started.mk t d.digest (newCut l path') d.cm d.rho d.state
    (⟨Cut.stage (Started.cut u),List.ofFn (Cut.point (Started.cut u))⟩ : Native.Prefix) =
      ⟨l,List.ofFn (LayerWire.evalPoint (PathWire.cut path'))⟩ := rfl

private theorem built (wire : Slots E) (t : Trace) (sq : Chunk 3)
    (sent : issue c m = some (wire,t)) (done : runStages p m (wire 358) = some sq) :
    Base st (assemble st c p d r m s wire t sq) (headAt st p r) m := by
  let a := headAt st p r
  have layout := appLayout c wire t
  have decoded : Decoded (appRel c wire t) (profilePrefix p m (wire 358) sq) (nativeVec a m middle) :=
    ⟨zeroMask a m,scalarPads a m,(appRows c wire t m a sent).1,
      (chain p m (wire 358) sq done a).2,ended p m (wire 358) st r sq done⟩
  delta assemble
  exact packaged st d m s a
    (Started.mk t d.digest (newCut (levels p m (wire 358) sq) (path p m)) d.cm d.rho d.state)
    (appRel c wire t) (profilePrefix p m (wire 358) sq) d.rho (makeRes st (Sessions.cut p) r)
    (e2 (appRel c wire t) (profilePrefix p m (wire 358) sq) d.rho (nativeVec a m s))
    (preEq d (levels p m (wire 358) sq) (path p m) t) (Eq.refl d.rho)
    layout decoded (resRows st (Sessions.cut p) r m)
    (Eq.refl (e2 (appRel c wire t) (profilePrefix p m (wire 358) sq) d.rho (nativeVec a m s)))

private theorem base (e : Entry) (ok : produce st c p d r m s = some e) :
    Base st e (headAt st p r) m := by
  simp only [produce,Option.bind_eq_bind,Option.bind_eq_some_iff,pure] at ok
  obtain ⟨⟨wire,t⟩,sent,h⟩ := ok
  obtain ⟨sq,done,h⟩ := h
  cases Option.some.inj h
  exact built st c p d r m s wire t sq sent done

end
end Whiteout.RefProduce
