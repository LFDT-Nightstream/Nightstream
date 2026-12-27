import tests.Whiteout.SetupChain
import tests.Whiteout.SetupZ
import tests.Whiteout.SetupAux
import tests.Whiteout.SetupPages

/-! # A single loaded setup for stage weights and both linear maps -/

namespace Whiteout.SetupProfile
open ProtogaLattice.Exec ProtogaLattice.Exec.IVC.Lane CompressedArgument
open ProtogaLattice.Compression.Lib Whiteout.Native
attribute [local instance] Circuit.fact_nonSquare_v1
open ProtogaLattice.Math Whiteout.FiatShamir
attribute [local instance] baseModule
noncomputable section

run_cmd do
  let ns := Lean.mkPrivateNameCore `tests.Whiteout.Authentication `Whiteout.Auth
  Lean.Elab.Command.modifyScope fun s => { s with openDecls := .simple ns [] :: s.openDecls }

run_cmd do
  let ns := Lean.mkPrivateNameCore `tests.Whiteout.LinearRows `Whiteout.LinearRows
  Lean.Elab.Command.modifyScope fun s => { s with openDecls := .simple ns [] :: s.openDecls }

run_cmd do
  let ns := Lean.mkPrivateNameCore `tests.Whiteout.LinearMatrix `Whiteout.LinearMatrix
  Lean.Elab.Command.modifyScope fun s => { s with openDecls := .simple ns [] :: s.openDecls }

run_cmd do
  let ns := Lean.mkPrivateNameCore `tests.Whiteout.BindingMasked `Whiteout.BindingMasked
  Lean.Elab.Command.modifyScope fun s => { s with openDecls := .simple ns [] :: s.openDecls }

run_cmd do
  let ns := Lean.mkPrivateNameCore `tests.Whiteout.BindingPrefix `Whiteout.BindingPrefix
  Lean.Elab.Command.modifyScope fun s => { s with openDecls := .simple ns [] :: s.openDecls }

run_cmd do
  let ns := Lean.mkPrivateNameCore `tests.Whiteout.SetupZ `Whiteout.SetupZ
  Lean.Elab.Command.modifyScope fun s => { s with openDecls := .simple ns [] :: s.openDecls }

run_cmd do
  let ns := Lean.mkPrivateNameCore `tests.Whiteout.SetupAux `Whiteout.SetupAux
  Lean.Elab.Command.modifyScope fun s => { s with openDecls := .simple ns [] :: s.openDecls }

run_cmd do
  let ns := Lean.mkPrivateNameCore `tests.Whiteout.SetupPages `Whiteout.SetupPages
  Lean.Elab.Command.modifyScope fun s => { s with openDecls := .simple ns [] :: s.openDecls }

run_cmd do
  let ns := Lean.mkPrivateNameCore `tests.Whiteout.SetupWeights `Whiteout.SetupWeights
  Lean.Elab.Command.modifyScope fun s => { s with openDecls := .simple ns [] :: s.openDecls }

run_cmd do
  let ns := Lean.mkPrivateNameCore `tests.Whiteout.SetupChain `Whiteout.SetupChain
  Lean.Elab.Command.modifyScope fun s => { s with openDecls := .simple ns [] :: s.openDecls }

private abbrev Policy := Sigma.Bounds ChallengeRing (Vec slices)
private abbrev Loaded := { m : Array CompressedPrefix.Field // ∃ budget, load budget = some m }

private def prepare (budget : ℕ) : Option Loaded :=
  (load budget).attach.map fun m => ⟨m.val,budget,m.property⟩

private theorem prepare_iff {budget : ℕ} {a : Loaded} :
    prepare budget = some a ↔ load budget = some a.val := by
  constructor
  · intro h
    obtain ⟨x,_,rfl⟩ := Option.map_eq_some_iff.mp h
    exact x.property
  · intro h
    exact Option.map_eq_some_iff.mpr ⟨⟨a.val,h⟩,Option.attach_eq_some _ _,rfl⟩

private theorem unique_table (a b : Loaded) : a = b := by
  obtain ⟨_,ha⟩ := a.property
  obtain ⟨_,hb⟩ := b.property
  exact Subtype.ext (load_unique ha hb)

private def stream (a : Loaded) : Stream := fun i => (a.val[i]?.getD 0).val

private theorem stream_get {a : Loaded} {budget : ℕ} (h : prepare budget = some a)
    (i : Fin 1639680) :
    fillPage (AkitaSetupPage.wordWindow AkitaSetupPage.fixedSeed
      (i.val / 4096).toUInt64 budget) (i.val % 4096) = some (stream a i.val).val := by
  have ok := prepare_iff.mp h
  have hi : i.val < a.val.size := by rw [load_size ok]; exact i.isLt
  rw [load_get ok i,stream,Array.getElem?_eq_getElem hi,Option.getD_some,
    ZMod.val_natCast,Nat.mod_eq_of_lt (a.val[i.val].isLt)]

private def makeKeys (a : Loaded) (b : Policy) :=
  Keys.mk (zMatrix (stream a)) (zBlind (stream a)) b (resKey (stream a))
    (padKey (stream a)) (fmKey (stream a)) (auxCommit (stream a))

private def concrete (a : Loaded) (b : Policy) : Profile :=
  Profile.mk (fun seed => if seed = createSeed then derive a.val else fun _ _ _ => none)
    (fun _ => makeKeys a b) (fun _ => stream a)

private theorem realizes (a : Loaded) (b : Policy) (u : Started) :
    Realizes (setupOf (concrete a b) u) (stream a) := by
  constructor
  · intro x e z
    exact z_eq (stream a) x (by rw [e]; rfl) (by rw [e]; rfl) z
  · exact realizes_aux (stream a) _ rfl rfl rfl rfl

private theorem shared (a : Loaded) (b : Policy) (u : Started) :
    SharedKey (concrete a b) :=
  ⟨Started.cut u,Started.rho u,Started.cm u,realizes a b u⟩

private def Lowered (a : Loaded) (reg : Adapter.Registration) (c : Packet.Claim) (u : Started) :=
  let path := Cut.path (Started.cut u)
  ∃ s ws, prelude reg (address c) c.trace = some (path,s) ∧
    Chain a.val (Started.witness u) c.trace.rho path ws ∧
    Cut.stage (Started.cut u) = stages path (c.body.wire 358) c.body.payload.maskedAuxiliary ws

private theorem lowered {a : Loaded} {b : Policy} {reg : Adapter.Registration}
    {c : Packet.Claim} {u : Started} (h : BoundPrefix (concrete a b) reg c u) :
    Lowered a reg c u := by
  obtain ⟨s,pre,_⟩ := BoundPrefix.lowering h
  unfold beforeSigma at pre
  obtain ⟨⟨path,t⟩,ht,e⟩ := Option.bind_eq_some_iff.mp pre
  obtain ⟨ws,hw,e⟩ := Option.bind_eq_some_iff.mp e
  have cut := (Prod.mk.inj (Option.some.inj e)).1
  simp only [concrete,ite_true] at hw
  unfold Lowered
  rw [←cut]
  exact ⟨t,ws,ht,(derive_iff ..).mp hw,rfl⟩

end
end Whiteout.SetupProfile
