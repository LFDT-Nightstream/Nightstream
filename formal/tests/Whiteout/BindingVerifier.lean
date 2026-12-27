import tests.Whiteout.BindingReplay
import tests.Whiteout.BindingRecord

/-! # Registered local verification with a single runChannel and two committed sources -/

namespace Whiteout.BindingVerifier
open ProtogaLattice.Exec ProtogaLattice.Exec.IVC.Lane CompressedArgument
open ProtogaLattice.Compression.Lib ProtogaLattice.Math Whiteout.Native Whiteout.FiatShamir
attribute [local instance] Circuit.fact_nonSquare_v1 baseModule
local notation "Q" => ProtogaLattice.Params.v1Modulus
noncomputable section

run_cmd do
  let ns := Lean.mkPrivateNameCore `tests.Whiteout.Authentication `Whiteout.Auth
  Lean.Elab.Command.modifyScope fun s => { s with openDecls := .simple ns [] :: s.openDecls }

run_cmd do
  let ns := Lean.mkPrivateNameCore `tests.Whiteout.LinearTensor `Whiteout.Tensor
  Lean.Elab.Command.modifyScope fun s => { s with openDecls := .simple ns [] :: s.openDecls }

run_cmd do
  let ns := Lean.mkPrivateNameCore `tests.Whiteout.LinearRows `Whiteout.LinearRows
  Lean.Elab.Command.modifyScope fun s => { s with openDecls := .simple ns [] :: s.openDecls }

run_cmd do
  let ns := Lean.mkPrivateNameCore `tests.Whiteout.LinearMatrix `Whiteout.LinearMatrix
  Lean.Elab.Command.modifyScope fun s => { s with openDecls := .simple ns [] :: s.openDecls }

run_cmd do
  let ns := Lean.mkPrivateNameCore `tests.Whiteout.LinearEvaluation `Whiteout.LinearEvaluation
  Lean.Elab.Command.modifyScope fun s => { s with openDecls := .simple ns [] :: s.openDecls }

run_cmd do
  let ns := Lean.mkPrivateNameCore `tests.Whiteout.BindingSponge `Whiteout.BindingSponge
  Lean.Elab.Command.modifyScope fun s => { s with openDecls := .simple ns [] :: s.openDecls }

run_cmd do
  let ns := Lean.mkPrivateNameCore `tests.Whiteout.BindingPrefix `Whiteout.BindingPrefix
  Lean.Elab.Command.modifyScope fun s => { s with openDecls := .simple ns [] :: s.openDecls }

run_cmd do
  let ns := Lean.mkPrivateNameCore `tests.Whiteout.BindingLift `Whiteout.BindingLift
  Lean.Elab.Command.modifyScope fun s => { s with openDecls := .simple ns [] :: s.openDecls }

run_cmd do
  let ns := Lean.mkPrivateNameCore `tests.Whiteout.BindingPCS `Whiteout.BindingPCS
  Lean.Elab.Command.modifyScope fun s => { s with openDecls := .simple ns [] :: s.openDecls }

run_cmd do
  let ns := Lean.mkPrivateNameCore `tests.Whiteout.BindingRecord `Whiteout.BindingRecord
  Lean.Elab.Command.modifyScope fun s => { s with openDecls := .simple ns [] :: s.openDecls }

run_cmd do
  let ns := Lean.mkPrivateNameCore `tests.Whiteout.BindingReplay `Whiteout.BindingReplay
  Lean.Elab.Command.modifyScope fun s => { s with openDecls := .simple ns [] :: s.openDecls }

open ProtogaLattice.Exec.IVC.DirectFresh

private def verifyAt (p : Profile) (pcs : PCS) (reg : Adapter.Registration)
    (c : Packet.Claim) (override : Option Reply) : Option (Chunk 241) := do
  let v ← runChannel p reg c override
  guard (pcsCheck pcs c.body.payload (Reconstruction.point v) (Reconstruction.tag v) = true)
  return record c.body.payload (assembled p c v)

private def direct (p : Profile) (pcs : PCS) : Execution.Native :=
  fun reg c => verifyAt p pcs reg c none

private def native (p : Profile) (pcs : PCS) (ω : Oracle) : Execution.Native :=
  fun reg c => verifyAt p pcs reg c (some (ω (some (address c))))

variable {d : ℕ} {r : Joint.Registered d} {shape : CreateProfile r.batches r.profile.wVars}
  {p : Profile} {pcs : PCS} {reg : Adapter.Registration} {c : Packet.Claim}
  {bs : Bytes} {recorded : Chunk 241} {override : Option Reply}

private theorem direct_eq (p : Profile) (pcs : PCS) (reg : Adapter.Registration) :
    native p pcs (actualOracle p reg) reg = direct p pcs reg := by
  funext c
  unfold native direct verifyAt
  rw [native_replay]

private theorem execution_eq (p : Profile) (pcs : PCS) (r : Joint.Registered d)
    (shape : CreateProfile r.batches r.profile.wVars) :
    Execution.verify r shape (native p pcs (actualOracle p (Execution.registration r shape))) =
      Execution.verify r shape (direct p pcs) := by
  funext bytes
  unfold Execution.verify Packet.verify Execution.backend
  rw [direct_eq]

private structure Verified (p : Profile) (pcs : PCS) (reg : Adapter.Registration)
    (c : Packet.Claim) (override : Option Reply) (recorded : Chunk 241)
    (v : Reconstruction) : Prop where
  replayed : Replayed p reg c override v
  opened : pcsCheck pcs c.body.payload (Reconstruction.point v) (Reconstruction.tag v) = true
  output : record c.body.payload (assembled p c v) = recorded

private theorem verify_iff : verifyAt p pcs reg c override = some recorded ↔
    ∃ v, Verified p pcs reg c override recorded v := by
  constructor
  · intro h
    unfold verifyAt at h
    obtain ⟨v,hv,h⟩ := Option.bind_eq_some_iff.mp h
    obtain ⟨_,ok,h⟩ := Option.bind_eq_some_iff.mp h
    simp only [guard,Option.ite_none_right_eq_some,pure,failure] at ok
    exact ⟨v,channel_iff.mp hv,ok.1,Option.some.inj h⟩
  · rintro ⟨v,h,ok,out⟩
    simp only [verifyAt,channel_iff.mpr h,Option.bind_eq_bind,Option.bind_some,ok]
    simp [guard,out]

private theorem unique {a b : Reconstruction} {other : Chunk 241}
    (h : Verified p pcs reg c override recorded a) (g : Verified p pcs reg c override other b) :
    a = b ∧ recorded = other := by
  have eq := Option.some.inj ((channel_iff.mpr h.replayed).symm.trans (channel_iff.mpr g.replayed))
  subst b
  exact ⟨rfl,h.output.symm.trans g.output⟩

private theorem captured {v : Reconstruction} (h : Verified p pcs reg c override recorded v) :
    Completion.capture recorded = assembled p c v := by rw [← h.output,roundtrip]

private theorem packet_iff :
    Execution.verify r shape (direct p pcs) bs = true ↔
    ∃ c v, Packet.prepare (Execution.registration r shape) (Execution.coefficients r shape)
        bs = some c ∧
      Replayed p (Execution.registration r shape) c none v ∧
      pcsCheck pcs c.body.payload (Reconstruction.point v) (Reconstruction.tag v) = true ∧
      Completion.check c.body.payload (assembled p c v) = true := by
  rw [Execution.verify_iff]
  constructor
  · rintro ⟨c,rec,h⟩
    have checked : verifyAt p pcs (Execution.registration r shape) c none = some rec := h.verified
    obtain ⟨v,hv⟩ := verify_iff.mp checked
    exact ⟨c,v,h.prepared,hv.replayed,hv.opened,captured hv ▸ h.terminal⟩
  · rintro ⟨c,v,prepared,rep,ok,pass⟩
    refine ⟨c,record c.body.payload (assembled p c v),prepared,?_,consistent _ _,?_⟩
    · exact verify_iff.mpr ⟨v,rep,ok,rfl⟩
    · rw [roundtrip]
      exact pass

end
end Whiteout.BindingVerifier
