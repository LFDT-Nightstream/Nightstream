import tests.Whiteout.StepIssue

/-! # Registered setup, statement rows and compressed images at the selected address -/

namespace Whiteout.StepLoad
open ProtogaLattice.Exec ProtogaLattice.Exec.IVC.Lane CompressedArgument
open ProtogaLattice.Compression.Lib ProtogaLattice.Math Whiteout.Native Whiteout.FiatShamir
attribute [local instance] Circuit.fact_nonSquare_v1 baseModule
noncomputable section

run_cmd do
  for m in [`StepChart,`StepGram,`StepResponse,`StepMessage,`StepCap,`StepAccess,`StepBytes,
      `PrivateInput,`LawNonce,`BindingPrefix,`BindingReplay,`BindingLift,`BindingSponge,
      `CoinTape,`StepIssue] do
    let ns := Lean.mkPrivateNameCore (`tests.Whiteout ++ m) (`Whiteout ++ m)
    Lean.Elab.Command.modifyScope fun s => { s with openDecls := .simple ns [] :: s.openDecls }

run_cmd do
  let ns := Lean.mkPrivateNameCore `tests.Whiteout.StepBytes `Whiteout.StepBytes
  Lean.Elab.Command.modifyScope fun s =>
    { s with openDecls := .explicit `prefixAt (ns ++ `addr) :: .explicit `Front (ns ++ `Header) :: s.openDecls }
run_cmd do
  let ns := Lean.mkPrivateNameCore `tests.Whiteout.StepResponse `Whiteout.StepResponse
  Lean.Elab.Command.modifyScope fun s =>
    { s with openDecls := .explicit `decodedLift (ns ++ `challenge) :: s.openDecls }
run_cmd do
  let ns := Lean.mkPrivateNameCore `tests.Whiteout.StepBytes `Whiteout.StepBytes
  Lean.Elab.Command.modifyScope fun s =>
    { s with openDecls := .explicit `candidateState (ns ++ `commit) :: s.openDecls }
run_cmd do
  let ns := Lean.mkPrivateNameCore `tests.Whiteout.PrivateCompletion `Whiteout.PrivateCompletion
  Lean.Elab.Command.modifyScope fun s =>
    { s with openDecls := .explicit `Request (ns ++ `Request) :: .explicit `packet (ns ++ `packet) :: s.openDecls }
run_cmd do
  let ns := Lean.mkPrivateNameCore `tests.Whiteout.Authentication `Whiteout.Auth
  Lean.Elab.Command.modifyScope fun s => { s with openDecls := .simple ns [] :: s.openDecls }

variable {p : Profile} {reg : Adapter.Registration} (d : Prepared p reg)

private def fromFront (r : Adapter.Registration) (h : Front) (pub : Adapter.Public) : Adapter.Instance :=
  ⟨r,pub,h.1.2.val.toByteArray,padBytes h.2.1,h.2.2.1⟩

private def installed := setupOf p (Prepared.initial d)

private structure Registered (get : Packet.Coefficients) : Prop where
  relation : (fromFront reg (Prepared.front d) (get reg (Started.trace (Prepared.initial d)))).prepare =
    some (Started.trace (Prepared.initial d),Prepared.rel d)
  residual : Started.cm (Prepared.initial d) =
    compress (Setup.res (installed d)) (Prepared.res d)
  pads : (Prepared.front d).2.1.2 =
    compress (Setup.pad (installed d)) (Prepared.pad d)

private def loaded (f : Digest) (n : Nonce) :=
  candidateState (candidate f n) (Prepared.initial d)

private theorem start_at (f : Digest) (n : Nonce) :
    start p reg (prefixAt (Prepared.front d) f n) = some (loaded d f n) := by
  rw [start_eq,Prepared.setup,Option.map_some]
  rfl

variable {get : Packet.Coefficients} {bs : Bytes} {claim : Packet.Claim}

private theorem pinned (valid : Registered d get) (parsed : Packet.prepare reg get bs = some claim)
    (f : Digest) (n : Nonce) (key : address claim = prefixAt (Prepared.front d) f n) :
    BoundPrefix p reg claim (loaded d f n) ∧
    setupOf p (loaded d f n) = installed d ∧
    claim.rows = Prepared.rel d ∧ claim.body.payload.sigma.first = f ∧
    claim.body.payload.sigma.attempt = n ∧
    claim.body.payload.pads.2 = compress (Setup.pad (installed d)) (Prepared.pad d) ∧
    Setup.residual (installed d) = words (compress (Setup.res (installed d)) (Prepared.res d)) := by
  have started : start p reg (address claim) = some (loaded d f n) := by
    rw [key]; exact start_at d f n
  have recov := bound_prefix parsed started
  have trace := BoundPrefix.trace recov
  change Started.trace (Prepared.initial d) = claim.trace at trace
  rw [claim_address] at key
  obtain ⟨pre,tail⟩ := addr_eq.mp key
  obtain ⟨first,att⟩ := unique.mp tail
  have eq : claim.body.instanceFor reg (get reg claim.trace) =
      fromFront reg (Prepared.front d) (get reg (Started.trace (Prepared.initial d))) := by
    rw [trace,← pre]
    rfl
  have pk := ((Packet.prepare_iff ..).mp parsed).2
  rw [eq,Registered.relation valid] at pk
  have hp : claim.body.payload.pads = (Prepared.front d).2.1 :=
    congrArg (fun a : Front => a.2.1) pre
  refine ⟨recov,setup_eq _ _ _,(Prod.mk.inj (Option.some.inj pk)).2.symm,first,att,
    (congrArg Prod.snd hp).trans (Registered.pads valid),?_⟩
  exact congrArg words (Registered.residual valid)

end
end Whiteout.StepLoad
