import tests.Whiteout.StepFrame
import tests.Whiteout.StepLoad

/-! # The decoded proof replays the selected address, setup, challenge and opening inputs -/

namespace Whiteout.StepPacket
open ProtogaLattice.Exec ProtogaLattice.Exec.IVC.Lane CompressedArgument
open ProtogaLattice.Compression.Lib ProtogaLattice.Math Whiteout.Native Whiteout.FiatShamir
attribute [local instance] Circuit.fact_nonSquare_v1 baseModule
noncomputable section

run_cmd do
  for m in [`StepChart,`StepGram,`StepResponse,`StepMessage,`StepCap,`StepAccess,`StepBytes,
      `PrivateInput,`LawNonce,`BindingPrefix,`BindingReplay,`BindingLift,`BindingSponge,
      `CoinTape,`StepIssue,`StepLoad,`StepFrame] do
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
run_cmd do
  let ns := Lean.mkPrivateNameCore `tests.Whiteout.BindingReplay `Whiteout.BindingReplay
  Lean.Elab.Command.modifyScope fun s =>
    { s with openDecls := .explicit `verifierLift (ns ++ `challenge) :: s.openDecls }

variable {p : Profile} {reg : Adapter.Registration} (d : Prepared p reg)
    (w : Witness) (c : Tape) (n : Nonce) (y : Space)
    {get : Packet.Coefficients} {bs : Bytes} {claim : Packet.Claim}

private def chosen := request d w (selected d w c n) y

private theorem seal_request (valid : Registered d get)
    (key : address claim = Request.address (chosen d w c n y)) :
    Seals (installed d) claim.body.payload (Request.auxiliary (chosen d w c n y)) := by
  let t := selected d w c n
  let a := spec d
  let e := blind a w + crossTerm a (secret w) t y
  let tb := rebuildTables (Prepared.rel d) (installed d) (Prepared.res d) (Prepared.pad d)
    (decodedLift t y) y.2 e (Prepared.square d)
  change address claim = prefixAt (Prepared.front d) tb.1 t.1 at key
  rw [claim_address] at key
  obtain ⟨front,tail⟩ := addr_eq.mp key
  have hp : claim.body.payload.pads = (Prepared.front d).2.1 :=
    congrArg (fun f : Front => f.2.1) front
  have hres : Setup.residual (installed d) =
      words (compress (Setup.res (installed d)) (Prepared.res d)) :=
    congrArg words (Registered.residual valid)
  have hfirst := (unique.mp tail).1
  dsimp only [tb] at hfirst
  delta rebuildTables at hfirst
  exact (authenticated (installed d) (Prepared.res d) (Prepared.pad d) _ claim.body.payload
    hres ((congrArg Prod.snd hp).trans (Registered.pads valid)) hfirst).1

private theorem packet_bound (valid : Registered d get) (hon : Honest (spec d) w)
    (pow : (raw (received d w c n)).1 = false)
    (hit : sample w c (selected d w c n) = some y) (hy : y ∈ cap (selected d w c n))
    (done : Opening.Completion) (encoded : packet reg (chosen d w c n y) done = some bs)
    (parsed : Packet.prepare reg get bs = some claim) :
    let a := sent (spec d) w c.1
    let state := append n.val (append ((word.vector 32).encode a) (Started.state (Prepared.initial d)))
    address claim = asked d w c n ∧
    claim.rows = Prepared.rel d ∧
    BoundPrefix p reg claim (loaded d a n) ∧
    setupOf p (loaded d a n) = installed d ∧
    Seals (installed d) claim.body.payload (Request.auxiliary (chosen d w c n y)) ∧
    candidate claim.body.payload.sigma.first claim.body.payload.sigma.attempt =
      (List.ofFn fun i => wordBytes 8 (a i).val).flatten ++ n.val ∧
    (start p reg (address claim)).bind sampled = some (received d w c n,(squeezeWords 3 state).2) ∧
    liftCheck (received d w c n) claim.body.payload.sigma.lift = true ∧
    verifierLift (received d w c n) claim.body.payload = decodedLift (selected d w c n) y := by
  obtain ⟨key,encodedLift⟩ := address_of_packet (c := claim) _ done encoded
    ((Packet.prepare_iff ..).mp parsed).1
  obtain ⟨eq,_,replay,check⟩ := replays d w c n hon y pow hit hy
  have same := key.trans eq
  obtain ⟨base,setup,rows,first,nonce,_⟩ := pinned d valid parsed (sent (spec d) w c.1) n same
  refine ⟨same,rows,base,setup,seal_request d w c n y valid key,?_,?_,?_,?_⟩
  · rw [first,nonce]
    exact (layout _ _).1
  · rw [key]
    exact replay
  · rw [encodedLift]
    exact check
  · delta verifierLift
    rw [encodedLift]
    rfl

end
end Whiteout.StepPacket
