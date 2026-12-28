import tests.Whiteout.StepPacket
import tests.Whiteout.StepSearch
import tests.Whiteout.StepCheck

/-! # A successful filtered response fixes the decoded query and native equation -/

namespace Whiteout.StepEnd
open ProtogaLattice.Exec ProtogaLattice.Exec.IVC.Lane CompressedArgument
open ProtogaLattice.Compression.Lib ProtogaLattice.Math Whiteout.Native Whiteout.FiatShamir
attribute [local instance] Circuit.fact_nonSquare_v1 baseModule
noncomputable section

run_cmd do
  for m in [`StepSearch,`StepPacket,`StepCheck,`StepNorm,`StepSpin,`StepChart,`StepGram,
      `StepResponse,`StepMessage,`StepCap,`StepAccess,`StepBytes,`PrivateInput,`LawNonce,
      `BindingPrefix,`BindingReplay,`BindingLift,`BindingSponge,`CoinTape,`StepIssue,
      `StepLoad,`StepFrame] do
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

run_cmd do
  let ns := Lean.mkPrivateNameCore `tests.Whiteout.StepSpin `Whiteout.StepSpin
  Lean.Elab.Command.modifyScope fun s =>
    { s with openDecls := .explicit `toNative (ns ++ `pack) :: s.openDecls }

variable {p : Profile} {reg : Adapter.Registration} (d : Prepared p reg)
    (w : Witness) (c : Tape) (n : Nonce) (y : Space)
    {get : Packet.Coefficients} {bs : Bytes} {claim : Packet.Claim}

private theorem correspondence (valid : Registered d get) (hon : Honest (spec d) w)
    (ns : List.Vector Nonce 256)
    (found : scan (probeAt d w c) ns.val = .success (selected d w c n))
    (response : filtered id w c (selected d w c n) = some y)
    (done : Opening.Completion) (encoded : packet reg (chosen d w c n y) done = some bs)
    (parsed : Packet.prepare reg get bs = some claim) :
    let a := sent (spec d) w c.1
    let state := append n.val (append ((word.vector 32).encode a) (Started.state (Prepared.initial d)))
    let t := selected d w c n
    let e := blind (spec d) w + crossTerm (spec d) (secret w) t y
    let f := rebuilt (spec d) t y e
    (∃ before after, ns.val = before ++ n :: after ∧ ∀ j ∈ before, (raw (received d w c j)).1 = true) ∧
    (raw (received d w c n)).1 = false ∧
    candidate f n = candidate a n ∧ (candidate f n).length = 288 ∧
    toNative y.2 = toNative (mask (Witness.s w) c.1) +
      verifierLift (received d w c n) claim.body.payload • toNative (Witness.s w) ∧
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
  obtain ⟨pow,earliest⟩ := selected_probe d w c ns n found
  obtain ⟨hit,keep⟩ := kept id w c _ y response
  have hy := (accepted_iff _ _ _ _ hit).mp keep
  have h := packet_bound d w c n y valid hon pow hit hy done encoded parsed
  have e := bytes d w c hon (selected d w c n) y hit hy
  refine ⟨earliest,pow,e.1,e.2,?_,h⟩
  rw [h.2.2.2.2.2.2.2.2]
  exact native_path w c _ y hit hy

end
end Whiteout.StepEnd
