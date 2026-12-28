import tests.Whiteout.StepBinding

/-! # From a passing Rust work probe to the completion request and its replay state -/

namespace Whiteout.StepIssue
open ProtogaLattice.Exec ProtogaLattice.Exec.IVC.Lane CompressedArgument
open ProtogaLattice.Compression.Lib ProtogaLattice.Math Whiteout.Native Whiteout.FiatShamir
attribute [local instance] Circuit.fact_nonSquare_v1 baseModule
noncomputable section

run_cmd do
  for m in [`StepChart,`StepGram,`StepResponse,`StepMessage,`StepCap,`StepAccess,`StepBytes,
      `PrivateInput,`LawNonce,`BindingPrefix,`BindingReplay,`BindingLift,`BindingSponge,
      `CoinTape] do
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

private structure Prepared (p : Profile) (reg : Adapter.Registration) where
  front : Front
  initial : Started
  setup : ready p reg front = some initial
  rel : Residual.Relation E
  res : Raw
  pad : Raw
  square : ExtRing

variable {p : Profile} {reg : Adapter.Registration} (d : Prepared p reg)
    (w : Witness) (c : Tape) (n : Nonce)

private def spec := Statement.mk (setupOf p d.initial) d.rel d.res d.pad d.square
private def asked := prefixAt d.front (sent (spec d) w c.1) n
private def received := actualOracle p reg (some (asked d w c n))
private def selected : Ticket := (n,(raw (received d w c n)).2)

private theorem actual_ticket (pow : (raw (received d w c n)).1 = false) :
    respond (selected d w c n) = received d w c n := by
  apply (OracleLabel.fromBytes_bijective.comp OracleLabel.ofOctets_bijective).injective
  change raw (respond (selected d w c n)) = raw (received d w c n)
  rw [passing_reply]
  exact Prod.ext pow.symm rfl

private def request (t : Ticket) (y : Space) : Request :=
  let a := spec d
  let e := blind a w + crossTerm a (secret w) t y
  let tb := rebuildTables d.rel (setupOf p d.initial) d.res d.pad (decodedLift t y) y.2 e d.square
  Request.mk (prefixAt d.front tb.1 t.1) (packed y) y.2 tb.2.1 tb.2.2

private theorem agreed (ok : Honest (spec d) w) (t : Ticket) (y : Space)
    (hit : sample w c t = some y) (hy : y ∈ cap t) :
    Request.address (request d w t y) = asked d w c t.1 :=
  congrArg (fun f => prefixAt d.front f t.1) (accepted_eq _ w ok c t y hit hy)

private theorem bytes (ok : Honest (spec d) w) (t : Ticket) (y : Space)
    (hit : sample w c t = some y) (hy : y ∈ cap t) :
    let e := blind (spec d) w + crossTerm (spec d) (secret w) t y
    let f := rebuilt (spec d) t y e
    candidate f t.1 = candidate (sent (spec d) w c.1) t.1 ∧ (candidate f t.1).length = 288 :=
  ⟨unique.mpr ⟨accepted_eq _ w ok c t y hit hy,rfl⟩,(layout _ _).2⟩

private theorem replays (ok : Honest (spec d) w) (y : Space)
    (pow : (raw (received d w c n)).1 = false)
    (hit : sample w c (selected d w c n) = some y) (hy : y ∈ cap (selected d w c n)) :
    let q := request d w (selected d w c n) y
    let s := append n.val (append ((word.vector 32).encode (sent (spec d) w c.1)) (Started.state d.initial))
    Request.address q = asked d w c n ∧
      received d w c n = tape s ∧
      (start p reg (Request.address q)).bind sampled =
        some (received d w c n,(squeezeWords 3 s).2) ∧
      liftCheck (received d w c n) (Request.lift q) = true := by
  have eq : Request.address (request d w (selected d w c n) y) = asked d w c n :=
    agreed d w c ok _ _ hit hy
  have pass := query d.setup (sent (spec d) w c.1) n
  have keep := (accepted hy).2
  rw [actual_ticket d w c n pow] at keep
  refine ⟨eq,pass.1,?_,keep⟩
  rw [eq]
  exact pass.2.trans (congrArg (fun r => some (r,_)) pass.1.symm)

end
end Whiteout.StepIssue
