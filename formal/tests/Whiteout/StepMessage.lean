import tests.Whiteout.StepResponse

/-! # Reconstruction of all compressed first message words for an honest create -/

namespace Whiteout.StepMessage
open ProtogaLattice.Exec ProtogaLattice.Exec.IVC.Lane CompressedArgument
open ProtogaLattice.Compression.Lib ProtogaLattice.Math Whiteout.Native Whiteout.FiatShamir
attribute [local instance] Circuit.fact_nonSquare_v1 baseModule
noncomputable section

run_cmd do
  for m in [`StepChart,`StepSpin,`StepGram,`StepResponse,`StepCap,`PrivateInput,`PrivateSigma,
      `LawPad,`LawNonce,`CoinTape] do
    let ns := Lean.mkPrivateNameCore (`tests.Whiteout ++ m) (`Whiteout ++ m)
    Lean.Elab.Command.modifyScope fun s => { s with openDecls := .simple ns [] :: s.openDecls }

run_cmd do
  let ns := Lean.mkPrivateNameCore `tests.Whiteout.Authentication `Whiteout.Auth
  Lean.Elab.Command.modifyScope fun s => { s with openDecls := .simple ns [] :: s.openDecls }
run_cmd do
  let ns := Lean.mkPrivateNameCore `tests.Whiteout.StepSpin `Whiteout.StepSpin
  Lean.Elab.Command.modifyScope fun s =>
    { s with openDecls := .explicit `toNative (ns ++ `pack) :: s.openDecls }

private structure Statement where
  setup : Setup
  rel : Residual.Relation E
  residual : Raw
  pad : Raw
  square : ExtRing

private def native (a : Statement) := system a.setup a.residual a.pad
private def quad (a : Statement) := compiled (n := slices) a.rel (Setup.stages a.setup) (Setup.rho a.setup)
private def secret (w : Witness) := toNative (Witness.s w)
private def masked (w : Witness) (x : Space) := toNative (mask (Witness.s w) x)
private def commit (a : Statement) (w : Witness) (x : Space) :=
  (native a).commit a.rel (Setup.stages a.setup) (Setup.rho a.setup) (secret w) (masked w x)
private def sent (a : Statement) (w : Witness) (x : Space) :=
  payload a.setup (commit a w x)

private def rebuilt (a : Statement) (t : Ticket) (x : Space) (e : ExtRing) :=
  (rebuildTables a.rel a.setup a.residual a.pad (challenge t x) x.2 e a.square).1

private def crossTerm (a : Statement) (s : Vec slices) (t : Ticket) (x : Space) :=
  let y := vector x.2 - challenge t x • s
  quad a (1,s) (0,y) + quad a (0,y) (1,s)

private structure Honest (a : Statement) (w : Witness) : Prop where
  aligned : Aligned a.rel
  decoded : Decoded a.rel (Setup.stages a.setup) (secret w)
  image : Setup.matrix a.setup (secret w) = targetImage a.residual a.pad
  square : quad a (1,secret w) (1,secret w) = a.square

private def blind (a : Statement) (w : Witness) := Setup.blind a.setup (secret w)

private theorem native_vector (z : Payloads) : toNative z = vector z := by
  delta vector
  apply pack_response
  intro i
  rw [dite_eq_left i.isLt]

private theorem rebuild_eq (a : Statement) (w : Witness) (hon : Honest a w) (x y : Space)
    (t : Ticket) (resp : toNative y.2 = masked w x + challenge t y • secret w) :
    rebuilt a t y (blind a w + crossTerm a (secret w) t y) = sent a w x := by
  have eq : vector y.2 = masked w x + challenge t y • secret w :=
    (native_vector _).symm.trans resp
  have mix : (commit a w x).e1 = blind a w + crossTerm a (secret w) t y :=
    mixed (native a) a.rel (Setup.stages a.setup) (Setup.rho a.setup)
      (secret w) (masked w x) (vector y.2) (challenge t y) (blind a w) rfl eq
  have square : (commit a w x).e2 = a.square := hon.square
  have e := honest_tables a.rel a.setup a.residual a.pad (secret w) (masked w x)
    (challenge t y) y.2 hon.aligned hon.decoded hon.image eq
  delta rebuilt
  rw [← mix,← square]
  exact congrArg Prod.fst e

private theorem accepted_eq (a : Statement) (w : Witness) (hon : Honest a w)
    (c : Tape) (t : Ticket) (y : Space) (hit : sample w c t = some y) (mem : y ∈ cap t) :
    rebuilt a t y (blind a w + crossTerm a (secret w) t y) = sent a w c.1 :=
  rebuild_eq a w hon _ _ _ (native_path w c t y hit mem)

end
end Whiteout.StepMessage
