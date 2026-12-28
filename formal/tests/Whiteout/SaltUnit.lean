import tests.Whiteout.SaltSize
import tests.Whiteout.SaltRadical
import tests.Whiteout.SaltBlind
import tests.Whiteout.SaltMatrix
import tests.Whiteout.SetupProfile

/-! # Actual pad and quadratic identities for one assembled create witness -/

namespace Whiteout.SaltUnit
open ProtogaLattice.Exec ProtogaLattice.Exec.IVC.Lane CompressedArgument
open ProtogaLattice.Compression.Lib ProtogaLattice.Math Whiteout.Native
attribute [local instance] Circuit.fact_nonSquare_v1 baseModule
local notation "Q" => ProtogaLattice.Params.v1Modulus
noncomputable section

run_cmd do
  for (m,n) in [(`SaltDigits,`SaltDigits),(`SaltSize,`SaltSize),(`SaltRadical,`SaltRadical),
      (`SaltBlind,`SaltBlind),(`SaltMatrix,`SaltMatrix),(`SaltVisible,`SaltVisible),
      (`SaltKey,`SaltKey),(`StepGram,`StepGram),(`StepChart,`StepChart),(`StepMessage,`StepMessage),
      (`StepAccess,`StepAccess),(`StepSpin,`StepSpin),(`SetupZ,`SetupZ),(`LawPad,`LawPad),
      (`LawGeometry,`LawGeometry),(`LinearMatrix,`LinearMatrix),(`Authentication,`Auth),
      (`BindingPrefix,`BindingPrefix),(`SetupProfile,`SetupProfile),(`SetupAux,`SetupAux),
      (`PrivateInput,`PrivateInput)] do
    let ns := Lean.mkPrivateNameCore (`tests.Whiteout ++ m) (`Whiteout ++ n)
    Lean.Elab.Command.modifyScope fun s => { s with openDecls := .simple ns [] :: s.openDecls }

private def witness (a : Head) (m : Message) (s : Coins) : Witness :=
  Witness.mk (fun i => flat a m s i.val)
    (fun i => (digit_bound a m s i.val).trans (by decide)) (small a m s)

private theorem packed (a : Head) (m : Message) (s : Coins) :
    secret (witness a m s) = nativeVec a m s :=
  pack_response (digits := flat a m s) (fun _ => rfl)

private structure Entry where
  policy : Policy
  started : Started
  rel : Residual.Relation E
  res : Raw
  square : ExtRing

private def installAt (st : Stream) (p : Entry) : Setup :=
  let k := Keys.mk (zMatrix st) (zBlind st) (Entry.policy p)
    (resKey st) (padKey st) (fmKey st) (auxCommit st)
  let u := Entry.started p
  install k (Started.cut u) (Started.rho u) (Started.cm u)

private theorem loaded (t : Loaded) (p : Entry) :
    installAt (stream t) p = setupOf (concrete t p.policy) p.started := rfl

private def statement (st : Stream) (p : Entry) (u : Out 1280) : Statement :=
  Statement.mk (installAt st p) p.rel p.res u p.square

variable (st : Stream) (p : Entry) (a : Head) (m : Message) (s : Coins)

private theorem pad (u : Out 1280) :
    blind (statement st p u) (witness a m s) = (splitPad (image st m s)).2 := by
  delta blind
  rw [packed]
  exact blind_value st a m s

private def PublicRows (b : Statement) (w : Witness) :=
  ∀ i : Fin 340, 320 ≤ i.val →
    Setup.matrix (Statement.setup b) (secret w) i =
      targetImage (Statement.residual b) (Statement.pad b) i

private theorem public_rows :
    PublicRows (statement st p (splitPad (image st m s)).1) (witness a m s) := by
  intro i hi
  rw [packed]
  change zMatrix st (nativeVec a m s) i = targetImage p.res (splitPad (image st m s)).1 i
  apply (Nega.cf B 64).injective
  funext k
  rw [at_pad st a m s i hi k,target_pad p.res _ i hi k]

private theorem fixed (b : Statement) :
    Radical b (secret (witness a m s) - nativeVec a m middle) := by
  rw [packed]
  apply radical
  intro i hi
  rw [Pi.sub_apply,same a m s middle i hi,sub_self]

private theorem square (b : Statement) :
    quad b (1,secret (witness a m s)) (1,secret (witness a m s)) =
    quad b (1,nativeVec a m middle) (1,nativeVec a m middle) := by
  rw [packed]
  have eq : Agree (1,nativeVec a m s) (1,nativeVec a m middle) :=
    ⟨rfl,same a m s middle⟩
  delta quad
  rw [← compiled_eq,← compiled_eq]
  exact aggregate_eq eq eq _ _ _

private structure Base : Prop where
  layout : Aligned (Entry.rel p)
  decoded : Decoded (Entry.rel p) (Setup.stages (installAt st p)) (nativeVec a m middle)
  residual : ResidualOK st a m (Entry.res p)
  value : compiled (Entry.rel p) (Setup.stages (installAt st p)) (Setup.rho (installAt st p))
    (1,nativeVec a m middle) (1,nativeVec a m middle) = Entry.square p

private theorem honest (ok : Base st p a m) (u : Out 1280)
    (actual : u = (splitPad (image st m s)).1) :
    Honest (statement st p u) (witness a m s) := by
  refine Honest.mk ok.layout ?_ ?_ ?_
  · rw [packed]
    exact decoded _ _ _ _ ok.layout (same a m middle s) ok.decoded
  · rw [packed]
    exact matrix st a m s _ _ ok.residual actual
  · rw [square]
    exact ok.value

end
end Whiteout.SaltUnit
