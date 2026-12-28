import tests.Whiteout.RefDirect

/-! # From packed fields and sampled salts to a complete reference and honest statement -/

namespace Whiteout.RefEntry
open ProtogaLattice.Exec ProtogaLattice.Exec.IVC.Lane CompressedArgument
open ProtogaLattice.Compression.Lib ProtogaLattice.Math Whiteout.Native
attribute [local instance] Circuit.fact_nonSquare_v1 baseModule
local notation "Q" => ProtogaLattice.Params.v1Modulus
noncomputable section

run_cmd do
  for m in [`RefCPU,`RefChain,`RefApp,`RefProduce,`BindingMasked,`SetupLayout,`SetupWeights,`RefRes,
      `SaltUnit,`LinearMatrix,`SaltDigits,`RefDirect,`RefPadScatter,`RefWitness,`StepMessage,
      `RefResHash,`LawGeometry,`RefPad,`LawPad,`SaltKey] do
    let ns := Lean.mkPrivateNameCore (`tests.Whiteout ++ m) (`Whiteout ++ m)
    Lean.Elab.Command.modifyScope fun s => { s with openDecls := .simple ns [] :: s.openDecls }

run_cmd do
  let ns := Lean.mkPrivateNameCore `tests.Whiteout.RefPadScatter `Whiteout.RefPadScatter
  Lean.Elab.Command.modifyScope fun s =>
    { s with openDecls := .explicit `scatter (ns ++ `pack) ::
      .explicit `restore (ns ++ `unpack) :: s.openDecls }

run_cmd do
  let ns := Lean.mkPrivateNameCore `tests.Whiteout.RefWitness `Whiteout.RefWitness
  Lean.Elab.Command.modifyScope fun s =>
    { s with openDecls := .explicit `constantZero (ns ++ `complete) :: s.openDecls }

open CompressedPrefix (Field)
variable (st : Stream) (c : Call) (p : Sessions) (d : Context)
    (matrix : Array Field) (r : Randomness) (m : Message) (s : Coins)

private theorem success (e : Entry) (ok : submit st c p d matrix r m s = some e) :
    Base st e (headAt st p r) m ∧
    Honest (statement st e (splitPad (image st m s)).1) (witness (headAt st p r) m s) ∧
    Entry.res e = residualShift st (Sessions.cut p) + residualHash (residualKey st) r ∧
    ct (Entry.square e) = 0 := by
  have h := every st c p d matrix r m s e ok
  obtain ⟨w,hw⟩ := emitted st c p d matrix r m s e ok
  exact ⟨h,issued st c (assign p w) d r m s e hw _ rfl,
    scheduled st c (assign p w) d r m s e hw,constantZero st c (assign p w) d r m s e hw⟩

private theorem packed_create (fields : Fin 816 → E) (mask : Fin 63 → E)
    (e : Entry) (ok : submit st c p d matrix r (scatter fields mask) s = some e) :
    let a := headAt st p r
    let q := scatter fields mask
    slots q = fields ∧ (∀ t : Fin 63, packedValue 99 24 (nativeVec a q middle) t.succ = mask t) ∧
    Base st e a q ∧ Honest (statement st e (splitPad (image st q s)).1) (witness a q s) ∧
    Entry.res e = residualShift st (Sessions.cut p) + residualHash (residualKey st) r ∧
    ct (Entry.square e) = 0 :=
  ⟨restore fields mask,read_mask (headAt st p r) fields mask,
    success st c p d matrix r (scatter fields mask) s e ok⟩

end
end Whiteout.RefEntry
