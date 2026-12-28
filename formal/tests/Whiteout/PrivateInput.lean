import tests.Whiteout.PrivateAux
import tests.Whiteout.PrivateSigma

/-! # Compression witnesses and tables supplied to the joint opening -/

namespace Whiteout.PrivateInput
open ProtogaLattice.Exec ProtogaLattice.Exec.IVC.Lane CompressedArgument
open ProtogaLattice.Compression.Lib ProtogaLattice.Math Whiteout.Native Whiteout.FiatShamir
attribute [local instance] Circuit.fact_nonSquare_v1 baseModule
noncomputable section

run_cmd do
  for (m,n) in [(`Authentication,`Auth),(`PrivateAux,`PrivateAux),(`PrivateSigma,`PrivateSigma)] do
    let ns := Lean.mkPrivateNameCore (`tests.Whiteout ++ m) (`Whiteout ++ n)
    Lean.Elab.Command.modifyScope fun s => { s with openDecls := .simple ns [] :: s.openDecls }

private abbrev Digest := Fin 32 → CompressedPrefix.Field
private abbrev Signed := Fin 1410304 → ℤ
private abbrev Raw := Words 1280

private def digits {n : ℕ} (k : ChainKey n) (x : Words n) : ChainBits n :=
  ChainBits.mk (encode x) (encode (ChainKey.k1 k (encode x)))

private def compress {n : ℕ} (k : ChainKey n) (x : Words n) : Digest :=
  fun i => ⟨(ChainKey.k2 k (ChainBits.high (digits k x)) i).val,ZMod.val_lt _⟩

private theorem sealed {n : ℕ} (k : ChainKey n) (x : Words n) :
    Satisfies k (digits k x) (words (compress k x)) := by
  delta Satisfies digits compress words
  constructor
  · exact (gadget_encode _).symm
  · funext i
    exact (ZMod.natCast_zmod_val _).symm

private def targetImage (res pad : Raw) : Vec 340 :=
  readImage fun i =>
    if i.val < 19200 then 0
    else if h : i.val < 20480 then res ⟨i.val-19200,by omega⟩
    else pad ⟨i.val-20480,by omega⟩

private def system (k : Setup) (res pad : Raw) : Native.Linear slices (Vec 340) :=
  ⟨Setup.matrix k,targetImage res pad,Setup.blind k,Setup.bounds k⟩

private def vector (z : Signed) : Vec slices :=
  responseVector fun j => if h : j < 1410304 then z ⟨j,h⟩ else 0

private def fmInput (k : Setup) (a : First (Vec 340)) :=
  Setup.commit k (encodeFirst a)

private def payload (k : Setup) (a : First (Vec 340)) :=
  compress (Setup.fm k) (fmInput k a)

private abbrev Tables := Digest × (Fin 1666944 → B) × PairValues

private def tables (k : Setup) (res pad : Raw) (v : SigmaState (Vec 340)) : Tables :=
  (payload k v.1,assemble v.1 v.2.2 (digits (Setup.res k) res) (digits (Setup.pad k) pad)
    (digits (Setup.fm k) (fmInput k v.1)),v.2.1)

private theorem authenticated (k : Setup) (res pad : Raw) (v : SigmaState (Vec 340))
    (p : Opening.Payload) (hr : Setup.residual k = words (compress (Setup.res k) res))
    (hp : p.pads.2 = compress (Setup.pad k) pad) (hf : p.sigma.first = (tables k res pad v).1) :
    let u := (tables k res pad v).2.1
    Seals k p u ∧ first u = v.1 ∧ theta u = v.2.2 ∧ target u = targetImage res pad := by
  dsimp only [tables] at hf ⊢
  refine ⟨Seals.mk ?_ ?_ ?_ ?_,first_assemble ..,theta_assemble ..,?_⟩
  · rw [hr,resBits_assemble]
    exact sealed _ _
  · rw [hp,padBits_assemble]
    exact sealed _ _
  · rw [hf,fmBits_assemble]
    exact sealed _ _
  · rw [firstBits_assemble,fmBits_assemble]
    exact (gadget_encode _).symm
  · delta target targetImage
    simp only [resBits_assemble,padBits_assemble,digits,gadget_encode]

private def rebuildTables (rel : Residual.Relation E) (k : Setup) (res pad : Raw)
    (c : ChallengeRing) (z : Signed) (e1 e2 : ExtRing) : Tables :=
  tables k res pad (completionState rel (Setup.stages k) (Setup.rho k) (system k res pad)
    c (vector z) e1 e2)

private theorem honest_tables (rel : Residual.Relation E) (k : Setup) (res pad : Raw)
    (s y : Vec slices) (c : ChallengeRing) (z : Signed) (aligned : Aligned rel)
    (valid : Decoded rel (Setup.stages k) s) (matrix : Setup.matrix k s = targetImage res pad)
    (response : vector z = y + c • s) :
    let a := (system k res pad).commit rel (Setup.stages k) (Setup.rho k) s y
    rebuildTables rel k res pad c z a.e1 a.e2 =
      tables k res pad (honestState rel (Setup.stages k) (Setup.rho k) (system k res pad) s y c) := by
  delta rebuildTables
  rw [response]
  exact congrArg (tables k res pad) (rebuild_state rel (Setup.stages k) (Setup.rho k)
    (system k res pad) aligned valid matrix y c)

end
end Whiteout.PrivateInput
