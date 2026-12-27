import tests.Whiteout.LinearTensor

/-! # Separating the eight gadget planes from the shared matrix rows -/

namespace Whiteout.LinearRows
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

private abbrev InputAux := Fin 1666944 → B

private structure Decomposed where
  message : Words 22144
  quotient : Words 126
  res1 : Words 1280
  res2 : Words 64
  pad1 : Words 1280
  pad2 : Words 64
  fm1 : Words 1024
  fm2 : Words 64

private def unpack (u : InputAux) : Decomposed :=
  ⟨gadget (firstBits u),gadget (planes u 1417216 126),
    gadget (ChainBits.low (resBits u)),gadget (ChainBits.high (resBits u)),
    gadget (ChainBits.low (padBits u)),gadget (ChainBits.high (padBits u)),
    gadget (ChainBits.low (fmBits u)),gadget (ChainBits.high (fmBits u))⟩

private def message (w : Decomposed) : First (Vec 340) :=
  ⟨readImage (fun i => w.message ⟨i.val,by omega⟩),readRing w.message 21760 (by decide),
    readRing w.message 21888 (by decide),readRing w.message 22016 (by decide)⟩

private def quotient (w : Decomposed) (k : Fin 63) : E :=
  readExt w.quotient (2*k.val) (by omega)

private def compressed (w : Decomposed) : Vec 340 :=
  readImage fun i =>
    if i.val < 19200 then 0
    else if h : i.val < 20480 then w.res1 ⟨i.val-19200,by omega⟩
    else w.pad1 ⟨i.val-20480,by omega⟩

private def chainMatrix {n : ℕ} (key : ChainKey n) (v : ChainBits n) (j : ℕ) : E :=
  if h : j < 64 then algebraMap B E (ChainKey.k1 key (ChainBits.low v) ⟨j,h⟩)
  else if h : j < 96 then algebraMap B E (ChainKey.k2 key (ChainBits.high v) ⟨j-64,by omega⟩)
  else 0

private def secondPlane (w : Words 64) (j : ℕ) : E :=
  if h : j < 64 then -algebraMap B E (w ⟨j,h⟩) else 0

private theorem chain_split {n : ℕ} (key : ChainKey n) (v : ChainBits n) (j : ℕ) :
    chainRow key v j = chainMatrix key v j + secondPlane (gadget (ChainBits.high v)) j := by
  unfold chainRow chainMatrix secondPlane
  split_ifs <;> simp [sub_eq_add_neg]

private def keysAux (s : Setup) (u : InputAux) (i : ℕ) : E :=
  if i ≤ 21760 then 0
  else if h : i < 22785 then algebraMap B E (Setup.commit s (firstBits u) ⟨i-21761,by omega⟩)
  else if i < 22881 then chainMatrix (Setup.res s) (resBits u) (i-22785)
  else if i < 22977 then chainMatrix (Setup.pad s) (padBits u) (i-22881)
  else if i < 23073 then chainMatrix (Setup.fm s) (fmBits u) (i-22977)
  else 0

private def localAux (x : Instance) (w : Decomposed) (i : ℕ) : E :=
  if i < 21760 then -algebraMap B E
    (digit ((message w).image + Instance.c x • compressed w) i)
  else if i = 21760 then ct (message w).e2
  else if h : i < 22785 then -algebraMap B E (w.fm1 ⟨i-21761,by omega⟩)
  else if i < 22881 then secondPlane w.res2 (i-22785)
  else if i < 22977 then secondPlane w.pad2 (i-22881)
  else if i < 23073 then secondPlane w.fm2 (i-22977)
  else if i = 23073 then
    ev (Instance.a x) (evaluate (message w) (Instance.c x)) +
      ((Instance.a x)^64+1)*thetaEval (Instance.a x) (quotient w)
  else 0

private def outer (z : Vec slices) (i : ℕ) : E :=
  if i < 19200 then ∑ h ∈ Finset.range 16,
    (16:E)^h * algebraMap B E (digit z (983040 + (i / 256 * 16 + h)*256 + i%256))
  else 0

private def keysZ (x : Instance) (z : Vec slices) (i : ℕ) : E :=
  if i < 21760 then algebraMap B E (digit (Setup.matrix (Instance.setup x) z) i) + outer z i
  else if i = 23073 then -ev (Instance.a x) (Setup.blind (Instance.setup x) z)
  else 0

private def localZ (x : Instance) (z : Vec slices) (i : ℕ) : E :=
  if i < 21760 then -outer z i
  else if i = 23073 then -ev (Instance.a x) (baseMap (Instance.c x) * lin x (0,z))
  else if i = 23074 then variablePart x z (left x)
  else if i = 23075 then variablePart x z (right x)
  else 0

private theorem split_rows (x : Instance) (z : Vec slices) (u : InputAux) (i : ℕ) :
    prescribed x z u i = (keysZ x z i + localZ x z i) +
      (keysAux (Instance.setup x) u i + localAux x (unpack u) i) := by
  unfold prescribed keysZ localZ keysAux localAux
  split_ifs <;> try omega
  · rw [map_sub,add_neg_cancel_right,zero_add,← sub_eq_add_neg]
    rfl
  · simp only [zero_add]
    rfl
  · rw [map_sub,zero_add,zero_add,← sub_eq_add_neg]
    rfl
  · rw [zero_add,zero_add,chain_split]
    rfl
  · rw [zero_add,zero_add,chain_split]
    rfl
  · rw [zero_add,zero_add,chain_split]
    rfl
  · rw [liftRow_eq,ev_sub,ev_sub,zero_add]
    change ev _ (evaluate (first u) _) - _ - _ + _ =
      _ + (ev _ (evaluate (first u) _) + _ * thetaEval _ (theta u))
    abel
  all_goals simp

private theorem z_origin (x : Instance) (i : ℕ) : keysZ x 0 i + localZ x 0 i = 0 := by
  have e : ev (Instance.a x) 0 = 0 := by
    simpa using ev_add (Instance.a x) 0 0
  have v (f : ℕ → Term slices) : variablePart x 0 f = 0 := by
    simpa using variablePart_add x 0 0 f
  have d : digit (0 : Vec 340) i = 0 := by simpa using digit_add (0 : Vec 340) 0 i
  have l : lin x (0,0) = 0 := by simpa using term_add (lin x) 0 0
  unfold keysZ localZ
  split_ifs <;> try omega
  all_goals simp only [map_zero,e,v,d,l,mul_zero,zero_add,neg_zero,add_neg_cancel]

private theorem aux_origin (x : Instance) (i : ℕ) :
    keysAux (Instance.setup x) 0 i + localAux x (unpack 0) i = 0 := by
  have h : prescribed x 0 0 i = 0 := by simpa using prescribed_add x 0 0 0 0 i
  rw [split_rows,z_origin,zero_add] at h
  exact h

private def weighted (eta : Chunk 15) (rows : Fin 2 → Column) :=
  contract (fun k => mle (List.ofFn eta) (rows k))

private def shared (x : Instance) (eta : Chunk 15) (p q : List E) :=
  (weighted eta (fun k => keysZ x (zPoint p k)),
   weighted eta (fun k => keysAux (Instance.setup x) (auxPoint q k)))

private def direct (x : Instance) (eta : Chunk 15) (p q : List E) :=
  (weighted eta (fun k => localZ x (zPoint p k)),
   weighted eta (fun k => localAux x (unpack (auxPoint q k))))

private theorem split_dense (x : Instance) (eta : Chunk 15) (rz ra : Chunk 21) :
    dense x eta rz ra =
      shared x eta (List.ofFn rz) (List.ofFn ra) + direct x eta (List.ofFn rz) (List.ofFn ra) := by
  rw [dense_eq]
  have z (v : Vec slices) : prescribed x v 0 = fun i => keysZ x v i + localZ x v i := by
    funext i
    rw [split_rows,aux_origin,add_zero]
  have u (v : InputAux) : prescribed x 0 v =
      fun i => keysAux (Instance.setup x) v i + localAux x (unpack v) i := by
    funext i
    rw [split_rows,z_origin,zero_add]
  apply Prod.ext <;> simp only [z,u,mle_add,shared,direct,weighted,contract,Prod.fst_add,
    Prod.snd_add,mul_add,Finset.sum_add_distrib]

end
end Whiteout.LinearRows
