import tests.Whiteout.LinearRows
import tests.Whiteout.Gadget

/-! # The eight bit-plane contractions in the auxiliary evaluation -/

namespace Whiteout.LinearAux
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
  let ns := Lean.mkPrivateNameCore `tests.Whiteout.Gadget `Whiteout.Gadget
  Lean.Elab.Command.modifyScope fun s => { s with openDecls := .simple ns [] :: s.openDecls }

private def readPlane (p : List E) (k : Fin 2) (start width : ℕ) : Words width :=
  fun j => Fq2.coordEquiv (word p start width j.val) k

private theorem readPlane_eq (p : List E) (k : Fin 2) (start width : ℕ)
    (fit : start + 64*width ≤ 1666944) :
    readPlane p k start width = gadget (planes (auxPoint p k) start width) := by
  funext j
  rw [readPlane,word_eq p _ _ _ j.isLt,← Fin.sum_univ_eq_sum_range,map_sum,Finset.sum_apply]
  apply Finset.sum_congr rfl
  intro b _
  have bound : start + b.val * width + j.val < 1666944 := by
    have h := Nat.mul_le_mul_right width (show b.val+1 ≤ 64 from b.isLt)
    rw [Nat.succ_mul] at h
    omega
  rw [planes,padAux,dite_eq_left bound]
  change Fq2.coordEquiv ((2:E)^b.val * _) k = (2:B)^b.val * component p k _
  rw [show (2:E)^b.val = algebraMap B E ((2:B)^b.val) by rw [map_pow,map_ofNat],
    ← Algebra.smul_def,map_smul]
  rfl

private def planesAt (p : List E) (k : Fin 2) : Decomposed :=
  Decomposed.mk (readPlane p k 0 22144) (readPlane p k 1417216 126)
    (readPlane p k 1425280 1280) (readPlane p k 1507200 64)
    (readPlane p k 1511296 1280) (readPlane p k 1593216 64)
    (readPlane p k 1597312 1024) (readPlane p k 1662848 64)

private theorem planesAt_eq (p : List E) (k : Fin 2) :
    planesAt p k = unpack (auxPoint p k) := by
  unfold planesAt
  simp only [readPlane_eq p k _ _ (by decide : 0 + 64*22144 ≤ 1666944),
    readPlane_eq p k _ _ (by decide : 1417216 + 64*126 ≤ 1666944),
    readPlane_eq p k _ _ (by decide : 1425280 + 64*1280 ≤ 1666944),
    readPlane_eq p k _ _ (by decide : 1507200 + 64*64 ≤ 1666944),
    readPlane_eq p k _ _ (by decide : 1511296 + 64*1280 ≤ 1666944),
    readPlane_eq p k _ _ (by decide : 1593216 + 64*64 ≤ 1666944),
    readPlane_eq p k _ _ (by decide : 1597312 + 64*1024 ≤ 1666944),
    readPlane_eq p k _ _ (by decide : 1662848 + 64*64 ≤ 1666944)]
  rfl

private def auxAt (x : Instance) (eta : Chunk 15) (p : List E) :=
  weighted eta (fun k => localAux x (planesAt p k))

private theorem auxAt_eq (x : Instance) (eta : Chunk 15) (p : List E) :
    auxAt x eta p = weighted eta (fun k => localAux x (unpack (auxPoint p k))) := by
  simp only [auxAt,planesAt_eq]

end
end Whiteout.LinearAux
