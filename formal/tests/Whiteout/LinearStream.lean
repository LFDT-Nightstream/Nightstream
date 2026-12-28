import tests.Whiteout.LinearEvaluation

/-! # The tiled verifier against dense forward columns from the same coefficient stream -/

namespace Whiteout.LinearStream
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
  let ns := Lean.mkPrivateNameCore `tests.Whiteout.LinearMatrix `Whiteout.LinearMatrix
  Lean.Elab.Command.modifyScope fun s => { s with openDecls := .simple ns [] :: s.openDecls }

run_cmd do
  let ns := Lean.mkPrivateNameCore `tests.Whiteout.LinearEvaluation `Whiteout.LinearEvaluation
  Lean.Elab.Command.modifyScope fun s => { s with openDecls := .simple ns [] :: s.openDecls }

private theorem emit_add {n : ℕ} (stream : Stream) (rs : Fin n → Rect) (v w : Column) (i : ℕ) :
    emitRows stream rs (v+w) i = emitRows stream rs v i + emitRows stream rs w i := by
  simp only [emitRows,applyRect,Pi.add_apply,add_mul,Finset.sum_add_distrib]

private theorem encode_add (a b : Vec slices) : encodeZ (a+b) = encodeZ a + encodeZ b := by
  funext i
  simp only [encodeZ,asColumn,digit_add,Pi.add_apply]
  split <;> simp

private theorem aux_add (a b : InputAux) :
    asColumn (padAux (a+b)) = asColumn (padAux a) + asColumn (padAux b) := by
  funext i
  simp only [asColumn,padAux,Pi.add_apply]
  split <;> simp

private theorem outer_add (z w : Vec slices) (i : ℕ) :
    outer (z+w) i = outer z i + outer w i := by
  unfold outer
  split <;> simp only [digit_add,map_add,mul_add,Finset.sum_add_distrib,add_zero]

private theorem localZ_add (x : Instance) (a b : Vec slices) (i : ℕ) :
    localZ x (a+b) i = localZ x a i + localZ x b i := by
  unfold localZ
  split_ifs <;> simp only [outer_add,variablePart_add,term_add,mul_add,ev_add,neg_add,add_zero]

private theorem chain_add {n : ℕ} (k : ChainKey n) (a b : InputAux) (start i : ℕ) :
    chainMatrix k (chainBits (a+b) start n) i =
      chainMatrix k (chainBits a start n) i + chainMatrix k (chainBits b start n) i := by
  unfold chainMatrix
  split_ifs <;> simp only [chainBits,planes_add,map_add,Pi.add_apply,add_zero]

private theorem aux_setup_add (s : Setup) (a b : InputAux) (i : ℕ) :
    keysAux s (a+b) i = keysAux s a i + keysAux s b i := by
  unfold keysAux
  split_ifs <;> simp only [add_zero,firstBits,planes_add,map_add,Pi.add_apply,resBits,
    padBits,fmBits,chain_add]

private theorem localAux_add (x : Instance) (a b : InputAux) (i : ℕ) :
    localAux x (unpack (a+b)) i = localAux x (unpack a) i + localAux x (unpack b) i := by
  have h := prescribed_add x 0 0 a b i
  simp only [add_zero,split_rows,z_origin,zero_add,aux_setup_add] at h
  rw [add_add_add_comm (keysAux _ a i)] at h
  exact add_left_cancel h

private def streamZ (stream : Stream) (x : Instance) (z : Vec slices) : Column :=
  fun i => emitRows stream (zRect (Instance.a x)) (encodeZ z) i + localZ x z i

private def streamAux (stream : Stream) (x : Instance) (u : InputAux) : Column :=
  fun i => emitRows stream auxRect (asColumn (padAux u)) i + localAux x (unpack u) i

private def streamDense (stream : Stream) (x : Instance) (eta : Chunk 15) (p q : Chunk 21) :=
  (mle (List.ofFn p) (fun j => mle (List.ofFn eta) (streamZ stream x (zBasis j))),
   mle (List.ofFn q) (fun j => mle (List.ofFn eta) (streamAux stream x (auxBasis j))))

private theorem streamZ_eq (stream : Stream) (x : Instance) (eta : Chunk 15) (p : Chunk 21) :
    mle (List.ofFn p) (fun j => mle (List.ofFn eta) (streamZ stream x (zBasis j))) =
      weighted eta (fun k => streamZ stream x (zPoint (List.ofFn p) k)) := by
  refine expand zBasis (streamZ stream x) ?_ p _ (z_sum _) (List.ofFn eta)
  intro z z' i
  simp only [streamZ,encode_add,emit_add,localZ_add]
  exact add_add_add_comm ..

private theorem streamAux_eq (stream : Stream) (x : Instance) (eta : Chunk 15) (q : Chunk 21) :
    mle (List.ofFn q) (fun j => mle (List.ofFn eta) (streamAux stream x (auxBasis j))) =
      weighted eta (fun k => streamAux stream x (auxPoint (List.ofFn q) k)) := by
  refine expand auxBasis (streamAux stream x) ?_ q _ (aux_sum _) (List.ofFn eta)
  intro u u' i
  simp only [streamAux,aux_add,emit_add,localAux_add]
  exact add_add_add_comm ..

private theorem scanned_dense (stream : Stream) (x : Instance) (eta : Chunk 15) (p q : Chunk 21) :
    scanned x eta p q stream = streamDense stream x eta p q := by
  rw [scanned,scanPair_eq,nonMatrix_eq,streamDense,streamZ_eq,streamAux_eq]
  unfold direct weighted contract streamZ streamAux
  apply Prod.ext <;> simp only [mle_add,Prod.fst_add,Prod.snd_add,mul_add,Finset.sum_add_distrib]

private theorem stream_matches (stream : Stream) (x : Instance) (eta : Chunk 15) (p q : Chunk 21)
    (key : Realizes (Instance.setup x) stream) :
    streamDense stream x eta p q = dense x eta p q := by
  have z (v : Vec slices) : streamZ stream x v = prescribed x v 0 := by
    funext i
    rw [streamZ,split_rows,aux_origin,add_zero,Realizes.z key x rfl]
  have u (v : InputAux) : streamAux stream x v = prescribed x 0 v := by
    funext i
    rw [streamAux,split_rows,z_origin,zero_add,Realizes.aux key]
  simp only [streamDense,z,u]
  rfl

private theorem stream_error (stream : Stream) (x : Instance) (eta : Chunk 15)
    (p q : Chunk 21) (answers : E × E) :
    optimized x eta p q (some answers) - streamDense stream x eta p q =
      answers - scanPair stream (Instance.a x) eta (List.ofFn p) (List.ofFn q) := by
  rw [← scanned_dense,scanned,optimized]
  exact add_sub_add_right_eq_sub ..

private theorem stream_answers_iff (stream : Stream) (x : Instance) (eta : Chunk 15)
    (p q : Chunk 21) (answers : E × E) :
    optimized x eta p q (some answers) = streamDense stream x eta p q ↔
      answers = scanPair stream (Instance.a x) eta (List.ofFn p) (List.ofFn q) := by
  rw [← sub_eq_zero,stream_error,sub_eq_zero]

end
end Whiteout.LinearStream
