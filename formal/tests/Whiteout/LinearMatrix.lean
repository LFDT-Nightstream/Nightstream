import tests.Whiteout.LinearRows
import tests.Whiteout.Scan

/-! # Sliced first messages and the create setup rectangles -/

namespace Whiteout.LinearMatrix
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
  let ns := Lean.mkPrivateNameCore `tests.Whiteout.Scan `Whiteout.Scan
  Lean.Elab.Command.modifyScope fun s => { s with openDecls := .simple ns [] :: s.openDecls }

open Finset
private abbrev Stream := ℕ → ZMod Q

private structure Rect where
  d : ℕ
  sliceBits : ℕ
  rows : ℕ
  cols : ℕ
  start : ℕ
  base : ℕ
  emit : ℕ → ℕ → ℕ × E

private def address (r : Rect) (s j : ℕ) :=
  2^r.d * (2^r.sliceBits * (r.base + j / 2^r.d) + s) + j % 2^r.d

private def delta (a : ℕ × E) (t : ℕ) := if t = a.1 then a.2 else 0

private def rowValue (eta : Chunk 15) (a : ℕ × E) :=
  if a.1 < 32768 then eqAt (List.ofFn eta) a.1 * a.2 else 0

private theorem delta_eq (eta : Chunk 15) (a : ℕ × E) :
    mle (List.ofFn eta) (delta a) = rowValue eta a := by
  rw [mle_eq_cubeSum,List.length_ofFn,cubeSum_eq_sum_range]
  simp only [delta,mul_ite,mul_zero,sum_ite_eq',mem_range,rowValue]
  rfl

private def applyRect (stream : Stream) (r : Rect) (v : Column) : Column := fun t =>
  ∑ s ∈ range (2^r.sliceBits), ∑ i ∈ range (r.rows*2^r.d),
    ∑ j ∈ range (r.cols*2^r.d), v (address r s j) *
      entry r.d r.cols r.start stream i j * delta (r.emit s i) t

private def reduceRows (r : Rect) (eta : Chunk 15) (p : List E) (i : ℕ) :=
  ∑ s ∈ range (2^r.sliceBits), eqAt ((p.drop r.d).take r.sliceBits) s *
    rowValue eta (r.emit s i)

private def high (r : Rect) (p : List E) (c : ℕ) :=
  eqAt (p.drop (r.d+r.sliceBits)) (r.base+c)

private def input (r : Rect) (p : List E) (j : ℕ) :=
  eqAt (p.take r.d) (j % 2^r.d) * high r p (j / 2^r.d)

private theorem address_eq (r : Rect) (p : List E) (s j : ℕ) (hs : s < 2^r.sliceBits) :
    eqAt p (address r s j) = input r p j * eqAt ((p.drop r.d).take r.sliceBits) s := by
  rw [address,splitWeight _ _ _ _ (Nat.mod_lt _ (by positivity)),splitWeight _ _ _ _ hs,
    List.drop_drop,input,high]
  ring

private def limit (r : Rect) := 1639680 / 2^r.d

private def tiles (stream : Stream) (r : Rect) (eta : Chunk 15) (p : List E) :=
  ∑ tile ∈ range 201, tileSum (8192 / 2^r.d) (limit r) r.start (r.rows*r.cols) tile
    (ringTerm r.d r.cols r.start stream (reduceRows r eta p) (p.take r.d) (high r p))

private def Fits (r : Rect) (len : ℕ) :=
  r.d ≤ 21 ∧ r.start + r.rows*r.cols ≤ limit r ∧ limit r ≤ 201*(8192/2^r.d) ∧
    2^r.d * (2^r.sliceBits * (r.base + r.cols)) ≤ len

private theorem inside {r : Rect} {len s j : ℕ} (fits : Fits r len) (hs : s < 2^r.sliceBits)
    (hj : j < r.cols*2^r.d) : address r s j < len := by
  have a : j / 2^r.d < r.cols := (Nat.div_lt_iff_lt_mul (by positivity)).mpr hj
  have b := Nat.mul_le_mul_left (2^r.sliceBits)
    (Nat.add_le_add_left (show j / 2^r.d + 1 ≤ r.cols from a) r.base)
  rw [← Nat.add_assoc,Nat.mul_add _ _ 1,Nat.mul_one] at b
  have c := Nat.mul_le_mul_left (2^r.d)
    (show 2^r.sliceBits * (r.base + j / 2^r.d) + s + 1 ≤ 2^r.sliceBits * (r.base+r.cols) by omega)
  rw [Nat.mul_add _ _ 1,Nat.mul_one] at c
  exact lt_of_lt_of_le (Nat.add_lt_add_left (Nat.mod_lt _ (by positivity)) _) (c.trans fits.2.2.2)

private theorem tiles_eq (stream : Stream) (r : Rect) (eta : Chunk 15) (p : Chunk 21)
    (len : ℕ) (fits : Fits r len) :
    tiles stream r eta (List.ofFn p) =
      ∑ i ∈ range (r.rows*2^r.d), reduceRows r eta (List.ofFn p) i *
        ∑ j ∈ range (r.cols*2^r.d), input r (List.ofFn p) j * entry r.d r.cols r.start stream i j := by
  rw [tiles,tile_total _ _ _ _ _ _ fits.2.1 fits.2.2.1]
  have fact := fromTensors_eq r.d r.rows r.cols r.start stream (reduceRows r eta (List.ofFn p))
    (input r (List.ofFn p)) ((List.ofFn p).take r.d) (high r (List.ofFn p))
    (by simp [fits.1]) (by
      intro c _ j hj
      rw [input,Nat.mul_comm c,Nat.mul_add_mod,Nat.mod_eq_of_lt hj,
        Nat.mul_add_div (by positivity),Nat.div_eq_of_lt hj,Nat.add_zero])
  simp only [forward_eq] at fact
  exact fact

private theorem applyRect_eq (stream : Stream) (r : Rect) (eta : Chunk 15) (p : Chunk 21)
    (len : ℕ) (fits : Fits r len) (v : Fin 2 → Column)
    (hv : ∀ j, j < len → contract (fun k => v k j) = eqAt (List.ofFn p) j) :
    tiles stream r eta (List.ofFn p) = weighted eta (fun k => applyRect stream r (v k)) := by
  rw [tiles_eq stream r eta p len fits]
  unfold weighted contract applyRect
  simp only [mle_finset_sum,mle_mul_left,delta_eq,reduceRows,
    sum_mul]
  simp only [mul_sum]
  rw [sum_comm (s := univ),sum_comm (s := range (r.rows*2^r.d))]
  refine sum_congr rfl fun s hs => ?_
  rw [sum_comm (s := univ)]
  refine sum_congr rfl fun i _ => ?_
  rw [sum_comm (s := univ)]
  refine sum_congr rfl fun j hj => ?_
  have eq := hv (address r s j) (inside fits (mem_range.mp hs) (mem_range.mp hj))
  rw [address_eq r _ _ _ (mem_range.mp hs)] at eq
  simp only [← mul_assoc,← sum_mul]
  unfold contract at eq
  rw [eq]
  ring

-- akita-zk-common/src/completion/matrix.rs, visit_response_rectangles and visit_blinding_rows.
private def straight (d rows cols base startRow : ℕ) : Rect :=
  ⟨d,0,rows,cols,0,base,fun _ i => (startRow+i,1)⟩

private def zRect (a : E) (b : Fin 19) : Rect :=
  if b.val < 15 then straight 8 5 256 (b.val*256) (b.val*1280)
  else if b.val = 15 then straight 8 5 1281 3840 19200
  else if b.val = 16 then straight 8 5 388 5121 20480
  else
    let k : Fin 2 := ⟨b.val-17,by omega⟩
    ⟨8,0,1,89,1940+k.val*89,5420,fun _ i =>
      (23073,if i%4 = 0 then -(a^(i/4)*basis k) else 0)⟩

-- akita-zk-common/src/sigma/first_message.rs, adjoint_factors.
private def auxRect (b : Fin 7) : Rect :=
  if b.val = 0 then ⟨6,3,2,2768,0,0,fun s i => (21761+s*128+i,1)⟩
  else if b.val = 1 then straight 6 1 1280 22270 22785
  else if b.val = 2 then straight 5 1 128 47100 22849
  else if b.val = 3 then straight 6 1 1280 23614 22881
  else if b.val = 4 then straight 5 1 128 49788 22945
  else if b.val = 5 then straight 6 1 1024 24958 22977
  else straight 5 1 128 51964 23041

private theorem fitsZ (a : E) (b : Fin 19) : Fits (zRect a b) 1410304 := by
  unfold zRect
  split_ifs <;> unfold Fits <;> simp only [straight,limit] <;> norm_num <;> omega

private theorem fitsAux (b : Fin 7) : Fits (auxRect b) 1666944 := by
  unfold auxRect
  split_ifs <;> unfold Fits <;> decide

private def emitRows {n : ℕ} (stream : Stream) (rs : Fin n → Rect) (v : Column) : Column :=
  fun t => ∑ b, applyRect stream (rs b) v t

private def scanRows {n : ℕ} (stream : Stream) (rs : Fin n → Rect) (eta : Chunk 15) (p : List E) :=
  ∑ b, tiles stream (rs b) eta p

private theorem scanRows_eq {n : ℕ} (stream : Stream) (rs : Fin n → Rect) (eta : Chunk 15)
    (p : Chunk 21) (len : ℕ) (fits : ∀ b, Fits (rs b) len) (v : Fin 2 → Column)
    (hv : ∀ j, j < len → contract (fun k => v k j) = eqAt (List.ofFn p) j) :
    scanRows stream rs eta (List.ofFn p) = weighted eta (fun k => emitRows stream rs (v k)) := by
  unfold scanRows weighted contract emitRows
  simp only [mle_finset_sum,mul_sum]
  rw [sum_comm (f := fun k b => basis k * mle (List.ofFn eta) (applyRect stream (rs b) (v k)))]
  exact sum_congr rfl fun b _ => applyRect_eq stream (rs b) eta p len (fits b) v hv

private theorem z_digits (p : List E) (k : Fin 2) (j : ℕ) (h : j < 1410304) :
    encodeZ (zPoint p k) j = algebraMap (ZMod Q) E (component p k j) := by
  have valid : sliceIndex j < slices := by unfold sliceIndex slices; omega
  have back : physical ⟨sliceIndex j,valid⟩ (coordinate j) = j := by
    unfold physical Cut.position coordinate sliceIndex
    dsimp
    omega
  unfold encodeZ asColumn
  dsimp only
  rw [ite_eq_left h,digit,dite_eq_left valid,zPoint,LinearEquiv.apply_symm_apply,back]

private theorem z_digits_eq (p : List E) (j : ℕ) (h : j < 1410304) :
    contract (fun k => encodeZ (zPoint p k) j) = eqAt p j := by
  simp only [contract,z_digits _ _ _ h,component,restore]

private theorem aux_digits_eq (p : List E) (j : ℕ) (h : j < 1666944) :
    contract (fun k => asColumn (padAux (auxPoint p k)) j) = eqAt p j := by
  simp only [contract,asColumn,padAux,dite_eq_left h,auxPoint,component,restore]

private def scanPair (stream : Stream) (a : E) (eta : Chunk 15) (p q : List E) :=
  (scanRows stream (zRect a) eta p,scanRows stream auxRect eta q)

private theorem scanPair_eq (stream : Stream) (a : E) (eta : Chunk 15) (p q : Chunk 21) :
    scanPair stream a eta (List.ofFn p) (List.ofFn q) =
    (weighted eta (fun k => emitRows stream (zRect a) (encodeZ (zPoint (List.ofFn p) k))),
     weighted eta (fun k => emitRows stream auxRect (asColumn (padAux (auxPoint (List.ofFn q) k))))) := by
  exact Prod.ext
    (scanRows_eq stream (zRect a) eta p _ (fitsZ a)
      (fun k => encodeZ (zPoint (List.ofFn p) k)) (z_digits_eq _))
    (scanRows_eq stream auxRect eta q _ fitsAux
      (fun k => asColumn (padAux (auxPoint (List.ofFn q) k))) (aux_digits_eq _))

private structure Realizes (s : Setup) (stream : Stream) : Prop where
  z : ∀ (x : Instance), Instance.setup x = s → ∀ z,
    keysZ x z = emitRows stream (zRect (Instance.a x)) (encodeZ z)
  aux : ∀ u, keysAux s u = emitRows stream auxRect (asColumn (padAux u))

private theorem scan_shared (x : Instance) (eta : Chunk 15) (p q : Chunk 21) (stream : Stream)
    (key : Realizes (Instance.setup x) stream) :
    scanPair stream (Instance.a x) eta (List.ofFn p) (List.ofFn q) =
      shared x eta (List.ofFn p) (List.ofFn q) := by
  rw [scanPair_eq,shared]
  simp only [key.z x rfl,key.aux]

end
end Whiteout.LinearMatrix
