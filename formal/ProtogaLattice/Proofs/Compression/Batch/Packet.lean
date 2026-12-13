import ProtogaLattice.Proofs.Compression.Batch.StatementBytes
import ProtogaLattice.Implementation.IVC.Scheme.Update.Encoding.OpeningBytes

/-! # The fixed order and exact byte length of the affine proof body -/

namespace ProtogaLattice.RoK.Batch.Packet

open Profile Exec.IVC.AdaptiveFoldGame
set_option maxRecDepth 4096

def raw (n : ℕ) : BitCodec (Fin n → Bool) n := ⟨id,id,fun _ => rfl⟩

def row {α : Type} {n : ℕ} (k : ℕ) (c : BitCodec α n) :
    BitCodec (Row k → α) (k*64*n) :=
  BitCodec.dependent finProdFinEquiv (fun _ => c)

def bodySize (k : ℕ) := 2^46 + (10*17 + 9*2^19)*(k*64)*512

theorem wire_width (k : ℕ) : bodySize k * 8 =
    2^49 + (9*(k*64*(17*(64*64))) + k*64*(17*(64*64))) + 9*(k*64*(2^19*(64*64))) := by
  unfold bodySize
  omega

def align {n m : ℕ} {α : Type} (h : n = m) (x : BitCodec α m) : BitCodec α n := h.symm ▸ x

def bodyCodec (k : ℕ) : BitCodec (Output k) (bodySize k * 8) := by
  let ring := (raw 64).array 64
  let tags := row k (ring.array 17)
  let resp := (row k (ring.array (2^19))).array 9
  let address := (raw (2^49)).pair ((tags.array 9).pair tags)
  exact align (wire_width k) (address.pair resp)

theorem binary_digit {n : ℕ} (v : Fin (2^n)) (i : Fin n) :
    (BitCodec.binary n).symm v i = v.val.testBit i.val := by
  change (⟨v.val / 2^i.val % 2, _⟩ == (1 : Fin 2)) = _
  have h := Nat.toNat_testBit v.val i.val
  cases bit : v.val.testBit i.val <;> simp [bit] at h <;> simp [← h]

def octets {n : ℕ} (v : Fin (n*8) → Bool) : List UInt8 :=
  List.ofFn fun i : Fin n =>
    UInt8.ofFin (BitCodec.binary 8 (fun j => v (finProdFinEquiv (i,j))))

theorem octets_bits {n : ℕ} (v : Fin (n*8) → Bool) :
    seedBits (octets v) = List.ofFn v := by
  unfold seedBits octets
  rw [List.flatMap_def,List.map_ofFn,List.ofFn_mul (m:=n) (n:=8) v]
  apply congrArg List.flatten
  apply congrArg List.ofFn
  funext i
  apply congrArg List.ofFn
  funext j
  let b := fun j : Fin 8 => v (finProdFinEquiv (i,j))
  change ((BitCodec.binary 8 b).val).testBit j.val = v ⟨i.val * 8 + j.val,_⟩
  rw [← binary_digit,Equiv.symm_apply_apply]
  change v ⟨j.val + 8*i.val,_⟩ = _
  congr 2
  omega

variable {k : ℕ}

def byteRead {α : Type} {n : ℕ} (c : BitCodec α (n*8)) (bs : List UInt8) : α :=
  c.read (fun i => (seedBits bs).getD i.val false)

theorem byteRead_write {α : Type} {n : ℕ} (c : BitCodec α (n*8)) (x : α) :
    byteRead c (octets (c.write x)) = x := by
  rw [byteRead,octets_bits]
  refine Eq.trans (congrArg c.read ?_) (c.roundtrip x)
  funext i
  rw [List.getD_eq_getElem _ _ (by simp),List.getElem_ofFn]

def pack (out : Output k) : List UInt8 := octets ((bodyCodec k).write out)

def read (k : ℕ) (bs : List UInt8) : Output k := byteRead (bodyCodec k) bs

theorem pack_size (out : Output k) : (pack out).length = bodySize k :=
  List.length_ofFn

theorem read_pack (out : Output k) : read k (pack out) = out :=
  byteRead_write (bodyCodec k) out

end ProtogaLattice.RoK.Batch.Packet
