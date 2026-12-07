import ProtogaLattice.Proofs.IVC.Verifier.Key.Oracle.CacheFresh
import ProtogaLattice.Implementation.IVC.Scheme.Update.Fresh.StateWitness

/-! # Little-endian bytes of the finite-tape Module-SIS reduction's fair coins -/

namespace ProtogaLattice.Exec.IVC.LaneCost.KeyOracleCoinBytes

open AdaptiveFoldGame ModuleSISCoins IdealDR011 Protocols.IVC BytePipeline
open KeyOracleRawMachine (serialize)

private theorem digit {n : ℕ} (v : Fin (2^n)) (i : Fin n) :
    (word n).symm v i = v.val.testBit i.val := by
  change (⟨v.val / 2^i.val % 2, _⟩ == (1 : Fin 2)) = _
  have h := Nat.toNat_testBit v.val i.val
  cases bit : v.val.testBit i.val <;> simp [bit] at h <;> simp [← h]

private theorem word_bits {n : ℕ} (bits : Bits n) (i : Fin n) :
    ((word n bits).val).testBit i.val = bits i := by
  rw [← digit,(word n).symm_apply_apply]

private theorem block_lists (m n : ℕ) (f : Bits (m*n)) :
    (List.ofFn fun i => List.ofFn (blocks m n f i)).flatten = List.ofFn f := by
  rw [List.ofFn_mul (m:=m) (n:=n) f]
  apply congrArg List.flatten
  apply congrArg List.ofFn
  funext i
  apply congrArg List.ofFn
  funext j
  change f ⟨j.val+n*i.val,_⟩ = f ⟨i.val*n+j.val,_⟩
  congr 2
  rw [Nat.mul_comm n,Nat.add_comm]

theorem seed_bits (bits : Bits 256) : seedBits (List.ofFn (seed bits)) = List.ofFn bits := by
  rw [← block_lists 32 8 bits]
  unfold seedBits
  rw [List.flatMap_def,List.map_ofFn]
  apply congrArg List.flatten
  apply congrArg List.ofFn
  funext i
  apply congrArg List.ofFn
  funext j
  change ((word 8 (blocks 32 8 bits i)).val).testBit j.val = _
  exact word_bits _ _

private theorem stream_bits (bits : Bits 5376) :
    seedBits (serialize (fun i => word 64 (blocks 84 64 bits i))) = List.ofFn bits := by
  let raw := fun i => word 64 (blocks 84 64 bits i)
  have wire : serialize raw = (List.ofFn raw).flatMap (fun w => wordBytes 8 w.val) := by
    simp only [serialize,words,List.ofFn_eq_map,List.flatMap_map]
  change seedBits (serialize raw) = _
  rw [wire,← block_lists 84 64 bits]
  unfold seedBits
  rw [List.flatMap_assoc,List.flatMap_def,List.map_ofFn]
  apply congrArg List.flatten
  apply congrArg List.ofFn
  funext i
  change seedBits (wordBytes 8 (raw i).val) = _
  rw [FreshStateWitness.encoded_word]
  exact congrArg List.ofFn (funext fun j => word_bits _ j)

def bytes {q : ℕ} (bits : Bits (q*5376)) := (List.ofFn (streams q bits)).flatMap serialize

theorem tape_bits {q : ℕ} (bits : Bits (q*5376)) : seedBits (bytes bits) = List.ofFn bits := by
  rw [← block_lists q 5376 bits]
  unfold bytes seedBits
  rw [List.flatMap_assoc,List.flatMap_def,List.map_ofFn]
  apply congrArg List.flatten
  apply congrArg List.ofFn
  funext i
  exact stream_bits (blocks q 5376 bits i)

private theorem split_lists (m n : ℕ) (f : Bits (m+n)) :
    List.ofFn (split m n f).1 ++ List.ofFn (split m n f).2 = List.ofFn f := by
  rw [List.ofFn_add (m := n) (n := m) (f := f)]
  rfl

theorem decoded_bits (b : ℕ → ℕ) (q : ℕ) (bits : Bits (256+(b 256+q*5376))) :
    let c := decode b q bits
    seedBits (List.ofFn c.1) ++ (List.ofFn c.2.1 ++
      seedBits ((List.ofFn c.2.2).flatMap KeyOracleRawMachine.serialize)) = List.ofFn bits := by
  let outer := split 256 (b 256+q*5376) bits
  let inner := split (b 256) (q*5376) outer.2
  change seedBits (List.ofFn (seed outer.1)) ++ (List.ofFn inner.1 ++ seedBits (bytes inner.2)) = _
  rw [seed_bits,tape_bits]
  exact (congrArg (List.ofFn outer.1 ++ ·) (split_lists _ _ outer.2)).trans (split_lists _ _ bits)
end ProtogaLattice.Exec.IVC.LaneCost.KeyOracleCoinBytes
