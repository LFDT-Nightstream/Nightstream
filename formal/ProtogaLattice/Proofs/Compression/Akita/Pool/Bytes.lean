import ProtogaLattice.Implementation.Compression.Akita.Recursive.Groups

/-!
# Splitting a group message into fixed-width candidate codes

Akita d50f700 `sampler/stream.rs`. The little-endian message contains consecutive candidates, followed by padding to a 64-bit boundary.
-/

namespace ProtogaLattice.Exec.IVC.Lane.AkitaPooledBytes

open AkitaRecursiveGroups CompressedArgument

theorem take_value (k : ℕ) (bs : Bytes) : wordValue (bs.take k) = wordValue bs % 256^k := by
  induction k generalizing bs with
  | zero => simp [wordValue,Nat.mod_one]
  | succ k ih =>
    cases bs with
    | nil => simp [wordValue]
    | cons b rest =>
      rw [List.take_succ_cons,wordValue_cons,wordValue_cons,ih,pow_succ',Nat.mod_mul]
      have hb := b.toNat_lt
      simp [Nat.add_mul_mod_self_left,Nat.add_mul_div_left,Nat.mod_eq_of_lt hb,Nat.div_eq_of_lt hb]

theorem drop_value (k : ℕ) (bs : Bytes) : wordValue (bs.drop k) = wordValue bs / 256^k := by
  induction k generalizing bs with
  | zero => simp
  | succ k ih =>
    cases bs with
    | nil => simp [wordValue]
    | cons b rest =>
      rw [List.drop_succ_cons,ih,wordValue_cons,pow_succ',← Nat.div_div_eq_div_mul]
      simp [Nat.add_mul_div_left,Nat.div_eq_of_lt b.toNat_lt]

theorem code_value (w i : ℕ) (bs : Bytes) :
    codeAt w bs.toArray i = wordValue bs / 2^(w*i) % 2^w := by
  let s := w*i
  let a := s/8
  let b := (s+w+7)/8
  have room : s%8 + w ≤ 8*(b-a) := by dsimp [a,b]; omega
  let extra := 8*(b-a) - (s%8+w)
  have ex : 8*(b-a) = s%8+(w+extra) := by dsimp [extra]; omega
  have align : 8*a+s%8=s := by dsimp [a]; omega
  change ((bs.toArray.extract a b).foldr (fun x v => x.toNat+256*v) 0 >>> (s%8)) % 2^w = _
  rw [← Array.foldr_toList,Array.toList_extract,List.toList_toArray]
  change (wordValue ((bs.drop a).take (b-a)) >>> (s%8)) % 2^w = _
  rw [take_value,drop_value,Nat.shiftRight_eq_div_pow]
  rw [show (256:ℕ) = 2^8 by decide,← pow_mul,← pow_mul,ex,pow_add 2 (s%8),Nat.mod_mul_right_div_self]
  rw [Nat.div_div_eq_div_mul,← pow_add,align,pow_add,Nat.mod_mul_right_mod]

def wordEquiv (b : ℕ) : Vector UInt8 b ≃ Fin (256^b) where
  toFun raw := ⟨wordValue raw.toList,by simpa using wordValue_lt raw.toList⟩
  invFun v := ⟨(wordBytes b v).toArray,by simp [length_wordBytes]⟩
  left_inv raw := by
    apply Vector.toList_inj.mp
    simpa using wordBytes_wordValue raw.toList
  right_inv v := Fin.ext (by simp [wordValue_wordBytes,Nat.mod_eq_of_lt v.isLt])

def split (b w n : ℕ) (fits : w*n ≤ 8*b) :
    Vector UInt8 b ≃ Fin (2^(8*b-w*n)) × (Fin n → Fin (2^w)) :=
  (wordEquiv b).trans <| (finCongr (by
    rw [show (256:ℕ) = 2^8 by decide,← pow_mul,← pow_mul,← pow_add,Nat.sub_add_cancel fits])).trans <|
    finProdFinEquiv.symm.trans (Equiv.prodCongr (Equiv.refl _) finFunctionFinEquiv.symm)

theorem split_code (b w n : ℕ) (fits : w*n ≤ 8*b) (raw : Vector UInt8 b) (i : Fin n) :
    ((split b w n fits raw).2 i).val = codeAt w raw.toArray i := by
  have width : i.val < n := i.isLt
  change (wordValue raw.toList % (2^w)^n / (2^w)^i.val) % 2^w = _
  rw [← Vector.toArray_toList (xs := raw),code_value,pow_mul]
  have decomp : n=i.val+(n-i.val) := by omega
  conv_lhs => enter [1,1,2]; rw [decomp,pow_add]
  rw [Nat.mod_mul_right_div_self,Nat.mod_mod_of_dvd]
  exact dvd_pow_self _ (by omega)

end ProtogaLattice.Exec.IVC.Lane.AkitaPooledBytes
