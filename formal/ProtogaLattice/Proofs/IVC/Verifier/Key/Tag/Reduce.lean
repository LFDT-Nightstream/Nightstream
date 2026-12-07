import ProtogaLattice.Proofs.IVC.Verifier.Key.Tag.Hash
import ProtogaLattice.Implementation.IVC.Verifier.Key.Digest.Hash

/-!
# Reducing each little-endian SHAKE256 tag word in the v1 field
-/

namespace ProtogaLattice.Exec.IVC.LaneCost.KeyTagReduce

open Protocols.IVC BytePipeline ByteProgram CompilerModel
open KeySampler (Word)

abbrev Q := Params.v1Modulus

def field (w : Word) : F := Fin.ofNat Q (wordValue (KeySampler.raw w))

def canon (w : Word) (j : Fin 8) : UInt8 := if KeySampler.rejects w then
  if j.val=0 then UInt8.ofNat ((w 0).toNat-197) else 0 else w j

theorem raw_reject (w : Word) (h : KeySampler.rejects w = true) :
    (field w).val = (w 0).toNat-197 := by
  have bound := (KeySampler.rejects_iff w).mp h
  change wordValue (KeySampler.raw w) % Q = _
  have hv := (w 0).toNat_lt
  simp only [KeySampler.rejects,Bool.and_eq_true,decide_eq_true_eq,beq_iff_eq] at h
  obtain ⟨⟨⟨⟨⟨⟨⟨lo,a⟩,b⟩,c⟩,d⟩,e⟩,f⟩,g⟩ := h
  rw [Nat.mod_eq_sub_mod bound]
  simp only [KeySampler.raw,wordValue,List.foldr_cons,List.foldr_nil,a,b,c,d,e,f,g,Params.v1Modulus]
  rw [Nat.mod_eq_of_lt (by omega)]; omega

theorem word_bytes (w : Word) : List.ofFn (canon w) = wordBytes 8 (field w).val := by
  by_cases h : KeySampler.rejects w = true
  · rw [raw_reject w h]
    have hv : (w 0).toNat-197 < 256 := by have := (w 0).toNat_lt; omega
    have eqn := Nat.div_eq_of_lt hv
    change [canon w 0,canon w 1,canon w 2,canon w 3,canon w 4,canon w 5,canon w 6,canon w 7] = _
    simp only [canon,h,ite_true,wordBytes,eqn]; rfl
  · have small : wordValue (KeySampler.raw w)<Q := by exact Nat.lt_of_not_ge (fun g => h ((KeySampler.rejects_iff w).mpr g))
    change _ = wordBytes 8 (wordValue (KeySampler.raw w)%Q)
    have orig : wordBytes 8 (wordValue (KeySampler.raw w)) = KeySampler.raw w := wordBytes_wordValue (KeySampler.raw w)
    rw [Nat.mod_eq_of_lt small,orig]
    have eqn : canon w = w := funext (fun j => by simp [canon,h])
    rw [eqn]; rfl

theorem nth (w : Word) (j : Fin 8) : canon w j = UInt8.ofNat ((field w).val / 256^j.val) := by
  have eqn := congrArg (fun bs : List UInt8 => bs[j.val]?) (word_bytes w)
  simpa only [List.getElem?_ofFn,dite_eq_left j.isLt,getElem?_wordBytes _ j.isLt,Option.some.injEq] using eqn

theorem bit (w : Word) (j k : Fin 8) : (canon w j).toNat.testBit k.val = (field w).val.testBit (8*j.val+k.val) := by
  rw [nth]
  simp only [UInt8.toNat_ofNat',show (256:ℕ)=2^8 by rfl,← pow_mul,Nat.testBit_mod_two_pow,k.isLt,decide_true,
    Bool.true_and,Nat.testBit_div_two_pow,Nat.add_comm]

def mask (u : Bool) : UInt8 := if u then 255 else 0

def check (get : Fin 8 → Expr 16) := (List.ofFn fun i : Fin 7 =>
  Expr.unary (fun b => mask (b.toNat == 255)) (get i.succ)).foldl (Expr.binary (· &&& ·))
    (Expr.unary (fun b => mask (decide (197≤b.toNat))) (get 0))

theorem mask_and (a b : Bool) : mask a &&& mask b = mask (a && b) := by cases a <;> cases b <;> rfl

theorem check_ok (r : Fin 16 → UInt8) (get : Fin 8 → Expr 16) :
    eval r (check get) = mask (KeySampler.rejects (fun i => eval r (get i))) := by
  change eval r (([1,2,3,4,5,6,7] : List (Fin 8)).map (fun i => Expr.unary (fun b => mask (b.toNat == 255)) (get i)) |>.foldl
    (Expr.binary (· &&& ·)) (Expr.unary (fun b => mask (decide (197≤b.toNat))) (get 0))) = _
  simp only [List.map_cons,List.map_nil,List.foldl_cons,List.foldl_nil,eval,mask_and,KeySampler.rejects]

def octet (get : Fin 8 → Expr 16) (j : Fin 8) : Expr 16 := .binary (fun m b =>
  if m == 255 then if j.val=0 then UInt8.ofNat (b.toNat-197) else 0 else b) (check get) (get j)

theorem octet_ok (r : Fin 16 → UInt8) (get : Fin 8 → Expr 16) (j : Fin 8) :
    eval r (octet get j) = canon (fun i => eval r (get i)) j := by
  simp only [octet,eval,check_ok,canon,mask]
  split
  · change (if j.val=0 then UInt8.ofNat ((eval r (get j)).toNat-197) else 0) = _
    split
    next h => rw [show j=0 from Fin.ext h]
    next => rfl
  · rfl

end ProtogaLattice.Exec.IVC.LaneCost.KeyTagReduce
