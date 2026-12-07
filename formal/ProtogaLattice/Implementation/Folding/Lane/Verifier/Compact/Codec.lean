import ProtogaLattice.Implementation.Folding.Lane.Verifier.Compact.Verifier
import ProtogaLattice.Implementation.IVC.Compiler.Shape.Matrix

/-!
# Injectivity of the typed v1 verifier fields
-/

namespace ProtogaLattice.Exec.IVC.LaneCost.VerifierCompact

open Circuit CompilerModel CompilerCCS
open CellReader (Byte digits)
open MatrixReader (word)

theorem split_fixed {α : Type*} {a b x y : List α} (len : a.length=b.length)
    (same : a++x=b++y) : a=b ∧ x=y := by
  have h := congrArg (List.take a.length) same
  rw [List.take_left, List.take_left' len.symm] at h
  have t := congrArg (List.drop a.length) same
  rw [List.drop_left, List.drop_left' len.symm] at t
  exact ⟨h,t⟩

theorem encodeFn_injective {α : Type} {enc : α → List Byte}
    (inj : Function.Injective enc) {w : ℕ} (len : ∀ a, (enc a).length=w) (n : ℕ) :
    Function.Injective (encodeFn enc n) := by
  induction n with
  | zero =>
    intro f g _
    funext i
    exact Fin.elim0 i
  | succ n ih =>
    intro f g h
    simp only [encodeFn_succ] at h
    have split := split_fixed ((len (f 0)).trans (len (g 0)).symm) h
    have rest := ih split.2
    funext i
    refine Fin.cases (inj split.1) (fun j => congrFun rest j) i

theorem ring_injective : Function.Injective (RqC.encode (q:=Q) (N:=64)) := by
  intro x y h
  have := congrArg (RqC.decode (q:=Q) (N:=64)) h
  rw [RqC.decode_encode (by decide : Q ≤ 2^64) x,
    RqC.decode_encode (by decide : Q ≤ 2^64) y] at this
  exact Option.some.inj this

theorem ring_vec_injective (n : ℕ) : Function.Injective
    (RqC.encodeVec (q:=Q) (N:=64) (n:=n)) := by
  intro x y h
  have := congrArg (RqC.decodeVec (q:=Q) (N:=64) n) h
  rw [RqC.decodeVec_encodeVec (by decide : Q ≤ 2^64) x,
    RqC.decodeVec_encodeVec (by decide : Q ≤ 2^64) y] at this
  exact Option.some.inj this

theorem ext_injective : Function.Injective (encodeFq2 (q:=Q) (r:=2)) := by
  intro x y h
  have read (v : Fq2 Q 2) : decodeFq2 (encodeFq2 v) = some v :=
    (decodeFq2_eq_some_iff (by decide : Q ≤ 2^64) _ v).mpr rfl
  have := congrArg (decodeFq2 (q:=Q) (r:=2)) h
  simpa only [read,Option.some.injEq] using this

theorem flatten_injective {α : Type*} (a b : List (List α))
    (sizes : a.map List.length=b.map List.length) (h : a.flatten=b.flatten) : a=b := by
  induction a generalizing b with
  | nil => exact (List.map_eq_nil_iff.mp sizes.symm).symm
  | cons a as ih =>
    cases b with
    | nil => contradiction
    | cons b bs =>
      have len := List.cons.inj sizes
      have parts := split_fixed len.1 h
      rw [parts.1,ih bs len.2 parts.2]

def accChunks (a : Acc) : List (List Byte) :=
  [RqC.encodeVec a.cm, encodeFn encodeFq2 25 a.r, encodeFn encodeFq2 3 a.lam, encodeFq2 a.μ0,
   encodeFn (encodeFn encodeFq2 64) 4 a.K, RqC.encodeVec a.Y, RqC.encodeVec a.β,
   RqC.encode a.e, RqC.encode a.u]

theorem acc_flatten (a : Acc) : (accChunks a).flatten = laneAccBytes a := by
  simp only [accChunks, laneAccBytes, List.flatten_cons,List.flatten_nil,List.append_nil,List.append_assoc]

theorem acc_size (a : Acc) : (accChunks a).map List.length =
    [17*512,25*16,3*16,16,4*1024,2*512,512,512,512] := by
  simp only [accChunks,List.map_cons,List.map_nil,RqC.length_encodeVec,RqC.length_encode,
    length_encodeFq2,length_encodeFn _ _ length_encodeFq2,
    length_encodeFn _ _ (fun x => length_encodeFn _ _ length_encodeFq2 _ x)]

theorem acc_injective : Function.Injective (laneAccBytes : Acc → List Byte) := by
  intro a b h
  have f := flatten_injective (accChunks a) (accChunks b) ((acc_size a).trans (acc_size b).symm)
    ((acc_flatten a).trans (h.trans (acc_flatten b).symm))
  simp only [accChunks,List.cons.injEq] at f
  rcases f with ⟨cm,r,lam,μ,K,y,β,e,u,_⟩
  have rr := encodeFn_injective ext_injective length_encodeFq2 25 r
  have ll := encodeFn_injective ext_injective length_encodeFq2 3 lam
  have kk := encodeFn_injective (encodeFn_injective ext_injective length_encodeFq2 64)
    (fun x => length_encodeFn _ _ length_encodeFq2 _ x) 4 K
  cases a
  cases b
  rw [LaneAccC.mk.injEq]
  exact ⟨ring_vec_injective _ cm,rr,ll,ext_injective μ,kk,ring_vec_injective _ y,
    ring_vec_injective _ β,ring_injective e,ring_injective u⟩

def splitWord : List Byte → List Byte × List Byte
  | [] => ([],[])
  | b::bs => if b = 44 then ([],bs) else let (p,s) := splitWord bs; (b::p,s)

theorem split_word (d tail : List Byte) (safe : 44 ∉ d) :
    splitWord (d++44::tail) = (d,tail) := by
  induction d with
  | nil => simp [splitWord]
  | cons b bs ih =>
    have ne : b≠44 := fun h => safe (by simp [h])
    simp only [List.cons_append,splitWord,ite_eq_right ne,ih (fun h => safe (.tail b h))]

theorem split_bits {a b : List ℕ} {x y : List Byte} (len : a.length=b.length)
    (h : bits a++x=bits b++y) : a=b ∧ x=y := by
  induction a generalizing b with
  | nil =>
    have empty := List.length_eq_zero_iff.mp len.symm
    subst b
    exact ⟨rfl,h⟩
  | cons n ns ih =>
    cases b with
    | nil => contradiction
    | cons m ms =>
      simp only [ShapeMatrix.bits_cons,MatrixReader.word,List.append_assoc,List.cons_append] at h
      have hn := congrArg splitWord h
      rw [split_word (digits n) _ (CellReader.comma_not_mem n),
        split_word (digits m) _ (CellReader.comma_not_mem m)] at hn
      have digit := congrArg binaryValue (Prod.mk.inj hn).1
      rw [binaryValue_digits,binaryValue_digits] at digit
      have tail := ih (Nat.succ.inj len) (Prod.mk.inj hn).2
      exact ⟨congrArg₂ List.cons digit tail.1,tail.2⟩

end ProtogaLattice.Exec.IVC.LaneCost.VerifierCompact
