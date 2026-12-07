import ProtogaLattice.Implementation.IVC.Scheme.Update.Fresh.Counter
import ProtogaLattice.Spec.Security.ModuleSIS.Read

/-! # Reading one canonical Paper 2 field coefficient onto the solver's reversed output tape -/

namespace ProtogaLattice.Exec.IVC.LaneCost.KeyOracleQueryCell

open Turing Protocols.IVC AdaptiveFoldGame Params.ModuleSISWire
open PhysicalBitFilter (Stack Γ mem updateIn updateOut)
open BytePipeline.BlockMap (Runs runs_step runs_join)

private abbrev Label := Option (Fin 65)
private abbrev Code := TM2.Stmt Γ Label Bool

private def skip : ℕ → Code → Code
  | 0, next => next
  | n+1, next => .pop .input (fun b _ => b) (skip n next)

private def pad : ℕ → Code
  | 0 => .load (fun _ => false) .halt
  | n+1 => .push .out (fun _ => false) (pad n)

private def headerBits := true :: (natural Params.v1Modulus ++ [true,false])

private def code : Label → Code
  | none => skip headerBits.length (.goto fun _ => some (Fin.last 64))
  | some left =>
    let next : Code := .goto fun _ => some ⟨left.val-1,by omega⟩
    .pop .input (fun _ x => x.join.getD false) <|
      .branch id
        (.pop .input (fun _ x => x.join.getD false) <|
          .branch id (skip 2 (.push .out (fun _ => true) next)) (.push .out (fun _ => false) next))
        (pad left.val)

abbrev machine : TM2ComputableAux (Option Bool) Bool where
  tm := { K := Stack, k₀ := .input, k₁ := .out, Γ := Γ, Γk₀Fin := inferInstanceAs (Fintype (Option Bool)),
          Λ := Label, main := none, σ := Bool, initialState := false, m := code }
  inputAlphabet := Equiv.refl _
  outputAlphabet := Equiv.refl _

def boundary (l : Option machine.tm.Λ) (xs : List (Option Bool)) (out : List Bool) : machine.tm.Cfg :=
  ⟨l,false,mem xs [] out⟩

private theorem skip_spec (bs : List Bool) (next : Code) (v : Bool) (xs out) :
    TM2.stepAux (skip bs.length next) v (mem (bs.map some ++ xs) [] out) =
      TM2.stepAux next v (mem xs [] out) := by
  induction bs with
  | nil => rfl
  | cons b bs ih => simpa only [List.length_cons,skip,List.map_cons,List.cons_append,TM2.stepAux,
      mem,List.tail_cons,updateIn] using ih

private theorem pad_spec (n : ℕ) (xs out) (v : Bool) :
    TM2.stepAux (pad n) v (mem xs [] out) =
      (boundary none xs (List.replicate n false ++ out)) := by
  induction n generalizing out with
  | zero => rfl
  | succ n ih =>
    simp only [pad,TM2.stepAux,mem,updateOut]
    simpa only [List.replicate_succ',List.append_assoc,List.singleton_append] using ih (false::out)

private theorem digits (bs : List Bool) (left : Fin 65) (fits : bs.length ≤ left.val)
    (xs out : List _) (v : Bool) :
    Runs machine.tm
      ⟨some (some left),v,mem ((records bs bit).map some ++ xs) [] out⟩
      (boundary none xs (List.replicate (left.val-bs.length) false ++ bs.reverse ++ out)) (bs.length+1) := by
  induction bs generalizing left out v with
  | nil =>
    apply runs_step
    change some (TM2.stepAux (code (some left)) _ _) = _
    simp only [records,List.flatMap_nil,List.nil_append,List.map_cons,List.map_nil,List.cons_append,code,
      TM2.stepAux,mem,List.head?_cons,List.tail_cons,Option.join_some,Option.getD_some,updateIn,
      pad_spec,List.length_nil,Nat.sub_zero,List.reverse_nil,List.append_nil]
    rfl
  | cons b bs ih =>
    let rem : Fin 65 := ⟨left.val-1,by omega⟩
    have smaller : bs.length ≤ rem.val := by simp only [List.length_cons] at fits; dsimp [rem]; omega
    have first : Runs machine.tm
        ⟨some (some left),v,mem ((records (b::bs) bit).map some ++ xs) [] out⟩
        ⟨some (some rem),b,mem ((records bs bit).map some ++ xs) [] (b::out)⟩ 1 := by
      apply runs_step
      change some (TM2.stepAux (code (some left)) _ _) = _
      cases b <;> simp [records,bit,code,TM2.stepAux,mem,updateIn,updateOut,skip,rem] <;> rfl
    have h := runs_join first (ih rem smaller (b::out) b)
    have len : rem.val - bs.length = left.val - (bs.length+1) := by dsimp [rem]; omega
    simpa only [List.length_cons,List.reverse_cons,len,List.append_assoc,List.singleton_append,
      Nat.add_comm 1 (bs.length+1)] using h

private theorem skip_size (n : ℕ) (next : Code) :
    statementSize machine.tm (skip n next) = n + statementSize machine.tm next := by
  induction n with
  | zero => simp [skip]
  | succ n ih => simp only [skip,statementSize,ih]; omega

private theorem pad_size (n : ℕ) : statementSize machine.tm (pad n) = n+2 := by
  induction n with
  | zero => rfl
  | succ n ih => simp only [pad,statementSize,ih]; omega

theorem control : controlSize machine.tm = 3191 := by
  have alph (k : Stack) : Nat.card (Γ k) = if k = .input then 3 else 2 := by
    cases k <;> simp [Γ,Nat.card_eq_fintype_card]
  have sz (l : Label) : statementSize machine.tm (code l) = l.elim 253 (fun i => i.val+12) := by
    cases l with
    | none =>
      rw [code,skip_size]
      simp only [statementSize,Option.elim_none]
      simp only [headerBits,List.length_cons,List.length_append,natural_exact]
      decide
    | some i =>
      change 1+(1+(1+(1+(2+(1+1))+(1+1)))+statementSize machine.tm (pad i.val)) = i.val+12
      rw [pad_size]; omega
  change Nat.card Bool + Nat.card Label + Nat.card Stack + (∑ k, Nat.card (Γ k)) +
    (∑ l : Label, statementSize machine.tm (code l)) = _
  simp only [alph,sz,Nat.card_eq_fintype_card]
  decide

theorem coefficient (a : ZMod Params.v1Modulus) (xs : List (Option Bool)) (out : List Bool) :
    Runs machine.tm (boundary (some machine.tm.main) ((residue a).map some ++ xs) out)
      (boundary none xs ((seedBits (wordBytes 8 a.val)).reverse ++ out)) (a.val.bits.length+2) := by
  have fit : a.val < 2^64 := a.val_lt.trans (by decide)
  have len : a.val.bits.length ≤ 64 := Nat.size_eq_bits_len _ ▸ Nat.size_le.mpr fit
  have input : residue a = headerBits ++ records a.val.bits bit := by
    simp only [residue,headerBits,integer,Int.natCast_nonneg,not_lt.mpr,decide_false,bit,
      Int.natAbs_natCast,natural,List.cons_append,List.append_assoc,List.nil_append]
    rfl
  have first : Runs machine.tm (boundary (some machine.tm.main) ((residue a).map some ++ xs) out)
      (boundary (some (some (Fin.last 64))) ((records a.val.bits bit).map some ++ xs) out) 1 := by
    apply runs_step
    unfold FinTM2.step
    simp only [boundary,TM2.step]
    change some (TM2.stepAux (code none) false (mem ((residue a).map some ++ xs) [] out)) = _
    rw [code,input,List.map_append,List.append_assoc,skip_spec]
    rfl
  have h := runs_join first (digits a.val.bits (Fin.last 64) len xs out false)
  simpa only [FreshStateWitness.encoded_word,FreshCounter.padded _ _ fit,List.reverse_append,
    List.reverse_replicate,Fin.val_last,Nat.add_comm 1 (a.val.bits.length+1)] using h

theorem resources : controlSize machine.tm = 3191 ∧ ∀ (a : ZMod Params.v1Modulus) xs out,
    let steps := a.val.bits.length+2
    steps ≤ 66 ∧ Runs machine.tm (boundary (some machine.tm.main) ((residue a).map some ++ xs) out)
      (boundary none xs ((seedBits (wordBytes 8 a.val)).reverse ++ out)) steps := by
  refine ⟨control,fun a xs out => ⟨?_,coefficient a xs out⟩⟩
  have fit : a.val < 2^64 := a.val_lt.trans (by decide)
  exact Nat.add_le_add_right (Nat.size_eq_bits_len _ ▸ Nat.size_le.mpr fit) 2

end ProtogaLattice.Exec.IVC.LaneCost.KeyOracleQueryCell
