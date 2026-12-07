import ProtogaLattice.Implementation.IVC.Compiler.Writers.AdviceCarry
import ProtogaLattice.Proofs.Compiler.Framing.MatrixReader

/-!
# Converting a source wire index to its CCS column
-/

namespace ProtogaLattice.Exec.IVC.CompilerModel.CompilerCCS.WireColumn

open Turing
open CellReader (digits Byte)
open CompilerCutoff (bit digit bounded)
open LaneBlockCompiler (column)

abbrev Carry := Fin 6

abbrev Label := Fin 17 ⊕ Carry
abbrev Reg := Option Byte
abbrev Code := TM2.Stmt (fun _ : Bool => Byte) Label Reg

def literals : List Byte → Code
  | [] => .load (fun _ => none) .halt
  | x::xs => .push false (fun _ => x) (literals xs)

def next (x : Byte) (c : Carry) : Carry := ⟨(bit x+c.val)/2,by unfold bit; split <;> omega⟩

def machine (offset : Fin 17 → Carry) : FinTM2 where
  K := Bool
  k₀ := false
  k₁ := false
  Γ _ := Byte
  Λ := Label
  main := .inl (bounded 0)
  σ := Reg
  initialState := none
  m
    | .inl v => .peek false (fun _ x => x) <| .branch (· == some 44) (.goto fun _ => .inr (offset v))
      (.pop false (fun _ x => x) <| .push true (·.getD 0) <| .goto fun x => .inl (bounded (2*v.val+bit (x.getD 0))))
    | .inr c => .pop true (fun _ x => x) <| .branch Option.isSome
      (.push false (fun x => digit (bit (x.getD 0)+c.val)) <| .goto fun x => .inr (next (x.getD 0) c))
      (if c.val = 0 then .halt else literals (digits c.val).reverse)

def mem (xs saved : List Byte) (b : Bool) := bif b then saved else xs
def cfg (f : Fin 17 → Carry) (l : Label) (v : Reg) (xs saved : List Byte) : (machine f).Cfg :=
  ⟨some l,v,mem xs saved⟩
abbrev Steps (f : Fin 17 → Carry) (n : ℕ) (a b : (machine f).Cfg) :=
  (flip bind (machine f).step)^[n] (some a) = some b

theorem step_then (f : Fin 17 → Carry) {a b c : (machine f).Cfg} {n : ℕ} (h : (machine f).step a = some b)
    (j : Steps f n b c) : Steps f (n+1) a c := by
  unfold Steps at *; rw [Function.iterate_succ_apply]; change (flip bind (machine f).step)^[n] ((machine f).step a) = _
  rwa [h]

theorem literal_bytes (xs left : List Byte) (v : Reg) : TM2.stepAux (literals xs) v (mem left []) =
    ⟨none,none,mem (xs.reverse ++ left) []⟩ := by
  induction xs generalizing left with
  | nil => rfl
  | cons b bs ih =>
    have changeMem : Function.update (mem left []) false (b::left) = mem (b::left) [] := by
      funext k; cases k <;> rfl
    simp only [literals,TM2.stepAux,mem] at *
    simpa [changeMem,List.append_assoc] using ih (b::left)

theorem gather (f : Fin 17 → Carry) (ds left saved : List Byte) (safe : 44 ∉ ds) (s : Fin 17) (v : Reg) :
    Steps f (ds.length+1) (cfg f (.inl s) v (ds ++ 44::left) saved)
      (cfg f (.inr (f (CompilerCutoff.scanValue s ds))) (some 44) (44::left) (ds.reverse ++ saved)) := by
  induction ds generalizing s v saved with
  | nil => apply step_then f (j := (rfl : Steps f 0 _ _)); rfl
  | cons d ds ih =>
    have hd : (d == 44) = false := beq_eq_false_iff_ne.mpr (fun eq => safe (by simp [eq]))
    have hs : 44 ∉ ds := fun h => safe (List.mem_cons_of_mem d h)
    apply step_then f (b := cfg f (.inl (bounded (2*s.val+bit d))) (some d) (ds ++ 44::left) (d::saved))
    · simp [FinTM2.step,TM2.step,TM2.stepAux,machine,cfg,mem,hd]
      congr 2; funext k; cases k <;> rfl
    · simpa [List.append_assoc,CompilerCutoff.scanValue] using ih (d::saved) hs _ (some d)

theorem add (f : Fin 17 → Carry) (ds left : List Byte) (c : Carry) (v : Reg) :
    Steps f (ds.length+1) (cfg f (.inr c) v left ds) (haltList (machine f) (AdviceCarry.prepend ds c.val left)) := by
  induction ds generalizing left c v with
  | nil =>
    apply step_then f (j := (rfl : Steps f 0 _ _))
    have upd : Function.update (mem left []) true [] = mem left [] := by funext k; cases k <;> rfl
    by_cases hc : c.val = 0
    · simp [FinTM2.step,TM2.step,TM2.stepAux,machine,cfg,mem,haltList,AdviceCarry.prepend,hc]
      congr 2; funext k; cases k <;> rfl
    · change some (TM2.stepAux (if c.val = 0 then .halt else literals (digits c.val).reverse) none
        (Function.update (mem left []) true [])) = _
      rw [ite_eq_right hc,upd,literal_bytes,List.reverse_reverse]
      simp only [AdviceCarry.prepend,ite_eq_right hc,haltList]
      congr 2; funext k; cases k <;> rfl
  | cons d ds ih =>
    apply step_then f (b := cfg f (.inr (next d c)) (some d) (digit (bit d + c.val)::left) ds)
    · simp [FinTM2.step,TM2.step,TM2.stepAux,machine,cfg,mem]
      congr 2; funext k; cases k <;> rfl
    · exact ih _ _ _

theorem offset_time (f : Fin 17 → Carry) (n : ℕ) (tail : List Byte) :
    Nonempty (TM2OutputsInTime (machine f) (MatrixReader.word n ++ tail)
      (some (MatrixReader.word (n+(f (bounded n)).val) ++ tail)) (2*(digits n).length+2)) := by
  have gather := gather f (digits n) tail [] (CellReader.comma_not_mem n) (bounded 0) none
  rw [CompilerCutoff.scan_digits,List.append_nil] at gather
  have sum := add f (digits n).reverse (44::tail) (f (bounded n)) (some 44)
  rw [AdviceCarry.prepend_digits,List.length_reverse] at sum
  have init : initList (machine f) (MatrixReader.word n ++ tail) = cfg f (.inl (bounded 0)) none (digits n ++ 44::tail) [] := by
    unfold initList cfg; simp [MatrixReader.word,List.append_assoc]; congr 1; funext k; cases k <;> rfl
  refine ⟨{steps := (digits n).length+1+((digits n).length+1), steps_le_m := by omega, evals_in_steps := ?_}⟩
  rw [init, Nat.add_comm ((digits n).length+1) ((digits n).length+1),Function.iterate_add_apply,gather]
  change Steps f _ _ (haltList (machine f) (MatrixReader.word _ ++ tail))
  simpa [MatrixReader.word,List.append_assoc] using sum

def wireOffset (n : Fin 17) : Carry := if n.val < 4 then 1 else 5

/-- Translate a binary source wire index to the column used by the v1 arithmetic compiler. -/
theorem column_time (x : ℕ) (tail : List Byte) :
    Nonempty (TM2OutputsInTime (machine wireOffset) (MatrixReader.word x ++ tail)
      (some (MatrixReader.word (column x) ++ tail)) (2*(digits x).length+2)) := by
  have eq : x + (wireOffset (bounded x)).val = column x := by
    unfold wireOffset bounded column; by_cases h : x < 4 <;> simp [h] <;> omega
  rw [← eq]; exact offset_time wireOffset x tail

end ProtogaLattice.Exec.IVC.CompilerModel.CompilerCCS.WireColumn
